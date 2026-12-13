# -*- coding: utf-8 -*-

"""

PU 故障诊断全流程 - 跨转速 + 跨负载 (N15_F04 -> N09_F10)

适配用户整理后的统一文件名格式

提交版基础上的必要修改；本版本增加record级磁盘分块与断点续跑：

1. N15_F04按原始MAT记录划分Train/Val；N09_F10按原始MAT记录划分Adapt/Test
2. 每条MAT记录内部独立滑窗，禁止跨文件拼接和跨集合窗口
3. Target Adapt无标签导出；Target Test标签单独保存
4. RP百分比固定为[15, 25, 35]；PST多尺度参数沿用提交版
5. 预处理仅保存原始512x512二值RP；DER数值只在训练阶段计算
6. 其余类别配置、窗口、步长、归一化和CNN RP尺寸尽量沿用提交版
7. 每条MAT记录单独写入磁盘memmap；完成标记最后写入，Kernel重启可跳过已完成记录

"""

import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from pyts.image import RecurrencePlot
from skimage.transform import resize
from joblib import dump, load
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
from datetime import datetime
import random
import json
import gc
import hashlib

warnings.filterwarnings("ignore")

# ==============================
# 配置
# ==============================
MAT_DIR = os.environ.get("PU_MAT_DIR", "PU1504_0910")
# 如果您的代码文件就在PU1504_0910文件夹内，请使用: MAT_DIR = "."
OUTPUT_DIR = os.environ.get("PU_OUTPUT_DIR", "processed_datasets_PU_1504_0910_V12_tau15_20_32_RP152535")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 分块输出目录：每条原始 MAT 记录单独保存，完成后写入完成标记。
CHUNK_ROOT = os.path.join(OUTPUT_DIR, "record_chunks")
os.makedirs(CHUNK_ROOT, exist_ok=True)
RESUME_ENABLED = True  # 已完成的record自动跳过；删除对应chunk文件夹即可强制重算


# 基础参数 (基于PU数据集特性)
FS = 64000.0  # 采样率 64kHz
SEGMENT_LENGTH = 2048  # 高采样率需要更长的窗口
STRIDE = 1024  # 50%重叠
MAX_M = 7  # 最大嵌入维
RP_SIZE = 64  # RP图像尺寸
RANDOM_STATE = 42  # 固定随机种子确保可重复性

np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# === 4分类配置 (Normal, Outer, Inner, Combined) ===
# 修正: KI14N15 -> KI14_N15 (统一命名格式)
CLASS_CONFIG = [
    # --------------------------------------------------------- #
    # 源域 Source: N15 (1500 RPM, 400 N负载) 
    # --------------------------------------------------------- #
    # 0. Normal
    {'domain': 'N15', 'prefix': 'K002_N15_M07_F04', 'label': 'normal', 'class_id': 0},
    # 1. Outer (合并人工和真实故障)
    {'domain': 'N15', 'prefix': 'KA01_N15_M07_F04', 'label': 'outer_artificial', 'class_id': 1},
    {'domain': 'N15', 'prefix': 'KA04_N15_M07_F04', 'label': 'outer_real', 'class_id': 1},
    # 2. Inner (合并两个位置的内圈故障)
    {'domain': 'N15', 'prefix': 'KI04_N15_M07_F04', 'label': 'inner_L1', 'class_id': 2},
    {'domain': 'N15', 'prefix': 'KI14_N15_M07_F04', 'label': 'inner_L2', 'class_id': 2},  # 修正命名
    # 3. Combined (复合故障)
    {'domain': 'N15', 'prefix': 'KB23_N15_M07_F04', 'label': 'combined', 'class_id': 3},
    
    # --------------------------------------------------------- #
    # 目标域 Target: N09 (900 RPM, 1000 N负载) 
    # --------------------------------------------------------- #
    # 0. Normal
    {'domain': 'N09', 'prefix': 'K002_N09_M07_F10', 'label': 'normal', 'class_id': 0},
    # 1. Outer
    {'domain': 'N09', 'prefix': 'KA01_N09_M07_F10', 'label': 'outer_artificial', 'class_id': 1},
    {'domain': 'N09', 'prefix': 'KA04_N09_M07_F10', 'label': 'outer_real', 'class_id': 1},
    # 2. Inner
    {'domain': 'N09', 'prefix': 'KI04_N09_M07_F10', 'label': 'inner_L1', 'class_id': 2},
    {'domain': 'N09', 'prefix': 'KI14_N09_M07_F10', 'label': 'inner_L2', 'class_id': 2},
    # 3. Combined
    {'domain': 'N09', 'prefix': 'KB23_N09_M07_F10', 'label': 'combined', 'class_id': 3},
]

# ==============================
# 1. MAT文件读取：保留每条原始记录身份
# ==============================

EXPECTED_MAT_FILES = 20
SOURCE_VAL_FRACTION = 0.20
TARGET_ADAPT_FRACTION = 0.50
RP_PERCENTAGES_FIXED = [15, 25, 35]
PST_SCALE_PARAMS = [
    {'m': 3, 'tau': 15},
    {'m': 5, 'tau': 20},
    {'m': 7, 'tau': 32}
]
PST_MAX_T_FIXED = min(SEGMENT_LENGTH - (p['m']-1)*p['tau'] for p in PST_SCALE_PARAMS)  # 1856
FEATURE_FAILURE_RATE_LIMIT = 0.005


def find_folder_path(root_dir, folder_name):
    """在root_dir中递归查找指定文件夹。"""
    direct_path = os.path.join(root_dir, folder_name)
    if os.path.isdir(direct_path):
        return direct_path
    if not os.path.isdir(root_dir):
        return None
    for subdir in os.listdir(root_dir):
        subpath = os.path.join(root_dir, subdir)
        if os.path.isdir(subpath):
            candidate = os.path.join(subpath, folder_name)
            if os.path.isdir(candidate):
                return candidate
    for dirpath, dirnames, _ in os.walk(root_dir):
        if folder_name in dirnames:
            return os.path.join(dirpath, folder_name)
    return None


def natural_file_key(filename):
    """自然排序，保证record_2排在record_10之前。"""
    import re
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r'(\d+)', filename)]


def load_single_pu_file(filepath):
    """读取单个MAT文件，只接受明确的vibration_1通道；不自动回退其他通道。"""
    data = loadmat(filepath)
    var_keys = [k for k in data.keys() if not k.startswith('__')]
    if not var_keys:
        raise ValueError(f"{os.path.basename(filepath)}: no MATLAB data variable found")
    # 保留提交版读取第一个MAT数据变量的方式，不擅自改变MAT变量选择规则。
    struct = data[var_keys[0]]
    try:
        y_struct = struct['Y'][0, 0]
    except Exception as exc:
        raise ValueError(f"{os.path.basename(filepath)}: cannot locate struct['Y']") from exc

    for i in range(y_struct.shape[1]):
        channel_name = y_struct[0, i]['Name'][0]
        if 'vibration_1' in str(channel_name).lower() or 'vibration1' in str(channel_name).lower():
            signal = y_struct[0, i]['Data'].reshape(-1).astype(np.float64)
            break
    else:
        raise ValueError(f"Missing vibration_1 in {filepath}; refusing channel fallback")
    if signal.size < SEGMENT_LENGTH:
        raise ValueError(
            f"{os.path.basename(filepath)}: signal length {signal.size} < SEGMENT_LENGTH={SEGMENT_LENGTH}"
        )
    if not np.all(np.isfinite(signal)):
        raise ValueError(f"{os.path.basename(filepath)}: signal contains NaN/Inf")
    return signal


def load_pu_recordings(folder_prefix, config):
    """只登记MAT文件路径，不把所有原始信号一次性载入内存。"""
    print(f"  Processing {folder_prefix}...")
    folder_path = find_folder_path(MAT_DIR, folder_prefix)
    if not folder_path:
        raise FileNotFoundError(
            f"Folder not found: {folder_prefix}; MAT_DIR={os.path.abspath(MAT_DIR)}"
        )

    all_files = sorted(
        [f for f in os.listdir(folder_path) if f.lower().endswith('.mat')],
        key=natural_file_key
    )
    if not all_files:
        raise FileNotFoundError(f"No MAT files found in {folder_path}")
    if len(all_files) < EXPECTED_MAT_FILES:
        raise RuntimeError(
            f"{folder_prefix}: expected at least {EXPECTED_MAT_FILES} MAT files, found {len(all_files)}"
        )

    # 与当前V9保持一致：仍只使用自然排序后的前20个MAT文件。
    selected_files = all_files[:EXPECTED_MAT_FILES]
    recordings = []
    for idx, filename in enumerate(selected_files):
        filepath = os.path.join(folder_path, filename)
        record_token = hashlib.sha1(
            f"{folder_prefix}/{filename}".encode('utf-8')
        ).hexdigest()[:12]
        record_id = f"{config['domain']}|REC_{record_token}"
        recordings.append({
            'domain': config['domain'],
            'prefix': folder_prefix,
            'label_name': config['label'],
            'class_id': int(config['class_id']),
            'record_id': record_id,
            'record_token': record_token,
            'filename': filename,
            'filepath': filepath,
            'record_index': idx
        })
        print(f"    Registered {idx + 1:02d}/{len(selected_files)}: {filename}")
    return recordings

def load_all_signals():
    """加载所有原始记录；同一类别的不同prefix也不拼接。"""
    print("=== Step 1: Loading raw MAT recordings (recording identity preserved) ===")
    recordings_n15, recordings_n09 = [], []
    for config in CLASS_CONFIG:
        records = load_pu_recordings(config['prefix'], config)
        if config['domain'] == 'N15':
            recordings_n15.extend(records)
        else:
            recordings_n09.extend(records)

    for domain, records in [('N15_F04', recordings_n15), ('N09_F10', recordings_n09)]:
        if domain == 'N15_F04':
            present = sorted({r['class_id'] for r in records})
            if present != [0, 1, 2, 3]:
                raise ValueError(f"{domain} missing one or more classes: {present}")
            print(f"{domain}: {len(records)} independent MAT recordings; source classes={present}")
        else:
            print(f"{domain}: {len(records)} independent MAT recordings loaded; target labels remain unused for Adapt")
    return recordings_n15, recordings_n09


# ==============================
# 2. 按原始MAT记录划分数据集
# ==============================

def split_recordings_by_role(recordings_n15, recordings_n09):
    """先按MAT记录划分，再在每条记录内部滑窗；同一record绝不跨集合。"""
    print("\n=== Step 2: Recording-level split before windowing ===")
    splits = {'train': [], 'val': [], 'adapt': [], 'test': []}

    # 每个源域prefix内部按自然文件顺序划分：前80% Train，后20% Val。
    for prefix in sorted({r['prefix'] for r in recordings_n15}):
        group = sorted([r for r in recordings_n15 if r['prefix'] == prefix],
                       key=lambda r: r['record_index'])
        n_val = max(1, int(round(len(group) * SOURCE_VAL_FRACTION)))
        n_train = len(group) - n_val
        if n_train < 1 or n_val < 1:
            raise ValueError(f"Insufficient source recordings in {prefix}")
        splits['train'].extend(group[:n_train])
        splits['val'].extend(group[n_train:])

    # 每个目标域prefix内部按MAT记录划分：50% Adapt、50% Test。
    for prefix in sorted({r['prefix'] for r in recordings_n09}):
        group = sorted([r for r in recordings_n09 if r['prefix'] == prefix],
                       key=lambda r: r['record_index'])
        n_adapt = int(round(len(group) * TARGET_ADAPT_FRACTION))
        n_adapt = min(max(n_adapt, 1), len(group) - 1)
        splits['adapt'].extend(group[:n_adapt])
        splits['test'].extend(group[n_adapt:])

    # 记录级交叉检查（record_id全局唯一）。
    role_ids = {role: {r['record_id'] for r in recs} for role, recs in splits.items()}
    roles = list(role_ids)
    for i, role_a in enumerate(roles):
        for role_b in roles[i + 1:]:
            overlap = role_ids[role_a] & role_ids[role_b]
            if overlap:
                raise RuntimeError(f"Recording leakage: {role_a} vs {role_b}: {sorted(overlap)[:3]}")

    expected_source = {r['record_id'] for r in recordings_n15}
    expected_target = {r['record_id'] for r in recordings_n09}
    if role_ids['train'] | role_ids['val'] != expected_source:
        raise RuntimeError("Source recording split does not cover all N15 recordings exactly once")
    if role_ids['adapt'] | role_ids['test'] != expected_target:
        raise RuntimeError("Target recording split does not cover all N09 recordings exactly once")

    for role in roles:
        if role in ('train', 'val'):
            counts = {}
            for r in splits[role]:
                counts[r['class_id']] = counts.get(r['class_id'], 0) + 1
            print(f"{role.upper():>6}: {len(splits[role])} MAT records; source record counts by class={counts}")
            if set(counts) != {0, 1, 2, 3}:
                raise ValueError(f"{role} does not contain all four classes: {counts}")
        else:
            print(f"{role.upper():>6}: {len(splits[role])} MAT records; target labels not inspected")

    manifest_rows = []
    for role, recs in splits.items():
        for r in recs:
            manifest_rows.append({
                'split': role, 'domain': r['domain'],
                'prefix': r['prefix'] if role in ('train', 'val') else '',
                'filename': r['filename'], 'record_id': r['record_id'],
                'class_id': r['class_id'] if role in ('train', 'val') else np.nan,
                'label_name': r['label_name'] if role in ('train', 'val') else ''
            })
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(os.path.join(OUTPUT_DIR, 'recording_split_manifest.csv'),
                    index=False, encoding='utf-8-sig')
    print("Recording split manifest saved.")
    return splits


# ==============================
# 3. 固定预先确定的特征参数（不读取目标域）
# ==============================

def determine_hyperparameters(train_recordings=None):
    """固定实验参数；不再通过RP非零比例自动挑选百分比。"""
    hyperparams = {
        'PST_MAX_T': PST_MAX_T_FIXED,
        'RP_PERCENTAGES': RP_PERCENTAGES_FIXED.copy(),
        'MULTI_SCALE_PARAMS': [p.copy() for p in PST_SCALE_PARAMS],
        'SEGMENT_LENGTH': SEGMENT_LENGTH,
        'STRIDE': STRIDE,
        'MAX_M': MAX_M,
        'RP_SIZE': RP_SIZE,
        'RANDOM_STATE': RANDOM_STATE,
        'FS': FS,
        'RPM_TRAIN': 1500.0,
        'LOAD_TRAIN': 400.0,
        'RPM_TEST': 900.0,
        'LOAD_TEST': 1000.0,
        'NUM_CLASSES': 4,
        'CLASS_NAMES': ['Normal', 'Outer Fault', 'Inner Fault', 'Combined Fault']
    }
    dump(hyperparams, os.path.join(OUTPUT_DIR, 'feature_hyperparams_n15f04_to_n09f10.joblib'))
    print("\nFixed hyperparameters:")
    print(f" PST_MAX_T={PST_MAX_T_FIXED}; RP_PERCENTAGES={RP_PERCENTAGES_FIXED}")
    print(f" MULTI_SCALE_PARAMS={PST_SCALE_PARAMS}")
    return hyperparams


# ==============================
# 4. 特征提取工具函数
# ==============================

def phase_space_reconstruction(signal, m, tau):
    N = len(signal)
    if N <= (m - 1) * tau:
        raise ValueError(f"Signal too short for m={m}, tau={tau}. Length={N}")
    X = np.zeros((N - (m - 1) * tau, m), dtype=np.float32)
    for i in range(m):
        start = i * tau
        end = start + N - (m - 1) * tau
        X[:, i] = signal[start:end]
    return X


def segment_signal(signal, seg_len, stride):
    """只返回窗口起点，不复制整条记录的全部窗口数据。"""
    if len(signal) < seg_len:
        return []
    return list(range(0, len(signal) - seg_len + 1, stride))


def _record_chunk_dir(role, recording):
    return os.path.join(CHUNK_ROOT, role, recording['record_token'])


def _chunk_is_complete(chunk_dir, expected_role, expected_record_id, hyperparams):
    """检查断点文件是否完整且参数一致。"""
    marker = os.path.join(chunk_dir, 'complete.json')
    if not os.path.isfile(marker):
        return False
    try:
        with open(marker, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('role') != expected_role or meta.get('record_id') != expected_record_id:
            return False
        if meta.get('feature_signature') != _feature_signature(hyperparams):
            return False
        required = ['X_pst.npy', 'X_rp.npy', 'X_rp_full.npy', 'windows.npz']
        if expected_role in ('train', 'val'):
            required.append('y.npy')
        if expected_role == 'test' and not (os.path.isfile(os.path.join(chunk_dir, 'y.npy')) or os.path.isfile(os.path.join(OUTPUT_DIR, 'target_test_labels', os.path.basename(chunk_dir)+'.npy'))):
            return False
        if not all(os.path.isfile(os.path.join(chunk_dir, x)) for x in required):
            return False
        return True
    except Exception:
        return False


def _feature_signature(hyperparams):
    stable = {
        'SEGMENT_LENGTH': hyperparams['SEGMENT_LENGTH'],
        'STRIDE': hyperparams['STRIDE'],
        'PST_MAX_T': hyperparams['PST_MAX_T'],
        'RP_PERCENTAGES': hyperparams['RP_PERCENTAGES'],
        'MULTI_SCALE_PARAMS': hyperparams['MULTI_SCALE_PARAMS'],
        'MAX_M': hyperparams['MAX_M'],
        'RP_SIZE': hyperparams['RP_SIZE'],
        'RP_RESIZE': 'nearest_edge_binary_v12', 'RP_DOWNSAMPLE': 4,
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode('utf-8')).hexdigest()


def extract_record_to_chunk(recording, role, hyperparams, failure_log):
    """一次只处理一条MAT记录；每个窗口直接写入磁盘memmap，不在RAM累计整条记录特征。"""
    include_label = role in ('train', 'val', 'test')
    chunk_dir = _record_chunk_dir(role, recording)
    os.makedirs(chunk_dir, exist_ok=True)

    if RESUME_ENABLED and _chunk_is_complete(
            chunk_dir, role, recording['record_id'], hyperparams):
        with open(os.path.join(chunk_dir, 'complete.json'), 'r', encoding='utf-8') as f:
            old_meta = json.load(f)
        failure_path = os.path.join(chunk_dir, 'failures.csv')
        if os.path.isfile(failure_path):
            failure_log.extend(pd.read_csv(failure_path).to_dict('records'))
        print(f"[RESUME] {role}: {recording['filename']} already complete; skip "
              f"({old_meta['n_valid_windows']} valid windows)")
        return old_meta

    # 清理该record未完成的临时结果，避免将半成品误认为有效结果。
    for name in os.listdir(chunk_dir):
        path = os.path.join(chunk_dir, name)
        if os.path.isfile(path):
            os.remove(path)

    signal = load_single_pu_file(recording['filepath'])
    starts = segment_signal(signal, hyperparams['SEGMENT_LENGTH'], hyperparams['STRIDE'])
    if not starts:
        raise ValueError(f"No windows in recording {recording['record_id']}")

    n_max = len(starts)
    pst_shape = (n_max, len(hyperparams['MULTI_SCALE_PARAMS']),
                 hyperparams['PST_MAX_T'], hyperparams['MAX_M'])
    rp_shape = (n_max, len(hyperparams['RP_PERCENTAGES']),
                hyperparams['RP_SIZE'], hyperparams['RP_SIZE'])
    # 无损bit-pack：512个二值像素压成64个uint8，磁盘占用约降为1/8。
    rp_full_shape = (n_max, len(hyperparams['RP_PERCENTAGES']), 512, 64)

    X_pst = np.lib.format.open_memmap(os.path.join(chunk_dir, 'X_pst.npy'),
                                      mode='w+', dtype=np.float32, shape=pst_shape)
    X_rp = np.lib.format.open_memmap(os.path.join(chunk_dir, 'X_rp.npy'),
                                     mode='w+', dtype=np.float32, shape=rp_shape)
    X_rp_full = np.lib.format.open_memmap(os.path.join(chunk_dir, 'X_rp_full.npy'),
                                          mode='w+', dtype=np.uint8, shape=rp_full_shape)
    y_mem = None
    if include_label:
        y_mem = np.lib.format.open_memmap(os.path.join(chunk_dir, 'y.npy'),
                                          mode='w+', dtype=np.int64, shape=(n_max,))

    valid_starts, valid_window_ids, valid_ends = [], [], []
    local_failures = []
    rp_generators = [
        RecurrencePlot(dimension=1, time_delay=1, threshold='point', percentage=perc)
        for perc in hyperparams['RP_PERCENTAGES']
    ]

    try:
        for window_id, start in enumerate(tqdm(
                starts, desc=f"{role}/{recording['filename']}", leave=False)):
            try:
                raw_seg = signal[start:start + hyperparams['SEGMENT_LENGTH']]
                # 完全保留V9原有预处理：去均值、最大绝对值归一化、每4点抽取1点。
                seg = raw_seg.astype(np.float64, copy=True)
                seg -= np.mean(seg)
                seg /= (np.max(np.abs(seg)) + 1e-8)
                seg_down = seg[::4]

                pst_scales = []
                for params in hyperparams['MULTI_SCALE_PARAMS']:
                    pst = phase_space_reconstruction(seg, params['m'], params['tau'])
                    if pst.shape[0] > hyperparams['PST_MAX_T']:
                        pst = pst[:hyperparams['PST_MAX_T']]
                    if pst.shape[0] < hyperparams['PST_MAX_T']:
                        pad_t = np.zeros(
                            (hyperparams['PST_MAX_T'] - pst.shape[0], pst.shape[1]),
                            dtype=np.float32)
                        pst = np.vstack([pst, pad_t])
                    if pst.shape[1] < hyperparams['MAX_M']:
                        pad_f = np.zeros(
                            (pst.shape[0], hyperparams['MAX_M'] - pst.shape[1]),
                            dtype=np.float32)
                        pst = np.hstack([pst, pad_f])
                    pst_scales.append(pst.astype(np.float32, copy=False))

                rp_scales, rp_full_scales = [], []
                for rp_gen in rp_generators:
                    rp_full = rp_gen.transform(seg_down.reshape(1, -1))[0]
                    if rp_full.shape != (512, 512):
                        raise RuntimeError(f"Expected full RP 512x512, got {rp_full.shape}")
                    # 只保存原始二值RP；这里不计算DER、不保存DER数值。
                    rp_binary = (rp_full > 0).astype(np.uint8)
                    rp_resized = resize(
                        rp_binary, (hyperparams['RP_SIZE'], hyperparams['RP_SIZE']),
                        order=0, anti_aliasing=False, mode='edge', preserve_range=True)
                    rp_scales.append((rp_resized >= 0.5).astype(np.float32))
                    rp_full_scales.append(np.packbits(rp_binary, axis=-1, bitorder='big'))

                X_pst[len(valid_starts)] = np.stack(pst_scales, axis=0)
                X_rp[len(valid_starts)] = np.stack(rp_scales, axis=0)
                X_rp_full[len(valid_starts)] = np.stack(rp_full_scales, axis=0)
                if include_label:
                    y_mem[len(valid_starts)] = int(recording['class_id'])
                valid_starts.append(start)
                valid_window_ids.append(window_id)
                valid_ends.append(start + hyperparams['SEGMENT_LENGTH'])

                # 及时释放当前窗口的中间矩阵。
                del seg, seg_down, pst_scales, rp_scales, rp_full_scales
            except Exception as exc:
                item = {
                    'role': role,
                    'record_id': recording['record_id'],
                    'filename': recording['filename'],
                    'window_id': window_id,
                    'start_sample': start,
                    'end_sample': start + hyperparams['SEGMENT_LENGTH'],
                    'class_id': int(recording['class_id']) if include_label else None,
                    'error': repr(exc)
                }
                local_failures.append(item)
                failure_log.append(item)

        n_valid = len(valid_starts)
        if n_valid == 0:
            raise RuntimeError(f"No valid windows extracted from {recording['record_id']}")

        X_pst.flush(); X_rp.flush(); X_rp_full.flush()
        if y_mem is not None:
            y_mem.flush()
        del X_pst, X_rp, X_rp_full, y_mem
        gc.collect()

        # 保存有效窗口索引；memmap后面可能有未使用的预分配尾部，读取时必须按n_valid切片。
        np.savez_compressed(
            os.path.join(chunk_dir, 'windows.npz'),
            window_id=np.asarray(valid_window_ids, dtype=np.int64),
            start_sample=np.asarray(valid_starts, dtype=np.int64),
            end_sample=np.asarray(valid_ends, dtype=np.int64),
            record_id=np.asarray([recording['record_id']] * n_valid, dtype=str)
        )
        if local_failures:
            pd.DataFrame(local_failures).to_csv(
                os.path.join(chunk_dir, 'failures.csv'), index=False, encoding='utf-8-sig')

        meta = {
            'role': role,
            'record_id': recording['record_id'],
            'filename': recording['filename'],
            'prefix': recording['prefix'],
            'n_attempted_windows': n_max,
            'n_valid_windows': n_valid,
            'n_failed_windows': len(local_failures),
            'include_label': include_label,
            'feature_signature': _feature_signature(hyperparams),
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        # 完成标记最后写入：只有所有数组和元数据均成功落盘才可断点跳过。
        with open(os.path.join(chunk_dir, 'complete.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        del signal, starts
        gc.collect()
        print(f"[SAVED] {role}: {recording['filename']} | valid={n_valid}/{n_max}")
        return meta
    except Exception:
        # 发生异常不写complete标记，下次运行会重做该record。
        try:
            del X_pst, X_rp, X_rp_full, y_mem
        except Exception:
            pass
        gc.collect()
        raise


def extract_role_dataset(recordings, role, hyperparams, failure_log):
    """逐条record写入磁盘；返回轻量索引，不把整个role的特征拼接进RAM。"""
    print(f"\n=== Extracting {role.upper()} features (record-wise checkpointing) ===")
    if not recordings:
        raise ValueError(f"No recordings supplied for {role}")
    role_metas = []
    for rec in recordings:
        meta = extract_record_to_chunk(rec, role, hyperparams, failure_log)
        role_metas.append(meta)
        gc.collect()
    n_valid = sum(m['n_valid_windows'] for m in role_metas)
    n_failed = sum(m['n_failed_windows'] for m in role_metas)
    n_attempted = sum(m['n_attempted_windows'] for m in role_metas)
    print(f"{role}: records={len(role_metas)}, valid_windows={n_valid}, "
          f"failed_windows={n_failed}/{n_attempted}")
    return {'role': role, 'chunks': role_metas,
            'n_valid_windows': n_valid, 'n_failed_windows': n_failed,
            'n_attempted_windows': n_attempted}


def load_chunk_array(role, record_token, array_name, n_valid):
    """按需只读单条record的有效数据；mmap_mode避免一次性复制进RAM。"""
    path = os.path.join(CHUNK_ROOT, role, record_token, array_name + '.npy')
    arr = np.load(path, mmap_mode='r')
    return arr[:n_valid]


def iter_role_chunks(role):
    """训练代码可用的惰性读取接口：逐条yield一个record的数组，不整体拼接。"""
    role_dir = os.path.join(CHUNK_ROOT, role)
    if not os.path.isdir(role_dir):
        raise FileNotFoundError(f"Chunk directory not found: {role_dir}")
    for token in sorted(os.listdir(role_dir)):
        chunk_dir = os.path.join(role_dir, token)
        marker = os.path.join(chunk_dir, 'complete.json')
        if not os.path.isfile(marker):
            continue
        with open(marker, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        n = int(meta['n_valid_windows'])
        windows = np.load(os.path.join(chunk_dir, 'windows.npz'))
        item = {
            'X_pst': load_chunk_array(role, token, 'X_pst', n),
            'X_rp': load_chunk_array(role, token, 'X_rp', n),
            'X_rp_full': np.unpackbits(
                load_chunk_array(role, token, 'X_rp_full', n),
                axis=-1, count=512, bitorder='big').astype(np.uint8, copy=False),
            'record_id': windows['record_id'],
            'window_id': windows['window_id'],
            'start_sample': windows['start_sample'],
            'end_sample': windows['end_sample'],
            'meta': meta
        }
        if role in ('train', 'val'):
            item['y'] = np.load(os.path.join(chunk_dir, 'y.npy'), mmap_mode='r')[:n]
        elif role == 'test':
            # 测试标签单独存放，不混入测试特征chunk。
            label_path = os.path.join(OUTPUT_DIR, 'target_test_labels', token + '.npy')
            if os.path.isfile(label_path):
                item['y_test_only'] = np.load(label_path, mmap_mode='r')[:n]
        yield item


# ==============================
# 5. 可视化（只用于源域Train/Val，不读取Target Test）
# ==============================

def visualize_feature_distribution(hyperparams):
    """仅抽取源域Train/Val的少量chunk进行描述性可视化，不访问Target Test。"""
    print("\n=== Visualizing source-domain Train/Val RP distributions ===")
    plt.figure(figsize=(15, 5))
    for role, label in [('train', 'Train (N15_F04)'), ('val', 'Validation (N15_F04)')]:
        role_dir = os.path.join(CHUNK_ROOT, role)
        sampled = []
        for token in sorted(os.listdir(role_dir)):
            chunk_dir = os.path.join(role_dir, token)
            marker = os.path.join(chunk_dir, 'complete.json')
            if not os.path.isfile(marker):
                continue
            with open(marker, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            arr = np.load(os.path.join(chunk_dir, 'X_rp.npy'), mmap_mode='r')
            n = min(20, int(meta['n_valid_windows']))
            sampled.append(np.asarray(arr[:n, 0], dtype=np.float32).reshape(-1))
            if sum(len(x) for x in sampled) >= 100 * 64 * 64:
                break
        if sampled:
            values = np.concatenate(sampled)[:100 * 64 * 64]
            plt.hist(values, bins=50, alpha=0.5, label=label, density=True)
    plt.title(f"Source RP Pixel Distribution (Scale 0, {hyperparams['RP_PERCENTAGES'][0]}%)")
    plt.xlabel('Pixel Value'); plt.ylabel('Density')
    plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, 'rp_distribution_train_val.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def save_final_dataset(role_results, hyperparams, split_manifest, failure_log):
    """保存chunk索引、审计信息和独立目标测试标签；不合并大数组。"""
    print("\n=== Saving chunked dataset index and audit files ===")
    os.makedirs(os.path.join(OUTPUT_DIR, 'target_test_labels'), exist_ok=True)

    # 将Target Test标签从特征chunk中分离保存；标签仅供最终评价阶段读取。
    for rec in split_manifest.loc[split_manifest['split'] == 'test'].to_dict('records'):
        token = rec['record_id'].split('REC_')[-1]
        chunk_dir = os.path.join(CHUNK_ROOT, 'test', token)
        marker = os.path.join(chunk_dir, 'complete.json')
        if not os.path.isfile(marker):
            raise RuntimeError(f"Missing completed target-test chunk: {rec['record_id']}")
        with open(marker, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        n = int(meta['n_valid_windows'])
        y_path = os.path.join(chunk_dir, 'y.npy')
        final_label_path = os.path.join(OUTPUT_DIR, 'target_test_labels', token + '.npy')
        if os.path.isfile(y_path):
            y = np.load(y_path, mmap_mode='r')[:n].copy()
            np.save(final_label_path, y)
            os.remove(y_path)  # 不把测试标签留在可被训练程序误读的test feature chunk中。
        elif not os.path.isfile(final_label_path):
            raise RuntimeError(f"Missing both temporary and separated test labels for {rec['record_id']}")

    summary_rows = []
    for role, result in role_results.items():
        for meta in result['chunks']:
            summary_rows.append({
                'split': role, 'record_id': meta['record_id'],
                'filename': meta['filename'], 'n_attempted_windows': meta['n_attempted_windows'],
                'n_valid_windows': meta['n_valid_windows'],
                'n_failed_windows': meta['n_failed_windows'],
                'chunk_dir': os.path.relpath(
                    _record_chunk_dir(role, {'record_token': meta['record_id'].split('REC_')[-1]}),
                    OUTPUT_DIR)
            })
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(OUTPUT_DIR, 'chunk_index.csv'), index=False, encoding='utf-8-sig')

    info = {
        'created_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'task': '4-Class Fault Diagnosis; N15_F04 -> N09_F10',
        'segment_length': hyperparams['SEGMENT_LENGTH'],
        'stride': hyperparams['STRIDE'],
        'num_classes': hyperparams['NUM_CLASSES'],
        'class_names': hyperparams['CLASS_NAMES'],
        'rp_percentages': hyperparams['RP_PERCENTAGES'],
        'pst_scales': hyperparams['MULTI_SCALE_PARAMS'],
        'pst_max_t': hyperparams['PST_MAX_T'],
        'feature_signature': _feature_signature(hyperparams),
        'rp_resize': 'nearest_edge_binary_v12',
        'train_windows': role_results['train']['n_valid_windows'],
        'val_windows': role_results['val']['n_valid_windows'],
        'adapt_windows': role_results['adapt']['n_valid_windows'],
        'test_windows': role_results['test']['n_valid_windows'],
        'train_source': 'N15_F04 (1500 RPM, 400N)',
        'val_source': 'N15_F04 (1500 RPM, 400N)',
        'adapt_source': 'N09_F10 (900 RPM, 1000N), unlabeled for DANN',
        'test_source': 'N09_F10 (900 RPM, 1000N), labels stored separately',
        'recording_level_split_verified': True,
        'window_cross_recording': False,
        'target_test_labels_separated': True,
        'DER_computed_in_preprocessing': False,
        'raw_512_binary_RP_saved_for_training_stage_DER': True,
        'raw_RP_storage': 'lossless np.packbits; unpack with np.unpackbits(axis=-1, count=512, bitorder=big)',
        'storage_format': 'record-wise .npy memmap chunks; use iter_role_chunks()'
    }

    if failure_log:
        pd.DataFrame(failure_log).to_csv(
            os.path.join(OUTPUT_DIR, 'feature_failure_log.csv'),
            index=False, encoding='utf-8-sig')
    else:
        pd.DataFrame(columns=['role', 'record_id', 'filename', 'window_id',
                              'start_sample', 'end_sample', 'class_id', 'error']).to_csv(
            os.path.join(OUTPUT_DIR, 'feature_failure_log.csv'),
            index=False, encoding='utf-8-sig')

    # 记录级互斥检查：只基于manifest，不加载任何窗口特征。
    ids = {role: set(split_manifest.loc[split_manifest['split'] == role, 'record_id'])
           for role in ['train', 'val', 'adapt', 'test']}
    roles = list(ids)
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            if ids[a] & ids[b]:
                raise RuntimeError(f"Recording leakage: {a} vs {b}")
    if ids['train'] | ids['val'] != set(split_manifest.loc[
            split_manifest['split'].isin(['train', 'val']), 'record_id']):
        raise RuntimeError('Source split manifest audit failed')
    info['recording_level_split_verified'] = True

    with open(os.path.join(OUTPUT_DIR, 'dataset_summary.txt'), 'w', encoding='utf-8') as f:
        f.write('PU BEARING DATASET SUMMARY (record-wise chunked storage)\n')
        f.write('=' * 68 + '\n')
        for k, v in info.items():
            f.write(f'{k}: {v}\n')
        f.write('\nTarget Adapt chunks contain no y labels.\n')
        f.write('Target Test labels are stored separately under target_test_labels/.\n')
        f.write('DER is not calculated in preprocessing. Full-resolution binary RP is retained for training-stage DER.\n')

    tmp = os.path.join(OUTPUT_DIR, 'dataset_info.tmp.json')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(OUTPUT_DIR, 'dataset_info.json'))
    print("\nSaved outputs:")
    for name in ['record_chunks/', 'chunk_index.csv', 'dataset_info.json',
                 'target_test_labels/', 'recording_split_manifest.csv',
                 'feature_failure_log.csv', 'dataset_summary.txt']:
        print(f"  {os.path.join(OUTPUT_DIR, name)}")


# ==============================
# 主流程
# ==============================

def main():
    print('=' * 72)
    print('PU Fault Diagnosis Preprocessing - Recording-level Leakage Control')
    print('N15_F04 (1500RPM, 400N) -> N09_F10 (900RPM, 1000N)')
    print('4 classes | 2048-point windows | stride 1024 | PST 3 scales | RP 15/25/35')
    print('Record-wise disk chunks | resumable | no DER calculation in preprocessing')
    print('=' * 72)

    # Invalidate readiness marker until all chunks and audits finish.
    ready = os.path.join(OUTPUT_DIR, "dataset_info.json")
    if os.path.exists(ready): os.remove(ready)
    recordings_n15, recordings_n09 = load_all_signals()
    split_records = split_recordings_by_role(recordings_n15, recordings_n09)
    hyperparams = determine_hyperparameters(split_records['train'])

    failure_log = []
    role_results = {}
    for role in ['train', 'val', 'adapt', 'test']:
        role_results[role] = extract_role_dataset(
            split_records[role], role, hyperparams, failure_log)
        # 每个role完成后立即落盘失败日志，Kernel意外退出也能保留已有记录。
        pd.DataFrame(failure_log).to_csv(
            os.path.join(OUTPUT_DIR, 'feature_failure_log.csv'),
            index=False, encoding='utf-8-sig')
        gc.collect()

    attempted_total = sum(x['n_attempted_windows'] for x in role_results.values())
    failed_total = sum(x['n_failed_windows'] for x in role_results.values())
    failure_rate = failed_total / max(attempted_total, 1)
    print(f"Feature extraction failures: {failed_total}/{attempted_total} ({failure_rate:.3%})")
    if failure_rate > FEATURE_FAILURE_RATE_LIMIT:
        raise RuntimeError(
            f"Overall feature failure rate {failure_rate:.3%} exceeds "
            f"limit {FEATURE_FAILURE_RATE_LIMIT:.3%}; inspect feature_failure_log.csv")

    visualize_feature_distribution(hyperparams)
    split_manifest = pd.read_csv(os.path.join(OUTPUT_DIR, 'recording_split_manifest.csv'))
    save_final_dataset(role_results, hyperparams, split_manifest, failure_log)

    print('\n' + '=' * 72)
    print('PREPROCESSING COMPLETED')
    print('Source Train/Val: MAT-recording-level disjoint; windows generated within each MAT.')
    print('Target Adapt/Test: MAT-recording-level disjoint; Adapt has no labels.')
    print('Target Test labels are stored separately from target-test feature chunks.')
    print('512x512 binary RP is saved for training-stage DER; preprocessing does not calculate DER.')
    print('Completed record chunks can be skipped automatically after Kernel restart.')
    print('=' * 72)


if __name__ == '__main__':
    main()
