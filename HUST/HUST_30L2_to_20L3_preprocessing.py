# -*- coding: utf-8 -*-
"""HUST 30Hz-L2 -> 20Hz-L3, manuscript-aligned final disk chunks.
Single TXT per class/condition: first six timestamp blocks for Train/Adapt, last two for Val/Test.
Multiple TXT per class/condition: whole-file partition, then window within timestamp blocks.
No DER calculation in preprocessing. Full RP is losslessly packed.
"""
import os, re, json, hashlib, gc, random
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from pyts.image import RecurrencePlot
from skimage.transform import resize
from joblib import dump
import matplotlib.pyplot as plt
from tqdm import tqdm

DATA_ROOT = os.environ.get('HUST_DATA_ROOT', str(Path('data') / 'HUST'))
SOURCE_FOLDER = os.environ.get('HUST_SOURCE_FOLDER', '20Hz-L3T30Hz-L2')
OUTPUT_DIR = os.environ.get('HUST_OUTPUT_DIR', 'processed_datasets_HUST_30L2_20L3_FINAL_tau3_11_20_RP152535_RP256')
CHUNK_ROOT = os.path.join(OUTPUT_DIR, 'record_chunks')
RESUME_ENABLED = True
FS = 25600.0  # verified against the timestamps of every block
BLOCK_SIZE = 32768
BLOCK_COUNT = 8
SEGMENT_LENGTH = 1024
STRIDE = 512
MAX_M = 7
RP_SIZE = 64
RANDOM_STATE = 42
SOURCE_VAL_FRACTION = 0.25
TARGET_ADAPT_FRACTION = 0.75
SOURCE_HZ, TARGET_HZ = 30, 20
SOURCE_LOAD, TARGET_LOAD = 2, 3
CHANNEL_INDEX = 1  # original reader: parts[channel_index + 1], third column
RP_PERCENTAGES_FIXED = [15, 25, 35]
PST_SCALE_PARAMS = [{'m':3,'tau':3}, {'m':5,'tau':11}, {'m':7,'tau':20}]
# Common valid reconstruction length; no temporal padding.
PST_MAX_T_FIXED = min(SEGMENT_LENGTH-(s['m']-1)*s['tau'] for s in PST_SCALE_PARAMS)  # 904
RP_DOWN_FACTOR = max(1, SEGMENT_LENGTH // 256)
RP_FULL_SIZE = len(range(0, SEGMENT_LENGTH, RP_DOWN_FACTOR))
FEATURE_FAILURE_RATE_LIMIT = 0.005
# Optional embargo in raw samples around single-record split; default preserves original protocol.
BOUNDARY_GAP = 0
CLASS_NAMES = ['Health', 'Missing Tooth', 'Broken Tooth']
CLASS_PREFIX = ['H','M','B']
NUM_CLASSES = len(CLASS_NAMES)
ROLES = ('train','val','adapt','test')
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


def natural_key(s):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', str(s))]


def load_txt_signal(filepath, channel_index=CHANNEL_INDEX):
    """Keep original HUST channel; reject invalid rows once numerical data have started."""
    global FS
    values = []
    timestamps = []
    started = False
    with open(filepath, 'r', encoding='utf-8-sig', errors='replace') as f:
        for line_no, line in enumerate(f, 1):
            if 'Time (seconds) and Data Channels' in line:
                
                if started: raise ValueError(f"{filepath}: unexpected repeated header")
                continue
            parts = line.split()
            if not parts:
                continue
            try:
                if len(parts) < 5: raise ValueError('fewer than five columns')
                timestamp = float(parts[0])
                if not np.isfinite(timestamp): raise ValueError('non-finite time')
                val = float(parts[channel_index + 1])
                if not np.isfinite(val): raise ValueError('non-finite vibration')
            except (ValueError, IndexError) as exc:
                if started:
                    raise ValueError(f'{filepath}:{line_no}: invalid data row') from exc
                continue
            values.append(val); timestamps.append(timestamp); started = True
    signal = np.asarray(values, dtype=np.float64)
    if signal.size < SEGMENT_LENGTH:
        raise ValueError(f'{filepath}: insufficient vibration samples: {signal.size}')
    timestamps = np.asarray(timestamps, dtype=np.float64)
    dt = np.diff(timestamps)
    if np.any(dt == 0):
        raise ValueError(f'{filepath}: duplicate timestamps')
    boundaries = np.r_[0, np.flatnonzero(dt < 0) + 1, len(signal)]
    if len(boundaries) != BLOCK_COUNT + 1 or not np.all(np.diff(boundaries) == BLOCK_SIZE):
        raise ValueError(f'{filepath}: unexpected timestamp block lengths: {np.diff(boundaries)}')
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        local = np.diff(timestamps[lo:hi])
        measured = (timestamps[hi-1]-timestamps[lo])/(hi-lo-1)
        if not np.isclose(measured, 1/FS, rtol=0.002) or not np.allclose(local, 1/FS, rtol=0.12, atol=2e-7):
            raise ValueError(f'{filepath}: irregular sampling in block {lo}:{hi}')
    print(f'{filepath}: verified {BLOCK_COUNT} x {BLOCK_SIZE}, Fs={FS:g} Hz')
    return signal


def discover_and_split():
    folder = Path(DATA_ROOT) / SOURCE_FOLDER
    if not folder.is_dir(): raise FileNotFoundError(folder)
    splits = {r:[] for r in ROLES}
    seen_hashes = set()
    seen_block_hashes = set()
    for domain, speed, load, roles, ratio in [
        ('source', SOURCE_HZ, SOURCE_LOAD, ('train','val'), 1-SOURCE_VAL_FRACTION),
        ('target', TARGET_HZ, TARGET_LOAD, ('adapt','test'), TARGET_ADAPT_FRACTION)]:
        for c, prefix in enumerate(CLASS_PREFIX):
            files = sorted([x for x in folder.iterdir() if x.is_file() and x.name.startswith(prefix)
                            and x.name.endswith(f'_{speed}_{load}.txt')], key=lambda x:natural_key(x.name))
            if not files: raise FileNotFoundError(f'{folder}: missing {prefix}_{speed}_{load}.txt')
            records=[]
            for file in files:
                signal=load_txt_signal(file)
                digest=hashlib.sha256(signal.tobytes()).hexdigest()
                if digest in seen_hashes: raise RuntimeError(f'Duplicate vibration record: {file}')
                seen_hashes.add(digest)
                for lo in range(0, len(signal), BLOCK_SIZE):
                    block_hash = hashlib.sha256(signal[lo:lo+BLOCK_SIZE].tobytes()).hexdigest()
                    if block_hash in seen_block_hashes:
                        raise RuntimeError(f'Duplicate vibration block: {file}, start={lo}')
                    seen_block_hashes.add(block_hash)
                records.append(dict(domain=domain, prefix=prefix, filename=file.name, filepath=str(file.resolve()),
                                    class_id=c, label_name=CLASS_NAMES[c], raw_record_id=digest,
                                    raw_length=len(signal)))
                del signal
            def add(rec, role, start, end, mode):
                if end-start < SEGMENT_LENGTH: raise ValueError(f'Insufficient samples: {rec["filename"]} {role}')
                token=hashlib.sha256(f'{rec["raw_record_id"]}|{role}|{start}|{end}'.encode()).hexdigest()[:24]
                splits[role].append(dict(rec, role=role, start_sample=start, end_sample=end,
                                        split_mode=mode, record_token=token, record_id=f'{domain}|REC_{token}'))
            if len(records)==1:
                rec=records[0]
                k=max(1,min(BLOCK_COUNT-1,int(round(BLOCK_COUNT*ratio))))
                for i in range(BLOCK_COUNT):
                    add(rec,roles[int(i>=k)],i*BLOCK_SIZE,(i+1)*BLOCK_SIZE,'timestamp_block')
            else:
                k=max(1,min(len(records)-1,int(round(len(records)*ratio))))
                for i,rec in enumerate(records):
                    for j in range(BLOCK_COUNT):
                        add(rec,roles[int(i>=k)],j*BLOCK_SIZE,(j+1)*BLOCK_SIZE,'whole_record')
    audit_splits(splits)
    return splits


def audit_splits(splits):
    all_rows=[r for rows in splits.values() for r in rows]
    if len({r['record_id'] for r in all_rows}) != len(all_rows): raise RuntimeError('Duplicate block ID')
    for r in all_rows:
        if r['start_sample'] % BLOCK_SIZE or r['end_sample'] - r['start_sample'] != BLOCK_SIZE:
            raise RuntimeError('Invalid timestamp-block boundaries')
    for i,a in enumerate(all_rows):
        for b in all_rows[i+1:]:
            if a['raw_record_id']==b['raw_record_id'] and a['role']!=b['role']:
                if max(a['start_sample'],b['start_sample']) < min(a['end_sample'],b['end_sample']):
                    raise RuntimeError('Cross-subset raw sample overlap')
    for role,rows in splits.items():
        if {r['class_id'] for r in rows} != set(range(NUM_CLASSES)): raise RuntimeError(f'Missing class in {role}')
        print(f'{role}: {len(rows)} blocks, {len({r["raw_record_id"] for r in rows})} original files')


def determine_hyperparameters():
    h=dict(PST_MAX_T=PST_MAX_T_FIXED, RP_PERCENTAGES=RP_PERCENTAGES_FIXED.copy(),
           MULTI_SCALE_PARAMS=[x.copy() for x in PST_SCALE_PARAMS], SEGMENT_LENGTH=SEGMENT_LENGTH,
           STRIDE=STRIDE, MAX_M=MAX_M, RP_SIZE=RP_SIZE, FS=FS, NUM_CLASSES=NUM_CLASSES,
           CLASS_NAMES=CLASS_NAMES, RANDOM_STATE=RANDOM_STATE, RP_FULL_SIZE=RP_FULL_SIZE,
           RP_DOWN_FACTOR=RP_DOWN_FACTOR, CHANNEL_INDEX=CHANNEL_INDEX,
           SOURCE_RPM=SOURCE_HZ*60, TARGET_RPM=TARGET_HZ*60, SOURCE_HZ=SOURCE_HZ, TARGET_HZ=TARGET_HZ,
           RPM_TRAIN=SOURCE_HZ*60, RPM_TEST=TARGET_HZ*60, SOURCE_LOAD=SOURCE_LOAD,
           TARGET_LOAD=TARGET_LOAD, LOAD_TRAIN=SOURCE_LOAD, LOAD_TEST=TARGET_LOAD,
           TARGET_TRAIN_RATIO=TARGET_ADAPT_FRACTION, SOURCE_VAL_FRACTION=SOURCE_VAL_FRACTION,
           SOURCE_CONDITION='30Hz,L2', TARGET_CONDITION='20Hz,L3')
    dump(h,os.path.join(OUTPUT_DIR,'feature_hyperparams.joblib'))
    return h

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
        if expected_role == 'test' and not os.path.isfile(os.path.join(OUTPUT_DIR,'target_test_labels', expected_record_id.split('REC_')[-1]+'.npy')):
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
        'RP_FULL_SIZE': hyperparams['RP_FULL_SIZE'],
        'RP_DOWN_FACTOR': hyperparams['RP_DOWN_FACTOR'],
        'CHANNEL_INDEX': hyperparams['CHANNEL_INDEX'],
        'schema': 'HUST_V13', 'timestamp_block_size': BLOCK_SIZE, 'timestamp_block_count': BLOCK_COUNT, 'rp_resize': 'nearest_edge_binary_v12', 'FS': FS
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode('utf-8')).hexdigest()


def extract_record_to_chunk(recording, role, hyperparams, failure_log):
    """一次只处理一个TXT记录或时间块；每个窗口直接写入磁盘memmap，不在RAM累计整条记录特征。"""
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

    signal = load_txt_signal(recording['filepath'])
    if hashlib.sha256(signal.tobytes()).hexdigest() != recording['raw_record_id']:
        raise RuntimeError('Raw record changed after split')
    offset = recording['start_sample']
    signal = signal[offset:recording['end_sample']]
    starts = segment_signal(signal, hyperparams['SEGMENT_LENGTH'], hyperparams['STRIDE'])
    if not starts:
        raise ValueError(f"No windows in recording {recording['record_id']}")

    n_max = len(starts)
    pst_shape = (n_max, len(hyperparams['MULTI_SCALE_PARAMS']),
                 hyperparams['PST_MAX_T'], hyperparams['MAX_M'])
    rp_shape = (n_max, len(hyperparams['RP_PERCENTAGES']),
                hyperparams['RP_SIZE'], hyperparams['RP_SIZE'])
    # 无损bit-pack：每行二值像素按8位压缩，磁盘占用约降为1/8。
    rp_full_shape = (n_max, len(hyperparams['RP_PERCENTAGES']), hyperparams['RP_FULL_SIZE'], (hyperparams['RP_FULL_SIZE']+7)//8)

    X_pst = np.lib.format.open_memmap(os.path.join(chunk_dir, 'X_pst.npy'),
                                      mode='w+', dtype=np.float32, shape=pst_shape)
    X_rp = np.lib.format.open_memmap(os.path.join(chunk_dir, 'X_rp.npy'),
                                     mode='w+', dtype=np.float32, shape=rp_shape)
    X_rp_full = np.lib.format.open_memmap(os.path.join(chunk_dir, 'X_rp_full.npy'),
                                          mode='w+', dtype=np.uint8, shape=rp_full_shape)
    y_mem = None
    if role in ('train','val'):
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
                seg_down = seg[::hyperparams['RP_DOWN_FACTOR']]

                pst_scales = []
                for params in hyperparams['MULTI_SCALE_PARAMS']:
                    pst = phase_space_reconstruction(seg, params['m'], params['tau'])
                    if pst.shape[0] < hyperparams['PST_MAX_T']:
                        raise RuntimeError('PST shorter than common valid length')
                    pst = pst[:hyperparams['PST_MAX_T']]
                    if pst.shape[1] < hyperparams['MAX_M']:
                        pad_f = np.zeros(
                            (pst.shape[0], hyperparams['MAX_M'] - pst.shape[1]),
                            dtype=np.float32)
                        pst = np.hstack([pst, pad_f])
                    pst_scales.append(pst.astype(np.float32, copy=False))

                rp_scales, rp_full_scales = [], []
                for rp_gen in rp_generators:
                    rp_full = rp_gen.transform(seg_down.reshape(1, -1))[0]
                    if rp_full.shape != (hyperparams['RP_FULL_SIZE'],)*2:
                        raise RuntimeError(f"Unexpected full RP shape, got {rp_full.shape}")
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
                if y_mem is not None:
                    y_mem[len(valid_starts)] = int(recording['class_id'])
                valid_starts.append(start + offset)
                valid_window_ids.append(window_id)
                valid_ends.append(start + offset + hyperparams['SEGMENT_LENGTH'])

                # 及时释放当前窗口的中间矩阵。
                del seg, seg_down, pst_scales, rp_scales, rp_full_scales
            except Exception as exc:
                item = {
                    'role': role,
                    'record_id': recording['record_id'],
                    'filename': recording['filename'],
                    'window_id': window_id,
                    'start_sample': start + offset,
                    'end_sample': start + offset + hyperparams['SEGMENT_LENGTH'],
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
            'prefix': recording['prefix'] if role in ('train','val') else '',
            'raw_record_id': recording['raw_record_id'],
            'start_sample': recording['start_sample'],
            'end_sample': recording['end_sample'],
            'split_mode': recording['split_mode'],
            'n_attempted_windows': n_max,
            'n_valid_windows': n_valid,
            'n_failed_windows': len(local_failures),
            'include_label': include_label,
            'feature_signature': _feature_signature(hyperparams),
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        if role == 'test':
            np.save(os.path.join(OUTPUT_DIR,'target_test_labels', recording['record_token']+'.npy'), np.full(n_valid, recording['class_id'], dtype=np.int64))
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



def main():
    global FS
    FS = 25600.0  # verified HUST sampling frequency; required by timestamp audit
    os.makedirs(CHUNK_ROOT, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR,'target_test_labels'), exist_ok=True)
    # Completion status is removed before rerun, so interrupted runs are not mistaken for ready data.
    ready=Path(OUTPUT_DIR)/'dataset_info.json'
    if ready.exists(): ready.unlink()
    splits=discover_and_split()
    h=determine_hyperparameters()
    manifest=[]
    for role, rows in splits.items():
        for r in rows:
            manifest.append(dict(split=role, domain=r['domain'], filename=r['filename'],
                record_id=r['record_id'], raw_record_id=r['raw_record_id'], start_sample=r['start_sample'],
                end_sample=r['end_sample'], split_mode=r['split_mode'],
                class_id=r['class_id'] if role in ('train','val') else None))
    pd.DataFrame(manifest).to_csv(Path(OUTPUT_DIR)/'recording_split_manifest.csv',index=False)
    # Refuse stale chunks: training loaders may enumerate all directories in each role.
    for role,rows in splits.items():
        d=Path(CHUNK_ROOT)/role
        expected={r['record_token'] for r in rows}
        if d.exists():
            stale=[x.name for x in d.iterdir() if x.is_dir() and x.name not in expected]
            if stale: raise RuntimeError(f'Stale chunks in {d}: {stale}; use a new OUTPUT_DIR or move stale chunks')
    failures=[]; results={}; index=[]; counts=[]
    for role in ROLES:
        results[role]=extract_role_dataset(splits[role],role,h,failures)
        for rec,meta in zip(splits[role],results[role]['chunks']):
            d=Path(_record_chunk_dir(role,rec)); n=int(meta['n_valid_windows'])
            with np.load(d/'windows.npz',allow_pickle=False) as w:
                a=w['start_sample']; b=w['end_sample']
                assert len(a)==len(b)==n and np.all(a>=rec['start_sample']) and np.all(b<=rec['end_sample'])
                assert np.all(b-a==SEGMENT_LENGTH) and np.all((a-rec['start_sample'])%STRIDE==0)
                assert len(np.unique(a))==n and np.all(w['record_id']==rec['record_id'])
            for key,tail in [('X_pst',(3,PST_MAX_T_FIXED,MAX_M)),('X_rp',(3,RP_SIZE,RP_SIZE)),
                             ('X_rp_full',(3,RP_FULL_SIZE,(RP_FULL_SIZE+7)//8))]:
                arr=np.load(d/(key+'.npy'),mmap_mode='r',allow_pickle=False)
                assert arr.shape[0]>=n and arr.shape[1:]==tail
                del arr
            if role in ('adapt','test'): assert not (d/'y.npy').exists()
            if role in ('train','val','test'):
                path=d/'y.npy' if role!='test' else Path(OUTPUT_DIR)/'target_test_labels'/(rec['record_token']+'.npy')
                y=np.load(path,mmap_mode='r',allow_pickle=False)[:n]
                assert len(y)==n and np.all(y==rec['class_id'])
            index.append(dict(split=role,record_id=rec['record_id'],raw_record_id=rec['raw_record_id'],
                filename=rec['filename'],start_sample=rec['start_sample'],end_sample=rec['end_sample'],
                split_mode=rec['split_mode'],n_attempted_windows=meta['n_attempted_windows'],
                n_valid_windows=n,n_failed_windows=meta['n_failed_windows'],chunk_dir=os.path.relpath(d,OUTPUT_DIR)))
            counts.append(dict(split=role,class_id=rec['class_id'] if role!='adapt' else -1,n_windows=n))
        pd.DataFrame(failures,columns=['role','record_id','filename','window_id','start_sample','end_sample','class_id','error']).to_csv(Path(OUTPUT_DIR)/'feature_failure_log.csv',index=False)
    attempted=sum(r['n_attempted_windows'] for r in results.values())
    failed=sum(r['n_failed_windows'] for r in results.values())
    if failed/max(attempted,1)>FEATURE_FAILURE_RATE_LIMIT: raise RuntimeError('Feature failure rate exceeds limit')
    audit_splits(splits)
    pd.DataFrame(index).to_csv(Path(OUTPUT_DIR)/'chunk_index.csv',index=False)
    pd.DataFrame(counts).groupby(['split','class_id'],as_index=False).n_windows.sum().to_csv(Path(OUTPUT_DIR)/'dataset_summary_by_split_class.csv',index=False)
    info=dict(feature_signature=_feature_signature(h),rp_resize='nearest_edge_binary_v12',task='HUST 30Hz-L2 -> 20Hz-L3',num_classes=NUM_CLASSES,class_names=CLASS_NAMES,
        segment_length=SEGMENT_LENGTH,stride=STRIDE,fs=FS,pst_max_t=PST_MAX_T_FIXED,
        rp_percentages=RP_PERCENTAGES_FIXED,pst_scales=PST_SCALE_PARAMS,rp_full_size=RP_FULL_SIZE,
        source_val_fraction=SOURCE_VAL_FRACTION,target_adapt_fraction=TARGET_ADAPT_FRACTION,
        timestamp_block_size=BLOCK_SIZE,timestamp_block_count=BLOCK_COUNT,window_cross_timestamp_block=False,
        raw_sample_overlap_verified_absent=True,recording_level_split_verified=all(r['split_mode']=='whole_record' for rows in splits.values() for r in rows),
        split_modes=sorted({r['split_mode'] for rows in splits.values() for r in rows}),boundary_gap=BOUNDARY_GAP,
        target_test_labels_separated=True,DER_computed_in_preprocessing=False,window_cross_recording=False,
        raw_RP_storage=f'np.packbits(axis=-1, bitorder=big); unpack count={RP_FULL_SIZE}',
        train_source='30Hz,L2',val_source='30Hz,L2',adapt_source='20Hz,L3',test_source='20Hz,L3',
        **{role+'_windows':results[role]['n_valid_windows'] for role in ROLES})
    (Path(OUTPUT_DIR)/'dataset_summary.txt').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    ready.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False,indent=2))
    print('PREPROCESSING COMPLETED')

if __name__=='__main__':
    main()
