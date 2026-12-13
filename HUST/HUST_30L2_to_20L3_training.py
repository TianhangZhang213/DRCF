# -*- coding: utf-8 -*-
"""HUST 30Hz-L2 -> 20Hz-L3 chunked training script.
Based on the submitted 3-scale MACF-DANN-SupCon network.
Key safeguards: chunked disk loading; DANN uses unlabeled Target Adapt only;
Target Test is loaded only after training; no TTA; DER_line is computed from
256x256 packed binary RP, not from resized 64x64 CNN images.
"""
import os, json, time, gc, random, hashlib, argparse
import pandas as pd
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from torch.autograd import Function

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = os.environ.get('HUST_OUTPUT_DIR', 'processed_datasets_HUST_30L2_20L3_FINAL_tau3_11_20_RP152535_RP256')
CHUNK_ROOT = os.path.join(OUTPUT_DIR, 'record_chunks')
TEST_LABEL_DIR = os.path.join(OUTPUT_DIR, 'target_test_labels')
RESULTS_DIR = 'results_DRCF_HUST_30L2_20L3_FINAL_tau3_11_20_RP152535_RP256'
os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 150
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 30
GRAD_CLIP = 1.0
REDUCE_LR_PATIENCE = 8
REDUCE_LR_FACTOR = 0.5
NUM_WORKERS = 2
RANDOM_SEEDS = [1,7, 24, 124,999]
NUM_RUNS = len(RANDOM_SEEDS)

RPM_TRAIN, RPM_TEST = 1800.0, 1200.0
LOAD_TRAIN, LOAD_TEST = 2, 3
FS = None  # assigned from audited dataset_info.json before model initialization
PERIOD_FACTORS = [0.8, 1.2, 1.0]

def initial_period_samples():
    if FS != 25600.0:
        raise RuntimeError("Sampling rate must be verified by preprocessing")
    return [factor * FS / (RPM_TRAIN / 60.0) for factor in PERIOD_FACTORS]
CLASS_NAMES = ['Health', 'Missing Tooth', 'Broken Tooth']
NUM_CLASSES = 3

SUPCON_TEMPERATURE = 0.2
SUPCON_WEIGHT = 0.1
DANN_START_EPOCH = 5
DANN_MAX_ALPHA = 1.0
DANN_RAMPUP_EPOCHS = 30

# V11: same DER_line and checkpoint protocol as HUST V11.
MIN_SELECTION_EPOCH = DANN_START_EPOCH + DANN_RAMPUP_EPOCHS + 1
RP_FULL_SIZE = 256
THEILER_W = 8
MIN_DER_LINE = 3
DER_EPS = 1e-12

# ==============================
# 核心组件 (3尺度适配修改，其余逻辑保留)
# ==============================
# 1. 梯度反转层 (GRL) - DANN核心 (无修改)
class GradientReverseLayer(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

def grad_reverse(x, alpha=1.0):
    return GradientReverseLayer.apply(x, alpha)

# 2. 监督对比损失 (SupCon Loss) - 通用 (无修改)
class SupConLoss(nn.Module):
    """监督对比学习损失函数 - 通用"""
    def __init__(self, temperature=0.3):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features: [batch_size, feature_dim]
        labels: [batch_size]
        """
        device = features.device
        batch_size = features.shape[0]
        
        # L2归一化特征
        features = nn.functional.normalize(features, dim=1)
        
        # 创建标签掩码: 1 if labels[i] == labels[j], else 0
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        
        # 计算相似度矩阵
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )
        
        # 数值稳定性处理
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 排除自身对比
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # 计算概率
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # 计算正样本对的平均对数概率
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        
        # 损失是负的平均对数概率
        loss = -mean_log_prob_pos.mean()
        return loss

# 3. 多尺度物理位置编码 (★ 修改：适配3个尺度，替换原SingleScale PE)
class MultiScalePeriodicPE(nn.Module):
    def __init__(self, seq_len=1000, embed_dim=7, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        
        # 为每个尺度独立设置PE层，保持HUST齿轮箱特征
        self.pe_layers = nn.ModuleList([
            self._create_single_pe_layer(seq_len, embed_dim) for _ in range(num_scales)
        ])

    def _create_single_pe_layer(self, seq_len, embed_dim):
        """创建单个尺度的位置编码层，HUST源域周期初始化"""
        class SingleScalePE(nn.Module):
            def __init__(self, seq_len, embed_dim):
                super().__init__()
                # 源域名义轴周期初始化，不是齿轮啮合周期
                init_periods = torch.tensor(initial_period_samples(), dtype=torch.float32)
                self.log_periods = nn.Parameter(torch.log(init_periods))
                self.phase = nn.Parameter(torch.zeros(3))
                self.weights = nn.Parameter(torch.ones(3) / 3)
                self.scale = nn.Parameter(torch.ones(1))
                
            def forward(self, x):
                B, S, D = x.shape
                t = torch.arange(S, device=x.device).float().view(1, S, 1)
                pe = torch.zeros(B, S, D, device=x.device)
                
                for i in range(3):
                    period = torch.exp(self.log_periods[i])
                    wave = torch.sin(2 * np.pi * t / period + self.phase[i])
                    weighted_wave = self.weights[i] * wave.expand(B, S, D)
                    pe += weighted_wave
                    
                pe = pe * self.scale
                return x + pe
        
        return SingleScalePE(seq_len, embed_dim)
    
    def forward(self, x):
        # x: [B, 3, T, D] - 3尺度输入，遍历每个尺度独立处理
        scaled_outputs = []
        for i in range(self.num_scales):
            xi = x[:, i]  # 提取单个尺度: [B, T, D]
            scaled_outputs.append(self.pe_layers[i](xi))
        return torch.stack(scaled_outputs, dim=1)  # 拼接回3尺度: [B, 3, T, D]

# 4. DER_line由256x256原始二值RP预先计算后传入模型；不再从64x64缩放图计算

# 5. 物理门控 (无修改，兼容3尺度特征融合结果)
class PhysicsInformedGate(nn.Module):
    def __init__(self, feature_dim=128):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(feature_dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, feature_dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, f_pst, f_rp, der, diagnostics=False):
        # 计算能量比
        pst_energy = torch.norm(f_pst, dim=1, keepdim=True)
        rp_energy = torch.norm(f_rp, dim=1, keepdim=True) + 1e-8
        energy_ratio = pst_energy / rp_energy
        
        # 增强DER信号
        enhanced_der = der * energy_ratio
        
        # 生成调制门控
        gate_input = torch.cat([enhanced_der, f_pst], dim=1)
        gate = self.gate_net(gate_input)
        
        # 应用门控
        f_rp_weighted = f_rp * gate
        f_rp_norm = self.norm(f_rp_weighted)
        fused = torch.cat([f_pst, f_rp_norm], dim=1)
        if diagnostics:
            return fused, dict(rho=der, eta=energy_ratio, gamma=enhanced_der, gate=gate, gate_mean=gate.mean(1,keepdim=True), f_pst=f_pst, f_rp=f_rp, f_rp_weighted=f_rp_weighted, f_rp_norm=f_rp_norm, fused=fused)
        return fused

# ==============================
# 模型定义 (★ 3尺度适配修改，MACF + DANN + SupCon 核心逻辑保留)
# ==============================
class RPStream_MACF_3Scales(nn.Module):
    """Recurrence Plot特征提取流 (3尺度适配)"""
    def __init__(self, num_channels=3, rp_size=64):
        super().__init__()
        # 输入通道数=3（对应3尺度），其余结构与原代码1一致
        self.features = nn.Sequential(
            nn.Conv2d(num_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(256, 128)
        )
        
    def forward(self, x, der_line):
        # x: [B,3,64,64] CNN输入；der_line: [B,1]，由256x256原始二值RP计算
        feat_map = self.features(x)
        f_rp = self.classifier(feat_map)
        return f_rp, der_line

class PSTStream_MACF_3Scales(nn.Module):
    """物理感知时频特征提取流 (3尺度适配)"""
    def __init__(self, pst_max_t=1000, max_m=7, hidden_dim=64, num_layers=2, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        # 替换为3尺度位置编码层
        self.pe_layer = MultiScalePeriodicPE(seq_len=pst_max_t, embed_dim=max_m, num_scales=num_scales)
        self.bilstm = nn.LSTM(max_m, hidden_dim, num_layers, batch_first=True, bidirectional=True, dropout=0.5)
        # 全连接层输入维度适配：3个尺度 × BiLSTM输出维度 (hidden_dim*2)
        self.fc = nn.Linear(hidden_dim * 2 * self.num_scales, 128)
        self.dropout = nn.Dropout(0.6)
        
    def forward(self, x):
        # x shape: [B, 3, T, D] - 3尺度PST输入
        B, S, T, D = x.shape
        
        # 通道归一化 (每个样本，保留原逻辑)
        x_flat = x.reshape(B, -1)
        mean = x_flat.mean(dim=1, keepdim=True)
        std = x_flat.std(dim=1, keepdim=True) + 1e-8
        x = ((x_flat - mean) / std).reshape(B, S, T, D)
        
        # 应用多尺度位置编码
        x = self.pe_layer(x)
        
        # 对每个尺度独立进行BiLSTM处理
        scale_features = []
        for i in range(self.num_scales):
            xi = x[:, i]  # 提取单个尺度: [B, T, D]
            out, _ = self.bilstm(xi)
            scale_features.append(torch.mean(out, dim=1))  # 时序平均: [B, hidden_dim*2]
        
        # 拼接3个尺度的特征
        fused_scales = torch.cat(scale_features, dim=1)  # [B, hidden_dim*2*3]
        
        # 全连接层映射到128维，与原代码1输出维度一致
        feat = self.dropout(fused_scales)
        return self.fc(feat)

class MACFNet_DANN_SupCon_3Scales(nn.Module):
    """MACF + DANN + SupCon 集成模型 (3尺度适配) - HUST适配版"""
    def __init__(self, num_classes=4, pst_max_t=1000, max_m=7, rp_size=64, num_scales=3):
        super().__init__()
        # 3尺度特征提取器 (替换原单尺度提取器)
        self.pst_stream = PSTStream_MACF_3Scales(pst_max_t, max_m, num_scales=num_scales)
        self.rp_stream = RPStream_MACF_3Scales(rp_size=rp_size)
        self.modulation_fusion = PhysicsInformedGate(feature_dim=128)
        
        # 故障分类器 (无修改，保持原结构)
        self.classifier = nn.Sequential(
            nn.Linear(128 * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # 域判别器 (DANN 核心组件，无修改)
        self.domain_classifier = nn.Sequential(
            nn.Linear(128 * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 2) # 0: Source, 1: Target
        )
        
    def forward(self, pst, rp, der_line, alpha=1.0):
        # 1. 提取3尺度特征 (输出维度与原单尺度一致：[B, 128])
        f_pst = self.pst_stream(pst) # [B, 128]
        f_rp, der = self.rp_stream(rp, der_line) # [B, 128], [B, 1]
        
        # 2. 特征融合 (无修改，兼容3尺度特征输出)
        features = self.modulation_fusion(f_pst, f_rp, der) # [B, 256]
        
        # 3. 故障分类 (无修改)
        class_output = self.classifier(features) # [B, num_classes]
        
        # 4. 域对抗 (梯度反转，无修改)
        reverse_features = grad_reverse(features, alpha)
        domain_output = self.domain_classifier(reverse_features) # [B, 2]
        
        # 5. 返回用于SupCon的特征 (无修改)
        return class_output, features, domain_output



def _feature_signature():
    return f'N{RP_FULL_SIZE}_W{THEILER_W}_L{MIN_DER_LINE}_sq_upper_v1'


def _completed_chunks(role):
    info = json.loads((Path(OUTPUT_DIR)/'dataset_info.json').read_text())
    index = pd.read_csv(Path(OUTPUT_DIR)/'chunk_index.csv')
    manifest = pd.read_csv(Path(OUTPUT_DIR)/'recording_split_manifest.csv')
    if manifest.record_id.duplicated().any() or index.record_id.duplicated().any():
        raise RuntimeError('Duplicate recording IDs')
    if set(manifest.split) != {'train','val','adapt','test'} or set(index.split) != set(manifest.split):
        raise RuntimeError('Missing or unexpected split')
    if ((manifest.start_sample % 32768 != 0) | (manifest.end_sample - manifest.start_sample != 32768)).any():
        raise RuntimeError('Invalid timestamp block boundaries')
    for _, group in manifest.groupby('raw_record_id'):
        rr = group.to_dict('records')
        for i, x in enumerate(rr):
            for y in rr[i+1:]:
                if x['split'] != y['split'] and max(x['start_sample'],y['start_sample']) < min(x['end_sample'],y['end_sample']):
                    raise RuntimeError('Cross-subset raw sample overlap')
    for r in ('train','val','adapt','test'):
        if set(manifest.loc[manifest.split==r,'record_id']) != set(index.loc[index.split==r,'record_id']):
            raise RuntimeError(f'Manifest/index mismatch: {r}')
    rows=[]
    for rec in sorted(index[index.split==role].to_dict('records'),key=lambda x:x['record_id']):
        token=rec['record_id'].split('REC_')[-1]
        d=Path(CHUNK_ROOT)/role/token
        meta=json.loads((d/'complete.json').read_text())
        n=int(meta['n_valid_windows'])
        if (meta['record_id']!=rec['record_id'] or meta['role']!=role or meta['feature_signature']!=info['feature_signature'] or n!=int(rec['n_valid_windows']) or n<=0):
            raise RuntimeError(f'Invalid chunk: {d}')
        for name,shape in [('X_pst',(3,904,7)),('X_rp',(3,64,64)),('X_rp_full',(3,256,32))]:
            a=np.load(d/(name+'.npy'),mmap_mode='r')
            if a.shape[0]<n or a.shape[1:]!=shape: raise RuntimeError(f'Invalid shape: {d}/{name}')
        with np.load(d/'windows.npz') as w:
            if len(w['window_id'])!=n or not np.all(w['record_id']==rec['record_id']): raise RuntimeError(f'Invalid window index: {d}')
            starts, ends = w['start_sample'], w['end_sample']
            if len(starts)!=n or len(ends)!=n or np.any(starts<rec['start_sample']) or np.any(ends>rec['end_sample']) or np.any(ends-starts!=1024) or len(np.unique(starts))!=n:
                raise RuntimeError(f'Invalid raw window bounds: {d}')
        if role in ('train','val'):
            if len(np.load(d/'y.npy',mmap_mode='r'))<n: raise RuntimeError('Missing source labels')
        if role in ('adapt','test') and (d/'y.npy').exists(): raise RuntimeError('Unexpected target labels in chunk')
        if role=='test' and len(np.load(Path(TEST_LABEL_DIR)/(token+'.npy'),mmap_mode='r'))!=n: raise RuntimeError('Test label mismatch')
        rows.append((token,n,meta))
    if sum(x[1] for x in rows)!=info[role+'_windows']: raise RuntimeError('Window count mismatch')
    return rows


def der_line_per_scale(binary, w=THEILER_W, min_line=MIN_DER_LINE):
    """PU Group E: squared contiguous diagonal-run lengths / (Lmax * Eoff).
    Input: [..., N, N] binary RP; output: [...] per-scale scores.
    Only upper diagonals with offset > W; denominator includes ALL their ones.
    Vectorized across samples/scales, with independent run boundaries per diagonal.
    """
    binary = np.asarray(binary)
    n = binary.shape[-1]
    if binary.shape[-2] != n or not 0 <= w < n-1 or not 1 <= min_line <= n-w-1:
        raise ValueError('Invalid RP shape or DER_line parameters')
    den = np.zeros(binary.shape[:-2], dtype=np.int64)
    num = np.zeros_like(den)
    for lag in range(w+1, n):
        diag = np.diagonal(binary, offset=lag, axis1=-2, axis2=-1) != 0
        den += diag.sum(axis=-1, dtype=np.int64)
        # Last zero index before or at each position; lengths at run ends.
        pos = np.arange(1, diag.shape[-1]+1, dtype=np.int64)
        last_zero = np.maximum.accumulate(np.where(diag, 0, pos), axis=-1)
        length = pos - last_zero
        ends = diag & ~np.concatenate((diag[..., 1:], np.zeros_like(diag[..., :1])), axis=-1)
        num += np.where(ends & (length >= min_line), length**2, 0).sum(axis=-1, dtype=np.int64)
    return np.clip(num / ((n-w-1)*den + DER_EPS), 0., 1.)


def compute_der_line_from_packed_chunk(role, token, n):
    """Cache mean of three scale-wise DER_line scores from original packed RP."""
    chunk_dir = Path(CHUNK_ROOT) / role / token
    meta = json.loads((chunk_dir / 'complete.json').read_text(encoding='utf-8'))
    cache_path = chunk_dir / f'DER_line_{_feature_signature()}_{meta["feature_signature"][:16]}.npy'
    if cache_path.exists():
        arr = np.load(cache_path, mmap_mode='r')
        if arr.shape == (n, 1) and np.isfinite(arr).all() and np.all((arr >= 0) & (arr <= 1)):
            return cache_path
    packed = np.load(chunk_dir / 'X_rp_full.npy', mmap_mode='r')
    if packed.shape[0] < n or packed.shape[1:] != (3, RP_FULL_SIZE, (RP_FULL_SIZE+7)//8):
        raise RuntimeError(f'Packed RP shape mismatch: {packed.shape}')
    tmp_path = cache_path.with_suffix('.tmp.npy')
    out = np.lib.format.open_memmap(tmp_path, mode='w+', dtype=np.float32, shape=(n, 1))
    batch = 8
    for s in range(0, n, batch):
        e = min(s + batch, n)
        binary = np.unpackbits(np.asarray(packed[s:e]), axis=-1, count=RP_FULL_SIZE, bitorder='big')
        scores = der_line_per_scale(binary, THEILER_W, MIN_DER_LINE)
        out[s:e, 0] = scores.mean(axis=1).astype(np.float32)
    out.flush()
    del out
    os.replace(tmp_path, cache_path)
    print(f'DER_line cache saved: {role}/{token}, {n} windows')
    return cache_path


@lru_cache(maxsize=6)
def _open_chunk(role, token):
    d = Path(CHUNK_ROOT) / role / token
    return {
        'pst': np.load(d / 'X_pst.npy', mmap_mode='r'),
        'rp': np.load(d / 'X_rp.npy', mmap_mode='r'),
        'der': np.load(d / f'DER_line_{_feature_signature()}_{json.loads((d / "complete.json").read_text(encoding="utf-8"))["feature_signature"][:16]}.npy', mmap_mode='r'),
        'y': np.load(d / 'y.npy', mmap_mode='r') if role in ('train', 'val') else None,
        'test_y': np.load(Path(TEST_LABEL_DIR) / f'{token}.npy', mmap_mode='r') if role == 'test' else None,
    }


class ChunkedHUSTDataset(Dataset):
    """Global sample index over record-wise .npy chunks; never concatenates all features."""
    def __init__(self, role, augmentation=False, expose_test_labels=False):
        self.role = role
        self.augmentation = augmentation
        self.expose_test_labels = expose_test_labels
        self.chunks = _completed_chunks(role)
        self.cumulative = []
        total = 0
        self.index = []
        for token, n, meta in self.chunks:
            self.index.append((token, n, total))
            total += n
            self.cumulative.append(total)
            compute_der_line_from_packed_chunk(role, token, n)
        self.length = total
        print(f'{role.upper()} dataset: {len(self.chunks)} TXT blocks, {self.length:,} windows')

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Locate chunk by cumulative offsets (number of chunks is small).
        for token, n, offset in self.index:
            if offset <= idx < offset + n:
                local = idx - offset
                break
        else:
            raise IndexError(idx)
        arrays = _open_chunk(self.role, token)
        pst = np.array(arrays['pst'][local], dtype=np.float32, copy=True)  # [3,T,7]
        rp = np.array(arrays['rp'][local], dtype=np.float32, copy=True)    # [3,64,64]
        der = np.array(arrays['der'][local], dtype=np.float32, copy=True)  # [1]

        # Preserve the submitted training script's per-sample, per-scale, per-feature max normalization.
        for s in range(pst.shape[0]):
            for f in range(pst.shape[2]):
                v = pst[s, :, f]
                v -= v.mean()
                v /= (np.max(np.abs(v)) + 1e-8)

        # V11: identical per-sample RP binarization in all four subsets.
        rp = (rp >= 0.5).astype(np.float32)

        if self.augmentation:
            # Preserve PST speed/amplitude/noise augmentation from the submitted version.
            if random.random() > 0.4:
                S, T, D = pst.shape
                speed_factor = 0.6 + random.random() * 0.8
                new_len = max(2, int(T * speed_factor))
                p = torch.from_numpy(pst)
                p_new = torch.zeros_like(p)
                for si in range(S):
                    tmp = p[si].permute(1, 0).unsqueeze(0)
                    res = torch.nn.functional.interpolate(tmp, size=new_len, mode='linear', align_corners=False).squeeze(0)
                    if new_len > T:
                        st = random.randint(0, new_len - T)
                        res = res[:, st:st+T]
                    else:
                        res = torch.nn.functional.pad(res, (0, T-new_len))
                    p_new[si] = res.permute(1, 0)
                p = p_new
                pst = p.numpy()
            if random.random() > 0.2:
                pst *= (0.5 + random.random() * 2.5)
            if random.random() > 0.5:
                pst += (0.05 + random.random() * 0.1) * np.random.randn(*pst.shape).astype(np.float32)
            # RP flips are intentionally omitted: DER_line is computed from the untransformed
            # 256x256 RP, so flipping only the 64x64 image would make image and descriptor inconsistent.

        if self.role in ('train', 'val'):
            y = int(arrays['y'][local])
        elif self.role == 'test' and self.expose_test_labels:
            y = int(arrays['test_y'][local])
        else:
            y = -1  # Adapt is genuinely unlabeled; never load Target Test labels for DANN.

        return (torch.from_numpy(pst), torch.from_numpy(rp), torch.from_numpy(der), torch.tensor(y, dtype=torch.long))


def prepare_role_der(role):
    for token, n, _ in _completed_chunks(role):
        compute_der_line_from_packed_chunk(role, token, n)


def train_model(model, train_loader, val_loader, adapt_loader, class_weights, optimizer, scheduler, run_id):
    criterion_class = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.2)
    criterion_domain = nn.CrossEntropyLoss()
    criterion_supcon = SupConLoss(temperature=SUPCON_TEMPERATURE)
    best_val_acc, patience_counter = -1.0, 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'lr': [],
               'alpha': [], 'selection_eligible': [], 'ce_loss': [], 'supcon_loss': [], 'domain_loss': []}
    if EPOCHS < MIN_SELECTION_EPOCH:
        raise ValueError('EPOCHS must be >= MIN_SELECTION_EPOCH')
    run_dir = os.path.join(RESULTS_DIR, f'run_{run_id}')
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, f'best_model_run{run_id}.pth')

    for epoch in range(EPOCHS):
        alpha = 0.0 if epoch < DANN_START_EPOCH else DANN_MAX_ALPHA * min(1.0, (epoch-DANN_START_EPOCH)/DANN_RAMPUP_EPOCHS)
        model.train()
        target_iter = iter(adapt_loader)
        sums = np.zeros(4, dtype=np.float64)
        correct = total = 0
        for pst_s, rp_s, der_s, y_s in train_loader:
            try:
                pst_t, rp_t, der_t, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(adapt_loader)
                pst_t, rp_t, der_t, _ = next(target_iter)
            pst_s, rp_s, der_s, y_s = pst_s.to(DEVICE), rp_s.to(DEVICE), der_s.to(DEVICE), y_s.to(DEVICE)
            pst_t, rp_t, der_t = pst_t.to(DEVICE), rp_t.to(DEVICE), der_t.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            out_s, feat_s, dom_s = model(pst_s, rp_s, der_s, alpha)
            _, _, dom_t = model(pst_t, rp_t, der_t, alpha)
            loss_cls = criterion_class(out_s, y_s)
            loss_sup = criterion_supcon(feat_s, y_s)
            dom_y_s = torch.zeros(len(y_s), dtype=torch.long, device=DEVICE)
            dom_y_t = torch.ones(len(pst_t), dtype=torch.long, device=DEVICE)
            loss_dom = 0.5 * (criterion_domain(dom_s, dom_y_s) + criterion_domain(dom_t, dom_y_t))
            loss = loss_cls + SUPCON_WEIGHT * loss_sup + alpha * loss_dom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            sums += [loss.item(), loss_cls.item(), loss_sup.item(), loss_dom.item()]
            pred = out_s.argmax(1)
            correct += pred.eq(y_s).sum().item(); total += y_s.numel()

        model.eval(); val_loss = 0.0; val_correct = val_total = 0
        with torch.no_grad():
            for pst, rp, der, y in val_loader:
                pst, rp, der, y = pst.to(DEVICE), rp.to(DEVICE), der.to(DEVICE), y.to(DEVICE)
                out, _, _ = model(pst, rp, der, alpha=0.0)
                val_loss += criterion_class(out, y).item()
                val_correct += out.argmax(1).eq(y).sum().item(); val_total += y.numel()
        tr_loss = sums[0] / max(len(train_loader), 1)
        vl_loss = val_loss / max(len(val_loader), 1)
        tr_acc = correct / max(total, 1); vl_acc = val_correct / max(val_total, 1)
        if epoch + 1 >= MIN_SELECTION_EPOCH:
            scheduler.step(vl_acc)
        history['train_loss'].append(tr_loss); history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc); history['val_acc'].append(vl_acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        print(f'Run {run_id+1} | Epoch {epoch+1}/{EPOCHS} | alpha={alpha:.3f} | train={tr_acc:.4f} | val={vl_acc:.4f} | loss={tr_loss:.4f}/{vl_loss:.4f}')
        eligible = (epoch + 1 >= MIN_SELECTION_EPOCH)
        history['ce_loss'].append(float(sums[1]/len(train_loader)))
        history['supcon_loss'].append(float(sums[2]/len(train_loader)))
        history['domain_loss'].append(float(sums[3]/len(train_loader)))
        history['alpha'].append(float(alpha))
        history['selection_eligible'].append(eligible)
        if eligible:
            if vl_acc > best_val_acc:
                best_val_acc, patience_counter = vl_acc, 0
                torch.save({'epoch': epoch, 'alpha': float(alpha), 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'val_acc': vl_acc, 'run_id': run_id}, best_path)
                print(f'Eligible best checkpoint saved: epoch={epoch+1}, alpha={alpha:.3f}, val={vl_acc:.4f}')
            else:
                patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f'Early stopping at epoch {epoch+1}')
                break
    if best_val_acc < 0:
        raise RuntimeError('No eligible checkpoint was selected')
    with open(os.path.join(run_dir, 'training_history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    return best_path, best_val_acc, history


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def collect_diagnostics(model,loader,ds,path):
    model.eval(); parts={}
    with torch.inference_mode():
        for p,r,d,y in loader:
            p,r,d=p.to(DEVICE),r.to(DEVICE),d.to(DEVICE)
            fp=model.pst_stream(p); fr,_=model.rp_stream(r,d)
            fused,diag=model.modulation_fusion(fp,fr,d,diagnostics=True)
            logits=model.classifier(fused)
            diag.update(logits=logits,probabilities=logits.softmax(1),predicted=logits.argmax(1),labels=y,
                logits_no_rp=model.classifier(torch.cat([fp,torch.zeros_like(fr)],1)),
                logits_no_pst=model.classifier(torch.cat([torch.zeros_like(fp),diag['f_rp_norm']],1)))
            for k,v in diag.items(): parts.setdefault(k,[]).append(v.detach().cpu().numpy())
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    ids=[]; records=[]; starts=[]; ends=[]
    for token,n,_ in ds.chunks:
        with np.load(Path(CHUNK_ROOT)/ds.role/token/'windows.npz') as w:
            ids.extend(f'{token}:{i}' for i in w['window_id']); records.extend(w['record_id']); starts.extend(w['start_sample']); ends.extend(w['end_sample'])
    arrays.update(sample_id=np.asarray(ids),record_id=np.asarray(records),start_sample=np.asarray(starts),end_sample=np.asarray(ends))
    if len(ids)!=len(arrays['labels']): raise RuntimeError('Diagnostic IDs mismatch')
    np.savez_compressed(path,**arrays)
    return arrays


def inference_benchmark(model,ds,n=30):
    model.eval(); p,r,d,_=ds[0]; p,r,d=(x.unsqueeze(0).to(DEVICE) for x in (p,r,d))
    def forward():
        fp=model.pst_stream(p); fr,_=model.rp_stream(r,d)
        return model.classifier(model.modulation_fusion(fp,fr,d))
    def sync():
        if DEVICE.type=='cuda': torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(10): forward()
        times=[]
        for _ in range(n):
            sync(); start=time.perf_counter(); forward(); sync(); times.append((time.perf_counter()-start)*1000)
    return float(np.mean(times)),float(np.std(times,ddof=1))


def evaluate_test(model,result):
    run_dir=Path(result['best_model_path']).parent
    ds=ChunkedHUSTDataset('test',augmentation=False,expose_test_labels=True)
    loader=DataLoader(ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=NUM_WORKERS,pin_memory=True)
    a=collect_diagnostics(model,loader,ds,run_dir/'target_test_diagnostics.npz')
    labels,preds=a['labels'],a['predicted']
    pd.DataFrame({k:a[k] for k in ['sample_id','record_id','start_sample','end_sample','labels','predicted']}).rename(columns={'labels':'true'}).to_csv(run_dir/'test_predictions.csv',index=False)
    p,r,f1,_=precision_recall_fscore_support(labels,preds,average=None,labels=np.arange(NUM_CLASSES),zero_division=0)
    _,_,wf1,_=precision_recall_fscore_support(labels,preds,average='weighted',zero_division=0)
    cm=confusion_matrix(labels,preds,labels=np.arange(NUM_CLASSES))
    (run_dir/'classification_report.txt').write_text(classification_report(labels,preds,labels=np.arange(NUM_CLASSES),target_names=CLASS_NAMES,digits=4,zero_division=0))
    fig,ax=plt.subplots(figsize=(11,9)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.tight_layout(); fig.savefig(run_dir/'confusion_matrix.png',dpi=300); plt.close(fig)
    latency,sd=inference_benchmark(model,ds)
    result.update(test_acc=float(accuracy_score(labels,preds)),weighted_f1=float(wf1),macro_f1=float(np.mean(f1)),precision=p.tolist(),recall=r.tolist(),f1=f1.tolist(),confusion_matrix=cm.tolist(),model_inference_ms=latency,model_inference_sd_ms=sd)
    (run_dir/'metrics.json').write_text(json.dumps(result,indent=2))
    print(f"Test accuracy={result['test_acc']:.4f}; weighted-F1={wf1:.4f}; macro-F1={result['macro_f1']:.4f}")
    return result


def run_one(seed, run_id):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    print(f'\n===== RUN {run_id+1}/{NUM_RUNS}, seed={seed} =====')
    # Train/Val/Adapt DER cache only. Test is not even opened before training ends.
    train_ds = ChunkedHUSTDataset('train', augmentation=True)
    val_ds = ChunkedHUSTDataset('val', augmentation=False)
    adapt_ds = ChunkedHUSTDataset('adapt', augmentation=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=True, drop_last=True, persistent_workers=(NUM_WORKERS > 0))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=True, persistent_workers=(NUM_WORKERS > 0))
    adapt_loader = DataLoader(adapt_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=True, drop_last=True, persistent_workers=(NUM_WORKERS > 0))
    if len(train_loader) == 0 or len(adapt_loader) == 0:
        raise RuntimeError('Train or Adapt loader has zero batches; reduce BATCH_SIZE.')
    sample_pst, sample_rp, sample_der, _ = train_ds[0]
    model = MACFNet_DANN_SupCon_3Scales(num_classes=NUM_CLASSES, pst_max_t=sample_pst.shape[1],
                                        max_m=sample_pst.shape[2], rp_size=sample_rp.shape[1], num_scales=3).to(DEVICE)
    # Class weights are calculated strictly from source Train labels.
    y_all = []
    for token, n, _ in _completed_chunks('train'):
        y_all.append(np.asarray(np.load(Path(CHUNK_ROOT)/'train'/token/'y.npy', mmap_mode='r')[:n]))
    y_train = np.concatenate(y_all)
    cw = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES), y=y_train)
    weights = torch.tensor(cw, dtype=torch.float32, device=DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=REDUCE_LR_FACTOR, patience=REDUCE_LR_PATIENCE)
    started = time.perf_counter()
    best_path, best_val, history = train_model(model, train_loader, val_loader, adapt_loader, weights, optimizer, scheduler, run_id)
    training_minutes=(time.perf_counter()-started)/60
    ckpt=torch.load(best_path,map_location=DEVICE,weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    run_dir=Path(best_path).parent
    result=dict(seed=seed,run_id=run_id,best_epoch=int(ckpt['epoch'])+1,best_alpha=float(ckpt['alpha']),best_val_acc=float(best_val),best_model_path=str(best_path),training_minutes=training_minutes,checkpoint_sha256=sha256_file(best_path),protocol_sha256=sha256_file(Path(RESULTS_DIR)/'protocol.json'))
    collect_diagnostics(model,val_loader,val_ds,run_dir/'source_val_diagnostics.npz')
    periods=[]
    for i,pe in enumerate(model.pst_stream.pe_layer.pe_layers):
        for j,(initial,learned) in enumerate(zip(initial_period_samples(),pe.log_periods.exp().detach().cpu().tolist())):
            periods.append(dict(seed=seed,pst_scale=i+1,period_component=j+1,initial_period_samples=initial,learned_period_samples=learned,learned_period_ms=1000*learned/FS,learned_phase=float(pe.phase[j].item()),learned_weight=float(pe.weights[j].item()),learned_scale=float(pe.scale.item()),rpm_correction_applied=False))
    pd.DataFrame(periods).to_csv(run_dir/'learned_periods.csv',index=False)
    (run_dir/'learned_periods.json').write_text(json.dumps(periods,indent=2))
    (run_dir/'training_metrics.json').write_text(json.dumps(result,indent=2))
    del model,ckpt,train_loader,val_loader,adapt_loader,train_ds,val_ds,adapt_ds
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result

def main(evaluate_frozen=None):
    global FS
    if evaluate_frozen is None:
        parser=argparse.ArgumentParser(); parser.add_argument('--evaluate-frozen',action='store_true'); args,_=parser.parse_known_args(); evaluate_frozen=args.evaluate_frozen
    info=json.loads((Path(OUTPUT_DIR)/'dataset_info.json').read_text())
    FS = info.get('fs')
    if FS != 25600.0:
        raise RuntimeError(f'Unverified sampling rate: {FS}')
    print(f'Verified FS={FS}; source initial periods={initial_period_samples()}')
    expected={'task':'HUST 30Hz-L2 -> 20Hz-L3','num_classes':3,'fs':FS,'segment_length':1024,'stride':512,'pst_max_t':904,'rp_full_size':256,'rp_percentages':[15,25,35],'pst_scales':[{'m':3,'tau':3},{'m':5,'tau':11},{'m':7,'tau':20}],'rp_resize':'nearest_edge_binary_v12','source_val_fraction':0.25,'target_adapt_fraction':0.75,'timestamp_block_size':32768,'timestamp_block_count':8,'window_cross_timestamp_block':False,'raw_sample_overlap_verified_absent':True,'target_test_labels_separated':True}
    for k,v in expected.items():
        if info.get(k)!=v: raise RuntimeError(f'Dataset mismatch: {k}, expected {v}, got {info.get(k)}')
    protocol=dict(version='HUST_30L2_20L3_FINAL',feature_signature=info['feature_signature'],data=expected,index_sha256=sha256_file(Path(OUTPUT_DIR)/'chunk_index.csv'),manifest_sha256=sha256_file(Path(OUTPUT_DIR)/'recording_split_manifest.csv'),seeds=RANDOM_SEEDS,der=dict(W=THEILER_W,l_min=MIN_DER_LINE,eps=DER_EPS),rpm_correction=False,TTA=False,selection='source val accuracy only',batch=BATCH_SIZE,epochs=EPOCHS,lr=LR,weight_decay=WEIGHT_DECAY,early_stop=EARLY_STOP_PATIENCE,lr_patience=REDUCE_LR_PATIENCE,lr_factor=REDUCE_LR_FACTOR,min_selection_epoch=MIN_SELECTION_EPOCH,supcon_weight=SUPCON_WEIGHT,supcon_temperature=SUPCON_TEMPERATURE,dann_start=DANN_START_EPOCH,dann_ramp=DANN_RAMPUP_EPOCHS,initial_periods=initial_period_samples(),source_pst_augmentation=True,class_weight_multipliers=[1,1,1],std_ddof=1)
    protocol_path=Path(RESULTS_DIR)/'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol: raise RuntimeError('Protocol changed; use a new results directory')
    elif evaluate_frozen: raise RuntimeError('No frozen protocol; train first')
    else: protocol_path.write_text(json.dumps(protocol,indent=2))
    print(f'Device={DEVICE}; seeds={RANDOM_SEEDS}; DER_line W={THEILER_W}, l_min={MIN_DER_LINE}; RPM correction disabled; TTA disabled')
    all_results=[]
    # Check all five checkpoint hashes before opening Test.
    if not evaluate_frozen:
        for run_id,seed in enumerate(RANDOM_SEEDS):
            f=Path(RESULTS_DIR)/f'run_{run_id}'/'training_metrics.json'
            if f.exists():
                res=json.loads(f.read_text())
                if res['seed']!=seed or res['protocol_sha256']!=sha256_file(protocol_path) or res['checkpoint_sha256']!=sha256_file(res['best_model_path']): raise RuntimeError(f'Invalid frozen run {seed}')
                print(f'Seed {seed} already frozen; skip')
            else: res=run_one(seed,run_id)
            all_results.append(res)
        print('All seeds frozen. Run main(evaluate_frozen=True) for final test.'); return all_results
    for run_id,seed in enumerate(RANDOM_SEEDS):
        f=Path(RESULTS_DIR)/f'run_{run_id}'/'training_metrics.json'
        res=json.loads(f.read_text())
        if res['seed']!=seed or res['protocol_sha256']!=sha256_file(protocol_path) or res['checkpoint_sha256']!=sha256_file(res['best_model_path']): raise RuntimeError(f'Invalid frozen run {seed}')
        all_results.append(res)
    for res in all_results:
        model=MACFNet_DANN_SupCon_3Scales(num_classes=NUM_CLASSES,pst_max_t=904,max_m=7,rp_size=64,num_scales=3).to(DEVICE)
        ckpt=torch.load(res['best_model_path'],map_location=DEVICE,weights_only=False)
        model.load_state_dict(ckpt['model_state_dict']); model.eval()
        evaluate_test(model,res); del model,ckpt; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    keys=['test_acc','weighted_f1','macro_f1','best_val_acc','training_minutes','model_inference_ms']
    summary={k:dict(mean=float(np.mean([r[k] for r in all_results])),std=float(np.std([r[k] for r in all_results],ddof=1)),values=[r[k] for r in all_results]) for k in keys}
    (Path(RESULTS_DIR)/'results_summary.json').write_text(json.dumps(dict(summary=summary,runs=all_results,config=protocol),indent=2))
    pd.DataFrame(all_results).to_csv(Path(RESULTS_DIR)/'all_runs_results.csv',index=False)
    pd.concat([pd.read_csv(Path(r['best_model_path']).parent/'learned_periods.csv') for r in all_results],ignore_index=True).to_csv(Path(RESULTS_DIR)/'learned_periods_all_seeds.csv',index=False)
    print('\n===== FIVE-RUN SUMMARY =====')
    for k,v in summary.items(): print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f}")
    return all_results

if __name__=='__main__':
    main()
