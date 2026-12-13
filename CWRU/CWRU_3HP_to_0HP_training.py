# -*- coding: utf-8 -*-
"""CWRU 3HP -> 0HP training, paired with preprocessing tau234 and aligned with the supplied source-only split; expects common-valid-length PST (T=1000).

Required preprocessing artifact keys:
  X_pst_{train,val,adapt,test}: [n, 3, T, 7]
  X_rp_{train,val,adapt,test}: [n, 3, 64, 64] binary CNN inputs
  X_rp_full_packed_{train,val,adapt,test}: [n, 3, N, ceil(N/8)] packed original-resolution binary RPs
  y_train, y_val; target-test features and labels are stored separately; target-adapt labels omitted.

DER_line is computed from the packed original-resolution binary RP, cached in RAM
for this run, then passed into MACF. Target-test features and labels are loaded only in explicit frozen evaluation. No TTA and no arbitrary post-training RPM correction.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('NUMEXPR_NUM_THREADS','1')

import json, random, gc, time, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Function
from torch.utils.data import Dataset, DataLoader
from joblib import load
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

# ---------------- Configuration ----------------
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_PATH=Path(os.environ.get('CWRU_DATA_PATH', 'processed_datasets_CWRU_3HP_to_0HP_BLOCK_RP512_RP152535/cwru_3hp_to_0hp_drcf_tau234.joblib'))
RESULTS_DIR=Path(os.environ.get('CWRU_RESULTS_DIR', 'results_DRCF_CWRU_3HP_to_0HP_BLOCK_RP512_RP152535'))
RESULTS_DIR.mkdir(parents=True,exist_ok=True)
CLASS_NAMES=['Normal','7_Inner','7_Ball','7_Outer','14_Inner','14_Ball','14_Outer','21_Inner','21_Ball','21_Outer']
NUM_CLASSES=len(CLASS_NAMES)

# PU V11 training protocol
BATCH_SIZE=32
EPOCHS=150
LR=1e-3
WEIGHT_DECAY=1e-4
EARLY_STOP_PATIENCE=30
GRAD_CLIP=1.0
REDUCE_LR_PATIENCE=8
REDUCE_LR_FACTOR=0.5
SUPCON_TEMPERATURE=0.2
SUPCON_WEIGHT=0.1
DANN_START_EPOCH=5       # zero-based epoch index, consistent with PU V11
DANN_RAMPUP_EPOCHS=30
DANN_MAX_ALPHA=1.0
RANDOM_SEEDS=[1,7,24,124,999]
NUM_WORKERS=0

# DER_line definition shared with PU V11; keep CWRU original RP resolution.
THEILER_W=8
MIN_DER_LINE=3
DER_EPS=1e-12
RP_BITORDER='big'

# Unified, source-speed-informed periodic initialization.
# CWRU 3HP nominal shaft speed is set to 1730 rpm; verify against the
# acquisition metadata if an actual per-record tachometer speed is available.
SOURCE_RPM = 1730.0
FS = 12000.0
PERIOD_FACTORS = (0.8, 1.0, 1.2)
ROTATION_PERIOD_SAMPLES = 60.0 * FS / SOURCE_RPM
CWRU_INIT_PERIODS = tuple(float(a * ROTATION_PERIOD_SAMPLES) for a in PERIOD_FACTORS)

MIN_SELECTION_EPOCH=DANN_START_EPOCH+DANN_RAMPUP_EPOCHS+1


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


# ---------------- DER_line: same formula as PU V11 ----------------
def der_line_per_scale(binary, w=THEILER_W, min_line=MIN_DER_LINE):
    """sum(l^2 for qualifying diagonal runs) / ((N-W-1)*E_off_upper).
    Only positive-offset upper diagonals with offset > W are included.
    binary shape: [..., scales, N, N] or [batch, scales, N, N].
    Returns one mean-over-scale score per sample.
    """
    binary=np.asarray(binary)
    n=binary.shape[-1]
    if binary.shape[-2]!=n or not 0<=w<n-1 or not 1<=min_line<=n-w-1:
        raise ValueError('Invalid RP shape or DER_line parameters')
    den=np.zeros(binary.shape[:-2],dtype=np.int64)
    num=np.zeros_like(den)
    for lag in range(w+1,n):
        diag=np.diagonal(binary,offset=lag,axis1=-2,axis2=-1)!=0
        den+=diag.sum(axis=-1,dtype=np.int64)
        pos=np.arange(1,diag.shape[-1]+1,dtype=np.int64)
        last_zero=np.maximum.accumulate(np.where(diag,0,pos),axis=-1)
        length=pos-last_zero
        ends=diag & ~np.concatenate((diag[...,1:],np.zeros_like(diag[...,:1])),axis=-1)
        num+=np.where(ends & (length>=min_line),length**2,0).sum(axis=-1,dtype=np.int64)
    return np.clip(num/((n-w-1)*den+DER_EPS),0.,1.)


def compute_der_from_packed(packed, rp_size, batch_size=8):
    """packed: [n,3,N,ceil(N/8)], bitorder='big'; output [n,1]."""
    packed=np.asarray(packed)
    expected=(3,rp_size,(rp_size+7)//8)
    if packed.ndim!=4 or tuple(packed.shape[1:])!=expected:
        raise ValueError(f'Packed full RP shape {packed.shape}; expected [n,{expected}]')
    out=np.empty((len(packed),1),dtype=np.float32)
    for s in range(0,len(packed),batch_size):
        e=min(s+batch_size,len(packed))
        binary=np.unpackbits(packed[s:e],axis=-1,count=rp_size,bitorder=RP_BITORDER)
        scores=der_line_per_scale(binary,THEILER_W,MIN_DER_LINE)
        out[s:e,0]=scores.mean(axis=1).astype(np.float32)
    return out


# ---------------- PU V11-aligned model components ----------------
class GradientReverseLayer(Function):
    @staticmethod
    def forward(ctx,x,alpha):
        ctx.alpha=float(alpha); return x.view_as(x)
    @staticmethod
    def backward(ctx,grad_output):
        return -ctx.alpha*grad_output,None


class SupConLoss(nn.Module):
    """PU V11 formulation; applied to fused 256-D source features."""
    def __init__(self,temperature=SUPCON_TEMPERATURE):
        super().__init__(); self.temperature=temperature
    def forward(self,features,labels):
        device=features.device; batch_size=features.shape[0]
        features=nn.functional.normalize(features,dim=1)
        labels=labels.contiguous().view(-1,1)
        mask=torch.eq(labels,labels.T).float().to(device)
        logits=torch.matmul(features,features.T)/self.temperature
        logits_max,_=torch.max(logits,dim=1,keepdim=True)
        logits=logits-logits_max.detach()
        logits_mask=torch.scatter(torch.ones_like(mask),1,torch.arange(batch_size,device=device).view(-1,1),0)
        mask=mask*logits_mask
        exp_logits=torch.exp(logits)*logits_mask
        log_prob=logits-torch.log(exp_logits.sum(1,keepdim=True)+1e-6)
        mean_log_prob_pos=(mask*log_prob).sum(1)/(mask.sum(1)+1e-6)
        return -mean_log_prob_pos.mean()


class MultiScalePeriodicPE(nn.Module):
    def __init__(self,embed_dim=7,num_scales=3,init_periods=CWRU_INIT_PERIODS):
        super().__init__(); self.num_scales=num_scales
        self.pe_layers=nn.ModuleList([self._single(embed_dim,init_periods) for _ in range(num_scales)])
    @staticmethod
    def _single(embed_dim,init_periods):
        class SinglePE(nn.Module):
            def __init__(self,dim,periods):
                super().__init__(); p=torch.tensor(periods,dtype=torch.float32)
                self.log_periods=nn.Parameter(torch.log(p))
                self.phase=nn.Parameter(torch.zeros(3))
                self.weights=nn.Parameter(torch.ones(3)/3)
                self.scale=nn.Parameter(torch.ones(1))
            def forward(self,x):
                b,s,d=x.shape; t=torch.arange(s,device=x.device,dtype=x.dtype).view(1,s,1)
                pe=torch.zeros_like(x)
                for i in range(3):
                    period=torch.exp(self.log_periods[i]).clamp_min(1e-4)
                    wave=torch.sin(2*np.pi*t/period+self.phase[i])
                    pe=pe+self.weights[i]*wave.expand(b,s,d)
                return x+self.scale*pe
        return SinglePE(embed_dim,init_periods)
    def forward(self,x):
        return torch.stack([self.pe_layers[i](x[:,i]) for i in range(self.num_scales)],dim=1)


class PSTStream(nn.Module):
    def __init__(self,pst_max_t,max_m,num_scales=3,hidden_dim=64,num_layers=2):
        super().__init__(); self.num_scales=num_scales
        self.pe_layer=MultiScalePeriodicPE(max_m,num_scales)
        self.bilstm=nn.LSTM(max_m,hidden_dim,num_layers,batch_first=True,bidirectional=True,dropout=0.5)
        self.fc=nn.Linear(hidden_dim*2*num_scales,128)
        self.dropout=nn.Dropout(0.6)
    def forward(self,x):
        b,s,t,d=x.shape
        # Match PU V11 sample-wise standardization before positional encoding.
        flat=x.reshape(b,-1); mean=flat.mean(dim=1,keepdim=True); std=flat.std(dim=1,keepdim=True)+1e-8
        x=((flat-mean)/std).reshape(b,s,t,d)
        x=self.pe_layer(x); feats=[]
        for i in range(self.num_scales):
            out,_=self.bilstm(x[:,i]); feats.append(out.mean(dim=1))
        return self.fc(self.dropout(torch.cat(feats,dim=1)))


class RPStream(nn.Module):
    def __init__(self,num_channels=3):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(num_channels,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(128*4*4,256),nn.ReLU(),nn.Dropout(0.6),nn.Linear(256,128))
    def forward(self,x): return self.classifier(self.features(x))


class PhysicsInformedGate(nn.Module):
    def __init__(self,feature_dim=128):
        super().__init__()
        self.gate_net=nn.Sequential(nn.Linear(feature_dim+1,64),nn.ReLU(),nn.Linear(64,feature_dim),nn.Sigmoid())
        self.norm=nn.LayerNorm(feature_dim)
    def forward(self,f_pst,f_rp,der,diagnostics=False):
        pst_energy=torch.norm(f_pst,dim=1,keepdim=True)
        rp_energy=torch.norm(f_rp,dim=1,keepdim=True)+1e-8
        enhanced_der=der*(pst_energy/rp_energy)
        gate=self.gate_net(torch.cat([enhanced_der,f_pst],dim=1))
        weighted=f_rp*gate
        normalized=self.norm(weighted)
        fused=torch.cat([f_pst,normalized],dim=1)
        if diagnostics:
            return fused, {'rho':der,'eta':pst_energy/rp_energy,'gamma':enhanced_der,
                           'gate':gate,'gate_mean':gate.mean(dim=1,keepdim=True),
                           'f_pst':f_pst,'f_rp':f_rp,'f_rp_weighted':weighted,
                           'f_rp_norm':normalized,'fused':fused}
        return fused


class MACFNet(nn.Module):
    def __init__(self,num_classes,pst_max_t,max_m,num_scales=3):
        super().__init__(); self.pst_stream=PSTStream(pst_max_t,max_m,num_scales)
        self.rp_stream=RPStream(num_scales); self.fusion=PhysicsInformedGate(128)
        self.classifier=nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Dropout(0.5),nn.Linear(256,num_classes))
        self.domain_classifier=nn.Sequential(nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Linear(128,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,pst,rp,der_line,alpha=1.0):
        fp=self.pst_stream(pst); fr=self.rp_stream(rp); fused=self.fusion(fp,fr,der_line)
        cls=self.classifier(fused); dom=self.domain_classifier(GradientReverseLayer.apply(fused,alpha))
        return cls,fused,dom


# ---------------- Dataset ----------------
class CWRUDataset(Dataset):
    def __init__(self,pst,rp,der,y=None,augment=False):
        self.pst=np.asarray(pst,dtype=np.float32); self.rp=np.asarray(rp,dtype=np.float32)
        self.der=np.asarray(der,dtype=np.float32); self.y=None if y is None else np.asarray(y,dtype=np.int64)
        self.augment=augment
        if not (len(self.pst)==len(self.rp)==len(self.der)):
            raise ValueError('PST/RP/DER sample counts differ')
        if self.y is not None and len(self.y)!=len(self.pst): raise ValueError('Feature/label count mismatch')
        if not np.isin(np.unique(self.rp),[0,1]).all(): raise ValueError('CNN RP inputs must be binary')
    def __len__(self): return len(self.pst)
    def __getitem__(self,i):
        pst=self.pst[i].copy(); rp=self.rp[i].copy(); der=self.der[i].copy()
        # Match PU V11: per-sample, per-scale, per-feature de-mean + max-abs normalization.
        for scale in range(pst.shape[0]):
            for feat in range(pst.shape[2]):
                v=pst[scale,:,feat]
                v-=v.mean()
                v/=(np.max(np.abs(v))+1e-8)
        if self.augment:
            if random.random()>0.4:
                s,t,d=pst.shape; fac=0.6+random.random()*0.8; new=max(2,int(t*fac))
                p=torch.from_numpy(pst); pnew=torch.zeros_like(p)
                for si in range(s):
                    tmp=p[si].permute(1,0).unsqueeze(0)
                    z=torch.nn.functional.interpolate(tmp,size=new,mode='linear',align_corners=False).squeeze(0)
                    if new>t:
                        st=random.randint(0,new-t); z=z[:,st:st+t]
                    else: z=torch.nn.functional.pad(z,(0,t-new))
                    pnew[si]=z.permute(1,0)
                pst=pnew.numpy()
            if random.random()>0.2: pst*=0.5+random.random()*2.5
            if random.random()>0.5: pst+=(0.05+random.random()*0.1)*np.random.randn(*pst.shape).astype(np.float32)
        y=-1 if self.y is None else int(self.y[i])
        return torch.from_numpy(pst),torch.from_numpy(rp),torch.from_numpy(der),torch.tensor(y,dtype=torch.long)


# ---------------- Load and validate ----------------
def load_data():
    if not DATA_PATH.exists(): raise FileNotFoundError(f'Missing {DATA_PATH.resolve()}. Run CWRU_3HP_to_0HP_preprocessing_tau234.py first (common PST length=1000).')
    data=load(DATA_PATH)

    # Strict compatibility check against
    # CWRU_3HP_to_0HP_preprocessing_tau234.py.
    hp = data.get('hyperparams', {})
    info = data.get('info', {})
    expected_scales = [{'m': 3, 'tau': 2}, {'m': 5, 'tau': 3}, {'m': 7, 'tau': 4}]
    expected_valid_lengths = [1020, 1012, 1000]
    expected_common_t = 1000

    if hp.get('MULTI_SCALE_PARAMS') != expected_scales:
        raise ValueError(
            f"Preprocessing PST parameters mismatch: {hp.get('MULTI_SCALE_PARAMS')} "
            f"!= {expected_scales}. Use the paired 3HP->0HP preprocessing."
        )
    if int(hp.get('PST_COMMON_T', -1)) != expected_common_t:
        raise ValueError(
            f"Preprocessing PST_COMMON_T must be {expected_common_t}; "
            f"got {hp.get('PST_COMMON_T')}."
        )
    if list(hp.get('PST_VALID_LENGTHS', [])) != expected_valid_lengths:
        raise ValueError(
            f"PST_VALID_LENGTHS mismatch: {hp.get('PST_VALID_LENGTHS')} "
            f"!= {expected_valid_lengths}."
        )
    if int(hp.get('RP_FULL_SIZE', -1)) != 512:
        raise ValueError(f"Expected original-resolution RP size 512; got {hp.get('RP_FULL_SIZE')}.")
    if list(hp.get('RP_PERCENTAGES', [])) != [15, 25, 35]:
        raise ValueError(f"Expected RP percentages [15,25,35]; got {hp.get('RP_PERCENTAGES')}.")
    if info.get('source_domain') != '3HP' or info.get('target_domain') != '0HP':
        raise ValueError(
            f"Wrong domain metadata: source={info.get('source_domain')}, "
            f"target={info.get('target_domain')}."
        )
    if info.get('target_adapt_labels_omitted') is not True:
        raise ValueError('Preprocessing metadata must confirm target Adapt labels are omitted.')
    if any(k.endswith('_test') for k in data): raise ValueError('Test arrays must be isolated')
    if hp.get('RP_DOWNSAMPLE_FACTOR') != 2 or hp.get('BLOCK_LENGTH') != 10240: raise ValueError('Preprocessing protocol mismatch')
    if 'y_adapt' in data:
        raise ValueError('Target Adapt labels must not be present in the training artifact.')

    roles=('train','val','adapt')
    for r in roles:
        for k in (f'X_pst_{r}',f'X_rp_{r}',f'X_rp_full_packed_{r}'):
            if k not in data: raise KeyError(f'Missing {k}. The preprocessing must export original-resolution packed RP; use the matching tau234 preprocessing.')
        if len(data[f'X_pst_{r}'])!=len(data[f'X_rp_{r}']) or len(data[f'X_pst_{r}'])!=len(data[f'X_rp_full_packed_{r}']):
            raise ValueError(f'{r}: PST/RP/full-RP count mismatch')
        pst_shape = np.asarray(data[f'X_pst_{r}']).shape
        if len(pst_shape) != 4 or pst_shape[1:] != (3, 1000, 7):
            raise ValueError(
                f'{r}: expected PST shape [n,3,1000,7] after common-valid-length '
                f'alignment, got {pst_shape}. Re-run the matching tau234 preprocessing.'
            )
    for r in ('train','val'):
        if f'y_{r}' not in data: raise KeyError(f'Missing y_{r}')
    if data.get('info',{}).get('target_adapt_labels_omitted') is not True:
        raise ValueError('Metadata must confirm target adaptation labels are omitted')
    rp_size=int(data.get('hyperparams',{}).get('RP_FULL_SIZE',data.get('info',{}).get('rp_full_size',0)))
    if rp_size<MIN_DER_LINE+THEILER_W+1: raise ValueError('Missing/invalid RP_FULL_SIZE metadata')
    for r in roles:
        if data[f'X_rp_{r}'].ndim!=4 or data[f'X_rp_{r}'].shape[1:]!=(3,64,64): raise ValueError(f'{r}: expected CNN RP [n,3,64,64]')
        if not np.isin(np.unique(data[f'X_rp_{r}']),[0,1]).all(): raise ValueError(f'{r}: CNN RP is not binary')
        packed=data[f'X_rp_full_packed_{r}']
        expected=(3,rp_size,(rp_size+7)//8)
        if packed.ndim!=4 or tuple(packed.shape[1:])!=expected: raise ValueError(f'{r}: packed full RP shape {packed.shape}, expected [n,{expected}]')
    for k in ('y_train','y_val'):
        y=np.asarray(data[k])
        if y.ndim!=1 or len(y)==0 or y.min()<0 or y.max()>=NUM_CLASSES: raise ValueError(f'Invalid {k}')
    return data,rp_size


def make_der(data,rp_size):
    result={}
    for role in ('train','val','adapt'):
        print(f'Computing DER_line from original {rp_size}x{rp_size} packed binary RP: {role}',flush=True)
        result[role]=compute_der_from_packed(data[f'X_rp_full_packed_{role}'],rp_size)
        print(f'  DER shape={result[role].shape}, range=({result[role].min():.6g},{result[role].max():.6g})',flush=True)
    return result


# ---------------- Training ----------------
def train_one(seed,run_id,data,ders):
    set_seed(seed); run_dir=RESULTS_DIR/f'run_{run_id+1}_seed_{seed}'; run_dir.mkdir(parents=True,exist_ok=True)
    train_ds=CWRUDataset(data['X_pst_train'],data['X_rp_train'],ders['train'],data['y_train'],True)
    val_ds=CWRUDataset(data['X_pst_val'],data['X_rp_val'],ders['val'],data['y_val'],False)
    adapt_ds=CWRUDataset(data['X_pst_adapt'],data['X_rp_adapt'],ders['adapt'],None,False)
    train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,num_workers=NUM_WORKERS,pin_memory=DEVICE.type=='cuda',drop_last=True)
    val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=NUM_WORKERS,pin_memory=DEVICE.type=='cuda')
    adapt_loader=DataLoader(adapt_ds,batch_size=BATCH_SIZE,shuffle=True,num_workers=NUM_WORKERS,pin_memory=DEVICE.type=='cuda',drop_last=True)
    if not len(train_loader) or not len(adapt_loader): raise RuntimeError('Train/Adapt loader has zero batches; reduce BATCH_SIZE')
    y_train=np.asarray(data['y_train'],dtype=np.int64); present=np.unique(y_train)
    cw=compute_class_weight('balanced',classes=present,y=y_train); weights=np.ones(NUM_CLASSES,dtype=np.float32); weights[present]=cw
    class_weights=torch.tensor(weights,dtype=torch.float32,device=DEVICE)
    sample_pst=data['X_pst_train'][0]; model=MACFNet(NUM_CLASSES,sample_pst.shape[1],sample_pst.shape[2],sample_pst.shape[0]).to(DEVICE)
    criterion_cls=nn.CrossEntropyLoss(weight=class_weights,label_smoothing=0.2)
    criterion_sup=SupConLoss(SUPCON_TEMPERATURE)
    optimizer=optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    scheduler=optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=REDUCE_LR_FACTOR,patience=REDUCE_LR_PATIENCE)
    if DEVICE.type=='cuda': torch.cuda.synchronize()
    training_start=time.perf_counter()
    best_val=-1.; best_epoch=-1; patience=0; best_path=run_dir/'best_model.pth'
    history={'train_loss':[],'val_loss':[],'train_acc':[],'val_acc':[],'alpha':[],'lr':[],'loss_cls':[],'loss_supcon':[],'loss_domain':[]}
    target_iter=iter(adapt_loader)
    print(f'\n===== RUN {run_id+1}/{len(RANDOM_SEEDS)} seed={seed} =====')
    print(f'TRAIN={len(train_ds)} VAL={len(val_ds)} ADAPT={len(adapt_ds)}; DER_line W={THEILER_W}, l_min={MIN_DER_LINE}')
    for epoch in range(EPOCHS):
        alpha=0. if epoch<DANN_START_EPOCH else DANN_MAX_ALPHA*min(1.,(epoch-DANN_START_EPOCH)/DANN_RAMPUP_EPOCHS)
        model.train(); sums=np.zeros(4); correct=total=0
        for ps,rs,ds,ys in train_loader:
            try: pt,rt,dt,_=next(target_iter)
            except StopIteration: target_iter=iter(adapt_loader); pt,rt,dt,_=next(target_iter)
            ps,rs,ds,ys=ps.to(DEVICE),rs.to(DEVICE),ds.to(DEVICE),ys.to(DEVICE)
            pt,rt,dt=pt.to(DEVICE),rt.to(DEVICE),dt.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            out_s,feat_s,dom_s=model(ps,rs,ds,alpha)
            _,_,dom_t=model(pt,rt,dt,alpha)
            loss_cls=criterion_cls(out_s,ys); loss_sup=criterion_sup(feat_s,ys)
            dom_y_s=torch.zeros(len(ys),dtype=torch.long,device=DEVICE); dom_y_t=torch.ones(len(pt),dtype=torch.long,device=DEVICE)
            loss_dom=0.5*(nn.functional.cross_entropy(dom_s,dom_y_s)+nn.functional.cross_entropy(dom_t,dom_y_t))
            loss=loss_cls+SUPCON_WEIGHT*loss_sup+alpha*loss_dom
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); optimizer.step()
            sums+=np.array([loss.item(),loss_cls.item(),loss_sup.item(),loss_dom.item()]); correct+=(out_s.argmax(1)==ys).sum().item(); total+=len(ys)
        model.eval(); vloss=0.; vcorr=vtotal=0
        with torch.no_grad():
            for p,r,d,y in val_loader:
                p,r,d,y=p.to(DEVICE),r.to(DEVICE),d.to(DEVICE),y.to(DEVICE)
                out,_,_=model(p,r,d,0.); vloss+=criterion_cls(out,y).item(); vcorr+=(out.argmax(1)==y).sum().item(); vtotal+=len(y)
        tr_loss=sums[0]/len(train_loader); vl_loss=vloss/max(1,len(val_loader)); tr_acc=correct/max(1,total); vl_acc=vcorr/max(1,vtotal)
        history['train_loss'].append(float(tr_loss)); history['val_loss'].append(float(vl_loss)); history['train_acc'].append(float(tr_acc)); history['val_acc'].append(float(vl_acc)); history['alpha'].append(float(alpha)); history['lr'].append(float(optimizer.param_groups[0]['lr']))
        history['loss_cls'].append(float(sums[1]/len(train_loader))); history['loss_supcon'].append(float(sums[2]/len(train_loader))); history['loss_domain'].append(float(sums[3]/len(train_loader)))
        print(f'Run {run_id+1} | Epoch {epoch+1}/{EPOCHS} | alpha={alpha:.3f} | train={tr_acc:.4f} | val={vl_acc:.4f} | loss={tr_loss:.4f}/{vl_loss:.4f}',flush=True)
        eligible=(epoch+1)>=MIN_SELECTION_EPOCH
        if eligible:
            scheduler.step(vl_acc)
            if vl_acc>best_val:
                best_val=vl_acc; best_epoch=epoch+1; patience=0
                torch.save({'epoch':best_epoch,'alpha':alpha,'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'val_acc':best_val,'seed':seed,'init_periods':list(CWRU_INIT_PERIODS),'source_rpm':SOURCE_RPM,'sampling_frequency':FS,'period_factors':list(PERIOD_FACTORS)},best_path)
                print(f'Eligible best checkpoint saved: epoch={best_epoch}, val={best_val:.4f}',flush=True)
            else:
                patience+=1
                if patience>=EARLY_STOP_PATIENCE:
                    print(f'Early stopping at epoch {epoch+1}',flush=True); break
    if best_epoch<0: raise RuntimeError('No eligible checkpoint selected')
    if DEVICE.type=='cuda': torch.cuda.synchronize()
    training_minutes=(time.perf_counter()-training_start)/60
    (run_dir/'training_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    del train_loader,val_loader,adapt_loader,train_ds,val_ds,adapt_ds; gc.collect()
    ckpt=torch.load(best_path,map_location=DEVICE,weights_only=False); model.load_state_dict(ckpt['model_state_dict']); model.eval()
    # Export learned periodic parameters from the validation-selected checkpoint.
    learned_rows=[]
    for scale_idx, pe in enumerate(model.pst_stream.pe_layer.pe_layers, start=1):
        learned=np.exp(pe.log_periods.detach().cpu().numpy())
        for comp_idx,(p0,pl) in enumerate(zip(CWRU_INIT_PERIODS,learned), start=1):
            learned_rows.append({'dataset':'CWRU','source_domain':'3HP','target_domain':'0HP','seed':seed,'best_epoch':best_epoch,'pst_scale':scale_idx,'period_component':comp_idx,'initial_period_samples':float(p0),'learned_period_samples':float(pl),'initial_period_ms':float(p0/FS*1000),'learned_period_ms':float(pl/FS*1000),'source_rpm':SOURCE_RPM,'sampling_frequency_hz':FS,'rpm_correction_applied':False,'learned_phase':float(pe.phase[comp_idx-1].item()),'learned_weight':float(pe.weights[comp_idx-1].item()),'learned_scale':float(pe.scale.item())})
    import pandas as pd
    pd.DataFrame(learned_rows).to_csv(run_dir/'learned_periods.csv',index=False)
    (run_dir/'learned_periods.json').write_text(json.dumps(learned_rows,indent=2),encoding='utf-8')
    # Source diagnostics use only validation-selected checkpoint, no test access.
    val_ds=CWRUDataset(data['X_pst_val'],data['X_rp_val'],ders['val'],data['y_val'],False)
    val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=NUM_WORKERS)
    collect_diagnostics(model,val_loader,run_dir/'source_val_diagnostics.npz','val')
    params=sum(p.numel() for p in model.parameters())
    inference_params=params-sum(p.numel() for p in model.domain_classifier.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    result={'seed':seed,'best_epoch':best_epoch,'best_val_acc':float(best_val),
            'training_minutes':training_minutes,'total_parameters':params,
            'trainable_parameters':trainable,'inference_parameters':inference_params,'best_model_path':str(best_path)}
    (run_dir/'training_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    del model,ckpt,val_ds,val_loader
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result


def collect_diagnostics(model,loader,path,role):
    model.eval(); parts={}
    with torch.inference_mode():
        for p,r,d,y in loader:
            p,r,d=p.to(DEVICE),r.to(DEVICE),d.to(DEVICE)
            fp=model.pst_stream(p); fr=model.rp_stream(r)
            fused,diag=model.fusion(fp,fr,d,diagnostics=True)
            logits=model.classifier(fused)
            # Frozen-model branch masking: sensitivity proxy, not causal attribution.
            logits_no_rp=model.classifier(torch.cat([fp,torch.zeros_like(fr)],1))
            logits_no_pst=model.classifier(torch.cat([torch.zeros_like(fp),diag['f_rp_norm']],1))
            diag.update(logits=logits,probabilities=logits.softmax(1),predicted=logits.argmax(1),
                        labels=y,logits_no_rp=logits_no_rp,logits_no_pst=logits_no_pst)
            for key,value in diag.items(): parts.setdefault(key,[]).append(value.detach().cpu().numpy())
    arrays={k:np.concatenate(v,axis=0) for k,v in parts.items()}
    arrays['sample_id']=np.asarray([f'{role}_{i:07d}' for i in range(len(arrays['labels']))])
    np.savez_compressed(path,**arrays)
    return arrays['labels'],arrays['predicted']


def inference_benchmark(model,ds,n=30):
    # Model-only batch=1 latency; inputs already on device. Excludes data loading/feature construction.
    p,r,d,_=ds[0]; p,r,d=(x.unsqueeze(0).to(DEVICE) for x in (p,r,d))
    def sync():
        if DEVICE.type=='cuda': torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(10): model.classifier(model.fusion(model.pst_stream(p),model.rp_stream(r),d))
        sync(); times=[]
        for _ in range(n):
            sync(); t=time.perf_counter()
            model.classifier(model.fusion(model.pst_stream(p),model.rp_stream(r),d))
            sync(); times.append((time.perf_counter()-t)*1000)
    return float(np.mean(times)),float(np.std(times,ddof=1))


def evaluate_final(result,test,der):
    import pandas as pd
    seed=result['seed']; run_dir=Path(result['best_model_path']).parent
    best_path=Path(result['best_model_path']); best_epoch=result['best_epoch']; best_val=result['best_val_acc']
    model=MACFNet(NUM_CLASSES,1000,7,3).to(DEVICE)
    ckpt=torch.load(best_path,map_location=DEVICE,weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    test_ds=CWRUDataset(test['X_pst_test'],test['X_rp_test'],der,test['y_test'],False)
    test_loader=DataLoader(test_ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=NUM_WORKERS)
    labels,preds=collect_diagnostics(model,test_loader,run_dir/'target_test_diagnostics.npz','test')
    infer_mean,infer_sd=inference_benchmark(model,test_ds)
    result.update(model_inference_ms=infer_mean,model_inference_sd_ms=infer_sd)
    pd.DataFrame({'sample_id':[f'test_{i:07d}' for i in range(len(labels))], 'true':labels,'predicted':preds}).to_csv(run_dir/'test_predictions.csv',index=False)
    acc=accuracy_score(labels,preds); pr,rc,f1,_=precision_recall_fscore_support(labels,preds,labels=np.arange(NUM_CLASSES),average=None,zero_division=0)
    wp,wr,wf1,_=precision_recall_fscore_support(labels,preds,average='weighted',zero_division=0); mf1=float(np.mean(f1)); cm=confusion_matrix(labels,preds,labels=np.arange(NUM_CLASSES))
    report=classification_report(labels,preds,labels=list(range(NUM_CLASSES)),target_names=CLASS_NAMES,digits=4,zero_division=0)
    (run_dir/'classification_report.txt').write_text(report,encoding='utf-8')
    fig,ax=plt.subplots(figsize=(11,9)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.tight_layout(); fig.savefig(run_dir/'confusion_matrix.png',dpi=300); plt.close(fig)
    result.update({'seed':seed,'best_epoch':best_epoch,'best_val_acc':float(best_val),'test_acc':float(acc),'weighted_f1':float(wf1),'macro_f1':mf1,'precision':pr.tolist(),'recall':rc.tolist(),'f1':f1.tolist(),'confusion_matrix':cm.tolist(),'best_model_path':str(best_path)})
    (run_dir/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Test accuracy={acc:.4f}; weighted-F1={wf1:.4f}; macro-F1={mf1:.4f}',flush=True)
    del model,ckpt,test_ds,test_loader; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result


def main(evaluate_frozen=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate-frozen', action='store_true', help='Evaluate already frozen checkpoints; no training')
    args,_=parser.parse_known_args()  # also supports Jupyter kernel arguments
    if evaluate_frozen is not None: args.evaluate_frozen=bool(evaluate_frozen)
    if not args.evaluate_frozen and any(RESULTS_DIR.glob('run_*/best_model.pth')):
        raise FileExistsError('Existing checkpoints; archive result directory before a new experiment')
    print(f'Device={DEVICE}; seeds={RANDOM_SEEDS}; batch={BATCH_SIZE}; DER_line W={THEILER_W}, l_min={MIN_DER_LINE}')
    print(f'Periodic initialization: Fs={FS:.1f} Hz, source RPM={SOURCE_RPM:.1f}, rotation period={ROTATION_PERIOD_SAMPLES:.3f} samples, factors={PERIOD_FACTORS}, init={CWRU_INIT_PERIODS}',flush=True)
    print('DANN target: unlabeled Adapt only; Test: final evaluation only; TTA: disabled')
    data,rp_size=load_data()
    print(f'Original binary RP size={rp_size}; CNN RP size=64')
    frozen_path=RESULTS_DIR/'frozen_training_runs.json'
    if not args.evaluate_frozen:
        ders=make_der(data,rp_size)
        results=[]
        for i,seed in enumerate(RANDOM_SEEDS):
            t=time.time(); results.append(train_one(seed,i,data,ders)); print(f'Run {i+1} finished in {(time.time()-t)/60:.1f} min')
        frozen_path.write_text(json.dumps(results,indent=2),encoding='utf-8')
        vals=[r['best_val_acc'] for r in results]
        print(f'Source validation: {np.mean(vals):.4f} +/- {np.std(vals,ddof=1):.4f}')
        print('Checkpoints frozen. Target Test NOT loaded. Use --evaluate-frozen only after protocol is fixed.')
        return
    results=json.loads(frozen_path.read_text(encoding='utf-8'))
    if [r['seed'] for r in results]!=RANDOM_SEEDS: raise ValueError('Frozen seed list mismatch')
    if not all(Path(r['best_model_path']).is_file() for r in results): raise FileNotFoundError('Missing frozen checkpoint')
    test=load(DATA_PATH.parent/'cwru_final_test.joblib')
    test['y_test']=np.load(DATA_PATH.parent/'cwru_final_test_labels.npy',allow_pickle=False)
    if not (len(test['X_pst_test'])==len(test['X_rp_test'])==len(test['X_rp_full_packed_test'])==len(test['y_test'])): raise ValueError('Test counts mismatch')
    if not np.isin(test['y_test'],np.arange(NUM_CLASSES)).all(): raise ValueError('Invalid test labels')
    if test['hyperparams']!=data['hyperparams']: raise ValueError('Test feature configuration mismatch')
    if test['X_pst_test'].shape[1:]!=(3,1000,7) or test['X_rp_test'].shape[1:]!=(3,64,64): raise ValueError('Test shape mismatch')
    der_test=compute_der_from_packed(test['X_rp_full_packed_test'],rp_size)
    results=[evaluate_final(r,test,der_test) for r in results]
    keys=('test_acc','weighted_f1','macro_f1','best_val_acc','training_minutes','model_inference_ms')
    summary={k:{'mean':float(np.mean([r[k] for r in results])),'std':float(np.std([r[k] for r in results],ddof=1) if len(results)>1 else 0.0),'values':[float(r[k]) for r in results]} for k in keys}
    config={
        'source_domain':'CWRU 3HP',
        'target_domain':'CWRU 0HP',
        'preprocessing_artifact':str(DATA_PATH),
        'preprocessing_version':'3HP_to_0HP_tau234',
        'PST_parameters':[
            {'m':3,'tau':2}, {'m':5,'tau':3}, {'m':7,'tau':4}
        ],
        'PST_valid_lengths':[1020,1012,1000],
        'PST_common_valid_length':1000,
        'PST_input_shape':'[N,3,1000,7]',
        'PST_temporal_alignment':'truncate to shortest valid reconstruction; no temporal zero-padding',
        'PST_feature_alignment':'zero-pad feature dimension only to 7',
        'RP_percentages':[15,25,35],
        'RP_full_size':rp_size,'RP_downsample_factor':2,
        'RP_CNN_size':64,
        'RP_input':'binary 0/1; nearest-neighbor resize; full-resolution packed RP for DER_line',
        'source_split':'3HP random non-overlapping blocks 80/20; block length 10240',
        'target_split':'0HP random non-overlapping blocks 50/50; block length 10240',
        'period_initialization':'P_i0 = factor_i * 60*Fs/SOURCE_RPM',
        'source_rpm':SOURCE_RPM,
        'sampling_frequency_hz':FS,
        'rotation_period_samples':ROTATION_PERIOD_SAMPLES,
        'period_factors':list(PERIOD_FACTORS),
        'initial_periods_samples':list(CWRU_INIT_PERIODS),
        'DER_formula':'sum(l^2 for l>=3)/((N-W-1)*E_off_upper), mean over three RP percentage scales',
        'THEILER_W':THEILER_W,
        'MIN_DER_LINE':MIN_DER_LINE,
        'SUPCON_temperature':SUPCON_TEMPERATURE,
        'SUPCON_weight':SUPCON_WEIGHT,
        'DANN_start_epoch':DANN_START_EPOCH,
        'DANN_rampup_epochs':DANN_RAMPUP_EPOCHS,
        'DANN_warmup_target_forward':True,'DANN_max_alpha':DANN_MAX_ALPHA,'DANN_schedule':'alpha on GRL and domain loss; encoder scaling alpha squared',
        'MIN_SELECTION_EPOCH':MIN_SELECTION_EPOCH,
        'random_seeds':RANDOM_SEEDS,
        'TTA':False,
        'post_training_RPM_correction':False,
        'target_adapt_labels_used':False,
        'target_test_used_for_training_or_selection':False
    }
    (RESULTS_DIR/'results_summary.json').write_text(json.dumps({'summary':summary,'runs':results,'config':config},indent=2),encoding='utf-8')
    import pandas as pd
    pd.DataFrame(results).to_csv(RESULTS_DIR/'all_runs_results.csv',index=False)
    period_files=sorted(RESULTS_DIR.glob('run_*/learned_periods.csv'))
    if period_files:
        pd.concat([pd.read_csv(f) for f in period_files],ignore_index=True).to_csv(RESULTS_DIR/'learned_periods_all_seeds.csv',index=False)
    print('\n===== FIVE-RUN SUMMARY =====')
    for k,v in summary.items(): print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f}")
    print(f'Results saved to: {RESULTS_DIR.resolve()}')

if __name__=='__main__': main()
