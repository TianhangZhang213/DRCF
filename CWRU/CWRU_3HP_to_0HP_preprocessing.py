# -*- coding: utf-8 -*-
"""CWRU 3HP->0HP preprocessing: tau=[2,3,4], common-valid-length PST, raw-block split, binary RP."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json, hashlib, random
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from joblib import dump
from pyts.image import RecurrencePlot
from skimage.transform import resize
from tqdm.auto import tqdm

# ---------------- Configuration ----------------
MAT_DIR_3HP = Path(os.environ.get("CWRU_MAT_DIR_3HP", "3HP"))
MAT_DIR_0HP = Path(os.environ.get("CWRU_MAT_DIR_0HP", "0HP"))
OUTPUT_DIR = Path(os.environ.get("CWRU_OUTPUT_DIR", "processed_datasets_CWRU_3HP_to_0HP_BLOCK_RP512_RP152535"))
FS = 12000.0
SEGMENT_LENGTH = 1024
STRIDE = 512
RP_SIZE = 64
MULTI_SCALE_PARAMS = [{"m":3,"tau":2},{"m":5,"tau":3},{"m":7,"tau":4}]
RP_PERCENTAGES = [15,25,35]
RP_DOWNSAMPLE_FACTOR = 2
RP_FULL_SIZE = SEGMENT_LENGTH // RP_DOWNSAMPLE_FACTOR
MAX_M = 7
BLOCK_LENGTH = 10 * SEGMENT_LENGTH
SOURCE_VAL_RATIO = 0.20
TARGET_ADAPT_RATIO = 0.50
RANDOM_STATE = 42

CLASS_CONFIG = [
 {"fault_type":"0","fault_subtype":"0","file_0hp":"0_0.mat","var":"X097_DE_time","label":"de_normal","class_id":0},
 {"fault_type":"7","fault_subtype":"1","file_0hp":"7_0_1.mat","var":"X105_DE_time","label":"de_7_inner","class_id":1},
 {"fault_type":"7","fault_subtype":"2","file_0hp":"7_0_2.mat","var":"X118_DE_time","label":"de_7_ball","class_id":2},
 {"fault_type":"7","fault_subtype":"3","file_0hp":"7_0_3.mat","var":"X130_DE_time","label":"de_7_outer","class_id":3},
 {"fault_type":"14","fault_subtype":"1","file_0hp":"14_0_1.mat","var":"X169_DE_time","label":"de_14_inner","class_id":4},
 {"fault_type":"14","fault_subtype":"2","file_0hp":"14_0_2.mat","var":"X185_DE_time","label":"de_14_ball","class_id":5},
 {"fault_type":"14","fault_subtype":"3","file_0hp":"14_0_3.mat","var":"X197_DE_time","label":"de_14_outer","class_id":6},
 {"fault_type":"21","fault_subtype":"1","file_0hp":"21_0_1.mat","var":"X209_DE_time","label":"de_21_inner","class_id":7},
 {"fault_type":"21","fault_subtype":"2","file_0hp":"21_0_2.mat","var":"X222_DE_time","label":"de_21_ball","class_id":8},
 {"fault_type":"21","fault_subtype":"3","file_0hp":"21_0_3.mat","var":"X234_DE_time","label":"de_21_outer","class_id":9},
]

def set_seed():
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

def get_3hp_filename(c):
    return "0_3.mat" if c["fault_type"]=="0" else f'{c["fault_type"]}_3_{c["fault_subtype"]}.mat'

def digest_signal(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def load_de_signal(path, preferred):
    mat = loadmat(str(path))
    if preferred in mat:
        var = preferred
    else:
        candidates = [k for k,v in mat.items()
                      if not k.startswith("__") and k.endswith("DE_time") and isinstance(v,np.ndarray)]
        if len(candidates) != 1:
            raise KeyError(f"{path}: expected '{preferred}', DE_time candidates={candidates}; verify file-variable mapping.")
        var = candidates[0]
        print(f"[Variable fallback] {path.name}: {preferred} -> {var}")
    x = np.asarray(mat[var],dtype=np.float64).reshape(-1)
    if len(x) < 2*SEGMENT_LENGTH or not np.isfinite(x).all():
        raise ValueError(f"Invalid/short signal in {path}: n={len(x)}")
    return x,var

def partition_raw_blocks(x, domain, cfg, filename):
    """One MAT per class: split disjoint temporal blocks, not overlapping windows."""
    blocks = [(s,min(s+BLOCK_LENGTH,len(x)))
              for s in range(0,len(x),BLOCK_LENGTH)
              if min(s+BLOCK_LENGTH,len(x))-s >= SEGMENT_LENGTH]
    if len(blocks) < 2:
        raise ValueError(f"{filename}: only {len(blocks)} usable blocks; cannot create two subsets. Reduce BLOCK_LENGTH after checking signal length.")
    rng = np.random.default_rng(RANDOM_STATE + cfg["class_id"]*1009 + (0 if domain=="source" else 50000))
    order = rng.permutation(len(blocks))
    if domain == "source":
        n_hold = min(len(blocks)-1,max(1,int(round(len(blocks)*SOURCE_VAL_RATIO))))
        held = set(order[:n_hold].tolist())
        assignment = {i:("val" if i in held else "train") for i in range(len(blocks))}
    else:
        n_hold = min(len(blocks)-1,max(1,int(round(len(blocks)*TARGET_ADAPT_RATIO))))
        held = set(order[:n_hold].tolist())
        assignment = {i:("adapt" if i in held else "test") for i in range(len(blocks))}
    manifest=[]
    for i,(s,e) in enumerate(blocks):
        manifest.append({
            "domain":domain,"condition":cfg["label"],"class_id":cfg["class_id"],
            "source_file":filename,"raw_record_id":digest_signal(x),"block_id":i,
            "raw_start_sample":s,"raw_end_sample_exclusive":e,
            "subset":assignment[i],"split_seed":RANDOM_STATE,
            "split_unit":"non_overlapping_temporal_block_within_single_mat"})
    return blocks,assignment,manifest

def make_windows(x,blocks,assignment,subset,cfg,domain,filename):
    rows=[]
    for block_id,(bs,be) in enumerate(blocks):
        if assignment[block_id] != subset: continue
        for s in range(bs,be-SEGMENT_LENGTH+1,STRIDE):
            e=s+SEGMENT_LENGTH
            rows.append({"signal":x[s:e].copy(),"domain":domain,"subset":subset,
                         "condition":cfg["label"],"class_id":cfg["class_id"],
                         "source_file":filename,"block_id":block_id,
                         "start_sample":s,"end_sample_exclusive":e,
                         "window_id":f'{domain}_{cfg["class_id"]}_{block_id}_{s}'})
    return rows

def normalize_window(x):
    z=np.asarray(x,dtype=np.float64).copy()
    z-=z.mean()
    scale=np.max(np.abs(z))
    if not np.isfinite(scale) or scale<1e-12:
        raise ValueError("near-constant or invalid window")
    return (z/scale).astype(np.float32)

def phase_space_reconstruction(x,m,tau):
    t=len(x)-(m-1)*tau
    if t<=0: raise ValueError(f"invalid PST: N={len(x)}, m={m}, tau={tau}")
    return np.column_stack([x[i*tau:i*tau+t] for i in range(m)])

def build_binary_rp(x,percentage):
    """Return original-resolution binary RP and 64x64 binary CNN image."""
    rp=RecurrencePlot(threshold="point",percentage=float(percentage))
    full=rp.fit_transform(np.asarray(x,dtype=np.float32)[::RP_DOWNSAMPLE_FACTOR].reshape(1,-1))[0]
    full=(full>0.5).astype(np.uint8)
    small=resize(full,(RP_SIZE,RP_SIZE),order=0,mode="edge",
                 anti_aliasing=False,preserve_range=True)
    return full,(small>=0.5).astype(np.uint8)

# Compute each scale's valid reconstruction length independently, then use
# the shortest valid length as the shared time dimension. No time-axis padding.
PST_VALID_LENGTHS = [
    SEGMENT_LENGTH - (p["m"] - 1) * p["tau"]
    for p in MULTI_SCALE_PARAMS
]
if any(t <= 0 for t in PST_VALID_LENGTHS):
    raise ValueError(f"Invalid PST scale lengths: {PST_VALID_LENGTHS}")
PST_COMMON_T = int(min(PST_VALID_LENGTHS))
PST_MAX_T = PST_COMMON_T  # Backward-compatible metadata key for older trainers.

def extract_window(raw):
    x=normalize_window(raw)
    pst_scales=[]
    for p in MULTI_SCALE_PARAMS:
        z=phase_space_reconstruction(x,p["m"],p["tau"])
        if len(z) < PST_COMMON_T:
            raise RuntimeError(
                f"Scale length {len(z)} is shorter than shared length {PST_COMMON_T}"
            )
        # Keep only the common valid time interval; never pad the time axis.
        z=z[:PST_COMMON_T]
        # Feature-axis alignment only: pad embedding dimension to MAX_M=7.
        if z.shape[1] < MAX_M:
            z=np.pad(z,((0,0),(0,MAX_M-z.shape[1])),mode="constant")
        if z.shape != (PST_COMMON_T, MAX_M):
            raise RuntimeError(f"Unexpected PST scale shape: {z.shape}")
        pst_scales.append(z.astype(np.float32))
    rp_pairs=[build_binary_rp(x,p) for p in RP_PERCENTAGES]
    rp_full=np.stack([v[0] for v in rp_pairs]).astype(np.uint8)
    rp_small=np.stack([v[1] for v in rp_pairs]).astype(np.uint8)
    # Store full-resolution RP compactly for DER_line; bitorder must match training.
    rp_full_packed=np.packbits(rp_full,axis=-1,bitorder="big")
    return (np.stack(pst_scales).astype(np.float32),rp_small,rp_full_packed)

def process_subset(rows,name):
    psts=[];rps=[];rp_full_packed=[];ys=[];meta=[];fails=[]
    for r in tqdm(rows,desc=f"Extract {name}"):
        try:
            p,rp,rpf=extract_window(r["signal"])
            psts.append(p);rps.append(rp);rp_full_packed.append(rpf)
            if name!="adapt": ys.append(int(r["class_id"]))
            meta.append({k:v for k,v in r.items() if k!="signal"})
        except Exception as exc:
            fails.append({"window_id":r["window_id"],"source_file":r["source_file"],"reason":repr(exc)})
    if not psts: raise RuntimeError(f"No valid windows for {name}")
    return (np.asarray(psts,dtype=np.float32),np.asarray(rps,dtype=np.uint8),
            np.asarray(rp_full_packed,dtype=np.uint8),
            None if name=="adapt" else np.asarray(ys,dtype=np.int64),meta,fails)

def counts(y,n):
    if y is None:return {}
    a=np.bincount(y,minlength=n)
    return {str(i):int(v) for i,v in enumerate(a)}

def main():
    set_seed()
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    if any((OUTPUT_DIR / n).exists() for n in ("cwru_3hp_to_0hp_drcf_tau234.joblib", "cwru_final_test.joblib", "cwru_final_test_labels.npy")):
        raise FileExistsError("Archive existing preprocessing artifacts before rerunning")
    rows={k:[] for k in ("train","val","adapt","test")}
    split_manifest=[];raw_manifest=[]
    print("CWRU 3HP source -> 0HP target | split raw blocks BEFORE windowing")
    for cfg in CLASS_CONFIG:
        for domain,folder,filename,subsets in [
            ("source",MAT_DIR_3HP,get_3hp_filename(cfg),("train","val")),
            ("target",MAT_DIR_0HP,cfg["file_0hp"],("adapt","test"))]:
            path=folder/filename
            if not path.exists(): raise FileNotFoundError(f"Missing MAT: {path}")
            x,var=load_de_signal(path,cfg["var"])
            blocks,assign,manifest=partition_raw_blocks(x,domain,cfg,filename)
            split_manifest.extend(manifest)
            raw_manifest.append({"domain":domain,"class":cfg["label"],"class_id":cfg["class_id"],
                                 "file":filename,"variable":var,"n_samples":len(x),
                                 "n_blocks":len(blocks),"sha256":digest_signal(x)})
            for subset in subsets:
                rows[subset].extend(make_windows(x,blocks,assign,subset,cfg,domain,filename))
            print(f'{cfg["label"]}: {domain} blocks={len(blocks)}; '+
                  ", ".join(f'{s}={sum(v==s for v in assign.values())}' for s in set(assign.values())))
    pd.DataFrame(split_manifest).to_csv(OUTPUT_DIR/"raw_block_split_manifest.csv",index=False)
    pd.DataFrame(raw_manifest).to_csv(OUTPUT_DIR/"raw_record_manifest.csv",index=False)
    for name in rows:
        manifest_items = [{k:v for k,v in r.items() if k!="signal"} for r in rows[name]]
        # The adaptation manifest is kept label-free as well as the adaptation arrays.
        if name == "adapt":
            for item in manifest_items:
                item.pop("class_id", None)
                item.pop("condition", None)
                item.pop("source_file", None)
                item.pop("window_id", None)
        pd.DataFrame(manifest_items).to_csv(
            OUTPUT_DIR/f"{name}_window_manifest.csv",index=False)

    # Audit all windows by original file and half-open intervals.
    # No purge is introduced: preserve the original random block allocation.
    audit=[]
    for left,right in (("train","val"),("adapt","test")):
        for fname in sorted({r["source_file"] for r in rows[left]} | {r["source_file"] for r in rows[right]}):
            aa=sorted((r["start_sample"],r["end_sample_exclusive"]) for r in rows[left] if r["source_file"]==fname)
            bb=sorted((r["start_sample"],r["end_sample_exclusive"]) for r in rows[right] if r["source_file"]==fname)
            i=j=0
            while i<len(aa) and j<len(bb):
                s,e=aa[i]; t,u=bb[j]
                if max(s,t)<min(e,u): raise RuntimeError(f"Window overlap: {fname} {left}/{right}")
                if e<=u: i+=1
                else: j+=1
            audit.append({"file":fname,"left":left,"right":right,"left_windows":len(aa),"right_windows":len(bb),"overlap":False})
    pd.DataFrame(audit).to_csv(OUTPUT_DIR/"interval_overlap_audit.csv",index=False)
    # Reject identical raw signals across distinct recordings (including domains).
    hashes=[r["sha256"] for r in raw_manifest]
    if len(hashes)!=len(set(hashes)): raise RuntimeError("Duplicate raw recording content detected")

    results={};failures=[]
    for name in ("train","val","adapt","test"):
        results[name]=process_subset(rows[name],name)
        failures += [{"subset":name,**f} for f in results[name][5]]
    pd.DataFrame(failures,columns=["subset","window_id","source_file","reason"]).to_csv(
        OUTPUT_DIR/"failed_windows.csv",index=False)

    # Save only successfully extracted windows in matching order. Audit metadata is not used by training.
    for role in results:
        records=results[role][4]
        frame=pd.DataFrame(records)
        frame.insert(0,'sample_id',[f'{role}_{i:07d}' for i in range(len(frame))])
        if role=='adapt':
            frame=frame[['sample_id']]
        frame.to_csv(OUTPUT_DIR/f'{role}_window_manifest.csv',index=False)
    for role in ('train','val','test'):
        if set(results[role][3].tolist()) != set(range(len(CLASS_CONFIG))):
            raise RuntimeError(f'{role}: missing classes')
    # Retain raw test windows for later noise experiments, in exact test-array order.
    raw_lookup={r['window_id']:r['signal'] for r in rows['test']}
    np.save(OUTPUT_DIR/'test_raw_windows.npy',np.stack([raw_lookup[r['window_id']] for r in results['test'][4]]))
    Xpt,Xrt,Xrft,yt,*_=results["train"]
    Xpv,Xrv,Xrfv,yv,*_=results["val"]
    Xpa,Xra,Xrfa,_,*_=results["adapt"]  # no target adaptation labels exported
    Xpe,Xre,Xrfe,ye,*_=results["test"]

    hyperparams={
        "FS":FS,"SEGMENT_LENGTH":SEGMENT_LENGTH,"STRIDE":STRIDE,
        "BLOCK_LENGTH":BLOCK_LENGTH,"RP_DOWNSAMPLE_FACTOR":RP_DOWNSAMPLE_FACTOR,"RP_SIZE":RP_SIZE,"RP_FULL_SIZE":RP_FULL_SIZE,
        "RP_PERCENTAGES":RP_PERCENTAGES,"MULTI_SCALE_PARAMS":MULTI_SCALE_PARAMS,
        "MAX_M":MAX_M,"PST_MAX_T":PST_MAX_T,"PST_VALID_LENGTHS":PST_VALID_LENGTHS,"PST_COMMON_T":PST_COMMON_T,"PST_TIME_ALIGNMENT":"crop all scales to shortest valid reconstruction length; no time padding","PST_FEATURE_ALIGNMENT":"zero-pad embedding feature dimension only to MAX_M",
        "NORMALIZATION":"per-window de-mean + max-absolute normalization",
        "RP_THRESHOLD":"pyts point threshold","RP_RESIZE":"nearest-neighbor; anti_aliasing=False; binary 0/1",
        "RP_FULL_STORAGE":"original-resolution binary RP packed with np.packbits(axis=-1, bitorder='big')",
        "RANDOM_STATE":RANDOM_STATE,
        "SOURCE_SPLIT":"80/20 non-overlapping temporal blocks",
        "TARGET_SPLIT":"50/50 non-overlapping temporal blocks",
        "TARGET_ADAPT_LABELS_EXPORTED":False}
    dataset={
        "X_pst_train":Xpt,"X_rp_train":Xrt,"X_rp_full_packed_train":Xrft,"y_train":yt,
        "X_pst_val":Xpv,"X_rp_val":Xrv,"X_rp_full_packed_val":Xrfv,"y_val":yv,
        "X_pst_adapt":Xpa,"X_rp_adapt":Xra,"X_rp_full_packed_adapt":Xrfa,
        "hyperparams":hyperparams,
        "info":{
            "source_domain":"3HP","target_domain":"0HP","num_classes":len(CLASS_CONFIG),
            "train_samples":len(yt),"val_samples":len(yv),
            "adapt_samples":len(Xpa),"test_samples":len(ye),
            "train_class_counts":counts(yt,len(CLASS_CONFIG)),
            "val_class_counts":counts(yv,len(CLASS_CONFIG)),
            "target_adapt_labels_omitted":True,
            "split_unit":"non-overlapping temporal blocks within each single MAT file",
            "independent_acquisition_recordings_claimed":False,
            "window_overlap_across_subsets_checked":True}}
    out=OUTPUT_DIR/"cwru_3hp_to_0hp_drcf_tau234.joblib"
    dump(dataset,out,compress=3)
    dump({'X_pst_test':Xpe,'X_rp_test':Xre,'X_rp_full_packed_test':Xrfe,'hyperparams':hyperparams},OUTPUT_DIR/'cwru_final_test.joblib',compress=3)
    np.save(OUTPUT_DIR/'cwru_final_test_labels.npy',ye,allow_pickle=False)
    dump(hyperparams,OUTPUT_DIR/"feature_hyperparams.joblib")
    for name,arr in (("train",Xrt),("val",Xrv),("adapt",Xra),("test",Xre)):
        vals=np.unique(arr)
        if not set(vals.tolist()).issubset({0,1}):
            raise RuntimeError(f"{name} RP is not binary: {vals}")
        print(f"{name}: PST={results[name][0].shape}; RP={arr.shape}; packed-full-RP={results[name][2].shape}; binary={vals.tolist()}")
    summary={"output":str(out.resolve()),"train":len(yt),"val":len(yv),
             "adapt":len(Xpa),"test":len(ye),"PST_MAX_T":PST_MAX_T,"PST_COMMON_T":PST_COMMON_T,"PST_VALID_LENGTHS":PST_VALID_LENGTHS,"RP_FULL_SIZE":RP_FULL_SIZE,
             "RP_PERCENTAGES":RP_PERCENTAGES,"MULTI_SCALE_PARAMS":MULTI_SCALE_PARAMS}
    (OUTPUT_DIR/"preprocessing_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\nDONE\n"+json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
