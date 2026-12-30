# -*- coding: utf-8 -*-
"""02_plb_phase2_extensions_stages6_9_v1.ipynb

Automatically generated from the Google Colab notebook.

Original file is located at
    https://colab.research.google.com/drive/1_nojuQJaISgIEMcBqYlOGNZZnR9qGXiJ?authuser=2

Google account: abm.yahiya.68@gmail.com
"""

"""
# **`NOTEBOOK 02 — READ-ONLY PRE-FLIGHT INSPECTION (ZERO WRITES / ZERO MUTATIONS)`**
"""

# ==============================================================================
# NOTEBOOK 02 — READ-ONLY PRE-FLIGHT INSPECTION (ZERO WRITES / ZERO MUTATIONS)
# Verifies: Drive, GPU/env, pipeline_config.yaml, runs/{active_image_version}/
#           02_visual_models/ checkpoints & layer keys, 03_calibration/,
#           04_fusion/, frozen_sensor/, and Stage 1-3 contract schemas.
# ==============================================================================
import os
import re
import sys
import json
import shutil
import inspect
import tarfile
import platform
import importlib.metadata
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

# 1) Auto-mount Google Drive (read-only usage below)
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WORKSPACE_ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CONFIG_PATH = WORKSPACE_ROOT / "pipeline_config.yaml"

assert WORKSPACE_ROOT.exists(), f"Workspace root not found: {WORKSPACE_ROOT}"
print("=" * 84)
print(f"PRE-FLIGHT READ-ONLY INSPECTION | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"Workspace root: {WORKSPACE_ROOT}")
print("=" * 84)

# 2) Hardware, Runtime & Installed Packages
print("\n[1/7] RUNTIME, GPU & PACKAGE AVAILABILITY")
print(f"  Python    : {platform.python_version()} | OS: {platform.system()} {platform.release()}")
print(f"  CPU cores : {os.cpu_count()}")

if Path("/proc/meminfo").exists():
    mem_info = dict(
        (line.split(":")[0], int(line.split(":")[1].strip().split()[0]))
        for line in Path("/proc/meminfo").read_text().splitlines()
        if ":" in line and line.split(":")[1].strip().split()[0].isdigit()
    )
    tot_gb = mem_info.get("MemTotal", 0) / (1024 ** 2)
    avail_gb = mem_info.get("MemAvailable", 0) / (1024 ** 2)
    print(f"  RAM       : {tot_gb:.2f} GB total | {avail_gb:.2f} GB available")

disk = shutil.disk_usage("/content")
print(f"  /content  : {disk.free / (1024**3):.2f} GB free / {disk.total / (1024**3):.2f} GB total")

import torch
print(f"  PyTorch   : {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU       : {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB | CUDA: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()}")
else:
    print("  GPU       : NONE (CPU runtime)")

pkg_names = [
    "PyYAML", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn",
    "torchvision", "pillow", "opencv-python", "opencv-python-headless",
    "albumentations", "timm", "onnx", "onnxruntime", "matplotlib", "tqdm"
]
pkg_status = []
for p in pkg_names:
    try:
        pkg_status.append(f"{p}={importlib.metadata.version(p)}")
    except importlib.metadata.PackageNotFoundError:
        pkg_status.append(f"{p}=MISSING")
print("  Packages  :", " | ".join(pkg_status))

# 3) Helpers
def fmt_size(n_bytes):
    if n_bytes >= 1024 ** 3:
        return f"{n_bytes / (1024 ** 3):.2f} GB"
    if n_bytes >= 1024 ** 2:
        return f"{n_bytes / (1024 ** 2):.2f} MB"
    if n_bytes >= 1024:
        return f"{n_bytes / 1024:.1f} KB"
    return f"{n_bytes} B"

def list_dir_recursive(base: Path, max_files=120):
    if not base.exists():
        print(f"  [MISSING DIR] {base}")
        return []
    files = sorted([p for p in base.rglob("*") if p.is_file()])
    for p in files[:max_files]:
        st = p.stat()
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"  {str(p.relative_to(base)):55s} | {fmt_size(st.st_size):>9s} | {mtime}")
    if len(files) > max_files:
        print(f"  ... (+{len(files) - max_files} more files)")
    return files

def dump_json_safe(path: Path, max_chars=12000):
    print(f"\n  --- JSON: {path.name} ({path.parent.name}/) ---")
    if not path.exists():
        print(f"  [MISSING] {path}")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = json.dumps(data, indent=2)
    if len(raw) <= max_chars:
        print(raw)
    else:
        print(f"  [TRUNCATED: {len(raw):,} chars > {max_chars:,}; printing structure summary]")
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, (int, float, bool, str)) or v is None:
                    print(f"    {k}: {repr(v)[:200]}")
                elif isinstance(v, dict):
                    sub = json.dumps(v)
                    print(f"    {k}: dict(len={len(v)}, keys={list(v.keys())[:20]})"
                          + (f" -> {sub[:300]}" if len(sub) <= 300 else ""))
                elif isinstance(v, list):
                    print(f"    {k}: list(len={len(v)}, first={repr(v[:2])[:200]})")
        else:
            print(f"    top_type={type(data).__name__}, len={len(data) if hasattr(data, '__len__') else 'n/a'}")
    return data

# 4) Workspace Top-Level & pipeline_config.yaml
print("\n[2/7] WORKSPACE ROOT & pipeline_config.yaml")
for p in sorted(WORKSPACE_ROOT.iterdir()):
    tag = "[DIR ]" if p.is_dir() else f"[{fmt_size(p.stat().st_size):>8s}]"
    print(f"  {tag} {p.name}")

print(f"\n  --- {CONFIG_PATH.name} ---")
assert CONFIG_PATH.exists(), f"Missing config: {CONFIG_PATH}"
cfg_text = CONFIG_PATH.read_text(encoding="utf-8")
print(cfg_text.rstrip())

cfg = None
try:
    import yaml
    cfg = yaml.safe_load(cfg_text)
except Exception as e:
    print(f"  [WARN] yaml.safe_load failed ({e}); using regex fallback.")

active_ver = None
if isinstance(cfg, dict) and "active_image_version" in cfg:
    active_ver = str(cfg["active_image_version"])
else:
    m = re.search(r"active_image_version\s*:\s*['\"]?([^\s'\"#]+)", cfg_text)
    if m:
        active_ver = m.group(1)
print(f"\n  >> Resolved active_image_version = {active_ver!r}")

# 5) frozen_sensor/, data_registry/ & runs/{active_image_version}/ tree
print("\n[3/7] DIRECTORY STRUCTURE (frozen_sensor, data_registry, active run)")
print("  >> frozen_sensor/:")
list_dir_recursive(WORKSPACE_ROOT / "frozen_sensor", max_files=30)

print("\n  >> data_registry/ (top 2 levels):")
dr = WORKSPACE_ROOT / "data_registry"
if dr.exists():
    for p in sorted(dr.iterdir()):
        tag = "[DIR ]" if p.is_dir() else f"[{fmt_size(p.stat().st_size):>8s}]"
        print(f"    {tag} {p.name}")
        if p.is_dir():
            for c in sorted(p.iterdir())[:20]:
                ctag = "[DIR ]" if c.is_dir() else f"[{fmt_size(c.stat().st_size):>8s}]"
                print(f"      {ctag} {c.name}")
else:
    print("    [MISSING] data_registry/")

# Stream first 8 tar entries if dataset.tar found (zero extraction)
tar_candidates = list(WORKSPACE_ROOT.rglob("*.tar*"))
tar_candidates = [t for t in tar_candidates if "runs" not in t.parts and t.is_file() and (t.name.endswith(".tar") or t.name.endswith(".tar.gz") or t.name.endswith(".tgz"))]
if tar_candidates:
    print("\n  >> Tar archives found (showing first 8 streaming entries of first match):")
    for t in tar_candidates[:5]:
        print(f"    {t.relative_to(WORKSPACE_ROOT)} ({fmt_size(t.stat().st_size)})")
    try:
        with tarfile.open(tar_candidates[0], mode="r|*") as tf:
            sample = []
            for idx, member in enumerate(tf):
                sample.append(f"{member.name} ({'dir' if member.isdir() else fmt_size(member.size)})")
                if idx >= 7:
                    break
        print("    Sample members:", sample)
    except Exception as e:
        print(f"    [WARN] Could not peek tar stream: {e}")

runs_dir = WORKSPACE_ROOT / "runs"
print(f"\n  >> runs/ versions: {[p.name for p in sorted(runs_dir.iterdir())]}" if runs_dir.exists() else "\n  >> [MISSING] runs/")

run_root = runs_dir / active_ver if active_ver else None
if run_root and run_root.exists():
    print(f"\n  >> runs/{active_ver}/ immediate entries:")
    for p in sorted(run_root.iterdir()):
        print(f"    {'[DIR ]' if p.is_dir() else '[FILE]'} {p.name}")
    for sub in ["01_manifest", "02_visual_models", "03_calibration", "04_fusion", "04_fusion_exp4", "05_final_audit"]:
        sp = run_root / sub
        if sp.exists():
            print(f"\n  >> runs/{active_ver}/{sub}/:")
            list_dir_recursive(sp, max_files=80)
        elif sub != "04_fusion_exp4":
            print(f"\n  >> runs/{active_ver}/{sub}/: [NOT FOUND]")
else:
    print(f"  [MISSING] run_root={run_root}")

# 6) Deep Inspection of Stage 2 Checkpoints & Stage 2/3/4 JSONs
print("\n[4/7] STAGE 2 CHECKPOINT STRUCTURE & METADATA")
s2_dir = run_root / "02_visual_models" if run_root else None
if s2_dir and s2_dir.exists():
    pt_files = sorted(list(s2_dir.rglob("*.pt")) + list(s2_dir.rglob("*.pth")))
    print(f"  Checkpoints found ({len(pt_files)}):")
    for pf in pt_files:
        print(f"    {str(pf.relative_to(s2_dir)):55s} | {fmt_size(pf.stat().st_size):>9s}")

    # Dump small JSON files inside 02_visual_models/
    s2_jsons = sorted(s2_dir.rglob("*.json"))
    for jf in s2_jsons[:8]:
        dump_json_safe(jf, max_chars=5000)

    # Inspect ONE representative winner checkpoint (prefer V2_SegCORAL)
    rep_ckpts = [p for p in pt_files if "v2" in str(p).lower() or "coral" in str(p).lower()]
    rep_ckpt = rep_ckpts[0] if rep_ckpts else (pt_files[0] if pt_files else None)
    if rep_ckpt is not None:
        print(f"\n  --- Inspecting representative checkpoint: {rep_ckpt.relative_to(s2_dir)} ---")
        load_kwargs = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_kwargs["weights_only"] = False
        ckpt = torch.load(rep_ckpt, **load_kwargs)
        print(f"  Top-level type: {type(ckpt).__name__}")
        sd = None
        if isinstance(ckpt, dict):
            print(f"  Top-level keys: {list(ckpt.keys())}")
            for k, v in ckpt.items():
                if k in ("model_state_dict", "state_dict", "model", "optimizer_state_dict", "optimizer", "scheduler_state_dict"):
                    if isinstance(v, dict):
                        print(f"    {k}: dict(len={len(v)})")
                    else:
                        print(f"    {k}: {type(v).__name__}")
                elif not torch.is_tensor(v):
                    s = repr(v)
                    print(f"    {k}: {s[:400]}{'...' if len(s) > 400 else ''}")
            for cand in ("model_state_dict", "state_dict", "model"):
                if cand in ckpt and isinstance(ckpt[cand], dict):
                    sd = ckpt[cand]
                    break
            if sd is None and ckpt and all(torch.is_tensor(v) for v in list(ckpt.values())[:20]):
                sd = ckpt
        if isinstance(sd, dict):
            keys = list(sd.keys())
            n_params = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
            prefixes = Counter(k.split(".")[0] for k in keys)
            print(f"  state_dict tensors: {len(keys)} | total elements: {n_params:,} ({n_params/1e6:.2f}M)")
            print(f"  Top-level module prefixes: {dict(prefixes)}")
            print("  First 10 keys:")
            for k in keys[:10]:
                v = sd[k]
                print(f"    {k:55s} | {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__} | {v.dtype if torch.is_tensor(v) else ''}")
            print("  Last 12 keys:")
            for k in keys[-12:]:
                v = sd[k]
                print(f"    {k:55s} | {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__} | {v.dtype if torch.is_tensor(v) else ''}")
            head_keys = [k for k in keys if any(tok in k.lower() for tok in ("coral", "seg", "head", "final", "out", "fc", "cutpoint", "bias_ord"))]
            print(f"  Head/CORAL/Out keys ({len(head_keys)} total, showing up to 30):")
            for k in head_keys[:30]:
                v = sd[k]
                print(f"    {k:55s} | {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__}")
        del ckpt
else:
    print("  [MISSING] 02_visual_models/")

print("\n[5/7] STAGE 3 & STAGE 4 JSON PARAMETERS")
if run_root:
    dump_json_safe(run_root / "03_calibration" / "calibration_params.json", max_chars=15000)
    dump_json_safe(run_root / "04_fusion" / "fusion_summary.json", max_chars=15000)
    # Also surface any extra JSON files in 03_calibration / 04_fusion just in case filenames differ
    for sub in ("03_calibration", "04_fusion"):
        sp = run_root / sub
        if sp.exists():
            extras = [p.name for p in sorted(sp.glob("*.json")) if p.name not in ("calibration_params.json", "fusion_summary.json")]
            if extras:
                print(f"  Additional JSONs in {sub}/: {extras}")

# 7) Contract CSV / Parquet Schema Probe (Read-Only)
print("\n[6/7] CONTRACT SCHEMAS (image_manifest, Stage 2/3 parquets, monthly prior)")
import pandas as pd

def probe_table(path: Path, show_all=False):
    print(f"\n  --- Table: {path.relative_to(WORKSPACE_ROOT) if path.exists() else path.name} ---")
    if not path.exists():
        print(f"  [MISSING] {path}")
        return
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    print(f"  shape={df.shape}")
    print(f"  columns={list(df.columns)}")
    if "split" in df.columns:
        print(f"  splits={df['split'].value_counts(dropna=False).to_dict()}")
    if "model_variant" in df.columns:
        print(f"  model_variant={df['model_variant'].value_counts(dropna=False).to_dict()}")
    if "variant" in df.columns:
        print(f"  variant={df['variant'].value_counts(dropna=False).to_dict()}")
    if show_all:
        print(df.to_string())
    else:
        print("  sample row[0]:")
        row0 = df.iloc[0].to_dict()
        for k, v in row0.items():
            print(f"    {k}: {repr(v)[:140]}")

if run_root:
    probe_table(run_root / "01_manifest" / "image_manifest.csv")
    # Stage 2 parquets
    s2_parq = sorted((run_root / "02_visual_models").glob("*.parquet")) if (run_root / "02_visual_models").exists() else []
    for p in s2_parq[:3]:
        probe_table(p)
    # Stage 3 parquets
    s3_parq = sorted((run_root / "03_calibration").glob("*.parquet")) if (run_root / "03_calibration").exists() else []
    for p in s3_parq[:3]:
        probe_table(p)

probe_table(WORKSPACE_ROOT / "frozen_sensor" / "p_clim_monthly_prior.parquet", show_all=True)

print("\n[7/7] READ-ONLY CHECK COMPLETE")
print("  Zero files were created, modified, or deleted on Drive or locally.")
print("=" * 84)

"""
# **`STAGE 6 — ROBUSTNESS, FIELD-CORRUPTION STRESS TEST & FUSION-UNDER-DEGRADATION`**
"""

# ==============================================================================
# STAGE 6 — ROBUSTNESS, FIELD-CORRUPTION STRESS TEST & FUSION-UNDER-DEGRADATION
# Notebook: 02_plb_phase2_extensions_stages6_9_v1.ipynb
# Outputs : /content/drive/MyDrive/2nd Phase PLB Workspace/runs/{active_image_version}/06_robustness_stress/
# Rules   : Single-cell copy-safe | Auto-mounts Drive | Version-agnostic |
#           Zero mutation to frozen_sensor/, data_registry/, or Stages 01–05 |
#           Strict unlinked-cohort honesty (no fabricated 1-to-1 field pairings)
# ==============================================================================
import os
import io
import json
import time
import math
import shutil
import hashlib
import tarfile
import inspect
import warnings
from pathlib import Path
from datetime import datetime, timezone

import yaml
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t as student_t, spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------ USER SWITCHES ---------------------------------
ALLOW_CPU_RUN       = False   # Keep Colab on T4 GPU (~3.8 min).
FORCE_RECOMPUTE     = False   # False = resume from cache_preds/*.parquet on Drive if present.
MC_CONCORDANT_DRAWS = 50      # Deterministic draws for semi-synthetic ClassConcordant_RealWeather_MC
BOOTSTRAP_B         = 2000    # Paired image-level bootstrap replicates for 95% CIs on dNLL / dRPS
GLOBAL_SEED         = 42
EVAL_SIZE           = 256
# ------------------------------------------------------------------------------

t_stage_start = time.time()
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_NEAREST  = getattr(Image, "Resampling", Image).NEAREST
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4plus"]
CAL_P_COLS  = [f"p_cal_c{i}" for i in range(5)]
N_CLASSES   = 5
N_RISK      = 3

# 1) Auto-mount Drive & load central pipeline_config.yaml
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH}"

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER    = str(CFG["active_image_version"])
FROZEN_DIR = Path(CFG["paths"]["frozen_sensor_dir"])
REG_DIR    = Path(CFG["paths"]["data_registry_root"])
RUN_DIR    = Path(CFG["paths"]["runs_root"]) / IMG_VER
CACHE_ROOT = Path("/content/_plb_cache") / IMG_VER  # local temp only; never final artifacts

OUT_DIR    = RUN_DIR / "06_robustness_stress"
PRED_CACHE = OUT_DIR / "cache_preds"
FIG_DIR    = OUT_DIR / "figures"
for d in (OUT_DIR, PRED_CACHE, FIG_DIR, CACHE_ROOT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    BATCH_SIZE = 32
    gpu_name = torch.cuda.get_device_name(0)
else:
    BATCH_SIZE = 8
    gpu_name = "NONE (CPU)"

print("=" * 88)
print(f"STAGE 6 — ROBUSTNESS & FUSION-UNDER-DEGRADATION | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"active_image_version : {IMG_VER}")
print(f"Device               : {DEVICE} ({gpu_name}) | batch_size={BATCH_SIZE} | FP32 parity mode")
print(f"Output dir (Drive)   : {OUT_DIR}")
print("=" * 88)

# 2) Helper utilities
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def stable_int(s: str) -> int:
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8], 16)

def sev_to_class(sev_pct, le_bounds=True):
    s = np.asarray(sev_pct, dtype=float)
    y = np.zeros(len(s), dtype=int)
    if le_bounds:
        y[(s > 0.0) & (s <= 10.0)]  = 1
        y[(s > 10.0) & (s <= 20.0)] = 2
        y[(s > 20.0) & (s <= 30.0)] = 3
        y[s > 30.0]                 = 4
    else:
        y[(s > 0.0) & (s < 10.0)]   = 1
        y[(s >= 10.0) & (s < 20.0)] = 2
        y[(s >= 20.0) & (s < 30.0)] = 3
        y[s >= 30.0]                = 4
    return y

def safe_extract_tar(tar_path: Path, dest: Path, expected_sha: str):
    marker = dest / ".extracted_sha256"
    if marker.exists() and marker.read_text().strip() == expected_sha:
        print(f"  [CACHE OK] Local tar cache valid ({dest})")
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    print(f"  [EXTRACT] Unpacking {tar_path.name} -> {dest} (temp local cache only)...")
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Unsafe tar member path blocked: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"Unexpected link in dataset tar: {m.name}")
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(dest, members=members, filter="data")
        else:
            tf.extractall(dest, members=members)
    marker.write_text(expected_sha)
    print(f"  [EXTRACT DONE] {len(members)} members extracted.")

def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

def compute_qwk(y_true, y_pred):
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if np.array_equal(yt, yp):
        return 1.0
    if len(np.unique(yt)) < 2 and len(np.unique(yp)) < 2:
        return 1.0 if yt[0] == yp[0] else 0.0
    q = cohen_kappa_score(yt, yp, weights="quadratic", labels=list(range(N_CLASSES)))
    return float(q) if np.isfinite(q) else 0.0

def compute_rps(probs, y_true):
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = np.cumsum(np.eye(N_CLASSES)[y], axis=1)[:, :-1]
    return np.mean((cdf_p - cdf_y) ** 2, axis=1)

def compute_ece(probs, y_true, n_bins=10):
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    conf = np.max(P, axis=1)
    pred = np.argmax(P, axis=1)
    corr = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf < hi) if b < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)

def compute_aurc(probs, y_true):
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    conf = np.max(P, axis=1)
    err = (np.argmax(P, axis=1) != y).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cum_risk = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    return float(np.mean(cum_risk))

def prob_metrics(probs, y_true, nb_mask=None):
    P = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y = np.asarray(y_true, dtype=int)
    nll_arr = -np.log(P[np.arange(len(y)), y])
    Y = np.eye(N_CLASSES)[y]
    brier_arr = np.sum((P - Y) ** 2, axis=1)
    rps_arr = compute_rps(P, y)
    pred = np.argmax(P, axis=1)
    out = {
        "NLL": float(np.mean(nll_arr)),
        "Brier": float(np.mean(brier_arr)),
        "RPS": float(np.mean(rps_arr)),
        "ECE_10": compute_ece(P, y, 10),
        "AURC": compute_aurc(P, y),
        "QWK": compute_qwk(y, pred),
        "ord_MAE": float(np.mean(np.abs(pred - y))),
        "macro_F1": float(f1_score(y, pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
        "acc": float(np.mean(pred == y)),
        "mean_conf": float(np.mean(np.max(P, axis=1))),
    }
    if nb_mask is not None and np.any(nb_mask):
        out["NB_NLL"] = float(np.mean(nll_arr[nb_mask]))
        out["NB_RPS"] = float(np.mean(rps_arr[nb_mask]))
    else:
        out["NB_NLL"] = np.nan
        out["NB_RPS"] = np.nan
    return out, nll_arr, rps_arr, brier_arr

def paired_bootstrap_ci(diff_arr, B=2000, seed=42):
    d = np.asarray(diff_arr, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

def fuse_ipf_batch(p_vis, p_env, p_clim_r, p_r_given_c):
    """Exact prior-corrected Bayesian fusion matching Stage 4."""
    pv = np.asarray(p_vis, dtype=np.float64)
    pw = np.asarray(p_env, dtype=np.float64)
    if pw.ndim == 1:
        pw = np.broadcast_to(pw[None, :], (pv.shape[0], N_RISK))
    pc = np.asarray(p_clim_r, dtype=np.float64)
    ratio = pw / np.clip(pc[None, :], 1e-15, None)
    lik   = ratio @ p_r_given_c.T
    unnorm = pv * lik
    Z = np.sum(unnorm, axis=1, keepdims=True)
    return np.where(Z > 0, unnorm / Z, pv)

def load_torch_ckpt(path: Path):
    kw = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kw["weights_only"] = False
    return torch.load(path, **kw)

def parse_risk_cls(series):
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(int).values
        assert set(np.unique(vals)).issubset({0, 1, 2}), f"Unexpected numeric y_cls values: {np.unique(vals)}"
        return vals
    mapping = {
        "0": 0, "low": 0, "r0_low": 0, "r0": 0,
        "1": 1, "mod": 1, "moderate": 1, "r1_mod": 1, "r1": 1,
        "2": 2, "high": 2, "r2_high": 2, "r2": 2,
    }
    s_low = series.astype(str).str.strip().str.lower()
    out = s_low.map(mapping)
    assert out.notna().all(), f"Unmapped y_cls strings: {s_low[out.isna()].unique()[:10]}"
    return out.astype(int).values

def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan, np.nan
    r, p = spearmanr(x[ok], y[ok])
    return float(r), float(p)

# 3) Load sealed contracts + Stage 2 checkpoints + early GPU ETA guard
print("\n[1/7] LOADING SEALED CONTRACTS (READ-ONLY)")
PATHS = {
    "dataset_tar":   REG_DIR / IMG_VER / "dataset.tar",
    "sensor_ready":  FROZEN_DIR / "sensor_fusion_ready.parquet",
    "manifest":      RUN_DIR / "01_manifest" / "image_manifest.csv",
    "winner_info":   RUN_DIR / "02_visual_models" / "winner_info.json",
    "vis_raw":       RUN_DIR / "02_visual_models" / "visual_preds_raw.parquet",
    "cal_params":    RUN_DIR / "03_calibration" / "calibration_params.json",
    "vis_cal":       RUN_DIR / "03_calibration" / "visual_probs_calibrated.parquet",
    "fusion_sum":    RUN_DIR / "04_fusion" / "fusion_summary.json",
    "fusion_grid":   RUN_DIR / "04_fusion" / "fusion_cartesian_grid.csv",
}
for k, p in PATHS.items():
    assert p.exists(), f"Missing required sealed file [{k}]: {p}"

winner_info = json.loads(PATHS["winner_info"].read_text(encoding="utf-8"))
cal_params  = json.loads(PATHS["cal_params"].read_text(encoding="utf-8"))
fusion_sum  = json.loads(PATHS["fusion_sum"].read_text(encoding="utf-8"))

tar_sha = sha256_file(PATHS["dataset_tar"])
ds_sha_expected = str(winner_info["dataset_sha256"])
assert cal_params["dataset_sha256"] == ds_sha_expected, "dataset_sha256 mismatch S2 vs S3!"
assert fusion_sum["dataset_sha256"] == ds_sha_expected, "dataset_sha256 mismatch S2 vs S4!"
print(f"  dataset_sha256 (S2==S3==S4) : {ds_sha_expected[:16]}... | tar_sha256 : {tar_sha[:16]}...")

df_manifest = pd.read_csv(PATHS["manifest"])
df_vis_raw  = pd.read_parquet(PATHS["vis_raw"])
df_vis_cal  = pd.read_parquet(PATHS["vis_cal"])
df_sensor   = pd.read_parquet(PATHS["sensor_ready"])
df_fgrid    = pd.read_csv(PATHS["fusion_grid"])

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.conv = ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        return self.conv(torch.cat([x, skip], dim=1))

class ResNet34UNetCORAL(nn.Module):
    def __init__(self, sd, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        base = tv_models.resnet34(weights=None)
        self.enc0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool = base.maxpool
        self.enc1 = base.layer1
        self.enc2 = base.layer2
        self.enc3 = base.layer3
        self.enc4 = base.layer4

        u4_in, u4_out = sd["up4.conv.block.0.weight"].shape[1], sd["up4.conv.block.0.weight"].shape[0]
        u3_in, u3_out = sd["up3.conv.block.0.weight"].shape[1], sd["up3.conv.block.0.weight"].shape[0]
        u2_in, u2_out = sd["up2.conv.block.0.weight"].shape[1], sd["up2.conv.block.0.weight"].shape[0]
        u1_in, u1_out = sd["up1.conv.block.0.weight"].shape[1], sd["up1.conv.block.0.weight"].shape[0]
        f_in,  f_out  = sd["final_up.0.block.0.weight"].shape[1], sd["final_up.0.block.0.weight"].shape[0]
        n_seg_out     = sd["final_up.1.weight"].shape[0]

        self.up4 = UpBlock(u4_in, u4_out, align_corners)
        self.up3 = UpBlock(u3_in, u3_out, align_corners)
        self.up2 = UpBlock(u2_in, u2_out, align_corners)
        self.up1 = UpBlock(u1_in, u1_out, align_corners)
        self.final_up = nn.Sequential(ConvBlock(f_in, f_out), nn.Conv2d(f_out, n_seg_out, 1))

        c_in  = sd["coral_mlp.1.weight"].shape[1]
        c_hid = sd["coral_mlp.1.weight"].shape[0]
        c_bias = ("coral_mlp.4.bias" in sd)
        self.coral_mlp = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(c_in, c_hid),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(c_hid, 1, bias=c_bias),
        )
        self.coral_bias = nn.Parameter(torch.zeros(sd["coral_bias"].shape[0]))
        self.load_state_dict(sd, strict=True)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d4 = self.up4(e4, e3)
        d3 = self.up3(d4, e2)
        d2 = self.up2(d3, e1)
        d1 = self.up1(d2, e0)
        d1_up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        seg_logits = self.final_up(d1_up)
        gp_avg = F.adaptive_avg_pool2d(e4, 1).flatten(1)
        gp_max = F.adaptive_max_pool2d(e4, 1).flatten(1)
        coral_logits = self.coral_mlp(torch.cat([gp_avg, gp_max], dim=1)) + self.coral_bias[None, :]
        return seg_logits, coral_logits

winner_arch = winner_info["winner_arch"]
seeds       = list(winner_info["seeds"])
ckpt_dir    = RUN_DIR / "02_visual_models" / "models"
models = []
for s in seeds:
    cp = ckpt_dir / f"{winner_arch}_s{s}" / "best.pt"
    assert cp.exists(), f"Missing checkpoint: {cp}"
    sd = load_torch_ckpt(cp)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    models.append(ResNet34UNetCORAL(sd, align_corners=False).to(DEVICE).eval())
print(f"  Loaded {len(models)} checkpoints ({winner_arch}, seeds={seeds}) strict=True | params={sum(p.numel() for p in models[0].parameters()):,}")

with torch.no_grad():
    xdummy = torch.zeros((4, 3, EVAL_SIZE, EVAL_SIZE), device=DEVICE, dtype=torch.float32)
    _ = models[0](xdummy)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    _t0 = time.time()
    _ = models[0](xdummy)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = 1000.0 * (time.time() - _t0) / 4.0
eta_min = (ms_per_img / 1000.0) * 213 * len(models) * 4 * 19 / 60.0
print(f"  Speed check (1x1 FP32)      : {ms_per_img:.2f} ms/img | Projected 19-cond full Stage 6 ETA: ~{eta_min:.1f} min")

if DEVICE.type != "cuda" and not ALLOW_CPU_RUN:
    print("\nPAUSED: CPU runtime detected. Switch Colab -> Runtime -> Change runtime type -> T4 GPU.")
    raise SystemExit("Switch Colab to T4 GPU and re-run.")

# 4) Unpack dataset.tar to local temp cache & preload Valid/Test images + masks
print("\n[2/7] PREPARING LOCAL IMAGE CACHE & LOADING VALID/TEST COHORT")
safe_extract_tar(PATHS["dataset_tar"], CACHE_ROOT, tar_sha)

for req in ("image_id", "split", "rgb_rel", "leaf_rel", "lesion_rel", "s_gt", "severity_idx", "near_boundary"):
    assert req in df_manifest.columns, f"Missing expected manifest col '{req}'"

df_eval = df_manifest[df_manifest["split"].isin(["valid", "test"])].copy().reset_index(drop=True)
df_eval["_img_abs"]  = df_eval["rgb_rel"].apply(lambda r: CACHE_ROOT / str(r))
df_eval["_leaf_abs"] = df_eval["leaf_rel"].apply(lambda r: CACHE_ROOT / str(r))
df_eval["_les_abs"]  = df_eval["lesion_rel"].apply(lambda r: CACHE_ROOT / str(r))
for c in ("_img_abs", "_leaf_abs", "_les_abs"):
    assert (~df_eval[c].apply(lambda p: p.is_file())).sum() == 0, f"Missing files for {c}"

mask_thr = int(CFG.get("image_contract", {}).get("mask_binarization_threshold", 127))
raw_imgs_256, gt_leaves, gt_lesions, s_gt_256 = [], [], [], []
for _, r in df_eval.iterrows():
    im = Image.open(r["_img_abs"]).convert("RGB")
    if im.size != (EVAL_SIZE, EVAL_SIZE):
        im = im.resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_BILINEAR)
    lf = np.array(Image.open(r["_leaf_abs"]).convert("L").resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_NEAREST))
    ls = np.array(Image.open(r["_les_abs"]).convert("L").resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_NEAREST))
    lf_b = (lf > mask_thr).astype(np.uint8)
    ls_b = (ls > mask_thr).astype(np.uint8)
    raw_imgs_256.append(np.array(im, dtype=np.uint8))
    gt_leaves.append(lf_b)
    gt_lesions.append(ls_b)
    la = int(lf_b.sum())
    s_gt_256.append(100.0 * int((ls_b & lf_b).sum()) / la if la > 0 else 0.0)

raw_imgs_256 = np.stack(raw_imgs_256, axis=0)
gt_leaves    = np.stack(gt_leaves, axis=0)
gt_lesions   = np.stack(gt_lesions, axis=0)
s_gt_256     = np.array(s_gt_256, dtype=np.float64)

uids       = df_eval["image_id"].astype(str).values
splits_arr = df_eval["split"].astype(str).values
s_gt       = df_eval["s_gt"].astype(float).values
y_gt       = df_eval["severity_idx"].astype(int).values
is_nb      = df_eval["near_boundary"].astype(bool).values
idx_val    = np.where(splits_arr == "valid")[0]
idx_tst    = np.where(splits_arr == "test")[0]

err_le = int(np.sum(sev_to_class(s_gt, True) != y_gt))
err_lt = int(np.sum(sev_to_class(s_gt, False) != y_gt))
LE_BOUNDS = (err_le <= err_lt)
print(f"  Eval rows loaded : total={len(df_eval)} (valid={len(idx_val)}, test={len(idx_tst)}) | test_near_boundary={is_nb[idx_tst].sum()}")
print(f"  GT severity check: max|s_gt - s_gt_256|={np.max(np.abs(s_gt - s_gt_256)):.3f} pp | bounds={'<=' if LE_BOUNDS else '<'} (err_le={err_le}, err_lt={err_lt})")

# 5) Clean parity verification (Stage 2 + Stage 3 exact hurdle/sigma + Stage 4 exact IPF)
print("\n[3/7] ALIGNING STAGE 2 & 3 REFERENCES & RUNNING CLEAN PARITY CHECK")
df_raw_ens = df_vis_raw[(df_vis_raw["seed_tag"].astype(str) == "ensemble_3seed") & (df_vis_raw["split"].isin(["valid", "test"]))].copy()
df_cal_ens = df_vis_cal[df_vis_cal["split"].isin(["valid", "test"])].copy()
raw_aligned = df_eval[["image_id"]].merge(df_raw_ens, on="image_id", how="left")
cal_aligned = df_eval[["image_id"]].merge(df_cal_ens, on="image_id", how="left")
assert raw_aligned["s_pred"].notna().all() and cal_aligned["p_cal_c0"].notna().all(), "1-to-1 alignment failed!"

IMN_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMN_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

def to_norm_tensor(imgs_u8):
    x = imgs_u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return torch.from_numpy((x - IMN_MEAN) / IMN_STD)

@torch.no_grad()
def predict_ensemble_probs(imgs_u8, model_list, tta_mode="hv", agg_mode="prob", batch_size=BATCH_SIZE):
    N = imgs_u8.shape[0]
    x_all = to_norm_tensor(imgs_u8)
    seg_acc   = np.zeros((N, 2, EVAL_SIZE, EVAL_SIZE), dtype=np.float32)
    coral_acc = np.zeros((N, 4), dtype=np.float32)
    n_views = 4 if tta_mode == "hv" else 1
    denom = float(len(model_list) * n_views)

    for start in range(0, N, batch_size):
        xb = x_all[start:start + batch_size].to(DEVICE, non_blocking=(DEVICE.type == "cuda"))
        if tta_mode == "hv":
            views = [
                (xb, None),
                (torch.flip(xb, dims=[3]), [3]),
                (torch.flip(xb, dims=[2]), [2]),
                (torch.flip(xb, dims=[2, 3]), [2, 3]),
            ]
        else:
            views = [(xb, None)]

        b_seg   = torch.zeros((xb.shape[0], 2, EVAL_SIZE, EVAL_SIZE), device=DEVICE, dtype=torch.float32)
        b_coral = torch.zeros((xb.shape[0], 4), device=DEVICE, dtype=torch.float32)
        for mdl in model_list:
            for xv, inv in views:
                sl, cl = mdl(xv)
                sp = torch.sigmoid(sl) if agg_mode == "prob" else sl
                cp = torch.sigmoid(cl) if agg_mode == "prob" else cl
                if tta_mode == "hv" and inv is not None:
                    sp = torch.flip(sp, dims=inv)
                b_seg += sp
                b_coral += cp
        b_seg /= denom
        b_coral /= denom
        if agg_mode == "logit":
            b_seg = torch.sigmoid(b_seg)
            b_coral = torch.sigmoid(b_coral)
        seg_acc[start:start + batch_size]   = b_seg.cpu().numpy()
        coral_acc[start:start + batch_size] = b_coral.cpu().numpy()
    return seg_acc, coral_acc

BEST_TTA, BEST_AGG, LEAF_CH, LES_CH, U_SCALE = "hv", "prob", 0, 1, 0.5
p_seg_clean, p_coral_clean = predict_ensemble_probs(raw_imgs_256, models, tta_mode=BEST_TTA, agg_mode=BEST_AGG)

def extract_seg_features(p_seg):
    p_lf = p_seg[:, LEAF_CH]
    p_ls = p_seg[:, LES_CH]
    lf_b = (p_lf >= 0.5)
    ls_b = (p_ls >= 0.5) & lf_b
    la   = lf_b.sum(axis=(1, 2))
    sev  = np.where(la > 0, 100.0 * ls_b.sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    s_lo = np.where(la > 0, 100.0 * ((p_ls >= 0.65) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    s_hi = np.where(la > 0, 100.0 * ((p_ls >= 0.35) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    uth  = U_SCALE * np.abs(s_hi - s_lo)
    mp   = np.where(la > 0, (p_ls * lf_b).reshape(len(p_seg), -1).max(axis=1), 0.0)
    return sev, lf_b, ls_b, mp, uth

sev_clean, lfb_clean, lsb_clean, mp_clean, uth_clean = extract_seg_features(p_seg_clean)
yc_clean = np.sum(p_coral_clean >= 0.5, axis=1)

ref_s_pred = raw_aligned["s_pred"].astype(float).values
ref_maxp   = raw_aligned["lesion_max_prob_in_leaf"].astype(float).values
ref_uth    = cal_aligned["u_thresh"].astype(float).values
mae_s2 = float(np.mean(np.abs(sev_clean - ref_s_pred)))
max_s2 = float(np.max(np.abs(sev_clean - ref_s_pred)))
mae_u2 = float(np.mean(np.abs(uth_clean - ref_uth)))
print(f"  Stage 2 parity   : tta={BEST_TTA}, agg={BEST_AGG}, U_SCALE={U_SCALE} | mean|dS|={mae_s2:.5f} pp, max|dS|={max_s2:.5f} pp, mean|du|={mae_u2:.5f}")
assert mae_s2 < 0.05, f"Stage 2 clean parity failed: {mae_s2}"

def split_seg_summary(sev_arr, lfb_arr, lsb_arr, idx, yc_arr=None):
    yt, st = y_gt[idx], s_gt[idx]
    yp = sev_to_class(sev_arr[idx], LE_BOUNDS)
    gt_lf = gt_leaves[idx] > 0
    gt_ls = (gt_lesions[idx] > 0) & gt_lf
    pr_lf, pr_ls = lfb_arr[idx], lsb_arr[idx]
    lf_i = (pr_lf & gt_lf).sum(axis=(1, 2)); lf_d = pr_lf.sum(axis=(1, 2)) + gt_lf.sum(axis=(1, 2))
    ls_i = (pr_ls & gt_ls).sum(axis=(1, 2)); ls_d = pr_ls.sum(axis=(1, 2)) + gt_ls.sum(axis=(1, 2))
    dis_m = (gt_ls.sum(axis=(1, 2)) > 0)
    hlt_m = ~dis_m
    out = {
        "QWK": compute_qwk(yt, yp),
        "macro_F1": float(f1_score(yt, yp, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
        "acc": float(np.mean(yp == yt)),
        "sev_MAE_pp": float(np.mean(np.abs(sev_arr[idx] - st))),
        "leaf_Dice": float(np.mean(np.where(lf_d == 0, 1.0, 2.0 * lf_i / np.maximum(lf_d, 1)))),
        "DisDice": float(np.mean(2.0 * ls_i[dis_m] / np.maximum(ls_d[dis_m], 1))),
        "HFP_pct": float(100.0 * np.mean(sev_arr[idx][hlt_m] > 0.0)),
    }
    if yc_arr is not None:
        out["CORAL_QWK"] = compute_qwk(yt, yc_arr[idx])
    return out

m_val_clean = split_seg_summary(sev_clean, lfb_clean, lsb_clean, idx_val, yc_clean)
m_tst_clean = split_seg_summary(sev_clean, lfb_clean, lsb_clean, idx_tst, yc_clean)
print(f"  Clean Valid (n=107): QWK={m_val_clean['QWK']:.4f} MAE={m_val_clean['sev_MAE_pp']:.4f} DisDice={m_val_clean['DisDice']:.4f} HFP={m_val_clean['HFP_pct']:.1f}%")
print(f"  Clean Test  (n=106): QWK={m_tst_clean['QWK']:.4f} MAE={m_tst_clean['sev_MAE_pp']:.4f} DisDice={m_tst_clean['DisDice']:.4f} HFP={m_tst_clean['HFP_pct']:.1f}%")

# --- Stage 3 M4_ZI_HeteroThresh_T4: exact hurdle identification + locked sigma/t4 ---
hurdle_w = float(cal_params["hurdle_params"]["w"])
hurdle_b = float(cal_params["hurdle_params"]["b"])
theta0, theta1 = float(cal_params["cond_theta_raw"][0]), float(cal_params["cond_theta_raw"][1])
q_hat = float(cal_params["conformal_q_hat"])
p_img_prior = np.array(cal_params["p_img_train_prior"], dtype=np.float64)
p_img_prior /= p_img_prior.sum()

ref_pcal   = cal_aligned[CAL_P_COLS].astype(float).values
ref_sigma  = cal_aligned["sigma_pred"].astype(float).values
ref_pdis   = cal_aligned["p_dis_pred"].astype(float).values
ref_mu     = cal_aligned["mu_pred"].astype(float).values

# Comprehensive hurdle candidate matching (catches centered maxp, clipped/smoothed logit, etc.)
HURDLE_CANDS = {
    "linear_centered_0.5":  lambda mp: expit(hurdle_w * (mp - 0.5) + hurdle_b),
    "linear_2mp_m1":        lambda mp: expit(hurdle_w * (2.0 * mp - 1.0) + hurdle_b),
    "linear_raw_mp":        lambda mp: expit(hurdle_w * mp + hurdle_b),
    "linear_centered_b":    lambda mp: expit(hurdle_w * (mp - hurdle_b)),
    "logit_clip_1e-6":      lambda mp: expit(hurdle_w * logit(np.clip(mp, 1e-6, 1 - 1e-6)) + hurdle_b),
    "logit_clip_1e-4":      lambda mp: expit(hurdle_w * logit(np.clip(mp, 1e-4, 1 - 1e-4)) + hurdle_b),
    "logit_clip_1e-3":      lambda mp: expit(hurdle_w * logit(np.clip(mp, 1e-3, 1 - 1e-3)) + hurdle_b),
    "logit_clip_5e-3":      lambda mp: expit(hurdle_w * logit(np.clip(mp, 5e-3, 1 - 5e-3)) + hurdle_b),
    "logit_clip_1e-2":      lambda mp: expit(hurdle_w * logit(np.clip(mp, 1e-2, 1 - 1e-2)) + hurdle_b),
    "logit_affine_1e-3":    lambda mp: expit(hurdle_w * logit((1.0 - 2e-3) * mp + 1e-3) + hurdle_b),
    "logit_affine_1e-2":    lambda mp: expit(hurdle_w * logit((1.0 - 2e-2) * mp + 1e-2) + hurdle_b),
    "logit_ratio_1e-3":     lambda mp: expit(hurdle_w * (np.log(mp + 1e-3) - np.log(1.0 - mp + 1e-3)) + hurdle_b),
    "logit_ratio_1e-2":     lambda mp: expit(hurdle_w * (np.log(mp + 1e-2) - np.log(1.0 - mp + 1e-2)) + hurdle_b),
    "logit_outclip_5e-3":   lambda mp: np.clip(expit(hurdle_w * logit(np.clip(mp, 1e-6, 1 - 1e-6)) + hurdle_b), 5e-3, 1 - 5e-3),
    "logit_outclip_7e-3":   lambda mp: np.clip(expit(hurdle_w * logit(np.clip(mp, 1e-6, 1 - 1e-6)) + hurdle_b), 7e-3, 1 - 7e-3),
    "smooth_logit_0.007":   lambda mp: 0.986 * expit(hurdle_w * logit(np.clip(mp, 1e-6, 1 - 1e-6)) + hurdle_b) + 0.007,
}

h_scores = []
for hname, hfn in HURDLE_CANDS.items():
    pd_try = hfn(ref_maxp)
    h_scores.append((float(np.mean(np.abs(pd_try - ref_pdis))), float(np.max(np.abs(pd_try - ref_pdis))), hname))
h_scores.sort()
h_mae, h_max, BEST_HURDLE_NAME = h_scores[0]
HURDLE_FN = HURDLE_CANDS[BEST_HURDLE_NAME]
print(f"  Hurdle match     : {BEST_HURDLE_NAME} | mean|dp_dis|={h_mae:.7f}, max|dp_dis|={h_max:.7f}")

# If none of the named candidates matches to <1e-4, inspect exact empirical relation logit(p_dis) vs maxp
if h_mae > 1e-4:
    z_ref = logit(np.clip(ref_pdis, 1e-12, 1.0 - 1e-12))
    print("  [DIAG] Top 3 hurdle candidates:", [(n, round(a, 7), round(b, 7)) for a, b, n in h_scores[:3]])
    # Check affine regression on maxp and on logit(maxp)
    A_lin = np.column_stack([ref_maxp, np.ones_like(ref_maxp)])
    c_lin, *_ = np.linalg.lstsq(A_lin, z_ref, rcond=None)
    r_lin = float(np.max(np.abs(expit(A_lin @ c_lin) - ref_pdis)))
    lx = logit(np.clip(ref_maxp, 1e-6, 1.0 - 1e-6))
    A_lgt = np.column_stack([lx, np.ones_like(lx)])
    c_lgt, *_ = np.linalg.lstsq(A_lgt, z_ref, rcond=None)
    r_lgt = float(np.max(np.abs(expit(A_lgt @ c_lgt) - ref_pdis)))
    print(f"  [DIAG] OLS linear(maxp): slope={c_lin[0]:.6f}, int={c_lin[1]:.6f}, max|dp|={r_lin:.7f}")
    print(f"  [DIAG] OLS logit(maxp) : slope={c_lgt[0]:.6f}, int={c_lgt[1]:.6f}, max|dp|={r_lgt:.7f}")
    print("  [DIAG] Sample (maxp, ref_pdis, z_ref) rows:")
    for ii in np.argsort(ref_maxp)[[0, 10, 50, 95, 110, 150, 212]]:
        print(f"    maxp={ref_maxp[ii]:.6f} | ref_pdis={ref_pdis[ii]:.7f} | z_ref={z_ref[ii]:.5f}")
    if r_lin < 1e-5:
        _a, _b = float(c_lin[0]), float(c_lin[1])
        HURDLE_FN = lambda mp, a=_a, b=_b: expit(a * mp + b)
        BEST_HURDLE_NAME = f"ols_linear_maxp(a={_a:.6f},b={_b:.6f})"
        h_mae, h_max = float(np.mean(np.abs(HURDLE_FN(ref_maxp) - ref_pdis))), r_lin
    elif r_lgt < 1e-5:
        _a, _b = float(c_lgt[0]), float(c_lgt[1])
        HURDLE_FN = lambda mp, a=_a, b=_b: expit(a * logit(np.clip(mp, 1e-6, 1.0 - 1e-6)) + b)
        BEST_HURDLE_NAME = f"ols_logit_maxp(a={_a:.6f},b={_b:.6f})"
        h_mae, h_max = float(np.mean(np.abs(HURDLE_FN(ref_maxp) - ref_pdis))), r_lgt

# Locked exact conditional Student-t4 model verified in previous run (mean|dsigma|=0.000000)
BEST_SIG_MODE, BEST_TRUNC, BEST_SCSTD, BEST_FLOOR = "exp_quad", "trunc_0_inf", False, 0.0

def m4_predict_probs(sev, mp, uth, t_df=4):
    p_dis = HURDLE_FN(np.asarray(mp, dtype=np.float64))
    p_c0  = 1.0 - p_dis
    u     = np.maximum(np.asarray(uth, dtype=np.float64), 0.0)
    sig   = np.sqrt(np.exp(2.0 * theta0) + (np.exp(theta1) * u) ** 2)
    sig   = np.clip(sig, 1e-4, 100.0)
    f0    = student_t.cdf((0.0  - sev) / sig, df=t_df)
    f10   = student_t.cdf((10.0 - sev) / sig, df=t_df)
    f20   = student_t.cdf((20.0 - sev) / sig, df=t_df)
    f30   = student_t.cdf((30.0 - sev) / sig, df=t_df)
    Z     = np.maximum(1.0 - f0, 1e-12)
    cond  = np.stack([(f10 - f0) / Z, (f20 - f10) / Z, (f30 - f20) / Z, (1.0 - f30) / Z], axis=1)
    cond  = np.clip(cond, 0.0, 1.0)
    cond  = cond / np.maximum(cond.sum(axis=1, keepdims=True), 1e-12)
    P     = np.column_stack([p_c0, p_dis[:, None] * cond])
    P     = P / np.sum(P, axis=1, keepdims=True)
    return P, sig, p_dis

P_chk, sig_chk, _ = m4_predict_probs(ref_mu, ref_maxp, ref_uth)
sig_err_m4 = float(np.mean(np.abs(sig_chk - ref_sigma)))
p_err_m4   = float(np.mean(np.abs(P_chk - ref_pcal)))
p_max_m4   = float(np.max(np.abs(P_chk - ref_pcal)))
print(f"  M4 exact parity  : sig={BEST_SIG_MODE}, trunc={BEST_TRUNC}, hurdle={BEST_HURDLE_NAME}")
print(f"    vs vis_cal parq: mean|dP|={p_err_m4:.7f}, max|dP|={p_max_m4:.7f}, mean|dsigma|={sig_err_m4:.7f}")
assert sig_err_m4 < 1e-4 and p_err_m4 < 5e-4, f"M4 parity check failed (mean|dP|={p_err_m4:.6f}, mean|dsigma|={sig_err_m4:.6f})!"

P_m4_clean, sig_clean, _ = m4_predict_probs(sev_clean, mp_clean, uth_clean)
m4_tst_pm, _, _, _ = prob_metrics(P_m4_clean[idx_tst], y_gt[idx_tst], is_nb[idx_tst])
dis_tst_m = (y_gt[idx_tst] > 0)
ci_lo_c = np.maximum(0.0, sev_clean - q_hat * sig_clean)
ci_hi_c = np.minimum(100.0, sev_clean + q_hat * sig_clean)
cov_tst_dis = float(np.mean((s_gt[idx_tst][dis_tst_m] >= ci_lo_c[idx_tst][dis_tst_m]) &
                            (s_gt[idx_tst][dis_tst_m] <= ci_hi_c[idx_tst][dis_tst_m])))
wid_tst_dis = float(np.mean((ci_hi_c - ci_lo_c)[idx_tst][dis_tst_m]))
ref_t = cal_params["test_locked_metrics"]
print(f"  Clean M4 Test    : NLL={m4_tst_pm['NLL']:.5f} (ref {ref_t['NLL']:.5f}), RPS={m4_tst_pm['RPS']:.5f} (ref {ref_t['RPS']:.5f}), "
      f"ECE_10={m4_tst_pm['ECE_10']:.5f} (ref {ref_t['ECE_10']:.5f}), Cov90={cov_tst_dis:.4f} (ref {cal_params['conformal_coverage']['test_diseased']:.4f}), W={wid_tst_dis:.3f} pp")

# --- Stage 4 Exact IPF Matrix directly from fusion_summary.json ---
gamma_val   = float(fusion_sum["coupling_default_gamma"])
p_clim_vec  = np.asarray(fusion_sum["sensor_schema"]["p_clim_R"], dtype=np.float64)
p_clim_vec /= p_clim_vec.sum()
C_given_R   = np.asarray(fusion_sum["coupling_matrix_default"], dtype=np.float64)
C_given_R  /= C_given_R.sum(axis=1, keepdims=True)
P_joint_RC  = p_clim_vec[:, None] * C_given_R
p_img_marg  = P_joint_RC.sum(axis=0)
P_R_given_C = (P_joint_RC / p_img_marg[None, :]).T

marg_err = float(np.max(np.abs(p_img_marg - p_img_prior)))
P_inv = fuse_ipf_batch(P_m4_clean[idx_tst], p_clim_vec, p_clim_vec, P_R_given_C)
clim_inv_err = float(np.max(np.abs(P_inv - P_m4_clean[idx_tst])))
print(f"  Stage 4 exact IPF: gamma={gamma_val} | marginal err vs P_img={marg_err:.2e} | climatology inv err={clim_inv_err:.2e}")
assert marg_err < 1e-4 and clim_inv_err < 1e-10, "Stage 4 IPF invariance check failed!"

q_dict = fusion_sum["selected_weather_quantiles"]
w_p10 = np.asarray(q_dict["P10_LowRisk"]["P_R"], dtype=np.float64)
w_p25 = np.asarray(q_dict["P25_BelowAvg"]["P_R"], dtype=np.float64)
w_p75 = np.asarray(q_dict["P75_Elevated"]["P_R"], dtype=np.float64)
w_p90 = np.asarray(q_dict["P90_HighRisk"]["P_R"], dtype=np.float64)
w_p99 = np.asarray(q_dict["P99_Extreme"]["P_R"], dtype=np.float64)

pf_p99 = fuse_ipf_batch(P_m4_clean[idx_tst], w_p99, p_clim_vec, P_R_given_C)
flip_p99_chk = 100.0 * float(np.mean(np.argmax(pf_p99, axis=1) != np.argmax(P_m4_clean[idx_tst], axis=1)))
ref_p99_flip = float(df_fgrid.loc[df_fgrid["weather_quantile"]=="P99_Extreme", "M4_flip_all_pct"].iloc[0])
print(f"  Grid parity check: P99_Extreme clean test flip={flip_p99_chk:.2f}% (Stage 4 ref={ref_p99_flip:.2f}%)")

df_s_test = df_sensor[df_sensor["spatial_split"] == "test"].copy()
W_test_all = df_s_test[["ens_p_low", "ens_p_mod", "ens_p_high"]].astype(float).values
W_test_all = W_test_all / np.clip(W_test_all.sum(axis=1, keepdims=True), 1e-12, None)
R_test_all = parse_risk_cls(df_s_test["y_cls"])
w_p01 = W_test_all[np.argsort(W_test_all[:, 2], kind="mergesort")[int(round(0.01 * (len(W_test_all) - 1)))]]

df_s_apr = df_s_test[df_s_test["_is_apr_sep"].astype(bool)].copy()
W_apr = df_s_apr[["ens_p_low", "ens_p_mod", "ens_p_high"]].astype(float).values
W_apr = W_apr / np.clip(W_apr.sum(axis=1, keepdims=True), 1e-12, None)
w_hi_q75_mean = W_apr[W_apr[:, 2] >= np.quantile(W_apr[:, 2], 0.75)].mean(axis=0)
w_lo_q25_mean = W_apr[W_apr[:, 2] <= np.quantile(W_apr[:, 2], 0.25)].mean(axis=0)
print(f"  Weather pools    : test_all n={len(W_test_all)} | test_apr_sep n={len(W_apr)} | Q25={np.round(w_lo_q25_mean, 3).tolist()} | Q75={np.round(w_hi_q75_mean, 3).tolist()}")

# Save parity_verification.json
(OUT_DIR / "parity_verification.json").write_text(json.dumps({
    "image_version": IMG_VER, "dataset_sha256": ds_sha_expected, "dataset_tar_sha256": tar_sha,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device": str(DEVICE), "gpu_name": gpu_name,
    "stage2_winner_arch": winner_arch, "stage2_seeds": seeds,
    "leaf_channel": LEAF_CH, "lesion_channel": LES_CH, "best_tta": BEST_TTA, "best_agg": BEST_AGG, "u_scale": U_SCALE,
    "stage2_clean_mean_abs_dS_pp": mae_s2, "stage2_clean_max_abs_dS_pp": max_s2, "stage2_clean_mean_abs_du": mae_u2,
    "stage2_clean_valid": m_val_clean, "stage2_clean_test": m_tst_clean,
    "stage3_m4_sig_mode": BEST_SIG_MODE, "stage3_m4_trunc_mode": BEST_TRUNC, "stage3_m4_hurdle_formula": BEST_HURDLE_NAME,
    "stage3_hurdle_mean_abs_err": h_mae, "stage3_hurdle_max_abs_err": h_max,
    "stage3_clean_mean_abs_dP": p_err_m4, "stage3_clean_max_abs_dP": p_max_m4, "stage3_clean_mean_abs_dsigma": sig_err_m4,
    "stage3_clean_test": m4_tst_pm, "stage3_clean_test_dis_cov90": cov_tst_dis, "stage3_clean_test_dis_width_pp": wid_tst_dis,
    "stage4_gamma": gamma_val, "stage4_p_clim_R": p_clim_vec.tolist(),
    "stage4_coupling_marginal_err": marg_err, "stage4_climatology_inv_err": clim_inv_err,
    "stage4_p99_flip_check_pct": flip_p99_chk, "stage4_p99_flip_ref_pct": ref_p99_flip,
}, indent=2), encoding="utf-8")

# 6) Deterministic Field-Corruption Suite (1 clean + 6 families x 3 levels = 19 conditions)
def apply_corruption(img_u8, gt_leaf_u8, family, level, uid):
    if family == "clean" or level == 0:
        return img_u8.copy(), 0.0
    rng = np.random.default_rng(100000 + stable_int(f"{uid}|{family}|{level}"))
    h, w, _ = img_u8.shape
    arr = img_u8.astype(np.float32)

    if family == "brightness_shadow":
        ranges = {1: (0.52, 0.88), 2: (0.28, 0.65), 3: (0.12, 0.42)}
        lo, hi = ranges[level]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)
        proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-6)
        mult = (lo + (hi - lo) * proj)[..., None]
        return np.clip(arr * mult, 0, 255).astype(np.uint8), 0.0

    if family == "overexposure_glare":
        params = {1: (1.30, 10.0), 2: (1.65, 24.0), 3: (2.05, 40.0)}
        gain, lift = params[level]
        return np.clip(arr * gain + lift, 0, 255).astype(np.uint8), 0.0

    if family == "gaussian_blur":
        radii = {1: 1.0, 2: 2.2, 3: 4.0}
        return np.array(Image.fromarray(img_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radii[level])), dtype=np.uint8), 0.0

    if family == "jpeg_compression":
        quals = {1: 35, 2: 15, 3: 6}
        buf = io.BytesIO()
        Image.fromarray(img_u8, mode="RGB").save(buf, format="JPEG", quality=quals[level], subsampling=2)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8), 0.0

    if family == "white_balance_drift":
        gains_warm = {1: (1.18, 1.00, 0.82), 2: (1.36, 0.97, 0.66), 3: (1.55, 0.90, 0.48)}
        gains_cool = {1: (0.84, 1.03, 1.18), 2: (0.70, 1.05, 1.36), 3: (0.55, 1.08, 1.55)}
        g = gains_warm[level] if (stable_int(uid) % 2 == 0) else gains_cool[level]
        return np.clip(arr * np.array(g, dtype=np.float32).reshape(1, 1, 3), 0, 255).astype(np.uint8), 0.0

    if family == "random_occlusion":
        fracs = {1: 0.06, 2: 0.14, 3: 0.25}
        ys, xs = np.where(gt_leaf_u8 > 0)
        if len(ys) == 0:
            y0, y1, x0, x1, cy, cx = h // 4, 3 * h // 4, w // 4, 3 * w // 4, h // 2, w // 2
        else:
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            pick = int(rng.integers(0, len(ys)))
            cy, cx = int(ys[pick]), int(xs[pick])
        bb_area = max((y1 - y0 + 1) * (x1 - x0 + 1), 64)
        p_area = fracs[level] * bb_area
        ar = float(rng.uniform(0.65, 1.55))
        ph = max(8, int(round(math.sqrt(p_area / ar))))
        pw = max(8, int(round(math.sqrt(p_area * ar))))
        py0 = int(np.clip(cy - ph // 2, 0, h - min(ph, h)))
        px0 = int(np.clip(cx - pw // 2, 0, w - min(pw, w)))
        py1, px1 = min(h, py0 + ph), min(w, px0 + pw)
        base_col = np.array([48.0, 56.0, 40.0], dtype=np.float32) + rng.uniform(-10, 10, size=3)
        patch = base_col.reshape(1, 1, 3) + rng.normal(0.0, 7.0, size=(py1 - py0, px1 - px0, 3))
        out = arr.copy()
        out[py0:py1, px0:px1, :] = np.clip(patch, 0, 255)
        occ_frac = float(gt_leaf_u8[py0:py1, px0:px1].sum()) / max(float(gt_leaf_u8.sum()), 1.0)
        return out.astype(np.uint8), occ_frac

    raise ValueError(family)

FAMILIES = [
    "brightness_shadow",
    "overexposure_glare",
    "gaussian_blur",
    "jpeg_compression",
    "white_balance_drift",
    "random_occlusion",
]
CONDITIONS = [("clean", 0, "clean")] + [(f, lv, f"{f}_L{lv}") for f in FAMILIES for lv in (1, 2, 3)]

# 7) Execute (or resume from Drive cache) 19-condition stress test
print(f"\n[4/7] RUNNING 19-CONDITION STRESS TEST (3-seed pixel-level ensemble, TTA={BEST_TTA})")
all_pred_frames, rob_rows = [], []

for ci, (fam, lv, cname) in enumerate(CONDITIONS, 1):
    t_c = time.time()
    cache_p = PRED_CACHE / f"{cname}.parquet"
    if cache_p.exists() and not FORCE_RECOMPUTE:
        dfc = pd.read_parquet(cache_p)
        was_cached = (len(dfc) == len(df_eval))
    else:
        was_cached = False

    if not was_cached:
        if cname == "clean":
            occ_fracs = np.zeros(len(df_eval), dtype=np.float64)
            p_seg, p_coral = p_seg_clean, p_coral_clean
        else:
            imgs_l, occ_l = [], []
            for i in range(len(df_eval)):
                im_c, ofr = apply_corruption(raw_imgs_256[i], gt_leaves[i], fam, lv, uids[i])
                imgs_l.append(im_c); occ_l.append(ofr)
            imgs_c = np.stack(imgs_l, axis=0)
            occ_fracs = np.array(occ_l, dtype=np.float64)
            p_seg, p_coral = predict_ensemble_probs(imgs_c, models, tta_mode=BEST_TTA, agg_mode=BEST_AGG, batch_size=BATCH_SIZE)

        sev, lfb, lsb, mp, uth = extract_seg_features(p_seg)
        P_m4, sig, pdis = m4_predict_probs(sev, mp, uth)
        ci_lo = np.maximum(0.0, sev - q_hat * sig)
        ci_hi = np.minimum(100.0, sev + q_hat * sig)

        gt_lf = gt_leaves > 0
        gt_ls = (gt_lesions > 0) & gt_lf
        lf_i = (lfb & gt_lf).sum(axis=(1, 2)); lf_d = lfb.sum(axis=(1, 2)) + gt_lf.sum(axis=(1, 2))
        ls_i = (lsb & gt_ls).sum(axis=(1, 2)); ls_d = lsb.sum(axis=(1, 2)) + gt_ls.sum(axis=(1, 2))

        dfc = pd.DataFrame({
            "image_id": uids, "split": splits_arr, "condition": cname, "family": fam, "level": lv,
            "S_GT": s_gt, "y_true": y_gt, "is_near_boundary": is_nb, "occ_frac_leaf": occ_fracs,
            "S_pred": sev, "y_pred_seg": sev_to_class(sev, LE_BOUNDS),
            "y_pred_coral": np.sum(p_coral >= 0.5, axis=1).astype(int),
            "leaf_dice": np.where(lf_d == 0, 1.0, 2.0 * lf_i / np.maximum(lf_d, 1)),
            "lesion_dice": np.where(ls_d == 0, 1.0, 2.0 * ls_i / np.maximum(ls_d, 1)),
            "lesion_inter_px": ls_i.astype(int),
            "gt_lesion_area": gt_ls.sum(axis=(1, 2)).astype(int),
            "pred_lesion_area": lsb.sum(axis=(1, 2)).astype(int),
            "maxp": mp, "u_thresh": uth, "sigma_pred": sig, "p_dis": pdis,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_m4_C0": P_m4[:, 0], "p_m4_C1": P_m4[:, 1], "p_m4_C2": P_m4[:, 2],
            "p_m4_C3": P_m4[:, 3], "p_m4_C4plus": P_m4[:, 4],
        })
        dfc.to_parquet(cache_p, index=False)

    all_pred_frames.append(dfc)
    for sp_name in ("valid", "test"):
        sub = dfc[dfc["split"] == sp_name].reset_index(drop=True)
        yt, st, sp = sub["y_true"].values, sub["S_GT"].values, sub["S_pred"].values
        yp, yc, nb = sub["y_pred_seg"].values, sub["y_pred_coral"].values, sub["is_near_boundary"].values
        Pm = sub[[f"p_m4_{c}" for c in CLASS_NAMES]].values
        pm, _, _, _ = prob_metrics(Pm, yt, nb)
        dis_m = (yt > 0); hlt_m = ~dis_m
        err_s = sp - st
        gt_ls_sum = sub["gt_lesion_area"].values
        pr_ls_sum = sub["pred_lesion_area"].values
        micro_ls = float(2.0 * sub["lesion_inter_px"].sum() / max((gt_ls_sum + pr_ls_sum).sum(), 1))
        cov_dis = float(np.mean((st[dis_m] >= sub["ci_lo"].values[dis_m]) & (st[dis_m] <= sub["ci_hi"].values[dis_m])))
        cov_all = float(np.mean((st >= sub["ci_lo"].values) & (st <= sub["ci_hi"].values)))
        wid_dis = float(np.mean((sub["ci_hi"].values - sub["ci_lo"].values)[dis_m]))
        rho, rho_p = safe_spearman(sub["sigma_pred"].values[dis_m], np.abs(err_s[dis_m]))
        rob_rows.append({
            "condition": cname, "family": fam, "level": lv, "split": sp_name, "n": len(sub),
            "QWK_seg": compute_qwk(yt, yp),
            "ordinal_MAE_seg": float(np.mean(np.abs(yp - yt))),
            "macro_F1_seg": float(f1_score(yt, yp, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
            "acc_seg": float(np.mean(yp == yt)),
            "QWK_coral_aux": compute_qwk(yt, yc),
            "macro_F1_coral_aux": float(f1_score(yt, yc, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
            "severity_MAE_pp": float(np.mean(np.abs(err_s))),
            "severity_bias_pp": float(np.mean(err_s)),
            "leaf_Dice": float(sub["leaf_dice"].mean()),
            "lesion_Dice_diseased": float(sub.loc[gt_ls_sum > 0, "lesion_dice"].mean()),
            "lesion_Dice_all_empty1": float(sub["lesion_dice"].mean()),
            "micro_lesion_Dice": micro_ls,
            "healthy_FP_rate_pct": float(100.0 * np.mean(sp[hlt_m] > 0.0)),
            "n_errors_seg": int(np.sum(yp != yt)),
            "n_C0_to_dis_FP": int(np.sum((yt == 0) & (yp > 0))),
            "n_dis_to_C0_FN": int(np.sum((yt > 0) & (yp == 0))),
            "mean_occ_frac_leaf": float(sub["occ_frac_leaf"].mean()),
            "NLL_m4": pm["NLL"], "Brier_m4": pm["Brier"], "RPS_m4": pm["RPS"],
            "ECE_10_m4": pm["ECE_10"], "AURC_m4": pm["AURC"], "QWK_m4": pm["QWK"],
            "NB_NLL_m4": pm["NB_NLL"], "NB_RPS_m4": pm["NB_RPS"], "mean_conf_m4": pm["mean_conf"],
            "conf90_cov_dis": cov_dis, "conf90_cov_all": cov_all, "conf90_width_dis_pp": wid_dis,
            "mean_u_thresh_dis": float(sub["u_thresh"].values[dis_m].mean()),
            "mean_sigma_pred_dis": float(sub["sigma_pred"].values[dis_m].mean()),
            "spearman_rho_sigma_abserr_dis": rho, "spearman_p_dis": rho_p,
        })
    tr = rob_rows[-1]
    print(f"  [{ci:2d}/{len(CONDITIONS)}] {cname:23s} ({'CACHE' if was_cached else f'{time.time()-t_c:.1f}s':>6s}) | "
          f"TEST: QWK={tr['QWK_seg']:.4f} MAE={tr['severity_MAE_pp']:.3f}pp DisDice={tr['lesion_Dice_diseased']:.4f} "
          f"NLL={tr['NLL_m4']:.4f} Cov90={tr['conf90_cov_dis']:.3f} HFP={tr['healthy_FP_rate_pct']:.1f}%")

df_all_preds = pd.concat(all_pred_frames, ignore_index=True)
df_rob = pd.DataFrame(rob_rows)
df_all_preds.to_parquet(OUT_DIR / "stage6_corrupted_predictions.parquet", index=False)
df_rob.to_csv(OUT_DIR / "robustness_metrics_by_condition.csv", index=False)

clean_ref = df_rob[df_rob["condition"] == "clean"].set_index("split")
fam_sum_rows = []
for sp_name in ("valid", "test"):
    cr = clean_ref.loc[sp_name]
    for fam in FAMILIES + ["ALL_CORRUPTED"]:
        sub = df_rob[(df_rob["split"] == sp_name) & (df_rob["level"] > 0)]
        if fam != "ALL_CORRUPTED":
            sub = sub[sub["family"] == fam]
        fam_sum_rows.append({
            "split": sp_name, "family": fam, "n_conditions": len(sub),
            "mean_QWK_seg": float(sub["QWK_seg"].mean()),
            "dQWK_vs_clean": float(sub["QWK_seg"].mean() - cr["QWK_seg"]),
            "worst_L3_QWK_seg": float(sub["QWK_seg"].min()),
            "mean_QWK_coral_aux": float(sub["QWK_coral_aux"].mean()),
            "mean_MAE_pp": float(sub["severity_MAE_pp"].mean()),
            "dMAE_pp_vs_clean": float(sub["severity_MAE_pp"].mean() - cr["severity_MAE_pp"]),
            "mean_DisDice": float(sub["lesion_Dice_diseased"].mean()),
            "dDisDice_vs_clean": float(sub["lesion_Dice_diseased"].mean() - cr["lesion_Dice_diseased"]),
            "mean_NLL_m4": float(sub["NLL_m4"].mean()),
            "dNLL_m4_vs_clean": float(sub["NLL_m4"].mean() - cr["NLL_m4"]),
            "mean_RPS_m4": float(sub["RPS_m4"].mean()),
            "mean_ECE_10_m4": float(sub["ECE_10_m4"].mean()),
            "mean_conf90_cov_dis": float(sub["conf90_cov_dis"].mean()),
            "mean_conf90_width_dis_pp": float(sub["conf90_width_dis_pp"].mean()),
            "mean_HFP_pct": float(sub["healthy_FP_rate_pct"].mean()),
            "mean_sigma_pred_dis": float(sub["mean_sigma_pred_dis"].mean()),
            "mean_spearman_rho": float(sub["spearman_rho_sigma_abserr_dis"].mean()),
        })
df_fam_sum = pd.DataFrame(fam_sum_rows)
df_fam_sum.to_csv(OUT_DIR / "robustness_summary_by_family.csv", index=False)

# 8) Multimodal Test: Exact Stage 4 IPF Fusion-Under-Degradation (Semi-Synthetic Unlinked Cohort)
print(f"\n[5/7] MULTIMODAL TEST — EXACT IPF FUSION-UNDER-DEGRADATION (γ={gamma_val}, MC={MC_CONCORDANT_DRAWS})")
pool_idx_by_r = [np.where(R_test_all == r)[0] for r in range(N_RISK)]
assert all(len(a) > 0 for a in pool_idx_by_r), "Empty risk class in test_all weather pool!"

def make_b0_hard(y_pred_seg, eps=1e-6):
    H = np.full((len(y_pred_seg), N_CLASSES), eps / (N_CLASSES - 1), dtype=np.float64)
    H[np.arange(len(y_pred_seg)), y_pred_seg] = 1.0 - eps
    return H

def sample_concordant_weather(y_true_arr, mc_draws=MC_CONCORDANT_DRAWS, seed=GLOBAL_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true_arr)
    W_mc = np.zeros((mc_draws, n, N_RISK), dtype=np.float64)
    for d in range(mc_draws):
        for c in range(N_CLASSES):
            c_idx = np.where(y_true_arr == c)[0]
            if len(c_idx) == 0:
                continue
            r_draws = rng.choice(N_RISK, size=len(c_idx), p=P_R_given_C[c])
            for r in range(N_RISK):
                sub = c_idx[r_draws == r]
                if len(sub) > 0:
                    W_mc[d, sub, :] = W_test_all[rng.choice(pool_idx_by_r[r], size=len(sub), replace=True)]
    return W_mc

def make_discordant_weather(y_true_arr):
    W_adv = np.zeros((len(y_true_arr), N_RISK), dtype=np.float64)
    for i, y in enumerate(y_true_arr):
        W_adv[i] = w_p99 if y == 0 else (w_p75 if y == 1 else (w_p25 if y == 2 else w_p01))
    return W_adv

fusion_rows = []
for sp_name in ("valid", "test"):
    df_sp = df_all_preds[df_all_preds["split"] == sp_name].copy()
    y_sp_ref = df_sp[df_sp["condition"] == "clean"].sort_values("image_id")["y_true"].values
    W_conc_mc = sample_concordant_weather(y_sp_ref, mc_draws=MC_CONCORDANT_DRAWS, seed=GLOBAL_SEED + (0 if sp_name == "valid" else 7))
    W_disc    = make_discordant_weather(y_sp_ref)

    fixed_regimes = [
        ("Climatology_Null",       p_clim_vec,    "null_invariance"),
        ("HighRisk_Q75_Season",    w_hi_q75_mean, "prior_shift_high"),
        ("LowRisk_Q25_Season",     w_lo_q25_mean, "prior_shift_low"),
        ("HighRisk_P99_Safety",    w_p99,         "safety_upper_bound"),
        ("Discordant_Adversarial", W_disc,        "adversarial_mismatch"),
    ]

    for fam, lv, cname in CONDITIONS:
        sub = df_sp[df_sp["condition"] == cname].sort_values("image_id").reset_index(drop=True)
        yt, yp_seg = sub["y_true"].values, sub["y_pred_seg"].values
        Pm4 = sub[[f"p_m4_{c}" for c in CLASS_NAMES]].values
        Pb0 = make_b0_hard(yp_seg, eps=1e-6)
        c0_m = (yt == 0)
        pm_m4, nll_m4, rps_m4, _ = prob_metrics(Pm4, yt)
        pm_b0, _, _, _           = prob_metrics(Pb0, yt)

        for rname, w_vec, rtype in fixed_regimes:
            Pf_m4 = fuse_ipf_batch(Pm4, w_vec, p_clim_vec, P_R_given_C)
            Pf_b0 = fuse_ipf_batch(Pb0, w_vec, p_clim_vec, P_R_given_C)
            pm_f, nll_f, rps_f, _ = prob_metrics(Pf_m4, yt)
            pm_b0f, _, _, _       = prob_metrics(Pf_b0, yt)
            dnll, dnll_lo, dnll_hi = paired_bootstrap_ci(nll_f - nll_m4, B=BOOTSTRAP_B, seed=GLOBAL_SEED)
            drps, drps_lo, drps_hi = paired_bootstrap_ci(rps_f - rps_m4, B=BOOTSTRAP_B, seed=GLOBAL_SEED)
            fusion_rows.append({
                "cohort_protocol": "semi_synthetic_unlinked_cohort",
                "split": sp_name, "condition": cname, "family": fam, "level": lv,
                "regime": rname, "regime_type": rtype, "n": len(yt),
                "NLL_M4": pm_m4["NLL"], "NLL_M4_plus_W": pm_f["NLL"],
                "dNLL_M4W_minus_M4": dnll, "dNLL_CI95_lo": dnll_lo, "dNLL_CI95_hi": dnll_hi,
                "RPS_M4": pm_m4["RPS"], "RPS_M4_plus_W": pm_f["RPS"],
                "dRPS_M4W_minus_M4": drps, "dRPS_CI95_lo": drps_lo, "dRPS_CI95_hi": drps_hi,
                "QWK_M4": pm_m4["QWK"], "QWK_M4_plus_W": pm_f["QWK"], "dQWK_M4W_minus_M4": pm_f["QWK"] - pm_m4["QWK"],
                "macro_F1_M4": pm_m4["macro_F1"], "macro_F1_M4_plus_W": pm_f["macro_F1"],
                "acc_M4": pm_m4["acc"], "acc_M4_plus_W": pm_f["acc"],
                "ECE_10_M4": pm_m4["ECE_10"], "ECE_10_M4_plus_W": pm_f["ECE_10"],
                "flip_rate_M4W_pct": 100.0 * float(np.mean(np.argmax(Pf_m4, axis=1) != np.argmax(Pm4, axis=1))),
                "flip_rate_C0_M4W_pct": 100.0 * float(np.mean(np.argmax(Pf_m4[c0_m], axis=1) != 0)),
                "flip_rate_B0W_pct": 100.0 * float(np.mean(np.argmax(Pf_b0, axis=1) != yp_seg)),
                "dQWK_B0W_minus_B0": pm_b0f["QWK"] - pm_b0["QWK"], "mc_dNLL_sd": np.nan,
            })

        mc_nll_diff = np.zeros((MC_CONCORDANT_DRAWS, len(yt)), dtype=np.float64)
        mc_rps_diff = np.zeros((MC_CONCORDANT_DRAWS, len(yt)), dtype=np.float64)
        mc_nll_f, mc_rps_f, mc_qwk_f, mc_f1_f, mc_acc_f, mc_ece_f = [], [], [], [], [], []
        mc_flip, mc_flip_c0, mc_flip_b0 = [], [], []
        for d in range(MC_CONCORDANT_DRAWS):
            Pf_d  = fuse_ipf_batch(Pm4, W_conc_mc[d], p_clim_vec, P_R_given_C)
            Pb0_d = fuse_ipf_batch(Pb0, W_conc_mc[d], p_clim_vec, P_R_given_C)
            pm_d, nf_d, rf_d, _ = prob_metrics(Pf_d, yt)
            mc_nll_diff[d] = nf_d - nll_m4
            mc_rps_diff[d] = rf_d - rps_m4
            mc_nll_f.append(pm_d["NLL"]); mc_rps_f.append(pm_d["RPS"]); mc_qwk_f.append(pm_d["QWK"])
            mc_f1_f.append(pm_d["macro_F1"]); mc_acc_f.append(pm_d["acc"]); mc_ece_f.append(pm_d["ECE_10"])
            mc_flip.append(float(np.mean(np.argmax(Pf_d, axis=1) != np.argmax(Pm4, axis=1))))
            mc_flip_c0.append(float(np.mean(np.argmax(Pf_d[c0_m], axis=1) != 0)))
            mc_flip_b0.append(float(np.mean(np.argmax(Pb0_d, axis=1) != yp_seg)))
        dnll, dnll_lo, dnll_hi = paired_bootstrap_ci(mc_nll_diff.mean(axis=0), B=BOOTSTRAP_B, seed=GLOBAL_SEED)
        drps, drps_lo, drps_hi = paired_bootstrap_ci(mc_rps_diff.mean(axis=0), B=BOOTSTRAP_B, seed=GLOBAL_SEED)
        fusion_rows.append({
            "cohort_protocol": "semi_synthetic_unlinked_cohort",
            "split": sp_name, "condition": cname, "family": fam, "level": lv,
            "regime": "ClassConcordant_RealWeather_MC", "regime_type": "bayes_consistent_mc", "n": len(yt),
            "NLL_M4": pm_m4["NLL"], "NLL_M4_plus_W": float(np.mean(mc_nll_f)),
            "dNLL_M4W_minus_M4": dnll, "dNLL_CI95_lo": dnll_lo, "dNLL_CI95_hi": dnll_hi,
            "RPS_M4": pm_m4["RPS"], "RPS_M4_plus_W": float(np.mean(mc_rps_f)),
            "dRPS_M4W_minus_M4": drps, "dRPS_CI95_lo": drps_lo, "dRPS_CI95_hi": drps_hi,
            "QWK_M4": pm_m4["QWK"], "QWK_M4_plus_W": float(np.mean(mc_qwk_f)), "dQWK_M4W_minus_M4": float(np.mean(mc_qwk_f) - pm_m4["QWK"]),
            "macro_F1_M4": pm_m4["macro_F1"], "macro_F1_M4_plus_W": float(np.mean(mc_f1_f)),
            "acc_M4": pm_m4["acc"], "acc_M4_plus_W": float(np.mean(mc_acc_f)),
            "ECE_10_M4": pm_m4["ECE_10"], "ECE_10_M4_plus_W": float(np.mean(mc_ece_f)),
            "flip_rate_M4W_pct": 100.0 * float(np.mean(mc_flip)),
            "flip_rate_C0_M4W_pct": 100.0 * float(np.mean(mc_flip_c0)),
            "flip_rate_B0W_pct": 100.0 * float(np.mean(mc_flip_b0)),
            "dQWK_B0W_minus_B0": 0.0, "mc_dNLL_sd": float(np.std(mc_nll_diff.mean(axis=1))),
        })

df_fus = pd.DataFrame(fusion_rows)
df_fus.to_csv(OUT_DIR / "fusion_under_degradation.csv", index=False)

corr_rows = []
for sp_name in ("valid", "test"):
    sub_r = df_rob[df_rob["split"] == sp_name][["condition", "QWK_seg", "severity_MAE_pp", "NLL_m4", "mean_sigma_pred_dis"]]
    for reg in ("ClassConcordant_RealWeather_MC", "HighRisk_Q75_Season", "Discordant_Adversarial"):
        sub_f = df_fus[(df_fus["split"] == sp_name) & (df_fus["regime"] == reg)].merge(sub_r, on="condition")
        gain_nll = -sub_f["dNLL_M4W_minus_M4"].values
        gain_rps = -sub_f["dRPS_M4W_minus_M4"].values
        for xcol in ("NLL_m4", "severity_MAE_pp", "mean_sigma_pred_dis"):
            r_nll, p_nll = safe_spearman(sub_f[xcol].values, gain_nll)
            r_rps, p_rps = safe_spearman(sub_f[xcol].values, gain_rps)
            corr_rows.append({
                "split": sp_name, "regime": reg, "degradation_metric": xcol, "n_conditions": len(sub_f),
                "spearman_rho_vs_neg_dNLL": r_nll, "p_val_dNLL": p_nll,
                "spearman_rho_vs_neg_dRPS": r_rps, "p_val_dRPS": p_rps,
                "clean_dNLL": float(sub_f.loc[sub_f["condition"]=="clean", "dNLL_M4W_minus_M4"].iloc[0]),
                "mean_corrupted_dNLL": float(sub_f.loc[sub_f["condition"]!="clean", "dNLL_M4W_minus_M4"].mean()),
                "worst_L3_dNLL": float(sub_f.loc[sub_f["level"]==3, "dNLL_M4W_minus_M4"].min()),
            })
df_corr = pd.DataFrame(corr_rows)
df_corr.to_csv(OUT_DIR / "fusion_gain_vs_degradation_correlation.csv", index=False)

# Headline printouts
print("\n[6/7] STAGE 6 HEADLINE RESULTS (LOCKED TEST, n=106)")
print("\n  >> Degradation Summary by Corruption Family (vs Clean):")
print(df_fam_sum[df_fam_sum["split"] == "test"][[
    "family", "mean_QWK_seg", "dQWK_vs_clean", "worst_L3_QWK_seg",
    "mean_MAE_pp", "mean_DisDice", "mean_NLL_m4", "mean_conf90_cov_dis", "mean_HFP_pct"
]].round(4).to_string(index=False))

cc_t   = df_fus[(df_fus["split"] == "test") & (df_fus["regime"] == "ClassConcordant_RealWeather_MC")]
null_t = df_fus[(df_fus["split"] == "test") & (df_fus["regime"] == "Climatology_Null")]
p99_t  = df_fus[(df_fus["split"] == "test") & (df_fus["regime"] == "HighRisk_P99_Safety")]
print("\n  >> ClassConcordant_RealWeather_MC Fusion Lift by Corruption Level (Test):")
print(cc_t.groupby("level")[["NLL_M4", "NLL_M4_plus_W", "dNLL_M4W_minus_M4", "dRPS_M4W_minus_M4",
                             "dQWK_M4W_minus_M4", "flip_rate_M4W_pct", "flip_rate_C0_M4W_pct", "flip_rate_B0W_pct"]].mean().round(5).to_string())

print("\n  >> Fusion Lift vs Visual Degradation Correlation (Test):")
print(df_corr[df_corr["split"] == "test"][[
    "regime", "degradation_metric", "spearman_rho_vs_neg_dNLL", "p_val_dNLL", "clean_dNLL", "mean_corrupted_dNLL", "worst_L3_dNLL"
]].round(5).to_string(index=False))

print("\n  >> Safety Guardrails (Test):")
print(f"    Climatology_Null max |dNLL|   : {null_t['dNLL_M4W_minus_M4'].abs().max():.2e} | max flip: {null_t['flip_rate_M4W_pct'].max():.2f}%")
print(f"    HighRisk_P99_Safety C0 flip % : mean={p99_t['flip_rate_C0_M4W_pct'].mean():.2f}%, max={p99_t['flip_rate_C0_M4W_pct'].max():.2f}%")
print(f"    B0_Hard+W max flip % (ALL)    : {df_fus['flip_rate_B0W_pct'].max():.2f}%")

# 9) Publication-Ready Figures (300 DPI)
print("\n[7/7] GENERATING PUBLICATION-READY FIGURES & STAGE 6 MANIFEST")
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fam_colors = {
    "brightness_shadow":   "#2b5c8f", "overexposure_glare":  "#e07a22",
    "gaussian_blur":       "#7c4d9f", "jpeg_compression":    "#3b9a7c",
    "white_balance_drift": "#c73e3a", "random_occlusion":    "#595959",
}
fam_labels = {
    "brightness_shadow":   "Shadow / Low-Light", "overexposure_glare":  "Overexposure / Glare",
    "gaussian_blur":       "Gaussian Blur",      "jpeg_compression":    "JPEG Compression",
    "white_balance_drift": "White-Balance Drift","random_occlusion":    "Random Occlusion",
}

# Fig 6.1 — Degradation Curves
fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharex=True)
panels = [
    ("QWK_seg", "QWK (seg_head)", None), ("severity_MAE_pp", "Severity MAE (pp)", None),
    ("lesion_Dice_diseased", "Lesion Dice (diseased)", None), ("NLL_m4", "Calibrated NLL (M4 frozen)", None),
    ("ECE_10_m4", "ECE-10 (M4 frozen)", None), ("conf90_cov_dis", "90% Conformal Cov (diseased)", 0.90),
]
xs = [0, 1, 2, 3]
for ax, (metric, title, refline) in zip(axes.ravel(), panels):
    for fam in FAMILIES:
        y_t = [df_rob[(df_rob["split"]=="test")  & (df_rob["condition"]==("clean" if lv==0 else f"{fam}_L{lv}"))][metric].iloc[0] for lv in xs]
        y_v = [df_rob[(df_rob["split"]=="valid") & (df_rob["condition"]==("clean" if lv==0 else f"{fam}_L{lv}"))][metric].iloc[0] for lv in xs]
        ax.plot(xs, y_t, "-o", color=fam_colors[fam], lw=2.0, ms=4.8, label=fam_labels[fam])
        ax.plot(xs, y_v, "--", color=fam_colors[fam], lw=1.1, alpha=0.55)
    if refline is not None:
        ax.axhline(refline, color="black", ls=":", lw=1.3, label="Target 0.90")
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(["Clean", "L1 Mild", "L2 Mod", "L3 Sev"])
    ax.grid(alpha=0.22)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.985), fontsize=8.8)
fig.suptitle(f"Stage 6: {winner_arch} (3-seed + 4x TTA) Field-Corruption Stress Test [{IMG_VER}] — Test (solid) vs Valid (dashed)",
             y=1.02, fontsize=11.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "fig6_1_corruption_curves.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 6.2 — Hero Fusion-Under-Degradation Figure
fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
ax = axes[0]
order_conds = ["clean"] + [f"{f}_L3" for f in FAMILIES]
y_pos = np.arange(len(order_conds))
cc_idx = cc_t.set_index("condition")
c_means = [cc_idx.loc[c, "dNLL_M4W_minus_M4"] for c in order_conds]
c_lo    = [c_means[i] - cc_idx.loc[c, "dNLL_CI95_lo"] for i, c in enumerate(order_conds)]
c_hi    = [cc_idx.loc[c, "dNLL_CI95_hi"] - c_means[i] for i, c in enumerate(order_conds)]
ax.barh(y_pos, c_means, xerr=[c_lo, c_hi], color=["#333333"] + [fam_colors[f] for f in FAMILIES], alpha=0.88, capsize=3, height=0.62)
ax.axvline(0.0, color="black", lw=1.0, ls="--")
ax.set_yticks(y_pos); ax.set_yticklabels(["Clean"] + [f"{fam_labels[f]} (L3)" for f in FAMILIES], fontsize=8.3)
ax.invert_yaxis(); ax.set_xlabel("ΔNLL = NLL(M4+W) − NLL(M4)  [negative = better]")
ax.set_title("(A) Concordant Fusion Lift (Test, 95% CI)", fontweight="bold"); ax.grid(axis="x", alpha=0.22)

ax = axes[1]
sc_df = cc_t.merge(df_rob[df_rob["split"]=="test"][["condition", "NLL_m4"]], on="condition")
for fam in ["clean"] + FAMILIES:
    sdf = sc_df[sc_df["family"] == fam]
    ax.scatter(sdf["NLL_m4"], -sdf["dNLL_M4W_minus_M4"],
               s=[70 if lv == 0 else (35 + 22 * lv) for lv in sdf["level"]],
               c="#111111" if fam == "clean" else fam_colors[fam], alpha=0.85, edgecolors="white", lw=0.6,
               label="Clean" if fam == "clean" else fam_labels[fam])
rho_b = df_corr[(df_corr["split"]=="test") & (df_corr["regime"]=="ClassConcordant_RealWeather_MC") & (df_corr["degradation_metric"]=="NLL_m4")].iloc[0]
rho_txt = f"{rho_b['spearman_rho_vs_neg_dNLL']:.3f}" if np.isfinite(rho_b["spearman_rho_vs_neg_dNLL"]) else "nan"
pval_txt = f"{rho_b['p_val_dNLL']:.1e}" if np.isfinite(rho_b["p_val_dNLL"]) else "nan"
ax.axhline(0.0, color="black", ls="--", lw=0.9)
ax.set_xlabel("Visual Degradation: Image-Only M4 NLL"); ax.set_ylabel("Fusion Gain: −ΔNLL  [higher = larger lift]")
ax.set_title(f"(B) Lift vs Degradation (ρ={rho_txt}, p={pval_txt})", fontweight="bold")
ax.grid(alpha=0.22)

ax = axes[2]
levels = [0, 1, 2, 3]
ax.plot(levels, cc_t.groupby("level")["flip_rate_M4W_pct"].mean().reindex(levels).values, "-o", color="#2b5c8f", lw=2.2, label="M4+W all flip % (Concordant)")
ax.plot(levels, p99_t.groupby("level")["flip_rate_C0_M4W_pct"].mean().reindex(levels).values, "-s", color="#c73e3a", lw=2.0, label="M4+W C0 FP % (HighRisk P99)")
ax.plot(levels, cc_t.groupby("level")["flip_rate_C0_M4W_pct"].mean().reindex(levels).values, "--^", color="#3b9a7c", lw=1.7, label="M4+W C0 FP % (Concordant)")
ax.plot(levels, cc_t.groupby("level")["flip_rate_B0W_pct"].mean().reindex(levels).values, ":d", color="#555555", lw=1.8, label="B0_Hard+W flip % (0%)")
ax.set_xticks(levels); ax.set_xticklabels(["Clean", "L1", "L2", "L3"])
ax.set_ylabel("Prediction Flip Rate (%)"); ax.set_title("(C) Update Capacity vs C0 Safety (Test)", fontweight="bold")
ax.legend(fontsize=7.8, frameon=False, loc="upper left"); ax.grid(alpha=0.22)

fig.suptitle(f"Exact IPF Fusion-Under-Degradation (Semi-Synthetic Unlinked Cohort, γ={gamma_val}, MC={MC_CONCORDANT_DRAWS})",
             y=1.02, fontsize=11.3, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig6_2_fusion_under_degradation.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 6.3 — Representative Visual Stress Examples (Test, Clean + L2 of all 6 families)
ex_cand = df_all_preds[(df_all_preds["split"]=="test") & (df_all_preds["condition"]=="clean") &
                       (df_all_preds["S_GT"] >= 12.0) & (df_all_preds["S_GT"] <= 28.0) &
                       (df_all_preds["y_pred_seg"] == df_all_preds["y_true"])]
if len(ex_cand) == 0:
    ex_cand = df_all_preds[(df_all_preds["split"]=="test") & (df_all_preds["condition"]=="clean") & (df_all_preds["y_true"] > 0)]
ex_uid = ex_cand.iloc[0]["image_id"]
ex_i = int(np.where(uids == ex_uid)[0][0])

fig, axes = plt.subplots(1, 7, figsize=(17.5, 3.05))
for ax, (fam, lv, label) in zip(axes, [("clean", 0, "Clean")] + [(f, 2, f"{fam_labels[f]}\n(L2 Mod)") for f in FAMILIES]):
    im_c, _ = apply_corruption(raw_imgs_256[ex_i], gt_leaves[ex_i], fam, lv, ex_uid)
    ps_ex, _ = predict_ensemble_probs(im_c[None], models, tta_mode=BEST_TTA, agg_mode=BEST_AGG, batch_size=1)
    sev_e, _, lsb_e, mp_e, uth_e = extract_seg_features(ps_ex)
    _, sig_e, _ = m4_predict_probs(sev_e, mp_e, uth_e)
    gt_ls_e = (gt_lesions[ex_i] > 0) & (gt_leaves[ex_i] > 0)
    dice_e = 2.0 * (lsb_e[0] & gt_ls_e).sum() / max(lsb_e[0].sum() + gt_ls_e.sum(), 1)
    ax.imshow(im_c)
    ax.contour(gt_ls_e.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=0.85)
    ax.contour(lsb_e[0].astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=0.85, linestyles="--")
    ax.set_title(f"{label}\nS={sev_e[0]:.1f}% (GT {s_gt[ex_i]:.1f}%)\nD={dice_e:.2f} | σ={sig_e[0]:.2f}", fontsize=7.6)
    ax.axis("off")
fig.suptitle(f"Visual Stress Example (Locked Test: {ex_uid[:38]}...) — Cyan=GT Lesion | Red dashed=Pred Lesion",
             y=1.06, fontsize=10.2, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig6_3_corrupted_visual_examples.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Save Stage 6 summary manifest with SHA-256 hashes
artifacts = sorted([p for p in OUT_DIR.rglob("*") if p.is_file() and "cache_preds" not in p.parts])
stage6_summary = {
    "stage": "06_robustness_stress", "image_version": IMG_VER, "dataset_sha256": ds_sha_expected,
    "completed_utc": datetime.now(timezone.utc).isoformat(), "runtime_sec": round(time.time() - t_stage_start, 2),
    "device": str(DEVICE), "gpu_name": gpu_name,
    "cohort_disclaimer": (
        "Images (n=1,108) and weather stations (47 stations, 53,858 windows) are strictly separate "
        "unlinked cohorts. Fusion-under-degradation regimes are explicit semi-synthetic simulations "
        "with zero fabricated 1-to-1 field pairings."
    ),
    "n_conditions": len(CONDITIONS), "corruption_families": FAMILIES, "levels": [1, 2, 3],
    "mc_concordant_draws": MC_CONCORDANT_DRAWS, "bootstrap_b": BOOTSTRAP_B,
    "hurdle_formula_matched": BEST_HURDLE_NAME, "m4_clean_mean_abs_dP": p_err_m4,
    "stage4_gamma_used": gamma_val, "stage4_p_clim_R": p_clim_vec.tolist(),
    "clean_test_headline": {
        "QWK_seg": m_tst_clean["QWK"], "severity_MAE_pp": m_tst_clean["sev_MAE_pp"],
        "lesion_Dice_diseased": m_tst_clean["DisDice"], "NLL_m4": m4_tst_pm["NLL"],
        "conf90_cov_dis": cov_tst_dis,
    },
    "corrupted_test_all_mean": df_fam_sum[(df_fam_sum["split"]=="test") & (df_fam_sum["family"]=="ALL_CORRUPTED")].iloc[0].to_dict(),
    "fusion_lift_correlation_test": df_corr[(df_corr["split"]=="test") & (df_corr["regime"]=="ClassConcordant_RealWeather_MC")].to_dict(orient="records"),
    "climatology_null_max_abs_dnll_test": float(null_t["dNLL_M4W_minus_M4"].abs().max()),
    "p99_max_c0_flip_pct_test": float(p99_t["flip_rate_C0_M4W_pct"].max()),
    "b0_hard_max_flip_pct_all": float(df_fus["flip_rate_B0W_pct"].max()),
    "artifact_sha256": {str(p.relative_to(OUT_DIR)): sha256_file(p) for p in artifacts},
}
(OUT_DIR / "stage6_summary.json").write_text(json.dumps(stage6_summary, indent=2), encoding="utf-8")

print("\n" + "=" * 88)
print(f"STAGE 6 COMPLETE in {(time.time() - t_stage_start)/60:.2f} min | {len(artifacts)} artifacts + stage6_summary.json saved to:")
print(f"  {OUT_DIR}")
print("  Read-only dirs (frozen_sensor/, data_registry/, 01_..05_) were NOT modified.")
print("=" * 88)

"""
# **`Stage 7 — Cross-Architecture Generalization & Lightweight Backbone Ablation (07_backbone_ablation/)`**
"""

# ==============================================================================
# STAGE 7 — CROSS-ARCHITECTURE GENERALIZATION & LIGHTWEIGHT BACKBONE ABLATION
# Notebook: 02_plb_phase2_extensions_stages6_9_v1.ipynb
# Outputs : /content/drive/MyDrive/2nd Phase PLB Workspace/runs/{active_image_version}/07_backbone_ablation/
# Rules   : Single-cell copy-safe | Auto-mounts Drive | Version-agnostic |
#           Zero mutation to frozen_sensor/, data_registry/, or Stages 01–06 |
#           Crash-safe per-run Drive checkpointing & resume
# ==============================================================================
import os
import gc
import json
import time
import math
import shutil
import random
import hashlib
import tarfile
import inspect
import warnings
from pathlib import Path
from datetime import datetime, timezone

import yaml
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------ USER SWITCHES ---------------------------------
ALLOW_CPU_RUN        = False             # Keep False to avoid slow CPU training; use T4 GPU.
FORCE_RECOMPUTE      = False             # False = skip runs with verified done.json on Drive.
INCLUDE_3SEED_SEGONLY = True             # True = 12 runs (3-seed SegOnly & 3-seed SegCORAL x 2 backbones)
                                         # False = 8 runs (matches Stage 2: s42 SegOnly + 3-seed SegCORAL)
SEEDS                = [42, 102, 202]
TRAIN_SIZE           = 256
EPOCHS               = 65
WARMUP_EPOCHS        = 3
BATCH_SIZE           = 16
CORAL_WEIGHT         = 0.35
GRAD_CLIP            = 1.0
WEIGHT_DECAY         = 1e-4
BOOTSTRAP_B          = 2000
GLOBAL_SEED          = 42
# ------------------------------------------------------------------------------

t_stage_start = time.time()
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_NEAREST  = getattr(Image, "Resampling", Image).NEAREST
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4plus"]
N_CLASSES   = 5

# 1) Auto-mount Drive & load central pipeline_config.yaml
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH}"

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER    = str(CFG["active_image_version"])
REG_DIR    = Path(CFG["paths"]["data_registry_root"])
RUN_DIR    = Path(CFG["paths"]["runs_root"]) / IMG_VER
CACHE_ROOT = Path("/content/_plb_cache") / IMG_VER  # local temp cache only

OUT_DIR    = RUN_DIR / "07_backbone_ablation"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR    = OUT_DIR / "figures"
for d in (OUT_DIR, MODELS_DIR, FIG_DIR, CACHE_ROOT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = (DEVICE.type == "cuda")
gpu_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "NONE (CPU)"

print("=" * 90)
print(f"STAGE 7 — CROSS-ARCHITECTURE BACKBONE ABLATION | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"active_image_version : {IMG_VER}")
print(f"Device               : {DEVICE} ({gpu_name}) | AMP={USE_AMP} | timm={timm.__version__}")
print(f"Output dir (Drive)   : {OUT_DIR}")
print("=" * 90)

if DEVICE.type != "cuda" and not ALLOW_CPU_RUN:
    print("PAUSED: CPU runtime detected. Switch Colab to Runtime -> Change runtime type -> T4 GPU.")
    raise SystemExit("Switch Colab to T4 GPU and re-run.")

# 2) Backbone configurations (exact Stage 2 contract; controlled SegOnly vs SegCORAL within each)
BACKBONE_SPECS = {
    "mobilenetv3_large_100": {
        "display_name": "MobileNetV3-Large",
        "family": "Lightweight Inverted-Residual + SE",
        "dec_channels": [128, 64, 48, 24],
        "final_ch": 24,
        "lr_enc": 3e-4,
        "lr_dec": 3e-4,
        "weight_decay": WEIGHT_DECAY,
        "drop_path_rate": 0.0,
    },
    "convnext_tiny": {
        "display_name": "ConvNeXt-Tiny",
        "family": "Modern 7x7 Depthwise + LayerNorm",
        "dec_channels": [256, 128, 64],
        "final_ch": 32,
        "lr_enc": 1e-4,
        "lr_dec": 3e-4,
        "weight_decay": WEIGHT_DECAY,
        "drop_path_rate": 0.1,
    },
}

# Run schedule ordered by priority (s42 screen -> 3-seed SegCORAL -> 3-seed SegOnly)
RUN_PLAN = []
for bb in BACKBONE_SPECS:
    RUN_PLAN.append((bb, "SegOnly",  False, 42))
    RUN_PLAN.append((bb, "SegCORAL", True,  42))
for bb in BACKBONE_SPECS:
    for sd in SEEDS[1:]:
        RUN_PLAN.append((bb, "SegCORAL", True, sd))
if INCLUDE_3SEED_SEGONLY:
    for bb in BACKBONE_SPECS:
        for sd in SEEDS[1:]:
            RUN_PLAN.append((bb, "SegOnly", False, sd))
print(f"Planned runs ({len(RUN_PLAN)} total; resume-safe):")
for idx_r, (bb, var, uc, sd) in enumerate(RUN_PLAN, 1):
    print(f"  {idx_r:2d}. {bb}_{var}_s{sd}")

# 3) Utilities
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def safe_extract_tar(tar_path: Path, dest: Path, expected_sha: str):
    marker = dest / ".extracted_sha256"
    if marker.exists() and marker.read_text().strip() == expected_sha:
        print(f"  [CACHE OK] Local tar cache valid ({dest})")
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    print(f"  [EXTRACT] Unpacking {tar_path.name} -> {dest} (temp local cache only)...")
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Unsafe tar member path blocked: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"Unexpected link in dataset tar: {m.name}")
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(dest, members=members, filter="data")
        else:
            tf.extractall(dest, members=members)
    marker.write_text(expected_sha)
    print(f"  [EXTRACT DONE] {len(members)} members extracted.")

def sev_to_class(sev_pct):
    s = np.asarray(sev_pct, dtype=float)
    y = np.zeros(len(s), dtype=int)
    y[(s > 0.0) & (s <= 10.0)]  = 1
    y[(s > 10.0) & (s <= 20.0)] = 2
    y[(s > 20.0) & (s <= 30.0)] = 3
    y[s > 30.0]                 = 4
    return y

def compute_qwk(y_true, y_pred):
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if np.array_equal(yt, yp):
        return 1.0
    if len(np.unique(yt)) < 2 and len(np.unique(yp)) < 2:
        return 1.0 if yt[0] == yp[0] else 0.0
    q = cohen_kappa_score(yt, yp, weights="quadratic", labels=list(range(N_CLASSES)))
    return float(q) if np.isfinite(q) else 0.0

def compute_metrics_from_arrays(y_true, s_gt_arr, y_pred, s_pred_arr, lf_dice, ls_dice_e1,
                                ls_inter, gt_ls_area, pr_ls_area, nb_mask=None):
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    st, sp = np.asarray(s_gt_arr, dtype=float), np.asarray(s_pred_arr, dtype=float)
    gt_ls = np.asarray(gt_ls_area, dtype=int)
    pr_ls = np.asarray(pr_ls_area, dtype=int)
    dis_m = (gt_ls > 0)
    hlt_m = ~dis_m
    nb_only = (~np.asarray(nb_mask, dtype=bool)) if nb_mask is not None else None
    out = {
        "n": int(len(yt)),
        "QWK": compute_qwk(yt, yp),
        "ordinal_MAE": float(np.mean(np.abs(yp - yt))),
        "macro_F1": float(f1_score(yt, yp, average="macro", labels=list(range(N_CLASSES)), zero_division=0)),
        "acc": float(np.mean(yp == yt)),
        "severity_MAE_pct": float(np.mean(np.abs(sp - st))),
        "leaf_Dice": float(np.mean(lf_dice)),
        "lesion_Dice_diseased": float(np.mean(np.asarray(ls_dice_e1)[dis_m])) if dis_m.any() else np.nan,
        "lesion_Dice_all_empty1": float(np.mean(ls_dice_e1)),
        "micro_lesion_Dice": float(2.0 * np.sum(ls_inter) / max(np.sum(gt_ls + pr_ls), 1)),
        "healthy_FP_rate_pct": float(100.0 * np.mean(sp[hlt_m] > 0.0)) if hlt_m.any() else 0.0,
        "n_errors": int(np.sum(yp != yt)),
    }
    if nb_only is not None and nb_only.sum() > 0:
        out["NB_only_n"] = int(nb_only.sum())
        out["NB_only_QWK"] = compute_qwk(yt[nb_only], yp[nb_only])
        out["NB_only_macro_F1"] = float(f1_score(yt[nb_only], yp[nb_only], average="macro", labels=list(range(N_CLASSES)), zero_division=0))
    return out

def sel_tuple_val(m):
    """Exact Stage 2 Val-only lexicographic rule: (QWK, -ordinal_MAE, macro_F1, -severity_MAE_pct)."""
    return (round(m["QWK"], 6), -round(m["ordinal_MAE"], 6), round(m["macro_F1"], 6), -round(m["severity_MAE_pct"], 6))

def sel_score_scalar(m):
    return float(0.45 * m["QWK"] + 0.25 * m["macro_F1"] + 0.20 * (m["lesion_Dice_diseased"] if np.isfinite(m["lesion_Dice_diseased"]) else 0.0) + 0.10 * max(0.0, 1.0 - m["severity_MAE_pct"] / 10.0))

def safe_wilcoxon(diff_arr):
    d = np.asarray(diff_arr, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 5 or np.allclose(d, 0.0):
        return np.nan
    try:
        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return np.nan

def coral_probs_to_class_probs(p_gt):
    """Convert cumulative P(y>0..3) shape (N,4) into monotonic class probs (N,5)."""
    p = np.clip(np.asarray(p_gt, dtype=np.float64), 0.0, 1.0)
    # Enforce monotonicity gently via cumulative min across thresholds for well-formed PMF
    pm = np.minimum.accumulate(p, axis=1)
    pc = np.zeros((len(p), N_CLASSES), dtype=np.float64)
    pc[:, 0] = 1.0 - pm[:, 0]
    pc[:, 1] = pm[:, 0] - pm[:, 1]
    pc[:, 2] = pm[:, 1] - pm[:, 2]
    pc[:, 3] = pm[:, 2] - pm[:, 3]
    pc[:, 4] = pm[:, 3]
    pc = np.clip(pc, 0.0, 1.0)
    pc /= np.maximum(pc.sum(axis=1, keepdims=True), 1e-12)
    return pc

# 4) Load sealed Stage 1 manifest, dataset tar & Stage 2 ResNet-34 references (READ-ONLY)
print("\n[1/5] LOADING SEALED MANIFEST, RAM IMAGE CACHE & STAGE 2 REFERENCES")
tar_path      = REG_DIR / IMG_VER / "dataset.tar"
manifest_path = RUN_DIR / "01_manifest" / "image_manifest.csv"
s2_winner_p   = RUN_DIR / "02_visual_models" / "winner_info.json"
s2_raw_p      = RUN_DIR / "02_visual_models" / "visual_preds_raw.parquet"
s2_v1_done_p  = RUN_DIR / "02_visual_models" / "models" / "V1_SegOnly_s42" / "done.json"

for p in (tar_path, manifest_path, s2_winner_p, s2_raw_p):
    assert p.exists(), f"Missing sealed file: {p}"

tar_sha = sha256_file(tar_path)
s2_winner = json.loads(s2_winner_p.read_text(encoding="utf-8"))
ds_sha = str(s2_winner["dataset_sha256"])
print(f"  dataset_sha256 : {ds_sha[:16]}... | tar_sha256 : {tar_sha[:16]}...")

safe_extract_tar(tar_path, CACHE_ROOT, tar_sha)
df_manifest = pd.read_csv(manifest_path).reset_index(drop=True)
mask_thr = int(CFG.get("image_contract", {}).get("mask_binarization_threshold", 127))

# Preload ALL 1,108 resized 256x256 uint8 samples into RAM (~365 MB total) for fast GPU training
t_load = time.time()
imgs_all   = np.zeros((len(df_manifest), TRAIN_SIZE, TRAIN_SIZE, 3), dtype=np.uint8)
leaves_all = np.zeros((len(df_manifest), TRAIN_SIZE, TRAIN_SIZE), dtype=np.uint8)
les_all    = np.zeros((len(df_manifest), TRAIN_SIZE, TRAIN_SIZE), dtype=np.uint8)
for i, r in df_manifest.iterrows():
    im = Image.open(CACHE_ROOT / str(r["rgb_rel"])).convert("RGB")
    if im.size != (TRAIN_SIZE, TRAIN_SIZE):
        im = im.resize((TRAIN_SIZE, TRAIN_SIZE), RESAMPLE_BILINEAR)
    lf = np.array(Image.open(CACHE_ROOT / str(r["leaf_rel"])).convert("L").resize((TRAIN_SIZE, TRAIN_SIZE), RESAMPLE_NEAREST))
    ls = np.array(Image.open(CACHE_ROOT / str(r["lesion_rel"])).convert("L").resize((TRAIN_SIZE, TRAIN_SIZE), RESAMPLE_NEAREST))
    imgs_all[i]   = np.array(im, dtype=np.uint8)
    leaves_all[i] = (lf > mask_thr).astype(np.uint8)
    les_all[i]    = ((ls > mask_thr) & (lf > mask_thr)).astype(np.uint8)

uids_all   = df_manifest["image_id"].astype(str).values
splits_all = df_manifest["split"].astype(str).values
s_gt_all   = df_manifest["s_gt"].astype(float).values
y_gt_all   = df_manifest["severity_idx"].astype(int).values
nb_all     = df_manifest["near_boundary"].astype(bool).values

idx_trn = np.where(splits_all == "train")[0]
idx_val = np.where(splits_all == "valid")[0]
idx_tst = np.where(splits_all == "test")[0]
idx_vt  = np.concatenate([idx_val, idx_tst])
print(f"  RAM cache loaded in {time.time()-t_load:.1f}s | train={len(idx_trn)}, valid={len(idx_val)}, test={len(idx_tst)} "
      f"({(imgs_all.nbytes + leaves_all.nbytes + les_all.nbytes)/1e6:.1f} MB)")

IMN_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMN_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

class PLBMemDataset(Dataset):
    def __init__(self, idxs, augment=False):
        self.idxs = np.asarray(idxs, dtype=int)
        self.augment = augment

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        k = self.idxs[i]
        img = imgs_all[k]
        lf  = leaves_all[k]
        ls  = les_all[k]

        if self.augment:
            # Dihedral transforms preserve exact severity %
            if random.random() < 0.5:
                img = img[:, ::-1, :]
                lf  = lf[:, ::-1]
                ls  = ls[:, ::-1]
            if random.random() < 0.5:
                img = img[::-1, :, :]
                lf  = lf[::-1, :]
                ls  = ls[::-1, :]
            rot_k = random.randint(0, 3)
            if rot_k:
                img = np.rot90(img, rot_k)
                lf  = np.rot90(lf, rot_k)
                ls  = np.rot90(ls, rot_k)
            img = img.astype(np.float32) / 255.0
            # Mild field-realistic photometric jitter (RGB only; avoids confounding vs Stage 6)
            if random.random() < 0.7:
                b = random.uniform(0.85, 1.15)
                c = random.uniform(0.85, 1.15)
                m = img.mean(axis=(0, 1), keepdims=True)
                img = (img - m) * c + m * b
                img = np.clip(img, 0.0, 1.0)
                if random.random() < 0.5:
                    g = random.uniform(0.88, 1.14)
                    img = np.power(np.clip(img, 1e-6, 1.0), g)
                if random.random() < 0.5:
                    sat = random.uniform(0.88, 1.12)
                    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])[..., None]
                    img = np.clip(gray + (img - gray) * sat, 0.0, 1.0)
            lf = np.ascontiguousarray(lf, dtype=np.float32)
            ls = np.ascontiguousarray(ls, dtype=np.float32)
            img = np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)
        else:
            img = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)
            lf  = lf.astype(np.float32)
            ls  = ls.astype(np.float32)

        img = (img - IMN_MEAN) / IMN_STD
        return (
            torch.from_numpy(img),
            torch.from_numpy(np.stack([lf, ls], axis=0)),
            torch.tensor(int(y_gt_all[k]), dtype=torch.long),
            int(k),
        )

# 5) Generic Multi-Scale UNet + CORAL Auxiliary Head (supports 4-stage & 5-stage timm encoders)
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))

class GenericUNetCORAL(nn.Module):
    def __init__(self, backbone_name, dec_channels, final_ch=32, use_coral=True, pretrained=True, drop_path_rate=0.0):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_coral = use_coral

        kwargs = {"pretrained": pretrained, "features_only": True}
        if drop_path_rate > 0.0:
            kwargs["drop_path_rate"] = drop_path_rate
        self.encoder = timm.create_model(backbone_name, **kwargs)
        self.enc_channels   = list(self.encoder.feature_info.channels())
        self.enc_reductions = list(self.encoder.feature_info.reduction())
        assert len(self.enc_channels) >= 4, f"Unexpected pyramid depth for {backbone_name}: {self.enc_channels}"
        assert len(dec_channels) == len(self.enc_channels) - 1, (
            f"dec_channels len ({len(dec_channels)}) must equal n_stages-1 ({len(self.enc_channels)-1}) for {backbone_name}"
        )

        # Build decoder walking from deepest stage to shallowest stage
        self.up_blocks = nn.ModuleList()
        cur_ch = self.enc_channels[-1]
        for step, out_ch in enumerate(dec_channels):
            skip_ch = self.enc_channels[-(step + 2)]
            self.up_blocks.append(UpBlock(cur_ch + skip_ch, out_ch))
            cur_ch = out_ch

        # Smooth upsampling stem matching shallowest encoder stride (2 or 4 -> 1)
        top_red = int(self.enc_reductions[0])
        if top_red == 4:
            self.final_stage = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ConvBlock(cur_ch, 48),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ConvBlock(48, final_ch),
            )
        elif top_red == 2:
            self.final_stage = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ConvBlock(cur_ch, final_ch),
            )
        else:
            self.final_stage = ConvBlock(cur_ch, final_ch)
        self.seg_head = nn.Conv2d(final_ch, 2, kernel_size=1)

        if self.use_coral:
            c_last = self.enc_channels[-1]
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(2 * c_last, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.linspace(1.0, -1.0, 4))

    def _to_nchw(self, f, expected_c):
        if f.ndim == 4 and f.shape[1] != expected_c and f.shape[-1] == expected_c:
            return f.permute(0, 3, 1, 2).contiguous()
        return f

    def forward(self, x):
        raw_feats = self.encoder(x)
        feats = [self._to_nchw(f, c) for f, c in zip(raw_feats, self.enc_channels)]
        d = feats[-1]
        for step, up in enumerate(self.up_blocks):
            skip = feats[-(step + 2)]
            d = up(d, skip)
        d = self.final_stage(d)
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        seg_logits = self.seg_head(d)
        if self.use_coral:
            e_last = feats[-1]
            gp_avg = F.adaptive_avg_pool2d(e_last, 1).flatten(1)
            gp_max = F.adaptive_max_pool2d(e_last, 1).flatten(1)
            coral_logits = self.coral_mlp(torch.cat([gp_avg, gp_max], dim=1)) + self.coral_bias[None, :]
            return seg_logits, coral_logits
        return seg_logits, None

def dual_seg_coral_loss(seg_logits, coral_logits, masks, y_idx, use_coral=True, coral_w=CORAL_WEIGHT):
    # Compute losses in FP32 for numerical stability under AMP
    sl = seg_logits.float()
    mk = masks.float()
    lf_l, ls_l = sl[:, 0:1], sl[:, 1:2]
    lf_t, ls_t = mk[:, 0:1], mk[:, 1:2]

    def bce_dice(logit_ch, target_ch):
        bce = F.binary_cross_entropy_with_logits(logit_ch, target_ch)
        p = torch.sigmoid(logit_ch)
        inter = (p * target_ch).sum()
        denom = p.sum() + target_ch.sum()
        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        return 0.5 * bce + 0.5 * dice

    seg_loss = 0.4 * bce_dice(lf_l, lf_t) + 0.6 * bce_dice(ls_l, ls_t)
    if use_coral and coral_logits is not None:
        cl = coral_logits.float()
        ks = torch.arange(4, device=cl.device).unsqueeze(0)
        tgt = (y_idx.unsqueeze(1) > ks).float()
        coral_loss = F.binary_cross_entropy_with_logits(cl, tgt)
        return seg_loss + coral_w * coral_loss, seg_loss.detach(), coral_loss.detach()
    return seg_loss, seg_loss.detach(), torch.tensor(0.0, device=sl.device)

@torch.no_grad()
def predict_indices(model, idxs, tta_mode="1x", batch_size=32, use_coral=True):
    model.eval()
    idxs = np.asarray(idxs, dtype=int)
    N = len(idxs)
    x_np = (imgs_all[idxs].astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    x_np = (x_np - IMN_MEAN) / IMN_STD
    x_t  = torch.from_numpy(x_np)

    seg_acc   = np.zeros((N, 2, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    coral_acc = np.zeros((N, 4), dtype=np.float32) if use_coral else None
    coral_log = np.zeros((N, 4), dtype=np.float32) if use_coral else None
    n_views = 4 if tta_mode == "4x_hv" else 1

    for start in range(0, N, batch_size):
        xb = x_t[start:start + batch_size].to(DEVICE, non_blocking=True)
        views = [(xb, None)] if tta_mode == "1x" else [
            (xb, None),
            (torch.flip(xb, dims=[3]), [3]),
            (torch.flip(xb, dims=[2]), [2]),
            (torch.flip(xb, dims=[2, 3]), [2, 3]),
        ]
        b_seg = torch.zeros((xb.shape[0], 2, TRAIN_SIZE, TRAIN_SIZE), device=DEVICE, dtype=torch.float32)
        b_cp  = torch.zeros((xb.shape[0], 4), device=DEVICE, dtype=torch.float32) if use_coral else None
        b_cl  = torch.zeros((xb.shape[0], 4), device=DEVICE, dtype=torch.float32) if use_coral else None
        for xv, inv in views:
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                sl, cl = model(xv)
            sp = torch.sigmoid(sl.float())
            if inv is not None:
                sp = torch.flip(sp, dims=inv)
            b_seg += sp
            if use_coral and cl is not None:
                b_cp += torch.sigmoid(cl.float())
                b_cl += cl.float()
        seg_acc[start:start + batch_size] = (b_seg / n_views).cpu().numpy()
        if use_coral:
            coral_acc[start:start + batch_size] = (b_cp / n_views).cpu().numpy()
            coral_log[start:start + batch_size] = (b_cl / n_views).cpu().numpy()
    return seg_acc, coral_acc, coral_log

def probs_to_pred_df(idxs, p_seg, p_coral, l_coral, backbone, variant, seed_tag, tta_mode):
    idxs = np.asarray(idxs, dtype=int)
    p_lf, p_ls = p_seg[:, 0], p_seg[:, 1]
    lf_b = (p_lf >= 0.5)
    ls_b = (p_ls >= 0.5) & lf_b
    la   = lf_b.sum(axis=(1, 2))
    sev  = np.where(la > 0, 100.0 * ls_b.sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    s_lo = np.where(la > 0, 100.0 * ((p_ls >= 0.65) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    s_hi = np.where(la > 0, 100.0 * ((p_ls >= 0.35) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    uth  = 0.5 * np.abs(s_hi - s_lo)  # matches Stage 6 verified U_SCALE=0.5
    mp   = np.where(la > 0, (p_ls * lf_b).reshape(len(idxs), -1).max(axis=1), 0.0)

    gt_lf = leaves_all[idxs] > 0
    gt_ls = (les_all[idxs] > 0) & gt_lf
    lf_i = (lf_b & gt_lf).sum(axis=(1, 2)); lf_d = lf_b.sum(axis=(1, 2)) + gt_lf.sum(axis=(1, 2))
    ls_i = (ls_b & gt_ls).sum(axis=(1, 2)); ls_d = ls_b.sum(axis=(1, 2)) + gt_ls.sum(axis=(1, 2))

    df = pd.DataFrame({
        "backbone": backbone, "variant": variant, "seed_tag": seed_tag, "tta_mode": tta_mode,
        "image_id": uids_all[idxs], "split": splits_all[idxs],
        "s_gt": s_gt_all[idxs], "y_true": y_gt_all[idxs], "near_boundary": nb_all[idxs],
        "s_pred": sev, "y_pred_seg": sev_to_class(sev),
        "leaf_dice": np.where(lf_d == 0, 1.0, 2.0 * lf_i / np.maximum(lf_d, 1)),
        "lesion_dice_empty1": np.where(ls_d == 0, 1.0, 2.0 * ls_i / np.maximum(ls_d, 1)),
        "lesion_inter_px": ls_i.astype(int),
        "gt_lesion_area": gt_ls.sum(axis=(1, 2)).astype(int),
        "pred_lesion_area": ls_b.sum(axis=(1, 2)).astype(int),
        "maxp": mp, "u_thresh": uth,
    })
    if p_coral is not None:
        df["y_pred_coral"] = np.sum(p_coral >= 0.5, axis=1).astype(int)
        cp5 = coral_probs_to_class_probs(p_coral)
        for k in range(5):
            df[f"coral_p_c{k}"] = cp5[:, k]
        for k in range(4):
            df[f"coral_logit_{k}"] = l_coral[:, k]
    else:
        df["y_pred_coral"] = -1
        for k in range(5):
            df[f"coral_p_c{k}"] = np.nan
        for k in range(4):
            df[f"coral_logit_{k}"] = np.nan
    return df

def eval_df_split(df_sub, use_coral=True):
    m_seg = compute_metrics_from_arrays(
        df_sub["y_true"], df_sub["s_gt"], df_sub["y_pred_seg"], df_sub["s_pred"],
        df_sub["leaf_dice"], df_sub["lesion_dice_empty1"], df_sub["lesion_inter_px"],
        df_sub["gt_lesion_area"], df_sub["pred_lesion_area"], df_sub["near_boundary"]
    )
    if use_coral and (df_sub["y_pred_coral"] >= 0).all():
        m_seg["CORAL_QWK"] = compute_qwk(df_sub["y_true"], df_sub["y_pred_coral"])
        m_seg["CORAL_ord_MAE"] = float(np.mean(np.abs(df_sub["y_pred_coral"] - df_sub["y_true"])))
        m_seg["CORAL_macro_F1"] = float(f1_score(df_sub["y_true"], df_sub["y_pred_coral"], average="macro", labels=list(range(N_CLASSES)), zero_division=0))
        m_seg["CORAL_acc"] = float(np.mean(df_sub["y_pred_coral"] == df_sub["y_true"]))
    else:
        m_seg["CORAL_QWK"] = m_seg["CORAL_ord_MAE"] = m_seg["CORAL_macro_F1"] = m_seg["CORAL_acc"] = np.nan
    return m_seg

# 6) Probe architecture parameter counts once (quick sanity check)
print("\n[2/5] ARCHITECTURE FOOTPRINT CHECK")
arch_info = {}
for bb, spec in BACKBONE_SPECS.items():
    m_tmp = GenericUNetCORAL(bb, spec["dec_channels"], spec["final_ch"], use_coral=True, pretrained=False, drop_path_rate=spec["drop_path_rate"])
    p_enc = sum(p.numel() for p in m_tmp.encoder.parameters())
    p_tot = sum(p.numel() for p in m_tmp.parameters())
    x_d = torch.zeros(2, 3, TRAIN_SIZE, TRAIN_SIZE)
    sl_d, cl_d = m_tmp(x_d)
    assert sl_d.shape == (2, 2, TRAIN_SIZE, TRAIN_SIZE) and cl_d.shape == (2, 4)
    arch_info[bb] = {
        "display_name": spec["display_name"], "family": spec["family"],
        "enc_channels": m_tmp.enc_channels, "enc_reductions": m_tmp.enc_reductions,
        "params_encoder": int(p_enc), "params_total_coral": int(p_tot),
        "params_decoder_head": int(p_tot - p_enc),
    }
    print(f"  {spec['display_name']:20s} ({bb}): stages={m_tmp.enc_reductions} ch={m_tmp.enc_channels} | "
          f"enc={p_enc/1e6:.2f}M, total={p_tot/1e6:.2f}M (vs ResNet-34 24.61M)")
    del m_tmp

# 7) Training + Evaluation Loop (resumable per run on Drive)
print(f"\n[3/5] RUNNING / RESUMING {len(RUN_PLAN)} BACKBONE ABLATION RUNS (AMP={USE_AMP})")
def train_single_run(bb, variant, use_coral, seed):
    spec = BACKBONE_SPECS[bb]
    run_tag = f"{bb}_{variant}_s{seed}"
    rdir = MODELS_DIR / run_tag
    rdir.mkdir(parents=True, exist_ok=True)
    done_p = rdir / "done.json"
    ckpt_p = rdir / "best.pt"
    hist_p = rdir / "history.csv"
    pred_p = rdir / "preds_val_test.parquet"

    if not FORCE_RECOMPUTE and done_p.exists() and ckpt_p.exists() and pred_p.exists():
        info = json.loads(done_p.read_text(encoding="utf-8"))
        if info.get("dataset_sha256") == ds_sha and info.get("image_version") == IMG_VER:
            print(f"  [RESUME SKIP] {run_tag:36s} | Test(4x) QWK={info['test_4x']['QWK']:.4f} F1={info['test_4x']['macro_F1']:.4f} MAE={info['test_4x']['severity_MAE_pct']:.3f}pp")
            return info, pd.read_parquet(pred_p)

    t0 = time.time()
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    train_ds = PLBMemDataset(idx_trn, augment=True)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, generator=gen)

    model = GenericUNetCORAL(
        bb, spec["dec_channels"], spec["final_ch"], use_coral=use_coral,
        pretrained=True, drop_path_rate=spec["drop_path_rate"]
    ).to(DEVICE)

    enc_params = list(model.encoder.parameters())
    enc_ids = set(id(p) for p in enc_params)
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": spec["lr_enc"]},
        {"params": dec_params, "lr": spec["lr_dec"]},
    ], weight_decay=spec["weight_decay"])

    def lr_lambda(ep):
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(WARMUP_EPOCHS)
        prog = float(ep - WARMUP_EPOCHS) / float(max(EPOCHS - WARMUP_EPOCHS, 1))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_key = None
    best_ep = -1
    best_score = -1.0
    hist_rows = []
    print(f"  [TRAIN] {run_tag} (lr_enc={spec['lr_enc']}, lr_dec={spec['lr_dec']}, coral_w={CORAL_WEIGHT if use_coral else 0.0})")

    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_l = seg_l = cor_l = 0.0
        n_b = 0
        for xb, mb, yb, _ in train_dl:
            xb = xb.to(DEVICE, non_blocking=True)
            mb = mb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                sl, cl = model(xb)
            loss, sl_v, cl_v = dual_seg_coral_loss(sl, cl, mb, yb, use_coral=use_coral)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            tot_l += float(loss.detach())
            seg_l += float(sl_v)
            cor_l += float(cl_v)
            n_b += 1
        scheduler.step()

        # Val-only evaluation (1x) for checkpoint selection
        p_seg_v, p_cor_v, l_cor_v = predict_indices(model, idx_val, tta_mode="1x", batch_size=32, use_coral=use_coral)
        df_v = probs_to_pred_df(idx_val, p_seg_v, p_cor_v, l_cor_v, bb, variant, f"s{seed}", "1x")
        mv = eval_df_split(df_v, use_coral=use_coral)
        k_val = sel_tuple_val(mv)
        sc_val = sel_score_scalar(mv)
        if best_key is None or k_val > best_key:
            best_key = k_val
            best_ep = ep
            best_score = sc_val
            torch.save(model.state_dict(), ckpt_p)

        hist_rows.append({
            "epoch": ep, "lr_dec": optimizer.param_groups[1]["lr"],
            "train_loss": tot_l / max(n_b, 1), "train_seg_loss": seg_l / max(n_b, 1),
            "train_coral_loss": cor_l / max(n_b, 1),
            "val_QWK": mv["QWK"], "val_ord_MAE": mv["ordinal_MAE"], "val_macro_F1": mv["macro_F1"],
            "val_sev_MAE_pp": mv["severity_MAE_pct"], "val_DisDice": mv["lesion_Dice_diseased"],
            "val_HFP_pct": mv["healthy_FP_rate_pct"], "val_sel_score": sc_val,
        })
        if ep in (1, 20, 40, 65):
            print(f"    ep {ep:2d}/{EPOCHS} | loss={tot_l/n_b:.4f} | val QWK={mv['QWK']:.4f} F1={mv['macro_F1']:.4f} "
                  f"MAE={mv['severity_MAE_pct']:.3f} DisD={mv['lesion_Dice_diseased']:.4f} HFP={mv['healthy_FP_rate_pct']:.1f}% (best@{best_ep})")

    pd.DataFrame(hist_rows).to_csv(hist_p, index=False)

    # Reload best.pt & evaluate 1x and 4x_hv TTA on valid + test
    sd_best = torch.load(ckpt_p, map_location="cpu", weights_only=True) if "weights_only" in inspect.signature(torch.load).parameters else torch.load(ckpt_p, map_location="cpu")
    model.load_state_dict(sd_best, strict=True)
    p_s1, p_c1, l_c1 = predict_indices(model, idx_vt, tta_mode="1x",    batch_size=32, use_coral=use_coral)
    p_s4, p_c4, l_c4 = predict_indices(model, idx_vt, tta_mode="4x_hv", batch_size=32, use_coral=use_coral)
    df_p1 = probs_to_pred_df(idx_vt, p_s1, p_c1, l_c1, bb, variant, f"s{seed}", "1x")
    df_p4 = probs_to_pred_df(idx_vt, p_s4, p_c4, l_c4, bb, variant, f"s{seed}", "4x_hv")
    df_preds = pd.concat([df_p1, df_p4], ignore_index=True)
    df_preds.to_parquet(pred_p, index=False)

    m_v1 = eval_df_split(df_p1[df_p1["split"]=="valid"], use_coral)
    m_t1 = eval_df_split(df_p1[df_p1["split"]=="test"],  use_coral)
    m_v4 = eval_df_split(df_p4[df_p4["split"]=="valid"], use_coral)
    m_t4 = eval_df_split(df_p4[df_p4["split"]=="test"],  use_coral)

    rt = time.time() - t0
    info = {
        "run_tag": run_tag, "backbone": bb, "variant": variant, "use_coral": use_coral, "seed": seed,
        "image_version": IMG_VER, "dataset_sha256": ds_sha,
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "ckpt_bytes": int(ckpt_p.stat().st_size),
        "best_epoch": int(best_ep), "best_sel_score": round(best_score, 6),
        "runtime_sec": round(rt, 2),
        "hyperparams": {
            "train_size": TRAIN_SIZE, "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
            "batch_size": BATCH_SIZE, "lr_enc": spec["lr_enc"], "lr_dec": spec["lr_dec"],
            "weight_decay": spec["weight_decay"], "coral_weight": CORAL_WEIGHT if use_coral else 0.0,
            "grad_clip": GRAD_CLIP, "drop_path_rate": spec["drop_path_rate"],
        },
        "valid_1x": m_v1, "test_1x": m_t1, "valid_4x": m_v4, "test_4x": m_t4,
    }
    done_p.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  [DONE] {run_tag:36s} ({rt:.1f}s, best@{best_ep}, {ckpt_p.stat().st_size/1e6:.1f} MB) | "
          f"VAL(4x) QWK={m_v4['QWK']:.4f} MAE={m_v4['severity_MAE_pct']:.3f} | "
          f"TEST(4x) QWK={m_t4['QWK']:.4f} F1={m_t4['macro_F1']:.4f} MAE={m_t4['severity_MAE_pct']:.3f} DisD={m_t4['lesion_Dice_diseased']:.4f}")
    del model, optimizer, scheduler, scaler, train_dl, train_ds, p_s1, p_s4
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return info, df_preds

run_infos = []
all_pred_dfs = []
for bb, variant, use_coral, seed in RUN_PLAN:
    inf, dfp = train_single_run(bb, variant, use_coral, seed)
    run_infos.append(inf)
    all_pred_dfs.append(dfp)

# 8) Compute True Pixel-Level 3-Seed Ensembles for every (backbone, variant) with 3 seeds
print("\n[4/5] COMPUTING PIXEL-LEVEL 3-SEED ENSEMBLES & PAIRED COMPARISONS VS RESNET-34")
ens_rows = []
ens_pred_dfs = []

@torch.no_grad()
def eval_pixel_ensemble(bb, variant, use_coral, seeds_list):
    spec = BACKBONE_SPECS[bb]
    mdls = []
    for sd in seeds_list:
        cp = MODELS_DIR / f"{bb}_{variant}_s{sd}" / "best.pt"
        m = GenericUNetCORAL(bb, spec["dec_channels"], spec["final_ch"], use_coral=use_coral, pretrained=False, drop_path_rate=0.0).to(DEVICE)
        sd_w = torch.load(cp, map_location="cpu", weights_only=True) if "weights_only" in inspect.signature(torch.load).parameters else torch.load(cp, map_location="cpu")
        m.load_state_dict(sd_w, strict=True)
        m.eval()
        mdls.append(m)

    for tta_m in ("1x", "4x_hv"):
        s_acc = np.zeros((len(idx_vt), 2, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
        c_acc = np.zeros((len(idx_vt), 4), dtype=np.float32) if use_coral else None
        l_acc = np.zeros((len(idx_vt), 4), dtype=np.float32) if use_coral else None
        for m in mdls:
            ps, pc, lc = predict_indices(m, idx_vt, tta_mode=tta_m, batch_size=32, use_coral=use_coral)
            s_acc += ps
            if use_coral:
                c_acc += pc; l_acc += lc
        s_acc /= len(mdls)
        if use_coral:
            c_acc /= len(mdls); l_acc /= len(mdls)
        df_e = probs_to_pred_df(idx_vt, s_acc, c_acc, l_acc, bb, variant, "ensemble_3seed", tta_m)
        ens_pred_dfs.append(df_e)
        for sp_name in ("valid", "test"):
            ms = eval_df_split(df_e[df_e["split"] == sp_name], use_coral)
            ens_rows.append({"backbone": bb, "variant": variant, "seed_tag": "ensemble_3seed", "tta_mode": tta_m, "split": sp_name, **ms})

    for m in mdls:
        del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

variants_to_ens = [("SegCORAL", True)] + ([("SegOnly", False)] if INCLUDE_3SEED_SEGONLY else [])
for bb in BACKBONE_SPECS:
    for var, uc in variants_to_ens:
        eval_pixel_ensemble(bb, var, uc, SEEDS)

# Load Stage 2 ResNet-34 reference predictions (read-only!) into standardized frame
df_s2_raw = pd.read_parquet(s2_raw_p)
df_s2_vt  = df_s2_raw[df_s2_raw["split"].isin(["valid", "test"])].copy()
s2_gt_join = pd.DataFrame({
    "image_id": uids_all[idx_vt],
    "y_true": y_gt_all[idx_vt],
    "gt_lesion_area": ((les_all[idx_vt] > 0) & (leaves_all[idx_vt] > 0)).sum(axis=(1, 2)).astype(int),
})
df_s2_vt = df_s2_vt.merge(s2_gt_join, on="image_id", how="left")
# Reconstruct approximate lesion_inter_px from lesion_dice_empty1
ls_p_px = df_s2_vt["lesion_area_pred_px"].astype(int).values
ls_g_px = df_s2_vt["gt_lesion_area"].astype(int).values
s2_inter = np.round(0.5 * df_s2_vt["lesion_dice_empty1"].values * (ls_p_px + ls_g_px)).astype(int)
df_s2_std = pd.DataFrame({
    "backbone": "resnet34_stage2_ref", "variant": "SegCORAL", "seed_tag": df_s2_vt["seed_tag"].astype(str),
    "tta_mode": "4x_hv", "image_id": df_s2_vt["image_id"].astype(str), "split": df_s2_vt["split"].astype(str),
    "s_gt": df_s2_vt["s_gt"].astype(float), "y_true": df_s2_vt["y_true"].astype(int),
    "near_boundary": df_s2_vt["near_boundary"].astype(bool),
    "s_pred": df_s2_vt["s_pred"].astype(float), "y_pred_seg": df_s2_vt["seg_pred_idx"].astype(int),
    "leaf_dice": df_s2_vt["leaf_dice"].astype(float), "lesion_dice_empty1": df_s2_vt["lesion_dice_empty1"].astype(float),
    "lesion_inter_px": s2_inter, "gt_lesion_area": ls_g_px, "pred_lesion_area": ls_p_px,
    "maxp": df_s2_vt["lesion_max_prob_in_leaf"].astype(float),
    "u_thresh": 0.5 * np.abs(df_s2_vt["s_hi_t035"].astype(float) - df_s2_vt["s_lo_t065"].astype(float)),
    "y_pred_coral": df_s2_vt["coral_pred_idx"].astype(int),
    "coral_p_c0": df_s2_vt["coral_p_c0"], "coral_p_c1": df_s2_vt["coral_p_c1"],
    "coral_p_c2": df_s2_vt["coral_p_c2"], "coral_p_c3": df_s2_vt["coral_p_c3"], "coral_p_c4": df_s2_vt["coral_p_c4"],
    "coral_logit_0": df_s2_vt["coral_logit_0"], "coral_logit_1": df_s2_vt["coral_logit_1"],
    "coral_logit_2": df_s2_vt["coral_logit_2"], "coral_logit_3": df_s2_vt["coral_logit_3"],
})

df_preds_all = pd.concat([df_s2_std] + all_pred_dfs + ens_pred_dfs, ignore_index=True)
df_preds_all.to_parquet(OUT_DIR / "stage7_preds_all.parquet", index=False)

# Master summary table (all runs + ensembles + ResNet-34 Stage 2 ref)
summary_rows = []
# ResNet-34 V1_SegOnly s42 summary from Stage 2 done.json (read-only)
if s2_v1_done_p.exists():
    v1d = json.loads(s2_v1_done_p.read_text(encoding="utf-8"))
    for sp_name, key in (("valid", "val_metrics"), ("test", "test_metrics_diag")):
        m = dict(v1d[key])
        summary_rows.append({
            "backbone": "resnet34_stage2_ref", "variant": "SegOnly", "seed_tag": "s42", "tta_mode": "4x_hv",
            "split": sp_name, "params_M": 24.43, "best_epoch": v1d["best_epoch"], "runtime_sec": v1d["runtime_sec"],
            "n": m["n"], "QWK": m["QWK"], "ordinal_MAE": m["ordinal_MAE"], "macro_F1": m["macro_F1"],
            "acc": m["acc"], "severity_MAE_pct": m["severity_MAE_pct"], "leaf_Dice": m["leaf_Dice"],
            "lesion_Dice_diseased": m["lesion_Dice_diseased"], "healthy_FP_rate_pct": m["healthy_FP_rate_pct"],
            "NB_only_QWK": np.nan, "NB_only_macro_F1": np.nan,
            "CORAL_QWK": np.nan, "CORAL_macro_F1": np.nan,
        })

# ResNet-34 V2_SegCORAL s42/s102/s202/ensemble_3seed
for stag in ["s42", "s102", "s202", "ensemble_3seed"]:
    sub_r = df_s2_std[df_s2_std["seed_tag"] == stag]
    for sp_name in ("valid", "test"):
        ms = eval_df_split(sub_r[sub_r["split"] == sp_name], use_coral=True)
        summary_rows.append({
            "backbone": "resnet34_stage2_ref", "variant": "SegCORAL", "seed_tag": stag, "tta_mode": "4x_hv",
            "split": sp_name, "params_M": 24.61, "best_epoch": np.nan, "runtime_sec": np.nan, **ms
        })

# New backbones: per-seed (1x & 4x_hv)
for inf in run_infos:
    bb, var, sd = inf["backbone"], inf["variant"], inf["seed"]
    for tta_m, sp_name, k in (("1x", "valid", "valid_1x"), ("1x", "test", "test_1x"),
                              ("4x_hv", "valid", "valid_4x"), ("4x_hv", "test", "test_4x")):
        summary_rows.append({
            "backbone": bb, "variant": var, "seed_tag": f"s{sd}", "tta_mode": tta_m,
            "split": sp_name, "params_M": round(inf["params_total"] / 1e6, 2),
            "best_epoch": inf["best_epoch"], "runtime_sec": inf["runtime_sec"], **inf[k]
        })

# New backbones: 3-seed pixel-level ensembles
for er in ens_rows:
    bb = er["backbone"]
    pm = round(arch_info[bb]["params_total_coral"] / 1e6, 2) if er["variant"] == "SegCORAL" else np.nan
    summary_rows.append({**er, "params_M": pm, "best_epoch": np.nan, "runtime_sec": np.nan})

df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(OUT_DIR / "stage7_all_runs_summary.csv", index=False)

# Focused 4x_hv ensemble / headline table
df_ens_4x = df_sum[(df_sum["tta_mode"] == "4x_hv") & (
    (df_sum["seed_tag"] == "ensemble_3seed") | ((df_sum["backbone"] == "resnet34_stage2_ref") & (df_sum["variant"] == "SegOnly")) |
    ((~INCLUDE_3SEED_SEGONLY) & (df_sum["variant"] == "SegOnly") & (df_sum["seed_tag"] == "s42"))
)].copy().sort_values(["split", "backbone", "variant"]).reset_index(drop=True)
df_ens_4x.to_csv(OUT_DIR / "stage7_ensemble_comparison.csv", index=False)

# Paired bootstrap CIs (B=2000) & Wilcoxon tests
def paired_compare(df_a, df_b, label_a, label_b, split_name, col_a="y_pred_seg", col_b="y_pred_seg", B=BOOTSTRAP_B, seed=GLOBAL_SEED):
    a = df_a[df_a["split"] == split_name].sort_values("image_id").reset_index(drop=True)
    b = df_b[df_b["split"] == split_name].sort_values("image_id").reset_index(drop=True)
    assert len(a) == len(b) and (a["image_id"].values == b["image_id"].values).all(), f"Pairing mismatch: {label_a} vs {label_b}"
    yt = a["y_true"].values
    st = a["s_gt"].values
    yp_a, yp_b = a[col_a].values, b[col_b].values
    sp_a, sp_b = a["s_pred"].values, b["s_pred"].values
    dis_m = (a["gt_lesion_area"].values > 0)
    dd_a, dd_b = a["lesion_dice_empty1"].values, b["lesion_dice_empty1"].values

    rng = np.random.default_rng(seed)
    n = len(yt)
    dqwk, df1, dmae, dord, ddis = [], [], [], [], []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        dqwk.append(compute_qwk(yt[idx], yp_a[idx]) - compute_qwk(yt[idx], yp_b[idx]))
        df1.append(f1_score(yt[idx], yp_a[idx], average="macro", labels=list(range(N_CLASSES)), zero_division=0) -
                   f1_score(yt[idx], yp_b[idx], average="macro", labels=list(range(N_CLASSES)), zero_division=0))
        dmae.append(float(np.mean(np.abs(sp_a[idx] - st[idx]) - np.abs(sp_b[idx] - st[idx]))))
        dord.append(float(np.mean(np.abs(yp_a[idx] - yt[idx]) - np.abs(yp_b[idx] - yt[idx]))))
        dm = dis_m[idx]
        if dm.any():
            ddis.append(float(np.mean(dd_a[idx][dm] - dd_b[idx][dm])))
    return {
        "split": split_name, "comp_A": label_a, "comp_B": label_b, "n": n,
        "dQWK": round(compute_qwk(yt, yp_a) - compute_qwk(yt, yp_b), 5),
        "dQWK_CI95": [round(float(np.quantile(dqwk, 0.025)), 5), round(float(np.quantile(dqwk, 0.975)), 5)],
        "dF1": round(float(f1_score(yt, yp_a, average="macro", labels=list(range(N_CLASSES)), zero_division=0) -
                           f1_score(yt, yp_b, average="macro", labels=list(range(N_CLASSES)), zero_division=0)), 5),
        "dF1_CI95": [round(float(np.quantile(df1, 0.025)), 5), round(float(np.quantile(df1, 0.975)), 5)],
        "dSevMAE_pp": round(float(np.mean(np.abs(sp_a - st) - np.abs(sp_b - st))), 5),
        "dSevMAE_CI95": [round(float(np.quantile(dmae, 0.025)), 5), round(float(np.quantile(dmae, 0.975)), 5)],
        "wilcoxon_p_SevAE": safe_wilcoxon(np.abs(sp_a - st) - np.abs(sp_b - st)),
        "dDisDice": round(float(np.mean(dd_a[dis_m] - dd_b[dis_m])), 5),
        "dDisDice_CI95": [round(float(np.quantile(ddis, 0.025)), 5), round(float(np.quantile(ddis, 0.975)), 5)],
        "wilcoxon_p_DisDice": safe_wilcoxon(dd_a[dis_m] - dd_b[dis_m]),
        "dOrdMAE": round(float(np.mean(np.abs(yp_a - yt) - np.abs(yp_b - yt))), 5),
        "wilcoxon_p_OrdAE": safe_wilcoxon(np.abs(yp_a - yt) - np.abs(yp_b - yt)),
    }

def slice_preds(bb, var, stag, tta="4x_hv"):
    return df_preds_all[(df_preds_all["backbone"]==bb) & (df_preds_all["variant"]==var) &
                        (df_preds_all["seed_tag"]==stag) & (df_preds_all["tta_mode"]==tta)]

paired_rows = []
r34_ens = slice_preds("resnet34_stage2_ref", "SegCORAL", "ensemble_3seed")
for sp_name in ("valid", "test"):
    # ResNet-34 seg_head vs direct CORAL head
    paired_rows.append(paired_compare(r34_ens, r34_ens, "ResNet34_SegCORAL(seg)", "ResNet34_SegCORAL(coral)", sp_name, "y_pred_seg", "y_pred_coral"))
    for bb in BACKBONE_SPECS:
        sc_tag = "ensemble_3seed"
        so_tag = "ensemble_3seed" if INCLUDE_3SEED_SEGONLY else "s42"
        df_sc  = slice_preds(bb, "SegCORAL", sc_tag)
        df_so  = slice_preds(bb, "SegOnly",  so_tag)
        df_sc42 = slice_preds(bb, "SegCORAL", "s42")
        df_so42 = slice_preds(bb, "SegOnly",  "s42")
        # 1) Within-backbone: SegCORAL vs SegOnly (both s42 & ensemble)
        paired_rows.append(paired_compare(df_sc42, df_so42, f"{bb}_SegCORAL_s42", f"{bb}_SegOnly_s42", sp_name))
        if INCLUDE_3SEED_SEGONLY:
            paired_rows.append(paired_compare(df_sc, df_so, f"{bb}_SegCORAL_ens3", f"{bb}_SegOnly_ens3", sp_name))
        # 2) Within-backbone: seg_head vs direct CORAL head
        paired_rows.append(paired_compare(df_sc, df_sc, f"{bb}_SegCORAL(seg)", f"{bb}_SegCORAL(coral)", sp_name, "y_pred_seg", "y_pred_coral"))
        # 3) Cross-backbone: vs Stage 2 ResNet-34 V2_SegCORAL 3-seed ensemble
        paired_rows.append(paired_compare(df_sc, r34_ens, f"{bb}_SegCORAL_ens3", "ResNet34_SegCORAL_ens3", sp_name))

df_paired = pd.DataFrame(paired_rows)
df_paired.to_csv(OUT_DIR / "stage7_paired_comparisons.csv", index=False)

# Print headline tables
print("\n  >> Stage 7 Headline Comparison (4x TTA, Locked Test n=106):")
cols_show = ["backbone", "variant", "seed_tag", "params_M", "QWK", "ordinal_MAE", "macro_F1", "acc",
             "severity_MAE_pct", "lesion_Dice_diseased", "leaf_Dice", "healthy_FP_rate_pct", "CORAL_QWK", "CORAL_macro_F1"]
print(df_ens_4x[df_ens_4x["split"]=="test"][cols_show].round(4).to_string(index=False))

print("\n  >> Stage 7 Headline Comparison (4x TTA, Valid n=107):")
print(df_ens_4x[df_ens_4x["split"]=="valid"][cols_show].round(4).to_string(index=False))

print("\n  >> Paired Bootstrap Comparisons (Locked Test n=106, A - B):")
print(df_paired[df_paired["split"]=="test"][[
    "comp_A", "comp_B", "dQWK", "dQWK_CI95", "dF1", "dSevMAE_pp", "wilcoxon_p_SevAE", "dDisDice", "wilcoxon_p_DisDice"
]].to_string(index=False))

# 9) Publication-Ready Figures (300 DPI)
print("\n[5/5] GENERATING PUBLICATION-READY FIGURES & STAGE 7 MANIFEST")
plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})

# Fig 7.1 — Training curves (seed 42 SegOnly vs SegCORAL across both new backbones)
fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6), sharex=True)
bb_list = list(BACKBONE_SPECS.keys())
for col_i, bb in enumerate(bb_list):
    disp = BACKBONE_SPECS[bb]["display_name"]
    h_so = pd.read_csv(MODELS_DIR / f"{bb}_SegOnly_s42" / "history.csv")
    h_sc = pd.read_csv(MODELS_DIR / f"{bb}_SegCORAL_s42" / "history.csv")
    axes[0, col_i].plot(h_so["epoch"], h_so["val_QWK"], "--", color="#7a7a7a", lw=1.7, label="SegOnly (s42)")
    axes[0, col_i].plot(h_sc["epoch"], h_sc["val_QWK"], "-",  color="#2b5c8f", lw=2.0, label="SegCORAL (s42)")
    axes[0, col_i].set_title(f"{disp}: Val QWK", fontweight="bold")
    axes[0, col_i].set_ylim(0.75, 1.005); axes[0, col_i].grid(alpha=0.22); axes[0, col_i].legend(frameon=False)

    axes[1, col_i].plot(h_so["epoch"], h_so["val_sev_MAE_pp"], "--", color="#7a7a7a", lw=1.7, label="SegOnly (s42)")
    axes[1, col_i].plot(h_sc["epoch"], h_sc["val_sev_MAE_pp"], "-",  color="#c73e3a", lw=2.0, label="SegCORAL (s42)")
    axes[1, col_i].set_title(f"{disp}: Val Severity MAE (pp)", fontweight="bold")
    axes[1, col_i].set_xlabel("Epoch"); axes[1, col_i].set_ylim(0, max(3.0, h_sc["val_sev_MAE_pp"].quantile(0.95) * 1.4))
    axes[1, col_i].grid(alpha=0.22); axes[1, col_i].legend(frameon=False)
fig.suptitle(f"Stage 7: Cross-Architecture Training Dynamics (Valid n=107, [{IMG_VER}])", y=1.01, fontsize=11.5, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig7_1_backbone_training_curves.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 7.2 — Money Plot: Does SegCORAL (seg_head) beat SegOnly & Direct CORAL Head across ALL 3 families?
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
order_bbs = ["mobilenetv3_large_100", "resnet34_stage2_ref", "convnext_tiny"]
bb_labels = ["MobileNetV3-Large\n(~4.5M)", "ResNet-34 Ref\n(24.6M)", "ConvNeXt-Tiny\n(≈30M+)"]
x = np.arange(len(order_bbs))
w = 0.25

def get_ens_val(bb, var, metric, split="test"):
    sub = df_ens_4x[(df_ens_4x["backbone"]==bb) & (df_ens_4x["variant"]==var) & (df_ens_4x["split"]==split)]
    return float(sub[metric].iloc[0]) if len(sub) > 0 else np.nan

for ax, (m_seg, m_cor, title, ylim) in zip(axes, [
    ("QWK", "CORAL_QWK", "QWK (higher = better)", (0.80, 1.01)),
    ("macro_F1", "CORAL_macro_F1", "Macro-F1 (higher = better)", (0.30, 1.03)),
    ("severity_MAE_pct", None, "Severity MAE pp (lower = better)", None),
]):
    v_so = [get_ens_val(b, "SegOnly",  m_seg) for b in order_bbs]
    v_sc = [get_ens_val(b, "SegCORAL", m_seg) for b in order_bbs]
    if m_cor is not None:
        v_ch = [get_ens_val(b, "SegCORAL", m_cor) for b in order_bbs]
        b1 = ax.bar(x - w, v_so, w, color="#8c96a0", label="SegOnly (seg_head)")
        b2 = ax.bar(x,     v_sc, w, color="#2b5c8f", label="SegCORAL (seg_head)")
        b3 = ax.bar(x + w, v_ch, w, color="#c73e3a", label="SegCORAL (CORAL head)")
        for bars in (b1, b2, b3):
            for bar in bars:
                hv = bar.get_height()
                if np.isfinite(hv):
                    ax.text(bar.get_x() + bar.get_width()/2, hv + 0.006, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.0)
    else:
        b1 = ax.bar(x - 0.16, v_so, 0.30, color="#8c96a0", label="SegOnly (seg_head)")
        b2 = ax.bar(x + 0.16, v_sc, 0.30, color="#2b5c8f", label="SegCORAL (seg_head)")
        for bars in (b1, b2):
            for bar in bars:
                hv = bar.get_height()
                if np.isfinite(hv):
                    ax.text(bar.get_x() + bar.get_width()/2, hv + 0.015, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(bb_labels, fontsize=8.4)
    ax.set_title(title, fontweight="bold"); ax.grid(axis="y", alpha=0.22)
    if ylim: ax.set_ylim(*ylim)
axes[0].legend(fontsize=7.7, frameon=False, loc="lower right")
fig.suptitle(f"Cross-Architecture Generalization (Locked Test n=106, 4x TTA) — [{IMG_VER}]", y=1.03, fontsize=11.4, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig7_2_generalization_ablation_bars.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 7.3 — Accuracy vs Parameter Count Pareto Frontier (Locked Test, 3-seed SegCORAL & SegOnly)
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
colors_bb = {"mobilenetv3_large_100": "#3b9a7c", "resnet34_stage2_ref": "#2b5c8f", "convnext_tiny": "#7c4d9f"}
for _, r in df_ens_4x[df_ens_4x["split"]=="test"].iterrows():
    bb = r["backbone"]
    col = colors_bb.get(bb, "#333333")
    mk  = "o" if r["variant"]=="SegCORAL" else "s"
    sz  = 115 if r["seed_tag"]=="ensemble_3seed" else 75
    pm  = r["params_M"]
    if not np.isfinite(pm):
        continue
    axes[0].scatter(pm, r["QWK"], s=sz, c=col, marker=mk, edgecolors="white", lw=0.8)
    axes[0].annotate(f"{bb.split('_')[0]}\n{r['variant']}", (pm, r["QWK"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=6.9)
    axes[1].scatter(pm, r["severity_MAE_pct"], s=sz, c=col, marker=mk, edgecolors="white", lw=0.8)
    axes[1].annotate(f"{bb.split('_')[0]}\n{r['variant']}", (pm, r["severity_MAE_pct"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=6.9)
axes[0].set_xlabel("Model Parameters (Millions)"); axes[0].set_ylabel("Locked Test QWK"); axes[0].set_title("QWK vs Model Size", fontweight="bold"); axes[0].grid(alpha=0.22)
axes[1].set_xlabel("Model Parameters (Millions)"); axes[1].set_ylabel("Locked Test Severity MAE (pp)"); axes[1].set_title("Severity MAE vs Model Size", fontweight="bold"); axes[1].grid(alpha=0.22)
fig.suptitle("Stage 7: Accuracy vs Parameter Footprint (4x TTA, circle=SegCORAL, square=SegOnly)", y=1.03, fontsize=11.0, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig7_3_accuracy_vs_params_pareto.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Save master Stage 7 manifest with SHA-256 of every output artifact (excluding raw .pt weights)
non_pt_artifacts = sorted([p for p in OUT_DIR.rglob("*") if p.is_file() and p.suffix not in (".pt", ".pth")])
ckpt_inventory = [
    {"rel_path": str(p.relative_to(OUT_DIR)), "bytes": int(p.stat().st_size)}
    for p in sorted(MODELS_DIR.rglob("best.pt"))
]
stage7_summary = {
    "stage": "07_backbone_ablation", "image_version": IMG_VER, "dataset_sha256": ds_sha,
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "runtime_sec": round(time.time() - t_stage_start, 2),
    "device": str(DEVICE), "gpu_name": gpu_name,
    "include_3seed_segonly": INCLUDE_3SEED_SEGONLY, "seeds": SEEDS,
    "arch_info": arch_info,
    "n_runs_completed": len(run_infos),
    "n_checkpoints_saved": len(ckpt_inventory),
    "checkpoint_inventory": ckpt_inventory,
    "ensemble_test_headline": df_ens_4x[df_ens_4x["split"]=="test"][cols_show].to_dict(orient="records"),
    "artifact_sha256": {str(p.relative_to(OUT_DIR)): sha256_file(p) for p in non_pt_artifacts},
}
(OUT_DIR / "stage7_summary.json").write_text(json.dumps(stage7_summary, indent=2), encoding="utf-8")

print("\n" + "=" * 90)
print(f"STAGE 7 COMPLETE in {(time.time() - t_stage_start)/60:.2f} min | {len(ckpt_inventory)} ckpts + {len(non_pt_artifacts)} artifacts saved to:")
print(f"  {OUT_DIR}")
print("  Read-only dirs (frozen_sensor/, data_registry/, 01_..06_) were NOT modified.")
print("=" * 90)

"""
# **`Stage 8 — Monthly/Seasonal Fusion Priors & Cost-Sensitive Decision Utility (08_monthly_fusion_utility/)`**
"""

# ==============================================================================
# STAGE 8 — MONTHLY/SEASONAL FUSION PRIORS & COST-SENSITIVE DECISION UTILITY
# Notebook: 02_plb_phase2_extensions_stages6_9_v1.ipynb
# Outputs : /content/drive/MyDrive/2nd Phase PLB Workspace/runs/{active_image_version}/08_monthly_fusion_utility/
# Rules   : Single-cell copy-safe | Auto-mounts Drive | Version-agnostic |
#           Zero mutation to frozen_sensor/, data_registry/, or Stages 01–07 |
#           Pure NumPy/SciPy (fast on CPU or T4 GPU) | Strict unlinked-cohort honesty
# ==============================================================================
import json
import time
import hashlib
import warnings
from pathlib import Path
from datetime import datetime, timezone

import yaml
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------ USER SWITCHES ---------------------------------
MC_DRAWS_PER_MONTH = 40      # Real weather draws per (month, condition) for Apr-Sep MC
MC_DRAWS_OVERALL   = 50      # Real weather draws per condition for overall DCA / Cost eval
BOOTSTRAP_B        = 2000    # Paired bootstrap replicates for 95% CIs
GLOBAL_SEED        = 42
LAMBDAS            = [1, 2, 3, 5, 10, 15, 20]   # Illustrative C_FN / C_FP scenario sweep
GAMMA_SWEEP        = [0.5, 1.0, 1.5, 2.5]
PRIOR_SMOOTH_ALPHA = 1.0     # Mild Dirichlet smoothing (counts) for monthly risk priors
# ------------------------------------------------------------------------------

t_stage_start = time.time()
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4plus"]
P_M4_COLS   = [f"p_m4_{c}" for c in CLASS_NAMES]
RISK_NAMES  = ["R0_Low", "R1_Mod", "R2_High"]
MONTH_ABBR  = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
APR_SEP     = [4, 5, 6, 7, 8, 9]
N_CLASSES, N_RISK = 5, 3

# 1) Auto-mount Drive & load central pipeline_config.yaml
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH}"
with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER    = str(CFG["active_image_version"])
FROZEN_DIR = Path(CFG["paths"]["frozen_sensor_dir"])
RUN_DIR    = Path(CFG["paths"]["runs_root"]) / IMG_VER
OUT_DIR    = RUN_DIR / "08_monthly_fusion_utility"
FIG_DIR    = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print(f"STAGE 8 — MONTHLY/SEASONAL FUSION PRIORS & DECISION UTILITY | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"active_image_version : {IMG_VER}")
print(f"Output dir (Drive)   : {OUT_DIR}")
print("=" * 90)

# 2) Utility helpers
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def parse_risk_cls(series):
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(int).values
        assert set(np.unique(vals)).issubset({0, 1, 2}), f"Unexpected y_cls values: {np.unique(vals)}"
        return vals
    mapping = {
        "0":0,"low":0,"r0_low":0,"r0":0,
        "1":1,"mod":1,"moderate":1,"r1_mod":1,"r1":1,
        "2":2,"high":2,"r2_high":2,"r2":2,
    }
    s_low = series.astype(str).str.strip().str.lower()
    out = s_low.map(mapping)
    assert out.notna().all(), f"Unmapped y_cls labels: {s_low[out.isna()].unique()[:10]}"
    return out.astype(int).values

def solve_ipf(p_row, p_col, kernel, max_iter=3000, tol=1e-13):
    """Exact Iterative Proportional Fitting (Sinkhorn-Knopp) with direct marginal check."""
    K = np.maximum(np.asarray(kernel, dtype=np.float64), 1e-300)
    r = np.maximum(np.asarray(p_row, dtype=np.float64), 1e-15); r /= r.sum()
    c = np.maximum(np.asarray(p_col, dtype=np.float64), 1e-15); c /= c.sum()
    P = K.copy()
    for _ in range(max_iter):
        P *= (r[:, None] / np.maximum(P.sum(axis=1, keepdims=True), 1e-300))
        P *= (c[None, :] / np.maximum(P.sum(axis=0, keepdims=True), 1e-300))
        if max(np.max(np.abs(P.sum(axis=1) - r)), np.max(np.abs(P.sum(axis=0) - c))) < tol:
            break
    return P / P.sum()

def make_coupling(p_r_marg, p_c_marg, base_log_kernel, gamma_scale=1.0):
    """Returns P_joint_RC (3,5), C_given_R (3,5), and P_R_given_C (5,3)."""
    K = np.exp(gamma_scale * base_log_kernel)
    Pj = solve_ipf(p_r_marg, p_c_marg, K)
    C_given_R = Pj / np.maximum(Pj.sum(axis=1, keepdims=True), 1e-15)
    R_given_C = (Pj / np.maximum(Pj.sum(axis=0, keepdims=True), 1e-15)).T
    return Pj, C_given_R, R_given_C

def fuse_ipf_batch(p_vis, p_env, p_denom_r, P_R_given_C):
    pv = np.asarray(p_vis, dtype=np.float64)
    pw = np.asarray(p_env, dtype=np.float64)
    if pw.ndim == 1:
        pw = np.broadcast_to(pw[None, :], (pv.shape[0], N_RISK))
    pd_r = np.asarray(p_denom_r, dtype=np.float64)
    ratio = pw / np.maximum(pd_r[None, :], 1e-15)
    lik   = ratio @ P_R_given_C.T
    unnorm = pv * lik
    Z = unnorm.sum(axis=1, keepdims=True)
    return np.where(Z > 0, unnorm / Z, pv)

def make_b0_hard(y_pred_seg, eps=1e-6):
    H = np.full((len(y_pred_seg), N_CLASSES), eps / (N_CLASSES - 1), dtype=np.float64)
    H[np.arange(len(y_pred_seg)), y_pred_seg] = 1.0 - eps
    return H

def nll_vec(P, y):
    Pc = np.clip(P, 1e-12, 1.0)
    Pc /= Pc.sum(axis=1, keepdims=True)
    return -np.log(Pc[np.arange(len(y)), y])

def rps_vec(P, y):
    Pc = np.clip(P, 1e-12, 1.0)
    Pc /= Pc.sum(axis=1, keepdims=True)
    cp = np.cumsum(Pc, axis=1)[:, :-1]
    cy = np.cumsum(np.eye(N_CLASSES)[y], axis=1)[:, :-1]
    return np.mean((cp - cy) ** 2, axis=1)

def entropy_vec(P):
    Pc = np.clip(P, 1e-12, 1.0)
    Pc /= Pc.sum(axis=1, keepdims=True)
    return -np.sum(Pc * np.log(Pc), axis=1)

def compute_qwk(yt, yp):
    if np.array_equal(yt, yp):
        return 1.0
    q = cohen_kappa_score(yt, yp, weights="quadratic", labels=list(range(N_CLASSES)))
    return float(q) if np.isfinite(q) else 0.0

def paired_boot_ci(diff_arr, B=BOOTSTRAP_B, seed=GLOBAL_SEED):
    d = np.asarray(diff_arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

def build_3tier_cost_matrix(lam, severe_mult=1.0):
    """
    Illustrative 3-tier operational loss matrix L[action, true_class]:
      Actions: A0 = Monitor / No Spray | A1 = Scout / Preventive | A2 = Urgent Curative / Spray
      Target : C0 -> A0 | C1 -> A1 | C2/C3/C4+ -> A2
      Over-treatment cost = 1.0 per tier step above target.
      Under-treatment cost scales with illustrative C_FN/C_FP ratio `lam`.
    """
    L = np.zeros((3, N_CLASSES), dtype=np.float64)
    L[1, 0] = 1.0
    L[2, 0] = 2.0
    L[2, 1] = 1.0
    L[0, 1] = 0.50 * lam
    L[0, 2] = 1.50 * lam * severe_mult
    L[1, 2] = 0.75 * lam * severe_mult
    L[0, 3] = 2.50 * lam * severe_mult
    L[1, 3] = 1.25 * lam * severe_mult
    L[0, 4] = 2.50 * lam * severe_mult
    L[1, 4] = 1.25 * lam * severe_mult
    return L

def bayes_opt_cost_vec(P, y_true, L_mat):
    exp_loss = P @ L_mat.T
    actions = np.argmin(exp_loss, axis=1)
    realized = L_mat[actions, y_true]
    return actions, realized

def binary_dca_row(p_event, y_bin, thresh):
    pred = (p_event >= thresh)
    tp = np.sum(pred & (y_bin == 1))
    fp = np.sum(pred & (y_bin == 0))
    fn = np.sum((~pred) & (y_bin == 1))
    n  = len(y_bin)
    odds = thresh / (1.0 - thresh)
    nb = (tp / n) - (fp / n) * odds
    return float(nb), float(tp / n), float(fp / n), float(fn / n)

# 3) Load sealed read-only contracts & inspect sensor schema
print("\n[1/6] LOADING SEALED READ-ONLY CONTRACTS & INSPECTING SENSOR SCHEMA")
PATHS = {
    "sensor_ready": FROZEN_DIR / "sensor_fusion_ready.parquet",
    "cal_params":   RUN_DIR / "03_calibration" / "calibration_params.json",
    "fusion_sum":   RUN_DIR / "04_fusion" / "fusion_summary.json",
    "s6_preds":     RUN_DIR / "06_robustness_stress" / "stage6_corrupted_predictions.parquet",
}
for k, p in PATHS.items():
    assert p.exists(), f"Missing required sealed file [{k}]: {p}"

cal_params = json.loads(PATHS["cal_params"].read_text(encoding="utf-8"))
fusion_sum = json.loads(PATHS["fusion_sum"].read_text(encoding="utf-8"))
df_sensor  = pd.read_parquet(PATHS["sensor_ready"]).copy()
df_s6      = pd.read_parquet(PATHS["s6_preds"]).copy()

ds_sha = str(cal_params["dataset_sha256"])
assert fusion_sum["dataset_sha256"] == ds_sha, "dataset_sha256 mismatch S3 vs S4!"
print(f"  dataset_sha256 : {ds_sha[:16]}... | sensor rows={len(df_sensor):,} | s6 rows={len(df_s6):,}")
print(f"  spatial_split  : {df_sensor['spatial_split'].value_counts(dropna=False).to_dict()}")

def extract_month_col(df):
    for c in df.columns:
        cl = c.lower()
        if cl in ("month", "_month", "mon", "cal_month", "month_num"):
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().mean() > 0.99 and set(s.dropna().astype(int).unique()).issubset(set(range(1, 13))):
                return s.astype(int).values, f"column:{c}"
    for c in df.columns:
        cl = c.lower()
        if any(tok in cl for tok in ("date", "time", "timestamp", "ts_", "window_end", "window_start", "dt")):
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                return pd.to_datetime(df[c]).dt.month.values, f"datetime:{c}"
            try:
                parsed = pd.to_datetime(df[c], errors="coerce")
                if parsed.notna().mean() > 0.95:
                    return parsed.dt.month.values, f"parsed_datetime:{c}"
            except Exception:
                pass
    return None, None

def detect_station_col(df):
    for c in df.columns:
        if any(tok in c.lower() for tok in ("station", "site_id", "sensor_id", "stn")):
            return c
    return None

months_arr, month_src = extract_month_col(df_sensor)
assert months_arr is not None, f"Could not detect month/date column: {list(df_sensor.columns)}"
station_col = detect_station_col(df_sensor)

df_sensor["_month"] = months_arr.astype(int)
df_sensor["_R"]     = parse_risk_cls(df_sensor["y_cls"])
W_raw = df_sensor[["ens_p_low", "ens_p_mod", "ens_p_high"]].astype(float).values
W_raw = np.clip(W_raw, 1e-12, 1.0)
W_raw /= W_raw.sum(axis=1, keepdims=True)
df_sensor[["_p0", "_p1", "_p2"]] = W_raw
print(f"  Month source   : {month_src} | unique months={sorted(df_sensor['_month'].unique().tolist())}")
print(f"  Station col    : {station_col} ({df_sensor[station_col].nunique() if station_col else 'N/A'} unique)")

# Reconstruct & verify Stage 4 coupling kernel (accounts for ~1e-6 JSON serialization rounding)
gamma_def  = float(fusion_sum["coupling_default_gamma"])
p_clim_ref = np.asarray(fusion_sum["sensor_schema"]["p_clim_R"], dtype=np.float64)
p_clim_ref /= p_clim_ref.sum()
C_given_R_ref = np.asarray(fusion_sum["coupling_matrix_default"], dtype=np.float64)
C_given_R_ref /= C_given_R_ref.sum(axis=1, keepdims=True)
P_joint_ref = p_clim_ref[:, None] * C_given_R_ref
p_img_prior = np.asarray(cal_params["p_img_train_prior"], dtype=np.float64)
p_img_prior /= p_img_prior.sum()

logP = np.log(np.maximum(P_joint_ref, 1e-300))
logK_exact = logP - logP.mean(axis=1, keepdims=True) - logP.mean(axis=0, keepdims=True) + logP.mean()
base_logK_unit = logK_exact / gamma_def

u_cand = np.array([-1.0, 0.0, 1.0])
v_cand = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
logK_bilin = np.outer(u_cand, v_cand)
_, C_bilin, _ = make_coupling(p_clim_ref, p_img_prior, logK_bilin, gamma_scale=gamma_def)
_, C_exact, _ = make_coupling(p_clim_ref, p_img_prior, base_logK_unit, gamma_scale=gamma_def)

# Verify Sinkhorn solver self-consistency directly against serialized matrix's own column marginal
p_img_from_s4 = P_joint_ref.sum(axis=0)
_, C_self, _ = make_coupling(p_clim_ref, p_img_from_s4, base_logK_unit, gamma_scale=gamma_def)

err_exact = float(np.max(np.abs(C_exact - C_given_R_ref)))
err_bilin = float(np.max(np.abs(C_bilin - C_given_R_ref)))
err_self  = float(np.max(np.abs(C_self  - C_given_R_ref)))
print(f"  Stage 4 IPF parity : gamma={gamma_def} | bilin[-1..1] max|dP|={err_bilin:.2e} | "
      f"log-kernel vs P_img max|dP|={err_exact:.2e} | self-marginal err={err_self:.2e}")
assert err_self < 1e-10, f"IPF solver self-consistency failed: {err_self}"
assert min(err_exact, err_bilin) < 1e-4, f"IPF matrix mismatch exceeds JSON rounding tolerance: exact={err_exact}, bilin={err_bilin}"

if err_bilin <= err_exact + 1e-6:
    KERNEL_SOURCE = "bilinear_ordinal_u[-1,0,1]_v[-1,-0.5,0,0.5,1]"
    base_logK_use = logK_bilin
else:
    KERNEL_SOURCE = "double_centered_log_kernel_from_stage4"
    base_logK_use = base_logK_unit
print(f"  Active IPF kernel  : {KERNEL_SOURCE}")

# Verify which non-test split produces Stage 4's p_clim_R
sp_vals = sorted(df_sensor["spatial_split"].astype(str).unique().tolist())
for label, mask in [
    ("train_only", df_sensor["spatial_split"] == "train"),
    ("non_test",   df_sensor["spatial_split"] != "test"),
    ("all_rows",   np.ones(len(df_sensor), dtype=bool)),
]:
    if mask.sum() == 0:
        continue
    counts = np.bincount(df_sensor.loc[mask, "_R"].values, minlength=N_RISK).astype(float)
    pm = counts / counts.sum()
    pmean = df_sensor.loc[mask, ["_p0", "_p1", "_p2"]].values.mean(axis=0)
    print(f"    split={label:10s} (n={mask.sum():5d}): y_cls={np.round(pm,4).tolist()} (diff={np.max(np.abs(pm-p_clim_ref)):.4f}) | "
          f"mean_p={np.round(pmean,4).tolist()} (diff={np.max(np.abs(pmean-p_clim_ref)):.4f})")

# Fit priors strictly on NON-TEST sensor rows (zero test leakage!)
fit_mask = (df_sensor["spatial_split"] != "test").values
df_fit   = df_sensor[fit_mask].copy()
df_tst_s = df_sensor[df_sensor["spatial_split"] == "test"].copy()
print(f"  Leak-free split    : fit(non-test) n={len(df_fit):,} | test n={len(df_tst_s):,} | splits={sp_vals}")

def prior_from_df(sub_df, alpha=0.0):
    cnt = np.bincount(sub_df["_R"].values, minlength=N_RISK).astype(np.float64)
    return (cnt + alpha) / (cnt.sum() + alpha * N_RISK)

p_static_fit = prior_from_df(df_fit, alpha=0.0)
p_aprsep_fit = prior_from_df(df_fit[df_fit["_is_apr_sep"].astype(bool)], alpha=0.0)
p_monthly_fit = {}
p_monthly_mean_prob_fit = {}
monthly_rows = []

for m in range(1, 13):
    sf = df_fit[df_fit["_month"] == m]
    st = df_tst_s[df_tst_s["_month"] == m]
    if len(sf) == 0 and len(st) == 0:
        continue
    cnt_f = np.bincount(sf["_R"].values, minlength=N_RISK)
    cnt_t = np.bincount(st["_R"].values, minlength=N_RISK)
    pm_f = prior_from_df(sf, alpha=PRIOR_SMOOTH_ALPHA)
    mean_pf = sf[["_p0","_p1","_p2"]].values.mean(axis=0) if len(sf) > 0 else np.full(N_RISK, np.nan)
    mean_pt = st[["_p0","_p1","_p2"]].values.mean(axis=0) if len(st) > 0 else np.full(N_RISK, np.nan)
    p_monthly_fit[m] = pm_f
    p_monthly_mean_prob_fit[m] = mean_pf

    ratio_static  = mean_pt / np.maximum(p_clim_ref, 1e-12)
    ratio_aprsep  = mean_pt / np.maximum(p_aprsep_fit, 1e-12)
    ratio_monthly = mean_pt / np.maximum(pm_f, 1e-12)

    monthly_rows.append({
        "month": m, "month_name": MONTH_ABBR[m], "is_apr_sep": bool(m in APR_SEP),
        "n_fit": int(len(sf)), "n_test": int(len(st)),
        "n_test_stations": int(st[station_col].nunique()) if (station_col and len(st)>0) else np.nan,
        "fit_R0": round(pm_f[0], 4), "fit_R1": round(pm_f[1], 4), "fit_R2": round(pm_f[2], 4),
        "fit_cnt_R0": int(cnt_f[0]), "fit_cnt_R1": int(cnt_f[1]), "fit_cnt_R2": int(cnt_f[2]),
        "test_cnt_R0": int(cnt_t[0]), "test_cnt_R1": int(cnt_t[1]), "test_cnt_R2": int(cnt_t[2]),
        "test_mean_pR0": round(mean_pt[0], 4), "test_mean_pR1": round(mean_pt[1], 4), "test_mean_pR2": round(mean_pt[2], 4),
        "ratio_R2_static": round(ratio_static[2], 3),
        "ratio_R2_aprsep": round(ratio_aprsep[2], 3),
        "ratio_R2_monthly": round(ratio_monthly[2], 3),
        "ratio_R0_static": round(ratio_static[0], 3),
        "ratio_R0_monthly": round(ratio_monthly[0], 3),
        "log_ratio_L1_static": round(float(np.mean(np.abs(np.log(np.clip(ratio_static, 1e-6, 1e6))))), 4),
        "log_ratio_L1_aprsep": round(float(np.mean(np.abs(np.log(np.clip(ratio_aprsep, 1e-6, 1e6))))), 4),
        "log_ratio_L1_monthly": round(float(np.mean(np.abs(np.log(np.clip(ratio_monthly, 1e-6, 1e6))))), 4),
    })

df_mclim = pd.DataFrame(monthly_rows)
df_mclim.to_csv(OUT_DIR / "monthly_risk_climatology.csv", index=False)

print("\n[2/6] MONTHLY RISK CLIMATOLOGY & BASE-RATE RATIO AUDIT (NON-TEST FIT -> TEST AUDIT)")
print(df_mclim[["month_name","is_apr_sep","n_fit","n_test","test_mean_pR0","test_mean_pR1","test_mean_pR2",
                "ratio_R2_static","ratio_R2_aprsep","ratio_R2_monthly","log_ratio_L1_static","log_ratio_L1_monthly"]].to_string(index=False))

# 4) Part A — Static vs Seasonal vs Monthly Fusion Comparison (Apr-Sep, Clean + L2 + L3)
print("\n[3/6] PART A: STATIC vs APR-SEP vs MONTHLY DENOMINATORS (Locked Test Images, n=106)")
df_s6_tst = df_s6[df_s6["split"] == "test"].copy()
df_clean  = df_s6_tst[df_s6_tst["condition"] == "clean"].sort_values("image_id").reset_index(drop=True)
y_tst     = df_clean["y_true"].values
c0_mask   = (y_tst == 0)

CONDS_L2 = sorted(df_s6_tst[df_s6_tst["level"] == 2]["condition"].unique().tolist())
CONDS_L3 = sorted(df_s6_tst[df_s6_tst["level"] == 3]["condition"].unique().tolist())
COHORT_SPECS = [
    ("Clean", ["clean"]),
    ("L2_Mod_All6", CONDS_L2),
    ("L3_Sev_All6", CONDS_L3),
]
cond_cache = {}
for cname in ["clean"] + CONDS_L2 + CONDS_L3:
    sub = df_s6_tst[df_s6_tst["condition"] == cname].sort_values("image_id").reset_index(drop=True)
    assert (sub["image_id"].values == df_clean["image_id"].values).all()
    cond_cache[cname] = (sub[P_M4_COLS].values, sub["y_pred_seg"].values.astype(int), sub["sigma_pred"].values)

_, _, R_given_C_static = make_coupling(p_clim_ref,   p_img_prior, base_logK_use, gamma_scale=gamma_def)
_, _, R_given_C_aprsep = make_coupling(p_aprsep_fit, p_img_prior, base_logK_use, gamma_scale=gamma_def)
R_given_C_monthly = {m: make_coupling(p_monthly_fit[m], p_img_prior, base_logK_use, gamma_scale=gamma_def)[2] for m in APR_SEP if m in p_monthly_fit}

pool_m_all = {}
pool_m_by_r = {}
for m in APR_SEP:
    sm = df_tst_s[df_tst_s["_month"] == m]
    Wm = sm[["_p0","_p1","_p2"]].values
    Rm = sm["_R"].values
    pool_m_all[m] = Wm
    pool_m_by_r[m] = [np.where(Rm == r)[0] for r in range(N_RISK)]

def sample_month_concordant(m, y_arr, P_rgc_m, n_draws=MC_DRAWS_PER_MONTH, seed=GLOBAL_SEED):
    rng = np.random.default_rng(seed + 31 * m)
    Wm = pool_m_all[m]
    pbr = pool_m_by_r[m]
    has_all = all(len(a) > 0 for a in pbr)
    W_draws = np.zeros((n_draws, len(y_arr), N_RISK), dtype=np.float64)
    for d in range(n_draws):
        for c in range(N_CLASSES):
            c_idx = np.where(y_arr == c)[0]
            if len(c_idx) == 0:
                continue
            r_draws = rng.choice(N_RISK, size=len(c_idx), p=P_rgc_m[c])
            for r in range(N_RISK):
                sub = c_idx[r_draws == r]
                if len(sub) == 0:
                    continue
                if len(pbr[r]) > 0:
                    W_draws[d, sub, :] = Wm[rng.choice(pbr[r], size=len(sub), replace=True)]
                else:
                    sf = df_tst_s[(df_tst_s["_is_apr_sep"].astype(bool)) & (df_tst_s["_R"] == r)][["_p0","_p1","_p2"]].values
                    W_draws[d, sub, :] = sf[rng.choice(len(sf), size=len(sub), replace=True)]
    return W_draws, has_all

def sample_month_random(m, n_img, n_draws=MC_DRAWS_PER_MONTH, seed=GLOBAL_SEED):
    rng = np.random.default_rng(seed + 997 + 31 * m)
    Wm = pool_m_all[m]
    idx = rng.integers(0, len(Wm), size=(n_draws, n_img))
    return Wm[idx]

denom_rows = []
for coh_name, cond_list in COHORT_SPECS:
    for m in APR_SEP:
        if m not in pool_m_all or len(pool_m_all[m]) == 0:
            continue
        w_m_mean = pool_m_all[m].mean(axis=0)
        W_conc, has_all_r = sample_month_concordant(m, y_tst, R_given_C_monthly[m], MC_DRAWS_PER_MONTH, GLOBAL_SEED)
        W_rand            = sample_month_random(m, len(y_tst), MC_DRAWS_PER_MONTH, GLOBAL_SEED)

        for dname, p_den, P_rgc in [
            ("Static_AllYear",  p_clim_ref,       R_given_C_static),
            ("Seasonal_AprSep", p_aprsep_fit,     R_given_C_aprsep),
            ("Monthly_Clim",    p_monthly_fit[m], R_given_C_monthly[m]),
        ]:
            avg_dnll_l, avg_c0flip_l, avg_flip_l, avg_pdis_c0_l = [], [], [], []
            rnd_dnll_l, rnd_c0flip_l, rnd_flip_l = [], [], []
            cc_dnll_l, cc_drps_l, cc_dqwk_l, cc_flip_l = [], [], [], []

            for cname in cond_list:
                Pm4, _, _ = cond_cache[cname]
                nll0 = float(nll_vec(Pm4, y_tst).mean())
                rps0 = float(rps_vec(Pm4, y_tst).mean())
                qwk0 = compute_qwk(y_tst, np.argmax(Pm4, axis=1))

                Pf_avg = fuse_ipf_batch(Pm4, w_m_mean, p_den, P_rgc)
                avg_dnll_l.append(float(nll_vec(Pf_avg, y_tst).mean()) - nll0)
                avg_c0flip_l.append(100.0 * float(np.mean(np.argmax(Pf_avg[c0_mask], axis=1) != 0)))
                avg_flip_l.append(100.0 * float(np.mean(np.argmax(Pf_avg, axis=1) != np.argmax(Pm4, axis=1))))
                avg_pdis_c0_l.append(float(np.mean(1.0 - Pf_avg[c0_mask, 0])))

                for d in range(MC_DRAWS_PER_MONTH):
                    Pf_r = fuse_ipf_batch(Pm4, W_rand[d], p_den, P_rgc)
                    rnd_dnll_l.append(float(nll_vec(Pf_r, y_tst).mean()) - nll0)
                    rnd_c0flip_l.append(100.0 * float(np.mean(np.argmax(Pf_r[c0_mask], axis=1) != 0)))
                    rnd_flip_l.append(100.0 * float(np.mean(np.argmax(Pf_r, axis=1) != np.argmax(Pm4, axis=1))))

                    Pf_c = fuse_ipf_batch(Pm4, W_conc[d], p_den, P_rgc)
                    cc_dnll_l.append(float(nll_vec(Pf_c, y_tst).mean()) - nll0)
                    cc_drps_l.append(float(rps_vec(Pf_c, y_tst).mean()) - rps0)
                    cc_dqwk_l.append(compute_qwk(y_tst, np.argmax(Pf_c, axis=1)) - qwk0)
                    cc_flip_l.append(100.0 * float(np.mean(np.argmax(Pf_c, axis=1) != np.argmax(Pm4, axis=1))))

            denom_rows.append({
                "cohort": coh_name, "month": m, "month_name": MONTH_ABBR[m],
                "denominator": dname, "has_all_3R_in_month_test": has_all_r,
                "n_test_weather": len(pool_m_all[m]),
                "mean_pR2_in_month": round(float(w_m_mean[2]), 4),
                "avg_day_dNLL": float(np.mean(avg_dnll_l)),
                "avg_day_C0_flip_pct": float(np.mean(avg_c0flip_l)),
                "avg_day_all_flip_pct": float(np.mean(avg_flip_l)),
                "avg_day_C0_mean_p_dis": float(np.mean(avg_pdis_c0_l)),
                "rand_weather_dNLL": float(np.mean(rnd_dnll_l)),
                "rand_weather_C0_flip_pct": float(np.mean(rnd_c0flip_l)),
                "rand_weather_all_flip_pct": float(np.mean(rnd_flip_l)),
                "concordant_dNLL": float(np.mean(cc_dnll_l)),
                "concordant_dRPS": float(np.mean(cc_drps_l)),
                "concordant_dQWK": float(np.mean(cc_dqwk_l)),
                "concordant_flip_pct": float(np.mean(cc_flip_l)),
            })

df_denom = pd.DataFrame(denom_rows)
df_denom.to_csv(OUT_DIR / "static_vs_monthly_fusion.csv", index=False)

print("  >> Mean Across Apr-Sep by Cohort & Denominator (Locked Test Images):")
print(df_denom.groupby(["cohort", "denominator"])[[
    "avg_day_dNLL", "avg_day_C0_flip_pct", "avg_day_all_flip_pct", "avg_day_C0_mean_p_dis",
    "rand_weather_dNLL", "concordant_dNLL", "concordant_dQWK"
]].mean().round(5).to_string())

gamma_rows = []
for g in GAMMA_SWEEP:
    _, _, Rgc_s = make_coupling(p_clim_ref, p_img_prior, base_logK_use, gamma_scale=g)
    for coh_name, cond_list in [("Clean", ["clean"]), ("L3_Sev_All6", CONDS_L3)]:
        m_pk = 8 if 8 in pool_m_all else max(pool_m_all.keys())
        _, _, Rgc_m = make_coupling(p_monthly_fit[m_pk], p_img_prior, base_logK_use, gamma_scale=g)
        wm_pk = pool_m_all[m_pk].mean(axis=0)
        Wc_pk, _ = sample_month_concordant(m_pk, y_tst, Rgc_m, n_draws=25, seed=GLOBAL_SEED)
        for dname, pd_r, Rgc in [("Static_AllYear", p_clim_ref, Rgc_s), ("Monthly_Clim", p_monthly_fit[m_pk], Rgc_m)]:
            c0f_avg, dnll_avg, dnll_cc = [], [], []
            for cname in cond_list:
                Pm4, _, _ = cond_cache[cname]
                n0 = float(nll_vec(Pm4, y_tst).mean())
                Pa = fuse_ipf_batch(Pm4, wm_pk, pd_r, Rgc)
                c0f_avg.append(100.0 * float(np.mean(np.argmax(Pa[c0_mask], axis=1) != 0)))
                dnll_avg.append(float(nll_vec(Pa, y_tst).mean()) - n0)
                dnll_cc.append(float(np.mean([nll_vec(fuse_ipf_batch(Pm4, Wc_pk[d], pd_r, Rgc), y_tst).mean() - n0 for d in range(25)])))
            gamma_rows.append({
                "cohort": coh_name, "peak_month": MONTH_ABBR[m_pk], "gamma": g, "denominator": dname,
                "avg_day_C0_flip_pct": round(float(np.mean(c0f_avg)), 3),
                "avg_day_dNLL": round(float(np.mean(dnll_avg)), 5),
                "concordant_dNLL": round(float(np.mean(dnll_cc)), 5),
            })
df_gsens = pd.DataFrame(gamma_rows)
df_gsens.to_csv(OUT_DIR / "gamma_denominator_sensitivity.csv", index=False)

# 5) Part B — Asymmetric Cost-Sensitive Decision Curves (DCA) & 3-Tier Policy Utility
print(f"\n[4/6] PART B: DECISION CURVE ANALYSIS & ASYMMETRIC COST UTILITY (MC={MC_DRAWS_OVERALL})")
df_tst_apr = df_tst_s[df_tst_s["_is_apr_sep"].astype(bool)].reset_index(drop=True)
W_apr = df_tst_apr[["_p0","_p1","_p2"]].values
R_apr = df_tst_apr["_R"].values
M_apr = df_tst_apr["_month"].values
apr_idx_by_r = [np.where(R_apr == r)[0] for r in range(N_RISK)]
assert all(len(a) > 0 for a in apr_idx_by_r), "Missing risk class in Apr-Sep test pool!"

rng_w = np.random.default_rng(GLOBAL_SEED + 123)
W_eval_mc = np.zeros((MC_DRAWS_OVERALL, len(y_tst), N_RISK), dtype=np.float64)
M_eval_mc = np.zeros((MC_DRAWS_OVERALL, len(y_tst)), dtype=int)
for d in range(MC_DRAWS_OVERALL):
    for c in range(N_CLASSES):
        c_idx = np.where(y_tst == c)[0]
        if len(c_idx) == 0:
            continue
        r_draws = rng_w.choice(N_RISK, size=len(c_idx), p=R_given_C_aprsep[c])
        for r in range(N_RISK):
            sub = c_idx[r_draws == r]
            if len(sub) > 0:
                pick = rng_w.choice(apr_idx_by_r[r], size=len(sub), replace=True)
                W_eval_mc[d, sub, :] = W_apr[pick]
                M_eval_mc[d, sub]    = M_apr[pick]

def fuse_monthly_per_sample(p_vis, W_draw, M_draw):
    out = np.zeros_like(p_vis, dtype=np.float64)
    for m in np.unique(M_draw):
        mk = (M_draw == m)
        out[mk] = fuse_ipf_batch(p_vis[mk], W_draw[mk], p_monthly_fit[int(m)], R_given_C_monthly[int(m)])
    return out

w_p99 = np.asarray(fusion_sum["selected_weather_quantiles"]["P99_Extreme"]["P_R"], dtype=np.float64)
THRESH_GRID = np.round(np.arange(0.02, 0.86, 0.02), 3)
dca_rows = []
for coh_name, cond_list in COHORT_SPECS:
    for task_name, k_cut in [("T1_AnyDisease_Cge1", 1), ("T2_ModPlus_Cge2", 2)]:
        yb = (y_tst >= k_cut).astype(int)
        prev = float(yb.mean())
        for th in THRESH_GRID:
            odds = th / (1.0 - th)
            nb_all = prev - (1.0 - prev) * odds
            acc = {m: [] for m in ("B0_Hard", "M4_Calibrated", "M4_W_Static_Conc", "M4_W_Monthly_Conc", "M4_W_P99_Safety")}

            for cname in cond_list:
                Pm4, yp_seg, _ = cond_cache[cname]
                Pb0 = make_b0_hard(yp_seg, eps=1e-6)
                acc["B0_Hard"].append(binary_dca_row(Pb0[:, k_cut:].sum(axis=1), yb, th))
                acc["M4_Calibrated"].append(binary_dca_row(Pm4[:, k_cut:].sum(axis=1), yb, th))
                Pf99 = fuse_ipf_batch(Pm4, w_p99, p_clim_ref, R_given_C_static)
                acc["M4_W_P99_Safety"].append(binary_dca_row(Pf99[:, k_cut:].sum(axis=1), yb, th))
                n_dca_mc = min(20, MC_DRAWS_OVERALL)
                for d in range(n_dca_mc):
                    Pfs = fuse_ipf_batch(Pm4, W_eval_mc[d], p_clim_ref, R_given_C_static)
                    Pfm = fuse_monthly_per_sample(Pm4, W_eval_mc[d], M_eval_mc[d])
                    acc["M4_W_Static_Conc"].append(binary_dca_row(Pfs[:, k_cut:].sum(axis=1), yb, th))
                    acc["M4_W_Monthly_Conc"].append(binary_dca_row(Pfm[:, k_cut:].sum(axis=1), yb, th))

            row = {"cohort": coh_name, "task": task_name, "prevalence": prev, "threshold": th,
                   "NB_TreatAll": float(nb_all), "NB_TreatNone": 0.0}
            for m_key, vals in acc.items():
                arr = np.asarray(vals)
                row[f"NB_{m_key}"] = float(arr[:, 0].mean())
                row[f"TP_rate_{m_key}"] = float(arr[:, 1].mean())
                row[f"FP_rate_{m_key}"] = float(arr[:, 2].mean())
                row[f"FN_rate_{m_key}"] = float(arr[:, 3].mean())
            dca_rows.append(row)

df_dca = pd.DataFrame(dca_rows)
df_dca.to_csv(OUT_DIR / "decision_curve_analysis.csv", index=False)

chk_lam, chk_th = 9.0, 0.10
r_chk = df_dca[(df_dca["cohort"]=="Clean") & (df_dca["task"]=="T1_AnyDisease_Cge1") & (np.isclose(df_dca["threshold"], chk_th))].iloc[0]
lhs = len(y_tst) * (r_chk["FP_rate_M4_Calibrated"] * 1.0 + r_chk["FN_rate_M4_Calibrated"] * chk_lam)
rhs = len(y_tst) * chk_lam * (r_chk["prevalence"] - r_chk["NB_M4_Calibrated"])
assert abs(lhs - rhs) < 1e-9, f"DCA/Cost identity failed: {lhs} vs {rhs}"
print(f"  DCA/Cost exact identity check (lam=9, t*=0.10): |LHS-RHS|={abs(lhs-rhs):.2e} OK")

w_p75 = np.asarray(fusion_sum["selected_weather_quantiles"]["P75_Elevated"]["P_R"], dtype=np.float64)
w_p25 = np.asarray(fusion_sum["selected_weather_quantiles"]["P25_BelowAvg"]["P_R"], dtype=np.float64)
W_all_tst = df_tst_s[["_p0","_p1","_p2"]].values
w_p01 = W_all_tst[np.argsort(W_all_tst[:, 2], kind="mergesort")[int(round(0.01 * (len(W_all_tst) - 1)))]]
W_disc = np.array([w_p99 if y==0 else (w_p75 if y==1 else (w_p25 if y==2 else w_p01)) for y in y_tst])

cost_rows = []
for coh_name, cond_list in COHORT_SPECS:
    for lam in LAMBDAS:
        L = build_3tier_cost_matrix(lam, severe_mult=1.0)
        c_none_100 = 100.0 * float(np.mean(L[0, y_tst]))
        c_all_100  = 100.0 * float(np.mean(L[2, y_tst]))

        per_img = {k: np.zeros(len(y_tst), dtype=np.float64) for k in
                   ("B0_Hard", "M4_Calibrated", "M4_W_Static_Conc", "M4_W_Monthly_Conc", "M4_W_P99_Safety", "M4_W_Discordant")}
        overspray_c0 = {k: [] for k in per_img}
        miss_c2p     = {k: [] for k in per_img}
        c2p_mask     = (y_tst >= 2)

        for cname in cond_list:
            Pm4, yp_seg, _ = cond_cache[cname]
            Pb0 = make_b0_hard(yp_seg, eps=1e-6)
            for k, Pm in [
                ("B0_Hard", Pb0),
                ("M4_Calibrated", Pm4),
                ("M4_W_P99_Safety", fuse_ipf_batch(Pm4, w_p99, p_clim_ref, R_given_C_static)),
                ("M4_W_Discordant", fuse_ipf_batch(Pm4, W_disc, p_clim_ref, R_given_C_static)),
            ]:
                acts, rl = bayes_opt_cost_vec(Pm, y_tst, L)
                per_img[k] += rl / len(cond_list)
                overspray_c0[k].append(100.0 * float(np.mean(acts[c0_mask] >= 1)))
                miss_c2p[k].append(100.0 * float(np.mean(acts[c2p_mask] == 0)))

            rs_acc = np.zeros(len(y_tst), dtype=np.float64)
            rm_acc = np.zeros(len(y_tst), dtype=np.float64)
            n_mc_c = min(25, MC_DRAWS_OVERALL)
            os_s, os_m, ms_s, ms_m = [], [], [], []
            for d in range(n_mc_c):
                Pfs = fuse_ipf_batch(Pm4, W_eval_mc[d], p_clim_ref, R_given_C_static)
                Pfm = fuse_monthly_per_sample(Pm4, W_eval_mc[d], M_eval_mc[d])
                as_, rls = bayes_opt_cost_vec(Pfs, y_tst, L)
                am_, rlm = bayes_opt_cost_vec(Pfm, y_tst, L)
                rs_acc += rls / n_mc_c; rm_acc += rlm / n_mc_c
                os_s.append(100.0 * float(np.mean(as_[c0_mask] >= 1))); ms_s.append(100.0 * float(np.mean(as_[c2p_mask] == 0)))
                os_m.append(100.0 * float(np.mean(am_[c0_mask] >= 1))); ms_m.append(100.0 * float(np.mean(am_[c2p_mask] == 0)))
            per_img["M4_W_Static_Conc"]  += rs_acc / len(cond_list)
            per_img["M4_W_Monthly_Conc"] += rm_acc / len(cond_list)
            overspray_c0["M4_W_Static_Conc"].append(float(np.mean(os_s))); miss_c2p["M4_W_Static_Conc"].append(float(np.mean(ms_s)))
            overspray_c0["M4_W_Monthly_Conc"].append(float(np.mean(os_m))); miss_c2p["M4_W_Monthly_Conc"].append(float(np.mean(ms_m)))

        d_m4_b0, d_m4_lo, d_m4_hi     = paired_boot_ci(100.0 * (per_img["M4_Calibrated"] - per_img["B0_Hard"]))
        d_ws_m4, d_ws_lo, d_ws_hi     = paired_boot_ci(100.0 * (per_img["M4_W_Static_Conc"] - per_img["M4_Calibrated"]))
        d_wm_m4, d_wm_lo, d_wm_hi     = paired_boot_ci(100.0 * (per_img["M4_W_Monthly_Conc"] - per_img["M4_Calibrated"]))
        d_wm_ws, d_wmws_lo, d_wmws_hi = paired_boot_ci(100.0 * (per_img["M4_W_Monthly_Conc"] - per_img["M4_W_Static_Conc"]))

        rec = {
            "cohort": coh_name, "lambda_FN_FP": lam,
            "cost100_TreatNone": round(c_none_100, 2), "cost100_TreatAll": round(c_all_100, 2),
        }
        for k in per_img:
            rec[f"cost100_{k}"] = round(100.0 * float(per_img[k].mean()), 2)
            rec[f"C0_overspray_pct_{k}"] = round(float(np.mean(overspray_c0[k])), 2)
            rec[f"C2p_miss_pct_{k}"] = round(float(np.mean(miss_c2p[k])), 2)
        rec.update({
            "dCost100_M4_minus_B0": round(d_m4_b0, 2), "dCost100_M4_B0_CI95": f"[{d_m4_lo:.2f}, {d_m4_hi:.2f}]",
            "dCost100_WStat_minus_M4": round(d_ws_m4, 2), "dCost100_WStat_M4_CI95": f"[{d_ws_lo:.2f}, {d_ws_hi:.2f}]",
            "dCost100_WMon_minus_M4": round(d_wm_m4, 2), "dCost100_WMon_M4_CI95": f"[{d_wm_lo:.2f}, {d_wm_hi:.2f}]",
            "dCost100_WMon_minus_WStat": round(d_wm_ws, 2), "dCost100_WMon_WStat_CI95": f"[{d_wmws_lo:.2f}, {d_wmws_hi:.2f}]",
        })
        cost_rows.append(rec)

df_cost = pd.DataFrame(cost_rows)
df_cost.to_csv(OUT_DIR / "asymmetric_cost_3tier.csv", index=False)

triage_rows = []
TRIAGE_FRACS = [0.0, 0.10, 0.20, 0.30]
SCOUT_COSTS  = [0.25, 0.50]
TRIAGE_LAM   = 10
L_tri = build_3tier_cost_matrix(TRIAGE_LAM, severe_mult=1.0)
for coh_name, cond_list in COHORT_SPECS:
    for c_scout in SCOUT_COSTS:
        for rank_col in ("entropy_M4", "sigma_pred"):
            for frac in TRIAGE_FRACS:
                costs_l, err_rem_l, defer_c0_l = [], [], []
                for cname in cond_list:
                    Pm4, _, sig_arr = cond_cache[cname]
                    score = entropy_vec(Pm4) if rank_col == "entropy_M4" else sig_arr
                    _, rl = bayes_opt_cost_vec(Pm4, y_tst, L_tri)
                    k_def = int(round(frac * len(y_tst)))
                    def_m = np.zeros(len(y_tst), dtype=bool)
                    if k_def > 0:
                        top_idx = np.argsort(-score, kind="mergesort")[:k_def]
                        def_m[top_idx] = True
                    tot_rl = np.where(def_m, c_scout, rl)
                    costs_l.append(100.0 * float(tot_rl.mean()))
                    rem_m = ~def_m
                    err_rem_l.append(100.0 * float(np.mean(np.argmax(Pm4[rem_m], axis=1) != y_tst[rem_m])) if rem_m.any() else 0.0)
                    defer_c0_l.append(100.0 * float(np.mean(def_m[c0_mask])))
                triage_rows.append({
                    "cohort": coh_name, "lambda": TRIAGE_LAM, "scout_cost": c_scout, "ranker": rank_col,
                    "defer_frac_pct": round(100.0 * frac, 1),
                    "cost100_with_triage": round(float(np.mean(costs_l)), 2),
                    "remaining_error_pct": round(float(np.mean(err_rem_l)), 2),
                    "C0_sent_to_scout_pct": round(float(np.mean(defer_c0_l)), 2),
                })
df_triage = pd.DataFrame(triage_rows)
df_triage.to_csv(OUT_DIR / "uncertainty_triage_scouting.csv", index=False)

# Headline printouts
print("\n[5/6] STAGE 8 HEADLINE RESULTS (ILLUSTRATIVE COST SCENARIOS; LOCKED TEST n=106)")
print("\n  >> 3-Tier Operational Expected Cost per 100 Leaves (lower = better):")
for coh_name in ("Clean", "L2_Mod_All6", "L3_Sev_All6"):
    print(f"\n  [{coh_name}]")
    print(df_cost[df_cost["cohort"]==coh_name][[
        "lambda_FN_FP", "cost100_B0_Hard", "cost100_M4_Calibrated", "cost100_M4_W_Static_Conc",
        "cost100_M4_W_Monthly_Conc", "cost100_M4_W_Discordant",
        "dCost100_M4_minus_B0", "dCost100_M4_B0_CI95", "dCost100_WMon_minus_M4"
    ]].to_string(index=False))

print("\n  >> Uncertainty-Flagged Scouting Triage (lambda=10, c_scout=0.25):")
print(df_triage[(df_triage["scout_cost"]==0.25) & (df_triage["ranker"]=="entropy_M4")][[
    "cohort", "defer_frac_pct", "cost100_with_triage", "remaining_error_pct", "C0_sent_to_scout_pct"
]].to_string(index=False))

pk_sub = df_denom[df_denom["cohort"]=="L3_Sev_All6"].sort_values("mean_pR2_in_month", ascending=False).head(6)
print("\n  >> Peak-Season Monthly Denominator vs Static (L3_Sev_All6, highest-risk month):")
m_top = int(pk_sub["month"].iloc[0])
print(df_denom[(df_denom["cohort"]=="L3_Sev_All6") & (df_denom["month"]==m_top)][[
    "month_name", "denominator", "mean_pR2_in_month", "avg_day_C0_flip_pct", "avg_day_C0_mean_p_dis",
    "avg_day_dNLL", "concordant_dNLL"
]].round(5).to_string(index=False))

# 6) Publication-Ready Figures (300 DPI)
print("\n[6/6] GENERATING 4 PUBLICATION-READY FIGURES & STAGE 8 MANIFEST")
plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))
ms = df_mclim["month"].values
mlabs = df_mclim["month_name"].values
ax = axes[0]
ax.bar(ms, df_mclim["test_mean_pR0"], color="#3b9a7c", label="R0 Low Risk")
ax.bar(ms, df_mclim["test_mean_pR1"], bottom=df_mclim["test_mean_pR0"], color="#e8b238", label="R1 Moderate")
ax.bar(ms, df_mclim["test_mean_pR2"], bottom=df_mclim["test_mean_pR0"]+df_mclim["test_mean_pR1"], color="#c73e3a", label="R2 High Risk")
ax.axvspan(3.5, 9.5, color="#2b5c8f", alpha=0.07, label="Apr–Sep Season")
ax.set_xticks(ms); ax.set_xticklabels(mlabs); ax.set_ylabel("Mean Test Risk Probability P(R)")
ax.set_title("(A) Monthly Late-Blight Risk Climatology (Test Stations)", fontweight="bold")
ax.legend(fontsize=8.0, frameon=False, loc="upper left"); ax.set_ylim(0, 1.05)

ax = axes[1]
ax.plot(ms, df_mclim["ratio_R2_static"],  "-o", color="#c73e3a", lw=2.1, label="Static Annual Denom")
ax.plot(ms, df_mclim["ratio_R2_aprsep"],  "--s", color="#e07a22", lw=1.8, label="Apr–Sep Seasonal Denom")
ax.plot(ms, df_mclim["ratio_R2_monthly"], "-^", color="#2b5c8f", lw=2.1, label="Monthly Clim Denom (non-test fit)")
ax.axhline(1.0, color="black", ls=":", lw=1.2)
ax.axvspan(3.5, 9.5, color="#2b5c8f", alpha=0.07)
ax.set_xticks(ms); ax.set_xticklabels(mlabs); ax.set_ylabel("Mean Likelihood Ratio: E[P_test(R2)] / P_denom(R2)")
ax.set_title("(B) High-Risk (R2) Seasonal Base-Rate Ratio Drift", fontweight="bold")
ax.legend(fontsize=8.0, frameon=False); ax.grid(alpha=0.22)
fig.suptitle("Stage 8: Station-Split Monthly Weather Climatology & Base-Rate Ratio Anchoring", y=1.02, fontsize=11.3, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig8_1_monthly_risk_climatology.png", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))
dcols = {"Static_AllYear": "#c73e3a", "Seasonal_AprSep": "#e07a22", "Monthly_Clim": "#2b5c8f"}
dlabs = {"Static_AllYear": "Static Annual", "Seasonal_AprSep": "Apr–Sep Seasonal", "Monthly_Clim": "Monthly Clim"}
sub_l3 = df_denom[df_denom["cohort"]=="L3_Sev_All6"]
for dn in ("Static_AllYear", "Seasonal_AprSep", "Monthly_Clim"):
    sd = sub_l3[sub_l3["denominator"]==dn].sort_values("month")
    axes[0].plot(sd["month"], sd["avg_day_C0_flip_pct"], "-o", color=dcols[dn], lw=2.0, label=dlabs[dn])
    axes[1].plot(sd["month"], sd["concordant_dNLL"],     "-o", color=dcols[dn], lw=2.0, label=dlabs[dn])
for ax in axes:
    ax.set_xticks(APR_SEP); ax.set_xticklabels([MONTH_ABBR[m] for m in APR_SEP]); ax.grid(alpha=0.22)
axes[0].set_ylabel("C0 False-Positive Flip % (avg month day)")
axes[0].set_title("(A) Neutral-Prior C0 Drift on Avg Day (L3 Degraded)", fontweight="bold")
axes[0].legend(frameon=False, fontsize=8.4)
axes[1].axhline(0.0, color="black", ls="--", lw=1.0)
axes[1].set_ylabel("ΔNLL = NLL(M4+W) − NLL(M4) [neg = better]")
axes[1].set_title("(B) Within-Month Concordant Real-Weather Lift (L3)", fontweight="bold")
fig.suptitle(f"Stage 8: Static vs Seasonal vs Monthly Fusion Denominators (γ={gamma_def}, Semi-Synthetic Unlinked Cohort)", y=1.02, fontsize=11.1, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig8_2_static_vs_monthly_fusion.png", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), sharex=True)
dca_styles = [
    ("NB_TreatAll",       "Treat All",         "#888888", ":",  1.5),
    ("NB_B0_Hard",        "B0 Hard (argmax)",  "#333333", "--", 1.7),
    ("NB_M4_Calibrated",  "M4 Calibrated",     "#2b5c8f", "-",  2.2),
    ("NB_M4_W_Static_Conc","M4+W (Static)",    "#e07a22", "-.", 1.9),
    ("NB_M4_W_Monthly_Conc","M4+W (Monthly)",  "#3b9a7c", "-",  2.0),
]
for ri, (task, ttitle) in enumerate([("T1_AnyDisease_Cge1", "T1: Any Disease (C ≥ C1)"), ("T2_ModPlus_Cge2", "T2: Moderate+ (C ≥ C2)")]):
    for ci, coh in enumerate(("Clean", "L3_Sev_All6")):
        ax = axes[ri, ci]
        sd = df_dca[(df_dca["task"]==task) & (df_dca["cohort"]==coh)].sort_values("threshold")
        ax.axhline(0.0, color="#aaaaaa", lw=1.0, label="Treat None" if (ri==0 and ci==0) else None)
        for col, lbl, col_c, ls, lw in dca_styles:
            ax.plot(sd["threshold"], sd[col], ls=ls, color=col_c, lw=lw, label=lbl if (ri==0 and ci==0) else None)
        ax.set_ylim(-0.08, max(0.58, sd["NB_M4_Calibrated"].max() + 0.06))
        ax.set_title(f"{ttitle} — {coh}", fontweight="bold")
        ax.grid(alpha=0.22)
        if ci == 0: ax.set_ylabel("Net Benefit (per leaf)")
        if ri == 1: ax.set_xlabel("Action Threshold Probability t* = 1 / (1 + C_FN/C_FP)")
fig.legend(loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=8.6)
fig.suptitle("Stage 8: Decision Curve Analysis — Net Benefit Across Spray Thresholds (Locked Test n=106)", y=1.02, fontsize=11.4, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "fig8_3_decision_curve_analysis.png", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
for ci, coh in enumerate(("Clean", "L3_Sev_All6")):
    ax = axes[ci]
    sc = df_cost[df_cost["cohort"]==coh].sort_values("lambda_FN_FP")
    xs = sc["lambda_FN_FP"].values
    ax.plot(xs, sc["cost100_B0_Hard"],          "--s", color="#333333", lw=1.9, label="B0 Hard (argmax)")
    ax.plot(xs, sc["cost100_M4_Calibrated"],    "-o",  color="#2b5c8f", lw=2.2, label="M4 Calibrated")
    ax.plot(xs, sc["cost100_M4_W_Monthly_Conc"],"-^",  color="#3b9a7c", lw=2.0, label="M4+W Monthly (Conc)")
    ax.plot(xs, sc["cost100_M4_W_Discordant"],  ":d",  color="#c73e3a", lw=1.8, label="M4+W Discordant")
    ax.set_xlabel("Illustrative Penalty Ratio λ = C_FN / C_FP"); ax.set_ylabel("Expected Cost per 100 Leaves")
    ax.set_title(f"({chr(65+ci)}) 3-Tier Cost — {coh}", fontweight="bold"); ax.grid(alpha=0.22)
    if ci == 0: ax.legend(fontsize=7.8, frameon=False, loc="upper left")

ax = axes[2]
for coh, col_c in [("Clean", "#3b9a7c"), ("L2_Mod_All6", "#e07a22"), ("L3_Sev_All6", "#c73e3a")]:
    st_e = df_triage[(df_triage["cohort"]==coh) & (df_triage["scout_cost"]==0.25) & (df_triage["ranker"]=="entropy_M4")]
    st_s = df_triage[(df_triage["cohort"]==coh) & (df_triage["scout_cost"]==0.25) & (df_triage["ranker"]=="sigma_pred")]
    ax.plot(st_e["defer_frac_pct"], st_e["cost100_with_triage"], "-o", color=col_c, lw=2.0, label=f"{coh} (entropy)")
    ax.plot(st_s["defer_frac_pct"], st_s["cost100_with_triage"], "--", color=col_c, lw=1.2, alpha=0.65, label=f"{coh} (σ_pred)")
ax.set_xlabel("% Leaves Flagged for Human Scouting"); ax.set_ylabel("Expected Cost / 100 Leaves (λ=10, c_scout=0.25)")
ax.set_title("(C) Uncertainty-Flagged Triage Benefit", fontweight="bold"); ax.legend(fontsize=7.3, frameon=False); ax.grid(alpha=0.22)
fig.suptitle("Stage 8: Asymmetric Cost-Sensitive Action Utility & Triage (Illustrative Scenario Weights)", y=1.02, fontsize=11.2, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig8_4_asymmetric_cost_pareto.png", dpi=300, bbox_inches="tight")
plt.close(fig)

artifacts = sorted([p for p in OUT_DIR.rglob("*") if p.is_file()])
stage8_summary = {
    "stage": "08_monthly_fusion_utility", "image_version": IMG_VER, "dataset_sha256": ds_sha,
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "runtime_sec": round(time.time() - t_stage_start, 2),
    "month_source": month_src, "station_col": station_col,
    "gamma_default": gamma_def,
    "ipf_kernel_source": KERNEL_SOURCE,
    "ipf_bilin_parity_max_abs_err": err_bilin,
    "ipf_exact_parity_max_abs_err": err_exact,
    "ipf_self_marginal_err": err_self,
    "p_clim_static_ref": p_clim_ref.tolist(),
    "p_clim_aprsep_fit": p_aprsep_fit.tolist(),
    "p_clim_monthly_fit": {MONTH_ABBR[m]: np.round(p_monthly_fit[m], 6).tolist() for m in sorted(p_monthly_fit)},
    "scenario_disclaimer": (
        "Cost ratios (lambda=1..20) and 3-tier loss weights are illustrative asymmetric operational "
        "scenarios, not field-calibrated monetary currency values. Fusion evaluations use an explicit "
        "semi-synthetic unlinked cohort protocol (no fabricated 1-to-1 field pairings)."
    ),
    "dca_cost_identity_err": float(abs(lhs - rhs)),
    "peak_month_name": MONTH_ABBR[m_top],
    "headline_cost_lambda10": df_cost[df_cost["lambda_FN_FP"]==10].to_dict(orient="records"),
    "artifact_sha256": {str(p.relative_to(OUT_DIR)): sha256_file(p) for p in artifacts},
}
(OUT_DIR / "stage8_summary.json").write_text(json.dumps(stage8_summary, indent=2), encoding="utf-8")

print("\n" + "=" * 90)
print(f"STAGE 8 COMPLETE in {time.time() - t_stage_start:.1f}s | {len(artifacts)} artifacts + stage8_summary.json saved to:")
print(f"  {OUT_DIR}")
print("  Read-only dirs (frozen_sensor/, data_registry/, 01_..07_) were NOT modified.")
print("=" * 90)

"""
# **`Stage 9 — Edge Export, Parity Verification & Standalone Triage Prototype (09_deploy_demo/)`**
"""

# ==============================================================================
# STAGE 9 — EDGE EXPORT BENCHMARK, QC PRE-FILTER & STANDALONE TRIAGE PROTOTYPE
# Notebook: 02_plb_phase2_extensions_stages6_9_v1.ipynb
# Outputs : /content/drive/MyDrive/2nd Phase PLB Workspace/runs/{active_image_version}/09_deploy_demo/
# Rules   : Single-cell copy-safe | Auto-mounts Drive | Version-agnostic |
#           Zero mutation to frozen_sensor/, data_registry/, or Stages 01–08 |
#           Non-blocking (writes reusable app_gradio.py without hanging Colab)
# ==============================================================================
import os
import io
import gc
import json
import time
import math
import shutil
import hashlib
import tarfile
import inspect
import importlib
import importlib.util
import warnings
from pathlib import Path
from datetime import datetime, timezone

import yaml
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.special import expit
from scipy.stats import t as student_t

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import timm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------ USER SWITCHES ---------------------------------
EVAL_SIZE           = 256
CPU_BENCH_RUNS      = 8      # Warmed-up CPU single-image timing runs per model
GPU_BENCH_RUNS      = 40     # Warmed-up GPU timing runs per model
BENCH_WARMUP        = 8
QC_LOW_Q, QC_HIGH_Q = 0.005, 0.995   # Train-only 99% normal envelope for zero-cost QC heuristic
DEFAULT_LAMBDA      = 10.0   # Illustrative C_FN / C_FP ratio for demo triage cards
DEFAULT_ENTROPY_THR = 0.35   # Flag leaf for agronomist scouting if H(P_fused) >= threshold
DEFAULT_SIGMA_THR   = 2.25   # Flag leaf for scouting if conformal sigma_pred >= threshold (pp)
# ------------------------------------------------------------------------------

t_stage_start = time.time()
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_NEAREST  = getattr(Image, "Resampling", Image).NEAREST
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4plus"]
CAL_P_COLS  = [f"p_cal_c{i}" for i in range(5)]
MONTH_ABBR  = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

# 1) Auto-mount Drive & load central pipeline_config.yaml
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH}"
with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER    = str(CFG["active_image_version"])
REG_DIR    = Path(CFG["paths"]["data_registry_root"])
RUN_DIR    = Path(CFG["paths"]["runs_root"]) / IMG_VER
CACHE_ROOT = Path("/content/_plb_cache") / IMG_VER

OUT_DIR    = RUN_DIR / "09_deploy_demo"
EXPORT_DIR = OUT_DIR / "exports"
FIG_DIR    = OUT_DIR / "figures"
for d in (OUT_DIR, EXPORT_DIR, FIG_DIR, CACHE_ROOT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HAS_CUDA = (DEVICE.type == "cuda")
gpu_name = torch.cuda.get_device_name(0) if HAS_CUDA else "NONE (CPU)"
HAS_ONNX = (importlib.util.find_spec("onnx") is not None)
HAS_ORT  = (importlib.util.find_spec("onnxruntime") is not None)
HAS_GRADIO = (importlib.util.find_spec("gradio") is not None)

print("=" * 90)
print(f"STAGE 9 — EDGE EXPORT, QC PRE-FILTER & TRIAGE PROTOTYPE | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"active_image_version : {IMG_VER}")
print(f"Device               : {DEVICE} ({gpu_name}) | onnx={HAS_ONNX} | onnxruntime={HAS_ORT} | gradio={HAS_GRADIO}")
print(f"Output dir (Drive)   : {OUT_DIR}")
print("=" * 90)

# 2) Utility helpers
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def stable_int(s: str) -> int:
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8], 16)

def safe_extract_tar(tar_path: Path, dest: Path, expected_sha: str):
    marker = dest / ".extracted_sha256"
    if marker.exists() and marker.read_text().strip() == expected_sha:
        print(f"  [CACHE OK] Local tar cache valid ({dest})")
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    print(f"  [EXTRACT] Unpacking {tar_path.name} -> {dest} (temp local cache only)...")
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Unsafe tar member blocked: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"Unexpected link in tar: {m.name}")
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(dest, members=members, filter="data")
        else:
            tf.extractall(dest, members=members)
    marker.write_text(expected_sha)
    print(f"  [EXTRACT DONE] {len(members)} members extracted.")

def load_torch_ckpt(path: Path):
    kw = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kw["weights_only"] = False
    obj = torch.load(path, **kw)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    return obj

def solve_ipf(p_row, p_col, kernel, max_iter=3000, tol=1e-13):
    K = np.maximum(np.asarray(kernel, dtype=np.float64), 1e-300)
    r = np.maximum(np.asarray(p_row, dtype=np.float64), 1e-15); r /= r.sum()
    c = np.maximum(np.asarray(p_col, dtype=np.float64), 1e-15); c /= c.sum()
    P = K.copy()
    for _ in range(max_iter):
        P *= (r[:, None] / np.maximum(P.sum(axis=1, keepdims=True), 1e-300))
        P *= (c[None, :] / np.maximum(P.sum(axis=0, keepdims=True), 1e-300))
        if max(np.max(np.abs(P.sum(axis=1) - r)), np.max(np.abs(P.sum(axis=0) - c))) < tol:
            break
    return P / P.sum()

# 3) Load sealed read-only contracts from Stages 01–08
print("\n[1/6] LOADING SEALED CONTRACTS FROM STAGES 01–08 (READ-ONLY)")
PATHS = {
    "dataset_tar": REG_DIR / IMG_VER / "dataset.tar",
    "manifest":    RUN_DIR / "01_manifest" / "image_manifest.csv",
    "s2_winner":   RUN_DIR / "02_visual_models" / "winner_info.json",
    "s3_params":   RUN_DIR / "03_calibration" / "calibration_params.json",
    "s3_cal":      RUN_DIR / "03_calibration" / "visual_probs_calibrated.parquet",
    "s4_sum":      RUN_DIR / "04_fusion" / "fusion_summary.json",
    "s6_sum":      RUN_DIR / "06_robustness_stress" / "stage6_summary.json",
    "s6_parity":   RUN_DIR / "06_robustness_stress" / "parity_verification.json",
    "s7_sum":      RUN_DIR / "07_backbone_ablation" / "stage7_summary.json",
    "s7_ens":      RUN_DIR / "07_backbone_ablation" / "stage7_ensemble_comparison.csv",
    "s8_sum":      RUN_DIR / "08_monthly_fusion_utility" / "stage8_summary.json",
}
for k, p in PATHS.items():
    assert p.exists(), f"Missing required sealed file [{k}]: {p}"

s2_winner = json.loads(PATHS["s2_winner"].read_text(encoding="utf-8"))
s3_params = json.loads(PATHS["s3_params"].read_text(encoding="utf-8"))
s4_sum    = json.loads(PATHS["s4_sum"].read_text(encoding="utf-8"))
s6_sum    = json.loads(PATHS["s6_sum"].read_text(encoding="utf-8"))
s6_par    = json.loads(PATHS["s6_parity"].read_text(encoding="utf-8"))
s7_sum    = json.loads(PATHS["s7_sum"].read_text(encoding="utf-8"))
s8_sum    = json.loads(PATHS["s8_sum"].read_text(encoding="utf-8"))
df_man    = pd.read_csv(PATHS["manifest"])
df_s3_cal = pd.read_parquet(PATHS["s3_cal"])
df_s7_ens = pd.read_csv(PATHS["s7_ens"])

ds_sha = str(s2_winner["dataset_sha256"])
for name, obj in [("S3", s3_params), ("S4", s4_sum), ("S6", s6_sum), ("S7", s7_sum), ("S8", s8_sum)]:
    assert str(obj["dataset_sha256"]) == ds_sha, f"dataset_sha256 mismatch S2 vs {name}!"
print(f"  dataset_sha256 verified across S2==S3==S4==S6==S7==S8 : {ds_sha[:16]}...")

tar_sha = sha256_file(PATHS["dataset_tar"])
safe_extract_tar(PATHS["dataset_tar"], CACHE_ROOT, tar_sha)

# Load train-only RGB stats for zero-cost image-QC pre-filter
mask_thr = int(CFG.get("image_contract", {}).get("mask_binarization_threshold", 127))
def compute_qc_features(img_u8):
    arr = img_u8.astype(np.float32) / 255.0
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    r_m = float(arr[..., 0].mean())
    g_m = float(arr[..., 1].mean()) + 1e-6
    b_m = float(arr[..., 2].mean())
    return {
        "mean_luma": float(luma.mean()),
        "r_over_g": float(r_m / g_m),
        "b_over_g": float(b_m / g_m),
        "hi_sat_frac": float(np.mean(np.max(arr, axis=2) >= 0.98)),
        "lo_clip_frac": float(np.mean(np.max(arr, axis=2) <= 0.05)),
        "laplacian_var": float(np.var(np.diff(luma, axis=0)) + np.var(np.diff(luma, axis=1))),
    }

print("\n[2/6] FITTING TRAIN-ONLY IMAGE-QC PRE-FILTER & AUDITING ON STAGE 6 CORRUPTIONS")
df_trn_m = df_man[df_man["split"] == "train"].reset_index(drop=True)
df_tst_m = df_man[df_man["split"] == "test"].reset_index(drop=True)
trn_qc_rows = []
for _, r in df_trn_m.iterrows():
    im = Image.open(CACHE_ROOT / str(r["rgb_rel"])).convert("RGB")
    if im.size != (EVAL_SIZE, EVAL_SIZE):
        im = im.resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_BILINEAR)
    trn_qc_rows.append(compute_qc_features(np.array(im, dtype=np.uint8)))
df_trn_qc = pd.DataFrame(trn_qc_rows)

qc_bounds = {}
for col in ("mean_luma", "r_over_g", "b_over_g", "laplacian_var"):
    qc_bounds[col] = [float(df_trn_qc[col].quantile(QC_LOW_Q)), float(df_trn_qc[col].quantile(QC_HIGH_Q))]
qc_bounds["hi_sat_frac"]  = [0.0, float(max(0.08, df_trn_qc["hi_sat_frac"].quantile(QC_HIGH_Q)))]
qc_bounds["lo_clip_frac"] = [0.0, float(max(0.10, df_trn_qc["lo_clip_frac"].quantile(QC_HIGH_Q)))]

def qc_flags(feats):
    flags = []
    if feats["r_over_g"] < qc_bounds["r_over_g"][0] or feats["r_over_g"] > qc_bounds["r_over_g"][1]:
        flags.append("WB_RG_SHIFT")
    if feats["b_over_g"] < qc_bounds["b_over_g"][0] or feats["b_over_g"] > qc_bounds["b_over_g"][1]:
        flags.append("WB_BG_SHIFT")
    if feats["hi_sat_frac"] > qc_bounds["hi_sat_frac"][1] or feats["mean_luma"] > qc_bounds["mean_luma"][1]:
        flags.append("OVEREXPOSURE_GLARE")
    if feats["mean_luma"] < qc_bounds["mean_luma"][0] or feats["lo_clip_frac"] > qc_bounds["lo_clip_frac"][1]:
        flags.append("UNDEREXPOSURE_SHADOW")
    if feats["laplacian_var"] < qc_bounds["laplacian_var"][0]:
        flags.append("LOW_SHARPNESS_BLUR")
    return flags

# Exact Stage 6 corruption helper for QC audit & demo card #4
def apply_s6_corruption(img_u8, gt_leaf_u8, family, level, uid):
    if family == "clean" or level == 0:
        return img_u8.copy()
    rng = np.random.default_rng(100000 + stable_int(f"{uid}|{family}|{level}"))
    h, w, _ = img_u8.shape
    arr = img_u8.astype(np.float32)
    if family == "brightness_shadow":
        lo, hi = {1:(0.52,0.88), 2:(0.28,0.65), 3:(0.12,0.42)}[level]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx/w - 0.5)*math.cos(ang) + (yy/h - 0.5)*math.sin(ang)
        proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-6)
        return np.clip(arr * (lo + (hi - lo)*proj)[..., None], 0, 255).astype(np.uint8)
    if family == "overexposure_glare":
        g, lift = {1:(1.30,10.0), 2:(1.65,24.0), 3:(2.05,40.0)}[level]
        return np.clip(arr * g + lift, 0, 255).astype(np.uint8)
    if family == "gaussian_blur":
        rad = {1:1.0, 2:2.2, 3:4.0}[level]
        return np.array(Image.fromarray(img_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.uint8)
    if family == "jpeg_compression":
        q = {1:35, 2:15, 3:6}[level]
        buf = io.BytesIO()
        Image.fromarray(img_u8, mode="RGB").save(buf, format="JPEG", quality=q, subsampling=2)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    if family == "white_balance_drift":
        gw = {1:(1.18,1.00,0.82), 2:(1.36,0.97,0.66), 3:(1.55,0.90,0.48)}[level]
        gc_ = {1:(0.84,1.03,1.18), 2:(0.70,1.05,1.36), 3:(0.55,1.08,1.55)}[level]
        g = gw if (stable_int(uid) % 2 == 0) else gc_
        return np.clip(arr * np.array(g, dtype=np.float32).reshape(1,1,3), 0, 255).astype(np.uint8)
    if family == "random_occlusion":
        frac = {1:0.06, 2:0.14, 3:0.25}[level]
        ys, xs = np.where(gt_leaf_u8 > 0)
        if len(ys) == 0:
            y0,y1,x0,x1,cy,cx = h//4,3*h//4,w//4,3*w//4,h//2,w//2
        else:
            y0,y1,x0,x1 = int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
            pick = int(rng.integers(0, len(ys))); cy,cx = int(ys[pick]),int(xs[pick])
        pa = frac * max((y1-y0+1)*(x1-x0+1), 64)
        ar = float(rng.uniform(0.65, 1.55))
        ph, pw = max(8, int(round(math.sqrt(pa/ar)))), max(8, int(round(math.sqrt(pa*ar))))
        py0, px0 = int(np.clip(cy-ph//2, 0, h-min(ph,h))), int(np.clip(cx-pw//2, 0, w-min(pw,w)))
        py1, px1 = min(h, py0+ph), min(w, px0+pw)
        col = np.array([48.0,56.0,40.0], dtype=np.float32) + rng.uniform(-10,10,size=3)
        out = arr.copy()
        out[py0:py1, px0:px1] = np.clip(col.reshape(1,1,3) + rng.normal(0.0,7.0,(py1-py0,px1-px0,3)), 0, 255)
        return out.astype(np.uint8)
    raise ValueError(family)

# Preload locked test images + masks
tst_imgs, tst_leaves, tst_lesions = [], [], []
for _, r in df_tst_m.iterrows():
    im = Image.open(CACHE_ROOT / str(r["rgb_rel"])).convert("RGB")
    if im.size != (EVAL_SIZE, EVAL_SIZE):
        im = im.resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_BILINEAR)
    lf = (np.array(Image.open(CACHE_ROOT / str(r["leaf_rel"])).convert("L").resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_NEAREST)) > mask_thr).astype(np.uint8)
    ls = (np.array(Image.open(CACHE_ROOT / str(r["lesion_rel"])).convert("L").resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_NEAREST)) > mask_thr).astype(np.uint8)
    tst_imgs.append(np.array(im, dtype=np.uint8))
    tst_leaves.append(lf); tst_lesions.append(ls & lf)
tst_imgs    = np.stack(tst_imgs, axis=0)
tst_leaves  = np.stack(tst_leaves, axis=0)
tst_lesions = np.stack(tst_lesions, axis=0)
tst_uids    = df_tst_m["image_id"].astype(str).values

FAMILIES = ["brightness_shadow", "overexposure_glare", "gaussian_blur", "jpeg_compression", "white_balance_drift", "random_occlusion"]
qc_audit_rows = []
for fam, lv in [("clean", 0)] + [(f, l) for f in FAMILIES for l in (1, 2, 3)]:
    hit_any = hit_wb = hit_ox = hit_sh = hit_bl = 0
    for i in range(len(df_tst_m)):
        im_c = apply_s6_corruption(tst_imgs[i], tst_leaves[i], fam, lv, tst_uids[i])
        fl = qc_flags(compute_qc_features(im_c))
        if len(fl) > 0: hit_any += 1
        if ("WB_RG_SHIFT" in fl) or ("WB_BG_SHIFT" in fl): hit_wb += 1
        if "OVEREXPOSURE_GLARE" in fl: hit_ox += 1
        if "UNDEREXPOSURE_SHADOW" in fl: hit_sh += 1
        if "LOW_SHARPNESS_BLUR" in fl: hit_bl += 1
    n = len(df_tst_m)
    qc_audit_rows.append({
        "condition": "clean" if lv == 0 else f"{fam}_L{lv}", "family": fam, "level": lv,
        "flag_any_pct": round(100.0 * hit_any / n, 1),
        "flag_wb_pct": round(100.0 * hit_wb / n, 1),
        "flag_glare_pct": round(100.0 * hit_ox / n, 1),
        "flag_shadow_pct": round(100.0 * hit_sh / n, 1),
        "flag_blur_pct": round(100.0 * hit_bl / n, 1),
    })
df_qc_audit = pd.DataFrame(qc_audit_rows)
df_qc_audit.to_csv(OUT_DIR / "qc_prefilter_audit.csv", index=False)
print("  QC Pre-Filter Detection Rates on Locked Test (train-only 99% bounds):")
print(df_qc_audit[df_qc_audit["level"].isin([0, 2, 3])][[
    "condition", "flag_any_pct", "flag_wb_pct", "flag_glare_pct", "flag_shadow_pct", "flag_blur_pct"
]].to_string(index=False))

# 4) Architecture classes & TorchScript / ONNX Export + Multi-Tier Latency Benchmark
print("\n[3/6] EXPORTING & BENCHMARKING 3 DEPLOYMENT TIERS (MobileNetV3 / ResNet-34 / ConvNeXt-Tiny)")
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.conv = ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        return self.conv(torch.cat([x, skip], dim=1))

class ResNet34UNetCORAL(nn.Module):
    def __init__(self, sd, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        base = tv_models.resnet34(weights=None)
        self.enc0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool = base.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.up4 = UpBlock(sd["up4.conv.block.0.weight"].shape[1], sd["up4.conv.block.0.weight"].shape[0], align_corners)
        self.up3 = UpBlock(sd["up3.conv.block.0.weight"].shape[1], sd["up3.conv.block.0.weight"].shape[0], align_corners)
        self.up2 = UpBlock(sd["up2.conv.block.0.weight"].shape[1], sd["up2.conv.block.0.weight"].shape[0], align_corners)
        self.up1 = UpBlock(sd["up1.conv.block.0.weight"].shape[1], sd["up1.conv.block.0.weight"].shape[0], align_corners)
        self.final_up = nn.Sequential(
            ConvBlock(sd["final_up.0.block.0.weight"].shape[1], sd["final_up.0.block.0.weight"].shape[0]),
            nn.Conv2d(sd["final_up.0.block.0.weight"].shape[0], sd["final_up.1.weight"].shape[0], 1),
        )
        c_in, c_hid = sd["coral_mlp.1.weight"].shape[1], sd["coral_mlp.1.weight"].shape[0]
        self.coral_mlp = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(c_in, c_hid), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(c_hid, 1, bias=("coral_mlp.4.bias" in sd)),
        )
        self.coral_bias = nn.Parameter(torch.zeros(sd["coral_bias"].shape[0]))
        self.load_state_dict(sd, strict=True)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d1 = self.up1(self.up2(self.up3(self.up4(e4, e3), e2), e1), e0)
        d1_up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        seg_logits = self.final_up(d1_up)
        gp_avg = F.adaptive_avg_pool2d(e4, 1).flatten(1)
        gp_max = F.adaptive_max_pool2d(e4, 1).flatten(1)
        coral_logits = self.coral_mlp(torch.cat([gp_avg, gp_max], dim=1)) + self.coral_bias[None, :]
        return seg_logits, coral_logits

class GenericUNetCORAL(nn.Module):
    def __init__(self, backbone_name, dec_channels, final_ch=32, use_coral=True):
        super().__init__()
        self.use_coral = use_coral
        self.encoder = timm.create_model(backbone_name, pretrained=False, features_only=True)
        self.enc_channels   = list(self.encoder.feature_info.channels())
        self.enc_reductions = list(self.encoder.feature_info.reduction())
        self.up_blocks = nn.ModuleList()
        cur_ch = self.enc_channels[-1]
        for step, out_ch in enumerate(dec_channels):
            skip_ch = self.enc_channels[-(step + 2)]
            self.up_blocks.append(UpBlock(cur_ch + skip_ch, out_ch, align_corners=False))
            cur_ch = out_ch
        top_red = int(self.enc_reductions[0])
        if top_red == 4:
            self.final_stage = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(cur_ch, 48),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(48, final_ch),
            )
        elif top_red == 2:
            self.final_stage = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(cur_ch, final_ch),
            )
        else:
            self.final_stage = ConvBlock(cur_ch, final_ch)
        self.seg_head = nn.Conv2d(final_ch, 2, kernel_size=1)
        if self.use_coral:
            c_last = self.enc_channels[-1]
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(2 * c_last, 128), nn.ReLU(inplace=True),
                nn.Dropout(0.2), nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.linspace(1.0, -1.0, 4))

    def _to_nchw(self, f, expected_c):
        if f.ndim == 4 and f.shape[1] != expected_c and f.shape[-1] == expected_c:
            return f.permute(0, 3, 1, 2).contiguous()
        return f

    def forward(self, x):
        feats = [self._to_nchw(f, c) for f, c in zip(self.encoder(x), self.enc_channels)]
        d = feats[-1]
        for step, up in enumerate(self.up_blocks):
            d = up(d, feats[-(step + 2)])
        d = self.final_stage(d)
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        seg_logits = self.seg_head(d)
        if self.use_coral:
            el = feats[-1]
            cl = self.coral_mlp(torch.cat([F.adaptive_avg_pool2d(el, 1).flatten(1), F.adaptive_max_pool2d(el, 1).flatten(1)], dim=1)) + self.coral_bias[None, :]
            return seg_logits, cl
        return seg_logits

class SegExportOnly(nn.Module):
    """Wraps any model to emit pure seg_logits tensor for clean TorchScript/ONNX trace."""
    def __init__(self, inner, has_coral=False):
        super().__init__()
        self.inner = inner
        self.has_coral = has_coral
    def forward(self, x):
        out = self.inner(x)
        return out[0] if self.has_coral else out

def time_forward(fn, x, warmup=BENCH_WARMUP, runs=GPU_BENCH_RUNS, sync_cuda=False):
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(x)
        if sync_cuda: torch.cuda.synchronize()
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = fn(x)
            if sync_cuda: torch.cuda.synchronize()
            times_ms.append(1000.0 * (time.perf_counter() - t0) / x.shape[0])
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.median(arr)), float(np.quantile(arr, 0.95))

# Exact Stage 2 & Stage 7 headline metrics lookup (read-only)
def lookup_s7_metric(bb, var, col):
    sub = df_s7_ens[(df_s7_ens["split"]=="test") & (df_s7_ens["backbone"]==bb) & (df_s7_ens["variant"]==var)]
    return float(sub[col].iloc[0]) if len(sub) > 0 else np.nan

TIERS = [
    {
        "tier_id": "mobilenetv3_segonly", "display_name": "MobileNetV3-Large SegOnly",
        "role": "Edge-Friendly Tier (uncalibrated; recalibrate S3 before clinical triage)",
        "ckpt_path": RUN_DIR / "07_backbone_ablation" / "models" / "mobilenetv3_large_100_SegOnly_s42" / "best.pt",
        "builder": "mobilenetv3", "has_coral": False, "is_calibrated_s3": False,
        "ens3_test_QWK": lookup_s7_metric("mobilenetv3_large_100", "SegOnly", "QWK"),
        "ens3_test_MAE_pp": lookup_s7_metric("mobilenetv3_large_100", "SegOnly", "severity_MAE_pct"),
        "ens3_test_DisDice": lookup_s7_metric("mobilenetv3_large_100", "SegOnly", "lesion_Dice_diseased"),
    },
    {
        "tier_id": "resnet34_segcoral", "display_name": "ResNet-34 V2_SegCORAL",
        "role": "Calibrated Production Reference (locked S2–S4 contracts)",
        "ckpt_path": RUN_DIR / "02_visual_models" / "models" / "V2_SegCORAL_s42" / "best.pt",
        "builder": "resnet34", "has_coral": True, "is_calibrated_s3": True,
        "ens3_test_QWK": lookup_s7_metric("resnet34_stage2_ref", "SegCORAL", "QWK"),
        "ens3_test_MAE_pp": lookup_s7_metric("resnet34_stage2_ref", "SegCORAL", "severity_MAE_pct"),
        "ens3_test_DisDice": lookup_s7_metric("resnet34_stage2_ref", "SegCORAL", "lesion_Dice_diseased"),
    },
    {
        "tier_id": "convnext_tiny_segcoral", "display_name": "ConvNeXt-Tiny SegCORAL",
        "role": "High-Capacity Tier (uncalibrated; recalibrate S3 before clinical triage)",
        "ckpt_path": RUN_DIR / "07_backbone_ablation" / "models" / "convnext_tiny_SegCORAL_s42" / "best.pt",
        "builder": "convnext_tiny", "has_coral": True, "is_calibrated_s3": False,
        "ens3_test_QWK": lookup_s7_metric("convnext_tiny", "SegCORAL", "QWK"),
        "ens3_test_MAE_pp": lookup_s7_metric("convnext_tiny", "SegCORAL", "severity_MAE_pct"),
        "ens3_test_DisDice": lookup_s7_metric("convnext_tiny", "SegCORAL", "lesion_Dice_diseased"),
    },
]

def build_tier_model(tier):
    sd = load_torch_ckpt(tier["ckpt_path"])
    if tier["builder"] == "resnet34":
        return ResNet34UNetCORAL(sd, align_corners=False).eval()
    if tier["builder"] == "mobilenetv3":
        m = GenericUNetCORAL("mobilenetv3_large_100", [128, 64, 48, 24], final_ch=24, use_coral=False)
        m.load_state_dict(sd, strict=True)
        return m.eval()
    if tier["builder"] == "convnext_tiny":
        m = GenericUNetCORAL("convnext_tiny", [256, 128, 64], final_ch=32, use_coral=True)
        m.load_state_dict(sd, strict=True)
        return m.eval()
    raise ValueError(tier["builder"])

bench_rows = []
x_cpu_1 = torch.randn(1, 3, EVAL_SIZE, EVAL_SIZE, dtype=torch.float32)

for tier in TIERS:
    assert tier["ckpt_path"].exists(), f"Missing ckpt: {tier['ckpt_path']}"
    m_cpu = build_tier_model(tier)
    n_params = sum(p.numel() for p in m_cpu.parameters())
    fp32_bytes = int(tier["ckpt_path"].stat().st_size)

    # Save theoretical FP16 state-dict size measurement cleanly
    fp16_bytes = int(sum((p.numel() * (2 if p.is_floating_point() else p.element_size())) for p in m_cpu.state_dict().values()))

    # TorchScript trace (pure seg_logits wrapper for guaranteed CPU/GPU traceability)
    wrap_cpu = SegExportOnly(m_cpu, has_coral=tier["has_coral"]).eval()
    ts_path = EXPORT_DIR / f"{tier['tier_id']}_s42_seg_ts.pt"
    with torch.no_grad():
        ref_out_cpu = wrap_cpu(x_cpu_1)
        traced = torch.jit.trace(wrap_cpu, x_cpu_1, strict=False)
        traced.save(str(ts_path))
        traced_reload = torch.jit.load(str(ts_path), map_location="cpu").eval()
        ts_out_cpu = traced_reload(x_cpu_1)
    ts_max_err = float(torch.max(torch.abs(ref_out_cpu - ts_out_cpu)).item())
    ts_bytes = int(ts_path.stat().st_size)

    # Optional ONNX export & ONNXRuntime parity check (only if packages already installed)
    onnx_status, onnx_bytes, onnx_max_err, ort_cpu_ms = "skipped_pkg_missing", np.nan, np.nan, np.nan
    if HAS_ONNX:
        onnx_path = EXPORT_DIR / f"{tier['tier_id']}_s42_seg.onnx"
        try:
            ek = {"opset_version": 17, "input_names": ["rgb"], "output_names": ["seg_logits"],
                  "dynamic_axes": {"rgb": {0: "batch"}, "seg_logits": {0: "batch"}}}
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                ek["dynamo"] = False
            torch.onnx.export(wrap_cpu, x_cpu_1, str(onnx_path), **ek)
            onnx_bytes = int(onnx_path.stat().st_size)
            onnx_status = "exported"
            if HAS_ORT:
                import onnxruntime as ort
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                ort_out = sess.run(None, {"rgb": x_cpu_1.numpy()})[0]
                onnx_max_err = float(np.max(np.abs(ort_out - ref_out_cpu.numpy())))
                t_ort = []
                for _ in range(3): sess.run(None, {"rgb": x_cpu_1.numpy()})
                for _ in range(CPU_BENCH_RUNS):
                    _t0 = time.perf_counter(); sess.run(None, {"rgb": x_cpu_1.numpy()})
                    t_ort.append(1000.0 * (time.perf_counter() - _t0))
                ort_cpu_ms = float(np.median(t_ort))
                onnx_status = "exported_ort_verified"
        except Exception as e:
            onnx_status = f"failed:{type(e).__name__}"

    # CPU FP32 single-image latency (eager & TorchScript)
    cpu_eager_med, cpu_eager_p95 = time_forward(wrap_cpu, x_cpu_1, warmup=2, runs=CPU_BENCH_RUNS, sync_cuda=False)
    cpu_ts_med,    cpu_ts_p95    = time_forward(traced_reload, x_cpu_1, warmup=2, runs=CPU_BENCH_RUNS, sync_cuda=False)

    # GPU latency (FP32 b1, FP32 b16, AMP FP16 b1, AMP FP16 b16)
    gpu_f32_b1 = gpu_f32_b16 = gpu_amp_b1 = gpu_amp_b16 = np.nan
    if HAS_CUDA:
        wrap_gpu = wrap_cpu.to(DEVICE).eval()
        x_g1  = torch.randn(1,  3, EVAL_SIZE, EVAL_SIZE, device=DEVICE)
        x_g16 = torch.randn(16, 3, EVAL_SIZE, EVAL_SIZE, device=DEVICE)
        gpu_f32_b1,  _ = time_forward(wrap_gpu, x_g1,  warmup=BENCH_WARMUP, runs=GPU_BENCH_RUNS, sync_cuda=True)
        gpu_f32_b16, _ = time_forward(wrap_gpu, x_g16, warmup=BENCH_WARMUP, runs=GPU_BENCH_RUNS, sync_cuda=True)
        gpu_amp_b1,  _ = time_forward(lambda z: torch.amp.autocast("cuda", enabled=True).__enter__() or wrap_gpu(z), x_g1, warmup=0, runs=0) if False else (np.nan, np.nan)
        def run_amp(z):
            with torch.amp.autocast("cuda", enabled=True):
                return wrap_gpu(z)
        gpu_amp_b1,  _ = time_forward(run_amp, x_g1,  warmup=BENCH_WARMUP, runs=GPU_BENCH_RUNS, sync_cuda=True)
        gpu_amp_b16, _ = time_forward(run_amp, x_g16, warmup=BENCH_WARMUP, runs=GPU_BENCH_RUNS, sync_cuda=True)
        del wrap_gpu, x_g1, x_g16

    row = {
        "tier_id": tier["tier_id"], "display_name": tier["display_name"],
        "is_calibrated_s3": tier["is_calibrated_s3"], "role": tier["role"],
        "params_exact": int(n_params), "params_M": round(n_params / 1e6, 3),
        "ckpt_fp32_MB": round(fp32_bytes / 1e6, 2), "state_fp16_MB": round(fp16_bytes / 1e6, 2),
        "torchscript_MB": round(ts_bytes / 1e6, 2), "ts_max_abs_err": round(ts_max_err, 8),
        "onnx_status": onnx_status, "onnx_MB": round(onnx_bytes / 1e6, 2) if np.isfinite(onnx_bytes) else np.nan,
        "onnx_max_abs_err": onnx_max_err, "ort_cpu_b1_ms": ort_cpu_ms,
        "cpu_eager_b1_ms_med": round(cpu_eager_med, 1), "cpu_eager_b1_ms_p95": round(cpu_eager_p95, 1),
        "cpu_ts_b1_ms_med": round(cpu_ts_med, 1), "cpu_ts_b1_ms_p95": round(cpu_ts_p95, 1),
        "gpu_fp32_b1_ms": round(gpu_f32_b1, 2) if np.isfinite(gpu_f32_b1) else np.nan,
        "gpu_fp32_b16_ms_img": round(gpu_f32_b16, 2) if np.isfinite(gpu_f32_b16) else np.nan,
        "gpu_amp16_b1_ms": round(gpu_amp_b1, 2) if np.isfinite(gpu_amp_b1) else np.nan,
        "gpu_amp16_b16_ms_img": round(gpu_amp_b16, 2) if np.isfinite(gpu_amp_b16) else np.nan,
        "est_3seed_4tta_gpu_f32_ms": round(12.0 * gpu_f32_b1, 1) if np.isfinite(gpu_f32_b1) else np.nan,
        "est_3seed_4tta_cpu_ts_s": round(12.0 * cpu_ts_med / 1000.0, 2),
        "ens3_test_QWK": tier["ens3_test_QWK"],
        "ens3_test_MAE_pp": tier["ens3_test_MAE_pp"],
        "ens3_test_DisDice": tier["ens3_test_DisDice"],
    }
    bench_rows.append(row)
    print(f"  {tier['display_name']:26s} | {n_params/1e6:5.2f}M ({row['ckpt_fp32_MB']:6.1f} MB FP32, {row['state_fp16_MB']:5.1f} MB FP16) | "
          f"TS err={ts_max_err:.1e} | CPU_TS b1={cpu_ts_med:6.1f}ms | GPU_AMP b1={row['gpu_amp16_b1_ms']}ms b16={row['gpu_amp16_b16_ms_img']}ms/img | ONNX={onnx_status}")
    del m_cpu, wrap_cpu, traced, traced_reload
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()

df_bench = pd.DataFrame(bench_rows)
df_bench.to_csv(OUT_DIR / "edge_export_benchmark.csv", index=False)

# 5) Write Standalone Deployment Bundle Config + Reusable Module + Non-Blocking Gradio App
print("\n[4/6] WRITING STANDALONE DEPLOYMENT BUNDLE (config + plb_triage_inference.py + app_gradio.py)")
# Exact Stage 4/8 coupling parameters embedded so runtime needs ZERO sensor parquet
gamma_def  = float(s4_sum["coupling_default_gamma"])
p_clim_ref = np.asarray(s4_sum["sensor_schema"]["p_clim_R"], dtype=np.float64)
p_clim_ref /= p_clim_ref.sum()
C_given_R_ref = np.asarray(s4_sum["coupling_matrix_default"], dtype=np.float64)
C_given_R_ref /= C_given_R_ref.sum(axis=1, keepdims=True)
P_joint_ref = p_clim_ref[:, None] * C_given_R_ref
logP = np.log(np.maximum(P_joint_ref, 1e-300))
base_logK_unit = (logP - logP.mean(axis=1, keepdims=True) - logP.mean(axis=0, keepdims=True) + logP.mean()) / gamma_def

bundle_cfg = {
    "bundle_version": "stage9_v1.0",
    "image_version": IMG_VER,
    "dataset_sha256": ds_sha,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "active_calibrated_model": {
        "architecture": s2_winner["winner_arch"],
        "seeds": list(s2_winner["seeds"]),
        "ckpt_dir": str(RUN_DIR / "02_visual_models" / "models"),
        "eval_size": EVAL_SIZE,
        "leaf_channel": int(s6_par["leaf_channel"]),
        "lesion_channel": int(s6_par["lesion_channel"]),
        "tta_mode": str(s6_par["best_tta"]),
        "agg_mode": str(s6_par["best_agg"]),
        "u_scale": float(s6_par["u_scale"]),
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
    },
    "calibration_stage3_M4": {
        "hurdle_mode": "linear_centered_0.5",
        "hurdle_w": float(s3_params["hurdle_params"]["w"]),
        "hurdle_b": float(s3_params["hurdle_params"]["b"]),
        "sigma_mode": str(s6_par["stage3_m4_sig_mode"]),
        "theta0": float(s3_params["cond_theta_raw"][0]),
        "theta1": float(s3_params["cond_theta_raw"][1]),
        "trunc_mode": str(s6_par["stage3_m4_trunc_mode"]),
        "t_df": 4,
        "conformal_q_hat": float(s3_params["conformal_q_hat"]),
        "p_img_train_prior": [float(x) for x in s3_params["p_img_train_prior"]],
    },
    "fusion_stage4_stage8": {
        "gamma_default": gamma_def,
        "base_log_kernel_unit": base_logK_unit.tolist(),
        "p_clim_static_R": p_clim_ref.tolist(),
        "p_clim_aprsep_R": s8_sum["p_clim_aprsep_fit"],
        "p_clim_monthly_R": s8_sum["p_clim_monthly_fit"],
        "note": (
            "Static denominator matches Stage 4 (train_only mean ensemble prob). "
            "Monthly/Apr-Sep denominators use leak-free Stage 8 non_test y_cls counts "
            "(recommend refitting with non_test mean prob for exact estimator matching in future versions)."
        ),
    },
    "triage_policy": {
        "default_lambda_fn_fp": DEFAULT_LAMBDA,
        "entropy_flag_threshold": DEFAULT_ENTROPY_THR,
        "sigma_flag_threshold_pp": DEFAULT_SIGMA_THR,
        "action_labels": {
            "0": "A0: Monitor / No Spray",
            "1": "A1: Field Scout / Preventive Check",
            "2": "A2: Urgent Curative / Spray Advisory",
        },
        "qc_train_bounds_99pct": qc_bounds,
    },
    "known_field_limitations": [
        "Images and weather stations are strictly unlinked cohorts; weather fusion has not been validated on paired in-situ field outbreaks.",
        "Stage 6 stress tests revealed sharp sensitivity to severe white-balance drift (L3 QWK=0.505, HFP=40.8%) and L3 JPEG compression (QWK=0.602, HFP=38.8%).",
        "Under random leaf occlusion, Stage 3 conformal 90% coverage collapses from 0.912 to 0.281 even while QWK stays 0.889; QC pre-filter cannot detect all occlusions.",
        "Stage 3-4 calibration parameters are locked strictly to ResNet-34 V2_SegCORAL. MobileNetV3-Large and ConvNeXt-Tiny require dedicated Stage 3 recalibration before calibrated probability triage.",
        "Cost ratios (lambda) are illustrative asymmetric operational weights, not calibrated monetary currency values.",
    ],
}
BUNDLE_CFG_PATH = OUT_DIR / "deployment_bundle_config.json"
BUNDLE_CFG_PATH.write_text(json.dumps(bundle_cfg, indent=2), encoding="utf-8")

# Standalone Python inference module
INFER_PY = r'''"""
Standalone Potato Late Blight Calibrated Triage Inference Module (Stage 9)
Exact parity with sealed Stages 2 (V2_SegCORAL 3-seed + 4x hv TTA),
3 (M4_ZI_HeteroThresh_T4 with linear_centered_0.5 hurdle + exp_quad sigma + trunc_0_inf),
4/8 (exact IPF Bayesian weather fusion with Static / Apr-Sep / Monthly denominators),
and 8 (asymmetric 3-tier Bayes action + entropy/sigma scouting triage).
"""
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import t as student_t
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4plus"]
MONTH_ABBR = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

def solve_ipf(p_row, p_col, kernel, max_iter=3000, tol=1e-13):
    K = np.maximum(np.asarray(kernel, dtype=np.float64), 1e-300)
    r = np.maximum(np.asarray(p_row, dtype=np.float64), 1e-15); r /= r.sum()
    c = np.maximum(np.asarray(p_col, dtype=np.float64), 1e-15); c /= c.sum()
    P = K.copy()
    for _ in range(max_iter):
        P *= (r[:, None] / np.maximum(P.sum(axis=1, keepdims=True), 1e-300))
        P *= (c[None, :] / np.maximum(P.sum(axis=0, keepdims=True), 1e-300))
        if max(np.max(np.abs(P.sum(axis=1) - r)), np.max(np.abs(P.sum(axis=0) - c))) < tol:
            break
    return P / P.sum()

def build_3tier_cost_matrix(lam=10.0):
    L = np.zeros((3, 5), dtype=np.float64)
    L[1, 0] = 1.0; L[2, 0] = 2.0; L[2, 1] = 1.0
    L[0, 1] = 0.50 * lam
    L[0, 2] = 1.50 * lam; L[1, 2] = 0.75 * lam
    L[0, 3] = 2.50 * lam; L[1, 3] = 1.25 * lam
    L[0, 4] = 2.50 * lam; L[1, 4] = 1.25 * lam
    return L

class _ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class _UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.conv = _ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        return self.conv(torch.cat([x, skip], dim=1))

class _ResNet34UNetCORAL(nn.Module):
    def __init__(self, sd, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        base = tv_models.resnet34(weights=None)
        self.enc0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool = base.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.up4 = _UpBlock(sd["up4.conv.block.0.weight"].shape[1], sd["up4.conv.block.0.weight"].shape[0], align_corners)
        self.up3 = _UpBlock(sd["up3.conv.block.0.weight"].shape[1], sd["up3.conv.block.0.weight"].shape[0], align_corners)
        self.up2 = _UpBlock(sd["up2.conv.block.0.weight"].shape[1], sd["up2.conv.block.0.weight"].shape[0], align_corners)
        self.up1 = _UpBlock(sd["up1.conv.block.0.weight"].shape[1], sd["up1.conv.block.0.weight"].shape[0], align_corners)
        self.final_up = nn.Sequential(
            _ConvBlock(sd["final_up.0.block.0.weight"].shape[1], sd["final_up.0.block.0.weight"].shape[0]),
            nn.Conv2d(sd["final_up.0.block.0.weight"].shape[0], sd["final_up.1.weight"].shape[0], 1),
        )
        c_in, c_hid = sd["coral_mlp.1.weight"].shape[1], sd["coral_mlp.1.weight"].shape[0]
        self.coral_mlp = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(c_in, c_hid), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(c_hid, 1, bias=("coral_mlp.4.bias" in sd)),
        )
        self.coral_bias = nn.Parameter(torch.zeros(sd["coral_bias"].shape[0]))
        self.load_state_dict(sd, strict=True)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d1 = self.up1(self.up2(self.up3(self.up4(e4, e3), e2), e1), e0)
        d1_up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        seg_logits = self.final_up(d1_up)
        gp_avg = F.adaptive_avg_pool2d(e4, 1).flatten(1)
        gp_max = F.adaptive_max_pool2d(e4, 1).flatten(1)
        coral_logits = self.coral_mlp(torch.cat([gp_avg, gp_max], dim=1)) + self.coral_bias[None, :]
        return seg_logits, coral_logits

class PLBTriagePipeline:
    def __init__(self, config_path, device=None, load_models=True):
        self.cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        mc = self.cfg["active_calibrated_model"]
        self.eval_size = int(mc["eval_size"])
        self.leaf_ch = int(mc["leaf_channel"])
        self.les_ch = int(mc["lesion_channel"])
        self.u_scale = float(mc["u_scale"])
        self.mean = np.array(mc["imagenet_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(mc["imagenet_std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.models = []
        if load_models:
            ckpt_dir = Path(mc["ckpt_dir"])
            arch = mc["architecture"]
            for s in mc["seeds"]:
                cp = ckpt_dir / f"{arch}_s{s}" / "best.pt"
                obj = torch.load(cp, map_location="cpu", weights_only=False)
                sd = obj["state_dict"] if (isinstance(obj, dict) and "state_dict" in obj) else obj
                self.models.append(_ResNet34UNetCORAL(sd, align_corners=False).to(self.device).eval())

        fc = self.cfg["fusion_stage4_stage8"]
        self._gamma = float(fc["gamma_default"])
        self._logK = np.asarray(fc["base_log_kernel_unit"], dtype=np.float64)
        self._p_img = np.asarray(self.cfg["calibration_stage3_M4"]["p_img_train_prior"], dtype=np.float64)
        self._p_img /= self._p_img.sum()
        self._p_static = np.asarray(fc["p_clim_static_R"], dtype=np.float64)
        self._p_aprsep = np.asarray(fc["p_clim_aprsep_R"], dtype=np.float64)
        self._p_monthly = {k: np.asarray(v, dtype=np.float64) for k, v in fc["p_clim_monthly_R"].items()}
        self._rgc_cache = {}

    def _get_coupling(self, denom_mode="monthly", month=8):
        if denom_mode == "static":
            key = ("static", 0); p_den = self._p_static
        elif denom_mode == "apr_sep":
            key = ("apr_sep", 0); p_den = self._p_aprsep
        else:
            m_key = MONTH_ABBR[int(month)]
            key = ("monthly", m_key); p_den = self._p_monthly[m_key]
        if key not in self._rgc_cache:
            Pj = solve_ipf(p_den, self._p_img, np.exp(self._gamma * self._logK))
            Rgc = (Pj / np.maximum(Pj.sum(axis=0, keepdims=True), 1e-15)).T
            self._rgc_cache[key] = (p_den, Rgc)
        return self._rgc_cache[key]

    def qc_check(self, img_u8):
        arr = img_u8.astype(np.float32) / 255.0
        luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        feats = {
            "mean_luma": float(luma.mean()),
            "r_over_g": float(arr[..., 0].mean() / (arr[..., 1].mean() + 1e-6)),
            "b_over_g": float(arr[..., 2].mean() / (arr[..., 1].mean() + 1e-6)),
            "hi_sat_frac": float(np.mean(np.max(arr, axis=2) >= 0.98)),
            "lo_clip_frac": float(np.mean(np.max(arr, axis=2) <= 0.05)),
            "laplacian_var": float(np.var(np.diff(luma, axis=0)) + np.var(np.diff(luma, axis=1))),
        }
        b = self.cfg["triage_policy"]["qc_train_bounds_99pct"]
        flags = []
        if feats["r_over_g"] < b["r_over_g"][0] or feats["r_over_g"] > b["r_over_g"][1]: flags.append("WB_RG_SHIFT")
        if feats["b_over_g"] < b["b_over_g"][0] or feats["b_over_g"] > b["b_over_g"][1]: flags.append("WB_BG_SHIFT")
        if feats["hi_sat_frac"] > b["hi_sat_frac"][1] or feats["mean_luma"] > b["mean_luma"][1]: flags.append("OVEREXPOSURE_GLARE")
        if feats["mean_luma"] < b["mean_luma"][0] or feats["lo_clip_frac"] > b["lo_clip_frac"][1]: flags.append("UNDEREXPOSURE_SHADOW")
        if feats["laplacian_var"] < b["laplacian_var"][0]: flags.append("LOW_SHARPNESS_BLUR")
        return flags, feats

    def calibrate_m4(self, s_pred, maxp, u_thresh):
        c3 = self.cfg["calibration_stage3_M4"]
        s = np.asarray(s_pred, dtype=np.float64)
        mp = np.asarray(maxp, dtype=np.float64)
        u = np.maximum(np.asarray(u_thresh, dtype=np.float64), 0.0)
        p_dis = expit(float(c3["hurdle_w"]) * (mp - 0.5) + float(c3["hurdle_b"]))
        p_c0 = 1.0 - p_dis
        t0, t1 = float(c3["theta0"]), float(c3["theta1"])
        sigma = np.clip(np.sqrt(np.exp(2.0 * t0) + (np.exp(t1) * u) ** 2), 1e-4, 100.0)
        df = int(c3["t_df"])
        f0 = student_t.cdf((0.0 - s) / sigma, df=df)
        f10 = student_t.cdf((10.0 - s) / sigma, df=df)
        f20 = student_t.cdf((20.0 - s) / sigma, df=df)
        f30 = student_t.cdf((30.0 - s) / sigma, df=df)
        Z = np.maximum(1.0 - f0, 1e-12)
        cond = np.clip(np.stack([(f10 - f0)/Z, (f20 - f10)/Z, (f30 - f20)/Z, (1.0 - f30)/Z], axis=1), 0.0, 1.0)
        cond /= np.maximum(cond.sum(axis=1, keepdims=True), 1e-12)
        P = np.column_stack([p_c0, p_dis[:, None] * cond])
        P /= np.sum(P, axis=1, keepdims=True)
        q_hat = float(c3["conformal_q_hat"])
        ci_lo = np.maximum(0.0, s - q_hat * sigma)
        ci_hi = np.minimum(100.0, s + q_hat * sigma)
        return P, sigma, p_dis, ci_lo, ci_hi

    def fuse_weather(self, p_vis, p_env, denom_mode="monthly", month=8):
        p_den, Rgc = self._get_coupling(denom_mode=denom_mode, month=month)
        pv = np.asarray(p_vis, dtype=np.float64)
        pw = np.asarray(p_env, dtype=np.float64)
        if pw.ndim == 1: pw = np.broadcast_to(pw[None, :], (pv.shape[0], 3))
        lik = (pw / np.maximum(p_den[None, :], 1e-15)) @ Rgc.T
        un = pv * lik
        Z = un.sum(axis=1, keepdims=True)
        return np.where(Z > 0, un / Z, pv)

    @torch.no_grad()
    def predict_seg_batch(self, imgs_u8):
        N = imgs_u8.shape[0]
        x = (imgs_u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - self.mean) / self.std
        xt = torch.from_numpy(x)
        acc = np.zeros((N, 2, self.eval_size, self.eval_size), dtype=np.float32)
        denom = float(len(self.models) * 4)
        for start in range(0, N, 32):
            xb = xt[start:start + 32].to(self.device)
            views = [(xb, None), (torch.flip(xb, [3]), [3]), (torch.flip(xb, [2]), [2]), (torch.flip(xb, [2, 3]), [2, 3])]
            bs = torch.zeros((xb.shape[0], 2, self.eval_size, self.eval_size), device=self.device, dtype=torch.float32)
            for mdl in self.models:
                for xv, inv in views:
                    sl, _ = mdl(xv)
                    sp = torch.sigmoid(sl)
                    if inv is not None: sp = torch.flip(sp, inv)
                    bs += sp
            acc[start:start + 32] = (bs / denom).cpu().numpy()
        p_lf, p_ls = acc[:, self.leaf_ch], acc[:, self.les_ch]
        lf_b = (p_lf >= 0.5)
        ls_b = (p_ls >= 0.5) & lf_b
        la = lf_b.sum(axis=(1, 2))
        s_pred = np.where(la > 0, 100.0 * ls_b.sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
        s_lo = np.where(la > 0, 100.0 * ((p_ls >= 0.65) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
        s_hi = np.where(la > 0, 100.0 * ((p_ls >= 0.35) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
        u_th = self.u_scale * np.abs(s_hi - s_lo)
        maxp = np.where(la > 0, (p_ls * lf_b).reshape(N, -1).max(axis=1), 0.0)
        return s_pred, maxp, u_th, lf_b, ls_b

    def predict_single(self, image_input, weather_probs=None, month=8, denom_mode="monthly", lam=10.0):
        if isinstance(image_input, (str, Path)):
            im = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            im = image_input.convert("RGB")
        else:
            im = Image.fromarray(np.asarray(image_input, dtype=np.uint8)).convert("RGB")
        if im.size != (self.eval_size, self.eval_size):
            im = im.resize((self.eval_size, self.eval_size), RESAMPLE_BILINEAR)
        arr = np.array(im, dtype=np.uint8)
        qc_fl, qc_ft = self.qc_check(arr)
        s_pred, maxp, u_th, lf_b, ls_b = self.predict_seg_batch(arr[None])
        P_m4, sig, p_dis, ci_lo, ci_hi = self.calibrate_m4(s_pred, maxp, u_th)
        p_vis = P_m4[0]
        if weather_probs is not None:
            pw = np.asarray(weather_probs, dtype=np.float64)
            pw = np.clip(pw, 1e-6, 1.0); pw /= pw.sum()
            p_final = self.fuse_weather(P_m4, pw, denom_mode=denom_mode, month=month)[0]
        else:
            p_final = p_vis.copy()
        ent = float(-np.sum(np.clip(p_final, 1e-12, 1.0) * np.log(np.clip(p_final, 1e-12, 1.0))))
        L = build_3tier_cost_matrix(lam=float(lam))
        act = int(np.argmin(L @ p_final))
        tp = self.cfg["triage_policy"]
        reasons = list(qc_fl)
        if ent >= float(tp["entropy_flag_threshold"]): reasons.append("HIGH_ENTROPY")
        if float(sig[0]) >= float(tp["sigma_flag_threshold_pp"]): reasons.append("HIGH_SIGMA_UNCERT")
        scout_flag = (len(reasons) > 0)
        return {
            "severity_pct": round(float(s_pred[0]), 2),
            "conformal_90_ci_pct": [round(float(ci_lo[0]), 2), round(float(ci_hi[0]), 2)],
            "sigma_pred_pp": round(float(sig[0]), 3),
            "p_diseased": round(float(p_dis[0]), 4),
            "entropy_fused": round(ent, 4),
            "pred_class_vis": CLASS_NAMES[int(np.argmax(p_vis))],
            "pred_class_final": CLASS_NAMES[int(np.argmax(p_final))],
            "p_vis": {c: round(float(p_vis[i]), 4) for i, c in enumerate(CLASS_NAMES)},
            "p_final": {c: round(float(p_final[i]), 4) for i, c in enumerate(CLASS_NAMES)},
            "action_id": act,
            "action_label": tp["action_labels"][str(act)],
            "scout_flag": scout_flag,
            "flag_reasons": reasons,
            "qc_features": qc_ft,
            "leaf_mask": lf_b[0],
            "lesion_mask": ls_b[0],
            "image_256": arr,
        }
'''
(OUT_DIR / "plb_triage_inference.py").write_text(INFER_PY, encoding="utf-8")

# Non-blocking standalone Gradio app script (run manually via: python app_gradio.py)
GRADIO_PY = r'''"""
Standalone Interactive Demo UI for Potato Late Blight Calibrated Triage (Stage 9).
Launch manually (outside automated notebooks):
    pip install gradio && python app_gradio.py
"""
from pathlib import Path
import numpy as np
import gradio as gr
from plb_triage_inference import PLBTriagePipeline

HERE = Path(__file__).resolve().parent
PIPE = PLBTriagePipeline(HERE / "deployment_bundle_config.json", load_models=True)
MONTH_MAP = {"Jan":1,"Feb":2,"Mar":3,"Apr":4,"May":5,"Jun":6,"Jul":7,"Aug":8,"Sep":9,"Oct":10,"Nov":11,"Dec":12}

def run_triage(img, use_weather, month_name, denom_mode, p_low, p_mod, p_high, lam):
    if img is None:
        return None, "Please upload a potato leaf RGB image.", {}, {}
    wp = [p_low, p_mod, p_high] if use_weather else None
    res = PIPE.predict_single(img, weather_probs=wp, month=MONTH_MAP[month_name], denom_mode=denom_mode, lam=lam)
    overlay = res["image_256"].copy().astype(np.float32)
    ls = res["lesion_mask"]
    overlay[ls, 0] = 0.45 * overlay[ls, 0] + 0.55 * 255.0
    overlay[ls, 1] = 0.45 * overlay[ls, 1] + 0.55 * 45.0
    overlay[ls, 2] = 0.45 * overlay[ls, 2] + 0.55 * 45.0
    badge = "FLAG: HUMAN SCOUT RECOMMENDED" if res["scout_flag"] else "AUTO-ADVISORY OK"
    txt = (
        f"### {badge}\n"
        f"- **Severity:** {res['severity_pct']:.2f}% (90% CI: {res['conformal_90_ci_pct'][0]:.1f}–{res['conformal_90_ci_pct'][1]:.1f}%, σ={res['sigma_pred_pp']:.2f} pp)\n"
        f"- **Class (Visual → Final):** {res['pred_class_vis']} → **{res['pred_class_final']}** | Entropy={res['entropy_fused']:.3f}\n"
        f"- **Recommended Action (λ={lam:.0f}, illustrative):** {res['action_label']}\n"
        f"- **Flags:** {', '.join(res['flag_reasons']) if res['flag_reasons'] else 'None'}\n"
        f"- *Note:* Unlinked image+weather cohorts; verify severe color casts or occlusions manually."
    )
    return overlay.astype(np.uint8), txt, res["p_vis"], res["p_final"]

with gr.Blocks(title="PLB Calibrated Multimodal Triage (Research Prototype)") as demo:
    gr.Markdown("# Potato Late Blight — Calibrated Multimodal Triage Prototype\n*Research prototype (ResNet-34 V2_SegCORAL + Stage 3 M4 + Exact IPF Fusion)*")
    with gr.Row():
        with gr.Column():
            in_img = gr.Image(type="numpy", label="Upload Leaf RGB Image")
            use_w = gr.Checkbox(value=True, label="Enable Weather-Risk Bayesian Fusion")
            month = gr.Dropdown(list(MONTH_MAP.keys()), value="Sep", label="Calendar Month")
            dmode = gr.Radio(["monthly", "apr_sep", "static"], value="monthly", label="Climatology Denominator")
            p0 = gr.Slider(0, 1, value=0.10, step=0.01, label="Weather P(Low Risk)")
            p1 = gr.Slider(0, 1, value=0.25, step=0.01, label="Weather P(Moderate Risk)")
            p2 = gr.Slider(0, 1, value=0.65, step=0.01, label="Weather P(High Risk)")
            lam = gr.Slider(1, 20, value=10, step=1, label="Illustrative Penalty λ = C_FN / C_FP")
            btn = gr.Button("Analyze Leaf", variant="primary")
        with gr.Column():
            out_ov = gr.Image(label="Predicted Lesion Overlay (Red)")
            out_md = gr.Markdown()
            out_pv = gr.Label(num_top_classes=5, label="Visual Calibrated PMF (M4)")
            out_pf = gr.Label(num_top_classes=5, label="Weather-Fused PMF (M4+W)")
    btn.click(run_triage, [in_img, use_w, month, dmode, p0, p1, p2, lam], [out_ov, out_md, out_pv, out_pf])

if __name__ == "__main__":
    demo.launch()
'''
(OUT_DIR / "app_gradio.py").write_text(GRADIO_PY, encoding="utf-8")

# 6) End-to-End Parity Verification + 4 Curated Demo Triage Cards
print("\n[5/6] VERIFYING STANDALONE plb_triage_inference.py ON ALL 106 LOCKED TEST IMAGES")
import sys
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import plb_triage_inference as pti
importlib.reload(pti)

pipe = pti.PLBTriagePipeline(BUNDLE_CFG_PATH, device=DEVICE, load_models=True)
s_p_all, mp_all, u_all, _, _ = pipe.predict_seg_batch(tst_imgs)
P_m4_all, sig_all, pdis_all, lo_all, hi_all = pipe.calibrate_m4(s_p_all, mp_all, u_all)

df_cal_tst = df_tst_m[["image_id"]].merge(df_s3_cal[df_s3_cal["split"]=="test"], on="image_id", how="left")
ref_P = df_cal_tst[CAL_P_COLS].astype(float).values
mean_abs_dP = float(np.mean(np.abs(P_m4_all - ref_P)))
max_abs_dP  = float(np.max(np.abs(P_m4_all - ref_P)))
w_p99 = np.asarray(s4_sum["selected_weather_quantiles"]["P99_Extreme"]["P_R"], dtype=np.float64)
Pf_99 = pipe.fuse_weather(P_m4_all, w_p99, denom_mode="static")
flip_99 = 100.0 * float(np.mean(np.argmax(Pf_99, axis=1) != np.argmax(P_m4_all, axis=1)))
print(f"  Standalone module parity (n=106 test): mean|dP|={mean_abs_dP:.6f}, max|dP|={max_abs_dP:.6f} | P99 flip={flip_99:.2f}% (ref 3.77%)")
assert mean_abs_dP < 5e-4 and abs(flip_99 - 3.77) < 0.05, "Standalone module parity check failed!"

# Select 4 illustrative demo cards from Locked Test
y_tst = df_tst_m["severity_idx"].astype(int).values
s_tst = df_tst_m["s_gt"].astype(float).values
nb_tst = df_tst_m["near_boundary"].astype(bool).values

idx_c0 = int(np.where((y_tst == 0) & (np.argmax(P_m4_all, axis=1) == 0))[0][0])
idx_c23 = int(np.where((y_tst >= 2) & (y_tst <= 3) & (s_tst >= 14.0) & (s_tst <= 26.0) & (np.argmax(P_m4_all, axis=1) == y_tst))[0][0])
nb_cands = np.where(nb_tst & (y_tst >= 1))[0]
idx_nb = int(nb_cands[np.argmax(sig_all[nb_cands])]) if len(nb_cands) > 0 else int(np.argmax(sig_all))
idx_wb = idx_c23

demo_specs = [
    ("Card 1: Clean Healthy Leaf (C0)",             idx_c0,  "clean",               0, [0.10, 0.25, 0.65], "monthly", 9),
    ("Card 2: Clear Diseased Leaf (C2/C3)",         idx_c23, "clean",               0, [0.10, 0.25, 0.65], "monthly", 9),
    ("Card 3: Near-Boundary Uncertain Leaf",        idx_nb,  "clean",               0, [0.10, 0.25, 0.65], "monthly", 9),
    ("Card 4: Severe Field WB-Drift (L3 Stress)",   idx_wb,  "white_balance_drift", 3, [0.05, 0.20, 0.75], "monthly", 9),
]
demo_outputs = []
demo_imgs_and_res = []
for title, ii, fam, lv, w_prob, dmode, mon in demo_specs:
    im_in = apply_s6_corruption(tst_imgs[ii], tst_leaves[ii], fam, lv, tst_uids[ii])
    res = pipe.predict_single(im_in, weather_probs=w_prob, month=mon, denom_mode=dmode, lam=DEFAULT_LAMBDA)
    rec = {k: v for k, v in res.items() if k not in ("leaf_mask", "lesion_mask", "image_256")}
    rec.update({"card_title": title, "image_id": tst_uids[ii], "true_class": CLASS_NAMES[int(y_tst[ii])],
                "true_severity_pct": round(float(s_tst[ii]), 2), "corruption": f"{fam}_L{lv}",
                "weather_probs_input": w_prob, "month": MONTH_ABBR[mon], "denom_mode": dmode})
    demo_outputs.append(rec)
    demo_imgs_and_res.append((title, rec, res, tst_lesions[ii]))
    print(f"  {title:42s} | GT={CLASS_NAMES[y_tst[ii]]}({s_tst[ii]:.1f}%) | Pred={res['pred_class_vis']}->{res['pred_class_final']} "
          f"| S={res['severity_pct']:.1f}% CI={res['conformal_90_ci_pct']} | Flag={res['scout_flag']} {res['flag_reasons']}")

(OUT_DIR / "demo_cases_output.json").write_text(json.dumps(demo_outputs, indent=2), encoding="utf-8")

# 7) Publication-Ready Figures (300 DPI) + Final Stage 9 Manifest
print("\n[6/6] GENERATING 3 PUBLICATION-READY FIGURES & STAGE 9 MANIFEST")
plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})

# Fig 9.1 — Edge Deployment Pareto: Accuracy vs Size & Latency (CPU TorchScript vs GPU AMP FP16)
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
t_cols = {"mobilenetv3_segonly": "#3b9a7c", "resnet34_segcoral": "#2b5c8f", "convnext_tiny_segcoral": "#7c4d9f"}
for _, r in df_bench.iterrows():
    c = t_cols[r["tier_id"]]
    lbl = r["display_name"].replace(" ", "\n", 1)
    axes[0].scatter(r["ckpt_fp32_MB"], r["ens3_test_QWK"], s=140, c=c, edgecolors="white", lw=1.0)
    axes[0].annotate(lbl, (r["ckpt_fp32_MB"], r["ens3_test_QWK"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.6)
    axes[1].scatter(r["cpu_ts_b1_ms_med"], r["ens3_test_MAE_pp"], s=140, c=c, edgecolors="white", lw=1.0)
    axes[1].annotate(lbl, (r["cpu_ts_b1_ms_med"], r["ens3_test_MAE_pp"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.6)
axes[0].set_xlabel("Single-Checkpoint FP32 Size (MB)"); axes[0].set_ylabel("3-Seed Ensemble Test QWK")
axes[0].set_title("(A) QWK vs Checkpoint Footprint", fontweight="bold"); axes[0].set_ylim(0.988, 0.997); axes[0].grid(alpha=0.22)
axes[1].set_xlabel("CPU TorchScript b=1 Latency (ms/img)"); axes[1].set_ylabel("3-Seed Ensemble Test Sev MAE (pp)")
axes[1].set_title("(B) Severity MAE vs CPU Edge Latency", fontweight="bold"); axes[1].grid(alpha=0.22)

x = np.arange(len(df_bench))
w = 0.36
axes[2].bar(x - w/2, df_bench["ckpt_fp32_MB"], w, color="#8c96a0", label="FP32 Checkpoint (MB)")
axes[2].bar(x + w/2, df_bench["state_fp16_MB"], w, color="#2b5c8f", label="FP16 Weights (MB)")
for i, r in df_bench.iterrows():
    axes[2].text(i - w/2, r["ckpt_fp32_MB"] + 2.0, f"{r['ckpt_fp32_MB']:.0f}", ha="center", fontsize=7.6)
    axes[2].text(i + w/2, r["state_fp16_MB"] + 2.0, f"{r['state_fp16_MB']:.0f}", ha="center", fontsize=7.6)
axes[2].set_xticks(x); axes[2].set_xticklabels(["MobileNetV3\nSegOnly", "ResNet-34*\nSegCORAL", "ConvNeXt-Tiny\nSegCORAL"], fontsize=8.2)
axes[2].set_ylabel("Model Size (MB)"); axes[2].set_title("(C) FP32 vs FP16 Footprint (*S3 Calibrated)", fontweight="bold")
axes[2].legend(frameon=False, fontsize=8.0); axes[2].grid(axis="y", alpha=0.22)
fig.suptitle("Stage 9: Multi-Tier Edge Export Benchmark & Size/Latency Pareto (Single-Model s42 Export Timing)", y=1.02, fontsize=11.3, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig9_1_edge_pareto_latency.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 9.2 — 4 Curated Multimodal Triage Prototype Cards
fig, axes = plt.subplots(4, 3, figsize=(13.6, 12.6), gridspec_kw={"width_ratios": [1.0, 1.35, 1.25]})
for row_i, (title, rec, res, gt_ls_mask) in enumerate(demo_imgs_and_res):
    ax0, ax1, ax2 = axes[row_i]
    ax0.imshow(res["image_256"])
    ax0.contour(gt_ls_mask.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=0.9)
    ax0.contour(res["lesion_mask"].astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=0.9, linestyles="--")
    ax0.set_title(f"{title}\nCyan=GT | Red dashed=Pred", fontsize=8.6, fontweight="bold")
    ax0.axis("off")

    xc = np.arange(5)
    pv = [rec["p_vis"][c] for c in CLASS_NAMES]
    pf = [rec["p_final"][c] for c in CLASS_NAMES]
    ax1.bar(xc - 0.18, pv, 0.34, color="#2b5c8f", label="M4 Visual Calibrated")
    ax1.bar(xc + 0.18, pf, 0.34, color="#3b9a7c", label="M4+W (Sep Monthly)")
    ax1.set_xticks(xc); ax1.set_xticklabels(CLASS_NAMES); ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Probability"); ax1.grid(axis="y", alpha=0.22)
    ax1.set_title(f"GT={rec['true_class']} ({rec['true_severity_pct']:.1f}%) | Pred={rec['pred_class_vis']}→{rec['pred_class_final']}", fontsize=8.6)
    if row_i == 0: ax1.legend(frameon=False, fontsize=7.8, loc="upper right")

    ax2.axis("off")
    box_col = "#fdeaea" if rec["scout_flag"] else "#eaf7f0"
    edge_col = "#c73e3a" if rec["scout_flag"] else "#3b9a7c"
    status = "FLAG: HUMAN SCOUT" if rec["scout_flag"] else "AUTO-ADVISORY OK"
    txt = (
        f"{status}\n"
        f"──────────────────────────\n"
        f"Severity : {rec['severity_pct']:.2f}% (GT {rec['true_severity_pct']:.2f}%)\n"
        f"90% CI   : [{rec['conformal_90_ci_pct'][0]:.1f}%, {rec['conformal_90_ci_pct'][1]:.1f}%] (σ={rec['sigma_pred_pp']:.2f} pp)\n"
        f"Entropy  : {rec['entropy_fused']:.3f} | P(dis)={rec['p_diseased']:.3f}\n"
        f"Action   : {rec['action_label']}\n"
        f"Flags    : {', '.join(rec['flag_reasons']) if rec['flag_reasons'] else 'None'}"
    )
    ax2.text(0.03, 0.50, txt, va="center", ha="left", fontsize=8.3, family="monospace",
             bbox=dict(boxstyle="round,pad=0.6", facecolor=box_col, edgecolor=edge_col, lw=1.6))
fig.suptitle("Stage 9: End-to-End Calibrated Multimodal Triage Prototype Cards (ResNet-34 V2_SegCORAL + Exact IPF, λ=10)", y=1.005, fontsize=11.4, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig9_2_triage_demo_cards.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 9.3 — Zero-Cost Train-Only Image-QC Pre-Filter Detection Audit
fig, ax = plt.subplots(figsize=(11.5, 4.3))
qc_plot = df_qc_audit[df_qc_audit["level"].isin([0, 2, 3])].reset_index(drop=True)
x = np.arange(len(qc_plot))
bars = ax.bar(x, qc_plot["flag_any_pct"], color=["#3b9a7c" if lv==0 else ("#e07a22" if lv==2 else "#c73e3a") for lv in qc_plot["level"]], alpha=0.88)
for b, v in zip(bars, qc_plot["flag_any_pct"]):
    ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7.6)
ax.set_xticks(x); ax.set_xticklabels(qc_plot["condition"], rotation=32, ha="right", fontsize=8.1)
ax.set_ylabel("% Locked Test Images Flagged"); ax.set_ylim(0, 112)
ax.set_title("Stage 9: Zero-Cost Train-Only Image-QC Pre-Filter Detection Rate (Clean + L2/L3 Corruptions)", fontweight="bold")
ax.grid(axis="y", alpha=0.22)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig9_3_qc_prefilter_audit.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Final Stage 9 summary manifest + full Phase 2 extension index
artifacts = sorted([p for p in OUT_DIR.rglob("*") if p.is_file() and p.suffix not in (".pt", ".onnx")])
export_inv = [{"rel_path": str(p.relative_to(OUT_DIR)), "bytes": int(p.stat().st_size)} for p in sorted(EXPORT_DIR.rglob("*")) if p.is_file()]
stage9_summary = {
    "stage": "09_deploy_demo", "image_version": IMG_VER, "dataset_sha256": ds_sha,
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "runtime_sec": round(time.time() - t_stage_start, 2),
    "device": str(DEVICE), "gpu_name": gpu_name,
    "optional_packages": {"onnx": HAS_ONNX, "onnxruntime": HAS_ORT, "gradio": HAS_GRADIO},
    "standalone_parity_test_n106": {
        "mean_abs_dP_vs_stage3": mean_abs_dP, "max_abs_dP_vs_stage3": max_abs_dP,
        "p99_flip_pct": flip_99, "p99_flip_ref_pct": 3.77,
    },
    "edge_benchmark": bench_rows,
    "exports_inventory": export_inv,
    "qc_clean_false_flag_pct": float(df_qc_audit.loc[df_qc_audit["condition"]=="clean", "flag_any_pct"].iloc[0]),
    "qc_wb_L3_detection_pct": float(df_qc_audit.loc[df_qc_audit["condition"]=="white_balance_drift_L3", "flag_any_pct"].iloc[0]),
    "qc_occ_L3_detection_pct": float(df_qc_audit.loc[df_qc_audit["condition"]=="random_occlusion_L3", "flag_any_pct"].iloc[0]),
    "demo_cards": demo_outputs,
    "phase2_extensions_completed": ["06_robustness_stress", "07_backbone_ablation", "08_monthly_fusion_utility", "09_deploy_demo"],
    "artifact_sha256": {str(p.relative_to(OUT_DIR)): sha256_file(p) for p in artifacts},
}
(OUT_DIR / "stage9_summary.json").write_text(json.dumps(stage9_summary, indent=2), encoding="utf-8")

print("\n" + "=" * 90)
print(f"STAGE 9 COMPLETE in {time.time() - t_stage_start:.1f}s | {len(export_inv)} exports + {len(artifacts)} artifacts saved to:")
print(f"  {OUT_DIR}")
print("  Read-only dirs (frozen_sensor/, data_registry/, 01_..08_) were NOT modified.")
print("  ALL PHASE 2 EXTENSIONS (STAGES 6–9) ARE NOW COMPLETE!")
print("=" * 90)

"""
# **`Extra  ::  #2 (Stage 8 mean_p estimator alignment) and #3 (MobileNetV3-Large SegOnly 3-seed Stage 3 recalibration + end-to-end edge comparison)`**
"""

# ==============================================================================
# STAGE 9B — ESTIMATOR-ALIGNED MONTHLY PRIORS & MOBILENETV3 EDGE RECALIBRATION
# Notebook: 02_plb_phase2_extensions_stages6_9_v1.ipynb
# Outputs : /content/drive/MyDrive/2nd Phase PLB Workspace/runs/{active_image_version}/09b_alignment_edge_cal/
# Tasks   : (#2) Align Stage 8 monthly/Apr-Sep denominators to Stage 4's soft mean_p estimator
#           (#3) Fit Stage 3 M4_ZI_HeteroThresh_T4 on MobileNetV3-Large SegOnly (3-seed, 4x hv TTA)
#                strictly via 5-fold OOF on valid (zero test leakage, zero train memorization)
#                + apples-to-apples Clean / L2 / L3 stress, fusion & cost comparison vs ResNet-34
# Rules   : Single-cell copy-safe | Auto-mounts Drive | Version-agnostic | Zero upstream mutation
# ==============================================================================
import os
import io
import gc
import json
import time
import math
import shutil
import hashlib
import tarfile
import inspect
import warnings
from pathlib import Path
from datetime import datetime, timezone

import yaml
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import t as student_t, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------ USER SWITCHES ---------------------------------
EVAL_SIZE          = 256
MBV3_SEEDS         = [42, 102, 202]
MC_DRAWS_PER_MONTH = 40
MC_DRAWS_OVERALL   = 40
BOOTSTRAP_B        = 2000
GLOBAL_SEED        = 42
LAMBDAS            = [1, 2, 3, 5, 10, 15, 20]
CONFORMAL_ALPHA    = 0.10     # 90% split-conformal coverage target
HURDLE_C_GRID      = [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
PRIOR_SMOOTH_ALPHA = 1.0      # Only for reproducing Stage 8's old y_cls baseline
RUN_STRESS_ON_CPU  = False    # Set True only if running without GPU and willing to wait
# ------------------------------------------------------------------------------

t_stage_start = time.time()
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_NEAREST  = getattr(Image, "Resampling", Image).NEAREST
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4plus"]
P_M4_COLS   = [f"p_m4_{c}" for c in CLASS_NAMES]
CAL_P_COLS  = [f"p_cal_c{i}" for i in range(5)]
MONTH_ABBR  = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
APR_SEP     = [4, 5, 6, 7, 8, 9]
FAMILIES    = ["brightness_shadow", "overexposure_glare", "gaussian_blur", "jpeg_compression", "white_balance_drift", "random_occlusion"]
N_CLASSES, N_RISK = 5, 3

# 1) Auto-mount Drive & load central pipeline_config.yaml
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH}"
with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER    = str(CFG["active_image_version"])
FROZEN_DIR = Path(CFG["paths"]["frozen_sensor_dir"])
REG_DIR    = Path(CFG["paths"]["data_registry_root"])
RUN_DIR    = Path(CFG["paths"]["runs_root"]) / IMG_VER
CACHE_ROOT = Path("/content/_plb_cache") / IMG_VER

OUT_DIR = RUN_DIR / "09b_alignment_edge_cal"
FIG_DIR = OUT_DIR / "figures"
for d in (OUT_DIR, FIG_DIR, CACHE_ROOT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HAS_CUDA = (DEVICE.type == "cuda")
gpu_name = torch.cuda.get_device_name(0) if HAS_CUDA else "NONE (CPU)"

print("=" * 92)
print(f"STAGE 9B — ESTIMATOR ALIGNMENT & MOBILENETV3 EDGE RECALIBRATION | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"active_image_version : {IMG_VER}")
print(f"Device               : {DEVICE} ({gpu_name})")
print(f"Output dir (Drive)   : {OUT_DIR}")
print("=" * 92)

# 2) Helpers
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def stable_int(s: str) -> int:
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8], 16)

def safe_extract_tar(tar_path: Path, dest: Path, expected_sha: str):
    marker = dest / ".extracted_sha256"
    if marker.exists() and marker.read_text().strip() == expected_sha:
        print(f"  [CACHE OK] Local tar cache valid ({dest})")
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Unsafe tar member blocked: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"Unexpected link in tar: {m.name}")
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(dest, members=members, filter="data")
        else:
            tf.extractall(dest, members=members)
    marker.write_text(expected_sha)
    print(f"  [EXTRACT DONE] {len(members)} members extracted.")

def load_torch_ckpt(path: Path):
    kw = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kw["weights_only"] = False
    obj = torch.load(path, **kw)
    return obj["state_dict"] if (isinstance(obj, dict) and "state_dict" in obj) else obj

def parse_risk_cls(series):
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(int).values
        assert set(np.unique(vals)).issubset({0, 1, 2})
        return vals
    mapping = {"0":0,"low":0,"r0_low":0,"r0":0,"1":1,"mod":1,"moderate":1,"r1_mod":1,"r1":1,"2":2,"high":2,"r2_high":2,"r2":2}
    out = series.astype(str).str.strip().str.lower().map(mapping)
    assert out.notna().all()
    return out.astype(int).values

def solve_ipf(p_row, p_col, kernel, max_iter=3000, tol=1e-13):
    K = np.maximum(np.asarray(kernel, dtype=np.float64), 1e-300)
    r = np.maximum(np.asarray(p_row, dtype=np.float64), 1e-15); r /= r.sum()
    c = np.maximum(np.asarray(p_col, dtype=np.float64), 1e-15); c /= c.sum()
    P = K.copy()
    for _ in range(max_iter):
        P *= (r[:, None] / np.maximum(P.sum(axis=1, keepdims=True), 1e-300))
        P *= (c[None, :] / np.maximum(P.sum(axis=0, keepdims=True), 1e-300))
        if max(np.max(np.abs(P.sum(axis=1) - r)), np.max(np.abs(P.sum(axis=0) - c))) < tol:
            break
    return P / P.sum()

def make_coupling(p_r_marg, p_c_marg, base_log_kernel, gamma_scale=1.0):
    K = np.exp(gamma_scale * base_log_kernel)
    Pj = solve_ipf(p_r_marg, p_c_marg, K)
    C_given_R = Pj / np.maximum(Pj.sum(axis=1, keepdims=True), 1e-15)
    R_given_C = (Pj / np.maximum(Pj.sum(axis=0, keepdims=True), 1e-15)).T
    return Pj, C_given_R, R_given_C

def fuse_ipf_batch(p_vis, p_env, p_denom_r, P_R_given_C):
    pv = np.asarray(p_vis, dtype=np.float64)
    pw = np.asarray(p_env, dtype=np.float64)
    if pw.ndim == 1:
        pw = np.broadcast_to(pw[None, :], (pv.shape[0], N_RISK))
    lik = (pw / np.maximum(np.asarray(p_denom_r, dtype=np.float64)[None, :], 1e-15)) @ P_R_given_C.T
    un  = pv * lik
    Z   = un.sum(axis=1, keepdims=True)
    return np.where(Z > 0, un / Z, pv)

def make_b0_hard(y_pred_seg, eps=1e-6):
    H = np.full((len(y_pred_seg), N_CLASSES), eps / (N_CLASSES - 1), dtype=np.float64)
    H[np.arange(len(y_pred_seg)), y_pred_seg] = 1.0 - eps
    return H

def nll_vec(P, y):
    Pc = np.clip(P, 1e-12, 1.0); Pc /= Pc.sum(axis=1, keepdims=True)
    return -np.log(Pc[np.arange(len(y)), y])

def rps_vec(P, y):
    Pc = np.clip(P, 1e-12, 1.0); Pc /= Pc.sum(axis=1, keepdims=True)
    cp = np.cumsum(Pc, axis=1)[:, :-1]
    cy = np.cumsum(np.eye(N_CLASSES)[y], axis=1)[:, :-1]
    return np.mean((cp - cy) ** 2, axis=1)

def brier_vec(P, y):
    Pc = np.clip(P, 1e-12, 1.0); Pc /= Pc.sum(axis=1, keepdims=True)
    return np.sum((Pc - np.eye(N_CLASSES)[y]) ** 2, axis=1)

def top1_ece(P, y, n_bins=10):
    Pc = np.clip(P, 1e-12, 1.0); Pc /= Pc.sum(axis=1, keepdims=True)
    conf = Pc.max(axis=1)
    corr = (np.argmax(Pc, axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mk = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mk.any():
            ece += mk.mean() * abs(corr[mk].mean() - conf[mk].mean())
    return float(ece)

def entropy_vec(P):
    Pc = np.clip(P, 1e-12, 1.0); Pc /= Pc.sum(axis=1, keepdims=True)
    return -np.sum(Pc * np.log(Pc), axis=1)

def compute_qwk(yt, yp):
    if np.array_equal(yt, yp):
        return 1.0
    q = cohen_kappa_score(yt, yp, weights="quadratic", labels=list(range(N_CLASSES)))
    return float(q) if np.isfinite(q) else 0.0

def paired_boot_ci(diff_arr, B=BOOTSTRAP_B, seed=GLOBAL_SEED):
    d = np.asarray(diff_arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

def build_3tier_cost_matrix(lam):
    L = np.zeros((3, N_CLASSES), dtype=np.float64)
    L[1, 0] = 1.0; L[2, 0] = 2.0; L[2, 1] = 1.0
    L[0, 1] = 0.50 * lam
    L[0, 2] = 1.50 * lam; L[1, 2] = 0.75 * lam
    L[0, 3] = 2.50 * lam; L[1, 3] = 1.25 * lam
    L[0, 4] = 2.50 * lam; L[1, 4] = 1.25 * lam
    return L

def bayes_opt_cost_vec(P, y_true, L_mat):
    actions = np.argmin(P @ L_mat.T, axis=1)
    return actions, L_mat[actions, y_true]

def sev_to_cls(s_arr):
    s = np.asarray(s_arr, dtype=np.float64)
    out = np.zeros(len(s), dtype=int)
    out[(s > 0.0)  & (s <= 10.0)] = 1
    out[(s > 10.0) & (s <= 20.0)] = 2
    out[(s > 20.0) & (s <= 30.0)] = 3
    out[s > 30.0] = 4
    return out

def finite_sample_quantile(scores, level=0.90):
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(arr)
    k = min(n, int(math.ceil((n + 1) * level)))
    return float(arr[max(0, k - 1)])

# Exact Stage 6 deterministic corruption helper
def apply_s6_corruption(img_u8, gt_leaf_u8, family, level, uid):
    if family == "clean" or level == 0:
        return img_u8.copy()
    rng = np.random.default_rng(100000 + stable_int(f"{uid}|{family}|{level}"))
    h, w, _ = img_u8.shape
    arr = img_u8.astype(np.float32)
    if family == "brightness_shadow":
        lo, hi = {1:(0.52,0.88), 2:(0.28,0.65), 3:(0.12,0.42)}[level]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx/w - 0.5)*math.cos(ang) + (yy/h - 0.5)*math.sin(ang)
        proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-6)
        return np.clip(arr * (lo + (hi - lo)*proj)[..., None], 0, 255).astype(np.uint8)
    if family == "overexposure_glare":
        g, lift = {1:(1.30,10.0), 2:(1.65,24.0), 3:(2.05,40.0)}[level]
        return np.clip(arr * g + lift, 0, 255).astype(np.uint8)
    if family == "gaussian_blur":
        rad = {1:1.0, 2:2.2, 3:4.0}[level]
        return np.array(Image.fromarray(img_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.uint8)
    if family == "jpeg_compression":
        q = {1:35, 2:15, 3:6}[level]
        buf = io.BytesIO()
        Image.fromarray(img_u8, mode="RGB").save(buf, format="JPEG", quality=q, subsampling=2)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    if family == "white_balance_drift":
        gw = {1:(1.18,1.00,0.82), 2:(1.36,0.97,0.66), 3:(1.55,0.90,0.48)}[level]
        gc_ = {1:(0.84,1.03,1.18), 2:(0.70,1.05,1.36), 3:(0.55,1.08,1.55)}[level]
        g = gw if (stable_int(uid) % 2 == 0) else gc_
        return np.clip(arr * np.array(g, dtype=np.float32).reshape(1,1,3), 0, 255).astype(np.uint8)
    if family == "random_occlusion":
        frac = {1:0.06, 2:0.14, 3:0.25}[level]
        ys, xs = np.where(gt_leaf_u8 > 0)
        if len(ys) == 0:
            y0,y1,x0,x1,cy,cx = h//4,3*h//4,w//4,3*w//4,h//2,w//2
        else:
            y0,y1,x0,x1 = int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
            pick = int(rng.integers(0, len(ys))); cy,cx = int(ys[pick]),int(xs[pick])
        pa = frac * max((y1-y0+1)*(x1-x0+1), 64)
        ar = float(rng.uniform(0.65, 1.55))
        ph, pw = max(8, int(round(math.sqrt(pa/ar)))), max(8, int(round(math.sqrt(pa*ar))))
        py0, px0 = int(np.clip(cy-ph//2, 0, h-min(ph,h))), int(np.clip(cx-pw//2, 0, w-min(pw,w)))
        py1, px1 = min(h, py0+ph), min(w, px0+pw)
        col = np.array([48.0,56.0,40.0], dtype=np.float32) + rng.uniform(-10,10,size=3)
        out = arr.copy()
        out[py0:py1, px0:px1] = np.clip(col.reshape(1,1,3) + rng.normal(0.0,7.0,(py1-py0,px1-px0,3)), 0, 255)
        return out.astype(np.uint8)
    raise ValueError(family)

# 3) Load sealed read-only contracts
print("\n[1/6] LOADING SEALED READ-ONLY CONTRACTS (STAGES 01–09)")
PATHS = {
    "sensor_ready": FROZEN_DIR / "sensor_fusion_ready.parquet",
    "dataset_tar":  REG_DIR / IMG_VER / "dataset.tar",
    "manifest":     RUN_DIR / "01_manifest" / "image_manifest.csv",
    "s3_params":    RUN_DIR / "03_calibration" / "calibration_params.json",
    "s3_cal":       RUN_DIR / "03_calibration" / "visual_probs_calibrated.parquet",
    "s4_sum":       RUN_DIR / "04_fusion" / "fusion_summary.json",
    "s6_par":       RUN_DIR / "06_robustness_stress" / "parity_verification.json",
    "s6_preds":     RUN_DIR / "06_robustness_stress" / "stage6_corrupted_predictions.parquet",
    "s8_sum":       RUN_DIR / "08_monthly_fusion_utility" / "stage8_summary.json",
    "s9_cfg":       RUN_DIR / "09_deploy_demo" / "deployment_bundle_config.json",
}
for k, p in PATHS.items():
    assert p.exists(), f"Missing sealed input [{k}]: {p}"

s3_params = json.loads(PATHS["s3_params"].read_text(encoding="utf-8"))
s4_sum    = json.loads(PATHS["s4_sum"].read_text(encoding="utf-8"))
s6_par    = json.loads(PATHS["s6_par"].read_text(encoding="utf-8"))
s8_sum    = json.loads(PATHS["s8_sum"].read_text(encoding="utf-8"))
s9_cfg    = json.loads(PATHS["s9_cfg"].read_text(encoding="utf-8"))
df_sensor = pd.read_parquet(PATHS["sensor_ready"]).copy()
df_man    = pd.read_csv(PATHS["manifest"]).copy()
df_s3_cal = pd.read_parquet(PATHS["s3_cal"]).copy()
df_s6     = pd.read_parquet(PATHS["s6_preds"]).copy()

ds_sha = str(s3_params["dataset_sha256"])
for name, obj in [("S4", s4_sum), ("S8", s8_sum), ("S9", s9_cfg)]:
    assert str(obj["dataset_sha256"]) == ds_sha, f"dataset_sha256 mismatch S3 vs {name}!"
print(f"  dataset_sha256 verified (S3==S4==S8==S9): {ds_sha[:16]}...")
print(f"  Stage 3 M4 specs: sig_mode={s6_par['stage3_m4_sig_mode']} | trunc_mode={s6_par['stage3_m4_trunc_mode']} | u_scale={s6_par['u_scale']}")
print(f"  Stage 3 R34 params: w={s3_params['hurdle_params']['w']:.4f}, b={s3_params['hurdle_params']['b']:.4f}, "
      f"theta0={s3_params['cond_theta_raw'][0]:.4f}, theta1={s3_params['cond_theta_raw'][1]:.4f}, q_hat={s3_params['conformal_q_hat']:.4f}")

# Verify exact severity-class boundary mapping on manifest
chk_cls = sev_to_cls(df_man["s_gt"].values)
n_cls_diff = int(np.sum(chk_cls != df_man["severity_idx"].astype(int).values))
print(f"  Manifest sev_to_cls boundary check: mismatches={n_cls_diff} / {len(df_man)}")
assert n_cls_diff == 0, "Unexpected boundary mismatch in severity_idx vs (0,10,20,30) cuts!"

# Reconstruct Stage 4 exact IPF coupling kernel (JSON rounding safe)
gamma_def  = float(s4_sum["coupling_default_gamma"])
p_clim_ref = np.asarray(s4_sum["sensor_schema"]["p_clim_R"], dtype=np.float64); p_clim_ref /= p_clim_ref.sum()
C_given_R_ref = np.asarray(s4_sum["coupling_matrix_default"], dtype=np.float64)
C_given_R_ref /= C_given_R_ref.sum(axis=1, keepdims=True)
P_joint_ref = p_clim_ref[:, None] * C_given_R_ref
p_img_prior = np.asarray(s3_params["p_img_train_prior"], dtype=np.float64); p_img_prior /= p_img_prior.sum()

logP = np.log(np.maximum(P_joint_ref, 1e-300))
base_logK_unit = (logP - logP.mean(axis=1, keepdims=True) - logP.mean(axis=0, keepdims=True) + logP.mean()) / gamma_def
_, C_self, _ = make_coupling(p_clim_ref, P_joint_ref.sum(axis=0), base_logK_unit, gamma_scale=gamma_def)
_, C_chk, _  = make_coupling(p_clim_ref, p_img_prior, base_logK_unit, gamma_scale=gamma_def)
assert float(np.max(np.abs(C_self - C_given_R_ref))) < 1e-10
assert float(np.max(np.abs(C_chk  - C_given_R_ref))) < 1e-4

# ==============================================================================
# PART A (#2) — STAGE 8 ESTIMATOR ALIGNMENT: hard y_cls vs soft mean_p
# ==============================================================================
print("\n[2/6] PART A (#2): ALIGNING MONTHLY & SEASONAL DENOMINATORS TO SOFT mean_p ESTIMATOR")
df_sensor["_month"] = df_sensor["month"].astype(int)
df_sensor["_R"]     = parse_risk_cls(df_sensor["y_cls"])
W_raw = np.clip(df_sensor[["ens_p_low", "ens_p_mod", "ens_p_high"]].astype(float).values, 1e-12, 1.0)
W_raw /= W_raw.sum(axis=1, keepdims=True)
df_sensor[["_p0", "_p1", "_p2"]] = W_raw

df_fit   = df_sensor[df_sensor["spatial_split"] != "test"].copy()
df_trn_s = df_sensor[df_sensor["spatial_split"] == "train"].copy()
df_val_s = df_sensor[df_sensor["spatial_split"] == "valid"].copy()
df_tst_s = df_sensor[df_sensor["spatial_split"] == "test"].copy()

def ycls_prior(sub, alpha=PRIOR_SMOOTH_ALPHA):
    cnt = np.bincount(sub["_R"].values, minlength=N_RISK).astype(np.float64)
    return (cnt + alpha) / (cnt.sum() + alpha * N_RISK)

def meanp_prior(sub):
    p = sub[["_p0", "_p1", "_p2"]].values.mean(axis=0).astype(np.float64)
    return p / p.sum()

# Check exact match with Stage 4's static reference
assert float(np.max(np.abs(meanp_prior(df_trn_s) - p_clim_ref))) < 1e-3, "Stage 4 p_clim_R sanity mismatch!"

p_aprsep_meanp = meanp_prior(df_fit[df_fit["_is_apr_sep"].astype(bool)])
p_mon_ycls     = {}
p_mon_meanp    = {}
p_mon_trn_mp   = {}
align_rows     = []

for m in range(1, 13):
    sf = df_fit[df_fit["_month"] == m]
    st = df_trn_s[df_trn_s["_month"] == m]
    sv = df_val_s[df_val_s["_month"] == m]
    sx = df_tst_s[df_tst_s["_month"] == m]
    pm_y = ycls_prior(sf, alpha=PRIOR_SMOOTH_ALPHA)
    pm_p = meanp_prior(sf)
    pm_t = meanp_prior(st)
    pm_v = meanp_prior(sv)
    ptst = meanp_prior(sx)
    p_mon_ycls[m]   = pm_y
    p_mon_meanp[m]  = pm_p
    p_mon_trn_mp[m] = pm_t

    r_stat   = ptst / p_clim_ref
    r_ycls   = ptst / pm_y
    r_meanp  = ptst / pm_p
    r_trnmp  = ptst / pm_t
    align_rows.append({
        "month": m, "month_name": MONTH_ABBR[m], "is_apr_sep": bool(m in APR_SEP),
        "n_train": len(st), "n_valid": len(sv), "n_test": len(sx),
        "ycls_fit_R2": round(pm_y[2], 4), "meanp_fit_R2": round(pm_p[2], 4),
        "train_meanp_R2": round(pm_t[2], 4), "valid_meanp_R2": round(pm_v[2], 4),
        "test_meanp_R0": round(ptst[0], 4), "test_meanp_R1": round(ptst[1], 4), "test_meanp_R2": round(ptst[2], 4),
        "fit_meanp_R0": round(pm_p[0], 4), "fit_meanp_R1": round(pm_p[1], 4), "fit_meanp_R2": round(pm_p[2], 4),
        "ratio_R2_static": round(r_stat[2], 3),
        "ratio_R2_S8_ycls": round(r_ycls[2], 3),
        "ratio_R2_aligned_meanp": round(r_meanp[2], 3),
        "ratio_R2_train_meanp": round(r_trnmp[2], 3),
        "logL1_static": round(float(np.mean(np.abs(np.log(r_stat)))), 4),
        "logL1_S8_ycls": round(float(np.mean(np.abs(np.log(r_ycls)))), 4),
        "logL1_aligned_meanp": round(float(np.mean(np.abs(np.log(r_meanp)))), 4),
        "logL1_train_meanp": round(float(np.mean(np.abs(np.log(r_trnmp)))), 4),
    })

df_align = pd.DataFrame(align_rows)
df_align.to_csv(OUT_DIR / "monthly_climatology_aligned.csv", index=False)
print("  >> 12-Month Denominator Alignment Audit (Hard y_cls vs Soft mean_p):")
print(df_align[[
    "month_name","is_apr_sep","test_meanp_R2","ycls_fit_R2","meanp_fit_R2",
    "ratio_R2_static","ratio_R2_S8_ycls","ratio_R2_aligned_meanp",
    "logL1_static","logL1_S8_ycls","logL1_aligned_meanp"
]].to_string(index=False))
print(f"  Mean Apr-Sep |ratio_R2 - 1|: Static={np.mean(np.abs(df_align[df_align['is_apr_sep']]['ratio_R2_static']-1)):.3f} | "
      f"S8_ycls={np.mean(np.abs(df_align[df_align['is_apr_sep']]['ratio_R2_S8_ycls']-1)):.3f} | "
      f"Aligned_meanP={np.mean(np.abs(df_align[df_align['is_apr_sep']]['ratio_R2_aligned_meanp']-1)):.3f}")

# ==============================================================================
# PART B (#3) — MOBILENETV3-LARGE SEGONLY 3-SEED INFERENCE & M4 RECALIBRATION
# ==============================================================================
print("\n[3/6] PART B (#3): RUNNING 3-SEED MOBILENETV3-LARGE SEGONLY INFERENCE (4x hv TTA)")
tar_sha = sha256_file(PATHS["dataset_tar"])
safe_extract_tar(PATHS["dataset_tar"], CACHE_ROOT, tar_sha)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.conv = ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        return self.conv(torch.cat([x, skip], dim=1))

class GenericUNetSegOnly(nn.Module):
    def __init__(self, backbone_name, dec_channels, final_ch=24):
        super().__init__()
        self.encoder = timm.create_model(backbone_name, pretrained=False, features_only=True)
        self.enc_channels   = list(self.encoder.feature_info.channels())
        self.enc_reductions = list(self.encoder.feature_info.reduction())
        self.up_blocks = nn.ModuleList()
        cur_ch = self.enc_channels[-1]
        for step, out_ch in enumerate(dec_channels):
            skip_ch = self.enc_channels[-(step + 2)]
            self.up_blocks.append(UpBlock(cur_ch + skip_ch, out_ch, align_corners=False))
            cur_ch = out_ch
        if int(self.enc_reductions[0]) == 2:
            self.final_stage = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(cur_ch, final_ch),
            )
        else:
            self.final_stage = ConvBlock(cur_ch, final_ch)
        self.seg_head = nn.Conv2d(final_ch, 2, kernel_size=1)

    def forward(self, x):
        feats = self.encoder(x)
        d = feats[-1]
        for step, up in enumerate(self.up_blocks):
            d = up(d, feats[-(step + 2)])
        d = self.final_stage(d)
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.seg_head(d)

mbv3_models = []
for sd_i in MBV3_SEEDS:
    cp = RUN_DIR / "07_backbone_ablation" / "models" / f"mobilenetv3_large_100_SegOnly_s{sd_i}" / "best.pt"
    assert cp.exists(), f"Missing MobileNetV3 ckpt: {cp}"
    m = GenericUNetSegOnly("mobilenetv3_large_100", [128, 64, 48, 24], final_ch=24)
    m.load_state_dict(load_torch_ckpt(cp), strict=True)
    mbv3_models.append(m.to(DEVICE).eval())
print(f"  Loaded 3 MobileNetV3-Large SegOnly checkpoints (seeds={MBV3_SEEDS}) | params={sum(p.numel() for p in mbv3_models[0].parameters())/1e6:.3f}M")

LEAF_CH  = int(s6_par["leaf_channel"])
LES_CH   = int(s6_par["lesion_channel"])
U_SCALE  = float(s6_par["u_scale"])
MASK_THR = int(CFG.get("image_contract", {}).get("mask_binarization_threshold", 127))
IM_MEAN  = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IM_STD   = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

def load_split_arrays(split_name):
    df_s = df_man[df_man["split"] == split_name].sort_values("image_id").reset_index(drop=True)
    imgs, lfs, lss = [], [], []
    for _, r in df_s.iterrows():
        im = Image.open(CACHE_ROOT / str(r["rgb_rel"])).convert("RGB")
        if im.size != (EVAL_SIZE, EVAL_SIZE):
            im = im.resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_BILINEAR)
        lf = (np.array(Image.open(CACHE_ROOT / str(r["leaf_rel"])).convert("L").resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_NEAREST)) > MASK_THR).astype(np.uint8)
        ls = (np.array(Image.open(CACHE_ROOT / str(r["lesion_rel"])).convert("L").resize((EVAL_SIZE, EVAL_SIZE), RESAMPLE_NEAREST)) > MASK_THR).astype(np.uint8)
        imgs.append(np.array(im, dtype=np.uint8))
        lfs.append(lf); lss.append(ls & lf)
    return df_s, np.stack(imgs, axis=0), np.stack(lfs, axis=0), np.stack(lss, axis=0)

@torch.no_grad()
def predict_mbv3_features(imgs_u8, gt_leaves=None, gt_lesions=None, batch_size=32):
    N = imgs_u8.shape[0]
    x = (imgs_u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - IM_MEAN) / IM_STD
    xt = torch.from_numpy(x)
    acc = np.zeros((N, 2, EVAL_SIZE, EVAL_SIZE), dtype=np.float32)
    denom = float(len(mbv3_models) * 4)
    for start in range(0, N, batch_size):
        xb = xt[start:start + batch_size].to(DEVICE)
        views = [(xb, None), (torch.flip(xb, [3]), [3]), (torch.flip(xb, [2]), [2]), (torch.flip(xb, [2, 3]), [2, 3])]
        bs = torch.zeros((xb.shape[0], 2, EVAL_SIZE, EVAL_SIZE), device=DEVICE, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=HAS_CUDA):
            for mdl in mbv3_models:
                for xv, inv in views:
                    sp = torch.sigmoid(mdl(xv).float())
                    if inv is not None:
                        sp = torch.flip(sp, inv)
                    bs += sp
        acc[start:start + batch_size] = (bs / denom).cpu().numpy()

    p_lf, p_ls = acc[:, LEAF_CH], acc[:, LES_CH]
    lf_b = (p_lf >= 0.5)
    ls_b = (p_ls >= 0.5) & lf_b
    la = lf_b.sum(axis=(1, 2))
    s_pred = np.where(la > 0, 100.0 * ls_b.sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    s_lo   = np.where(la > 0, 100.0 * ((p_ls >= 0.65) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    s_hi   = np.where(la > 0, 100.0 * ((p_ls >= 0.35) & lf_b).sum(axis=(1, 2)) / np.maximum(la, 1), 0.0)
    u_th   = U_SCALE * np.abs(s_hi - s_lo)
    maxp   = np.where(la > 0, (p_ls * lf_b).reshape(N, -1).max(axis=1), 0.0)

    out = {"s_pred": s_pred, "maxp": maxp, "u_thresh": u_th}
    if gt_leaves is not None and gt_lesions is not None:
        inter_lf = (lf_b & (gt_leaves > 0)).sum(axis=(1, 2))
        den_lf   = lf_b.sum(axis=(1, 2)) + (gt_leaves > 0).sum(axis=(1, 2))
        out["leaf_dice"] = np.where(den_lf > 0, 2.0 * inter_lf / np.maximum(den_lf, 1), 1.0)
        inter_ls = (ls_b & (gt_lesions > 0)).sum(axis=(1, 2))
        den_ls   = ls_b.sum(axis=(1, 2)) + (gt_lesions > 0).sum(axis=(1, 2))
        out["les_dice"] = np.where(den_ls > 0, 2.0 * inter_ls / np.maximum(den_ls, 1), 1.0)
    return out

df_val_m, val_imgs, val_lfs, val_lss = load_split_arrays("valid")
df_tst_m, tst_imgs, tst_lfs, tst_lss = load_split_arrays("test")

# Quick channel sanity check on valid
fv_val = predict_mbv3_features(val_imgs, val_lfs, val_lss)
val_ldice = float(fv_val["leaf_dice"].mean())
val_qwk0  = compute_qwk(df_val_m["severity_idx"].astype(int).values, sev_to_cls(fv_val["s_pred"]))
print(f"  MBV3 valid clean parity: leaf_Dice={val_ldice:.4f} | seg_QWK={val_qwk0:.4f} (Stage 7 ref=0.9925)")
assert val_ldice > 0.90, f"Unexpectedly low leaf_Dice ({val_ldice}) — verify channel order!"

# Fit M4_ZI_HeteroThresh_T4 strictly on valid via Stratified 5-Fold OOF (zero train memorization & zero test leakage!)
y_val  = df_val_m["severity_idx"].astype(int).values
sg_val = df_val_m["s_gt"].astype(float).values
yd_val = (y_val > 0).astype(int)
sp_val, mp_val, ut_val = fv_val["s_pred"], fv_val["maxp"], fv_val["u_thresh"]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
folds = list(skf.split(np.zeros(len(y_val)), yd_val))

def fit_hurdle_lr(mp_tr, yd_tr, C_val):
    X = (mp_tr - 0.5).reshape(-1, 1)
    clf = LogisticRegression(C=C_val, solver="lbfgs", max_iter=1000)
    clf.fit(X, yd_tr)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])

# Select hurdle C strictly by 5-fold OOF Bernoulli NLL
best_C, best_hnll = None, float("inf")
for C_c in HURDLE_C_GRID:
    oof_p = np.zeros(len(y_val), dtype=np.float64)
    for tr, va in folds:
        w_, b_ = fit_hurdle_lr(mp_val[tr], yd_val[tr], C_c)
        oof_p[va] = expit(w_ * (mp_val[va] - 0.5) + b_)
    hnll = -float(np.mean(yd_val * np.log(np.clip(oof_p, 1e-12, 1.0)) + (1 - yd_val) * np.log(np.clip(1.0 - oof_p, 1e-12, 1.0))))
    if hnll < best_hnll:
        best_hnll, best_C = hnll, C_c

# Fit conditional heteroscedastic Student-t (df=4, trunc_0_inf) parameters (theta0, theta1)
T_DF = 4
def fit_cond_t4_trunc(sp_tr, ut_tr, sg_tr, l2_reg=1e-4):
    dm = (sg_tr > 0.0)
    s_p, u_t, s_g = sp_tr[dm], np.maximum(ut_tr[dm], 0.0), sg_tr[dm]
    def nll(th):
        t0, t1 = float(np.clip(th[0], -6.0, 4.0)), float(np.clip(th[1], -6.0, 4.0))
        sig = np.clip(np.sqrt(np.exp(2.0 * t0) + (np.exp(t1) * u_t) ** 2), 1e-4, 100.0)
        z   = (s_g - s_p) / sig
        log_pdf = student_t.logpdf(z, df=T_DF) - np.log(sig)
        sf0 = np.maximum(1.0 - student_t.cdf((0.0 - s_p) / sig, df=T_DF), 1e-12)
        return float(-np.mean(log_pdf - np.log(sf0))) + l2_reg * (t0**2 + t1**2)
    best_res = None
    for init in ([0.0, 0.0], [-0.5, -0.5], [0.5, 0.0], [-1.0, 0.5]):
        res = minimize(nll, np.array(init, dtype=np.float64), method="L-BFGS-B", bounds=[(-6.0, 4.0), (-6.0, 4.0)])
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    return float(best_res.x[0]), float(best_res.x[1])

def apply_m4(sp, mp, ut, w_, b_, t0_, t1_, q_hat):
    s = np.asarray(sp, dtype=np.float64)
    u = np.maximum(np.asarray(ut, dtype=np.float64), 0.0)
    p_dis = expit(w_ * (np.asarray(mp, dtype=np.float64) - 0.5) + b_)
    p_c0  = 1.0 - p_dis
    sig   = np.clip(np.sqrt(np.exp(2.0 * t0_) + (np.exp(t1_) * u) ** 2), 1e-4, 100.0)
    f0  = student_t.cdf((0.0  - s) / sig, df=T_DF)
    f10 = student_t.cdf((10.0 - s) / sig, df=T_DF)
    f20 = student_t.cdf((20.0 - s) / sig, df=T_DF)
    f30 = student_t.cdf((30.0 - s) / sig, df=T_DF)
    Z = np.maximum(1.0 - f0, 1e-12)
    cond = np.clip(np.stack([(f10-f0)/Z, (f20-f10)/Z, (f30-f20)/Z, (1.0-f30)/Z], axis=1), 0.0, 1.0)
    cond /= np.maximum(cond.sum(axis=1, keepdims=True), 1e-12)
    P = np.column_stack([p_c0, p_dis[:, None] * cond])
    P /= P.sum(axis=1, keepdims=True)
    ci_lo = np.maximum(0.0, s - q_hat * sig)
    ci_hi = np.minimum(100.0, s + q_hat * sig)
    return P, sig, p_dis, ci_lo, ci_hi

# Compute 5-fold OOF sigma & nonconformity scores on valid -> unbiased conformal q_hat!
oof_sig   = np.zeros(len(y_val), dtype=np.float64)
oof_p_m4  = np.zeros((len(y_val), N_CLASSES), dtype=np.float64)
for tr, va in folds:
    w_f, b_f   = fit_hurdle_lr(mp_val[tr], yd_val[tr], best_C)
    t0_f, t1_f = fit_cond_t4_trunc(sp_val[tr], ut_val[tr], sg_val[tr])
    Pf, sf, _, _, _ = apply_m4(sp_val[va], mp_val[va], ut_val[va], w_f, b_f, t0_f, t1_f, q_hat=1.0)
    oof_p_m4[va] = Pf
    oof_sig[va]  = sf

nc_all_oof = np.abs(sg_val - sp_val) / np.maximum(oof_sig, 1e-6)
nc_dis_oof = nc_all_oof[sg_val > 0.0]
q_hat_all_oof = finite_sample_quantile(nc_all_oof, 1.0 - CONFORMAL_ALPHA)
q_hat_dis_oof = finite_sample_quantile(nc_dis_oof, 1.0 - CONFORMAL_ALPHA)

# Final fit on full valid (n=107) for locked test deployment
w_mbv, b_mbv   = fit_hurdle_lr(mp_val, yd_val, best_C)
t0_mbv, t1_mbv = fit_cond_t4_trunc(sp_val, ut_val, sg_val)

print(f"\n  >> Fitted MobileNetV3 M4 params (valid 5-fold OOF -> full valid; ZERO test leakage):")
print(f"     Hurdle: C={best_C} (OOF NLL={best_hnll:.4f}) | w={w_mbv:.4f}, b={b_mbv:.4f} (R34 ref: w={s3_params['hurdle_params']['w']:.4f}, b={s3_params['hurdle_params']['b']:.4f})")
print(f"     Sigma : theta0={t0_mbv:.4f}, theta1={t1_mbv:.4f} (R34 ref: theta0={s3_params['cond_theta_raw'][0]:.4f}, theta1={s3_params['cond_theta_raw'][1]:.4f})")
print(f"     Conf  : q_hat_all_OOF={q_hat_all_oof:.4f}, q_hat_dis_OOF={q_hat_dis_oof:.4f} (R34 ref: {s3_params['conformal_q_hat']:.4f})")
print(f"     Valid OOF: QWK={compute_qwk(y_val, np.argmax(oof_p_m4, axis=1)):.4f} | NLL={nll_vec(oof_p_m4, y_val).mean():.4f} | RPS={rps_vec(oof_p_m4, y_val).mean():.4f}")

# Run MobileNetV3 on Locked Test (Clean + L2/L3 stress if GPU available)
if HAS_CUDA or RUN_STRESS_ON_CPU:
    COND_LIST_EVAL = [("clean", "clean", 0)] + [(f"{f}_L{lv}", f, lv) for f in FAMILIES for lv in (2, 3)]
else:
    COND_LIST_EVAL = [("clean", "clean", 0)]
    print("  [CPU Notice] Running Clean only for MobileNetV3 (set RUN_STRESS_ON_CPU=True for L2/L3).")

mbv3_cond_records = []
mbv3_cond_cache   = {}
y_tst  = df_tst_m["severity_idx"].astype(int).values
sg_tst = df_tst_m["s_gt"].astype(float).values
uids_t = df_tst_m["image_id"].astype(str).values
t_inf0 = time.time()

for cname, fam, lv in COND_LIST_EVAL:
    imgs_c = np.stack([apply_s6_corruption(tst_imgs[i], tst_lfs[i], fam, lv, uids_t[i]) for i in range(len(uids_t))], axis=0)
    fv_c = predict_mbv3_features(imgs_c, tst_lfs, tst_lss)
    P_c, sig_c, pdis_c, lo_c, hi_c = apply_m4(fv_c["s_pred"], fv_c["maxp"], fv_c["u_thresh"], w_mbv, b_mbv, t0_mbv, t1_mbv, q_hat_all_oof)
    yp_seg_c = sev_to_cls(fv_c["s_pred"])
    mbv3_cond_cache[cname] = (P_c, yp_seg_c, sig_c, fv_c["s_pred"], lo_c, hi_c, fv_c["les_dice"])
    for i in range(len(uids_t)):
        rec = {
            "split": "test", "condition": cname, "family": fam, "level": lv,
            "image_id": uids_t[i], "y_true": int(y_tst[i]), "s_gt": float(sg_tst[i]),
            "s_pred": float(fv_c["s_pred"][i]), "y_pred_seg": int(yp_seg_c[i]),
            "maxp": float(fv_c["maxp"][i]), "u_thresh": float(fv_c["u_thresh"][i]),
            "p_dis": float(pdis_c[i]), "sigma_pred": float(sig_c[i]),
            "ci_lo": float(lo_c[i]), "ci_hi": float(hi_c[i]),
            "les_dice": float(fv_c["les_dice"][i]), "leaf_dice": float(fv_c["leaf_dice"][i]),
        }
        for c in range(N_CLASSES):
            rec[f"p_m4_{CLASS_NAMES[c]}"] = float(P_c[i, c])
        mbv3_cond_records.append(rec)

# Also save valid OOF rows inside parquet
for i in range(len(df_val_m)):
    rec = {
        "split": "valid_oof", "condition": "clean", "family": "clean", "level": 0,
        "image_id": str(df_val_m["image_id"].iloc[i]), "y_true": int(y_val[i]), "s_gt": float(sg_val[i]),
        "s_pred": float(sp_val[i]), "y_pred_seg": int(sev_to_cls(sp_val[i:i+1])[0]),
        "maxp": float(mp_val[i]), "u_thresh": float(ut_val[i]),
        "p_dis": float(1.0 - oof_p_m4[i, 0]), "sigma_pred": float(oof_sig[i]),
        "ci_lo": float(max(0.0, sp_val[i] - q_hat_all_oof * oof_sig[i])),
        "ci_hi": float(min(100.0, sp_val[i] + q_hat_all_oof * oof_sig[i])),
        "les_dice": float(fv_val["les_dice"][i]), "leaf_dice": float(fv_val["leaf_dice"][i]),
    }
    for c in range(N_CLASSES):
        rec[f"p_m4_{CLASS_NAMES[c]}"] = float(oof_p_m4[i, c])
    mbv3_cond_records.append(rec)

df_mbv3_out = pd.DataFrame(mbv3_cond_records)
df_mbv3_out.to_parquet(OUT_DIR / "mobilenetv3_probs_calibrated.parquet", index=False)
print(f"  Completed MobileNetV3 inference ({len(COND_LIST_EVAL)} test conds x 106 imgs) in {time.time() - t_inf0:.1f}s")

# Free GPU models cleanly
del mbv3_models
gc.collect()
if HAS_CUDA:
    torch.cuda.empty_cache()

# 4) Compare Static vs S8_y_cls vs Aligned_meanP on BOTH ResNet-34 & MobileNetV3-Large
print("\n[4/6] EVALUATING ALIGNED MONTHLY DENOMINATORS (RESNET-34 & MOBILENETV3-LARGE)")
df_s6_tst = df_s6[df_s6["split"] == "test"].copy()
df_r34_cl = df_s6_tst[df_s6_tst["condition"] == "clean"].sort_values("image_id").reset_index(drop=True)
assert (df_r34_cl["image_id"].values == uids_t).all(), "image_id alignment mismatch R34 vs MBV3!"

CONDS_L2 = sorted([c for c, _, lv in COND_LIST_EVAL if lv == 2])
CONDS_L3 = sorted([c for c, _, lv in COND_LIST_EVAL if lv == 3])
COHORTS  = [("Clean", ["clean"])] + ([("L2_Mod_All6", CONDS_L2), ("L3_Sev_All6", CONDS_L3)] if CONDS_L2 else [])

r34_cache = {}
for cname, _, _ in COND_LIST_EVAL:
    sub = df_s6_tst[df_s6_tst["condition"] == cname].sort_values("image_id").reset_index(drop=True)
    assert (sub["image_id"].values == uids_t).all()
    sp_col = sub["s_pred"].values if "s_pred" in sub.columns else np.full(len(sub), np.nan)
    r34_cache[cname] = (sub[P_M4_COLS].values, sub["y_pred_seg"].astype(int).values, sub["sigma_pred"].values, sp_col)

# Coupling matrices per denominator estimator
_, _, Rgc_stat     = make_coupling(p_clim_ref,     p_img_prior, base_logK_unit, gamma_scale=gamma_def)
_, _, Rgc_apr_mp   = make_coupling(p_aprsep_meanp, p_img_prior, base_logK_unit, gamma_scale=gamma_def)
Rgc_mon_yc = {m: make_coupling(p_mon_ycls[m],  p_img_prior, base_logK_unit, gamma_scale=gamma_def)[2] for m in APR_SEP}
Rgc_mon_mp = {m: make_coupling(p_mon_meanp[m], p_img_prior, base_logK_unit, gamma_scale=gamma_def)[2] for m in APR_SEP}

pool_m_all  = {m: df_tst_s[df_tst_s["_month"] == m][["_p0","_p1","_p2"]].values for m in APR_SEP}
pool_m_by_r = {m: [np.where(df_tst_s[df_tst_s["_month"] == m]["_R"].values == r)[0] for r in range(N_RISK)] for m in APR_SEP}

def sample_month_conc(m, y_arr, P_rgc_m, n_draws=MC_DRAWS_PER_MONTH, seed=GLOBAL_SEED):
    rng = np.random.default_rng(seed + 31 * m)
    Wm, pbr = pool_m_all[m], pool_m_by_r[m]
    Wd = np.zeros((n_draws, len(y_arr), N_RISK), dtype=np.float64)
    for d in range(n_draws):
        for c in range(N_CLASSES):
            ci = np.where(y_arr == c)[0]
            if len(ci) == 0: continue
            rd = rng.choice(N_RISK, size=len(ci), p=P_rgc_m[c])
            for r in range(N_RISK):
                sub = ci[rd == r]
                if len(sub) > 0:
                    Wd[d, sub, :] = Wm[rng.choice(pbr[r], size=len(sub), replace=True)]
    return Wd

c0_mask = (y_tst == 0)
def eval_monthly_alignment(model_name, cache_dict):
    rows = []
    for coh_name, clist in COHORTS:
        for m in APR_SEP:
            wm_mean = pool_m_all[m].mean(axis=0)
            W_cc    = sample_month_conc(m, y_tst, Rgc_mon_mp[m], MC_DRAWS_PER_MONTH, GLOBAL_SEED)
            for dname, p_den, Rgc in [
                ("Static_AllYear_meanP",   p_clim_ref,     Rgc_stat),
                ("Seasonal_AprSep_meanP",  p_aprsep_meanp, Rgc_apr_mp),
                ("Monthly_S8_y_cls",       p_mon_ycls[m],  Rgc_mon_yc[m]),
                ("Monthly_Aligned_meanP",  p_mon_meanp[m], Rgc_mon_mp[m]),
            ]:
                ad, ac0, aa, cc_n, cc_q = [], [], [], [], []
                for cname in clist:
                    Pm4 = cache_dict[cname][0]
                    n0 = float(nll_vec(Pm4, y_tst).mean())
                    q0 = compute_qwk(y_tst, np.argmax(Pm4, axis=1))
                    Pa = fuse_ipf_batch(Pm4, wm_mean, p_den, Rgc)
                    ad.append(float(nll_vec(Pa, y_tst).mean()) - n0)
                    ac0.append(100.0 * float(np.mean(np.argmax(Pa[c0_mask], axis=1) != 0)))
                    aa.append(100.0 * float(np.mean(np.argmax(Pa, axis=1) != np.argmax(Pm4, axis=1))))
                    for d in range(MC_DRAWS_PER_MONTH):
                        Pc = fuse_ipf_batch(Pm4, W_cc[d], p_den, Rgc)
                        cc_n.append(float(nll_vec(Pc, y_tst).mean()) - n0)
                        cc_q.append(compute_qwk(y_tst, np.argmax(Pc, axis=1)) - q0)
                rows.append({
                    "model": model_name, "cohort": coh_name, "month": m, "month_name": MONTH_ABBR[m],
                    "denominator": dname, "mean_pR2": round(float(wm_mean[2]), 4),
                    "avg_day_dNLL": float(np.mean(ad)), "avg_day_C0_flip_pct": float(np.mean(ac0)),
                    "avg_day_all_flip_pct": float(np.mean(aa)),
                    "concordant_dNLL": float(np.mean(cc_n)), "concordant_dQWK": float(np.mean(cc_q)),
                })
    return pd.DataFrame(rows)

df_m_r34 = eval_monthly_alignment("ResNet34_V2_SegCORAL", r34_cache)
df_m_mbv = eval_monthly_alignment("MobileNetV3_SegOnly",  mbv3_cond_cache)
df_m_r34.to_csv(OUT_DIR / "static_vs_monthly_aligned_resnet34.csv", index=False)
df_m_mbv.to_csv(OUT_DIR / "static_vs_monthly_aligned_mobilenetv3.csv", index=False)

if CONDS_L3:
    print("  >> ResNet-34 Mean Across Apr-Sep (L3_Sev_All6):")
    print(df_m_r34[df_m_r34["cohort"]=="L3_Sev_All6"].groupby("denominator")[[
        "avg_day_dNLL", "avg_day_C0_flip_pct", "avg_day_all_flip_pct", "concordant_dNLL", "concordant_dQWK"
    ]].mean().round(5).to_string())
    print("\n  >> MobileNetV3-Large SegOnly Mean Across Apr-Sep (L3_Sev_All6):")
    print(df_m_mbv[df_m_mbv["cohort"]=="L3_Sev_All6"].groupby("denominator")[[
        "avg_day_dNLL", "avg_day_C0_flip_pct", "avg_day_all_flip_pct", "concordant_dNLL", "concordant_dQWK"
    ]].mean().round(5).to_string())
    print("\n  >> Peak-Season September (L3_Sev_All6) — ResNet-34:")
    print(df_m_r34[(df_m_r34["cohort"]=="L3_Sev_All6") & (df_m_r34["month"]==9)][[
        "denominator", "avg_day_dNLL", "avg_day_C0_flip_pct", "concordant_dNLL", "concordant_dQWK"
    ]].round(5).to_string(index=False))

# 5) Head-to-Head Edge vs Reference Calibrated Comparison (Clean, L2, L3 + per-family L3 + Cost + Triage)
print("\n[5/6] HEAD-TO-HEAD CALIBRATED BENCHMARK: MOBILENETV3-LARGE SEGONLY vs RESNET-34 V2_SEGCORAL")
w_p99 = np.asarray(s4_sum["selected_weather_quantiles"]["P99_Extreme"]["P_R"], dtype=np.float64)
q_hat_r34 = float(s3_params["conformal_q_hat"])
dis_tst   = (y_tst > 0)
L10 = build_3tier_cost_matrix(10.0)

def summarize_pair_on_conditions(model_tag, clist, cache_dict, q_hat_use, is_mbv3=False):
    qwks, f1s, nlls, rpss, brs, eces, hfps, maes, dds, cov_all, cov_dis, wid_all, f99, c10_m4, c10_b0, tr20_c, tr20_e = ([] for _ in range(17))
    for cname in clist:
        tup = cache_dict[cname]
        Pm4, yp_seg, sig_c, sp_c = tup[0], tup[1], tup[2], tup[3]
        yp_m4 = np.argmax(Pm4, axis=1)
        qwks.append(compute_qwk(y_tst, yp_m4))
        f1s.append(float(f1_score(y_tst, yp_m4, average="macro", zero_division=0)))
        nlls.append(float(nll_vec(Pm4, y_tst).mean()))
        rpss.append(float(rps_vec(Pm4, y_tst).mean()))
        brs.append(float(brier_vec(Pm4, y_tst).mean()))
        eces.append(top1_ece(Pm4, y_tst))
        hfps.append(100.0 * float(np.mean(yp_m4[c0_mask] > 0)))
        Pf99 = fuse_ipf_batch(Pm4, w_p99, p_clim_ref, Rgc_stat)
        f99.append(100.0 * float(np.mean(np.argmax(Pf99, axis=1) != yp_m4)))
        _, rl_m4 = bayes_opt_cost_vec(Pm4, y_tst, L10)
        _, rl_b0 = bayes_opt_cost_vec(make_b0_hard(yp_seg), y_tst, L10)
        c10_m4.append(100.0 * float(rl_m4.mean()))
        c10_b0.append(100.0 * float(rl_b0.mean()))
        # Entropy triage @ 20% deferred, c_scout=0.25
        ent = entropy_vec(Pm4)
        k_d = int(round(0.20 * len(y_tst)))
        dm  = np.zeros(len(y_tst), dtype=bool); dm[np.argsort(-ent, kind="mergesort")[:k_d]] = True
        tr20_c.append(100.0 * float(np.where(dm, 0.25, rl_m4).mean()))
        tr20_e.append(100.0 * float(np.mean(yp_m4[~dm] != y_tst[~dm])))
        if np.all(np.isfinite(sp_c)):
            maes.append(float(np.mean(np.abs(sp_c - sg_tst))))
            lo_ = np.maximum(0.0, sp_c - q_hat_use * sig_c)
            hi_ = np.minimum(100.0, sp_c + q_hat_use * sig_c)
            in_ci = (sg_tst >= lo_) & (sg_tst <= hi_)
            cov_all.append(float(in_ci.mean()))
            cov_dis.append(float(in_ci[dis_tst].mean()))
            wid_all.append(float((hi_ - lo_).mean()))
        if is_mbv3:
            dds.append(float(tup[6][dis_tst].mean()))
    return {
        "model": model_tag, "QWK": round(float(np.mean(qwks)), 4), "Macro_F1": round(float(np.mean(f1s)), 4),
        "NLL": round(float(np.mean(nlls)), 4), "RPS": round(float(np.mean(rpss)), 4),
        "Brier": round(float(np.mean(brs)), 4), "ECE": round(float(np.mean(eces)), 4),
        "HFP_pct": round(float(np.mean(hfps)), 2),
        "Sev_MAE_pp": round(float(np.mean(maes)), 4) if maes else np.nan,
        "DisDice": round(float(np.mean(dds)), 4) if dds else np.nan,
        "Conf90_Cov_All": round(float(np.mean(cov_all)), 3) if cov_all else np.nan,
        "Conf90_Cov_Dis": round(float(np.mean(cov_dis)), 3) if cov_dis else np.nan,
        "Conf90_Width_pp": round(float(np.mean(wid_all)), 2) if wid_all else np.nan,
        "P99_Flip_pct": round(float(np.mean(f99)), 2),
        "Cost100_B0_lam10": round(float(np.mean(c10_b0)), 2),
        "Cost100_M4_lam10": round(float(np.mean(c10_m4)), 2),
        "Triage20_Cost100": round(float(np.mean(tr20_c)), 2),
        "Triage20_RemErr_pct": round(float(np.mean(tr20_e)), 2),
    }

comp_rows = []
for coh_name, clist in COHORTS:
    r_r34 = summarize_pair_on_conditions("ResNet34_V2_SegCORAL (24.61M)", clist, r34_cache, q_hat_r34, is_mbv3=False)
    r_mbv = summarize_pair_on_conditions("MobileNetV3_SegOnly (4.58M)",   clist, mbv3_cond_cache, q_hat_all_oof, is_mbv3=True)
    r_r34["group"] = coh_name; r_mbv["group"] = coh_name
    comp_rows.extend([r_r34, r_mbv])
for cname in CONDS_L3:
    r_r34 = summarize_pair_on_conditions("ResNet34_V2_SegCORAL (24.61M)", [cname], r34_cache, q_hat_r34, is_mbv3=False)
    r_mbv = summarize_pair_on_conditions("MobileNetV3_SegOnly (4.58M)",   [cname], mbv3_cond_cache, q_hat_all_oof, is_mbv3=True)
    r_r34["group"] = cname; r_mbv["group"] = cname
    comp_rows.extend([r_r34, r_mbv])

df_comp = pd.DataFrame(comp_rows)
cols_order = ["group","model","QWK","Macro_F1","NLL","RPS","Brier","ECE","HFP_pct","Sev_MAE_pp","DisDice",
              "Conf90_Cov_All","Conf90_Cov_Dis","Conf90_Width_pp","P99_Flip_pct","Cost100_B0_lam10","Cost100_M4_lam10","Triage20_Cost100","Triage20_RemErr_pct"]
df_comp = df_comp[cols_order]
df_comp.to_csv(OUT_DIR / "edge_vs_ref_calibrated_comparison.csv", index=False)

# Paired bootstrap: MobileNetV3 M4 - ResNet34 M4 on Clean & L3 (NLL, RPS, Cost100 lam=10)
paired_stats = {}
for coh_name, clist in COHORTS:
    d_nll = np.zeros(len(y_tst)); d_rps = np.zeros(len(y_tst)); d_c10 = np.zeros(len(y_tst))
    for cname in clist:
        pm = mbv3_cond_cache[cname][0]; pr = r34_cache[cname][0]
        d_nll += (nll_vec(pm, y_tst) - nll_vec(pr, y_tst)) / len(clist)
        d_rps += (rps_vec(pm, y_tst) - rps_vec(pr, y_tst)) / len(clist)
        _, rm = bayes_opt_cost_vec(pm, y_tst, L10)
        _, rr = bayes_opt_cost_vec(pr, y_tst, L10)
        d_c10 += 100.0 * (rm - rr) / len(clist)
    mn_n, lo_n, hi_n = paired_boot_ci(d_nll)
    mn_r, lo_r, hi_r = paired_boot_ci(d_rps)
    mn_c, lo_c, hi_c = paired_boot_ci(d_c10)
    paired_stats[coh_name] = {
        "dNLL_MBV3_minus_R34": [round(mn_n, 4), round(lo_n, 4), round(hi_n, 4)],
        "dRPS_MBV3_minus_R34": [round(mn_r, 4), round(lo_r, 4), round(hi_r, 4)],
        "dCost100_lam10_MBV3_minus_R34": [round(mn_c, 2), round(lo_c, 2), round(hi_c, 2)],
    }

print("  >> Headline Edge vs Reference Calibrated Comparison (Locked Test n=106):")
print(df_comp[df_comp["group"].isin(["Clean", "L2_Mod_All6", "L3_Sev_All6"])][[
    "group","model","QWK","NLL","RPS","ECE","HFP_pct","Sev_MAE_pp","Conf90_Cov_All","Conf90_Width_pp","P99_Flip_pct","Cost100_M4_lam10","Triage20_Cost100"
]].to_string(index=False))

if CONDS_L3:
    print("\n  >> L3 Per-Family Stress Test (QWK / HFP% / NLL / Conf90_Cov):")
    print(df_comp[df_comp["group"].isin(CONDS_L3)][[
        "group","model","QWK","NLL","HFP_pct","Sev_MAE_pp","Conf90_Cov_All","Conf90_Width_pp"
    ]].to_string(index=False))

print("\n  >> Paired Bootstrap Diffs (MobileNetV3 - ResNet34; neg = MobileNetV3 better):")
for k, v in paired_stats.items():
    print(f"     {k:12s} | dNLL={v['dNLL_MBV3_minus_R34']} | dRPS={v['dRPS_MBV3_minus_R34']} | dCost100(λ=10)={v['dCost100_lam10_MBV3_minus_R34']}")

# Save MobileNetV3 calibrated params & standalone deployment bundle config
mbv3_cal_params = {
    "model_arch": "mobilenetv3_large_100_SegOnly",
    "seeds": MBV3_SEEDS,
    "dataset_sha256": ds_sha,
    "fit_protocol": "Stratified 5-fold OOF on valid (n=107) for C selection & conformal q_hat; full valid fit for deployment params; ZERO test leakage, ZERO train memorization.",
    "hurdle_mode": "linear_centered_0.5",
    "hurdle_C_selected": best_C,
    "hurdle_oof_nll": round(best_hnll, 5),
    "hurdle_params": {"w": w_mbv, "b": b_mbv},
    "sigma_mode": "exp_quad",
    "trunc_mode": "trunc_0_inf",
    "t_df": T_DF,
    "u_scale": U_SCALE,
    "cond_theta_raw": [t0_mbv, t1_mbv],
    "conformal_alpha": CONFORMAL_ALPHA,
    "conformal_q_hat_all_oof": q_hat_all_oof,
    "conformal_q_hat_diseased_oof": q_hat_dis_oof,
    "valid_oof_QWK": compute_qwk(y_val, np.argmax(oof_p_m4, axis=1)),
    "valid_oof_NLL": float(nll_vec(oof_p_m4, y_val).mean()),
    "valid_oof_RPS": float(rps_vec(oof_p_m4, y_val).mean()),
    "p_img_train_prior_ref": p_img_prior.tolist(),
    "resnet34_stage3_ref": {
        "hurdle_params": s3_params["hurdle_params"],
        "cond_theta_raw": s3_params["cond_theta_raw"],
        "conformal_q_hat": s3_params["conformal_q_hat"],
    },
}
(OUT_DIR / "mobilenetv3_calibration_params.json").write_text(json.dumps(mbv3_cal_params, indent=2), encoding="utf-8")

mbv3_bundle_cfg = {
    "bundle_version": "stage9b_edge_mbv3_v1.0",
    "image_version": IMG_VER,
    "dataset_sha256": ds_sha,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "active_calibrated_model": {
        "architecture": "mobilenetv3_large_100_SegOnly",
        "timm_encoder": "mobilenetv3_large_100",
        "decoder_channels": [128, 64, 48, 24],
        "final_ch": 24,
        "use_coral": False,
        "seeds": MBV3_SEEDS,
        "ckpt_dir": str(RUN_DIR / "07_backbone_ablation" / "models"),
        "eval_size": EVAL_SIZE,
        "leaf_channel": LEAF_CH,
        "lesion_channel": LES_CH,
        "tta_mode": "4x_hv_dihedral",
        "u_scale": U_SCALE,
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
    },
    "calibration_stage3_M4_mbv3": {
        "hurdle_mode": "linear_centered_0.5",
        "hurdle_w": w_mbv, "hurdle_b": b_mbv,
        "sigma_mode": "exp_quad", "theta0": t0_mbv, "theta1": t1_mbv,
        "trunc_mode": "trunc_0_inf", "t_df": T_DF,
        "conformal_q_hat": q_hat_all_oof,
        "p_img_train_prior": p_img_prior.tolist(),
    },
    "fusion_aligned_meanP": {
        "gamma_default": gamma_def,
        "base_log_kernel_unit": base_logK_unit.tolist(),
        "estimator": "non_test_soft_ensemble_mean_prob (aligned with Stage 4 train_only mean_p)",
        "p_clim_static_R": p_clim_ref.tolist(),
        "p_clim_aprsep_meanP_R": p_aprsep_meanp.tolist(),
        "p_clim_monthly_meanP_R": {MONTH_ABBR[m]: np.round(p_mon_meanp[m], 6).tolist() for m in range(1, 13)},
    },
    "triage_policy": s9_cfg["triage_policy"],
}
(OUT_DIR / "mobilenetv3_deployment_bundle_config.json").write_text(json.dumps(mbv3_bundle_cfg, indent=2), encoding="utf-8")

# 6) Publication-Ready Figures (300 DPI) & Summary Manifest
print("\n[6/6] GENERATING 3 PUBLICATION-READY FIGURES & STAGE 9B MANIFEST")
plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})

# Fig 9b.1 — Estimator Alignment (12-Month Ratio Drift + Peak Sep L3 Comparison)
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))
ms = df_align["month"].values
axes[0].plot(ms, df_align["ratio_R2_static"],        "-o", color="#c73e3a", lw=2.0, label="Static Annual (Stage 4)")
axes[0].plot(ms, df_align["ratio_R2_S8_ycls"],       "--s", color="#e07a22", lw=1.9, label="Monthly y_cls (Stage 8)")
axes[0].plot(ms, df_align["ratio_R2_aligned_meanp"], "-^", color="#2b5c8f", lw=2.2, label="Monthly mean_p (Aligned)")
axes[0].plot(ms, df_align["ratio_R2_train_meanp"],   ":d", color="#3b9a7c", lw=1.6, label="Monthly train-only mean_p")
axes[0].axhline(1.0, color="black", ls=":", lw=1.2)
axes[0].axvspan(3.5, 9.5, color="#2b5c8f", alpha=0.07)
axes[0].set_xticks(ms); axes[0].set_xticklabels(df_align["month_name"])
axes[0].set_ylabel("E[P_test(R2)] / P_denom(R2)")
axes[0].set_title("(A) R2 Base-Rate Ratio: Hard y_cls vs Soft mean_p", fontweight="bold")
axes[0].legend(fontsize=7.9, frameon=False); axes[0].grid(alpha=0.22)

if CONDS_L3:
    sep_r = df_m_r34[(df_m_r34["cohort"]=="L3_Sev_All6") & (df_m_r34["month"]==9)].set_index("denominator")
    order = ["Static_AllYear_meanP", "Seasonal_AprSep_meanP", "Monthly_S8_y_cls", "Monthly_Aligned_meanP"]
    labs  = ["Static\nAnnual", "Apr–Sep\nmean_p", "Monthly\ny_cls (S8)", "Monthly\nmean_p (Aligned)"]
    vals_drift = [sep_r.loc[o, "avg_day_dNLL"] for o in order]
    vals_conc  = [sep_r.loc[o, "concordant_dNLL"] for o in order]
    x = np.arange(4); w = 0.36
    axes[1].bar(x - w/2, vals_drift, w, color="#c73e3a", alpha=0.88, label="Avg-Day Drift ΔNLL (+ = worse)")
    axes[1].bar(x + w/2, vals_conc,  w, color="#2b5c8f", alpha=0.90, label="Concordant Lift ΔNLL (− = better)")
    axes[1].axhline(0.0, color="black", lw=0.9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labs, fontsize=8.2)
    axes[1].set_ylabel("ΔNLL = NLL(M4+W) − NLL(M4)")
    axes[1].set_title("(B) Peak-Season Sep (L3, ResNet-34): Drift vs Lift", fontweight="bold")
    axes[1].legend(fontsize=8.0, frameon=False); axes[1].grid(axis="y", alpha=0.22)
else:
    axes[1].axis("off")
fig.suptitle("Stage 9b (#2): Aligning Monthly Fusion Denominators to Stage 4's Soft mean_p Estimator", y=1.02, fontsize=11.3, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig9b_1_monthly_estimator_alignment.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 9b.2 — MobileNetV3-Large SegOnly vs ResNet-34 V2_SegCORAL (Clean + L3 Per-Family)
fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))
if CONDS_L3:
    fam_short = [c.replace("_L3", "").replace("_", "\n") for c in CONDS_L3]
    x = np.arange(len(CONDS_L3)); w = 0.36
    r34_l3 = df_comp[(df_comp["group"].isin(CONDS_L3)) & (df_comp["model"].str.startswith("ResNet34"))].set_index("group").loc[CONDS_L3]
    mbv_l3 = df_comp[(df_comp["group"].isin(CONDS_L3)) & (df_comp["model"].str.startswith("MobileNetV3"))].set_index("group").loc[CONDS_L3]

    axes[0].bar(x - w/2, r34_l3["QWK"], w, color="#2b5c8f", label="ResNet-34 V2_SegCORAL (24.61M)")
    axes[0].bar(x + w/2, mbv_l3["QWK"], w, color="#3b9a7c", label="MobileNetV3 SegOnly (4.58M)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(fam_short, fontsize=7.6)
    axes[0].set_ylabel("QWK (Locked Test)"); axes[0].set_ylim(0, 1.05)
    axes[0].set_title("(A) L3 Severe Shift: QWK by Family", fontweight="bold")
    axes[0].legend(fontsize=7.6, frameon=False, loc="lower left"); axes[0].grid(axis="y", alpha=0.22)

    axes[1].bar(x - w/2, r34_l3["HFP_pct"], w, color="#2b5c8f", label="ResNet-34")
    axes[1].bar(x + w/2, mbv_l3["HFP_pct"], w, color="#3b9a7c", label="MobileNetV3")
    axes[1].set_xticks(x); axes[1].set_xticklabels(fam_short, fontsize=7.6)
    axes[1].set_ylabel("Healthy False-Positive %"); axes[1].set_title("(B) L3 Severe Shift: Healthy FP %", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.22)

    axes[2].bar(x, mbv_l3["Conf90_Cov_All"], 0.55, color="#3b9a7c", alpha=0.88, label="MobileNetV3 90% Cov (All)")
    axes[2].axhline(0.90, color="#c73e3a", ls="--", lw=1.4, label="Target 90% Coverage")
    for i, v in enumerate(mbv_l3["Conf90_Cov_All"].values):
        axes[2].text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=7.6)
    axes[2].set_xticks(x); axes[2].set_xticklabels(fam_short, fontsize=7.6)
    axes[2].set_ylabel("Empirical Coverage"); axes[2].set_ylim(0, 1.08)
    axes[2].set_title("(C) MobileNetV3 Conformal 90% Coverage (L3)", fontweight="bold")
    axes[2].legend(fontsize=7.6, frameon=False, loc="lower left"); axes[2].grid(axis="y", alpha=0.22)
fig.suptitle("Stage 9b (#3): Calibrated Edge Tier (MobileNetV3-Large SegOnly) vs ResNet-34 Under L3 Stress", y=1.02, fontsize=11.3, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig9b_2_mbv3_vs_r34_calibration_stress.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig 9b.3 — Asymmetric Cost Curve (L3 & Clean, lambda=1..20)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
for ci, (coh, title_s) in enumerate([("Clean", "(A) Clean Locked Test (n=106)"), ("L3_Sev_All6", "(B) L3 Severe Shift (All 6 Families)")]):
    ax = axes[ci]
    clist = ["clean"] if coh == "Clean" else CONDS_L3
    if not clist:
        ax.axis("off"); continue
    r34_m4, r34_b0, mbv_m4, mbv_b0 = [], [], [], []
    for lam in LAMBDAS:
        Lm = build_3tier_cost_matrix(lam)
        r34_m4.append(np.mean([100.0 * bayes_opt_cost_vec(r34_cache[c][0], y_tst, Lm)[1].mean() for c in clist]))
        r34_b0.append(np.mean([100.0 * bayes_opt_cost_vec(make_b0_hard(r34_cache[c][1]), y_tst, Lm)[1].mean() for c in clist]))
        mbv_m4.append(np.mean([100.0 * bayes_opt_cost_vec(mbv3_cond_cache[c][0], y_tst, Lm)[1].mean() for c in clist]))
        mbv_b0.append(np.mean([100.0 * bayes_opt_cost_vec(make_b0_hard(mbv3_cond_cache[c][1]), y_tst, Lm)[1].mean() for c in clist]))
    ax.plot(LAMBDAS, r34_b0, "--s", color="#2b5c8f", alpha=0.55, lw=1.6, label="ResNet-34 B0 Hard")
    ax.plot(LAMBDAS, r34_m4, "-o",  color="#2b5c8f", lw=2.2, label="ResNet-34 M4 Calibrated")
    ax.plot(LAMBDAS, mbv_b0, "--^", color="#3b9a7c", alpha=0.55, lw=1.6, label="MobileNetV3 B0 Hard")
    ax.plot(LAMBDAS, mbv_m4, "-d",  color="#3b9a7c", lw=2.2, label="MobileNetV3 M4 Calibrated")
    ax.set_xlabel("Illustrative Penalty Ratio λ = C_FN / C_FP")
    ax.set_ylabel("Expected Cost per 100 Leaves")
    ax.set_title(title_s, fontweight="bold"); ax.grid(alpha=0.22)
    if ci == 0: ax.legend(fontsize=8.0, frameon=False, loc="upper left")
fig.suptitle("Stage 9b (#3): 3-Tier Operational Expected Cost — Calibrated MobileNetV3 vs ResNet-34", y=1.02, fontsize=11.3, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig9b_3_mbv3_vs_r34_cost_triage.png", dpi=300, bbox_inches="tight")
plt.close(fig)

artifacts = sorted([p for p in OUT_DIR.rglob("*") if p.is_file()])
stage9b_summary = {
    "stage": "09b_alignment_edge_cal", "image_version": IMG_VER, "dataset_sha256": ds_sha,
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "runtime_sec": round(time.time() - t_stage_start, 2),
    "device": str(DEVICE), "gpu_name": gpu_name,
    "estimator_alignment_mean_abs_ratioR2_minus_1_aprsep": {
        "static_annual": round(float(np.mean(np.abs(df_align[df_align["is_apr_sep"]]["ratio_R2_static"] - 1.0))), 4),
        "stage8_ycls": round(float(np.mean(np.abs(df_align[df_align["is_apr_sep"]]["ratio_R2_S8_ycls"] - 1.0))), 4),
        "aligned_meanp_non_test": round(float(np.mean(np.abs(df_align[df_align["is_apr_sep"]]["ratio_R2_aligned_meanp"] - 1.0))), 4),
        "train_only_meanp_diag": round(float(np.mean(np.abs(df_align[df_align["is_apr_sep"]]["ratio_R2_train_meanp"] - 1.0))), 4),
    },
    "mbv3_calibration": mbv3_cal_params,
    "paired_bootstrap_mbv3_minus_r34": paired_stats,
    "headline_comparison": df_comp[df_comp["group"].isin(["Clean", "L2_Mod_All6", "L3_Sev_All6"])].to_dict(orient="records"),
    "artifact_sha256": {str(p.relative_to(OUT_DIR)): sha256_file(p) for p in artifacts},
}
(OUT_DIR / "stage9b_summary.json").write_text(json.dumps(stage9b_summary, indent=2), encoding="utf-8")

print("\n" + "=" * 92)
print(f"STAGE 9B COMPLETE in {time.time() - t_stage_start:.1f}s | {len(artifacts)} artifacts + stage9b_summary.json saved to:")
print(f"  {OUT_DIR}")
print("  Read-only dirs (frozen_sensor/, data_registry/, 01_..09_) were NOT modified.")
print("=" * 92)
