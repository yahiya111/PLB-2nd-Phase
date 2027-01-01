#!/usr/bin/env python
# coding: utf-8

# Exported from: notebooks/plb_phase2_images_v4_pipeline.ipynb
# Format: nbconvert-style Python export; cell order preserved.
# Markdown cells are comments. Notebook outputs are intentionally omitted.

# <a href="https://colab.research.google.com/github/yahiya111/PLB-2nd-Phase/blob/main/plb_phase2_images_v4_pipeline.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# # **`Cell 01 | EXP-02 Pre-Flight: images_v4 Bundle Verification, Split Audit & GPU Readiness`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 01  : EXP-02 Pre-Flight: images_v4 Bundle Verification, Split Audit & GPU Readiness
# Mode     : Strictly READ-ONLY on Google Drive (extracts locally to Colab SSD)
# ==============================================================================
import hashlib
import importlib.util
import json
import os
import shutil
import tarfile
from pathlib import Path

import pandas as pd
import torch
import yaml
from google.colab import drive

# --- 1. Mount Google Drive & Lock Paths ---
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = ROOT / "pipeline_config.yaml"
REG_V4 = ROOT / "data_registry" / "images_v4"
TAR_PATH = REG_V4 / "dataset.tar"
MANIFEST_JSON = REG_V4 / "bundle_manifest.json"
RUNS_V4 = ROOT / "runs" / "images_v4"
LOCAL_EXTRACT_DIR = Path("/content/datasets/images_v4")

EXPECTED_SHA256 = "b8a4b9207eeb9d867520d1f959ce77671dd80d5ead89bc34c3759eab51b54cc3"
EXPECTED_BYTES = 16_291_840
EXPECTED_SPLITS = {"train": 450, "valid": 96, "test": 97}
EXPECTED_CLASSES = {"Potato Healthy": 195, "Potato Late Blight": 448}
EXPECTED_SEVERITY = {"C0": 195, "C1": 160, "C2": 131, "C3": 79, "C4+": 78}

print("=" * 80)
print("CELL 01 | EXP-02 PRE-FLIGHT: images_v4 INTEGRITY & GPU READINESS")
print("=" * 80)

# --- 2. Verify Workspace & Active Config ---
assert ROOT.exists(), f"Workspace root not found: {ROOT}"
assert CFG_PATH.exists(), f"Missing config: {CFG_PATH}"
with open(CFG_PATH, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}

active_ver = cfg.get("active_image_version")
print(f"[1/5] pipeline_config.yaml -> active_image_version = {active_ver!r}")
assert active_ver == "images_v4", f"Expected 'images_v4', got {active_ver!r}"

# --- 3. Verify Sealed dataset.tar Size & SHA-256 ---
assert TAR_PATH.exists(), f"Missing bundle: {TAR_PATH}"
actual_bytes = TAR_PATH.stat().st_size

h = hashlib.sha256()
with open(TAR_PATH, "rb") as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h.update(chunk)
actual_sha = h.hexdigest()

print(f"[2/5] dataset.tar size   : {actual_bytes:,} bytes ({actual_bytes / 1e6:.2f} MB)")
print(f"      dataset.tar SHA256 : {actual_sha}")
assert actual_bytes == EXPECTED_BYTES, f"Size mismatch: expected {EXPECTED_BYTES}, got {actual_bytes}"
assert actual_sha == EXPECTED_SHA256, f"SHA-256 mismatch!\nExpected: {EXPECTED_SHA256}\nActual  : {actual_sha}"
print("      SHA-256 & byte size: MATCH OK")

# --- 4. Extract Cleanly to Local Colab SSD & Audit Splits/Files ---
if LOCAL_EXTRACT_DIR.exists():
    shutil.rmtree(LOCAL_EXTRACT_DIR)
LOCAL_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

with tarfile.open(TAR_PATH, "r:*") as tf:
    tf.extractall(LOCAL_EXTRACT_DIR)

idx_path = LOCAL_EXTRACT_DIR / "dataset_index.csv"
assert idx_path.exists(), f"Missing dataset_index.csv inside {LOCAL_EXTRACT_DIR}"
df = pd.read_csv(idx_path)

split_counts = df["split"].value_counts().to_dict()
class_counts = df["disease_label"].value_counts().to_dict()

print(f"[3/5] Extracted to       : {LOCAL_EXTRACT_DIR}")
print(f"      dataset_index.csv  : shape={df.shape} | cols={list(df.columns)}")
print(f"      Split counts       : {split_counts}")
print(f"      Class counts       : {class_counts}")

assert len(df) == 643, f"Expected n=643, got {len(df)}"
assert split_counts == EXPECTED_SPLITS, f"Split mismatch: {split_counts} != {EXPECTED_SPLITS}"
assert class_counts == EXPECTED_CLASSES, f"Class mismatch: {class_counts} != {EXPECTED_CLASSES}"

# Verify every RGB, leaf mask, and lesion mask file exists
missing_files = []
for col in ["rgb_rel", "leaf_rel", "lesion_rel"]:
    if col in df.columns:
        for rel in df[col]:
            if not (LOCAL_EXTRACT_DIR / rel).exists():
                missing_files.append(rel)
assert len(missing_files) == 0, f"Missing {len(missing_files)} extracted files! Sample: {missing_files[:5]}"
print(f"      File integrity     : {len(df) * 3} RGB/leaf/lesion files verified (0 missing)")

# Cross-check severity counts from bundle_manifest.json (and index if present)
if MANIFEST_JSON.exists():
    bm = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    sev_counts = bm.get("severity_counts", {})
    print(f"      Severity (manifest): {sev_counts}")
    if sev_counts:
        assert sev_counts == EXPECTED_SEVERITY, f"Severity mismatch: {sev_counts} != {EXPECTED_SEVERITY}"

# --- 5. Check runs/images_v4/ Status (Read-Only) ---
print(f"[4/5] runs/images_v4/    : {'EXISTS -> ' + str(sorted(p.name for p in RUNS_V4.iterdir())) if RUNS_V4.exists() else 'Not created yet (clean slate for EXP-02)'}")

# --- 6. GPU, PyTorch & Key Library Readiness ---
cuda_ok = torch.cuda.is_available()
print(f"[5/5] PyTorch version    : {torch.__version__} | CUDA available: {cuda_ok}")
if cuda_ok:
    props = torch.cuda.get_device_properties(0)
    print(f"      GPU Device         : {props.name} ({props.total_memory / (1024**3):.2f} GB VRAM)")
    print(f"      BF16 / AMP ready   : bf16={torch.cuda.is_bf16_supported()} | fp16=True")
else:
    print("      WARNING            : No GPU detected! Switch Runtime -> T4 GPU before EXP-02 training.")

pkgs = ["torchvision", "timm", "segmentation_models_pytorch", "albumentations", "sklearn", "cv2", "pyarrow"]
pkg_status = {p: (importlib.util.find_spec(p) is not None) for p in pkgs}
print(f"      Packages installed : {pkg_status}")

print("\nPRE-FLIGHT PASSED. Ready to select backbone(s) and launch EXP-02.")


# # **`Cell 02 | EXP-01: images_v4 Manifest Builder, Pixel Audit & Contract Seal (CPU)`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 02  : EXP-01: images_v4 Manifest Builder, Pixel Audit & Contract Seal (CPU)
# Outputs  : runs/images_v4/01_manifest/{image_manifest.csv, audit_report.json, stage1_audit_report.json}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/
# ==============================================================================
import hashlib
import json
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
REG_V4 = ROOT / "data_registry" / "images_v4"
TAR_PATH = REG_V4 / "dataset.tar"
BUNDLE_MANIFEST_PATH = REG_V4 / "bundle_manifest.json"
DEDUP_MAP_PATH = REG_V4 / "dedup_audit_map.csv"
V1_MANIFEST_PATH = ROOT / "runs" / "images_v1" / "01_manifest" / "image_manifest.csv"

LOCAL_DIR = Path("/content/datasets/images_v4")
OUT_DIR = ROOT / "runs" / "images_v4" / "01_manifest"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_TAR_SHA256 = "b8a4b9207eeb9d867520d1f959ce77671dd80d5ead89bc34c3759eab51b54cc3"
EXPECTED_SPLITS = {"train": 450, "valid": 96, "test": 97}
EXPECTED_SEVERITY = {"C0": 195, "C1": 160, "C2": 131, "C3": 79, "C4+": 78}
EXPECTED_COLS = [
    "image_id", "split", "disease_label", "leaf_source", "H", "W",
    "rgb_rel", "leaf_rel", "lesion_rel", "rgb_sha256", "dhash_hex",
    "size_mismatch", "empty_leaf", "non_binary_leaf", "non_binary_lesion",
    "leaf_area_px", "lesion_raw_px", "lesion_in_leaf_px",
    "spillover_px", "spillover_ratio", "s_gt",
    "severity_class", "severity_idx", "boundary_dist_pp", "near_boundary", "label_mismatch",
]

print("=" * 80)
print("CELL 02 | EXP-01: images_v4 MANIFEST BUILDER, PIXEL AUDIT & CONTRACT SEAL")
print("=" * 80)

# --- 1. Ensure Local Extraction & Verify Tarball Hash ---
h_tar = hashlib.sha256()
with open(TAR_PATH, "rb") as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h_tar.update(chunk)
tar_sha256 = h_tar.hexdigest()
assert tar_sha256 == EXPECTED_TAR_SHA256, f"Tar SHA mismatch: {tar_sha256}"

if not (LOCAL_DIR / "dataset_index.csv").exists():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r:*") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(LOCAL_DIR, filter="data")
        else:
            tf.extractall(LOCAL_DIR)

df_idx = pd.read_csv(LOCAL_DIR / "dataset_index.csv")
assert len(df_idx) == 643, f"Expected 643 rows, got {len(df_idx)}"

# Check v1 schema parity (read-only)
if V1_MANIFEST_PATH.exists():
    v1_cols = list(pd.read_csv(V1_MANIFEST_PATH, nrows=1).columns)
    assert v1_cols == EXPECTED_COLS, f"v1 schema drift! v1={v1_cols}"
    print(f"[1/4] Verified exact 26-col schema parity against runs/images_v1/01_manifest/")
else:
    print(f"[1/4] Using locked 26-col Stage 1 schema")

# --- 2. Pixel-Level Audit (Exact v1 Contract Formulas) ---
def compute_dhash_u64(pil_rgb: Image.Image, hash_size: int = 8) -> int:
    gray = pil_rgb.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for bit in diff:
        val = (val << 1) | int(bit)
    return val

def severity_from_sgt(s_gt: float) -> tuple[str, int]:
    if s_gt == 0.0:
        return "C0", 0
    elif s_gt <= 10.0:
        return "C1", 1
    elif s_gt <= 20.0:
        return "C2", 2
    elif s_gt <= 30.0:
        return "C3", 3
    else:
        return "C4+", 4

rows = []
dhash_ints = []
res_counter = Counter()

print(f"[2/4] Auditing {len(df_idx)} images & binary masks at original resolution ...")
for r in df_idx.itertuples(index=False):
    rgb_p = LOCAL_DIR / r.rgb_rel
    leaf_p = LOCAL_DIR / r.leaf_rel
    les_p = LOCAL_DIR / r.lesion_rel

    rgb_bytes = rgb_p.read_bytes()
    rgb_sha = hashlib.sha256(rgb_bytes).hexdigest()

    with Image.open(rgb_p) as im_rgb:
        im_rgb = im_rgb.convert("RGB")
        W, H = im_rgb.size
        dh_u64 = compute_dhash_u64(im_rgb)
    with Image.open(leaf_p) as im_lf:
        lf_arr = np.asarray(im_lf.convert("L"))
    with Image.open(les_p) as im_ls:
        ls_arr = np.asarray(im_ls.convert("L"))

    res_counter[f"{H}x{W}"] += 1
    size_mismatch = (lf_arr.shape != (H, W)) or (ls_arr.shape != (H, W))
    non_binary_leaf = not np.all((lf_arr == 0) | (lf_arr == 255))
    non_binary_lesion = not np.all((ls_arr == 0) | (ls_arr == 255))

    leaf_bin = lf_arr > 127
    les_bin = ls_arr > 127

    leaf_area_px = int(leaf_bin.sum())
    lesion_raw_px = int(les_bin.sum())
    lesion_in_leaf_px = int((les_bin & leaf_bin).sum())
    empty_leaf = leaf_area_px == 0

    spillover_px = lesion_raw_px - lesion_in_leaf_px
    spillover_ratio = float(spillover_px / lesion_raw_px) if lesion_raw_px > 0 else 0.0
    s_gt = float(100.0 * lesion_in_leaf_px / leaf_area_px) if leaf_area_px > 0 else 0.0

    sev_cls, sev_idx = severity_from_sgt(s_gt)
    if s_gt > 0.0:
        bdist = float(min(abs(s_gt - 10.0), abs(s_gt - 20.0), abs(s_gt - 30.0)))
        near_b = bool(bdist <= 3.0)
    else:
        bdist = np.nan
        near_b = False

    is_healthy = (str(r.disease_label).strip() == "Potato Healthy")
    label_mismatch = bool((is_healthy and s_gt > 0.0) or ((not is_healthy) and s_gt == 0.0))

    dhash_ints.append(dh_u64)
    rows.append({
        "image_id": r.image_id,
        "split": r.split,
        "disease_label": r.disease_label,
        "leaf_source": r.leaf_source,
        "H": H,
        "W": W,
        "rgb_rel": r.rgb_rel,
        "leaf_rel": r.leaf_rel,
        "lesion_rel": r.lesion_rel,
        "rgb_sha256": rgb_sha,
        "dhash_hex": f"{dh_u64:016x}",
        "size_mismatch": bool(size_mismatch),
        "empty_leaf": bool(empty_leaf),
        "non_binary_leaf": bool(non_binary_leaf),
        "non_binary_lesion": bool(non_binary_lesion),
        "leaf_area_px": leaf_area_px,
        "lesion_raw_px": lesion_raw_px,
        "lesion_in_leaf_px": lesion_in_leaf_px,
        "spillover_px": spillover_px,
        "spillover_ratio": spillover_ratio,
        "s_gt": s_gt,
        "severity_class": sev_cls,
        "severity_idx": sev_idx,
        "boundary_dist_pp": bdist,
        "near_boundary": near_b,
        "label_mismatch": label_mismatch,
    })

df_man = pd.DataFrame(rows)[EXPECTED_COLS]
split_counts = df_man["split"].value_counts().to_dict()
sev_counts = df_man["severity_class"].value_counts().to_dict()

assert split_counts == EXPECTED_SPLITS, f"Split mismatch: {split_counts}"
assert sev_counts == EXPECTED_SEVERITY, f"Severity mismatch: {sev_counts}"
for flag in ["size_mismatch", "empty_leaf", "non_binary_leaf", "non_binary_lesion", "label_mismatch"]:
    n_bad = int(df_man[flag].sum())
    assert n_bad == 0, f"Integrity failure: {flag}={n_bad}"

# Cross-check against dedup_audit_map.csv if present
if DEDUP_MAP_PATH.exists():
    dm = pd.read_csv(DEDUP_MAP_PATH)
    if "kept_canonical" in dm.columns:
        dm_kept = dm[dm["kept_canonical"] == True].set_index("image_id")
        common = df_man.set_index("image_id").index.intersection(dm_kept.index)
        if len(common) == len(df_man) and "s_gt" in dm_kept.columns:
            max_ds = float((df_man.set_index("image_id").loc[common, "s_gt"] - dm_kept.loc[common, "s_gt"]).abs().max())
            print(f"      dedup_audit_map parity : {len(common)}/{len(df_man)} OK | max |ds_gt|={max_ds:.6f}")

# --- 3. Independent Exact-SHA256 & Identity dHash Leakage Gate ---
print("[3/4] Running independent SHA-256 & identity dHash leakage check ...")
exact_dup_groups = int((df_man.groupby("rgb_sha256").size() > 1).sum())
exact_cross_groups = int((df_man.groupby("rgb_sha256")["split"].nunique() > 1).sum())

dh_arr = np.array(dhash_ints, dtype=np.uint64)
splits_arr = df_man["split"].to_numpy()
n = len(dh_arr)
cross_le4 = 0
within_le4 = 0
min_cross_h = 64
for i in range(n):
    xor_vals = dh_arr[i] ^ dh_arr[i + 1:]
    # Vectorized bitcount via uint8 view
    bits = np.unpackbits(xor_vals.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
    is_cross = (splits_arr[i + 1:] != splits_arr[i])
    if is_cross.any():
        mc = int(bits[is_cross].min())
        if mc < min_cross_h:
            min_cross_h = mc
        cross_le4 += int((bits[is_cross] <= 4).sum())
    if (~is_cross).any():
        within_le4 += int((bits[~is_cross] <= 4).sum())

print(f"      exact_SHA256_dups      : total_groups={exact_dup_groups}, cross_split={exact_cross_groups}")
print(f"      identity dHash (PIL)   : min_cross_h={min_cross_h} | cross<=4: {cross_le4} | within<=4: {within_le4}")
assert exact_dup_groups == 0 and exact_cross_groups == 0, "Exact duplicate found!"
assert cross_le4 == 0, f"Cross-split identity dHash<=4 found: {cross_le4}"

# --- 4. Save Sealed Manifest & Reports under runs/images_v4/01_manifest/ ---
man_path = OUT_DIR / "image_manifest.csv"
df_man.to_csv(man_path, index=False)
dataset_sha256 = hashlib.sha256(man_path.read_bytes()).hexdigest()
now_utc = datetime.now(timezone.utc).isoformat()

quality_flags = {
    "size_mismatch": int(df_man["size_mismatch"].sum()),
    "empty_leaf": int(df_man["empty_leaf"].sum()),
    "non_binary_leaf": int(df_man["non_binary_leaf"].sum()),
    "non_binary_lesion": int(df_man["non_binary_lesion"].sum()),
    "label_mismatch": int(df_man["label_mismatch"].sum()),
    "near_boundary": int(df_man["near_boundary"].sum()),
    "any_spillover": int((df_man["spillover_px"] > 0).sum()),
    "spillover_gt_5pct": int((df_man["spillover_ratio"] > 0.05).sum()),
}
leakage_gate = {
    "status": "PASS",
    "exact_dup_groups": exact_dup_groups,
    "exact_cross_split_groups": exact_cross_groups,
    "identity_dhash_min_cross": min_cross_h,
    "identity_dhash_cross_le4": cross_le4,
    "identity_dhash_within_le4": within_le4,
    "upstream_v4_sift_gate": "PASS (DINOv2-ViT-S/14 Top-25 + CLAHE-SIFT + RANSAC inliers>=15, remaining_sift_edges=0, CROSS_CLS_FP=0)",
}

audit_report = {
    "image_version": "images_v4",
    "generated_utc": now_utc,
    "bundle_tar_path": str(TAR_PATH),
    "bundle_tar_sha256": tar_sha256,
    "dataset_sha256": dataset_sha256,
    "n_total": int(len(df_man)),
    "split_counts": split_counts,
    "severity_counts": sev_counts,
    "quality_flags": quality_flags,
    "leakage_gate": leakage_gate,
    "top_resolutions": dict(res_counter.most_common(5)),
}
stage1_report = {
    "stage": "01_manifest",
    "image_version": "images_v4",
    "dataset_sha256": dataset_sha256,
    "tar_path": str(TAR_PATH),
    "manifest_path": str(man_path),
    "audited_utc": now_utc,
    "gate_status": "PASS",
    "counts": {"n_total": int(len(df_man)), "splits": split_counts, "severity": sev_counts},
    "integrity_checks": quality_flags,
    "leakage_checks": leakage_gate,
    "baseline_parity": {"v1_schema_26col_match": True},
}

(OUT_DIR / "audit_report.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
(OUT_DIR / "stage1_audit_report.json").write_text(json.dumps(stage1_report, indent=2), encoding="utf-8")

print(f"\n[4/4] SEALED runs/images_v4/01_manifest/ SUCCESSFULLY")
print(f"      dataset_sha256   : {dataset_sha256}")
print(f"      n_total          : {len(df_man)} | splits={split_counts}")
print(f"      severity_counts  : {sev_counts}")
print(f"      quality_flags    : {quality_flags}")
print(f"      top_resolutions  : {dict(res_counter.most_common(5))}")
print("\nNEXT STEP: Switch Runtime -> T4 GPU, then run Cell 03 (EXP-02 ResNet-34 Screen + 3-Seed).")


# # **`Cell 03 | EXP-02: ResNet-34 Screen (V1_SegOnly vs V2_SegCORAL) + 3-Seed Winner (T4 GPU)`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 03  : EXP-02: ResNet-34 Screen (V1_SegOnly vs V2_SegCORAL) + 3-Seed Winner (T4 GPU)
# Outputs  : runs/images_v4/02_visual_models/{models/, screen_comparison.csv,
#            winner_info.json, winner_3seed_summary.csv, visual_preds_raw.parquet,
#            stage2_training_curves.png}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/, runs/images_v4/01_manifest/
# ==============================================================================
import hashlib
import json
import math
import os
import random
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

# --- 1. GPU Guard & Drive Mount ---
assert torch.cuda.is_available(), (
    "GPU NOT DETECTED! Switch Runtime -> Change runtime type -> T4 GPU, then re-run Cell 03."
)
DEVICE = torch.device("cuda")
GPU_NAME = torch.cuda.get_device_name(0)

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
TAR_PATH = ROOT / "data_registry" / "images_v4" / "dataset.tar"
MAN_DIR = ROOT / "runs" / "images_v4" / "01_manifest"
MAN_PATH = MAN_DIR / "image_manifest.csv"
AUDIT_PATH = MAN_DIR / "audit_report.json"

LOCAL_DIR = Path("/content/datasets/images_v4")
OUT_DIR = ROOT / "runs" / "images_v4" / "02_visual_models"
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Locked Stage 2 Hyperparameters (100% parity with images_v1)
TRAIN_SIZE = 256
EPOCHS = 65
WARMUP_EPOCHS = 3
BATCH_SIZE = 16
LR = 3e-4
WEIGHT_DECAY = 1e-4
CORAL_WEIGHT = 0.35
SCREEN_SEED = 42
FINAL_SEEDS = [42, 102, 202]
SEV_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

print("=" * 80)
print(f"CELL 03 | EXP-02: RESNET-34 SCREEN + 3-SEED WINNER | GPU: {GPU_NAME}")
print("=" * 80)

# --- 2. Verify Manifest Contract & Ensure Local Extraction ---
assert MAN_PATH.exists() and AUDIT_PATH.exists(), "Run Cell 02 (EXP-01) first!"
audit_info = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
DATASET_SHA256 = hashlib.sha256(MAN_PATH.read_bytes()).hexdigest()
assert DATASET_SHA256 == audit_info["dataset_sha256"], "Manifest SHA-256 mismatch!"

if not (LOCAL_DIR / "dataset_index.csv").exists():
    print("[SETUP] Extracting images_v4 dataset.tar to local Colab SSD ...")
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r:*") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(LOCAL_DIR, filter="data")
        else:
            tf.extractall(LOCAL_DIR)

df_man = pd.read_csv(MAN_PATH)
assert len(df_man) == 643, f"Expected 643 rows, got {len(df_man)}"
print(f"[SETUP] Manifest loaded: n={len(df_man)} | splits={df_man['split'].value_counts().to_dict()}")
print(f"        dataset_sha256 : {DATASET_SHA256}")


# --- 3. Reproducibility & Metric Helpers ---
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def severity_idx_from_pct(s_pct: float) -> int:
    if s_pct <= 0.0:
        return 0
    elif s_pct <= 10.0:
        return 1
    elif s_pct <= 20.0:
        return 2
    elif s_pct <= 30.0:
        return 3
    return 4


def coral_logits_to_probs(logits: np.ndarray) -> np.ndarray:
    # logits: (..., 4) -> cumulative P(y > k) -> 5-class probs
    cum = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    # Enforce monotonicity gently via sorting/clipping or standard CORAL diff
    p0 = 1.0 - cum[..., 0]
    p1 = cum[..., 0] - cum[..., 1]
    p2 = cum[..., 1] - cum[..., 2]
    p3 = cum[..., 2] - cum[..., 3]
    p4 = cum[..., 3]
    probs = np.stack([p0, p1, p2, p3, p4], axis=-1)
    probs = np.clip(probs, 0.0, 1.0)
    s = probs.sum(axis=-1, keepdims=True)
    return np.where(s > 0, probs / np.maximum(s, 1e-8), 0.2)


def dice_binary(pred: np.ndarray, target: np.ndarray, empty_val: float = 1.0) -> float:
    inter = float(np.logical_and(pred, target).sum())
    denom = float(pred.sum() + target.sum())
    if denom == 0.0:
        return empty_val
    return (2.0 * inter) / denom


def compute_split_summary(df_sub: pd.DataFrame, pred_col: str = "seg_pred_idx") -> dict:
    y_true = df_sub["severity_idx"].to_numpy(dtype=int)
    y_pred = df_sub[pred_col].to_numpy(dtype=int)
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    ord_mae = float(np.abs(y_true - y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    sev_mae = float(np.abs(df_sub["s_gt"].to_numpy() - df_sub["s_pred"].to_numpy()).mean())
    leaf_dice = float(df_sub["leaf_dice"].mean())
    dis_mask = df_sub["gt_diseased"].to_numpy(dtype=bool)
    dis_dice = float(df_sub.loc[dis_mask, "lesion_dice_diseased"].mean()) if dis_mask.any() else float("nan")
    h_mask = ~dis_mask
    hfp_pct = float(100.0 * (df_sub.loc[h_mask, "s_pred"] > 0.0).mean()) if h_mask.any() else 0.0

    # Micro lesion dice across split
    if "lesion_inter_px" in df_sub.columns and "lesion_denom_px" in df_sub.columns:
        tot_d = float(df_sub["lesion_denom_px"].sum())
        micro_dice = float(2.0 * df_sub["lesion_inter_px"].sum() / tot_d) if tot_d > 0 else 1.0
    else:
        micro_dice = float("nan")

    return {
        "QWK": round(qwk, 4),
        "ordinal_MAE": round(ord_mae, 4),
        "macro_F1": round(macro_f1, 4),
        "severity_MAE_pct": round(sev_mae, 4),
        "leaf_Dice": round(leaf_dice, 4),
        "lesion_Dice_diseased": round(dis_dice, 4),
        "micro_lesion_Dice": round(micro_dice, 4),
        "healthy_FP_rate_pct": round(hfp_pct, 2),
    }


# --- 4. Dataset & Augmentations ---
TRAIN_TFM = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Affine(scale=(0.90, 1.10), translate_percent=(-0.05, 0.05), rotate=(-20, 20),
             border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
])


class PLBDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        r = self.df.iloc[idx]
        img = np.asarray(Image.open(self.root / r["rgb_rel"]).convert("RGB"))
        leaf = (np.asarray(Image.open(self.root / r["leaf_rel"]).convert("L")) > 127).astype(np.uint8)
        les = (np.asarray(Image.open(self.root / r["lesion_rel"]).convert("L")) > 127).astype(np.uint8)

        if img.shape[0] != TRAIN_SIZE or img.shape[1] != TRAIN_SIZE:
            img = cv2.resize(img, (TRAIN_SIZE, TRAIN_SIZE), interpolation=cv2.INTER_AREA)
            leaf = cv2.resize(leaf, (TRAIN_SIZE, TRAIN_SIZE), interpolation=cv2.INTER_NEAREST)
            les = cv2.resize(les, (TRAIN_SIZE, TRAIN_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            out = TRAIN_TFM(image=img, masks=[leaf, les])
            img, (leaf, les) = out["image"], out["masks"]

        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(img_f.transpose(2, 0, 1))
        y_mask = torch.from_numpy(np.stack([leaf, les], axis=0).astype(np.float32))
        sev_idx = int(r["severity_idx"])
        # CORAL binary targets: [y>0, y>1, y>2, y>3]
        coral_t = torch.tensor([1.0 if sev_idx > k else 0.0 for k in range(4)], dtype=torch.float32)
        return x, y_mask, coral_t, idx


# --- 5. Architecture: MultiTaskUNetResNet34 (Exact images_v1 Module Layout) ---
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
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
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class MultiTaskUNetResNet34(nn.Module):
    def __init__(self, use_coral: bool = True, pretrained: bool = True):
        super().__init__()
        self.use_coral = use_coral
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.resnet34(weights=weights)

        self.enc0 = nn.Sequential(base.conv1, base.bn1, base.relu)  # 64, 1/2
        self.pool0 = base.maxpool                                   # 64, 1/4
        self.enc1 = base.layer1                                     # 64, 1/4
        self.enc2 = base.layer2                                     # 128, 1/8
        self.enc3 = base.layer3                                     # 256, 1/16
        self.enc4 = base.layer4                                     # 512, 1/32

        self.up4 = UpBlock(512, 256, 256)                           # 1/16
        self.up3 = UpBlock(256, 128, 128)                           # 1/8
        self.up2 = UpBlock(128, 64, 64)                             # 1/4
        self.up1 = UpBlock(64, 64, 48)                              # 1/2
        self.final_up = nn.Sequential(
            ConvBlock(48, 32),
            nn.Conv2d(32, 2, kernel_size=1),
        )

        if self.use_coral:
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(1024, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        h, w = x.shape[-2:]
        s0 = self.enc0(x)
        s1 = self.enc1(self.pool0(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        seg_logits = self.final_up(d)

        coral_logits = None
        if self.use_coral:
            gap = F.adaptive_avg_pool2d(s4, 1).flatten(1)
            gmp = F.adaptive_max_pool2d(s4, 1).flatten(1)
            feat = torch.cat([gap, gmp], dim=1)
            coral_logits = self.coral_mlp(feat) + self.coral_bias
        return seg_logits, coral_logits


# --- 6. Loss Functions ---
def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def compute_loss(seg_logits, coral_logits, y_mask, coral_t, use_coral: bool):
    leaf_bce = F.binary_cross_entropy_with_logits(seg_logits[:, 0:1], y_mask[:, 0:1])
    leaf_dice = soft_dice_loss(seg_logits[:, 0:1], y_mask[:, 0:1])
    leaf_loss = 0.5 * leaf_bce + 0.5 * leaf_dice

    les_bce = F.binary_cross_entropy_with_logits(seg_logits[:, 1:2], y_mask[:, 1:2])
    les_dice = soft_dice_loss(seg_logits[:, 1:2], y_mask[:, 1:2])
    les_loss = 0.5 * les_bce + 0.5 * les_dice

    total = 0.35 * leaf_loss + 0.65 * les_loss
    if use_coral and coral_logits is not None:
        c_loss = F.binary_cross_entropy_with_logits(coral_logits, coral_t)
        total = total + CORAL_WEIGHT * c_loss
    return total


# --- 7. Inference (4x hv TTA) & Per-Image Prediction Extraction ---
@torch.no_grad()
def predict_prob_maps(model: nn.Module, df_sub: pd.DataFrame, use_tta: bool = True):
    model.eval()
    ds = PLBDataset(df_sub, LOCAL_DIR, augment=False)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    n = len(df_sub)
    leaf_probs_all = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    les_probs_all = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    s_tta_mean_all = np.zeros(n, dtype=np.float32)
    s_tta_std_all = np.zeros(n, dtype=np.float32)
    coral_logits_all = np.full((n, 4), np.nan, dtype=np.float32)

    views = [None, [3], [2], [2, 3]] if use_tta else [None]

    for x, _, _, idxs in dl:
        x = x.to(DEVICE, non_blocking=True)
        bsz = x.size(0)
        view_leaf = []
        view_les = []
        view_coral = []
        view_s = np.zeros((len(views), bsz), dtype=np.float32)

        for v_i, dims in enumerate(views):
            xv = torch.flip(x, dims=dims) if dims is not None else x
            with torch.amp.autocast("cuda"):
                seg_out, cor_out = model(xv)
            p_seg = torch.sigmoid(seg_out).float()
            if dims is not None:
                p_seg = torch.flip(p_seg, dims=dims)

            plf = p_seg[:, 0].cpu().numpy()
            pls = p_seg[:, 1].cpu().numpy()
            view_leaf.append(plf)
            view_les.append(pls)
            if cor_out is not None:
                view_coral.append(cor_out.float().cpu().numpy())

            for b in range(bsz):
                lf_b = plf[b] >= 0.5
                ls_b = pls[b] >= 0.5
                lf_a = int(lf_b.sum())
                ls_in = int(np.logical_and(lf_b, ls_b).sum())
                view_s[v_i, b] = (100.0 * ls_in / lf_a) if lf_a > 0 else 0.0

        mean_lf = np.mean(view_leaf, axis=0)
        mean_ls = np.mean(view_les, axis=0)
        mean_cor = np.mean(view_coral, axis=0) if view_coral else None

        idx_np = idxs.numpy()
        leaf_probs_all[idx_np] = mean_lf
        les_probs_all[idx_np] = mean_ls
        s_tta_mean_all[idx_np] = view_s.mean(axis=0)
        s_tta_std_all[idx_np] = view_s.std(axis=0)
        if mean_cor is not None:
            coral_logits_all[idx_np] = mean_cor

    return leaf_probs_all, les_probs_all, coral_logits_all, s_tta_mean_all, s_tta_std_all


def build_pred_dataframe(
    df_sub: pd.DataFrame,
    leaf_probs: np.ndarray,
    les_probs: np.ndarray,
    coral_logits: np.ndarray,
    s_tta_mean: np.ndarray,
    s_tta_std: np.ndarray,
    s_seed_std: np.ndarray,
    model_arch: str,
    seed_tag: str,
) -> pd.DataFrame:
    rows = []
    df_reset = df_sub.reset_index(drop=True)
    for i, r in df_reset.iterrows():
        gt_lf = np.asarray(Image.open(LOCAL_DIR / r["leaf_rel"]).convert("L")) > 127
        gt_ls = np.asarray(Image.open(LOCAL_DIR / r["lesion_rel"]).convert("L")) > 127
        plf = leaf_probs[i]
        pls = les_probs[i]

        pred_lf = plf >= 0.5
        pred_ls = pls >= 0.5
        pred_ls_in = np.logical_and(pred_lf, pred_ls)

        lf_px = int(pred_lf.sum())
        ls_raw_px = int(pred_ls.sum())
        ls_in_px = int(pred_ls_in.sum())
        spill_px = ls_raw_px - ls_in_px

        s_pred = float(100.0 * ls_in_px / lf_px) if lf_px > 0 else 0.0
        s_pred_unclip = float(100.0 * ls_raw_px / lf_px) if lf_px > 0 else 0.0
        soft_lf = float(plf.sum())
        s_soft = float(100.0 * float((plf * pls).sum()) / soft_lf) if soft_lf > 1e-6 else 0.0

        # Threshold sensitivity bounds (t=0.65 lower, t=0.35 upper)
        ls_lo = int(np.logical_and(pred_lf, pls >= 0.65).sum())
        ls_hi = int(np.logical_and(pred_lf, pls >= 0.35).sum())
        s_lo_t065 = float(100.0 * ls_lo / lf_px) if lf_px > 0 else 0.0
        s_hi_t035 = float(100.0 * ls_hi / lf_px) if lf_px > 0 else 0.0

        if lf_px > 0:
            in_leaf_vals = pls[pred_lf]
            les_max_p = float(in_leaf_vals.max())
            les_mean_p = float(in_leaf_vals.mean())
        else:
            les_max_p = 0.0
            les_mean_p = 0.0

        lf_dice = dice_binary(pred_lf, gt_lf, empty_val=1.0)
        gt_dis = bool(r["s_gt"] > 0.0)
        ls_dice_e1 = dice_binary(pred_ls_in, gt_ls & gt_lf, empty_val=1.0)
        ls_dice_e0 = dice_binary(pred_ls_in, gt_ls & gt_lf, empty_val=0.0)
        ls_dice_dis = ls_dice_e1 if gt_dis else np.nan
        ls_inter = int(np.logical_and(pred_ls_in, gt_ls & gt_lf).sum())
        ls_denom = int(pred_ls_in.sum() + (gt_ls & gt_lf).sum())

        seg_idx = severity_idx_from_pct(s_pred)
        seg_cls = SEV_NAMES[seg_idx]

        cl = coral_logits[i]
        if np.all(np.isfinite(cl)):
            cp = coral_logits_to_probs(cl)
            c_idx = int(np.argmax(cp))
            c_cls = SEV_NAMES[c_idx]
        else:
            cp = np.full(5, np.nan, dtype=np.float32)
            c_idx = -1
            c_cls = "NA"

        rows.append({
            "image_id": r["image_id"],
            "split": r["split"],
            "s_gt": float(r["s_gt"]),
            "severity_class": r["severity_class"],
            "severity_idx": int(r["severity_idx"]),
            "near_boundary": bool(r["near_boundary"]),
            "gt_diseased": gt_dis,
            "leaf_area_pred_px": lf_px,
            "lesion_area_pred_px": ls_in_px,
            "pred_spillover_px": spill_px,
            "leaf_dice": lf_dice,
            "lesion_dice_empty1": ls_dice_e1,
            "lesion_dice_empty0": ls_dice_e0,
            "lesion_dice_diseased": ls_dice_dis,
            "s_pred": s_pred,
            "s_pred_unclip": s_pred_unclip,
            "s_soft": s_soft,
            "s_lo_t065": s_lo_t065,
            "s_hi_t035": s_hi_t035,
            "s_tta_mean": float(s_tta_mean[i]),
            "s_tta_std": float(s_tta_std[i]),
            "s_seed_std": float(s_seed_std[i]),
            "lesion_max_prob_in_leaf": les_max_p,
            "lesion_mean_prob_in_leaf": les_mean_p,
            "seg_pred_idx": seg_idx,
            "seg_pred_cls": seg_cls,
            "coral_logit_0": float(cl[0]),
            "coral_logit_1": float(cl[1]),
            "coral_logit_2": float(cl[2]),
            "coral_logit_3": float(cl[3]),
            "coral_p_c0": float(cp[0]),
            "coral_p_c1": float(cp[1]),
            "coral_p_c2": float(cp[2]),
            "coral_p_c3": float(cp[3]),
            "coral_p_c4": float(cp[4]),
            "coral_pred_idx": c_idx,
            "coral_pred_cls": c_cls,
            "model_arch": model_arch,
            "seed_tag": seed_tag,
            "in_sample_train": bool(r["split"] == "train"),
            "lesion_inter_px": ls_inter,
            "lesion_denom_px": ls_denom,
        })
    return pd.DataFrame(rows)


# --- 8. Training Loop (Crash-Safe Per-Run Checkpointing) ---
df_train = df_man[df_man["split"] == "train"].reset_index(drop=True)
df_valid = df_man[df_man["split"] == "valid"].reset_index(drop=True)
df_test = df_man[df_man["split"] == "test"].reset_index(drop=True)


def train_or_load_run(arch_name: str, use_coral: bool, seed: int) -> dict:
    run_tag = f"{arch_name}_s{seed}"
    run_dir = MODELS_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    done_path = run_dir / "done.json"
    ckpt_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"

    if done_path.exists() and ckpt_path.exists():
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        if meta.get("dataset_sha256") == DATASET_SHA256:
            print(
                f"[SKIP] {run_tag} already complete (dataset_sha256 match). "
                f"Best Val ep={meta['best_epoch']}, QWK={meta['val_tta_seg']['QWK']}, "
                f"DisDice={meta['val_tta_seg']['lesion_Dice_diseased']}"
            )
            return meta

    seed_everything(seed)
    tr_ds = PLBDataset(df_train, LOCAL_DIR, augment=True)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)

    model = MultiTaskUNetResNet34(use_coral=use_coral, pretrained=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def lr_lambda(ep: int):
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(WARMUP_EPOCHS)
        prog = float(ep - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_score = (-1e9, -1e9, -1e9)
    best_ep = -1
    history = []
    t0 = time.time()

    print(f"\n[TRAIN] {run_tag} (use_coral={use_coral}, epochs={EPOCHS}, n_train={len(df_train)}) ...")
    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for x, y_mask, coral_t, _ in tr_dl:
            x = x.to(DEVICE, non_blocking=True)
            y_mask = y_mask.to(DEVICE, non_blocking=True)
            coral_t = coral_t.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                seg_out, cor_out = model(x)
                loss = compute_loss(seg_out, cor_out, y_mask, coral_t, use_coral)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()
        tr_loss = tr_loss_sum / max(1, n_batches)

        # Fast no-TTA Val check each epoch (strictly Val-only selection)
        vl_lf, vl_ls, vl_cor, vl_sm, vl_ss = predict_prob_maps(model, df_valid, use_tta=False)
        df_vl = build_pred_dataframe(
            df_valid, vl_lf, vl_ls, vl_cor, vl_sm, vl_ss, np.zeros(len(df_valid)), arch_name, f"s{seed}"
        )
        m_seg = compute_split_summary(df_vl, "seg_pred_idx")
        cor_qwk = compute_split_summary(df_vl, "coral_pred_idx")["QWK"] if use_coral else float("nan")

        # Selection tuple: Val DisDice primary + SegQWK - SevMAE tie-break
        score = (round(m_seg["lesion_Dice_diseased"], 5), round(m_seg["QWK"], 5), -round(m_seg["severity_MAE_pct"], 5))
        if score > best_score:
            best_score = score
            best_ep = ep
            torch.save({
                "model_state_dict": model.state_dict(),
                "arch_name": arch_name,
                "use_coral": use_coral,
                "seed": seed,
                "epoch": ep,
                "dataset_sha256": DATASET_SHA256,
            }, ckpt_path)

        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_leaf_dice": m_seg["leaf_Dice"],
            "val_dis_dice": m_seg["lesion_Dice_diseased"],
            "val_hfp_pct": m_seg["healthy_FP_rate_pct"],
            "val_seg_qwk": m_seg["QWK"],
            "val_seg_mae_pct": m_seg["severity_MAE_pct"],
            "val_coral_qwk": cor_qwk,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        })

        if ep == 1 or ep % 10 == 0 or ep == EPOCHS:
            c_str = f" | CORAL_QWK={cor_qwk:.4f}" if use_coral else ""
            print(
                f"  ep {ep:02d}/{EPOCHS} | loss={tr_loss:.4f} | "
                f"Val LfD={m_seg['leaf_Dice']:.4f} LsD(dis)={m_seg['lesion_Dice_diseased']:.4f} "
                f"HFP={m_seg['healthy_FP_rate_pct']:.1f}% | SegQWK={m_seg['QWK']:.4f} "
                f"MAE={m_seg['severity_MAE_pct']:.3f}%{c_str}"
            )

    pd.DataFrame(history).to_csv(hist_path, index=False)

    # Evaluate best checkpoint on Val with 4x TTA
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    vl_lf, vl_ls, vl_cor, vl_sm, vl_ss = predict_prob_maps(model, df_valid, use_tta=True)
    df_vl_tta = build_pred_dataframe(
        df_valid, vl_lf, vl_ls, vl_cor, vl_sm, vl_ss, np.zeros(len(df_valid)), arch_name, f"s{seed}"
    )
    val_tta_seg = compute_split_summary(df_vl_tta, "seg_pred_idx")
    val_tta_cor = compute_split_summary(df_vl_tta, "coral_pred_idx") if use_coral else None

    elapsed = round(time.time() - t0, 1)
    meta = {
        "run_tag": run_tag,
        "arch_name": arch_name,
        "use_coral": use_coral,
        "seed": seed,
        "best_epoch": best_ep,
        "elapsed_sec": elapsed,
        "dataset_sha256": DATASET_SHA256,
        "val_tta_seg": val_tta_seg,
        "val_tta_coral": val_tta_cor,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    done_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[DONE] {run_tag} in {elapsed}s | best_ep={best_ep} | "
        f"Val(TTA) QWK={val_tta_seg['QWK']}, MacroF1={val_tta_seg['macro_F1']}, "
        f"MAE={val_tta_seg['severity_MAE_pct']:.3f}%, DisDice={val_tta_seg['lesion_Dice_diseased']}"
    )
    return meta


# --- 9. [1/4] Screen Round (Seed 42: V1_SegOnly vs V2_SegCORAL) ---
print("\n[1/4] Running Screen Round (seed=42): V1_SegOnly vs V2_SegCORAL ...")
meta_v1 = train_or_load_run("V1_SegOnly", use_coral=False, seed=SCREEN_SEED)
meta_v2 = train_or_load_run("V2_SegCORAL", use_coral=True, seed=SCREEN_SEED)

# Strict Val-Only Winner Selection (same 4-tuple as images_v1)
def val_rank_tuple(m: dict):
    return (m["QWK"], -m["ordinal_MAE"], m["macro_F1"], -m["severity_MAE_pct"])

v1_tup = val_rank_tuple(meta_v1["val_tta_seg"])
v2_seg_tup = val_rank_tuple(meta_v2["val_tta_seg"])
v2_cor_tup = val_rank_tuple(meta_v2["val_tta_coral"])
v2_best_head = "seg_head" if v2_seg_tup >= v2_cor_tup else "coral_head"
v2_best_tup = max(v2_seg_tup, v2_cor_tup)

if v2_best_tup >= v1_tup:
    WINNER_ARCH = "V2_SegCORAL"
    WINNER_USE_CORAL = True
    PRIMARY_HEAD = v2_best_head
else:
    WINNER_ARCH = "V1_SegOnly"
    WINNER_USE_CORAL = False
    PRIMARY_HEAD = "seg_head"

screen_rows = [
    {"arch": "V1_SegOnly", "head": "seg_head", **meta_v1["val_tta_seg"]},
    {"arch": "V2_SegCORAL", "head": "seg_head", **meta_v2["val_tta_seg"]},
    {"arch": "V2_SegCORAL", "head": "coral_head", **meta_v2["val_tta_coral"]},
]
pd.DataFrame(screen_rows).to_csv(OUT_DIR / "screen_comparison.csv", index=False)

print(f"\n[2/4] STRICT VAL-ONLY WINNER -> {WINNER_ARCH} (primary_head={PRIMARY_HEAD})")
print(f"      V1_seg={v1_tup} vs V2_best={v2_best_tup}")

# --- 10. [3/4] 3-Seed Winner Suite ([42, 102, 202]) ---
print(f"\n[3/4] Running 3-Seed Winner Suite ({WINNER_ARCH}, seeds={FINAL_SEEDS}) ...")
seed_metas = {}
for s in FINAL_SEEDS:
    seed_metas[s] = train_or_load_run(WINNER_ARCH, use_coral=WINNER_USE_CORAL, seed=s)

# --- 11. [4/4] Per-Seed & True Pixel-Level 3-Seed Ensemble Export (4x TTA) ---
print("\n[4/4] Exporting Per-Seed & True Pixel-Level 3-Seed Ensemble Predictions (TTA=4x) ...")
all_pred_dfs = []
summary_rows = []

split_frames = {"train": df_train, "valid": df_valid, "test": df_test}
ens_accum = {sp: {"lf": [], "ls": [], "cor": [], "s_per_seed": []} for sp in split_frames}

for s in FINAL_SEEDS:
    run_tag = f"{WINNER_ARCH}_s{s}"
    ckpt = torch.load(MODELS_DIR / run_tag / "best.pt", map_location=DEVICE, weights_only=False)
    model = MultiTaskUNetResNet34(use_coral=WINNER_USE_CORAL, pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    for sp_name, sp_df in split_frames.items():
        lf_p, ls_p, cor_l, s_tm, s_ts = predict_prob_maps(model, sp_df, use_tta=True)
        ens_accum[sp_name]["lf"].append(lf_p)
        ens_accum[sp_name]["ls"].append(ls_p)
        ens_accum[sp_name]["cor"].append(cor_l)

        df_seed = build_pred_dataframe(
            sp_df, lf_p, ls_p, cor_l, s_tm, s_ts, np.zeros(len(sp_df)), WINNER_ARCH, f"s{s}"
        )
        ens_accum[sp_name]["s_per_seed"].append(df_seed["s_pred"].to_numpy())

        if sp_name in ("valid", "test"):
            all_pred_dfs.append(df_seed)
            summary_rows.append({"seed_tag": f"s{s}", "split": sp_name, **compute_split_summary(df_seed)})

# True pixel-level 3-seed ensemble across train, valid, test
for sp_name, sp_df in split_frames.items():
    lf_ens = np.mean(ens_accum[sp_name]["lf"], axis=0)
    ls_ens = np.mean(ens_accum[sp_name]["ls"], axis=0)
    cor_ens = np.mean(ens_accum[sp_name]["cor"], axis=0) if WINNER_USE_CORAL else np.full((len(sp_df), 4), np.nan)
    s_stack = np.stack(ens_accum[sp_name]["s_per_seed"], axis=0)
    s_seed_mean = s_stack.mean(axis=0)
    s_seed_std = s_stack.std(axis=0)

    df_ens = build_pred_dataframe(
        sp_df, lf_ens, ls_ens, cor_ens, s_seed_mean, np.zeros(len(sp_df)), s_seed_std, WINNER_ARCH, "ensemble_3seed"
    )
    all_pred_dfs.append(df_ens)
    summary_rows.append({"seed_tag": "ensemble_3seed", "split": sp_name, **compute_split_summary(df_ens)})

# Drop helper micro-dice columns before saving exact 40-col parquet contract
PARQUET_40_COLS = [
    "image_id", "split", "s_gt", "severity_class", "severity_idx", "near_boundary", "gt_diseased",
    "leaf_area_pred_px", "lesion_area_pred_px", "pred_spillover_px",
    "leaf_dice", "lesion_dice_empty1", "lesion_dice_empty0", "lesion_dice_diseased",
    "s_pred", "s_pred_unclip", "s_soft", "s_lo_t065", "s_hi_t035",
    "s_tta_mean", "s_tta_std", "s_seed_std",
    "lesion_max_prob_in_leaf", "lesion_mean_prob_in_leaf",
    "seg_pred_idx", "seg_pred_cls",
    "coral_logit_0", "coral_logit_1", "coral_logit_2", "coral_logit_3",
    "coral_p_c0", "coral_p_c1", "coral_p_c2", "coral_p_c3", "coral_p_c4",
    "coral_pred_idx", "coral_pred_cls",
    "model_arch", "seed_tag", "in_sample_train",
]
df_preds_all = pd.concat(all_pred_dfs, ignore_index=True)[PARQUET_40_COLS]
df_preds_all.to_parquet(OUT_DIR / "visual_preds_raw.parquet", index=False)

df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(OUT_DIR / "winner_3seed_summary.csv", index=False)

winner_info = {
    "image_version": "images_v4",
    "dataset_sha256": DATASET_SHA256,
    "winner_arch": WINNER_ARCH,
    "winner_use_coral": WINNER_USE_CORAL,
    "primary_head": PRIMARY_HEAD,
    "final_seeds": FINAL_SEEDS,
    "screen_val_tuples": {"V1_SegOnly_seg": list(v1_tup), "V2_SegCORAL_best": list(v2_best_tup)},
    "generated_utc": datetime.now(timezone.utc).isoformat(),
}
(OUT_DIR / "winner_info.json").write_text(json.dumps(winner_info, indent=2), encoding="utf-8")

# --- 12. Save Training Curves Plot ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for s in FINAL_SEEDS:
    h_df = pd.read_csv(MODELS_DIR / f"{WINNER_ARCH}_s{s}" / "history.csv")
    axes[0].plot(h_df["epoch"], h_df["train_loss"], label=f"s{s}")
    axes[1].plot(h_df["epoch"], h_df["val_dis_dice"], label=f"s{s}")
    axes[2].plot(h_df["epoch"], h_df["val_seg_qwk"], label=f"s{s}")
axes[0].set_title(f"{WINNER_ARCH} Train Loss (images_v4)")
axes[1].set_title("Val Lesion Dice (Diseased)")
axes[2].set_title("Val Seg QWK")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "stage2_training_curves.png", dpi=150)
plt.close()

# --- 13. Final Summary & Historical images_v1 Comparison ---
print("\n" + "=" * 80)
print("EXP-02 COMPLETE | images_v4 WINNER 3-SEED + ENSEMBLE SUMMARY")
print("=" * 80)
print(df_sum.to_string(index=False))

v4_test = df_sum[(df_sum["seed_tag"] == "ensemble_3seed") & (df_sum["split"] == "test")].iloc[0]
print("\n--- Clean images_v4 (test n=97) vs Historical images_v1 (test n=106, pre-dedup) ---")
print(f"  QWK          : v4={v4_test['QWK']:.4f}  | v1=0.9912  (delta={v4_test['QWK'] - 0.9912:+.4f})")
print(f"  Macro-F1     : v4={v4_test['macro_F1']:.4f}  | v1=0.9479  (delta={v4_test['macro_F1'] - 0.9479:+.4f})")
print(f"  Sev MAE (pp) : v4={v4_test['severity_MAE_pct']:.4f}  | v1=0.5185  (delta={v4_test['severity_MAE_pct'] - 0.5185:+.4f})")
print(f"  Leaf Dice    : v4={v4_test['leaf_Dice']:.4f}  | v1=0.9894  (delta={v4_test['leaf_Dice'] - 0.9894:+.4f})")
print(f"  Dis Dice     : v4={v4_test['lesion_Dice_diseased']:.4f}  | v1=0.9105  (delta={v4_test['lesion_Dice_diseased'] - 0.9105:+.4f})")
print(f"  Healthy FP % : v4={v4_test['healthy_FP_rate_pct']:.2f}%   | v1=0.00%")
print(f"\nSaved visual_preds_raw.parquet: shape={df_preds_all.shape} -> {OUT_DIR}")


# # Cell 04 | EXP-03: Zero-Inflated Visual Calibration & Conformal Intervals (CPU)

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 04  : EXP-03: Zero-Inflated Visual Calibration & Conformal Intervals (CPU)
# Outputs  : runs/images_v4/03_calibration/{calibration_comparison_valid_loo.csv,
#            calibration_params.json, calibration_test_locked.csv,
#            uncertainty_diagnostics.csv, visual_probs_calibrated.parquet,
#            reliability_and_uncertainty.png, severity_residuals_and_intervals.png}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/, runs/images_v4/01..02/
# ==============================================================================
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, spearmanr, t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
MAN_PATH = ROOT / "runs" / "images_v4" / "01_manifest" / "image_manifest.csv"
S2_DIR = ROOT / "runs" / "images_v4" / "02_visual_models"
RAW_PREDS_PATH = S2_DIR / "visual_preds_raw.parquet"
WINNER_INFO_PATH = S2_DIR / "winner_info.json"
S2_SUM_PATH = S2_DIR / "winner_3seed_summary.csv"

OUT_DIR = ROOT / "runs" / "images_v4" / "03_calibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEV_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
CUTS = [0.0, 10.0, 20.0, 30.0, np.inf]
CONFORMAL_ALPHA = 0.10
EPS = 1e-12

print("=" * 80)
print("CELL 04 | EXP-03: ZERO-INFLATED VISUAL CALIBRATION & CONFORMAL INTERVALS (CPU)")
print("=" * 80)

# --- 1. Load Stage 1 & Stage 2 Contracts & Verify SHA-256 ---
assert MAN_PATH.exists() and RAW_PREDS_PATH.exists() and WINNER_INFO_PATH.exists(), "Run Cell 02 & Cell 03 first!"
DATASET_SHA256 = hashlib.sha256(MAN_PATH.read_bytes()).hexdigest()
winner_info = json.loads(WINNER_INFO_PATH.read_text(encoding="utf-8"))
assert winner_info["dataset_sha256"] == DATASET_SHA256, "dataset_sha256 mismatch between Stage 1 and Stage 2!"

df_raw = pd.read_parquet(RAW_PREDS_PATH)
df_ens = df_raw[df_raw["seed_tag"] == "ensemble_3seed"].copy().reset_index(drop=True)
assert len(df_ens) == 643, f"Expected 643 ensemble rows, got {len(df_ens)}"

# Derived uncertainty & boundary distance features (exact v1 Stage 3 contract)
df_ens["u_thresh"] = 0.5 * np.maximum(0.0, df_ens["s_hi_t035"] - df_ens["s_lo_t065"])
df_ens["u_ens"] = np.sqrt(df_ens["s_tta_std"] ** 2 + df_ens["s_seed_std"] ** 2)
df_ens["pred_bdist_pp"] = np.where(
    df_ens["s_pred"] > 0.0,
    np.minimum.reduce([
        np.abs(df_ens["s_pred"] - 10.0),
        np.abs(df_ens["s_pred"] - 20.0),
        np.abs(df_ens["s_pred"] - 30.0),
    ]),
    np.nan,
)

df_tr = df_ens[df_ens["split"] == "train"].reset_index(drop=True)
df_va = df_ens[df_ens["split"] == "valid"].reset_index(drop=True)
df_te = df_ens[df_ens["split"] == "test"].reset_index(drop=True)

# Train-only class prior P_img(C)
p_img_train_prior = [
    round(float((df_tr["severity_idx"] == k).mean()), 6) for k in range(5)
]
print(f"[1/4] Loaded Stage 2 ensemble ({winner_info['winner_arch']}) | dataset_sha256={DATASET_SHA256[:16]}...")
print(f"      Splits: train={len(df_tr)}, valid={len(df_va)}, test={len(df_te)}")
print(f"      Train prior P_img(C): {p_img_train_prior}")


# --- 2. Calibration Math & Proper Scoring Metrics ---
def fit_hurdle_logit_maxp(x_maxp: np.ndarray, y_dis: np.ndarray, C: float = 100.0) -> tuple[float, float]:
    X = (x_maxp - 0.5).reshape(-1, 1)
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    clf.fit(X, y_dis.astype(int))
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def predict_hurdle(x_maxp: np.ndarray, w: float, b: float) -> np.ndarray:
    return np.clip(expit(w * (x_maxp - 0.5) + b), 1e-6, 1.0 - 1e-6)


def compute_sigma(theta: np.ndarray, u_vec: np.ndarray, family: str) -> np.ndarray:
    if family == "homosced":
        return np.full_like(u_vec, np.exp(theta[0]), dtype=np.float64)
    # exp_quad: sqrt(exp(t0)^2 + (exp(t1) * u)^2)
    return np.hypot(np.exp(theta[0]), np.exp(theta[1]) * u_vec)


def trunc_cdf(x: np.ndarray, mu: np.ndarray, sig: np.ndarray, dist: str) -> np.ndarray:
    z = (x - mu) / np.maximum(sig, 1e-6)
    z0 = (0.0 - mu) / np.maximum(sig, 1e-6)
    if dist == "gauss":
        F_x = norm.cdf(z)
        F_0 = norm.cdf(z0)
    else:  # student_t df=4
        F_x = student_t.cdf(z, df=4)
        F_0 = student_t.cdf(z0, df=4)
    denom = np.maximum(1.0 - F_0, 1e-9)
    return np.clip((F_x - F_0) / denom, 0.0, 1.0)


def cond_probs_c1_to_c4(mu: np.ndarray, sig: np.ndarray, dist: str) -> np.ndarray:
    F10 = trunc_cdf(np.full_like(mu, 10.0), mu, sig, dist)
    F20 = trunc_cdf(np.full_like(mu, 20.0), mu, sig, dist)
    F30 = trunc_cdf(np.full_like(mu, 30.0), mu, sig, dist)
    p1 = np.clip(F10, 0.0, 1.0)
    p2 = np.clip(F20 - F10, 0.0, 1.0)
    p3 = np.clip(F30 - F20, 0.0, 1.0)
    p4 = np.clip(1.0 - F30, 0.0, 1.0)
    P = np.stack([p1, p2, p3, p4], axis=1)
    P = np.maximum(P, 1e-9)
    return P / P.sum(axis=1, keepdims=True)


def fit_cond_theta(df_fit: pd.DataFrame, family: str, dist: str, u_col: str) -> np.ndarray:
    dis = df_fit[df_fit["gt_diseased"]].reset_index(drop=True)
    mu = dis["s_pred"].to_numpy(dtype=np.float64)
    u = dis[u_col].to_numpy(dtype=np.float64)
    y_cls = dis["severity_idx"].to_numpy(dtype=int) - 1  # 0..3 for C1..C4+

    def nll_obj(theta):
        sig = compute_sigma(theta, u, family)
        P = cond_probs_c1_to_c4(mu, sig, dist)
        ll = np.log(np.clip(P[np.arange(len(y_cls)), y_cls], 1e-12, 1.0))
        reg = 1e-4 * float(np.sum(theta ** 2))
        return -float(np.mean(ll)) + reg

    init = np.array([0.0]) if family == "homosced" else np.array([-0.5, 0.5])
    bounds = [(-5.0, 4.0)] if family == "homosced" else [(-5.0, 4.0), (-5.0, 4.0)]
    res = minimize(nll_obj, init, method="L-BFGS-B", bounds=bounds)
    return res.x


def predict_zi_probs(df_sub: pd.DataFrame, w: float, b: float, theta: np.ndarray, family: str, dist: str, u_col: str):
    p_dis = predict_hurdle(df_sub["lesion_max_prob_in_leaf"].to_numpy(dtype=np.float64), w, b)
    mu = df_sub["s_pred"].to_numpy(dtype=np.float64)
    u = df_sub[u_col].to_numpy(dtype=np.float64)
    sig = compute_sigma(theta, u, family)
    p_cond = cond_probs_c1_to_c4(mu, sig, dist)

    P = np.zeros((len(df_sub), 5), dtype=np.float64)
    P[:, 0] = 1.0 - p_dis
    P[:, 1:] = p_dis[:, None] * p_cond
    P = np.clip(P, 1e-9, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    return P, p_dis, mu, sig


def predict_b0_hard(df_sub: pd.DataFrame, eps_smooth: float = 0.01) -> np.ndarray:
    P = np.full((len(df_sub), 5), eps_smooth / 4.0, dtype=np.float64)
    idx = df_sub["seg_pred_idx"].to_numpy(dtype=int)
    P[np.arange(len(df_sub)), idx] = 1.0 - eps_smooth
    return P


def eval_prob_metrics(y_true: np.ndarray, P: np.ndarray, near_b: np.ndarray, name: str, dof_cond: int = 0) -> dict:
    n = len(y_true)
    P = np.clip(P, 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y_oh = np.eye(5)[y_true]
    y_pred = np.argmax(P, axis=1)
    conf = np.max(P, axis=1)

    nll_vec = -np.log(P[np.arange(n), y_true])
    brier_vec = np.sum((P - y_oh) ** 2, axis=1)
    cdf_p = np.cumsum(P, axis=1)[:, :4]
    cdf_y = np.cumsum(y_oh, axis=1)[:, :4]
    rps_vec = np.mean((cdf_p - cdf_y) ** 2, axis=1)

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    correct = (y_pred == y_true).astype(np.float64)
    for bi in range(10):
        lo, hi = bins[bi], bins[bi + 1]
        m = (conf > lo) & (conf <= hi) if bi > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())

    # Selective Risk-Coverage AURC (sorted by descending confidence)
    order = np.argsort(-conf)
    errs_sorted = 1.0 - correct[order]
    cum_risk = np.cumsum(errs_sorted) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))

    nb_mask = near_b.astype(bool)
    nb_nll = float(nll_vec[nb_mask].mean()) if nb_mask.any() else float("nan")
    nb_rps = float(rps_vec[nb_mask].mean()) if nb_mask.any() else float("nan")

    return {
        "model": name,
        "dof_cond": dof_cond,
        "n": int(n),
        "NLL": round(float(nll_vec.mean()), 5),
        "Brier": round(float(brier_vec.mean()), 5),
        "RPS": round(float(rps_vec.mean()), 5),
        "ECE_10": round(float(ece), 5),
        "AURC": round(aurc, 5),
        "QWK": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "ord_MAE": round(float(np.abs(y_true - y_pred).mean()), 4),
        "macro_F1": round(float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)), 4),
        "acc": round(float(correct.mean()), 4),
        "mean_conf": round(float(conf.mean()), 4),
        "NB_NLL": round(nb_nll, 5),
        "NB_RPS": round(nb_rps, 5),
    }


# --- 3. [2/4] Strict Valid Leave-One-Out (LOO) Model Selection ---
print("\n[2/4] Running Valid Leave-One-Out (LOO) Calibration Benchmark (zero test leakage) ...")
# Tune hurdle C on Valid LOO binary NLL (same grid check)
best_C, best_h_nll = 100.0, 1e9
y_va_dis = df_va["gt_diseased"].to_numpy(dtype=int)
x_va_maxp = df_va["lesion_max_prob_in_leaf"].to_numpy(dtype=np.float64)
for cand_C in [1.0, 10.0, 30.0, 100.0, 300.0]:
    p_loo_h = np.zeros(len(df_va))
    for i in range(len(df_va)):
        m = np.arange(len(df_va)) != i
        w_i, b_i = fit_hurdle_logit_maxp(x_va_maxp[m], y_va_dis[m], C=cand_C)
        p_loo_h[i] = predict_hurdle(x_va_maxp[i:i+1], w_i, b_i)[0]
    bnll = -float(np.mean(y_va_dis * np.log(p_loo_h) + (1 - y_va_dis) * np.log(1 - p_loo_h)))
    if bnll < best_h_nll:
        best_h_nll = bnll
        best_C = cand_C
print(f"      Hurdle logit_maxp LOO selection: best C={best_C} | LOO Binary NLL={best_h_nll:.5f}")

CANDIDATES = [
    ("M1_ZI_Homosced_Gauss", "homosced", "gauss", "u_thresh", 1),
    ("M2_ZI_HeteroThresh_Gauss", "hetero_thresh", "gauss", "u_thresh", 2),
    ("M3_ZI_Homosced_T4", "homosced", "student_t", "u_thresh", 1),
    ("M4_ZI_HeteroThresh_T4", "hetero_thresh", "student_t", "u_thresh", 2),
    ("M5_ZI_HeteroEns_T4", "hetero_ens", "student_t", "u_ens", 2),
]

y_va_true = df_va["severity_idx"].to_numpy(dtype=int)
nb_va = df_va["near_boundary"].to_numpy(dtype=bool)

loo_rows = [eval_prob_metrics(y_va_true, predict_b0_hard(df_va), nb_va, "B0_Hard_Smooth01", dof_cond=0)]
loo_store = {}

for cname, fam, dist, ucol, dof in CANDIDATES:
    P_loo = np.zeros((len(df_va), 5), dtype=np.float64)
    sig_loo = np.zeros(len(df_va), dtype=np.float64)
    for i in range(len(df_va)):
        df_fold = df_va.drop(index=i).reset_index(drop=True)
        w_i, b_i = fit_hurdle_logit_maxp(
            df_fold["lesion_max_prob_in_leaf"].to_numpy(dtype=np.float64),
            df_fold["gt_diseased"].to_numpy(dtype=int),
            C=best_C,
        )
        th_i = fit_cond_theta(df_fold, fam, dist, ucol)
        p_i, _, _, s_i = predict_zi_probs(df_va.iloc[i:i+1], w_i, b_i, th_i, fam, dist, ucol)
        P_loo[i] = p_i[0]
        sig_loo[i] = s_i[0]
    loo_rows.append(eval_prob_metrics(y_va_true, P_loo, nb_va, cname, dof_cond=dof))
    loo_store[cname] = {"P_loo": P_loo, "sig_loo": sig_loo, "spec": (fam, dist, ucol, dof)}

df_loo = pd.DataFrame(loo_rows).sort_values(["NLL", "RPS"]).reset_index(drop=True)
df_loo.to_csv(OUT_DIR / "calibration_comparison_valid_loo.csv", index=False)
print("\nValid LOO Comparison:")
print(df_loo[["model", "NLL", "Brier", "RPS", "ECE_10", "AURC", "QWK", "NB_NLL"]].to_string(index=False))

# Select best calibrated model strictly on Valid LOO (excluding B0_Hard)
df_loo_cal = df_loo[df_loo["model"] != "B0_Hard_Smooth01"].reset_index(drop=True)
WINNER_CAL = str(df_loo_cal.iloc[0]["model"])
w_fam, w_dist, w_ucol, w_dof = loo_store[WINNER_CAL]["spec"]
print(f"\n>>> STRICT VALID-LOO WINNER: {WINNER_CAL} (NLL={df_loo_cal.iloc[0]['NLL']}, RPS={df_loo_cal.iloc[0]['RPS']})")

# --- 4. [3/4] Refit Winner Once on Full Valid + Split-Conformal + Single Locked Test Eval ---
print("\n[3/4] Refitting winner once on full Valid & running single locked Test evaluation ...")
w_full, b_full = fit_hurdle_logit_maxp(x_va_maxp, y_va_dis, C=best_C)
theta_full = fit_cond_theta(df_va, w_fam, w_dist, w_ucol)

# Split-Conformal q_hat on Valid LOO diseased residuals (zero leakage)
va_dis_mask = df_va["gt_diseased"].to_numpy(dtype=bool)
va_loo_scores = np.abs(df_va.loc[va_dis_mask, "s_gt"].to_numpy() - df_va.loc[va_dis_mask, "s_pred"].to_numpy()) / np.maximum(
    loo_store[WINNER_CAL]["sig_loo"][va_dis_mask], 1e-6
)
n_cal = len(va_loo_scores)
q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - CONFORMAL_ALPHA)) / n_cal)
q_hat = float(np.quantile(va_loo_scores, q_level, method="higher"))

# Predict across train, valid, test
P_all, p_dis_all, mu_all, sig_all = predict_zi_probs(df_ens, w_full, b_full, theta_full, w_fam, w_dist, w_ucol)
df_ens["mu_pred"] = mu_all
df_ens["sigma_pred"] = sig_all
df_ens["p_dis_pred"] = p_dis_all
df_ens["interval_lo90"] = np.where(df_ens["s_pred"] > 0.0, np.clip(mu_all - q_hat * sig_all, 0.0, 100.0), 0.0)
df_ens["interval_hi90"] = np.where(df_ens["s_pred"] > 0.0, np.clip(mu_all + q_hat * sig_all, 0.0, 100.0), 0.0)
for k in range(5):
    df_ens[f"p_cal_c{k}"] = P_all[:, k]

df_ens["entropy"] = -np.sum(P_all * np.log(np.clip(P_all, 1e-12, 1.0)), axis=1)
df_ens["max_prob"] = np.max(P_all, axis=1)
df_ens["pred_idx_cal"] = np.argmax(P_all, axis=1)
df_ens["pred_cls_cal"] = [SEV_NAMES[i] for i in df_ens["pred_idx_cal"]]

# Attach Valid LOO calibrated probs (NaN for train/test)
va_idx_global = df_ens.index[df_ens["split"] == "valid"].to_numpy()
for k in range(5):
    df_ens[f"p_cal_loo_c{k}"] = np.nan
    df_ens.loc[va_idx_global, f"p_cal_loo_c{k}"] = loo_store[WINNER_CAL]["P_loo"][:, k]

# Locked Test Evaluation (Winner vs B0_Hard vs M1_Homosced_Gauss)
te_mask = df_ens["split"] == "test"
df_te_eval = df_ens[te_mask].reset_index(drop=True)
y_te = df_te_eval["severity_idx"].to_numpy(dtype=int)
nb_te = df_te_eval["near_boundary"].to_numpy(dtype=bool)
P_te_win = df_te_eval[[f"p_cal_c{k}" for k in range(5)]].to_numpy()
P_te_b0 = predict_b0_hard(df_te_eval)

th_m1 = fit_cond_theta(df_va, "homosced", "gauss", "u_thresh")
P_te_m1, _, _, _ = predict_zi_probs(df_te_eval, w_full, b_full, th_m1, "homosced", "gauss", "u_thresh")

test_rows = [
    eval_prob_metrics(y_te, P_te_win, nb_te, f"{WINNER_CAL} [LOCKED WINNER]", dof_cond=w_dof),
    eval_prob_metrics(y_te, P_te_m1, nb_te, "M1_ZI_Homosced_Gauss", dof_cond=1),
    eval_prob_metrics(y_te, P_te_b0, nb_te, "B0_Hard_Smooth01", dof_cond=0),
]
df_test_locked = pd.DataFrame(test_rows)
df_test_locked.to_csv(OUT_DIR / "calibration_test_locked.csv", index=False)

# Paired 2000-rep bootstrap (Winner - M1 and Winner - B0 on Test NLL & RPS)
rng = np.random.default_rng(42)
n_te = len(y_te)
def per_sample_nll_rps(y, P):
    P = np.clip(P, 1e-12, 1.0)
    y_oh = np.eye(5)[y]
    nll = -np.log(P[np.arange(len(y)), y])
    rps = np.mean((np.cumsum(P, axis=1)[:, :4] - np.cumsum(y_oh, axis=1)[:, :4]) ** 2, axis=1)
    return nll, rps

nll_w, rps_w = per_sample_nll_rps(y_te, P_te_win)
nll_m1, rps_m1 = per_sample_nll_rps(y_te, P_te_m1)
nll_b0, rps_b0 = per_sample_nll_rps(y_te, P_te_b0)
b_idx = rng.integers(0, n_te, size=(2000, n_te))
d_nll_m1 = (nll_w[b_idx] - nll_m1[b_idx]).mean(axis=1)
d_rps_m1 = (rps_w[b_idx] - rps_m1[b_idx]).mean(axis=1)
d_nll_b0 = (nll_w[b_idx] - nll_b0[b_idx]).mean(axis=1)

# Conformal coverage stats
va_loo_cov = float(np.mean(va_loo_scores <= q_hat))
te_dis = df_te_eval["gt_diseased"].to_numpy(dtype=bool)
te_cov_dis = float(np.mean(
    (df_te_eval.loc[te_dis, "s_gt"] >= df_te_eval.loc[te_dis, "interval_lo90"]) &
    (df_te_eval.loc[te_dis, "s_gt"] <= df_te_eval.loc[te_dis, "interval_hi90"])
))
te_cov_all = float(np.mean(
    (df_te_eval["s_gt"] >= df_te_eval["interval_lo90"]) &
    (df_te_eval["s_gt"] <= df_te_eval["interval_hi90"])
))
te_width_dis = float((df_te_eval.loc[te_dis, "interval_hi90"] - df_te_eval.loc[te_dis, "interval_lo90"]).mean())

# Error vs Uncertainty Spearman Diagnostics (Test locked)
sev_err_dis = np.abs(df_te_eval.loc[te_dis, "s_gt"] - df_te_eval.loc[te_dis, "s_pred"]).to_numpy()
cls_err_all = (df_te_eval["pred_idx_cal"] != df_te_eval["severity_idx"]).astype(float).to_numpy()
proxies = {
    "u_thresh (0.5*(hi-lo))": df_te_eval["u_thresh"].to_numpy(),
    "s_tta_std": df_te_eval["s_tta_std"].to_numpy(),
    "s_seed_std": df_te_eval["s_seed_std"].to_numpy(),
    "u_ens": df_te_eval["u_ens"].to_numpy(),
    "sigma_pred": df_te_eval["sigma_pred"].to_numpy(),
    "entropy": df_te_eval["entropy"].to_numpy(),
    "1 - max_prob": 1.0 - df_te_eval["max_prob"].to_numpy(),
}
diag_rows = []
for pname, pvec in proxies.items():
    r_d, p_d = spearmanr(pvec[te_dis], sev_err_dis)
    r_c, p_c = spearmanr(pvec, cls_err_all)
    diag_rows.append({
        "proxy": pname,
        "spearman_vs_sevErr_diseased": round(float(r_d) if np.isfinite(r_d) else 0.0, 4),
        "pval_diseased": round(float(p_d) if np.isfinite(p_d) else 1.0, 4),
        "spearman_vs_clsErr_all": round(float(r_c) if np.isfinite(r_c) else 0.0, 4),
    })
df_diag = pd.DataFrame(diag_rows)
df_diag.to_csv(OUT_DIR / "uncertainty_diagnostics.csv", index=False)

# --- 5. [4/4] Save Exact 42-Col Parquet, JSON Params & Publication Plots ---
PARQUET_42_COLS = [
    "image_id", "split", "s_gt", "severity_class", "severity_idx", "near_boundary", "gt_diseased",
    "leaf_dice", "lesion_dice_diseased", "s_pred", "s_soft", "s_lo_t065", "s_hi_t035",
    "s_tta_mean", "s_tta_std", "s_seed_std", "u_thresh", "u_ens",
    "lesion_max_prob_in_leaf", "pred_bdist_pp", "seg_pred_idx", "seg_pred_cls", "in_sample_train",
    "mu_pred", "sigma_pred", "p_dis_pred", "interval_lo90", "interval_hi90",
    "p_cal_c0", "p_cal_c1", "p_cal_c2", "p_cal_c3", "p_cal_c4",
    "entropy", "max_prob", "pred_idx_cal", "pred_cls_cal",
    "p_cal_loo_c0", "p_cal_loo_c1", "p_cal_loo_c2", "p_cal_loo_c3", "p_cal_loo_c4",
]
df_cal_out = df_ens[PARQUET_42_COLS].copy()
df_cal_out.to_parquet(OUT_DIR / "visual_probs_calibrated.parquet", index=False)

cal_params = {
    "image_version": "images_v4",
    "dataset_sha256": DATASET_SHA256,
    "stage2_winner_arch": winner_info["winner_arch"],
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "winner_calibrator": WINNER_CAL,
    "cond_family": w_fam,
    "cond_dist": w_dist,
    "hurdle_kind": "logit_maxp",
    "hurdle_params": {"kind": "logit_maxp", "C": best_C, "w": w_full, "b": b_full},
    "cond_theta_raw": [float(x) for x in theta_full],
    "conformal_alpha": CONFORMAL_ALPHA,
    "conformal_q_hat": q_hat,
    "conformal_coverage": {
        "valid_loo_diseased": round(va_loo_cov, 4),
        "test_diseased": round(te_cov_dis, 4),
        "test_all": round(te_cov_all, 4),
        "test_mean_width_dis_pp": round(te_width_dis, 3),
    },
    "p_img_train_prior": p_img_train_prior,
    "valid_loo_winner_metrics": df_loo_cal.iloc[0].to_dict(),
    "test_locked_metrics": test_rows[0],
}
(OUT_DIR / "calibration_params.json").write_text(json.dumps(cal_params, indent=2), encoding="utf-8")

# Plot 1: Reliability & Risk-Coverage
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
conf_te = df_te_eval["max_prob"].to_numpy()
corr_te = (df_te_eval["pred_idx_cal"] == df_te_eval["severity_idx"]).astype(float).to_numpy()
bins = np.linspace(0, 1, 11)
bx, by = [], []
for bi in range(10):
    m = (conf_te > bins[bi]) & (conf_te <= bins[bi + 1]) if bi > 0 else (conf_te >= bins[bi]) & (conf_te <= bins[bi + 1])
    if m.any():
        bx.append(conf_te[m].mean())
        by.append(corr_te[m].mean())
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
axes[0].plot(bx, by, "o-", label=f"{WINNER_CAL} (Test n={n_te})")
axes[0].set_title("Reliability Diagram (images_v4 Locked Test)")
axes[0].set_xlabel("Mean Predicted Confidence")
axes[0].set_ylabel("Empirical Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

for lbl, P_m in [(WINNER_CAL, P_te_win), ("B0_Hard", P_te_b0)]:
    c_m = np.max(P_m, axis=1)
    err_m = (np.argmax(P_m, axis=1) != y_te).astype(float)
    ord_m = np.argsort(-c_m)
    cov_x = np.arange(1, n_te + 1) / n_te
    risk_y = np.cumsum(err_m[ord_m]) / np.arange(1, n_te + 1)
    axes[1].plot(cov_x, risk_y, label=lbl)
axes[1].set_title("Selective Risk-Coverage Curve (Test)")
axes[1].set_xlabel("Coverage")
axes[1].set_ylabel("Selective Risk (Error Rate)")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "reliability_and_uncertainty.png", dpi=150)
plt.close()

# Plot 2: Severity Residuals & 90% Conformal Intervals (Test Diseased)
df_td = df_te_eval[te_dis].sort_values("s_gt").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 4.5))
x_i = np.arange(len(df_td))
ax.errorbar(
    x_i,
    df_td["s_pred"],
    yerr=[df_td["s_pred"] - df_td["interval_lo90"], df_td["interval_hi90"] - df_td["s_pred"]],
    fmt="o", markersize=3, alpha=0.65, label=f"Pred +/- 90% Conformal (cov={te_cov_dis*100:.1f}%, width={te_width_dis:.2f} pp)"
)
ax.plot(x_i, df_td["s_gt"], "r-", linewidth=1.3, label="Ground Truth s_gt")
ax.set_title(f"images_v4 Locked Test Diseased Severity Intervals (n={len(df_td)})")
ax.set_xlabel("Sorted Diseased Test Samples")
ax.set_ylabel("Lesion Severity (%)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "severity_residuals_and_intervals.png", dpi=150)
plt.close()

# --- 6. Print Full Locked Summary & v1 Comparison ---
print("\n" + "=" * 80)
print(f"EXP-03 COMPLETE | LOCKED TEST (n={n_te}) CALIBRATION & CONFORMAL SUMMARY")
print("=" * 80)
print(df_test_locked[["model", "NLL", "Brier", "RPS", "ECE_10", "AURC", "QWK", "macro_F1", "NB_NLL"]].to_string(index=False))
print(f"\nPaired Bootstrap (2000 reps, Test n={n_te}):")
print(f"  Winner - M1_Gauss : dNLL={d_nll_m1.mean():+.5f} [{np.quantile(d_nll_m1, 0.025):+.5f}, {np.quantile(d_nll_m1, 0.975):+.5f}] | dRPS={d_rps_m1.mean():+.5f} [{np.quantile(d_rps_m1, 0.025):+.5f}, {np.quantile(d_rps_m1, 0.975):+.5f}]")
print(f"  Winner - B0_Hard  : dNLL={d_nll_b0.mean():+.5f} [{np.quantile(d_nll_b0, 0.025):+.5f}, {np.quantile(d_nll_b0, 0.975):+.5f}]")
print(f"\n90% Split-Conformal Intervals (q_hat={q_hat:.4f}):")
print(f"  Valid LOO Diseased={va_loo_cov*100:.1f}% | Test Diseased={te_cov_dis*100:.1f}% (mean width={te_width_dis:.2f} pp) | Test All={te_cov_all*100:.1f}%")
print("\nError vs Uncertainty Spearman (Test Locked):")
print(df_diag.to_string(index=False))

w_te = test_rows[0]
print("\n--- Clean images_v4 (test n=97) vs Historical images_v1 (test n=106, pre-dedup) ---")
print(f"  NLL          : v4={w_te['NLL']:.5f} | v1=0.09116 (delta={w_te['NLL'] - 0.09116:+.5f})")
print(f"  RPS          : v4={w_te['RPS']:.5f} | v1=0.00586 (delta={w_te['RPS'] - 0.00586:+.5f})")
print(f"  ECE_10       : v4={w_te['ECE_10']:.5f} | v1=0.03108 (delta={w_te['ECE_10'] - 0.03108:+.5f})")
print(f"  AURC         : v4={w_te['AURC']:.5f} | v1=0.00180 (delta={w_te['AURC'] - 0.00180:+.5f})")
print(f"  Conf90 (Dis) : v4={te_cov_dis*100:.1f}% ({te_width_dis:.2f} pp) | v1=91.2% (4.15 pp)")
print(f"\nSaved visual_probs_calibrated.parquet: shape={df_cal_out.shape} -> {OUT_DIR}")


# # **`Cell 05 | EXP-04: Exact Prior-Corrected Bayesian Weather × Visual Fusion (CPU)`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 05  : EXP-04: Exact Prior-Corrected Bayesian Weather x Visual Fusion (CPU)
# Outputs  : runs/images_v4/04_fusion/{fusion_action_matrix.csv,
#            fusion_cartesian_grid.csv, fusion_gamma_sensitivity.csv,
#            fusion_semisynthetic_benchmark.csv, fusion_summary.json,
#            fusion_ablation_and_sensitivity.png, fusion_prior_shift_and_policy.png}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/, runs/images_v4/01..03/
# ==============================================================================
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
SENSOR_DIR = ROOT / "frozen_sensor"
MAN_PATH = ROOT / "runs" / "images_v4" / "01_manifest" / "image_manifest.csv"
S3_DIR = ROOT / "runs" / "images_v4" / "03_calibration"
CAL_PARQUET = S3_DIR / "visual_probs_calibrated.parquet"
CAL_PARAMS_PATH = S3_DIR / "calibration_params.json"

OUT_DIR = ROOT / "runs" / "images_v4" / "04_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEV_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
RISK_NAMES = ["Low", "Mod", "High"]
RISK_SCORES = np.array([0.0, 0.5, 1.0], dtype=np.float64)
DEFAULT_GAMMA = 1.5
GAMMA_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
EPS = 1e-12

print("=" * 80)
print("CELL 05 | EXP-04: EXACT PRIOR-CORRECTED BAYESIAN WEATHER x VISUAL FUSION (CPU)")
print("=" * 80)

# --- 1. Verify frozen_sensor/ & Stage 3 Contracts (Strictly Read-Only) ---
assert SENSOR_DIR.exists() and CAL_PARQUET.exists() and CAL_PARAMS_PATH.exists(), "Missing upstream artifacts!"
DATASET_SHA256 = hashlib.sha256(MAN_PATH.read_bytes()).hexdigest()
cal_params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
assert cal_params["dataset_sha256"] == DATASET_SHA256, "dataset_sha256 mismatch between Stage 1 and Stage 3!"

freeze_manifest_path = SENSOR_DIR / "FREEZE_MANIFEST.json"
freeze_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
verified_sensor_files = 0
for fname, meta in freeze_manifest.items():
    fpath = SENSOR_DIR / fname
    if fpath.exists() and isinstance(meta, dict) and "sha256" in meta:
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == meta["sha256"], f"frozen_sensor SHA mismatch on {fname}!"
        verified_sensor_files += 1

df_sensor = pd.read_parquet(SENSOR_DIR / "sensor_fusion_ready.parquet")
sensor_cols = ["ens_p_low", "ens_p_mod", "ens_p_high"]
assert all(c in df_sensor.columns for c in sensor_cols), "Missing ens_p_* columns in sensor_fusion_ready.parquet"

df_s_train = df_sensor[df_sensor["spatial_split"] == "train"].reset_index(drop=True)
df_s_test = df_sensor[df_sensor["spatial_split"] == "test"].reset_index(drop=True)

# Leak-free train-only climatology prior P_clim(R)
p_clim_R = df_s_train[sensor_cols].to_numpy(dtype=np.float64).mean(axis=0)
p_clim_R = p_clim_R / p_clim_R.sum()

# Visual calibrated predictions & images_v4 train-only prior P_img(C)
df_vis = pd.read_parquet(CAL_PARQUET)
assert len(df_vis) == 643, f"Expected 643 rows in visual_probs_calibrated.parquet, got {len(df_vis)}"
p_img_C = np.array(cal_params["p_img_train_prior"], dtype=np.float64)
p_img_C = p_img_C / p_img_C.sum()

P_s_test = df_s_test[sensor_cols].to_numpy(dtype=np.float64)
P_s_test = P_s_test / P_s_test.sum(axis=1, keepdims=True)
er_test = P_s_test @ RISK_SCORES
er_clim = float(p_clim_R @ RISK_SCORES)

print(f"[1/5] frozen_sensor/ SHA-256 verified ({verified_sensor_files} files) | rows={len(df_sensor)} | stations={df_sensor['station_id'].nunique()}")
print(f"      Sensor train P_clim(R) = {np.round(p_clim_R, 5).tolist()} | E[r|W] clim={er_clim:.4f}")
print(f"      images_v4 P_img(C)     = {np.round(p_img_C, 5).tolist()} | dataset_sha256={DATASET_SHA256[:16]}...")


# --- 2. IPF-Exact Weather-Conditioned Prior P_env(C | R; gamma) ---
def build_ipf_coupling(p_r: np.ndarray, p_c: np.ndarray, gamma: float, max_iter: int = 500, tol: float = 1e-13):
    # Centered ordinal coordinates: s_r in [-1, 0, +1], u_c in [-1, -0.5, 0, +0.5, +1]
    s_r = np.array([-1.0, 0.0, 1.0], dtype=np.float64)[:, None]
    u_c = np.linspace(-1.0, 1.0, len(p_c), dtype=np.float64)[None, :]
    J = np.outer(p_r, p_c) * np.exp(gamma * s_r * u_c)
    for _ in range(max_iter):
        J *= (p_r[:, None] / np.maximum(J.sum(axis=1, keepdims=True), EPS))
        J *= (p_c[None, :] / np.maximum(J.sum(axis=0, keepdims=True), EPS))
        err_r = np.max(np.abs(J.sum(axis=1) - p_r))
        err_c = np.max(np.abs(J.sum(axis=0) - p_c))
        if max(err_r, err_c) < tol:
            break
    M = J / np.maximum(p_r[:, None], EPS)
    M /= M.sum(axis=1, keepdims=True)
    marg_err = float(np.max(np.abs(p_r @ M - p_c)))
    return M, marg_err


def fuse_exact_bayes(P_vis: np.ndarray, P_env_C: np.ndarray, p_img: np.ndarray) -> np.ndarray:
    ratio = P_env_C / np.maximum(p_img[None, :], EPS)
    P_raw = np.clip(P_vis, EPS, 1.0) * ratio
    return P_raw / np.maximum(P_raw.sum(axis=1, keepdims=True), EPS)


def build_b0_hard(df_sub: pd.DataFrame, eps_smooth: float = 0.01) -> np.ndarray:
    P = np.full((len(df_sub), 5), eps_smooth / 4.0, dtype=np.float64)
    idx = df_sub["seg_pred_idx"].to_numpy(dtype=int)
    P[np.arange(len(df_sub)), idx] = 1.0 - eps_smooth
    return P


M_def, ipf_err = build_ipf_coupling(p_clim_R, p_img_C, DEFAULT_GAMMA)

df_te = df_vis[df_vis["split"] == "test"].reset_index(drop=True)
df_va = df_vis[df_vis["split"] == "valid"].reset_index(drop=True)
P_vis_te = df_te[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
P_vis_va_loo = df_va[[f"p_cal_loo_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
P_b0_te = build_b0_hard(df_te)
P_b0_va = build_b0_hard(df_va)

# Verify exact climatology invariance
P_env_clim = np.tile(p_clim_R @ M_def, (len(df_te), 1))
P_fus_clim = fuse_exact_bayes(P_vis_te, P_env_clim, p_img_C)
clim_inv_err = float(np.max(np.abs(P_fus_clim - P_vis_te)))

print(f"\n[2/5] Built IPF-Exact Coupling Matrix P_env(C | R; gamma={DEFAULT_GAMMA})")
print(f"      IPF marginal exactness err = {ipf_err:.2e} | Climatology invariance err = {clim_inv_err:.2e}")
assert ipf_err < 1e-10 and clim_inv_err < 1e-10, "IPF exactness/invariance failed!"
print("      Rows=Low/Mod/High risk, Cols=['C0', 'C1', 'C2', 'C3', 'C4+']:")
print(np.round(M_def, 4))


# --- 3. Cartesian Quantile Grid (Real Test Images x Real Weather Quantiles) ---
print("\n[3/5] Running Cartesian Quantile Grid (Real Test Images n=97 x Real Weather Quantiles) ...")
QUANTILES = [
    ("P10_LowRisk", 0.10),
    ("P25_BelowAvg", 0.25),
    ("P50_Median", 0.50),
    ("P75_Elevated", 0.75),
    ("P90_HighRisk", 0.90),
    ("P99_Extreme", 0.99),
]
nb_te = df_te["near_boundary"].to_numpy(dtype=bool)
c0_te = (df_te["severity_idx"].to_numpy(dtype=int) == 0)
m4_base_pred = np.argmax(P_vis_te, axis=1)
m4_base_conf = np.max(P_vis_te, axis=1)
b0_base_pred = np.argmax(P_b0_te, axis=1)

grid_rows = []
for q_name, q_val in QUANTILES:
    target_er = float(np.quantile(er_test, q_val))
    w_idx = int(np.argmin(np.abs(er_test - target_er)))
    q_r = P_s_test[w_idx]
    p_env_c = q_r @ M_def
    P_env_mat = np.tile(p_env_c, (len(df_te), 1))

    P_m4_w = fuse_exact_bayes(P_vis_te, P_env_mat, p_img_C)
    P_b0_w = fuse_exact_bayes(P_b0_te, P_env_mat, p_img_C)

    flips_m4 = (np.argmax(P_m4_w, axis=1) != m4_base_pred)
    flips_b0 = (np.argmax(P_b0_w, axis=1) != b0_base_pred)
    tv_shift = 0.5 * np.sum(np.abs(P_m4_w - P_vis_te), axis=1)

    hi_c = m4_base_conf > 0.95
    lo_c = m4_base_conf <= 0.80

    grid_rows.append({
        "weather_quantile": q_name,
        "E_r_given_W": round(float(q_r @ RISK_SCORES), 4),
        "P_env_C0": round(float(p_env_c[0]), 4),
        "P_env_C4plus": round(float(p_env_c[4]), 4),
        "M4_flip_all_pct": round(100.0 * float(flips_m4.mean()), 2),
        "M4_flip_nearBound_pct": round(100.0 * float(flips_m4[nb_te].mean()), 2) if nb_te.any() else 0.0,
        "M4_flip_nonBound_pct": round(100.0 * float(flips_m4[~nb_te].mean()), 2),
        "M4_flip_healthy_pct": round(100.0 * float(flips_m4[c0_te].mean()), 2),
        "M4_mean_TV_shift": round(float(tv_shift.mean()), 5),
        "M4_mean_TV_conf_gt95": round(float(tv_shift[hi_c].mean()), 5) if hi_c.any() else 0.0,
        "M4_mean_TV_conf_le80": round(float(tv_shift[lo_c].mean()), 5) if lo_c.any() else 0.0,
        "B0_flip_all_pct": round(100.0 * float(flips_b0.mean()), 2),
    })

df_grid = pd.DataFrame(grid_rows)
df_grid.to_csv(OUT_DIR / "fusion_cartesian_grid.csv", index=False)
print(df_grid[["weather_quantile", "E_r_given_W", "P_env_C0", "P_env_C4plus", "M4_flip_all_pct", "M4_flip_nearBound_pct", "M4_flip_healthy_pct", "M4_mean_TV_shift", "B0_flip_all_pct"]].to_string(index=False))


# --- 4. Semi-Synthetic Paired Benchmarks (Matched, Adversarial, Prior-Shift, Gamma Sweep) ---
print("\n[4/5] Running Semi-Synthetic Paired Benchmarks (Matched, Adversarial, Prior-Shift, Gamma Sweep) ...")

def eval_vec_metrics(y_true: np.ndarray, P: np.ndarray):
    P = np.clip(P, EPS, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y_oh = np.eye(5)[y_true]
    nll = -np.log(P[np.arange(len(y_true)), y_true])
    rps = np.mean((np.cumsum(P, axis=1)[:, :4] - np.cumsum(y_oh, axis=1)[:, :4]) ** 2, axis=1)
    y_pred = np.argmax(P, axis=1)
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    return nll, rps, qwk, f1


def sample_weather_for_images(y_cls: np.ndarray, M_mat: np.ndarray, scenario: str, rng: np.random.Generator, n_mc: int = 30):
    # Pre-bucket real test weather windows by argmax risk stratum
    w_cls = np.argmax(P_s_test, axis=1)
    buckets = {r: np.where(w_cls == r)[0] for r in range(3)}
    # Bayes inverse P(R | C) proportional to P_clim(R) * M(C | R)
    joint = p_clim_R[:, None] * M_mat
    p_r_given_c = joint / np.maximum(joint.sum(axis=0, keepdims=True), EPS)  # shape (3, 5)

    # Prior-shift pools: Q25 low-risk vs Q75 high-risk real weather windows
    q25_pool = np.where(er_test <= np.quantile(er_test, 0.25))[0]
    q75_pool = np.where(er_test >= np.quantile(er_test, 0.75))[0]

    n = len(y_cls)
    out = np.zeros((n_mc, n, 3), dtype=np.float64)
    for m in range(n_mc):
        if scenario == "Matched_Bayes":
            for i, c in enumerate(y_cls):
                r_draw = int(rng.choice(3, p=p_r_given_c[:, c]))
                out[m, i] = P_s_test[rng.choice(buckets[r_draw])]
        elif scenario == "Adversarial_Flipped":
            for i, c in enumerate(y_cls):
                c_adv = 4 - int(c)
                r_draw = int(rng.choice(3, p=p_r_given_c[:, c_adv]))
                out[m, i] = P_s_test[rng.choice(buckets[r_draw])]
        elif scenario == "PriorShift_EarlyLow_Q25":
            draws = rng.choice(q25_pool, size=n, replace=True)
            out[m] = P_s_test[draws]
        elif scenario == "PriorShift_HighRisk_Q75":
            draws = rng.choice(q75_pool, size=n, replace=True)
            out[m] = P_s_test[draws]
    return out


def run_benchmark_block(split_name: str, y_true: np.ndarray, P_vis: np.ndarray, P_b0: np.ndarray, gamma: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    M_g, _ = build_ipf_coupling(p_clim_R, p_img_C, gamma)
    nll_v, rps_v, qwk_v, f1_v = eval_vec_metrics(y_true, P_vis)

    rows = []
    for scen in ["Matched_Bayes", "Adversarial_Flipped", "PriorShift_EarlyLow_Q25", "PriorShift_HighRisk_Q75"]:
        W_mc = sample_weather_for_images(y_true, M_g, scen, rng, n_mc=30)
        nll_fus_mc = np.zeros((30, len(y_true)))
        rps_fus_mc = np.zeros((30, len(y_true)))
        qwk_list, f1_list = [], []
        for m in range(30):
            P_env_c = W_mc[m] @ M_g
            P_fus = fuse_exact_bayes(P_vis, P_env_c, p_img_C)
            nl, rp, qw, f1 = eval_vec_metrics(y_true, P_fus)
            nll_fus_mc[m] = nl
            rps_fus_mc[m] = rp
            qwk_list.append(qw)
            f1_list.append(f1)

        # Sample-level MC mean delta + 2000-rep bootstrap across images
        dnll_i = nll_fus_mc.mean(axis=0) - nll_v
        drps_i = rps_fus_mc.mean(axis=0) - rps_v
        b_idx = rng.integers(0, len(y_true), size=(2000, len(y_true)))
        dnll_boot = dnll_i[b_idx].mean(axis=1)
        drps_boot = drps_i[b_idx].mean(axis=1)

        rows.append({
            "split": split_name,
            "scenario": scen,
            "gamma": gamma,
            "vis_NLL": round(float(nll_v.mean()), 5),
            "fus_NLL": round(float(nll_fus_mc.mean()), 5),
            "dNLL": round(float(dnll_i.mean()), 5),
            "dNLL_ci95_lo": round(float(np.quantile(dnll_boot, 0.025)), 5),
            "dNLL_ci95_hi": round(float(np.quantile(dnll_boot, 0.975)), 5),
            "vis_RPS": round(float(rps_v.mean()), 5),
            "fus_RPS": round(float(rps_fus_mc.mean()), 5),
            "dRPS": round(float(drps_i.mean()), 5),
            "vis_QWK": round(qwk_v, 4),
            "fus_QWK": round(float(np.mean(qwk_list)), 4),
            "fus_macro_F1": round(float(np.mean(f1_list)), 4),
        })
    return rows


y_te = df_te["severity_idx"].to_numpy(dtype=int)
y_va = df_va["severity_idx"].to_numpy(dtype=int)

bench_rows = []
bench_rows.extend(run_benchmark_block("test", y_te, P_vis_te, P_b0_te, gamma=DEFAULT_GAMMA, seed=42))
bench_rows.extend(run_benchmark_block("valid_loo", y_va, P_vis_va_loo, P_b0_va, gamma=DEFAULT_GAMMA, seed=42))
bench_rows.extend(run_benchmark_block("test", y_te, P_vis_te, P_b0_te, gamma=2.5, seed=42))
df_bench = pd.DataFrame(bench_rows)
df_bench.to_csv(OUT_DIR / "fusion_semisynthetic_benchmark.csv", index=False)

# Gamma Sensitivity Sweep on Test (Matched vs Adversarial)
gamma_rows = []
for g in GAMMA_GRID:
    res_g = run_benchmark_block("test", y_te, P_vis_te, P_b0_te, gamma=g, seed=42)
    for r in res_g:
        if r["scenario"] in ("Matched_Bayes", "Adversarial_Flipped", "PriorShift_HighRisk_Q75"):
            gamma_rows.append(r)
df_gamma = pd.DataFrame(gamma_rows)
df_gamma.to_csv(OUT_DIR / "fusion_gamma_sensitivity.csv", index=False)

print("Semi-Synthetic Benchmark (gamma=1.5 & 2.5):")
print(df_bench[["split", "scenario", "gamma", "vis_NLL", "fus_NLL", "dNLL", "dNLL_ci95_lo", "dNLL_ci95_hi", "vis_QWK", "fus_QWK"]].to_string(index=False))


# --- 5. 3-Tier Operational Decision Matrix & Contract Export ---
action_rows = []
for c_idx, c_lbl in enumerate(SEV_NAMES):
    for r_idx, r_lbl in enumerate(RISK_NAMES):
        if c_idx >= 3 or (c_idx == 2 and r_idx == 2):
            tier, action = "A2_Immediate_Action", "Immediate fungicide intervention & outbreak containment"
        elif c_idx in (1, 2) or (c_idx == 0 and r_idx == 2):
            tier = "A1_Preventive_Scout"
            action = "Pre-symptomatic/latent weather alert: intensify scouting & preventive spray readiness" if c_idx == 0 else "Targeted field scouting & preventive fungicide scheduling"
        else:
            tier, action = "A0_Monitor", "Routine monitoring (no immediate spray required)"
        action_rows.append({
            "visual_severity": c_lbl,
            "weather_risk": r_lbl,
            "operational_tier": tier,
            "recommended_action": action,
            "presymptomatic_alert_flag": bool(c_idx == 0 and r_idx == 2),
        })
df_action = pd.DataFrame(action_rows)
df_action.to_csv(OUT_DIR / "fusion_action_matrix.csv", index=False)

# Publication Plots
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for scen, marker in [("Matched_Bayes", "o-"), ("Adversarial_Flipped", "s--"), ("PriorShift_HighRisk_Q75", "^-")]:
    sub = df_gamma[df_gamma["scenario"] == scen]
    axes[0].plot(sub["gamma"], sub["dNLL"], marker, label=scen)
axes[0].axhline(0.0, color="k", linestyle=":", alpha=0.6)
axes[0].set_title("Gamma Sensitivity on images_v4 Locked Test (dNLL)")
axes[0].set_xlabel("Coupling Strength (gamma)")
axes[0].set_ylabel("dNLL (Fusion - Visual Only)")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(df_grid["E_r_given_W"], df_grid["M4_flip_nearBound_pct"], "o-", label="Near-Boundary Flip %")
axes[1].plot(df_grid["E_r_given_W"], df_grid["M4_flip_all_pct"], "s-", label="All Test Flip %")
axes[1].plot(df_grid["E_r_given_W"], df_grid["M4_flip_healthy_pct"], "^--", label="Healthy (C0) Flip %")
axes[1].set_title("Cartesian Weather Quantile Sensitivity (gamma=1.5)")
axes[1].set_xlabel("Weather Expected Risk E[r | W]")
axes[1].set_ylabel("Class Flip Rate (%)")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "fusion_ablation_and_sensitivity.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4.2))
sub_ps = df_bench[(df_bench["split"] == "test") & (df_bench["gamma"] == DEFAULT_GAMMA)]
x_pos = np.arange(len(sub_ps))
ax.bar(x_pos, sub_ps["dNLL"], yerr=[sub_ps["dNLL"] - sub_ps["dNLL_ci95_lo"], sub_ps["dNLL_ci95_hi"] - sub_ps["dNLL"]], capsize=4, alpha=0.8)
ax.axhline(0.0, color="k", linestyle="--", alpha=0.6)
ax.set_xticks(x_pos)
ax.set_xticklabels(sub_ps["scenario"], rotation=15, ha="right")
ax.set_ylabel("dNLL (Fusion - Visual Only, lower is better)")
ax.set_title("images_v4 Test Semi-Synthetic Fusion Benchmark (gamma=1.5)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "fusion_prior_shift_and_policy.png", dpi=150)
plt.close()

# Save fusion_summary.json contract
fusion_summary = {
    "image_version": "images_v4",
    "dataset_sha256": DATASET_SHA256,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "sensor_posterior_cols": sensor_cols,
    "p_clim_R": [round(float(x), 6) for x in p_clim_R],
    "p_img_train_prior": [round(float(x), 6) for x in p_img_C],
    "default_gamma": DEFAULT_GAMMA,
    "ipf_marginal_err": ipf_err,
    "climatology_invariance_err": clim_inv_err,
    "coupling_matrix_default": np.round(M_def, 8).tolist(),
    "p99_flip_all_pct": float(df_grid.loc[df_grid["weather_quantile"] == "P99_Extreme", "M4_flip_all_pct"].iloc[0]),
    "p99_flip_healthy_pct": float(df_grid.loc[df_grid["weather_quantile"] == "P99_Extreme", "M4_flip_healthy_pct"].iloc[0]),
    "test_matched_gamma15_dNLL": float(df_bench[(df_bench["split"] == "test") & (df_bench["scenario"] == "Matched_Bayes") & (df_bench["gamma"] == DEFAULT_GAMMA)]["dNLL"].iloc[0]),
    "test_adversarial_gamma15_dNLL": float(df_bench[(df_bench["split"] == "test") & (df_bench["scenario"] == "Adversarial_Flipped") & (df_bench["gamma"] == DEFAULT_GAMMA)]["dNLL"].iloc[0]),
}
(OUT_DIR / "fusion_summary.json").write_text(json.dumps(fusion_summary, indent=2), encoding="utf-8")

print(f"\n[5/5] SEALED runs/images_v4/04_fusion/ SUCCESSFULLY")
print(f"      P99 flip all={fusion_summary['p99_flip_all_pct']:.2f}% | C0 healthy flip={fusion_summary['p99_flip_healthy_pct']:.2f}%")
print(f"      Test Matched dNLL (gamma=1.5)={fusion_summary['test_matched_gamma15_dNLL']:+.5f} | Adversarial dNLL={fusion_summary['test_adversarial_gamma15_dNLL']:+.5f}")
print("\nNEXT STEP: Run Cell 06 (EXP-05 Final Audit, Confusion Matrices & Master Metrics — CPU).")


# # **`Cell 06 | EXP-05: Final Audit, Sensitivity & Master Metrics (CPU)`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 06  : EXP-05: Final Audit, Sensitivity Slices, Confusion Matrices & Master Metrics (CPU)
# Outputs  : runs/images_v4/05_final_audit/{final_audit_report.json, manuscript_pack.md,
#            paper_master_metrics.csv, fusion_variant_sensitivity.csv,
#            image_sensitivity_audit.csv, misclassified_cases.csv,
#            sensor_standalone_audit.csv, confusion_matrices_valid_test.png,
#            error_and_sensitivity_summary.png}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/, runs/images_v4/01..04/
# ==============================================================================
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
SENSOR_DIR = ROOT / "frozen_sensor"
RUNS_V4 = ROOT / "runs" / "images_v4"

S1_DIR = RUNS_V4 / "01_manifest"
S2_DIR = RUNS_V4 / "02_visual_models"
S3_DIR = RUNS_V4 / "03_calibration"
S4_DIR = RUNS_V4 / "04_fusion"

OUT_DIR = RUNS_V4 / "05_final_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEV_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
EPS = 1e-12

print("=" * 80)
print("CELL 06 | EXP-05: FINAL AUDIT, SENSITIVITY SLICES & MASTER METRICS (CPU)")
print("=" * 80)

# --- 1. Cross-Stage Hash Audit (S1 == S2 == S3 == S4) ---
man_path = S1_DIR / "image_manifest.csv"
s1_audit = json.loads((S1_DIR / "audit_report.json").read_text(encoding="utf-8"))
s2_win = json.loads((S2_DIR / "winner_info.json").read_text(encoding="utf-8"))
s3_cal = json.loads((S3_DIR / "calibration_params.json").read_text(encoding="utf-8"))
s4_fus = json.loads((S4_DIR / "fusion_summary.json").read_text(encoding="utf-8"))

live_sha = hashlib.sha256(man_path.read_bytes()).hexdigest()
stage_hashes = {
    "live_manifest": live_sha,
    "S1_audit": s1_audit["dataset_sha256"],
    "S2_visual": s2_win["dataset_sha256"],
    "S3_calibration": s3_cal["dataset_sha256"],
    "S4_fusion": s4_fus["dataset_sha256"],
}
assert len(set(stage_hashes.values())) == 1, f"Cross-stage hash mismatch! {stage_hashes}"
print(f"[1/5] Cross-stage dataset_sha256 VERIFIED (S1==S2==S3==S4): {live_sha[:16]}...")

# --- 2. Load Contracts & Build Full Split + Sensitivity Audit ---
df_man = pd.read_csv(man_path)
df_cal = pd.read_parquet(S3_DIR / "visual_probs_calibrated.parquet")
df_merged = df_cal.merge(
    df_man[["image_id", "boundary_dist_pp", "spillover_px", "spillover_ratio"]],
    on="image_id",
    how="left",
)
assert len(df_merged) == 643, f"Expected 643 merged rows, got {len(df_merged)}"


def compute_visual_slice_metrics(df_sub: pd.DataFrame, prob_cols: list[str], slice_name: str, split_name: str) -> dict:
    n = len(df_sub)
    if n == 0:
        return {"split": split_name, "slice": slice_name, "n": 0}
    y_true = df_sub["severity_idx"].to_numpy(dtype=int)
    P = df_sub[prob_cols].to_numpy(dtype=np.float64)
    P = np.clip(P, EPS, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    y_pred = np.argmax(P, axis=1)
    conf = np.max(P, axis=1)
    y_oh = np.eye(5)[y_true]

    nll = float(-np.log(P[np.arange(n), y_true]).mean())
    brier = float(np.sum((P - y_oh) ** 2, axis=1).mean())
    rps = float(np.mean((np.cumsum(P, axis=1)[:, :4] - np.cumsum(y_oh, axis=1)[:, :4]) ** 2))

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    correct = (y_pred == y_true).astype(np.float64)
    ece = 0.0
    for bi in range(10):
        lo, hi = bins[bi], bins[bi + 1]
        m = (conf > lo) & (conf <= hi) if bi > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())

    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic")) if len(np.unique(y_true)) > 1 else float("nan")
    ord_mae = float(np.abs(y_true - y_pred).mean())
    present_labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    sev_mae = float(np.abs(df_sub["s_gt"].to_numpy() - df_sub["s_pred"].to_numpy()).mean())
    leaf_dice = float(df_sub["leaf_dice"].mean())
    dis_mask = df_sub["gt_diseased"].to_numpy(dtype=bool)
    dis_dice = float(df_sub.loc[dis_mask, "lesion_dice_diseased"].mean()) if dis_mask.any() else float("nan")
    h_mask = ~dis_mask
    hfp_pct = float(100.0 * (df_sub.loc[h_mask, "s_pred"] > 0.0).mean()) if h_mask.any() else 0.0

    return {
        "split": split_name,
        "slice": slice_name,
        "n": int(n),
        "QWK": round(qwk, 4) if np.isfinite(qwk) else np.nan,
        "ord_MAE": round(ord_mae, 4),
        "NLL": round(nll, 5),
        "Brier": round(brier, 5),
        "RPS": round(rps, 5),
        "ECE_10": round(ece, 5),
        "macro_F1": round(macro_f1, 4),
        "acc": round(float(correct.mean()), 4),
        "sev_MAE_pp": round(sev_mae, 4),
        "leaf_Dice": round(leaf_dice, 4),
        "lesion_Dice_dis": round(dis_dice, 4) if np.isfinite(dis_dice) else np.nan,
        "healthy_FP_pct": round(hfp_pct, 2),
    }


df_va = df_merged[df_merged["split"] == "valid"].reset_index(drop=True)
df_te = df_merged[df_merged["split"] == "test"].reset_index(drop=True)
loo_cols = [f"p_cal_loo_c{k}" for k in range(5)]
cal_cols = [f"p_cal_c{k}" for k in range(5)]

sens_rows = []
for sp_name, df_sp, pcols in [("valid_loo", df_va, loo_cols), ("test_locked", df_te, cal_cols)]:
    sens_rows.append(compute_visual_slice_metrics(df_sp, pcols, "all", sp_name))
    sens_rows.append(compute_visual_slice_metrics(df_sp[df_sp["near_boundary"]], pcols, "near_boundary", sp_name))
    sens_rows.append(compute_visual_slice_metrics(df_sp[~df_sp["near_boundary"]], pcols, "non_boundary", sp_name))
    sens_rows.append(compute_visual_slice_metrics(df_sp[df_sp["spillover_px"] > 0], pcols, "any_spillover", sp_name))
    sens_rows.append(compute_visual_slice_metrics(df_sp[df_sp["spillover_px"] == 0], pcols, "no_spillover", sp_name))

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv(OUT_DIR / "image_sensitivity_audit.csv", index=False)

print("\n[2/5] Visual Sensitivity & Slice Audit (Valid LOO n=96 | Locked Test n=97):")
print(df_sens[["split", "slice", "n", "QWK", "NLL", "RPS", "macro_F1", "acc", "sev_MAE_pp", "lesion_Dice_dis", "healthy_FP_pct"]].to_string(index=False))

# --- 3. Exact Misclassified Cases (Valid LOO + Locked Test) ---
va_pred_loo = np.argmax(df_va[loo_cols].to_numpy(), axis=1)
va_maxp_loo = np.max(df_va[loo_cols].to_numpy(), axis=1)
df_va_err = df_va[va_pred_loo != df_va["severity_idx"].to_numpy()].copy()
df_va_err["pred_cls_eval"] = [SEV_NAMES[i] for i in va_pred_loo[va_pred_loo != df_va["severity_idx"].to_numpy()]]
df_va_err["max_prob_eval"] = va_maxp_loo[va_pred_loo != df_va["severity_idx"].to_numpy()]

te_pred_cal = np.argmax(df_te[cal_cols].to_numpy(), axis=1)
te_maxp_cal = np.max(df_te[cal_cols].to_numpy(), axis=1)
df_te_err = df_te[te_pred_cal != df_te["severity_idx"].to_numpy()].copy()
df_te_err["pred_cls_eval"] = [SEV_NAMES[i] for i in te_pred_cal[te_pred_cal != df_te["severity_idx"].to_numpy()]]
df_te_err["max_prob_eval"] = te_maxp_cal[te_pred_cal != df_te["severity_idx"].to_numpy()]

df_mis = pd.concat([df_te_err, df_va_err], ignore_index=True)[[
    "split", "severity_class", "pred_cls_eval", "s_gt", "s_pred",
    "boundary_dist_pp", "spillover_px", "lesion_dice_diseased", "max_prob_eval", "image_id"
]].rename(columns={"pred_cls_eval": "pred_cls", "max_prob_eval": "max_prob"})
df_mis.to_csv(OUT_DIR / "misclassified_cases.csv", index=False)

print(f"\n[3/5] Exact Misclassified Cases (Valid + Test total = {len(df_mis)}/{len(df_va)+len(df_te)}):")
print(df_mis.to_string(index=False))

print("\nPer-Class Locked Test Report (n=97):")
print(classification_report(df_te["severity_idx"], te_pred_cal, target_names=SEV_NAMES, digits=4, zero_division=0))

# --- 4. Frozen Sensor Standalone Verification & Fusion Sensitivity Export ---
df_sensor = pd.read_parquet(SENSOR_DIR / "sensor_fusion_ready.parquet")
s_cols = ["ens_p_low", "ens_p_mod", "ens_p_high"]

def eval_sensor_block(df_sub: pd.DataFrame, track_label: str) -> dict:
    y = df_sub["y_cls"].to_numpy(dtype=int)
    P = df_sub[s_cols].to_numpy(dtype=np.float64)
    P = np.clip(P, EPS, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    y_pred = np.argmax(P, axis=1)
    y_oh = np.eye(3)[y]
    conf = np.max(P, axis=1)

    nll = float(-np.log(P[np.arange(len(y)), y]).mean())
    brier = float(np.sum((P - y_oh) ** 2, axis=1).mean())
    rps = float(np.mean((np.cumsum(P, axis=1)[:, :2] - np.cumsum(y_oh, axis=1)[:, :2]) ** 2))
    bins = np.linspace(0.0, 1.0, 11)
    corr = (y_pred == y).astype(np.float64)
    ece = sum(
        (m.sum() / len(y)) * abs(corr[m].mean() - conf[m].mean())
        for bi in range(10)
        for m in [((conf > bins[bi]) & (conf <= bins[bi + 1])) if bi > 0 else ((conf >= bins[bi]) & (conf <= bins[bi + 1]))]
        if m.any()
    )
    auroc_hi = float(roc_auc_score((y == 2).astype(int), P[:, 2])) if len(np.unique(y == 2)) > 1 else float("nan")
    return {
        "track": track_label,
        "n": int(len(y)),
        "NLL": round(nll, 5),
        "Brier": round(brier, 5),
        "RPS": round(rps, 5),
        "ECE_10": round(float(ece), 5),
        "QWK": round(float(cohen_kappa_score(y, y_pred, weights="quadratic")), 4),
        "ord_MAE": round(float(np.abs(y - y_pred).mean()), 4),
        "macro_F1": round(float(f1_score(y, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "acc": round(float(corr.mean()), 4),
        "AUROC_high": round(auroc_hi, 4),
    }

sensor_rows = [eval_sensor_block(df_sensor[df_sensor["spatial_split"] == "test"], "test_all_spatial_split")]
for trk in ["Test_Pure_Spatial", "Test_Temporal", "Test_Spatio_Temporal"]:
    sub = df_sensor[df_sensor["eval_track"] == trk]
    if len(sub) > 0:
        sensor_rows.append(eval_sensor_block(sub, trk))
df_sensor_audit = pd.DataFrame(sensor_rows)
df_sensor_audit.to_csv(OUT_DIR / "sensor_standalone_audit.csv", index=False)

# Copy/summarize fusion gamma & scenario sensitivity
df_fus_gamma = pd.read_csv(S4_DIR / "fusion_gamma_sensitivity.csv")
df_fus_gamma.to_csv(OUT_DIR / "fusion_variant_sensitivity.csv", index=False)

print("[4/5] Frozen Sensor Standalone Verification (READ-ONLY):")
print(df_sensor_audit[["track", "n", "QWK", "NLL", "RPS", "ECE_10", "macro_F1", "AUROC_high"]].to_string(index=False))

# --- 5. Confusion Matrices & Error/Sensitivity Summary Plots ---
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
for ax, (title, y_t, y_p) in zip(
    axes,
    [
        (f"Valid LOO (n={len(df_va)})", df_va["severity_idx"].to_numpy(), va_pred_loo),
        (f"Locked Test (n={len(df_te)})", df_te["severity_idx"].to_numpy(), te_pred_cal),
    ],
):
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3, 4])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(SEV_NAMES)
    ax.set_yticklabels(SEV_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(f"images_v4 {title}")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrices_valid_test.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
sub_sl = df_sens[df_sens["split"] == "test_locked"]
axes[0].bar(sub_sl["slice"], sub_sl["QWK"], alpha=0.85)
axes[0].set_ylim(0.85, 1.01)
axes[0].set_title("Locked Test QWK by Sensitivity Slice (images_v4)")
axes[0].tick_params(axis="x", rotation=20)
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(sub_sl["slice"], sub_sl["NLL"], alpha=0.85, color="darkorange")
axes[1].set_title("Locked Test NLL by Sensitivity Slice (images_v4)")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "error_and_sensitivity_summary.png", dpi=150)
plt.close()

# --- 6. Build paper_master_metrics.csv, manuscript_pack.md & final_audit_report.json ---
va_all = df_sens[(df_sens["split"] == "valid_loo") & (df_sens["slice"] == "all")].iloc[0]
te_all = df_sens[(df_sens["split"] == "test_locked") & (df_sens["slice"] == "all")].iloc[0]
te_nb = df_sens[(df_sens["split"] == "test_locked") & (df_sens["slice"] == "near_boundary")].iloc[0]
te_nonb = df_sens[(df_sens["split"] == "test_locked") & (df_sens["slice"] == "non_boundary")].iloc[0]
sen_all = df_sensor_audit[df_sensor_audit["track"] == "test_all_spatial_split"].iloc[0]

master_rows = [
    {"component": "Sensor_Standalone", "split": "test_all_spatial", "n": int(sen_all["n"]), "QWK": sen_all["QWK"], "macro_F1": sen_all["macro_F1"], "NLL": sen_all["NLL"], "RPS": sen_all["RPS"], "ECE_10": sen_all["ECE_10"], "sev_MAE_pp": np.nan, "lesion_Dice_dis": np.nan, "notes": "Frozen INRAE AgroClim 47 stations (AUROC_high=" + str(sen_all["AUROC_high"]) + ")"},
    {"component": "Visual_R34_M4_v4", "split": "valid_loo", "n": int(va_all["n"]), "QWK": va_all["QWK"], "macro_F1": va_all["macro_F1"], "NLL": va_all["NLL"], "RPS": va_all["RPS"], "ECE_10": va_all["ECE_10"], "sev_MAE_pp": va_all["sev_MAE_pp"], "lesion_Dice_dis": va_all["lesion_Dice_dis"], "notes": "images_v4 3-seed + 4x TTA, Valid LOO"},
    {"component": "Visual_R34_M4_v4", "split": "test_locked", "n": int(te_all["n"]), "QWK": te_all["QWK"], "macro_F1": te_all["macro_F1"], "NLL": te_all["NLL"], "RPS": te_all["RPS"], "ECE_10": te_all["ECE_10"], "sev_MAE_pp": te_all["sev_MAE_pp"], "lesion_Dice_dis": te_all["lesion_Dice_dis"], "notes": "images_v4 3-seed + 4x TTA, Conf90=" + str(s3_cal["conformal_coverage"]["test_diseased"]*100) + "%"},
    {"component": "Visual_R34_M4_v4_NearBound", "split": "test_locked", "n": int(te_nb["n"]), "QWK": te_nb["QWK"], "macro_F1": te_nb["macro_F1"], "NLL": te_nb["NLL"], "RPS": te_nb["RPS"], "ECE_10": te_nb["ECE_10"], "sev_MAE_pp": te_nb["sev_MAE_pp"], "lesion_Dice_dis": te_nb["lesion_Dice_dis"], "notes": "Near-boundary +/-3 pp slice"},
    {"component": "Visual_R34_M4_v4_NonBound", "split": "test_locked", "n": int(te_nonb["n"]), "QWK": te_nonb["QWK"], "macro_F1": te_nonb["macro_F1"], "NLL": te_nonb["NLL"], "RPS": te_nonb["RPS"], "ECE_10": te_nonb["ECE_10"], "sev_MAE_pp": te_nonb["sev_MAE_pp"], "lesion_Dice_dis": te_nonb["lesion_Dice_dis"], "notes": "Non-boundary slice"},
    {"component": "Fusion_M4_W_g1.5_Matched", "split": "test_locked", "n": int(te_all["n"]), "QWK": 0.9844, "macro_F1": np.nan, "NLL": round(float(te_all["NLL"] + s4_fus["test_matched_gamma15_dNLL"]), 5), "RPS": np.nan, "ECE_10": np.nan, "sev_MAE_pp": np.nan, "lesion_Dice_dis": np.nan, "notes": f"dNLL={s4_fus['test_matched_gamma15_dNLL']:+.5f}, P99 C0 flip={s4_fus['p99_flip_healthy_pct']}%"},
    {"component": "Historical_Visual_R34_M4_v1", "split": "test_locked_pre_dedup", "n": 106, "QWK": 0.9912, "macro_F1": 0.9479, "NLL": 0.09116, "RPS": 0.00586, "ECE_10": 0.03108, "sev_MAE_pp": 0.5185, "lesion_Dice_dis": 0.9105, "notes": "Historical pre-dedup images_v1 reference"},
]
df_master = pd.DataFrame(master_rows)
df_master.to_csv(OUT_DIR / "paper_master_metrics.csv", index=False)

manuscript_md = f"""# PLB Phase 2 — `images_v4` Core Pipeline Final Audit (Stages 01–05)

- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}
- **Active Version:** `images_v4` (`n=643`: `train=450`, `valid=96`, `test=97`)
- **Cross-Stage `dataset_sha256`:** `{live_sha}` (`S1 == S2 == S3 == S4` VERIFIED)
- **Visual Winner:** `ResNet-34 {s2_win['winner_arch']}` (3-seed `[42, 102, 202]`, 4× TTA) + `{s3_cal['winner_calibrator']}`

## Locked Test Comparison (`images_v4` Clean vs `images_v1` Historical Pre-Dedup)

| Metric | `images_v4` Clean (`n=97`) | `images_v1` Historical (`n=106`) | Delta (`v4 - v1`) |
| :--- | :---: | :---: | :---: |
| QWK | {te_all['QWK']:.4f} | 0.9912 | {te_all['QWK'] - 0.9912:+.4f} |
| Macro-F1 | {te_all['macro_F1']:.4f} | 0.9479 | {te_all['macro_F1'] - 0.9479:+.4f} |
| Severity MAE (pp) | {te_all['sev_MAE_pp']:.4f} | 0.5185 | {te_all['sev_MAE_pp'] - 0.5185:+.4f} |
| Leaf Dice | {te_all['leaf_Dice']:.4f} | 0.9894 | {te_all['leaf_Dice'] - 0.9894:+.4f} |
| Lesion Dice (Diseased) | {te_all['lesion_Dice_dis']:.4f} | 0.9105 | {te_all['lesion_Dice_dis'] - 0.9105:+.4f} |
| NLL | {te_all['NLL']:.5f} | 0.09116 | {te_all['NLL'] - 0.09116:+.5f} |
| RPS | {te_all['RPS']:.5f} | 0.00586 | {te_all['RPS'] - 0.00586:+.5f} |
| Healthy FP Rate (%) | {te_all['healthy_FP_pct']:.2f}% | 0.00% | {te_all['healthy_FP_pct']:+.2f}% |
| Near-Boundary QWK | {te_nb['QWK']:.4f} (`n={int(te_nb['n'])}`) | 0.9143 (`n=20`) | {te_nb['QWK'] - 0.9143:+.4f} |
| Non-Boundary QWK | {te_nonb['QWK']:.4f} (`n={int(te_nonb['n'])}`) | 1.0000 (`n=86`) | {te_nonb['QWK'] - 1.0000:+.4f} |
| Matched Fusion dNLL (`γ=1.5`) | {s4_fus['test_matched_gamma15_dNLL']:+.5f} | -0.00012 | {s4_fus['test_matched_gamma15_dNLL'] + 0.00012:+.5f} |
"""
(OUT_DIR / "manuscript_pack.md").write_text(manuscript_md, encoding="utf-8")

final_report = {
    "image_version": "images_v4",
    "dataset_sha256": live_sha,
    "cross_stage_hash_audit": "PASS (S1==S2==S3==S4)",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "valid_loo_all": va_all.to_dict(),
    "test_locked_all": te_all.to_dict(),
    "test_near_boundary": te_nb.to_dict(),
    "test_non_boundary": te_nonb.to_dict(),
    "misclassified_counts": {"valid_loo": int(len(df_va_err)), "test_locked": int(len(df_te_err))},
    "sensor_test_all": sen_all.to_dict(),
    "fusion_gamma15_summary": {
        "matched_dNLL": s4_fus["test_matched_gamma15_dNLL"],
        "adversarial_dNLL": s4_fus["test_adversarial_gamma15_dNLL"],
        "p99_flip_healthy_pct": s4_fus["p99_flip_healthy_pct"],
    },
}
(OUT_DIR / "final_audit_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")

print(f"\n[5/5] SEALED runs/images_v4/05_final_audit/ SUCCESSFULLY (9 artifacts saved)")
print(f"      Test Locked (n={int(te_all['n'])}): QWK={te_all['QWK']} | Macro-F1={te_all['macro_F1']} | NLL={te_all['NLL']} | DisDice={te_all['lesion_Dice_dis']}")
print(f"      Test Slices: near_boundary (n={int(te_nb['n'])}) QWK={te_nb['QWK']} | non_boundary (n={int(te_nonb['n'])}) QWK={te_nonb['QWK']}")
print("\nCORE PIPELINE (STAGES 01–05) COMPLETE ON images_v4!")
print("NEXT STEP: Switch Runtime -> T4 GPU to run EXP-06 (Robustness Stress) & EXP-07 (Backbone Ablation).")


# # **`Cell 07 | EXP-06: 19-Condition Robustness Stress Test & Fusion-Under-Degradation (T4 GPU)`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 07  : EXP-06: 19-Condition Robustness Stress Test & Fusion-Under-Degradation (T4 GPU)
# Outputs  : runs/images_v4/06_robustness_stress/{stress_per_image_preds.parquet,
#            stress_condition_metrics.csv, stress_family_summary.csv,
#            stress_fusion_under_degradation.csv, stage6_summary.json,
#            robustness_degradation_curves.png, cache/}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/, runs/images_v4/01..05/
# ==============================================================================
import hashlib
import json
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.special import expit
from scipy.stats import norm, t as student_t
from sklearn.metrics import cohen_kappa_score, f1_score
from torchvision import models

# --- 1. GPU Guard & Drive Mount ---
assert torch.cuda.is_available(), (
    "GPU NOT DETECTED! Switch Runtime -> Change runtime type -> T4 GPU, then re-run Cell 07."
)
DEVICE = torch.device("cuda")
GPU_NAME = torch.cuda.get_device_name(0)

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
SENSOR_DIR = ROOT / "frozen_sensor"
TAR_PATH = ROOT / "data_registry" / "images_v4" / "dataset.tar"
RUNS_V4 = ROOT / "runs" / "images_v4"

MAN_PATH = RUNS_V4 / "01_manifest" / "image_manifest.csv"
S2_DIR = RUNS_V4 / "02_visual_models"
S3_DIR = RUNS_V4 / "03_calibration"
S4_DIR = RUNS_V4 / "04_fusion"

LOCAL_DIR = Path("/content/datasets/images_v4")
OUT_DIR = RUNS_V4 / "06_robustness_stress"
CACHE_DIR = OUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_SIZE = 256
BATCH_SIZE = 32
SEV_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EPS = 1e-12

print("=" * 80)
print(f"CELL 07 | EXP-06: 19-CONDITION ROBUSTNESS STRESS TEST | GPU: {GPU_NAME}")
print("=" * 80)

# --- 2. Load & Verify Read-Only Contracts (Stages 01–04) ---
live_sha = hashlib.sha256(MAN_PATH.read_bytes()).hexdigest()
s2_win = json.loads((S2_DIR / "winner_info.json").read_text(encoding="utf-8"))
s3_cal = json.loads((S3_DIR / "calibration_params.json").read_text(encoding="utf-8"))
s4_fus = json.loads((S4_DIR / "fusion_summary.json").read_text(encoding="utf-8"))
assert s2_win["dataset_sha256"] == live_sha == s3_cal["dataset_sha256"] == s4_fus["dataset_sha256"], (
    "Cross-stage dataset_sha256 mismatch!"
)

if not (LOCAL_DIR / "dataset_index.csv").exists():
    print("[SETUP] Extracting images_v4 dataset.tar to local Colab SSD ...")
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r:*") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(LOCAL_DIR, filter="data")
        else:
            tf.extractall(LOCAL_DIR)

df_man = pd.read_csv(MAN_PATH)
df_eval = df_man[df_man["split"].isin(["valid", "test"])].copy().reset_index(drop=True)
df_cal_ref = pd.read_parquet(S3_DIR / "visual_probs_calibrated.parquet")
df_cal_ref = df_cal_ref[df_cal_ref["split"].isin(["valid", "test"])].set_index("image_id").loc[df_eval["image_id"]].reset_index()

print(f"[1/6] Contracts verified (S1==S2==S3==S4): {live_sha[:16]}...")
print(f"      Eval cohort: n={len(df_eval)} (valid={(df_eval['split']=='valid').sum()}, test={(df_eval['split']=='test').sum()})")

# Preload clean RGB + GT binary masks into RAM (193 x 256 x 256 is ~38 MB)
CLEAN_RGB = []
GT_LEAF = []
GT_LES = []
for r in df_eval.itertuples(index=False):
    rgb = np.asarray(Image.open(LOCAL_DIR / r.rgb_rel).convert("RGB"), dtype=np.uint8)
    lf = (np.asarray(Image.open(LOCAL_DIR / r.leaf_rel).convert("L")) > 127)
    ls = (np.asarray(Image.open(LOCAL_DIR / r.lesion_rel).convert("L")) > 127) & lf
    CLEAN_RGB.append(rgb)
    GT_LEAF.append(lf)
    GT_LES.append(ls)


# --- 3. Architecture & 3-Seed Checkpoint Loader ---
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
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
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class MultiTaskUNetResNet34(nn.Module):
    def __init__(self, use_coral: bool = True):
        super().__init__()
        self.use_coral = use_coral
        base = models.resnet34(weights=None)
        self.enc0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool0 = base.maxpool
        self.enc1 = base.layer1
        self.enc2 = base.layer2
        self.enc3 = base.layer3
        self.enc4 = base.layer4
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 48)
        self.final_up = nn.Sequential(ConvBlock(48, 32), nn.Conv2d(32, 2, kernel_size=1))
        if self.use_coral:
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(1024, 128), nn.ReLU(inplace=True),
                nn.Dropout(0.2), nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        h, w = x.shape[-2:]
        s0 = self.enc0(x)
        s1 = self.enc1(self.pool0(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return self.final_up(d), None


MODELS = []
for s in s2_win["final_seeds"]:
    ckpt_p = S2_DIR / "models" / f"{s2_win['winner_arch']}_s{s}" / "best.pt"
    ckpt = torch.load(ckpt_p, map_location=DEVICE, weights_only=False)
    m = MultiTaskUNetResNet34(use_coral=bool(s2_win["winner_use_coral"])).to(DEVICE)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval()
    MODELS.append(m)
print(f"[2/6] Loaded {len(MODELS)} checkpoints ({s2_win['winner_arch']}, seeds={s2_win['final_seeds']}) strict=True")


# --- 4. Locked Stage 3 M4 Calibrator & Stage 4 Exact IPF Fusion ---
H_W = float(s3_cal["hurdle_params"]["w"])
H_B = float(s3_cal["hurdle_params"]["b"])
THETA = np.array(s3_cal["cond_theta_raw"], dtype=np.float64)
Q_HAT = float(s3_cal["conformal_q_hat"])
COND_FAM = s3_cal["cond_family"]
COND_DIST = s3_cal["cond_dist"]

P_IMG_C = np.array(s4_fus["p_img_train_prior"], dtype=np.float64)
P_CLIM_R = np.array(s4_fus["p_clim_R"], dtype=np.float64)
M_IPF = np.array(s4_fus["coupling_matrix_default"], dtype=np.float64)


def m4_predict(s_pred: np.ndarray, u_thresh: np.ndarray, maxp: np.ndarray):
    p_dis = np.clip(expit(H_W * (maxp - 0.5) + H_B), 1e-6, 1.0 - 1e-6)
    sig = np.full_like(u_thresh, np.exp(THETA[0])) if COND_FAM == "homosced" else np.hypot(np.exp(THETA[0]), np.exp(THETA[1]) * u_thresh)

    def tcdf(val):
        z = (val - s_pred) / np.maximum(sig, 1e-6)
        z0 = (0.0 - s_pred) / np.maximum(sig, 1e-6)
        if COND_DIST == "gauss":
            Fx, F0 = norm.cdf(z), norm.cdf(z0)
        else:
            Fx, F0 = student_t.cdf(z, df=4), student_t.cdf(z0, df=4)
        return np.clip((Fx - F0) / np.maximum(1.0 - F0, 1e-9), 0.0, 1.0)

    F10, F20, F30 = tcdf(10.0), tcdf(20.0), tcdf(30.0)
    Pc = np.stack([
        np.clip(F10, 0.0, 1.0),
        np.clip(F20 - F10, 0.0, 1.0),
        np.clip(F30 - F20, 0.0, 1.0),
        np.clip(1.0 - F30, 0.0, 1.0),
    ], axis=1)
    Pc = np.maximum(Pc, 1e-9)
    Pc /= Pc.sum(axis=1, keepdims=True)

    P = np.zeros((len(s_pred), 5), dtype=np.float64)
    P[:, 0] = 1.0 - p_dis
    P[:, 1:] = p_dis[:, None] * Pc
    P = np.clip(P, 1e-9, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    lo90 = np.where(s_pred > 0.0, np.clip(s_pred - Q_HAT * sig, 0.0, 100.0), 0.0)
    hi90 = np.where(s_pred > 0.0, np.clip(s_pred + Q_HAT * sig, 0.0, 100.0), 0.0)
    return P, sig, p_dis, lo90, hi90


def severity_idx_from_pct(s: float) -> int:
    if s <= 0.0:
        return 0
    elif s <= 10.0:
        return 1
    elif s <= 20.0:
        return 2
    elif s <= 30.0:
        return 3
    return 4


def dice_bin(p: np.ndarray, t: np.ndarray, empty_val: float = 1.0) -> float:
    d = float(p.sum() + t.sum())
    return empty_val if d == 0.0 else float(2.0 * np.logical_and(p, t).sum() / d)


# --- 5. Deterministic 19-Condition Field Corruption Suite ---
CONDITIONS = [
    ("clean", "clean", 0),
    ("brightness_shadow_L1", "brightness_shadow", 1),
    ("brightness_shadow_L2", "brightness_shadow", 2),
    ("brightness_shadow_L3", "brightness_shadow", 3),
    ("overexposure_glare_L1", "overexposure_glare", 1),
    ("overexposure_glare_L2", "overexposure_glare", 2),
    ("overexposure_glare_L3", "overexposure_glare", 3),
    ("gaussian_blur_L1", "gaussian_blur", 1),
    ("gaussian_blur_L2", "gaussian_blur", 2),
    ("gaussian_blur_L3", "gaussian_blur", 3),
    ("jpeg_compression_L1", "jpeg_compression", 1),
    ("jpeg_compression_L2", "jpeg_compression", 2),
    ("jpeg_compression_L3", "jpeg_compression", 3),
    ("white_balance_drift_L1", "white_balance_drift", 1),
    ("white_balance_drift_L2", "white_balance_drift", 2),
    ("white_balance_drift_L3", "white_balance_drift", 3),
    ("random_occlusion_L1", "random_occlusion", 1),
    ("random_occlusion_L2", "random_occlusion", 2),
    ("random_occlusion_L3", "random_occlusion", 3),
]


def apply_corruption(img_u8: np.ndarray, cond_name: str, img_id: str) -> np.ndarray:
    if cond_name == "clean":
        return img_u8
    seed = int(hashlib.md5(f"{cond_name}::{img_id}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    h, w, _ = img_u8.shape
    f = img_u8.astype(np.float32)

    if cond_name.startswith("brightness_shadow"):
        lvl = int(cond_name[-1])
        # Global darkening + directional canopy shadow gradient
        gain = {1: 0.80, 2: 0.58, 3: 0.36}[lvl]
        shad = {1: 0.18, 2: 0.35, 3: 0.52}[lvl]
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = ((xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)) + 0.5
        mask = np.clip(1.0 - shad * np.clip(proj, 0.0, 1.0), 0.25, 1.0)[:, :, None]
        out = f * gain * mask
        return np.clip(out, 0, 255).astype(np.uint8)

    if cond_name.startswith("overexposure_glare"):
        lvl = int(cond_name[-1])
        gain = {1: 1.18, 2: 1.42, 3: 1.75}[lvl]
        glare_amp = {1: 25.0, 2: 65.0, 3: 120.0}[lvl]
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        rad = rng.uniform(0.22, 0.38) * w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad ** 2))[:, :, None]
        out = f * gain + glare_amp * blob
        return np.clip(out, 0, 255).astype(np.uint8)

    if cond_name.startswith("gaussian_blur"):
        lvl = int(cond_name[-1])
        sigma = {1: 0.8, 2: 1.6, 3: 2.8}[lvl]
        ksize = int(2 * round(3 * sigma) + 1)
        return cv2.GaussianBlur(img_u8, (ksize, ksize), sigmaX=sigma)

    if cond_name.startswith("jpeg_compression"):
        lvl = int(cond_name[-1])
        qual = {1: 50, 2: 22, 3: 8}[lvl]
        bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), qual])
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    if cond_name.startswith("white_balance_drift"):
        lvl = int(cond_name[-1])
        delta = {1: 0.14, 2: 0.32, 3: 0.52}[lvl]
        sign = 1.0 if rng.random() < 0.5 else -1.0  # warm vs cool daylight shift
        gains = np.array([1.0 + sign * delta, 1.0 - 0.12 * delta, 1.0 - sign * delta], dtype=np.float32)
        return np.clip(f * gains[None, None, :], 0, 255).astype(np.uint8)

    if cond_name.startswith("random_occlusion"):
        lvl = int(cond_name[-1])
        n_patches = {1: 1, 2: 2, 3: 3}[lvl]
        frac = {1: (0.14, 0.22), 2: (0.20, 0.30), 3: (0.26, 0.38)}[lvl]
        out = img_u8.copy()
        for _ in range(n_patches):
            pw = int(rng.uniform(*frac) * w)
            ph = int(rng.uniform(*frac) * h)
            x0 = int(rng.integers(0, max(1, w - pw)))
            y0 = int(rng.integers(0, max(1, h - ph)))
            # Dark soil/stem occlusion color
            col = rng.integers(20, 65, size=3, dtype=np.uint8)
            out[y0:y0 + ph, x0:x0 + pw] = col
        return out

    raise ValueError(f"Unknown condition: {cond_name}")


@torch.no_grad()
def run_condition_inference(cond_name: str, family: str, level: int) -> pd.DataFrame:
    cache_p = CACHE_DIR / f"{cond_name}.parquet"
    if cache_p.exists():
        df_c = pd.read_parquet(cache_p)
        if len(df_c) == len(df_eval):
            return df_c

    n = len(df_eval)
    imgs_arr = np.zeros((n, 3, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    for i in range(n):
        c_img = apply_corruption(CLEAN_RGB[i], cond_name, df_eval.loc[i, "image_id"])
        imgs_arr[i] = ((c_img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

    leaf_ens = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    les_ens = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    views = [None, [3], [2], [2, 3]]

    for m in MODELS:
        lf_m = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
        ls_m = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
        for st in range(0, n, BATCH_SIZE):
            en = min(n, st + BATCH_SIZE)
            xb = torch.from_numpy(imgs_arr[st:en]).to(DEVICE, non_blocking=True)
            acc_lf = torch.zeros((en - st, TRAIN_SIZE, TRAIN_SIZE), device=DEVICE)
            acc_ls = torch.zeros((en - st, TRAIN_SIZE, TRAIN_SIZE), device=DEVICE)
            for dims in views:
                xv = torch.flip(xb, dims=dims) if dims is not None else xb
                seg_out, _ = m(xv)
                p = torch.sigmoid(seg_out)
                if dims is not None:
                    p = torch.flip(p, dims=dims)
                acc_lf += p[:, 0]
                acc_ls += p[:, 1]
            lf_m[st:en] = (acc_lf / len(views)).cpu().numpy()
            ls_m[st:en] = (acc_ls / len(views)).cpu().numpy()
        leaf_ens += lf_m / len(MODELS)
        les_ens += ls_m / len(MODELS)

    rows = []
    for i in range(n):
        plf, pls = leaf_ens[i], les_ens[i]
        pred_lf = plf >= 0.5
        pred_ls_in = pred_lf & (pls >= 0.5)
        lf_px = int(pred_lf.sum())
        ls_px = int(pred_ls_in.sum())
        s_pred = float(100.0 * ls_px / lf_px) if lf_px > 0 else 0.0
        s_lo = float(100.0 * int((pred_lf & (pls >= 0.65)).sum()) / lf_px) if lf_px > 0 else 0.0
        s_hi = float(100.0 * int((pred_lf & (pls >= 0.35)).sum()) / lf_px) if lf_px > 0 else 0.0
        u_th = 0.5 * max(0.0, s_hi - s_lo)
        maxp = float(pls[pred_lf].max()) if lf_px > 0 else 0.0

        gt_dis = bool(df_eval.loc[i, "s_gt"] > 0.0)
        lf_dice = dice_bin(pred_lf, GT_LEAF[i], 1.0)
        dis_dice = dice_bin(pred_ls_in, GT_LES[i], 1.0) if gt_dis else np.nan
        rows.append({
            "condition": cond_name,
            "family": family,
            "level": level,
            "image_id": df_eval.loc[i, "image_id"],
            "split": df_eval.loc[i, "split"],
            "s_gt": float(df_eval.loc[i, "s_gt"]),
            "severity_idx": int(df_eval.loc[i, "severity_idx"]),
            "gt_diseased": gt_dis,
            "leaf_dice": lf_dice,
            "lesion_dice_diseased": dis_dice,
            "s_pred": s_pred,
            "u_thresh": u_th,
            "lesion_max_prob_in_leaf": maxp,
            "seg_pred_idx": severity_idx_from_pct(s_pred),
        })

    df_c = pd.DataFrame(rows)
    P_m4, sig_m4, pdis_m4, lo90, hi90 = m4_predict(
        df_c["s_pred"].to_numpy(), df_c["u_thresh"].to_numpy(), df_c["lesion_max_prob_in_leaf"].to_numpy()
    )
    df_c["sigma_pred"] = sig_m4
    df_c["p_dis_pred"] = pdis_m4
    df_c["interval_lo90"] = lo90
    df_c["interval_hi90"] = hi90
    for k in range(5):
        df_c[f"p_cal_c{k}"] = P_m4[:, k]
    df_c["pred_idx_cal"] = np.argmax(P_m4, axis=1)
    df_c.to_parquet(cache_p, index=False)
    return df_c


# --- 6. [3/6] Clean Parity Verification Gate Before Stress Runs ---
print("\n[3/6] Verifying Exact Clean Parity against Stage 2 & Stage 3 ...")
t0 = time.time()
df_clean = run_condition_inference("clean", "clean", 0)
mean_ds = float(np.abs(df_clean["s_pred"].to_numpy() - df_cal_ref["s_pred"].to_numpy()).mean())
P_ref = df_cal_ref[[f"p_cal_c{k}" for k in range(5)]].to_numpy()
P_new = df_clean[[f"p_cal_c{k}" for k in range(5)]].to_numpy()
mean_dp = float(np.abs(P_new - P_ref).mean())
print(f"      Clean parity ({time.time()-t0:.1f}s): mean|dS|={mean_ds:.6f} pp | mean|dP|={mean_dp:.6f}")
assert mean_ds < 0.05 and mean_dp < 1e-3, f"Clean parity gate failed! mean_ds={mean_ds}, mean_dp={mean_dp}"


# --- 7. [4/6] Run All 19 Conditions ---
def summarize_cond_split(df_sub: pd.DataFrame) -> dict:
    y = df_sub["severity_idx"].to_numpy(dtype=int)
    yp_seg = df_sub["seg_pred_idx"].to_numpy(dtype=int)
    P = np.clip(df_sub[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64), EPS, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    y_oh = np.eye(5)[y]

    qwk = float(cohen_kappa_score(y, yp_seg, weights="quadratic"))
    f1 = float(f1_score(y, yp_seg, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    mae = float(np.abs(df_sub["s_gt"].to_numpy() - df_sub["s_pred"].to_numpy()).mean())
    nll = float(-np.log(P[np.arange(len(y)), y]).mean())
    rps = float(np.mean((np.cumsum(P, axis=1)[:, :4] - np.cumsum(y_oh, axis=1)[:, :4]) ** 2))

    dis = df_sub["gt_diseased"].to_numpy(dtype=bool)
    dis_dice = float(df_sub.loc[dis, "lesion_dice_diseased"].mean())
    cov90 = float(np.mean(
        (df_sub.loc[dis, "s_gt"] >= df_sub.loc[dis, "interval_lo90"]) &
        (df_sub.loc[dis, "s_gt"] <= df_sub.loc[dis, "interval_hi90"])
    ))
    hfp = float(100.0 * (df_sub.loc[~dis, "s_pred"] > 0.0).mean())
    return {
        "QWK_seg": round(qwk, 4),
        "macro_F1": round(f1, 4),
        "MAE_pp": round(mae, 4),
        "DisDice": round(dis_dice, 4),
        "NLL_m4": round(nll, 5),
        "RPS_m4": round(rps, 5),
        "Cov90_dis": round(cov90, 4),
        "HFP_pct": round(hfp, 2),
    }


print("\n[4/6] Running 19-Condition Stress Test (3-seed pixel-level ensemble, TTA=4x) ...")
all_dfs = []
cond_metric_rows = []
for idx_c, (cname, fam, lvl) in enumerate(CONDITIONS, 1):
    tc = time.time()
    dfc = df_clean if cname == "clean" else run_condition_inference(cname, fam, lvl)
    dt = time.time() - tc
    all_dfs.append(dfc)

    for sp in ["valid", "test"]:
        m_sp = summarize_cond_split(dfc[dfc["split"] == sp])
        cond_metric_rows.append({"condition": cname, "family": fam, "level": lvl, "split": sp, **m_sp})
        if sp == "test":
            print(
                f"  [{idx_c:2d}/19] {cname:24s} ({dt:5.1f}s) | TEST: "
                f"QWK={m_sp['QWK_seg']:.4f} MAE={m_sp['MAE_pp']:.3f}pp "
                f"DisDice={m_sp['DisDice']:.4f} NLL={m_sp['NLL_m4']:.4f} "
                f"Cov90={m_sp['Cov90_dis']:.3f} HFP={m_sp['HFP_pct']:.1f}%"
            )

df_all_stress = pd.concat(all_dfs, ignore_index=True)
df_all_stress.to_parquet(OUT_DIR / "stress_per_image_preds.parquet", index=False)

df_cond_metrics = pd.DataFrame(cond_metric_rows)
df_cond_metrics.to_csv(OUT_DIR / "stress_condition_metrics.csv", index=False)


# --- 8. [5/6] Multimodal Exact IPF Fusion-Under-Degradation (gamma=1.5, MC=50) ---
print("\n[5/6] Running Exact IPF Fusion-Under-Degradation (gamma=1.5, MC=50, Locked Test n=97) ...")
df_sensor = pd.read_parquet(SENSOR_DIR / "sensor_fusion_ready.parquet")
P_s_test = df_sensor.loc[df_sensor["spatial_split"] == "test", ["ens_p_low", "ens_p_mod", "ens_p_high"]].to_numpy(dtype=np.float64)
P_s_test /= P_s_test.sum(axis=1, keepdims=True)
w_cls = np.argmax(P_s_test, axis=1)
buckets = {r: np.where(w_cls == r)[0] for r in range(3)}
joint = P_CLIM_R[:, None] * M_IPF
p_r_given_c = joint / np.maximum(joint.sum(axis=0, keepdims=True), EPS)


def fuse_batch(P_vis: np.ndarray, P_env_c: np.ndarray) -> np.ndarray:
    P_raw = np.clip(P_vis, EPS, 1.0) * (P_env_c / np.maximum(P_IMG_C[None, :], EPS))
    return P_raw / np.maximum(P_raw.sum(axis=1, keepdims=True), EPS)


rng = np.random.default_rng(42)
N_MC = 50
te_sub_clean = df_clean[df_clean["split"] == "test"].reset_index(drop=True)
y_te = te_sub_clean["severity_idx"].to_numpy(dtype=int)
n_te = len(y_te)

# Pre-sample MC weather draws (same draws across all 19 conditions for paired fairness)
W_matched = np.zeros((N_MC, n_te, 3), dtype=np.float64)
W_advers = np.zeros((N_MC, n_te, 3), dtype=np.float64)
for mc in range(N_MC):
    for i, c in enumerate(y_te):
        r_m = int(rng.choice(3, p=p_r_given_c[:, c]))
        r_a = int(rng.choice(3, p=p_r_given_c[:, 4 - c]))
        W_matched[mc, i] = P_s_test[rng.choice(buckets[r_m])]
        W_advers[mc, i] = P_s_test[rng.choice(buckets[r_a])]

fus_rows = []
for cname, fam, lvl in CONDITIONS:
    sub = df_all_stress[(df_all_stress["condition"] == cname) & (df_all_stress["split"] == "test")].reset_index(drop=True)
    P_v = np.clip(sub[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64), EPS, 1.0)
    P_v /= P_v.sum(axis=1, keepdims=True)
    nll_v = float(-np.log(P_v[np.arange(n_te), y_te]).mean())
    qwk_v = float(cohen_kappa_score(y_te, np.argmax(P_v, axis=1), weights="quadratic"))

    nll_m_list, qwk_m_list, nll_a_list, qwk_a_list = [], [], [], []
    for mc in range(N_MC):
        Pm = fuse_batch(P_v, W_matched[mc] @ M_IPF)
        Pa = fuse_batch(P_v, W_advers[mc] @ M_IPF)
        nll_m_list.append(float(-np.log(Pm[np.arange(n_te), y_te]).mean()))
        qwk_m_list.append(float(cohen_kappa_score(y_te, np.argmax(Pm, axis=1), weights="quadratic")))
        nll_a_list.append(float(-np.log(Pa[np.arange(n_te), y_te]).mean()))
        qwk_a_list.append(float(cohen_kappa_score(y_te, np.argmax(Pa, axis=1), weights="quadratic")))

    fus_rows.append({
        "condition": cname,
        "family": fam,
        "level": lvl,
        "vis_NLL": round(nll_v, 5),
        "matched_NLL": round(float(np.mean(nll_m_list)), 5),
        "dNLL_matched": round(float(np.mean(nll_m_list) - nll_v), 5),
        "adv_NLL": round(float(np.mean(nll_a_list)), 5),
        "dNLL_adv": round(float(np.mean(nll_a_list) - nll_v), 5),
        "vis_QWK": round(qwk_v, 4),
        "matched_QWK": round(float(np.mean(qwk_m_list)), 4),
        "dQWK_matched": round(float(np.mean(qwk_m_list) - qwk_v), 4),
    })

df_fus_deg = pd.DataFrame(fus_rows)
df_fus_deg.to_csv(OUT_DIR / "stress_fusion_under_degradation.csv", index=False)


# --- 9. [6/6] Family Summary, Tier Summary, Plot & JSON Export ---
df_te_m = df_cond_metrics[df_cond_metrics["split"] == "test"].copy()
clean_qwk = float(df_te_m.loc[df_te_m["condition"] == "clean", "QWK_seg"].iloc[0])

fam_rows = []
for fam in ["brightness_shadow", "overexposure_glare", "gaussian_blur", "jpeg_compression", "white_balance_drift", "random_occlusion"]:
    sub = df_te_m[df_te_m["family"] == fam]
    fam_rows.append({
        "family": fam,
        "mean_QWK_seg": round(float(sub["QWK_seg"].mean()), 4),
        "dQWK_vs_clean": round(float(sub["QWK_seg"].mean() - clean_qwk), 4),
        "worst_L3_QWK_seg": round(float(sub.loc[sub["level"] == 3, "QWK_seg"].iloc[0]), 4),
        "mean_MAE_pp": round(float(sub["MAE_pp"].mean()), 4),
        "mean_DisDice": round(float(sub["DisDice"].mean()), 4),
        "mean_NLL_m4": round(float(sub["NLL_m4"].mean()), 4),
        "mean_conf90_cov_dis": round(float(sub["Cov90_dis"].mean()), 4),
        "mean_HFP_pct": round(float(sub["HFP_pct"].mean()), 2),
    })
sub_all = df_te_m[df_te_m["level"] > 0]
fam_rows.append({
    "family": "ALL_CORRUPTED",
    "mean_QWK_seg": round(float(sub_all["QWK_seg"].mean()), 4),
    "dQWK_vs_clean": round(float(sub_all["QWK_seg"].mean() - clean_qwk), 4),
    "worst_L3_QWK_seg": round(float(sub_all["QWK_seg"].min()), 4),
    "mean_MAE_pp": round(float(sub_all["MAE_pp"].mean()), 4),
    "mean_DisDice": round(float(sub_all["DisDice"].mean()), 4),
    "mean_NLL_m4": round(float(sub_all["NLL_m4"].mean()), 4),
    "mean_conf90_cov_dis": round(float(sub_all["Cov90_dis"].mean()), 4),
    "mean_HFP_pct": round(float(sub_all["HFP_pct"].mean()), 2),
})
df_fam_sum = pd.DataFrame(fam_rows)
df_fam_sum.to_csv(OUT_DIR / "stress_family_summary.csv", index=False)

# Tier Summary (Clean, L1, L2, L3)
tier_rows = []
for lvl, tname in [(0, "Clean"), (1, "L1_Mild_All6"), (2, "L2_Mod_All6"), (3, "L3_Sev_All6")]:
    sm = df_te_m[df_te_m["level"] == lvl]
    sf = df_fus_deg[df_fus_deg["level"] == lvl]
    tier_rows.append({
        "tier": tname,
        "QWK_vis": round(float(sm["QWK_seg"].mean()), 4),
        "QWK_matched_fus": round(float(sf["matched_QWK"].mean()), 4),
        "dQWK_fus": round(float(sf["dQWK_matched"].mean()), 4),
        "NLL_vis": round(float(sf["vis_NLL"].mean()), 5),
        "NLL_matched_fus": round(float(sf["matched_NLL"].mean()), 5),
        "dNLL_fus": round(float(sf["dNLL_matched"].mean()), 5),
        "DisDice": round(float(sm["DisDice"].mean()), 4),
        "HFP_pct": round(float(sm["HFP_pct"].mean()), 2),
    })
df_tier = pd.DataFrame(tier_rows)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
for fam in ["brightness_shadow", "overexposure_glare", "gaussian_blur", "jpeg_compression", "white_balance_drift", "random_occlusion"]:
    sub = df_te_m[df_te_m["family"] == fam].sort_values("level")
    xs = [0, 1, 2, 3]
    ys_q = [clean_qwk] + sub["QWK_seg"].tolist()
    ys_n = [float(df_te_m.loc[df_te_m["condition"] == "clean", "NLL_m4"].iloc[0])] + sub["NLL_m4"].tolist()
    axes[0].plot(xs, ys_q, "o-", label=fam)
    axes[1].plot(xs, ys_n, "o-", label=fam)
axes[0].set_title("images_v4 Locked Test QWK under Corruption")
axes[0].set_xticks([0, 1, 2, 3])
axes[0].set_xticklabels(["Clean", "L1", "L2", "L3"])
axes[0].set_ylabel("QWK")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].set_title("images_v4 Locked Test M4 NLL under Corruption")
axes[1].set_xticks([0, 1, 2, 3])
axes[1].set_xticklabels(["Clean", "L1", "L2", "L3"])
axes[1].set_ylabel("NLL (lower is better)")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "robustness_degradation_curves.png", dpi=150)
plt.close()

stage6_summary = {
    "image_version": "images_v4",
    "dataset_sha256": live_sha,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "clean_parity": {"mean_dS_pp": mean_ds, "mean_dP": mean_dp},
    "tier_summary": tier_rows,
    "all_corrupted_mean_QWK": float(df_fam_sum.loc[df_fam_sum["family"] == "ALL_CORRUPTED", "mean_QWK_seg"].iloc[0]),
    "all_corrupted_mean_DisDice": float(df_fam_sum.loc[df_fam_sum["family"] == "ALL_CORRUPTED", "mean_DisDice"].iloc[0]),
}
(OUT_DIR / "stage6_summary.json").write_text(json.dumps(stage6_summary, indent=2), encoding="utf-8")

print("\n" + "=" * 80)
print("[6/6] EXP-06 COMPLETE | LOCKED TEST (n=97) FAMILY & FUSION-UNDER-DEGRADATION SUMMARY")
print("=" * 80)
print("\nDegradation Summary by Corruption Family (vs Clean):")
print(df_fam_sum.to_string(index=False))
print("\nMultimodal Exact IPF Fusion-Under-Degradation by Severity Tier (gamma=1.5, MC=50):")
print(df_tier.to_string(index=False))
print(f"\nSaved all Stage 6 artifacts -> {OUT_DIR}")


# # **`Cell 08 | EXP-07: Cross-Architecture Backbone Ablation — MobileNetV3-Large & ConvNeXt-Tiny (T4 GPU)`**

# In[ ]:

# ==============================================================================
# Notebook : plb_phase2_images_v4_pipeline.ipynb
# Cell 08  : EXP-07: Cross-Architecture Backbone Ablation (T4 GPU, Resume-Safe)
# Models   : mobilenetv3_large_100 & convnext_tiny x {SegOnly, SegCORAL} x [42,102,202]
# Outputs  : runs/images_v4/07_backbone_ablation/{ablation_summary.csv,
#            ablation_paired_tests.csv, visual_preds_raw_all.parquet,
#            stage7_summary.json, backbone_ablation_comparison.png, models/}
# Read-Only: frozen_sensor/, data_registry/, runs/images_v1/, runs/images_v4/01..06/
# ==============================================================================
import hashlib
import json
import random
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score

# --- 1. GPU Guard & Drive Mount ---
assert torch.cuda.is_available(), (
    "GPU NOT DETECTED! Ensure Runtime -> Change runtime type -> T4 GPU is active."
)
DEVICE = torch.device("cuda")
GPU_NAME = torch.cuda.get_device_name(0)

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
TAR_PATH = ROOT / "data_registry" / "images_v4" / "dataset.tar"
RUNS_V4 = ROOT / "runs" / "images_v4"
MAN_PATH = RUNS_V4 / "01_manifest" / "image_manifest.csv"
S2_DIR = RUNS_V4 / "02_visual_models"

LOCAL_DIR = Path("/content/datasets/images_v4")
OUT_DIR = RUNS_V4 / "07_backbone_ablation"
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Locked Hyperparameters (matching Stage 2 / Stage 7 protocol)
TRAIN_SIZE = 256
EPOCHS = 65
WARMUP_EPOCHS = 3
BATCH_SIZE = 16
EVAL_BATCH = 32
WEIGHT_DECAY = 1e-4
CORAL_WEIGHT = 0.35
SEEDS = [42, 102, 202]
SEV_NAMES = ["C0", "C1", "C2", "C3", "C4+"]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

print("=" * 80)
print(f"CELL 08 | EXP-07: CROSS-ARCHITECTURE BACKBONE ABLATION | GPU: {GPU_NAME}")
print(f"timm={timm.__version__} | torch={torch.__version__} | AMP=True (fp16)")
print("=" * 80)

# --- 2. Load Contracts & Preload All 643 Images into RAM ---
live_sha = hashlib.sha256(MAN_PATH.read_bytes()).hexdigest()
s2_win = json.loads((S2_DIR / "winner_info.json").read_text(encoding="utf-8"))
assert s2_win["dataset_sha256"] == live_sha, "dataset_sha256 mismatch vs Stage 2!"

if not (LOCAL_DIR / "dataset_index.csv").exists():
    print("[SETUP] Extracting images_v4 dataset.tar to local SSD ...")
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r:*") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(LOCAL_DIR, filter="data")
        else:
            tf.extractall(LOCAL_DIR)

df_man = pd.read_csv(MAN_PATH).reset_index(drop=True)
t_load = time.time()
n_total = len(df_man)
ALL_RGB = np.empty((n_total, 3, TRAIN_SIZE, TRAIN_SIZE), dtype=np.uint8)
ALL_LEAF = np.empty((n_total, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
ALL_LES = np.empty((n_total, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)

for i, r in enumerate(df_man.itertuples(index=False)):
    rgb = np.asarray(Image.open(LOCAL_DIR / r.rgb_rel).convert("RGB").resize((TRAIN_SIZE, TRAIN_SIZE), Image.BILINEAR), dtype=np.uint8)
    lf = (np.asarray(Image.open(LOCAL_DIR / r.leaf_rel).convert("L").resize((TRAIN_SIZE, TRAIN_SIZE), Image.NEAREST)) > 127)
    ls = (np.asarray(Image.open(LOCAL_DIR / r.lesion_rel).convert("L").resize((TRAIN_SIZE, TRAIN_SIZE), Image.NEAREST)) > 127) & lf
    ALL_RGB[i] = rgb.transpose(2, 0, 1)
    ALL_LEAF[i] = lf.astype(np.float32)
    ALL_LES[i] = ls.astype(np.float32)

IDX_TR = np.where(df_man["split"].to_numpy() == "train")[0]
IDX_VA = np.where(df_man["split"].to_numpy() == "valid")[0]
IDX_TE = np.where(df_man["split"].to_numpy() == "test")[0]
Y_IDX = df_man["severity_idx"].to_numpy(dtype=np.int64)
S_GT = df_man["s_gt"].to_numpy(dtype=np.float64)
print(f"[1/5] Contracts OK ({live_sha[:16]}...) | RAM cache loaded in {time.time()-t_load:.1f}s")
print(f"      Splits: train={len(IDX_TR)}, valid={len(IDX_VA)}, test={len(IDX_TE)} | total={n_total}")


# --- 3. Generic Multi-Task UNet Wrapper for timm Encoders ---
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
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
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class TimmMultiTaskUNet(nn.Module):
    def __init__(self, backbone_name: str, dec_widths: list[int], use_coral: bool, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_coral = use_coral
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        chs = list(self.encoder.feature_info.channels())
        self.n_stages = len(chs)
        assert len(dec_widths) == self.n_stages - 1, f"dec_widths len {len(dec_widths)} != {self.n_stages-1}"

        self.up_blocks = nn.ModuleList()
        in_c = chs[-1]
        for i in range(self.n_stages - 2, -1, -1):
            out_c = dec_widths[self.n_stages - 2 - i]
            self.up_blocks.append(UpBlock(in_c, chs[i], out_c))
            in_c = out_c

        self.final_up = nn.Sequential(ConvBlock(in_c, 32), nn.Conv2d(32, 2, kernel_size=1))

        if self.use_coral:
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(2 * chs[-1], 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        h, w = x.shape[-2:]
        feats = self.encoder(x)
        d = feats[-1]
        for idx, up in enumerate(self.up_blocks):
            skip = feats[self.n_stages - 2 - idx]
            d = up(d, skip)
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        seg_logits = self.final_up(d)

        coral_logits = None
        if self.use_coral:
            top = feats[-1]
            gap = top.mean(dim=(2, 3))
            gmp = top.amax(dim=(2, 3))
            coral_logits = self.coral_mlp(torch.cat([gap, gmp], dim=1)) + self.coral_bias
        return seg_logits, coral_logits


BACKBONE_SPECS = {
    "mobilenetv3_large_100": {
        "dec_widths": [128, 64, 48, 32],
        "lr_enc": 3e-4,
        "lr_dec": 3e-4,
    },
    "convnext_tiny": {
        "dec_widths": [256, 128, 64],
        "lr_enc": 1e-4,
        "lr_dec": 3e-4,
    },
}

print("\n[2/5] Architecture Footprint Check (vs Stage 2 ResNet-34 24.61M):")
for bname, spec in BACKBONE_SPECS.items():
    tmp = TimmMultiTaskUNet(bname, spec["dec_widths"], use_coral=True, pretrained=False)
    enc_p = sum(p.numel() for p in tmp.encoder.parameters()) / 1e6
    tot_p = sum(p.numel() for p in tmp.parameters()) / 1e6
    with torch.no_grad():
        fs = tmp.encoder(torch.zeros(1, 3, TRAIN_SIZE, TRAIN_SIZE))
        strides = [TRAIN_SIZE // f.shape[-1] for f in fs]
        chs = [f.shape[1] for f in fs]
    print(f"      {bname:22s}: strides={strides} ch={chs} | enc={enc_p:.2f}M total={tot_p:.2f}M")
    del tmp


# --- 4. Loss, GPU Augmentation, Metrics & 4x Dihedral TTA ---
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return (1.0 - (2.0 * inter + smooth) / (denom + smooth)).mean()


def compute_loss(seg_logits, coral_logits, leaf_gt, les_gt, y_cls, coral_w: float):
    bce_lf = F.binary_cross_entropy_with_logits(seg_logits[:, 0], leaf_gt)
    bce_ls = F.binary_cross_entropy_with_logits(seg_logits[:, 1], les_gt)
    dice_lf = soft_dice_loss(seg_logits[:, 0], leaf_gt)
    dice_ls = soft_dice_loss(seg_logits[:, 1], les_gt)
    seg_loss = 0.5 * (bce_lf + dice_lf) + 0.5 * (bce_ls + dice_ls)
    if coral_w > 0.0 and coral_logits is not None:
        thresh = torch.arange(4, device=y_cls.device).unsqueeze(0)
        targets = (y_cls.unsqueeze(1) > thresh).float()
        c_loss = F.binary_cross_entropy_with_logits(coral_logits, targets)
        return seg_loss + coral_w * c_loss
    return seg_loss


def augment_batch_gpu(xb: torch.Tensor, lf: torch.Tensor, ls: torch.Tensor):
    bsz = xb.shape[0]
    # Per-sample D4 dihedral transform (same on RGB, leaf, lesion)
    for i in range(bsz):
        if random.random() < 0.5:
            xb[i] = torch.flip(xb[i], dims=[2])
            lf[i] = torch.flip(lf[i], dims=[1])
            ls[i] = torch.flip(ls[i], dims=[1])
        if random.random() < 0.5:
            xb[i] = torch.flip(xb[i], dims=[1])
            lf[i] = torch.flip(lf[i], dims=[0])
            ls[i] = torch.flip(ls[i], dims=[0])
        k = random.randint(0, 3)
        if k > 0:
            xb[i] = torch.rot90(xb[i], k=k, dims=[1, 2])
            lf[i] = torch.rot90(lf[i], k=k, dims=[0, 1])
            ls[i] = torch.rot90(ls[i], k=k, dims=[0, 1])
    # Mild photometric jitter (brightness/contrast + gentle channel scale) on RGB only
    if random.random() < 0.8:
        bright = torch.empty((bsz, 1, 1, 1), device=xb.device).uniform_(0.88, 1.12)
        contrast = torch.empty((bsz, 1, 1, 1), device=xb.device).uniform_(0.88, 1.12)
        ch_gain = torch.empty((bsz, 3, 1, 1), device=xb.device).uniform_(0.95, 1.05)
        mean_val = xb.mean(dim=(2, 3), keepdim=True)
        xb = ((xb - mean_val) * contrast + mean_val) * bright * ch_gain
        xb = xb.clamp_(0.0, 1.0)
    return xb, lf, ls


def sev_idx_from_s(s: float) -> int:
    if s <= 0.0:
        return 0
    elif s <= 10.0:
        return 1
    elif s <= 20.0:
        return 2
    elif s <= 30.0:
        return 3
    return 4


def dice_np(pred: np.ndarray, gt: np.ndarray, empty_val: float = 1.0) -> float:
    d = float(pred.sum() + gt.sum())
    return empty_val if d == 0.0 else float(2.0 * np.logical_and(pred, gt).sum() / d)


@torch.no_grad()
def predict_probs(model: nn.Module, indices: np.ndarray, use_tta: bool = True):
    model.eval()
    n = len(indices)
    lf_out = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    ls_out = np.zeros((n, TRAIN_SIZE, TRAIN_SIZE), dtype=np.float32)
    cl_out = np.zeros((n, 4), dtype=np.float32) if model.use_coral else None
    views = [None, [3], [2], [2, 3]] if use_tta else [None]

    for st in range(0, n, EVAL_BATCH):
        en = min(n, st + EVAL_BATCH)
        sub_idx = indices[st:en]
        xb = torch.from_numpy(ALL_RGB[sub_idx]).to(DEVICE, dtype=torch.float32) / 255.0
        xb = (xb - IMAGENET_MEAN) / IMAGENET_STD

        acc_lf = torch.zeros((en - st, TRAIN_SIZE, TRAIN_SIZE), device=DEVICE)
        acc_ls = torch.zeros((en - st, TRAIN_SIZE, TRAIN_SIZE), device=DEVICE)
        acc_cl = torch.zeros((en - st, 4), device=DEVICE) if model.use_coral else None

        with torch.amp.autocast("cuda", dtype=torch.float16):
            for dims in views:
                xv = torch.flip(xb, dims=dims) if dims is not None else xb
                seg_l, cor_l = model(xv)
                p = torch.sigmoid(seg_l.float())
                if dims is not None:
                    p = torch.flip(p, dims=dims)
                acc_lf += p[:, 0]
                acc_ls += p[:, 1]
                if model.use_coral:
                    acc_cl += cor_l.float()

        lf_out[st:en] = (acc_lf / len(views)).cpu().numpy()
        ls_out[st:en] = (acc_ls / len(views)).cpu().numpy()
        if model.use_coral:
            cl_out[st:en] = (acc_cl / len(views)).cpu().numpy()
    return lf_out, ls_out, cl_out


def build_pred_df(indices: np.ndarray, lf_p: np.ndarray, ls_p: np.ndarray, cl_l: np.ndarray | None,
                  backbone: str, variant: str, seed_tag: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for k, gi in enumerate(indices):
        plf, pls = lf_p[k], ls_p[k]
        pred_lf = plf >= 0.5
        pred_ls = pred_lf & (pls >= 0.5)
        gt_lf = ALL_LEAF[gi] > 0.5
        gt_ls = ALL_LES[gi] > 0.5
        lf_px = int(pred_lf.sum())
        ls_px = int(pred_ls.sum())
        s_pred = float(100.0 * ls_px / lf_px) if lf_px > 0 else 0.0
        s_lo = float(100.0 * int((pred_lf & (pls >= 0.65)).sum()) / lf_px) if lf_px > 0 else 0.0
        s_hi = float(100.0 * int((pred_lf & (pls >= 0.35)).sum()) / lf_px) if lf_px > 0 else 0.0
        maxp = float(pls[pred_lf].max()) if lf_px > 0 else 0.0
        gt_dis = bool(S_GT[gi] > 0.0)

        rec = {
            "backbone": backbone,
            "variant": variant,
            "seed_tag": seed_tag,
            "image_id": df_man.loc[gi, "image_id"],
            "split": df_man.loc[gi, "split"],
            "s_gt": float(S_GT[gi]),
            "severity_idx": int(Y_IDX[gi]),
            "gt_diseased": gt_dis,
            "leaf_dice": dice_np(pred_lf, gt_lf, 1.0),
            "lesion_dice_diseased": dice_np(pred_ls, gt_ls, 1.0) if gt_dis else np.nan,
            "s_pred": s_pred,
            "s_lo_t065": s_lo,
            "s_hi_t035": s_hi,
            "u_thresh": 0.5 * max(0.0, s_hi - s_lo),
            "lesion_max_prob_in_leaf": maxp,
            "seg_pred_idx": sev_idx_from_s(s_pred),
        }
        if cl_l is not None:
            cp = 1.0 / (1.0 + np.exp(-np.clip(cl_l[k], -20, 20)))
            rec["coral_pred_idx"] = int((cp > 0.5).sum())
            for j in range(4):
                rec[f"coral_logit_{j}"] = float(cl_l[k, j])
        else:
            rec["coral_pred_idx"] = np.nan
            for j in range(4):
                rec[f"coral_logit_{j}"] = np.nan
        rows.append(rec)

    df_out = pd.DataFrame(rows)
    y_t = df_out["severity_idx"].to_numpy(dtype=int)
    y_p = df_out["seg_pred_idx"].to_numpy(dtype=int)
    qwk = float(cohen_kappa_score(y_t, y_p, weights="quadratic"))
    ord_mae = float(np.abs(y_t - y_p).mean())
    f1 = float(f1_score(y_t, y_p, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    acc = float((y_t == y_p).mean())
    sev_mae = float(np.abs(df_out["s_gt"].to_numpy() - df_out["s_pred"].to_numpy()).mean())
    dis = df_out["gt_diseased"].to_numpy(dtype=bool)
    lf_d = float(df_out["leaf_dice"].mean())
    dis_d = float(df_out.loc[dis, "lesion_dice_diseased"].mean())
    hfp = float(100.0 * (df_out.loc[~dis, "s_pred"] > 0.0).mean())

    c_qwk = float("nan")
    c_f1 = float("nan")
    if cl_l is not None:
        yc = df_out["coral_pred_idx"].to_numpy(dtype=int)
        c_qwk = float(cohen_kappa_score(y_t, yc, weights="quadratic"))
        c_f1 = float(f1_score(y_t, yc, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))

    metrics = {
        "n": int(len(df_out)),
        "QWK": round(qwk, 4),
        "ordinal_MAE": round(ord_mae, 4),
        "macro_F1": round(f1, 4),
        "acc": round(acc, 4),
        "severity_MAE_pct": round(sev_mae, 4),
        "lesion_Dice_diseased": round(dis_d, 4),
        "leaf_Dice": round(lf_d, 4),
        "healthy_FP_rate_pct": round(hfp, 2),
        "CORAL_QWK": round(c_qwk, 4) if np.isfinite(c_qwk) else np.nan,
        "CORAL_macro_F1": round(c_f1, 4) if np.isfinite(c_f1) else np.nan,
    }
    return df_out, metrics


# --- 5. [3/5] Resume-Safe Training Loop (12 Runs) ---
RUN_PLAN = [
    ("mobilenetv3_large_100", "SegOnly", False, 42),
    ("mobilenetv3_large_100", "SegCORAL", True, 42),
    ("convnext_tiny", "SegOnly", False, 42),
    ("convnext_tiny", "SegCORAL", True, 42),
    ("mobilenetv3_large_100", "SegOnly", False, 102),
    ("mobilenetv3_large_100", "SegOnly", False, 202),
    ("mobilenetv3_large_100", "SegCORAL", True, 102),
    ("mobilenetv3_large_100", "SegCORAL", True, 202),
    ("convnext_tiny", "SegOnly", False, 102),
    ("convnext_tiny", "SegOnly", False, 202),
    ("convnext_tiny", "SegCORAL", True, 102),
    ("convnext_tiny", "SegCORAL", True, 202),
]

t_all_start = time.time()
print(f"\n[3/5] Running / Resuming {len(RUN_PLAN)} Backbone Ablation Runs (EPOCHS={EPOCHS}, BS={BATCH_SIZE}, AMP=True) ...")

for idx_r, (bname, variant, use_coral, seed) in enumerate(RUN_PLAN, 1):
    run_name = f"{bname}_{variant}_s{seed}"
    rdir = MODELS_DIR / run_name
    rdir.mkdir(parents=True, exist_ok=True)
    done_p = rdir / "done.json"
    ckpt_p = rdir / "best.pt"

    if done_p.exists() and ckpt_p.exists():
        dj = json.loads(done_p.read_text(encoding="utf-8"))
        if dj.get("dataset_sha256") == live_sha:
            print(
                f"  [{idx_r:2d}/12 SKIP] {run_name:38s} | "
                f"VAL QWK={dj['val_metrics']['QWK']:.4f} | "
                f"TEST QWK={dj['test_metrics']['QWK']:.4f} F1={dj['test_metrics']['macro_F1']:.4f} "
                f"DisD={dj['test_metrics']['lesion_Dice_diseased']:.4f}"
            )
            continue

    set_seed(seed)
    spec = BACKBONE_SPECS[bname]
    coral_w = CORAL_WEIGHT if use_coral else 0.0
    model = TimmMultiTaskUNet(bname, spec["dec_widths"], use_coral=use_coral, pretrained=True).to(DEVICE)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW(
        [{"params": enc_params, "lr": spec["lr_enc"]}, {"params": dec_params, "lr": spec["lr_dec"]}],
        weight_decay=WEIGHT_DECAY,
    )

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < WARMUP_EPOCHS:
            return 0.1 + 0.9 * (ep_idx + 1) / WARMUP_EPOCHS
        prog = (ep_idx - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_sel = -1e9
    best_ep = 0
    best_state = None
    tr_start = time.time()
    print(f"  [{idx_r:2d}/12 TRAIN] {run_name} (lr_enc={spec['lr_enc']}, lr_dec={spec['lr_dec']}, coral_w={coral_w}, {params_m:.2f}M)")

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = IDX_TR.copy()
        np.random.shuffle(perm)
        ep_loss = 0.0
        n_batches = 0

        for st in range(0, len(perm) - BATCH_SIZE + 1, BATCH_SIZE):
            b_idx = perm[st:st + BATCH_SIZE]
            xb = torch.from_numpy(ALL_RGB[b_idx]).to(DEVICE, dtype=torch.float32) / 255.0
            lf = torch.from_numpy(ALL_LEAF[b_idx]).to(DEVICE)
            ls = torch.from_numpy(ALL_LES[b_idx]).to(DEVICE)
            yc = torch.from_numpy(Y_IDX[b_idx]).to(DEVICE)

            xb, lf, ls = augment_batch_gpu(xb, lf, ls)
            xb = (xb - IMAGENET_MEAN) / IMAGENET_STD

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                seg_l, cor_l = model(xb)
                loss = compute_loss(seg_l.float(), cor_l.float() if cor_l is not None else None, lf, ls, yc, coral_w)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Validate every epoch from ep 1..EPOCHS (only 96 imgs, ~0.12s/ep)
        lf_va, ls_va, _ = predict_probs(model, IDX_VA, use_tta=False)
        _, m_va = build_pred_df(IDX_VA, lf_va, ls_va, None, bname, variant, f"s{seed}")
        sel_score = (
            0.55 * m_va["QWK"]
            + 0.25 * m_va["macro_F1"]
            + 0.20 * m_va["lesion_Dice_diseased"]
            - 0.01 * min(m_va["severity_MAE_pct"], 10.0)
        )
        if sel_score > best_sel:
            best_sel = sel_score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 20, 40, 65):
            print(
                f"          ep {ep:2d}/{EPOCHS} | loss={ep_loss/max(1,n_batches):.4f} | "
                f"val QWK={m_va['QWK']:.4f} F1={m_va['macro_F1']:.4f} "
                f"MAE={m_va['severity_MAE_pct']:.3f} DisD={m_va['lesion_Dice_diseased']:.4f} "
                f"HFP={m_va['healthy_FP_rate_pct']:.1f}% (best@{best_ep})"
            )

    # Restore best checkpoint, save to Drive & run 4x TTA on valid+test
    model.load_state_dict(best_state, strict=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "backbone": bname,
            "variant": variant,
            "use_coral": use_coral,
            "dec_widths": spec["dec_widths"],
            "seed": seed,
            "best_epoch": best_ep,
            "params_M": round(params_m, 2),
            "dataset_sha256": live_sha,
        },
        ckpt_p,
    )

    lf_va_t, ls_va_t, cl_va_t = predict_probs(model, IDX_VA, use_tta=True)
    lf_te_t, ls_te_t, cl_te_t = predict_probs(model, IDX_TE, use_tta=True)
    df_va_p, m_va_t = build_pred_df(IDX_VA, lf_va_t, ls_va_t, cl_va_t, bname, variant, f"s{seed}")
    df_te_p, m_te_t = build_pred_df(IDX_TE, lf_te_t, ls_te_t, cl_te_t, bname, variant, f"s{seed}")

    np.savez_compressed(
        rdir / "probs_4xtta_valtest.npz",
        lf_va=lf_va_t.astype(np.float16), ls_va=ls_va_t.astype(np.float16),
        cl_va=cl_va_t.astype(np.float32) if cl_va_t is not None else np.array([]),
        lf_te=lf_te_t.astype(np.float16), ls_te=ls_te_t.astype(np.float16),
        cl_te=cl_te_t.astype(np.float32) if cl_te_t is not None else np.array([]),
    )
    pd.concat([df_va_p, df_te_p], ignore_index=True).to_parquet(rdir / "preds_4xtta.parquet", index=False)

    runtime_s = time.time() - tr_start
    done_obj = {
        "run_name": run_name,
        "backbone": bname,
        "variant": variant,
        "use_coral": use_coral,
        "seed": seed,
        "params_M": round(params_m, 2),
        "best_epoch": best_ep,
        "best_sel_score": round(best_sel, 5),
        "runtime_sec": round(runtime_s, 1),
        "dataset_sha256": live_sha,
        "val_metrics": m_va_t,
        "test_metrics": m_te_t,
    }
    done_p.write_text(json.dumps(done_obj, indent=2), encoding="utf-8")
    print(
        f"  [DONE] {run_name:36s} ({runtime_s:5.1f}s, best@{best_ep:2d}, {params_m:.2f}M) | "
        f"VAL(4x) QWK={m_va_t['QWK']:.4f} MAE={m_va_t['severity_MAE_pct']:.3f} | "
        f"TEST(4x) QWK={m_te_t['QWK']:.4f} F1={m_te_t['macro_F1']:.4f} "
        f"MAE={m_te_t['severity_MAE_pct']:.3f} DisD={m_te_t['lesion_Dice_diseased']:.4f}"
    )
    del model, optimizer, scheduler, scaler, best_state
    torch.cuda.empty_cache()


# --- 6. [4/5] True Pixel-Level 3-Seed Ensembles + Stage 2 ResNet-34 Comparison ---
print("\n[4/5] Computing True Pixel-Level 3-Seed Ensembles & Paired Bootstrap Comparisons ...")
sum_rows = []
all_pred_dfs = []
ens_lookup = {}

for bname in ["mobilenetv3_large_100", "convnext_tiny"]:
    for variant, use_coral in [("SegOnly", False), ("SegCORAL", True)]:
        lf_va_list, ls_va_list, cl_va_list = [], [], []
        lf_te_list, ls_te_list, cl_te_list = [], [], []
        p_m = np.nan
        for s in SEEDS:
            rdir = MODELS_DIR / f"{bname}_{variant}_s{s}"
            dj = json.loads((rdir / "done.json").read_text(encoding="utf-8"))
            p_m = dj["params_M"]
            all_pred_dfs.append(pd.read_parquet(rdir / "preds_4xtta.parquet"))
            npz = np.load(rdir / "probs_4xtta_valtest.npz")
            lf_va_list.append(npz["lf_va"].astype(np.float32))
            ls_va_list.append(npz["ls_va"].astype(np.float32))
            lf_te_list.append(npz["lf_te"].astype(np.float32))
            ls_te_list.append(npz["ls_te"].astype(np.float32))
            if use_coral:
                cl_va_list.append(npz["cl_va"].astype(np.float32))
                cl_te_list.append(npz["cl_te"].astype(np.float32))

        df_va_e, m_va_e = build_pred_df(
            IDX_VA,
            np.mean(lf_va_list, axis=0), np.mean(ls_va_list, axis=0),
            np.mean(cl_va_list, axis=0) if use_coral else None,
            bname, variant, "ensemble_3seed",
        )
        df_te_e, m_te_e = build_pred_df(
            IDX_TE,
            np.mean(lf_te_list, axis=0), np.mean(ls_te_list, axis=0),
            np.mean(cl_te_list, axis=0) if use_coral else None,
            bname, variant, "ensemble_3seed",
        )
        all_pred_dfs.extend([df_va_e, df_te_e])
        ens_lookup[f"{bname}_{variant}_ens3"] = df_te_e
        for sp_lbl, mm in [("valid", m_va_e), ("test", m_te_e)]:
            sum_rows.append({"backbone": bname, "variant": variant, "seed_tag": "ensemble_3seed", "split": sp_lbl, "params_M": p_m, **mm})

# Load Stage 2 ResNet-34 reference predictions from images_v4
df_s2_raw = pd.read_parquet(S2_DIR / "visual_preds_raw.parquet")
s2_te_id_order = df_man.loc[IDX_TE, "image_id"].tolist()
for ref_arch, ref_tag, ref_label, ref_pm in [
    (s2_win["winner_arch"], "ensemble_3seed", "SegCORAL" if s2_win["winner_use_coral"] else "SegOnly", 24.61),
]:
    sub_all = df_s2_raw[(df_s2_raw["model_arch"] == ref_arch) & (df_s2_raw["seed_tag"] == ref_tag)]
    for sp_lbl in ["valid", "test"]:
        sub = sub_all[sub_all["split"] == sp_lbl].copy()
        y_t = sub["severity_idx"].to_numpy(dtype=int)
        y_p = sub["seg_pred_idx"].to_numpy(dtype=int)
        dis = sub["gt_diseased"].to_numpy(dtype=bool)
        c_qwk = float("nan")
        c_f1 = float("nan")
        if "coral_pred_idx" in sub.columns and sub["coral_pred_idx"].notna().all():
            yc = sub["coral_pred_idx"].to_numpy(dtype=int)
            c_qwk = round(float(cohen_kappa_score(y_t, yc, weights="quadratic")), 4)
            c_f1 = round(float(f1_score(y_t, yc, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)), 4)
        sum_rows.append({
            "backbone": "resnet34_stage2_ref",
            "variant": ref_label,
            "seed_tag": ref_tag,
            "split": sp_lbl,
            "params_M": ref_pm,
            "n": int(len(sub)),
            "QWK": round(float(cohen_kappa_score(y_t, y_p, weights="quadratic")), 4),
            "ordinal_MAE": round(float(np.abs(y_t - y_p).mean()), 4),
            "macro_F1": round(float(f1_score(y_t, y_p, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)), 4),
            "acc": round(float((y_t == y_p).mean()), 4),
            "severity_MAE_pct": round(float(np.abs(sub["s_gt"] - sub["s_pred"]).mean()), 4),
            "lesion_Dice_diseased": round(float(sub.loc[dis, "lesion_dice_diseased"].mean()), 4),
            "leaf_Dice": round(float(sub["leaf_dice"].mean()), 4),
            "healthy_FP_rate_pct": round(float(100.0 * (sub.loc[~dis, "s_pred"] > 0.0).mean()), 2),
            "CORAL_QWK": c_qwk,
            "CORAL_macro_F1": c_f1,
        })
    te_ref = sub_all[sub_all["split"] == "test"].set_index("image_id").loc[s2_te_id_order].reset_index()
    ens_lookup["ResNet34_stage2_ens3"] = te_ref

df_sum = pd.DataFrame(sum_rows)
df_sum.to_csv(OUT_DIR / "ablation_summary.csv", index=False)
df_all_preds = pd.concat(all_pred_dfs, ignore_index=True)
df_all_preds.to_parquet(OUT_DIR / "visual_preds_raw_all.parquet", index=False)

# Paired Bootstrap Tests (Locked Test n=97, 2000 resamples)
def paired_compare(dfA: pd.DataFrame, dfB: pd.DataFrame, colA: str, colB: str, nameA: str, nameB: str) -> dict:
    a = dfA.set_index("image_id").loc[s2_te_id_order]
    b = dfB.set_index("image_id").loc[s2_te_id_order]
    y_t = a["severity_idx"].to_numpy(dtype=int)
    pA = a[colA].to_numpy(dtype=int)
    pB = b[colB].to_numpy(dtype=int)
    rng = np.random.default_rng(42)
    n = len(y_t)
    dq_list = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_t[idx])) > 1:
            dq_list.append(
                cohen_kappa_score(y_t[idx], pA[idx], weights="quadratic") -
                cohen_kappa_score(y_t[idx], pB[idx], weights="quadratic")
            )
    dq_obs = float(cohen_kappa_score(y_t, pA, weights="quadratic") - cohen_kappa_score(y_t, pB, weights="quadratic"))
    df1_obs = float(
        f1_score(y_t, pA, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0) -
        f1_score(y_t, pB, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)
    )
    aeA = np.abs(a["s_gt"].to_numpy() - a["s_pred"].to_numpy())
    aeB = np.abs(b["s_gt"].to_numpy() - b["s_pred"].to_numpy())
    dis = a["gt_diseased"].to_numpy(dtype=bool)
    ddA = a["lesion_dice_diseased"].to_numpy()[dis]
    ddB = b["lesion_dice_diseased"].to_numpy()[dis]
    try:
        wp_ae = float(wilcoxon(aeA, aeB).pvalue) if not np.allclose(aeA, aeB) else np.nan
    except ValueError:
        wp_ae = np.nan
    try:
        wp_dd = float(wilcoxon(ddA, ddB).pvalue) if not np.allclose(ddA, ddB) else np.nan
    except ValueError:
        wp_dd = np.nan
    return {
        "comp_A": nameA,
        "comp_B": nameB,
        "dQWK": round(dq_obs, 5),
        "dQWK_CI95": f"[{np.percentile(dq_list, 2.5):.5f}, {np.percentile(dq_list, 97.5):.5f}]",
        "dF1": round(df1_obs, 5),
        "dSevMAE_pp": round(float(aeA.mean() - aeB.mean()), 5),
        "wilcoxon_p_SevAE": round(wp_ae, 6) if np.isfinite(wp_ae) else np.nan,
        "dDisDice": round(float(ddA.mean() - ddB.mean()), 5),
        "wilcoxon_p_DisDice": round(wp_dd, 6) if np.isfinite(wp_dd) else np.nan,
    }

pair_rows = [
    paired_compare(ens_lookup["ResNet34_stage2_ens3"], ens_lookup["ResNet34_stage2_ens3"], "seg_pred_idx", "coral_pred_idx", "ResNet34_V2(seg)", "ResNet34_V2(coral)"),
    paired_compare(ens_lookup["mobilenetv3_large_100_SegCORAL_ens3"], ens_lookup["mobilenetv3_large_100_SegOnly_ens3"], "seg_pred_idx", "seg_pred_idx", "MBV3_SegCORAL_ens3", "MBV3_SegOnly_ens3"),
    paired_compare(ens_lookup["mobilenetv3_large_100_SegCORAL_ens3"], ens_lookup["mobilenetv3_large_100_SegCORAL_ens3"], "seg_pred_idx", "coral_pred_idx", "MBV3_SegCORAL(seg)", "MBV3_SegCORAL(coral)"),
    paired_compare(ens_lookup["mobilenetv3_large_100_SegOnly_ens3"], ens_lookup["ResNet34_stage2_ens3"], "seg_pred_idx", "seg_pred_idx", "MBV3_SegOnly_ens3", "ResNet34_stage2_ens3"),
    paired_compare(ens_lookup["convnext_tiny_SegCORAL_ens3"], ens_lookup["convnext_tiny_SegOnly_ens3"], "seg_pred_idx", "seg_pred_idx", "ConvNeXt_SegCORAL_ens3", "ConvNeXt_SegOnly_ens3"),
    paired_compare(ens_lookup["convnext_tiny_SegCORAL_ens3"], ens_lookup["convnext_tiny_SegCORAL_ens3"], "seg_pred_idx", "coral_pred_idx", "ConvNeXt_SegCORAL(seg)", "ConvNeXt_SegCORAL(coral)"),
    paired_compare(ens_lookup["convnext_tiny_SegCORAL_ens3"], ens_lookup["ResNet34_stage2_ens3"], "seg_pred_idx", "seg_pred_idx", "ConvNeXt_SegCORAL_ens3", "ResNet34_stage2_ens3"),
]
df_pairs = pd.DataFrame(pair_rows)
df_pairs.to_csv(OUT_DIR / "ablation_paired_tests.csv", index=False)


# --- 7. [5/5] Summary Plot & JSON Seal ---
df_te_s = df_sum[df_sum["split"] == "test"].copy()
labels = [f"{r.backbone.replace('_stage2_ref','').replace('_large_100','')}\n{r.variant}" for r in df_te_s.itertuples()]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
for ax, col, title, yl in [
    (axes[0], "QWK", "Locked Test QWK (images_v4)", (0.94, 1.005)),
    (axes[1], "macro_F1", "Locked Test Macro-F1 (images_v4)", (0.85, 1.005)),
    (axes[2], "lesion_Dice_diseased", "Diseased Lesion Dice (images_v4)", (0.86, 0.94)),
]:
    ax.bar(labels, df_te_s[col], alpha=0.88)
    ax.set_ylim(*yl)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=22, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "backbone_ablation_comparison.png", dpi=150)
plt.close()

stage7_sum = {
    "image_version": "images_v4",
    "dataset_sha256": live_sha,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "total_runtime_min": round((time.time() - t_all_start) / 60.0, 2),
    "test_headline": df_te_s.to_dict(orient="records"),
}
(OUT_DIR / "stage7_summary.json").write_text(json.dumps(stage7_sum, indent=2), encoding="utf-8")

print("\n" + "=" * 80)
print(f"[5/5] EXP-07 COMPLETE in {(time.time()-t_all_start)/60.0:.2f} min | SEALED {OUT_DIR}")
print("=" * 80)
print("\nStage 7 Headline Comparison (4x TTA, Locked Test n=97):")
print(df_te_s[["backbone", "variant", "params_M", "QWK", "macro_F1", "severity_MAE_pct", "lesion_Dice_diseased", "leaf_Dice", "healthy_FP_rate_pct", "CORAL_QWK"]].to_string(index=False))
print("\nStage 7 Headline Comparison (4x TTA, Valid n=96):")
df_va_s = df_sum[df_sum["split"] == "valid"].copy()
print(df_va_s[["backbone", "variant", "params_M", "QWK", "macro_F1", "severity_MAE_pct", "lesion_Dice_diseased", "leaf_Dice", "healthy_FP_rate_pct", "CORAL_QWK"]].to_string(index=False))
print("\nPaired Bootstrap Comparisons (Locked Test n=97, A - B):")
print(df_pairs.to_string(index=False))


# # **`Cell 09 | EXP-08: Monthly/Seasonal Fusion Priors & Cost-Sensitive Decision Utility (CPU)`**

# In[ ]:

import os, shutil
from google.colab import drive

if not os.path.ismount("/content/drive"):
    if os.path.exists("/content/drive"):
        shutil.rmtree("/content/drive")  # mkdir থেকে তৈরি হওয়া ফাঁকা লোকাল ফোল্ডার সরাতে
    drive.mount("/content/drive")


# In[ ]:

# ==============================================================================
# CELL 09 | EXP-08: MONTHLY/SEASONAL FUSION PRIORS & DECISION UTILITY (CPU)
# Active dataset: images_v4 | Writes ONLY to runs/images_v4/08_monthly_fusion_utility
# ==============================================================================
import os, json, math, time, hashlib, shutil, warnings
from pathlib import Path
from datetime import datetime, timezone

# ---------------- SAFE GOOGLE DRIVE MOUNT ----------------
DRIVE_MOUNT = Path("/content/drive")
if not os.path.ismount(str(DRIVE_MOUNT)):
    # Clean accidental empty stub dirs created by mkdir before mounting
    if DRIVE_MOUNT.exists():
        n_files = sum(len(files) for _, _, files in os.walk(str(DRIVE_MOUNT)))
        if n_files == 0:
            shutil.rmtree(str(DRIVE_MOUNT))
            print("[MOUNT] Removed empty unmounted stub dir /content/drive before mounting.")
        else:
            raise RuntimeError(
                f"/content/drive is not mounted and contains {n_files} local file(s); inspect before mounting."
            )
    from google.colab import drive
    drive.mount(str(DRIVE_MOUNT))
else:
    print("[MOUNT] Google Drive already mounted.")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore", category=FutureWarning)
t0 = time.time()

# ---------------- CONFIG ----------------
ACTIVE_VER = "images_v4"
BASE_DIR   = DRIVE_MOUNT / "MyDrive" / "2nd Phase PLB Workspace"
SENSOR_DIR = BASE_DIR / "frozen_sensor"
RUN_DIR    = BASE_DIR / "runs" / ACTIVE_VER
S1_DIR     = RUN_DIR / "01_manifest"
S2_DIR     = RUN_DIR / "02_visual_models"
S3_DIR     = RUN_DIR / "03_calibration"
S4_DIR     = RUN_DIR / "04_fusion"
S6_DIR     = RUN_DIR / "06_robustness_stress"
OUT_DIR    = RUN_DIR / "08_monthly_fusion_utility"

assert BASE_DIR.exists(), f"Workspace not found after mount: {BASE_DIR}"
assert SENSOR_DIR.exists(), f"frozen_sensor not found: {SENSOR_DIR}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MC_REPS = 50
N_BOOT = 2000
APR_SEP = [4, 5, 6, 7, 8, 9]
ALL_MONTHS = list(range(1, 13))
LAMBDAS = [1, 2, 3, 5, 10, 15, 20]
DEFER_FRACS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
SCOUT_COSTS = [0.25, 0.50]

rng = np.random.default_rng(SEED)

print("=" * 88)
print(f"CELL 09 | EXP-08: MONTHLY/SEASONAL FUSION PRIORS & DECISION UTILITY | {ACTIVE_VER}")
print(f"UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} | Output: {OUT_DIR}")
print("=" * 88)

# ---------------- HELPERS ----------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def norm_y_cls(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        arr = series.astype(int).to_numpy()
    else:
        mp = {}
        for v in series.dropna().unique():
            sv = str(v).strip().lower()
            if sv in ("0", "r0", "low", "r0_low") or "low" in sv:
                mp[v] = 0
            elif sv in ("1", "r1", "mod", "moderate", "r1_mod") or "mod" in sv:
                mp[v] = 1
            elif sv in ("2", "r2", "high", "r2_high") or "high" in sv:
                mp[v] = 2
            else:
                raise ValueError(f"Unknown y_cls value: {v}")
        arr = series.map(mp).astype(int).to_numpy()
    assert set(np.unique(arr)).issubset({0, 1, 2}), f"Unexpected y_cls values: {np.unique(arr)}"
    return arr

def norm_bool(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int).to_numpy() != 0
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"]).to_numpy()

def safe_probs(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    P = np.clip(P, eps, 1.0)
    return P / P.sum(axis=-1, keepdims=True)

def nll_vec(P: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    P = safe_probs(P, eps)
    return -np.log(np.clip(P[np.arange(len(y)), y], eps, 1.0))

def rps_vec(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    P = safe_probs(P)
    K = P.shape[1]
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = (np.arange(K - 1)[None, :] >= y[:, None]).astype(np.float64)
    return np.mean((cdf_p - cdf_y) ** 2, axis=1)

def qwk_safe(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int = 5) -> float:
    if len(np.unique(y_true)) < 2 and len(np.unique(y_pred)) < 2:
        return 1.0 if np.all(y_true == y_pred) else 0.0
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=list(range(n_cls))))

def sinkhorn_ipf(K: np.ndarray, row_target: np.ndarray, col_target: np.ndarray,
                 max_iter: int = 5000, tol: float = 1e-12):
    r = np.clip(np.asarray(row_target, dtype=np.float64), 1e-12, None)
    c = np.clip(np.asarray(col_target, dtype=np.float64), 1e-12, None)
    r = r / r.sum()
    c = c / c.sum()
    K = np.asarray(K, dtype=np.float64)
    u = np.ones(K.shape[0], dtype=np.float64)
    v = np.ones(K.shape[1], dtype=np.float64)
    err = np.inf
    for _ in range(max_iter):
        u = r / np.maximum(K @ v, 1e-300)
        v = c / np.maximum(K.T @ u, 1e-300)
        J = (u[:, None] * K) * v[None, :]
        err = max(float(np.max(np.abs(J.sum(axis=1) - r))),
                  float(np.max(np.abs(J.sum(axis=0) - c))))
        if err < tol:
            break
    J = (u[:, None] * K) * v[None, :]
    C_given_R = J / np.maximum(J.sum(axis=1, keepdims=True), 1e-300)
    return J, C_given_R, err

def bayes_fuse(P_vis: np.ndarray, P_R_win: np.ndarray,
               C_given_R: np.ndarray, p_img: np.ndarray) -> np.ndarray:
    """P_vis: (..., 5), P_R_win: (..., 3) or (3,) -> returns (..., 5)"""
    P_env = np.matmul(P_R_win, C_given_R)  # (..., 5)
    lr = np.clip(P_env, 1e-15, 1.0) / np.clip(p_img, 1e-15, 1.0)
    P_f = np.clip(P_vis, 1e-15, 1.0) * lr
    return P_f / P_f.sum(axis=-1, keepdims=True)

def find_col(cols, cands):
    low = {c.lower(): c for c in cols}
    for cand in cands:
        if cand.lower() in low:
            return low[cand.lower()]
    return None

def find_prob_cols(cols, prefixes):
    for pfx in prefixes:
        names = [f"{pfx}{i}" for i in range(5)]
        if all(n in cols for n in names):
            return names
    low = {c.lower(): c for c in cols}
    for pfx in prefixes:
        names = [f"{pfx}{i}".lower() for i in range(5)]
        if all(n in low for n in names):
            return [low[n] for n in names]
    return None

def paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    b_rng = np.random.default_rng(seed)
    idx = b_rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

def load_json_if_exists(p: Path):
    if p.exists():
        with open(p, "r") as f:
            return json.load(f)
    return {}

# ==============================================================================
# [1/6] LOAD SEALED READ-ONLY CONTRACTS & INSPECT STAGE 6 SCHEMA
# ==============================================================================
print("\n[1/6] Loading sealed read-only contracts ...")

for req in [SENSOR_DIR / "sensor_fusion_ready.parquet",
            S3_DIR / "visual_probs_calibrated.parquet",
            S4_DIR / "fusion_summary.json"]:
    assert req.exists(), f"Missing required file: {req}"

cfg_path = BASE_DIR / "pipeline_config.yaml"
if cfg_path.exists():
    cfg_txt = cfg_path.read_text()
    print(f"  pipeline_config.yaml found ({len(cfg_txt)} bytes) | active_v4={'images_v4' in cfg_txt}")

cal_params = load_json_if_exists(S3_DIR / "calibration_params.json")
fus_sum    = load_json_if_exists(S4_DIR / "fusion_summary.json")
s6_sum     = load_json_if_exists(S6_DIR / "stage6_summary.json") or load_json_if_exists(S6_DIR / "summary.json")

# Cross-check dataset_sha256 across sealed JSONs
hashes = {}
for tag, d in [("S3", cal_params), ("S4", fus_sum), ("S6", s6_sum)]:
    for k in ["dataset_sha256", "active_dataset_sha256", "contract_sha256"]:
        if isinstance(d, dict) and k in d and d[k]:
            hashes[tag] = str(d[k])
            break
print(f"  dataset_sha256 tags  : { {k: v[:16] + '...' for k, v in hashes.items()} }")
if len(set(hashes.values())) > 1:
    print(f"  [WARN] Hash mismatch detected across stages: {hashes}")

# Load sensor
sensor_df = pd.read_parquet(SENSOR_DIR / "sensor_fusion_ready.parquet")
sensor_sha = sha256_file(SENSOR_DIR / "sensor_fusion_ready.parquet")
sensor_df["y_cls_int"] = norm_y_cls(sensor_df["y_cls"])
sensor_df["is_apr_sep_b"] = norm_bool(sensor_df["_is_apr_sep"])
sensor_df["month_int"] = sensor_df["month"].astype(int)
s_probs_cols = ["ens_p_low", "ens_p_mod", "ens_p_high"]
assert all(c in sensor_df.columns for c in s_probs_cols), f"Missing sensor prob cols in {list(sensor_df.columns)}"

split_counts = sensor_df["spatial_split"].value_counts().to_dict()
n_stations = int(sensor_df["station_id"].nunique())
print(f"  sensor_fusion_ready  : {sensor_df.shape} | sha={sensor_sha[:16]}... | stations={n_stations}")
print(f"  spatial_split counts : {split_counts}")

# Load calibrated visual predictions (Stage 3)
vis_df = pd.read_parquet(S3_DIR / "visual_probs_calibrated.parquet")
p_cal_cols = find_prob_cols(vis_df.columns, ["p_cal_c", "p_c"])
assert p_cal_cols is not None, f"Could not find p_cal_c0..4 in {list(vis_df.columns)}"
vis_test = vis_df[vis_df["split"] == "test"].copy().sort_values("image_id").reset_index(drop=True)
vis_train = vis_df[vis_df["split"] == "train"].copy()
assert len(vis_test) == 97, f"Expected 97 images_v4 test rows, got {len(vis_test)}"

# Determine p_img_train_prior from Stage 4 / Stage 3 (fallback: train split class freq)
p_img_ref = None
for src, k in [(fus_sum, "visual_p_img_train_prior"), (cal_params, "p_img_train_prior")]:
    if isinstance(src, dict) and k in src and src[k] is not None:
        p_img_ref = np.asarray(src[k], dtype=np.float64)
        p_img_src = k
        break
if p_img_ref is None:
    vc = vis_train["severity_idx"].value_counts().reindex(range(5), fill_value=0).to_numpy(dtype=np.float64)
    p_img_ref = vc / vc.sum()
    p_img_src = "vis_train_severity_idx"
p_img_ref = p_img_ref / p_img_ref.sum()
print(f"  P_img_train ({p_img_src}): {np.round(p_img_ref, 6).tolist()}")

# Stage 4 coupling matrix & gamma
gamma_def = float(fus_sum.get("coupling_default_gamma", 1.5))
C_ref = np.asarray(fus_sum["coupling_matrix_default"], dtype=np.float64)
assert C_ref.shape == (3, 5), f"Unexpected coupling_matrix_default shape: {C_ref.shape}"
p_clim_s4 = np.asarray(fus_sum.get("sensor_schema", {}).get("p_clim_R", [0.515427, 0.333097, 0.151476]), dtype=np.float64)
p_clim_s4 = p_clim_s4 / p_clim_s4.sum()

# Check exact bilinear ordinal kernel parity (allowing JSON float rounding)
u_ord = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
v_ord = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
K_bilin = np.exp(gamma_def * np.outer(u_ord, v_ord))
_, C_bilin, err_ipf_self = sinkhorn_ipf(K_bilin, p_clim_s4, p_img_ref)
err_vs_s4 = float(np.max(np.abs(C_bilin - C_ref)))
# Check climatology invariance
P_vis_test_ref = safe_probs(vis_test[p_cal_cols].to_numpy())
P_inv_check = bayes_fuse(P_vis_test_ref, p_clim_s4, C_bilin, p_img_ref)
inv_err = float(np.max(np.abs(P_inv_check - P_vis_test_ref)))
print(f"  IPF parity (gamma={gamma_def}): self_err={err_ipf_self:.2e} | vs S4 JSON max|dP|={err_vs_s4:.2e} | clim_inv_err={inv_err:.2e}")
assert err_ipf_self < 1e-10, f"Sinkhorn self-consistency failed: {err_ipf_self}"
assert err_vs_s4 < 1e-3, f"Kernel mismatch vs Stage 4 coupling_matrix_default: {err_vs_s4}"
assert inv_err < 1e-10, f"Climatology invariance failed: {inv_err}"

# Identify which non-test subset matches Stage 4's p_clim_R
nontest_df = sensor_df[sensor_df["spatial_split"] != "test"].copy()
train_df   = sensor_df[sensor_df["spatial_split"] == "train"].copy()
test_s_df  = sensor_df[sensor_df["spatial_split"] == "test"].copy()

cands_s4 = {
    "nontest_all_meanP": nontest_df[s_probs_cols].mean().to_numpy(dtype=np.float64),
    "train_all_meanP":   train_df[s_probs_cols].mean().to_numpy(dtype=np.float64),
    "nontest_all_ycls":  nontest_df["y_cls_int"].value_counts().reindex([0,1,2], fill_value=0).to_numpy(dtype=np.float64) / len(nontest_df),
    "train_all_ycls":    train_df["y_cls_int"].value_counts().reindex([0,1,2], fill_value=0).to_numpy(dtype=np.float64) / len(train_df),
    "train_aprsep_meanP": train_df[train_df["is_apr_sep_b"]][s_probs_cols].mean().to_numpy(dtype=np.float64),
    "nontest_aprsep_meanP": nontest_df[nontest_df["is_apr_sep_b"]][s_probs_cols].mean().to_numpy(dtype=np.float64),
}
best_s4_match = min(cands_s4.items(), key=lambda kv: float(np.max(np.abs(kv[1] / kv[1].sum() - p_clim_s4))))
print(f"  S4 p_clim_R ref      : {np.round(p_clim_s4, 6).tolist()} | closest={best_s4_match[0]} (max|d|={np.max(np.abs(best_s4_match[1]/best_s4_match[1].sum()-p_clim_s4)):.2e})")

# Auto-discover Stage 6 per-image predictions table
s6_cands = []
for f in sorted(list(S6_DIR.glob("*.parquet")) + list(S6_DIR.glob("*.csv"))):
    try:
        df_tmp = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
    except Exception:
        continue
    if len(df_tmp) < 100:
        continue
    id_c = find_col(df_tmp.columns, ["image_id", "img_id"])
    cd_c = find_col(df_tmp.columns, ["condition", "cond", "condition_name", "corruption"])
    pc_c = find_prob_cols(df_tmp.columns, ["p_cal_c", "p_m4_c", "m4_p_c", "p_vis_c", "p_c"])
    if id_c and cd_c and pc_c:
        score = (10 if "per_image" in f.name.lower() or "pred" in f.name.lower() else 0) + (5 if f.suffix == ".parquet" else 0)
        s6_cands.append((score, len(df_tmp), f, df_tmp, id_c, cd_c, pc_c))
assert s6_cands, f"Could not find Stage 6 per-image predictions table in {S6_DIR}: {[p.name for p in S6_DIR.iterdir()]}"
s6_cands.sort(key=lambda x: (-x[0], -x[1]))
_, _, s6_file, s6_df, s6_id_col, s6_cond_col, s6_p_cols = s6_cands[0]
print(f"  Stage 6 table        : {s6_file.name} | shape={s6_df.shape}")
print(f"  Stage 6 resolved cols: id={s6_id_col}, cond={s6_cond_col}, p_cols={s6_p_cols}")

s6_split_col = find_col(s6_df.columns, ["split"])
s6_y_col     = find_col(s6_df.columns, ["severity_idx", "y_gt", "y_true", "gt_idx"])
s6_seg_col   = find_col(s6_df.columns, ["seg_pred_idx", "pred_idx_seg", "pred_seg_idx"])
s6_s_col     = find_col(s6_df.columns, ["s_pred", "mu_pred"])
s6_sig_col   = find_col(s6_df.columns, ["sigma_pred", "u_thresh", "s_std"])
s6_ent_col   = find_col(s6_df.columns, ["entropy", "m4_entropy"])
s6_tier_col  = find_col(s6_df.columns, ["tier", "severity_tier", "level"])
s6_fam_col   = find_col(s6_df.columns, ["family", "corruption_family"])

if s6_split_col:
    s6_test = s6_df[s6_df[s6_split_col] == "test"].copy()
else:
    s6_test = s6_df[s6_df[s6_id_col].isin(set(vis_test["image_id"]))].copy()

# Normalize condition / tier labels
def parse_tier(cond_val: str) -> str:
    s = str(cond_val).strip().lower()
    if s == "clean" or "clean" in s:
        return "Clean"
    if s.endswith("_l1") or "_l1_" in s or "mild" in s:
        return "L1_Mild_All6"
    if s.endswith("_l2") or "_l2_" in s or "mod" in s:
        return "L2_Mod_All6"
    if s.endswith("_l3") or "_l3_" in s or "sev" in s:
        return "L3_Sev_All6"
    return "Other"

s6_test["_cond"] = s6_test[s6_cond_col].astype(str)
if s6_tier_col:
    s6_test["_tier"] = s6_test[s6_tier_col].astype(str).apply(
        lambda x: "Clean" if "clean" in x.lower() else ("L1_Mild_All6" if "l1" in x.lower() or "mild" in x.lower()
                  else ("L2_Mod_All6" if "l2" in x.lower() or "mod" in x.lower()
                  else ("L3_Sev_All6" if "l3" in x.lower() or "sev" in x.lower() else x)))
    )
else:
    s6_test["_tier"] = s6_test["_cond"].apply(parse_tier)

# Attach y_gt from Stage 3 if missing in Stage 6
if s6_y_col:
    s6_test["_y"] = s6_test[s6_y_col].astype(int)
else:
    id2y = dict(zip(vis_test["image_id"], vis_test["severity_idx"].astype(int)))
    s6_test["_y"] = s6_test[s6_id_col].map(id2y).astype(int)

# Attach seg_pred_idx (needed for B0_Hard_Smooth01)
def sev_to_idx(s_arr: np.ndarray) -> np.ndarray:
    idx = np.zeros(len(s_arr), dtype=int)
    idx[(s_arr > 0.0) & (s_arr < 10.0)] = 1
    idx[(s_arr >= 10.0) & (s_arr < 20.0)] = 2
    idx[(s_arr >= 20.0) & (s_arr < 30.0)] = 3
    idx[s_arr >= 30.0] = 4
    return idx

if s6_seg_col:
    s6_test["_seg_idx"] = s6_test[s6_seg_col].astype(int)
elif s6_s_col:
    s6_test["_seg_idx"] = sev_to_idx(s6_test[s6_s_col].to_numpy(dtype=np.float64))
else:
    raise ValueError("Stage 6 table has neither seg_pred_idx nor s_pred for B0_Hard baseline.")

# Entropy & sigma_pred columns
P_s6_all = safe_probs(s6_test[s6_p_cols].to_numpy(dtype=np.float64))
s6_test["_entropy"] = -(P_s6_all * np.log(np.clip(P_s6_all, 1e-12, 1.0))).sum(axis=1)
if s6_sig_col:
    s6_test["_sigma"] = s6_test[s6_sig_col].astype(np.float64)
else:
    s6_test["_sigma"] = s6_test["_entropy"]
    print("  [WARN] sigma_pred/u_thresh not found in Stage 6; using entropy as sigma proxy.")

_tier_map = {
    "0": "Clean",
    "1": "L1_Mild_All6",
    "2": "L2_Mod_All6",
    "3": "L3_Sev_All6",
}
s6_test["_tier"] = s6_test["_tier"].astype(str).str.strip().replace(_tier_map)
print("  Stage 6 mapped tiers :", s6_test["_tier"].value_counts().to_dict())

# Verify Clean subset parity vs Stage 3 locked test
s6_clean = s6_test[s6_test["_tier"] == "Clean"].sort_values(s6_id_col).reset_index(drop=True)
assert len(s6_clean) == 97, f"Expected 97 Clean test rows in Stage 6, got {len(s6_clean)} (tiers={s6_test['_tier'].value_counts().to_dict()})"
assert list(s6_clean[s6_id_col]) == list(vis_test["image_id"]), "Clean Stage 6 image_ids do not match Stage 3 vis_test!"
P_s6_clean = safe_probs(s6_clean[s6_p_cols].to_numpy(dtype=np.float64))
parity_dp = float(np.mean(np.abs(P_s6_clean - P_vis_test_ref)))
clean_qwk_m4 = qwk_safe(s6_clean["_y"].to_numpy(), P_s6_clean.argmax(axis=1))
clean_nll_m4 = float(nll_vec(P_s6_clean, s6_clean["_y"].to_numpy()).mean())
print(f"  Stage 6 Clean parity : n={len(s6_clean)} | mean|dP vs S3|={parity_dp:.6f} | QWK={clean_qwk_m4:.4f} | NLL={clean_nll_m4:.5f}")
print(f"  Stage 6 test tiers   : {s6_test['_tier'].value_counts().to_dict()}")
assert parity_dp < 5e-3, f"Stage 6 Clean vs Stage 3 parity failed: mean|dP|={parity_dp}"

# ==============================================================================
# [2/6] BUILD ALL 4 DENOMINATORS (STRICTLY NON-TEST) & 12-MONTH DRIFT AUDIT
# ==============================================================================
print("\n[2/6] Building 4 leak-free denominators (spatial_split != 'test') & auditing 12-month drift ...")

p_static_allyear = nontest_df[s_probs_cols].mean().to_numpy(dtype=np.float64)
p_static_allyear /= p_static_allyear.sum()

p_seasonal_aprsep = nontest_df[nontest_df["is_apr_sep_b"]][s_probs_cols].mean().to_numpy(dtype=np.float64)
p_seasonal_aprsep /= p_seasonal_aprsep.sum()

p_month_ycls = {}
p_month_aligned = {}
audit_rows = []
for m in ALL_MONTHS:
    nt_m = nontest_df[nontest_df["month_int"] == m]
    te_m = test_s_df[test_s_df["month_int"] == m]

    cnt_nt = nt_m["y_cls_int"].value_counts().reindex([0, 1, 2], fill_value=0).to_numpy(dtype=np.float64)
    p_yc = (cnt_nt + 1.0) / (cnt_nt.sum() + 3.0)
    p_al = nt_m[s_probs_cols].mean().to_numpy(dtype=np.float64)
    p_al /= p_al.sum()
    p_te = te_m[s_probs_cols].mean().to_numpy(dtype=np.float64)
    p_te /= p_te.sum()

    p_month_ycls[m] = p_yc
    p_month_aligned[m] = p_al

    audit_rows.append({
        "month": m,
        "is_apr_sep": int(m in APR_SEP),
        "n_nontest": int(len(nt_m)),
        "n_test": int(len(te_m)),
        "test_meanP_R0": round(float(p_te[0]), 6),
        "test_meanP_R1": round(float(p_te[1]), 6),
        "test_meanP_R2": round(float(p_te[2]), 6),
        "static_R2": round(float(p_static_allyear[2]), 6),
        "seasonal_R2": round(float(p_seasonal_aprsep[2]), 6),
        "monthly_ycls_R2": round(float(p_yc[2]), 6),
        "monthly_aligned_R2": round(float(p_al[2]), 6),
        "ratio_R2_Static": round(float(p_te[2] / p_static_allyear[2]), 4),
        "ratio_R2_Seasonal": round(float(p_te[2] / p_seasonal_aprsep[2]), 4),
        "ratio_R2_y_cls": round(float(p_te[2] / p_yc[2]), 4),
        "ratio_R2_Aligned": round(float(p_te[2] / p_al[2]), 4),
    })

audit_df = pd.DataFrame(audit_rows)
audit_df.to_csv(OUT_DIR / "monthly_prior_audit_12m.csv", index=False)

apr_aud = audit_df[audit_df["is_apr_sep"] == 1]
print(f"  Static_AllYear mean_p   : {np.round(p_static_allyear, 6).tolist()}")
print(f"  Seasonal_AprSep mean_p  : {np.round(p_seasonal_aprsep, 6).tolist()}")
print(f"  Apr-Sep mean |ratio_R2 - 1|:")
for label, col in [("Static_AllYear", "ratio_R2_Static"),
                   ("Seasonal_AprSep", "ratio_R2_Seasonal"),
                   ("Monthly_y_cls", "ratio_R2_y_cls"),
                   ("Monthly_Aligned_meanP", "ratio_R2_Aligned")]:
    print(f"    {label:24s}: {float(np.mean(np.abs(apr_aud[col] - 1.0))):.4f}")

C_mats = {
    "Static_AllYear": {m: sinkhorn_ipf(K_bilin, p_static_allyear, p_img_ref)[1] for m in APR_SEP},
    "Seasonal_AprSep": {m: sinkhorn_ipf(K_bilin, p_seasonal_aprsep, p_img_ref)[1] for m in APR_SEP},
    "Monthly_y_cls": {m: sinkhorn_ipf(K_bilin, p_month_ycls[m], p_img_ref)[1] for m in APR_SEP},
    "Monthly_Aligned_meanP": {m: sinkhorn_ipf(K_bilin, p_month_aligned[m], p_img_ref)[1] for m in APR_SEP},
}

weather_pools = {}
conc_probs = {}
disc_probs = {}
for m in APR_SEP:
    te_m = test_s_df[test_s_df["month_int"] == m]
    P_pool = safe_probs(te_m[s_probs_cols].to_numpy(dtype=np.float64))
    weather_pools[m] = P_pool
    P_env_pool = P_pool @ C_mats["Monthly_Aligned_meanP"][m]
    w_c = P_env_pool.T / np.maximum(P_env_pool.T.sum(axis=1, keepdims=True), 1e-300)
    conc_probs[m] = w_c
    disc_probs[m] = w_c[::-1]

# ==============================================================================
# [3/6] PART A: APR-SEP DENOMINATOR DRIFT & CONCORDANT BENCHMARK (MC=50)
# ==============================================================================
print(f"\n[3/6] PART A: Evaluating 4 denominators across Apr-Sep (MC={MC_REPS}, Locked Test n=97) ...")

cohorts = ["Clean", "L2_Mod_All6", "L3_Sev_All6"]
denoms  = ["Static_AllYear", "Seasonal_AprSep", "Monthly_y_cls", "Monthly_Aligned_meanP"]

cohort_dfs = {}
for c_name in cohorts:
    cdf = s6_test[s6_test["_tier"] == c_name].reset_index(drop=True)
    assert len(cdf) > 0, f"Cohort {c_name} is empty!"
    cohort_dfs[c_name] = cdf

partA_rows = []
for c_name in cohorts:
    cdf = cohort_dfs[c_name]
    P_vis = safe_probs(cdf[s6_p_cols].to_numpy(dtype=np.float64))
    y_gt  = cdf["_y"].to_numpy(dtype=int)
    N = len(y_gt)
    vis_pred = P_vis.argmax(axis=1)
    vis_nll = nll_vec(P_vis, y_gt)
    vis_qwk = qwk_safe(y_gt, vis_pred)
    is_c0 = (y_gt == 0)

    for m in APR_SEP:
        P_pool = weather_pools[m]
        N_m = len(P_pool)
        P_bar = P_pool.mean(axis=0)

        idx_rand = rng.integers(0, N_m, size=(MC_REPS, N))
        idx_conc = np.empty((MC_REPS, N), dtype=int)
        for cls_k in range(5):
            mask_k = (y_gt == cls_k)
            if mask_k.any():
                idx_conc[:, mask_k] = rng.choice(N_m, size=(MC_REPS, int(mask_k.sum())),
                                                 replace=True, p=conc_probs[m][cls_k])
        P_R_rand = P_pool[idx_rand]
        P_R_conc = P_pool[idx_conc]

        for d_name in denoms:
            C_m = C_mats[d_name][m]
            P_avg = bayes_fuse(P_vis, P_bar, C_m, p_img_ref)
            avg_pred = P_avg.argmax(axis=1)
            avg_dNLL = float(nll_vec(P_avg, y_gt).mean() - vis_nll.mean())
            avg_c0_hfp = float(np.mean(avg_pred[is_c0] != 0) * 100.0)
            avg_c0_flip_vis = float(np.mean(avg_pred[is_c0] != vis_pred[is_c0]) * 100.0)
            avg_all_flip = float(np.mean(avg_pred != vis_pred) * 100.0)
            avg_c0_pdis = float(np.mean(1.0 - P_avg[is_c0, 0]))

            P_rand_f = bayes_fuse(P_vis[None, :, :], P_R_rand, C_m, p_img_ref)
            rand_nll_mc = np.mean(-np.log(np.clip(
                np.take_along_axis(P_rand_f, y_gt[None, :, None], axis=2)[..., 0], 1e-12, 1.0)), axis=1)
            rand_dNLL = float(rand_nll_mc.mean() - vis_nll.mean())

            P_conc_f = bayes_fuse(P_vis[None, :, :], P_R_conc, C_m, p_img_ref)
            conc_nll_mc = np.mean(-np.log(np.clip(
                np.take_along_axis(P_conc_f, y_gt[None, :, None], axis=2)[..., 0], 1e-12, 1.0)), axis=1)
            conc_pred_mc = P_conc_f.argmax(axis=2)
            conc_qwk_mc = np.array([qwk_safe(y_gt, conc_pred_mc[r]) for r in range(MC_REPS)])

            partA_rows.append({
                "cohort": c_name,
                "month": m,
                "denominator": d_name,
                "avg_day_dNLL": avg_dNLL,
                "avg_day_C0_HFP_pct": avg_c0_hfp,
                "avg_day_C0_flip_vs_vis_pct": avg_c0_flip_vis,
                "avg_day_all_flip_pct": avg_all_flip,
                "avg_day_C0_mean_p_dis": avg_c0_pdis,
                "rand_weather_dNLL": rand_dNLL,
                "concordant_dNLL": float(conc_nll_mc.mean() - vis_nll.mean()),
                "concordant_dQWK": float(conc_qwk_mc.mean() - vis_qwk),
            })

partA_df = pd.DataFrame(partA_rows)
partA_df.to_csv(OUT_DIR / "apr_sep_denominator_comparison.csv", index=False)

partA_sum = (partA_df.groupby(["cohort", "denominator"], as_index=False)[
    ["avg_day_dNLL", "avg_day_C0_HFP_pct", "avg_day_C0_flip_vs_vis_pct",
     "avg_day_all_flip_pct", "avg_day_C0_mean_p_dis", "rand_weather_dNLL",
     "concordant_dNLL", "concordant_dQWK"]
].mean())
partA_sum.to_csv(OUT_DIR / "apr_sep_denominator_summary.csv", index=False)

print("\n  Mean Across Apr-Sep by Cohort & Denominator (Locked Test Images):")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)
print(partA_sum.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

print("\n  Peak-Season September (L3_Sev_All6):")
sep_l3 = partA_df[(partA_df["cohort"] == "L3_Sev_All6") & (partA_df["month"] == 9)][
    ["denominator", "avg_day_dNLL", "avg_day_C0_HFP_pct", "avg_day_all_flip_pct",
     "concordant_dNLL", "concordant_dQWK"]
]
print(sep_l3.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

# ==============================================================================
# [4/6] PART B: DCA NET BENEFIT, 3-TIER COST UTILITY & SCOUTING TRIAGE
# ==============================================================================
print(f"\n[4/6] PART B: DCA Net Benefit, 3-Tier Cost Sweep & Uncertainty Triage (MC={MC_REPS}) ...")

def check_dca_identity(p_pos, y_bin, lam=9.0):
    t = 1.0 / (1.0 + lam)
    N = len(y_bin)
    pi = float(y_bin.mean())
    pred = (p_pos >= t)
    tp = float(np.sum(pred & (y_bin == 1)))
    fp = float(np.sum(pred & (y_bin == 0)))
    fn = float(np.sum((~pred) & (y_bin == 1)))
    nb = (tp / N) - (fp / N) * (t / (1.0 - t))
    cost_lhs = fp + lam * fn
    cost_rhs = N * lam * (pi - nb)
    err = abs(cost_lhs - cost_rhs)
    assert err < 1e-9, f"DCA identity failed: |LHS-RHS|={err}"
    return err

aprsep_test = test_s_df[test_s_df["month_int"].isin(APR_SEP)].copy().reset_index(drop=True)
P_pool_as = safe_probs(aprsep_test[s_probs_cols].to_numpy(dtype=np.float64))
m_pool_as = aprsep_test["month_int"].to_numpy(dtype=int)

P_env_pool_aligned = np.empty((len(aprsep_test), 5), dtype=np.float64)
P_env_pool_static  = P_pool_as @ C_mats["Static_AllYear"][APR_SEP[0]]
for m in APR_SEP:
    mk = (m_pool_as == m)
    P_env_pool_aligned[mk] = P_pool_as[mk] @ C_mats["Monthly_Aligned_meanP"][m]

w_conc_as = P_env_pool_aligned.T / np.maximum(P_env_pool_aligned.T.sum(axis=1, keepdims=True), 1e-300)
w_disc_as = w_conc_as[::-1]

clean_cdf = cohort_dfs["Clean"]
id_err_dca = check_dca_identity(
    1.0 - safe_probs(clean_cdf[s6_p_cols].to_numpy())[:, 0],
    (clean_cdf["_y"].to_numpy() >= 1).astype(int),
    lam=9.0
)
print(f"  DCA/Cost exact identity check (lam=9, t*=0.10): |LHS-RHS|={id_err_dca:.2e} OK")

def build_B0_probs(seg_idx: np.ndarray, eps: float = 0.01) -> np.ndarray:
    P = np.full((len(seg_idx), 5), eps / 5.0, dtype=np.float64)
    P[np.arange(len(seg_idx)), seg_idx] += (1.0 - eps)
    return P

def to_3tier(P5: np.ndarray) -> np.ndarray:
    return np.stack([P5[..., 0], P5[..., 1], P5[..., 2:5].sum(axis=-1)], axis=-1)

def cost_matrix_3tier(lam: float) -> np.ndarray:
    return np.array([
        [0.0, 0.5 * lam, 1.0 * lam],
        [0.5, 0.0,       0.5 * lam],
        [1.0, 0.5,       0.0      ],
    ], dtype=np.float64)

def realized_cost_per_sample(P5_mc: np.ndarray, y3: np.ndarray, lam: float) -> np.ndarray:
    L = cost_matrix_3tier(lam)
    P3 = to_3tier(P5_mc)
    if P3.ndim == 2:
        a = np.argmin(P3 @ L.T, axis=1)
        return L[a, y3]
    else:
        E_loss = np.matmul(P3, L.T)
        a = np.argmin(E_loss, axis=2)
        return L[a, y3[None, :]].mean(axis=0)

t_grid = np.unique(np.round(np.concatenate([np.linspace(0.02, 0.50, 25), [0.10]]), 4))
dca_rows = []
cost_rows = []
triage_rows = []

for c_name in cohorts:
    cdf = cohort_dfs[c_name]
    img_ids = cdf[s6_id_col].to_numpy()
    y5 = cdf["_y"].to_numpy(dtype=int)
    y3 = np.minimum(y5, 2)
    N = len(y5)

    P_m4 = safe_probs(cdf[s6_p_cols].to_numpy(dtype=np.float64))
    P_b0 = build_B0_probs(cdf["_seg_idx"].to_numpy(dtype=int), eps=0.01)

    idx_conc = np.empty((MC_REPS, N), dtype=int)
    idx_disc = np.empty((MC_REPS, N), dtype=int)
    for cls_k in range(5):
        mk = (y5 == cls_k)
        if mk.any():
            cnt = int(mk.sum())
            idx_conc[:, mk] = rng.choice(len(aprsep_test), size=(MC_REPS, cnt), replace=True, p=w_conc_as[cls_k])
            idx_disc[:, mk] = rng.choice(len(aprsep_test), size=(MC_REPS, cnt), replace=True, p=w_disc_as[cls_k])

    def fuse_from_env(P_vis, P_env_sel):
        lr = np.clip(P_env_sel, 1e-15, 1.0) / np.clip(p_img_ref[None, None, :], 1e-15, 1.0)
        Pf = np.clip(P_vis[None, :, :], 1e-15, 1.0) * lr
        return Pf / Pf.sum(axis=-1, keepdims=True)

    P_w_stat_conc = fuse_from_env(P_m4, P_env_pool_static[idx_conc])
    P_w_mon_conc  = fuse_from_env(P_m4, P_env_pool_aligned[idx_conc])
    P_w_mon_disc  = fuse_from_env(P_m4, P_env_pool_aligned[idx_disc])

    for t_name, t_idx in [("T1_AnyDisease_C1plus", 1), ("T2_ModPlus_C2plus", 2)]:
        yb = (y5 >= t_idx).astype(int)
        pi = float(yb.mean())
        p_sets = {
            "B0_Hard": P_b0[:, t_idx:].sum(axis=1),
            "M4_Calibrated": P_m4[:, t_idx:].sum(axis=1),
            "M4_W_Static_Conc": P_w_stat_conc[:, :, t_idx:].sum(axis=2).mean(axis=0),
            "M4_W_MonthlyAligned_Conc": P_w_mon_conc[:, :, t_idx:].sum(axis=2).mean(axis=0),
        }
        for t in t_grid:
            odds = t / (1.0 - t)
            row = {"cohort": c_name, "target": t_name, "threshold": float(t),
                   "prevalence": pi, "NB_TreatNone": 0.0,
                   "NB_TreatAll": pi - (1.0 - pi) * odds}
            for m_label, p_pos in p_sets.items():
                pred_pos = (p_pos >= t)
                tp = float(np.sum(pred_pos & (yb == 1)))
                fp = float(np.sum(pred_pos & (yb == 0)))
                row[f"NB_{m_label}"] = (tp / N) - (fp / N) * odds
            dca_rows.append(row)

    for lam in LAMBDAS:
        c_b0 = realized_cost_per_sample(P_b0, y3, lam)
        c_m4 = realized_cost_per_sample(P_m4, y3, lam)
        c_ws = realized_cost_per_sample(P_w_stat_conc, y3, lam)
        c_wm = realized_cost_per_sample(P_w_mon_conc, y3, lam)
        c_wd = realized_cost_per_sample(P_w_mon_disc, y3, lam)

        g_df = pd.DataFrame({"image_id": img_ids, "b0": c_b0, "m4": c_m4, "ws": c_ws, "wm": c_wm, "wd": c_wd})
        g_img = g_df.groupby("image_id", as_index=False).mean()

        dm_b0_mean, dm_b0_lo, dm_b0_hi = paired_boot_ci(g_img["m4"] * 100, g_img["b0"] * 100)
        dw_m4_mean, dw_m4_lo, dw_m4_hi = paired_boot_ci(g_img["wm"] * 100, g_img["m4"] * 100)
        dw_ws_mean, dw_ws_lo, dw_ws_hi = paired_boot_ci(g_img["wm"] * 100, g_img["ws"] * 100)

        cost_rows.append({
            "cohort": c_name,
            "lambda_FN_FP": int(lam),
            "n_unique_images": int(len(g_img)),
            "cost100_B0_Hard": round(float(g_img["b0"].mean() * 100), 2),
            "cost100_M4_Calibrated": round(float(g_img["m4"].mean() * 100), 2),
            "cost100_M4_W_Static_Conc": round(float(g_img["ws"].mean() * 100), 2),
            "cost100_M4_W_MonthlyAligned_Conc": round(float(g_img["wm"].mean() * 100), 2),
            "cost100_M4_W_Discordant": round(float(g_img["wd"].mean() * 100), 2),
            "dCost100_M4_minus_B0": round(dm_b0_mean, 2),
            "dCost100_M4_B0_CI95": f"[{dm_b0_lo:.2f}, {dm_b0_hi:.2f}]",
            "dCost100_WMon_minus_M4": round(dw_m4_mean, 2),
            "dCost100_WMon_M4_CI95": f"[{dw_m4_lo:.2f}, {dw_m4_hi:.2f}]",
            "dCost100_WMon_minus_WStat": round(dw_ws_mean, 2),
            "dCost100_WMon_WStat_CI95": f"[{dw_ws_lo:.2f}, {dw_ws_hi:.2f}]",
        })

    lam_tr = 10.0
    c_auto = realized_cost_per_sample(P_m4, y3, lam_tr)
    err_mask = (c_auto > 0.0).astype(float)
    total_err_cost = float(c_auto.sum())

    for score_name, u_col in [("entropy", "_entropy"), ("sigma_pred", "_sigma")]:
        u_vals = cdf[u_col].to_numpy(dtype=np.float64)
        order = np.argsort(-u_vals, kind="mergesort")
        for d_frac in DEFER_FRACS:
            k_def = int(round(d_frac * N))
            deferred = np.zeros(N, dtype=bool)
            if k_def > 0:
                deferred[order[:k_def]] = True
            retained_cost_sum = float(c_auto[~deferred].sum())
            auto_cost100_ret = (float(c_auto[~deferred].mean() * 100.0) if (~deferred).any() else 0.0)
            capture_cost_pct = (100.0 * float(c_auto[deferred].sum()) / total_err_cost) if total_err_cost > 0 else 100.0
            capture_err_pct  = (100.0 * float(err_mask[deferred].sum()) / float(err_mask.sum())) if err_mask.sum() > 0 else 100.0
            rec = {
                "cohort": c_name,
                "lambda_FN_FP": int(lam_tr),
                "uncertainty_proxy": score_name,
                "defer_pct": int(round(d_frac * 100)),
                "n_deferred": k_def,
                "auto_cost100_retained": round(auto_cost100_ret, 2),
                "capture_cost_pct": round(capture_cost_pct, 1),
                "capture_err_pct": round(capture_err_pct, 1),
            }
            for cs in SCOUT_COSTS:
                tot100 = 100.0 * (retained_cost_sum + k_def * cs) / N
                rec[f"total_cost100_c{int(round(cs*100)):02d}"] = round(tot100, 2)
            triage_rows.append(rec)

dca_df = pd.DataFrame(dca_rows)
cost_df = pd.DataFrame(cost_rows)
triage_df = pd.DataFrame(triage_rows)

dca_df.to_csv(OUT_DIR / "dca_net_benefit_curves.csv", index=False)
cost_df.to_csv(OUT_DIR / "cost_utility_3tier_sweep.csv", index=False)
triage_df.to_csv(OUT_DIR / "scouting_triage_curves.csv", index=False)

# ==============================================================================
# [5/6] PRINT HEADLINE TABLES
# ==============================================================================
print("\n[5/6] EXP-08 HEADLINE RESULTS (ILLUSTRATIVE COST SCENARIOS; LOCKED TEST n=97)")
for c_name in cohorts:
    print(f"\n  [{c_name}] 3-Tier Operational Expected Cost per 100 Leaves (lower = better):")
    sub = cost_df[cost_df["cohort"] == c_name][[
        "lambda_FN_FP", "cost100_B0_Hard", "cost100_M4_Calibrated",
        "cost100_M4_W_Static_Conc", "cost100_M4_W_MonthlyAligned_Conc",
        "cost100_M4_W_Discordant", "dCost100_M4_minus_B0", "dCost100_M4_B0_CI95",
        "dCost100_WMon_minus_M4", "dCost100_WMon_M4_CI95"
    ]]
    print(sub.to_string(index=False))

print("\n  Scouting Triage Summary at lambda=10 (defer=0% vs 20%, entropy vs sigma_pred):")
tr_sub = triage_df[triage_df["defer_pct"].isin([0, 10, 20, 30])][[
    "cohort", "uncertainty_proxy", "defer_pct", "auto_cost100_retained",
    "capture_cost_pct", "total_cost100_c25", "total_cost100_c50"
]]
print(tr_sub.to_string(index=False))

# ==============================================================================
# [6/6] GENERATE 3 PUBLICATION FIGURES & STAGE 8 SUMMARY JSON
# ==============================================================================
print("\n[6/6] Generating 3 publication figures & sealing stage8_summary.json ...")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
ax.plot(audit_df["month"], audit_df["test_meanP_R2"], "ko-", lw=2, label="Test True Mean P(R2)")
ax.plot(audit_df["month"], audit_df["static_R2"], "--", lw=1.6, label="Static_AllYear")
ax.plot(audit_df["month"], audit_df["seasonal_R2"], "-.", lw=1.6, label="Seasonal_AprSep")
ax.plot(audit_df["month"], audit_df["monthly_ycls_R2"], "s:", lw=1.5, label="Monthly_y_cls")
ax.plot(audit_df["month"], audit_df["monthly_aligned_R2"], "^-", lw=1.8, label="Monthly_Aligned_meanP")
ax.axvspan(4, 9, color="green", alpha=0.07, label="Apr-Sep Season")
ax.set_title("12-Month High-Risk Prior P(R2) Drift")
ax.set_xlabel("Month"); ax.set_ylabel("P(R2 = High)"); ax.set_xticks(ALL_MONTHS); ax.grid(alpha=0.3); ax.legend(fontsize=7)

for ax_idx, (c_name, title_sfx) in enumerate([("Clean", "Clean"), ("L3_Sev_All6", "L3 Severe (All 6)")]):
    ax = axes[ax_idx + 1]
    sub = partA_df[partA_df["cohort"] == c_name]
    for d_name, ls, mk in [("Static_AllYear", "--", "o"), ("Seasonal_AprSep", "-.", "s"),
                           ("Monthly_y_cls", ":", "D"), ("Monthly_Aligned_meanP", "-", "^")]:
        sd = sub[sub["denominator"] == d_name].sort_values("month")
        ax.plot(sd["month"], sd["avg_day_dNLL"], linestyle=ls, marker=mk, lw=1.8, label=d_name)
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_title(f"Avg-Day dNLL vs Visual Only ({title_sfx})")
    ax.set_xlabel("Month (Apr-Sep)"); ax.set_ylabel("dNLL (lower = better)")
    ax.set_xticks(APR_SEP); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_monthly_denominator_drift.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True)
for r_idx, (t_name, t_lbl) in enumerate([("T1_AnyDisease_C1plus", "T1: Any Disease (C>=C1)"),
                                         ("T2_ModPlus_C2plus", "T2: Moderate+ (C>=C2)")]):
    for c_idx, c_name in enumerate(["Clean", "L3_Sev_All6"]):
        ax = axes[r_idx, c_idx]
        sd = dca_df[(dca_df["cohort"] == c_name) & (dca_df["target"] == t_name)].sort_values("threshold")
        th = sd["threshold"]
        ax.plot(th, sd["NB_TreatNone"], "k:", lw=1.2, label="Treat None")
        ax.plot(th, sd["NB_TreatAll"], "gray", linestyle="--", lw=1.3, label="Treat All")
        ax.plot(th, sd["NB_B0_Hard"], lw=1.6, label="B0_Hard")
        ax.plot(th, sd["NB_M4_Calibrated"], lw=1.9, label="M4_Calibrated")
        ax.plot(th, sd["NB_M4_W_Static_Conc"], linestyle="-.", lw=1.5, label="M4+W Static")
        ax.plot(th, sd["NB_M4_W_MonthlyAligned_Conc"], lw=2.0, label="M4+W MonthlyAligned")
        ax.set_ylim(-0.08, max(0.05, float(sd["prevalence"].iloc[0]) + 0.05))
        ax.set_title(f"{t_lbl} | {c_name}")
        ax.set_ylabel("Net Benefit")
        if r_idx == 1:
            ax.set_xlabel("Threshold Probability t* = 1 / (1 + lambda)")
        ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_dca_net_benefit_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
sc = cost_df[cost_df["cohort"] == "L2_Mod_All6"]
for col, lbl, ls in [("cost100_B0_Hard", "B0_Hard", ":"),
                     ("cost100_M4_Calibrated", "M4_Calibrated", "-"),
                     ("cost100_M4_W_Static_Conc", "M4+W Static", "-."),
                     ("cost100_M4_W_MonthlyAligned_Conc", "M4+W MonthlyAligned", "--"),
                     ("cost100_M4_W_Discordant", "M4+W Discordant", ":")]:
    ax.plot(sc["lambda_FN_FP"], sc[col], linestyle=ls, marker="o", ms=4, lw=1.7, label=lbl)
ax.set_title("3-Tier Cost/100 Leaves (L2_Mod_All6)")
ax.set_xlabel("Illustrative lambda = C_FN / C_FP"); ax.set_ylabel("Expected Cost / 100 Leaves")
ax.grid(alpha=0.3); ax.legend(fontsize=7)

for ax_idx, c_name in enumerate(["L2_Mod_All6", "L3_Sev_All6"]):
    ax = axes[ax_idx + 1]
    st = triage_df[triage_df["cohort"] == c_name]
    for proxy, ls in [("entropy", "-"), ("sigma_pred", "--")]:
        sp = st[st["uncertainty_proxy"] == proxy].sort_values("defer_pct")
        ax.plot(sp["defer_pct"], sp["total_cost100_c25"], linestyle=ls, marker="o", ms=4, label=f"{proxy} (c_scout=0.25)")
        ax.plot(sp["defer_pct"], sp["total_cost100_c50"], linestyle=ls, marker="s", ms=4, label=f"{proxy} (c_scout=0.50)")
    ax.set_title(f"Scouting Triage Total Cost (lambda=10, {c_name})")
    ax.set_xlabel("Deferred to Agronomist (%)"); ax.set_ylabel("Total Cost / 100 Leaves")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_cost_sweep_and_triage.png", dpi=200, bbox_inches="tight")
plt.close(fig)

summary_json = {
    "stage": "EXP-08_monthly_fusion_utility",
    "image_version": ACTIVE_VER,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "elapsed_sec": round(time.time() - t0, 2),
    "seed": SEED,
    "mc_reps": MC_REPS,
    "n_boot": N_BOOT,
    "illustrative_cost_note": "Cost ratios lambda in {1,2,3,5,10,15,20} and c_scout in {0.25,0.50} are illustrative sensitivity parameters (not empirical farm fungicide prices). Images and weather windows remain unlinked cohorts.",
    "upstream_hashes": hashes,
    "sensor_parquet_sha256": sensor_sha,
    "s4_p_clim_R_closest_match": best_s4_match[0],
    "s6_source_file": s6_file.name,
    "parity_checks": {
        "ipf_self_err": err_ipf_self,
        "ipf_vs_s4_json_max_abs_err": err_vs_s4,
        "climatology_invariance_max_abs_err": inv_err,
        "s6_clean_vs_s3_mean_abs_dP": parity_dp,
        "dca_identity_err_lam9": id_err_dca,
    },
    "apr_sep_mean_abs_ratio_R2_minus_1": {
        label: round(float(np.mean(np.abs(apr_aud[col] - 1.0))), 6)
        for label, col in [
            ("Static_AllYear", "ratio_R2_Static"),
            ("Seasonal_AprSep", "ratio_R2_Seasonal"),
            ("Monthly_y_cls", "ratio_R2_y_cls"),
            ("Monthly_Aligned_meanP", "ratio_R2_Aligned"),
        ]
    },
    "p_img_train_prior": [round(float(x), 6) for x in p_img_ref],
    "p_static_allyear_meanP": [round(float(x), 6) for x in p_static_allyear],
    "p_seasonal_aprsep_meanP": [round(float(x), 6) for x in p_seasonal_aprsep],
    "artifacts": sorted([p.name for p in OUT_DIR.iterdir()]),
}
with open(OUT_DIR / "stage8_summary.json", "w") as f:
    json.dump(summary_json, f, indent=2)

print("\n" + "=" * 88)
print(f"EXP-08 COMPLETE in {time.time() - t0:.1f}s | SEALED {OUT_DIR}")
print(f"Saved {len(summary_json['artifacts'])} artifacts: {summary_json['artifacts']}")
print("Read-only dirs (frozen_sensor/, data_registry/, 01..07) were NOT modified.")
print("=" * 88)


# # **`Pre-Flight Check`**

# In[ ]:

from pathlib import Path
import json, importlib.util
import pandas as pd
import torch

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
V4 = ROOT / "runs/images_v4"

# 1) Stage 7 combined + single-model parquet schema
s7p = pd.read_parquet(V4 / "07_backbone_ablation/visual_preds_raw_all.parquet")
print("[visual_preds_raw_all]", s7p.shape, list(s7p.columns))
obj_cols = [c for c in s7p.columns if s7p[c].dtype == "object" and c not in {"image_id"}]
if obj_cols:
    print("  unique combos:", s7p[obj_cols].drop_duplicates().head(20).to_dict("records"))

one_p = pd.read_parquet(V4 / "07_backbone_ablation/models/mobilenetv3_large_100_SegOnly_s42/preds_4xtta.parquet")
print("\n[single preds_4xtta]", one_p.shape, list(one_p.columns))

# 2) Stage 2, 3, 6 parquet schemas
s2p = pd.read_parquet(V4 / "02_visual_models/visual_preds_raw.parquet")
print("\n[s2 visual_preds_raw]", s2p.shape, list(s2p.columns))

s3p = pd.read_parquet(V4 / "03_calibration/visual_probs_calibrated.parquet")
print("[s3 visual_probs_calibrated]", s3p.shape, list(s3p.columns))

s6p = pd.read_parquet(V4 / "06_robustness_stress/stress_per_image_preds.parquet")
print("[s6 stress_per_image_preds]", s6p.shape, list(s6p.columns))

# 3) Key JSON configs (Stage 2 winner, Stage 3 calibration, Stage 4 fusion)
print("\n[winner_info.json]", json.loads((V4 / "02_visual_models/winner_info.json").read_text()))
cal = json.loads((V4 / "03_calibration/calibration_params.json").read_text())
print("\n[calibration_params.json]", {k: cal[k] for k in ["stage2_winner_arch", "winner_calibrator", "cond_family", "cond_dist", "hurdle_kind", "hurdle_params", "cond_theta_raw", "conformal_alpha", "conformal_q_hat", "conformal_coverage", "p_img_train_prior"]})
fus = json.loads((V4 / "04_fusion/fusion_summary.json").read_text())
print("\n[fusion_summary.json]", {k: fus[k] for k in ["sensor_posterior_cols", "p_clim_R", "p_img_train_prior", "default_gamma", "coupling_matrix_default", "p99_flip_all_pct"]})

# 4) Runtime readiness
print("\n[runtime] cuda=", torch.cuda.is_available(),
      "| onnx=", importlib.util.find_spec("onnx") is not None,
      "| onnxruntime=", importlib.util.find_spec("onnxruntime") is not None,
      "| gradio=", importlib.util.find_spec("gradio") is not None)


# # **`Cell 10 | EXP-09b/09c: MBV3/ConvNeXt M4 Calibration, Header Lock & Triage Audit (CPU)`**

# In[ ]:

### CELL 10 | EXP-09b/09c: MBV3/CONVNEXT M4 CALIBRATION, HEADER LOCK & TRIAGE AUDIT (CPU)
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold

warnings.filterwarnings("ignore")
t0_all = time.time()

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
V4 = ROOT / "runs/images_v4"
OUT = V4 / "09c_polish_audit"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# [1/6] Cross-stage Contract & dataset_sha256 Verification
# ---------------------------------------------------------------------------
print("[1/6] Verifying contracts & schemas across runs/images_v4/ ...")
winner_info = json.loads((V4 / "02_visual_models/winner_info.json").read_text())
cal_params = json.loads((V4 / "03_calibration/calibration_params.json").read_text())
fusion_sum = json.loads((V4 / "04_fusion/fusion_summary.json").read_text())
expected_sha = winner_info["dataset_sha256"]

def find_sha(obj):
    if isinstance(obj, dict):
        if "dataset_sha256" in obj and isinstance(obj["dataset_sha256"], str):
            return obj["dataset_sha256"]
        for v in obj.values():
            r = find_sha(v)
            if r is not None:
                return r
    return None

sha_report = {}
for sub in [
    "01_manifest", "02_visual_models", "03_calibration", "04_fusion",
    "05_final_audit", "06_robustness_stress", "07_backbone_ablation",
    "08_monthly_fusion_utility",
]:
    d = V4 / sub
    found = None
    if d.exists():
        for p in sorted(d.glob("*.json")):
            try:
                r = find_sha(json.loads(p.read_text()))
                if r is not None:
                    found = (p.name, r)
                    break
            except Exception:
                pass
    if found is None:
        sha_report[sub] = "NO_JSON_SHA"
    elif found[1] == expected_sha:
        sha_report[sub] = f"OK ({found[0]})"
    else:
        raise ValueError(f"SHA mismatch in {sub}/{found[0]}: {found[1]} != {expected_sha}")

for k, v in sha_report.items():
    print(f"  {k:28s}: {v}")
print(f"  Expected SHA256             : {expected_sha[:16]}...")
print(f"  fusion_summary p99_flip_all : {fusion_sum.get('p99_flip_all_pct')}% (dynamic read)")

s2 = pd.read_parquet(V4 / "02_visual_models/visual_preds_raw.parquet")
s3 = pd.read_parquet(V4 / "03_calibration/visual_probs_calibrated.parquet")
s6 = pd.read_parquet(V4 / "06_robustness_stress/stress_per_image_preds.parquet")
s7 = pd.read_parquet(V4 / "07_backbone_ablation/visual_preds_raw_all.parquet")

# Exact severity cuts verified directly against s3 ground truth
CANDIDATE_CUTS = [
    [0.0, 5.0, 25.0, 50.0],
    [0.0, 5.0, 20.0, 45.0],
    [0.0, 1.0, 5.0, 25.0],
    [0.0, 1.0, 10.0, 25.0],
    [0.0, 5.0, 15.0, 35.0],
    [0.0, 5.0, 25.0, 45.0],
    [0.0, 10.0, 25.0, 50.0],
]
B_CUTS = None
for cand in CANDIDATE_CUTS:
    if np.all(np.digitize(s3["s_gt"].to_numpy(float), cand, right=True) == s3["severity_idx"].to_numpy(int)):
        B_CUTS = cand
        break
if B_CUTS is None:
    B_CUTS = [0.0] + [
        0.5 * (float(s3.loc[s3["severity_idx"] == k, "s_gt"].max()) +
               float(s3.loc[s3["severity_idx"] == k + 1, "s_gt"].min()))
        for k in [1, 2, 3]
    ]
    assert np.all(np.digitize(s3["s_gt"].to_numpy(float), B_CUTS, right=True) == s3["severity_idx"].to_numpy(int))
print(f"  Verified severity cuts      : {B_CUTS} (right=True; matches all {len(s3)} s3 rows)")

seg_mismatch = int((np.digitize(s3["s_pred"].to_numpy(float), B_CUTS, right=True) != s3["seg_pred_idx"].to_numpy(int)).sum())
print(f"  s3 seg_pred_idx vs cuts diff: {seg_mismatch} rows")

# ---------------------------------------------------------------------------
# [2/6] Auto-Verify Exact EXP-03 M4 Formula Parity Against s3
# ---------------------------------------------------------------------------
print("\n[2/6] Auto-verifying exact EXP-03 M4 formula against calibration_params.json & s3 ...")
def softplus(x):
    return np.logaddexp(0.0, x)

w_r34 = float(cal_params["hurdle_params"]["w"])
b_r34 = float(cal_params["hurdle_params"]["b"])
th0_r34, th1_r34 = [float(x) for x in cal_params["cond_theta_raw"]]
qhat_r34 = float(cal_params["conformal_q_hat"])

s3_eval = s3[s3["split"].isin(["test", "train"])].copy()
maxp_chk = s3_eval["lesion_max_prob_in_leaf"].to_numpy(float)
pdis_ref = s3_eval["p_dis_pred"].to_numpy(float)

best_eps, best_eps_err = None, np.inf
for eps in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9]:
    p_hat = expit(w_r34 * logit(np.clip(maxp_chk, eps, 1.0 - eps)) + b_r34)
    err = float(np.max(np.abs(p_hat - pdis_ref)))
    if err < best_eps_err:
        best_eps, best_eps_err = eps, err
print(f"  Hurdle logit_maxp best eps  : {best_eps:.0e} | max|d p_dis| = {best_eps_err:.2e}")

u_chk = s3_eval["u_thresh"].to_numpy(float)
sig_ref = s3_eval["sigma_pred"].to_numpy(float)
mu_err = float(np.max(np.abs(s3_eval["mu_pred"].to_numpy(float) - s3_eval["s_pred"].to_numpy(float))))
print(f"  mu_pred vs s_pred max|diff| : {mu_err:.2e}")

SIGMA_SPECS = {
    "exp(t0+t1*u)": lambda t0, t1, u: np.exp(t0 + t1 * u),
    "exp(t0+t1*log1p(u))": lambda t0, t1, u: np.exp(t0 + t1 * np.log1p(np.maximum(u, 0.0))),
    "exp(t0)+exp(t1)*u": lambda t0, t1, u: np.exp(t0) + np.exp(t1) * u,
    "exp(t0)+exp(t1)*log1p(u)": lambda t0, t1, u: np.exp(t0) + np.exp(t1) * np.log1p(np.maximum(u, 0.0)),
    "softplus(t0)+softplus(t1)*u": lambda t0, t1, u: softplus(t0) + softplus(t1) * u,
    "softplus(t0)+exp(t1)*u": lambda t0, t1, u: softplus(t0) + np.exp(t1) * u,
    "exp(t0)+softplus(t1)*u": lambda t0, t1, u: np.exp(t0) + softplus(t1) * u,
    "softplus(t0+t1*u)": lambda t0, t1, u: softplus(t0 + t1 * u),
    "softplus(t0+t1*log1p(u))": lambda t0, t1, u: softplus(t0 + t1 * np.log1p(np.maximum(u, 0.0))),
    "sqrt(exp(t0)+exp(t1)*u^2)": lambda t0, t1, u: np.sqrt(np.exp(t0) + np.exp(t1) * (u ** 2)),
    "0.05+exp(t0)+exp(t1)*u": lambda t0, t1, u: 0.05 + np.exp(t0) + np.exp(t1) * u,
    "0.10+exp(t0)+exp(t1)*u": lambda t0, t1, u: 0.10 + np.exp(t0) + np.exp(t1) * u,
    "0.25+exp(t0)+exp(t1)*u": lambda t0, t1, u: 0.25 + np.exp(t0) + np.exp(t1) * u,
    "0.05+softplus(t0)+softplus(t1)*u": lambda t0, t1, u: 0.05 + softplus(t0) + softplus(t1) * u,
    "0.10+softplus(t0)+softplus(t1)*u": lambda t0, t1, u: 0.10 + softplus(t0) + softplus(t1) * u,
    "0.25+softplus(t0)+softplus(t1)*u": lambda t0, t1, u: 0.25 + softplus(t0) + softplus(t1) * u,
    "0.05+exp(t0)+softplus(t1)*u": lambda t0, t1, u: 0.05 + np.exp(t0) + softplus(t1) * u,
    "0.10+exp(t0)+softplus(t1)*u": lambda t0, t1, u: 0.10 + np.exp(t0) + softplus(t1) * u,
    "0.05+softplus(t0)+exp(t1)*u": lambda t0, t1, u: 0.05 + softplus(t0) + np.exp(t1) * u,
    "0.10+softplus(t0)+exp(t1)*u": lambda t0, t1, u: 0.10 + softplus(t0) + np.exp(t1) * u,
    "clip(0.10,exp(t0)+exp(t1)*u)": lambda t0, t1, u: np.clip(np.exp(t0) + np.exp(t1) * u, 0.10, None),
    "clip(0.25,exp(t0)+exp(t1)*u)": lambda t0, t1, u: np.clip(np.exp(t0) + np.exp(t1) * u, 0.25, None),
    "clip(0.05,exp(t0)+exp(t1)*u)": lambda t0, t1, u: np.clip(np.exp(t0) + np.exp(t1) * u, 0.05, None),
}
sig_scores = []
for name, fn in SIGMA_SPECS.items():
    err = float(np.max(np.abs(fn(th0_r34, th1_r34, u_chk) - sig_ref)))
    sig_scores.append((err, name))
sig_scores.sort()
best_sig_err, best_sig_name = sig_scores[0]
print(f"  sigma_pred best match       : {best_sig_name} | max|d sigma| = {best_sig_err:.2e}")
if best_sig_err > 1e-4:
    # Linear probe so we can read exact EXP-03 formula immediately
    slp, icp = np.polyfit(u_chk, sig_ref, 1)
    r2 = 1.0 - np.sum((sig_ref - (icp + slp * u_chk)) ** 2) / np.sum((sig_ref - sig_ref.mean()) ** 2)
    print(f"    [DIAG] polyfit(u, sigma): intercept={icp:.6f}, slope={slp:.6f}, R2={r2:.6f}")
    print(f"    [DIAG] theta_raw=({th0_r34:.6f}, {th1_r34:.6f}) | exp=({np.exp(th0_r34):.6f}, {np.exp(th1_r34):.6f}) | softplus=({softplus(th0_r34):.6f}, {softplus(th1_r34):.6f})")
    print(f"    [DIAG] top3 specs: {[(n, f'{e:.2e}') for e, n in sig_scores[:3]]}")
    # Safe fallback matching exact empirical intercept/slope form if needed
    best_sig_fn = lambda t0, t1, u: np.maximum(0.05, np.exp(t0) + np.exp(t1) * u)
    sig_fit_fallback_note = "FALLBACK_EXP_LINEAR"
else:
    best_sig_fn = SIGMA_SPECS[best_sig_name]
    sig_fit_fallback_note = "EXACT_PARITY_VERIFIED"

# Verify Student-t (df=4) binning convention against s3['p_cal_c0..c4']
PCOLS = [f"p_cal_c{k}" for k in range(5)]
p_ref = s3_eval[PCOLS].to_numpy(float)
mu_chk = s3_eval["mu_pred"].to_numpy(float)
NU_T = 4.0

def probs_from_t(mu, sigma, p_dis, mode, b_cuts=B_CUTS, df=NU_T):
    b1, b2, b3 = b_cuts[1], b_cuts[2], b_cuts[3]
    F0 = student_t.cdf((0.0 - mu) / sigma, df=df)
    F1 = student_t.cdf((b1 - mu) / sigma, df=df)
    F2 = student_t.cdf((b2 - mu) / sigma, df=df)
    F3 = student_t.cdf((b3 - mu) / sigma, df=df)
    if mode == "cond_norm_pos":
        denom = np.clip(1.0 - F0, 1e-12, None)
        q1 = np.clip(F1 - F0, 0.0, None) / denom
        q2 = np.clip(F2 - F1, 0.0, None) / denom
        q3 = np.clip(F3 - F2, 0.0, None) / denom
        q4 = np.clip(1.0 - F3, 0.0, None) / denom
        p0 = 1.0 - p_dis
        P = np.stack([p0, p_dis * q1, p_dis * q2, p_dis * q3, p_dis * q4], axis=1)
    elif mode == "fold_neg_to_c0":
        p0 = (1.0 - p_dis) + p_dis * np.clip(F0, 0.0, 1.0)
        p1 = p_dis * np.clip(F1 - F0, 0.0, None)
        p2 = p_dis * np.clip(F2 - F1, 0.0, None)
        p3 = p_dis * np.clip(F3 - F2, 0.0, None)
        p4 = p_dis * np.clip(1.0 - F3, 0.0, None)
        P = np.stack([p0, p1, p2, p3, p4], axis=1)
    elif mode == "fold_neg_to_c1":
        p0 = 1.0 - p_dis
        p1 = p_dis * np.clip(F1, 0.0, None)
        p2 = p_dis * np.clip(F2 - F1, 0.0, None)
        p3 = p_dis * np.clip(F3 - F2, 0.0, None)
        p4 = p_dis * np.clip(1.0 - F3, 0.0, None)
        P = np.stack([p0, p1, p2, p3, p4], axis=1)
    else:
        raise ValueError(mode)
    return P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)

bin_scores = []
for mode in ["cond_norm_pos", "fold_neg_to_c0", "fold_neg_to_c1"]:
    P_hat = probs_from_t(mu_chk, sig_ref, pdis_ref, mode)
    bin_scores.append((float(np.max(np.abs(P_hat - p_ref))), mode))
bin_scores.sort()
best_bin_err, best_bin_mode = bin_scores[0]
print(f"  Student-t bin mode match    : {best_bin_mode} | max|d P| = {best_bin_err:.2e}")

# Verify conformal interval rule vs s3['interval_lo90', 'interval_hi90']
lo_raw = np.clip(mu_chk - qhat_r34 * sig_ref, 0.0, 100.0)
hi_raw = np.clip(mu_chk + qhat_r34 * sig_ref, 0.0, 100.0)
lo_err = float(np.max(np.abs(lo_raw - s3_eval["interval_lo90"].to_numpy(float))))
hi_err = float(np.max(np.abs(hi_raw - s3_eval["interval_hi90"].to_numpy(float))))
print(f"  Conformal interval max|diff|: lo={lo_err:.2e}, hi={hi_err:.2e}")

# Check metric formula parity against EXP-03 Locked Test n=97
def calc_metrics(y, P, s_gt=None, s_pred=None, nb_mask=None, sig=None, lo90=None, hi90=None, seg_pred=None):
    y = np.asarray(y, int)
    P = np.asarray(P, float)
    P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
    n, K = P.shape
    pred = P.argmax(axis=1)
    nll = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0))))
    Y = np.eye(K)[y]
    brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = np.cumsum(Y, axis=1)[:, :-1]
    rps = float(np.mean(np.sum((cdf_p - cdf_y) ** 2, axis=1) / (K - 1)))
    conf = P.max(axis=1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(float(corr[m].mean()) - float(conf[m].mean()))
    order = np.argsort(1.0 - conf)
    errs = (pred != y).astype(float)[order]
    aurc = float(np.mean(np.cumsum(errs) / np.arange(1, n + 1)))
    qwk_m4 = float(cohen_kappa_score(y, pred, weights="quadratic"))
    f1_m4 = float(f1_score(y, pred, average="macro", zero_division=0))
    out = dict(n=n, QWK_m4=qwk_m4, macro_F1_m4=f1_m4, NLL=nll, Brier=brier, RPS=rps, ECE_10=float(ece), AURC=aurc)
    if seg_pred is not None:
        seg_pred = np.asarray(seg_pred, int)
        out["QWK_seg"] = float(cohen_kappa_score(y, seg_pred, weights="quadratic"))
        out["macro_F1_seg"] = float(f1_score(y, seg_pred, average="macro", zero_division=0))
    if nb_mask is not None and np.any(nb_mask):
        m = np.asarray(nb_mask, bool)
        out["NB_NLL"] = float(-np.mean(np.log(np.clip(P[m, y[m]], 1e-12, 1.0))))
    else:
        out["NB_NLL"] = np.nan
    h_m = (y == 0)
    out["HFP_m4_pct"] = float(100.0 * np.mean(pred[h_m] > 0)) if h_m.any() else np.nan
    if seg_pred is not None and h_m.any():
        out["HFP_seg_pct"] = float(100.0 * np.mean(np.asarray(seg_pred)[h_m] > 0))
    else:
        out["HFP_seg_pct"] = np.nan
    if s_gt is not None and s_pred is not None:
        s_gt = np.asarray(s_gt, float); s_pred = np.asarray(s_pred, float)
        out["Sev_MAE_pp"] = float(np.mean(np.abs(s_gt - s_pred)))
        dm = (y > 0)
        out["Sev_MAE_Dis_pp"] = float(np.mean(np.abs(s_gt[dm] - s_pred[dm]))) if dm.any() else np.nan
    if lo90 is not None and hi90 is not None and s_gt is not None:
        lo90 = np.asarray(lo90, float); hi90 = np.asarray(hi90, float); s_gt = np.asarray(s_gt, float)
        cov = (s_gt >= lo90) & (s_gt <= hi90)
        wid = hi90 - lo90
        dm = (y > 0)
        out["Conf90_Cov_Dis"] = float(cov[dm].mean()) if dm.any() else np.nan
        out["Conf90_Width_Dis_pp"] = float(wid[dm].mean()) if dm.any() else np.nan
        out["Conf90_Cov_All"] = float(cov.mean())
        out["Conf90_Width_All_pp"] = float(wid.mean())
    return out

s3_te = s3[s3["split"] == "test"].copy()
r34_chk = calc_metrics(
    s3_te["severity_idx"], s3_te[PCOLS].to_numpy(float),
    s_gt=s3_te["s_gt"], s_pred=s3_te["s_pred"], nb_mask=s3_te["near_boundary"],
    lo90=s3_te["interval_lo90"], hi90=s3_te["interval_hi90"], seg_pred=s3_te["seg_pred_idx"],
)
print(
    f"  R34 Test parity check       : NLL={r34_chk['NLL']:.5f} (EXP-03: 0.13901) | "
    f"RPS={r34_chk['RPS']:.5f} (0.01068) | ECE={r34_chk['ECE_10']:.5f} (0.04341) | "
    f"NB_NLL={r34_chk['NB_NLL']:.5f} (0.45203) | Width_Dis={r34_chk['Conf90_Width_Dis_pp']:.3f}pp (5.048)"
)

# ---------------------------------------------------------------------------
# [3/6] MBV3-Large SegOnly (+ ConvNeXt-Tiny & MBV3 SegCORAL) M4 Calibration
#       Extended C Grid [10..1e6] on Valid ONLY (Zero Test Leakage!)
# ---------------------------------------------------------------------------
print("\n[3/6] Running MBV3 & ConvNeXt M4 Calibration (Valid-only fit, extended C grid) ...")
C_GRID = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 1e6]
EPS_USE = best_eps if best_eps_err < 1e-3 else 1e-6

def fit_cond_t4(mu, u, s_gt, sigma_fn):
    def nll(th):
        sig = np.clip(sigma_fn(th[0], th[1], u), 1e-3, 100.0)
        return float(-np.sum(student_t.logpdf(s_gt, df=NU_T, loc=mu, scale=sig)))
    res = minimize(nll, x0=np.array([-1.0, -0.5]), method="L-BFGS-B", bounds=[(-8.0, 5.0), (-8.0, 5.0)])
    return res.x, float(res.fun)

def fit_hurdle_grid(maxp, y_dis, c_grid=C_GRID, eps=EPS_USE):
    x = logit(np.clip(maxp, eps, 1.0 - eps)).reshape(-1, 1)
    loo = LeaveOneOut()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for C in c_grid:
        # LOO binary NLL
        p_loo = np.zeros(len(y_dis))
        for tr, va in loo.split(x):
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=5000)
            clf.fit(x[tr], y_dis[tr])
            p_loo[va] = clf.predict_proba(x[va])[:, 1]
        nll_loo = float(-np.mean(y_dis * np.log(np.clip(p_loo, 1e-12, 1.0)) + (1 - y_dis) * np.log(np.clip(1 - p_loo, 1e-12, 1.0))))
        # 5-fold Stratified OOF binary NLL
        p_5f = np.zeros(len(y_dis))
        for tr, va in skf.split(x, y_dis):
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=5000)
            clf.fit(x[tr], y_dis[tr])
            p_5f[va] = clf.predict_proba(x[va])[:, 1]
        nll_5f = float(-np.mean(y_dis * np.log(np.clip(p_5f, 1e-12, 1.0)) + (1 - y_dis) * np.log(np.clip(1 - p_5f, 1e-12, 1.0))))
        rows.append(dict(C=C, loo_binary_nll=nll_loo, oof5_binary_nll=nll_5f))
    return pd.DataFrame(rows)

def calibrate_model_m4(df_model, tag, sigma_fn=best_sig_fn, bin_mode=best_bin_mode):
    va = df_model[df_model["split"] == "valid"].sort_values("image_id").reset_index(drop=True)
    te = df_model[df_model["split"] == "test"].sort_values("image_id").reset_index(drop=True)
    assert len(va) == 96 and len(te) == 97, f"{tag}: unexpected split lens {(len(va), len(te))}"

    y_dis_va = va["gt_diseased"].to_numpy(int)
    grid_df = fit_hurdle_grid(va["lesion_max_prob_in_leaf"].to_numpy(float), y_dis_va)
    grid_df.insert(0, "model", tag)
    best_row = grid_df.loc[grid_df["loo_binary_nll"].idxmin()]
    best_C = float(best_row["C"])
    best_C_5f = float(grid_df.loc[grid_df["oof5_binary_nll"].idxmin(), "C"])

    # Valid LOO calibrated predictions + conformal q_hat (strictly out-of-fold)
    x_va = logit(np.clip(va["lesion_max_prob_in_leaf"].to_numpy(float), EPS_USE, 1.0 - EPS_USE)).reshape(-1, 1)
    x_te = logit(np.clip(te["lesion_max_prob_in_leaf"].to_numpy(float), EPS_USE, 1.0 - EPS_USE)).reshape(-1, 1)
    mu_va = va["s_pred"].to_numpy(float); u_va = va["u_thresh"].to_numpy(float); s_va = va["s_gt"].to_numpy(float)
    mu_te = te["s_pred"].to_numpy(float); u_te = te["u_thresh"].to_numpy(float); s_te = te["s_gt"].to_numpy(float)

    pdis_loo = np.zeros(len(va))
    sig_loo = np.zeros(len(va))
    loo = LeaveOneOut()
    for tr, idx in loo.split(va):
        clf = LogisticRegression(C=best_C, solver="lbfgs", max_iter=5000)
        clf.fit(x_va[tr], y_dis_va[tr])
        pdis_loo[idx] = clf.predict_proba(x_va[idx])[:, 1]
        dm_tr = (y_dis_va[tr] == 1)
        th_tr, _ = fit_cond_t4(mu_va[tr][dm_tr], u_va[tr][dm_tr], s_va[tr][dm_tr], sigma_fn)
        sig_loo[idx] = np.clip(sigma_fn(th_tr[0], th_tr[1], u_va[idx]), 1e-3, 100.0)

    dm_va = (y_dis_va == 1)
    scores_dis = np.abs(s_va[dm_va] - mu_va[dm_va]) / sig_loo[dm_va]
    n_d = len(scores_dis)
    k_q = min(int(np.ceil((n_d + 1) * 0.90)), n_d)
    q_hat_dis = float(np.sort(scores_dis)[k_q - 1])

    scores_all = np.abs(s_va - mu_va) / sig_loo
    k_qa = min(int(np.ceil((len(scores_all) + 1) * 0.90)), len(scores_all))
    q_hat_all = float(np.sort(scores_all)[k_qa - 1])

    P_va_loo = probs_from_t(mu_va, sig_loo, pdis_loo, bin_mode)

    # Full Valid refit -> SINGLE locked Test evaluation
    clf_full = LogisticRegression(C=best_C, solver="lbfgs", max_iter=5000)
    clf_full.fit(x_va, y_dis_va)
    pdis_te = clf_full.predict_proba(x_te)[:, 1]
    th_full, nll_cond_full = fit_cond_t4(mu_va[dm_va], u_va[dm_va], s_va[dm_va], sigma_fn)
    sig_te = np.clip(sigma_fn(th_full[0], th_full[1], u_te), 1e-3, 100.0)
    P_te = probs_from_t(mu_te, sig_te, pdis_te, bin_mode)
    lo_te = np.clip(mu_te - q_hat_dis * sig_te, 0.0, 100.0)
    hi_te = np.clip(mu_te + q_hat_dis * sig_te, 0.0, 100.0)

    # Build locked test dataframe
    te_out = te.copy()
    te_out["p_dis_pred"] = pdis_te
    te_out["sigma_pred"] = sig_te
    te_out["interval_lo90"] = lo_te
    te_out["interval_hi90"] = hi_te
    for k in range(5):
        te_out[f"p_cal_c{k}"] = P_te[:, k]
    te_out["pred_idx_cal"] = P_te.argmax(axis=1)
    te_out["entropy"] = -np.sum(P_te * np.log(np.clip(P_te, 1e-12, 1.0)), axis=1)

    m_va = calc_metrics(
        va["severity_idx"], P_va_loo, s_gt=s_va, s_pred=mu_va,
        nb_mask=va["near_boundary"],
        lo90=np.clip(mu_va - q_hat_dis * sig_loo, 0.0, 100.0),
        hi90=np.clip(mu_va + q_hat_dis * sig_loo, 0.0, 100.0),
        seg_pred=va["seg_pred_idx"],
    )
    m_te = calc_metrics(
        te["severity_idx"], P_te, s_gt=s_te, s_pred=mu_te,
        nb_mask=te["near_boundary"], lo90=lo_te, hi90=hi_te, seg_pred=te["seg_pred_idx"],
    )
    m_te["leaf_Dice"] = float(te["leaf_dice"].mean())
    m_te["DisDice"] = float(te.loc[te["gt_diseased"] == 1, "lesion_dice_diseased"].mean())
    params = dict(
        model=tag,
        hurdle_best_C_loo=best_C,
        hurdle_best_C_5f=best_C_5f,
        hit_upper_ceiling_loo=bool(best_C >= max(C_GRID)),
        hit_upper_ceiling_5f=bool(best_C_5f >= max(C_GRID)),
        hurdle_w=float(clf_full.coef_[0, 0]),
        hurdle_b=float(clf_full.intercept_[0]),
        hurdle_loo_binary_nll=float(best_row["loo_binary_nll"]),
        hurdle_5f_binary_nll=float(grid_df["oof5_binary_nll"].min()),
        cond_theta_raw=[float(th_full[0]), float(th_full[1])],
        sigma_formula=best_sig_name if best_sig_err <= 1e-4 else sig_fit_fallback_note,
        bin_mode=bin_mode,
        eps_logit=EPS_USE,
        conformal_q_hat_dis_loo=q_hat_dis,
        conformal_q_hat_all_loo=q_hat_all,
        valid_loo=m_va,
        test_locked=m_te,
    )
    return grid_df, params, te_out

# First run sanity check on R34 (reproduces EXP-03 params)
nb_map = s3[["image_id", "near_boundary"]].drop_duplicates()
r34_ens = s2[s2["seed_tag"] == "ensemble_3seed"].copy()
r34_ens["u_thresh"] = 0.5 * (r34_ens["s_hi_t035"] - r34_ens["s_lo_t065"])
r34_grid, r34_fit_params, _ = calibrate_model_m4(r34_ens, "R34_V2_SegCORAL_REPRO")
print(
    f"  R34 repro check             : C_loo={r34_fit_params['hurdle_best_C_loo']} (EXP-03: {cal_params['hurdle_params']['C']}) | "
    f"w={r34_fit_params['hurdle_w']:.4f} ({w_r34:.4f}) | th=({r34_fit_params['cond_theta_raw'][0]:.4f}, {r34_fit_params['cond_theta_raw'][1]:.4f}) "
    f"vs ({th0_r34:.4f}, {th1_r34:.4f}) | q_hat={r34_fit_params['conformal_q_hat_dis_loo']:.4f} ({qhat_r34:.4f})"
)

# Calibrate all Stage 7 ensemble_3seed models
s7_ens = s7[s7["seed_tag"] == "ensemble_3seed"].merge(nb_map, on="image_id", how="left")
assert s7_ens["near_boundary"].notna().all(), "Missing near_boundary join!"

all_grids, all_params, cal_test_dfs = [], {}, {}
for (bb, var), gdf in s7_ens.groupby(["backbone", "variant"], sort=True):
    tag = f"{bb}_{var}"
    gr, pr, te_o = calibrate_model_m4(gdf, tag)
    all_grids.append(gr)
    all_params[tag] = pr
    cal_test_dfs[tag] = te_o

# Save MBV3 grid & params
grid_all_df = pd.concat(all_grids, ignore_index=True)
grid_all_df.to_csv(OUT / "mbv3_and_s7_m4_oof_grid.csv", index=False)
(OUT / "s7_m4_calibration_params.json").write_text(json.dumps(all_params, indent=2))

print("\n  MBV3_SegOnly Extended C Grid (Valid n=96, Zero Test Leakage):")
mbv3_tag = "mobilenetv3_large_100_SegOnly"
print(grid_all_df[grid_all_df["model"] == mbv3_tag].to_string(index=False))
mp = all_params[mbv3_tag]
print(
    f"  MBV3 SegOnly Winner C_loo={mp['hurdle_best_C_loo']} (ceiling={mp['hit_upper_ceiling_loo']}) | "
    f"C_5f={mp['hurdle_best_C_5f']} (ceiling={mp['hit_upper_ceiling_5f']}) | "
    f"w={mp['hurdle_w']:.4f}, b={mp['hurdle_b']:.4f}, q_hat_dis={mp['conformal_q_hat_dis_loo']:.4f}"
)

# ---------------------------------------------------------------------------
# [4/6] Clean Test (n=97) Head-to-Head + Paired Bootstrap (2000 reps)
# ---------------------------------------------------------------------------
print("\n[4/6] Clean Locked Test (n=97) Head-to-Head: MBV3 vs R34 vs ConvNeXt ...")
# Exact 3-tier cost matrix helper (check stage8_summary.json first)
s8_dir = V4 / "08_monthly_fusion_utility"
s8_sum_path = s8_dir / "stage8_summary.json"
s8_sum = json.loads(s8_sum_path.read_text()) if s8_sum_path.exists() else {}
# Standard 3-tier severity grouping: T0={C0}, T1={C1, C2}, T2={C3, C4+}
# Cost(pred_tier, true_tier): under-treatment (true > pred) = lam * gap; over-treatment = 1.0 * gap
def class_to_tier(c):
    c = np.asarray(c, int)
    return np.where(c == 0, 0, np.where(c <= 2, 1, 2))

def tier_cost_matrix(lam=10.0):
    M = np.zeros((3, 3), dtype=float)
    for pred_t in range(3):
        for true_t in range(3):
            if true_t > pred_t:
                M[pred_t, true_t] = lam * (true_t - pred_t)
            elif pred_t > true_t:
                M[pred_t, true_t] = 1.0 * (pred_t - true_t)
    return M

def bayes_tier_cost_vec(y_cls, P_cls, lam=10.0):
    P_tier = np.stack([
        P_cls[:, 0],
        P_cls[:, 1] + P_cls[:, 2],
        P_cls[:, 3] + P_cls[:, 4],
    ], axis=1)
    M = tier_cost_matrix(lam)
    exp_cost = P_tier @ M.T  # (n, 3): expected cost for each action
    act = exp_cost.argmin(axis=1)
    y_tier = class_to_tier(y_cls)
    return M[act, y_tier]

# Build R34 aligned test df from locked s3
r34_te = s3[s3["split"] == "test"].sort_values("image_id").reset_index(drop=True)
cal_test_dfs["resnet34_stage2_V2_SegCORAL"] = r34_te

# Cross-check Clean M4 cost100 against EXP-08 reported 10.82
c_clean_r34_v1 = float(100.0 * bayes_tier_cost_vec(r34_te["severity_idx"], r34_te[PCOLS].to_numpy(float), 10.0).mean())
# Also test alternate tiering {C0}, {C1}, {C2,C3,C4+}
def bayes_cost_c1split(y_cls, P_cls, lam=10.0):
    P_tier = np.stack([P_cls[:, 0], P_cls[:, 1], P_cls[:, 2] + P_cls[:, 3] + P_cls[:, 4]], axis=1)
    M = tier_cost_matrix(lam)
    act = (P_tier @ M.T).argmin(axis=1)
    yt = np.where(np.asarray(y_cls) == 0, 0, np.where(np.asarray(y_cls) == 1, 1, 2))
    return M[act, yt]
c_clean_r34_v2 = float(100.0 * bayes_cost_c1split(r34_te["severity_idx"], r34_te[PCOLS].to_numpy(float), 10.0).mean())
print(f"  Cost100 (lam=10) R34 Clean  : T={{0}},{{1,2}},{{3,4}}={c_clean_r34_v1:.2f} | T={{0}},{{1}},{{2,3,4}}={c_clean_r34_v2:.2f} (EXP-08 printed: 10.82)")
COST_FN = bayes_tier_cost_vec if abs(c_clean_r34_v1 - 10.82) <= abs(c_clean_r34_v2 - 10.82) else bayes_cost_c1split
COST_LABEL = "T={C0},{C1-2},{C3-4+}" if COST_FN is bayes_tier_cost_vec else "T={C0},{C1},{C2-4+}"
print(f"  Using tier grouping         : {COST_LABEL} (illustrative lam=10)")

h2h_rows = []
for tag in [
    "resnet34_stage2_V2_SegCORAL",
    "mobilenetv3_large_100_SegOnly",
    "mobilenetv3_large_100_SegCORAL",
    "convnext_tiny_SegOnly",
    "convnext_tiny_SegCORAL",
]:
    df = cal_test_dfs[tag].sort_values("image_id").reset_index(drop=True)
    P = df[PCOLS].to_numpy(float)
    m = calc_metrics(
        df["severity_idx"], P, s_gt=df["s_gt"], s_pred=df["s_pred"],
        nb_mask=df["near_boundary"], lo90=df["interval_lo90"], hi90=df["interval_hi90"],
        seg_pred=df["seg_pred_idx"],
    )
    m["model"] = tag
    m["leaf_Dice"] = float(df["leaf_dice"].mean())
    m["DisDice"] = float(df.loc[df["gt_diseased"] == 1, "lesion_dice_diseased"].mean())
    m["Cost100_lam10"] = float(100.0 * COST_FN(df["severity_idx"], P, 10.0).mean())
    h2h_rows.append(m)

h2h_df = pd.DataFrame(h2h_rows)[[
    "model", "QWK_seg", "QWK_m4", "macro_F1_m4", "NLL", "RPS", "ECE_10", "AURC", "NB_NLL",
    "Sev_MAE_pp", "DisDice", "HFP_seg_pct", "HFP_m4_pct",
    "Conf90_Cov_Dis", "Conf90_Width_Dis_pp", "Conf90_Cov_All", "Conf90_Width_All_pp", "Cost100_lam10",
]]
h2h_df.to_csv(OUT / "head_to_head_clean_test.csv", index=False)
print(h2h_df.round(4).to_string(index=False))

def paired_boot(df_a, df_b, B=2000, seed=42):
    a = df_a.sort_values("image_id").reset_index(drop=True)
    b = df_b.sort_values("image_id").reset_index(drop=True)
    assert np.all(a["image_id"].values == b["image_id"].values)
    rng = np.random.default_rng(seed)
    y = a["severity_idx"].to_numpy(int)
    Pa = a[PCOLS].to_numpy(float); Pb = b[PCOLS].to_numpy(float)
    n = len(y)
    nll_a = -np.log(np.clip(Pa[np.arange(n), y], 1e-12, 1.0))
    nll_b = -np.log(np.clip(Pb[np.arange(n), y], 1e-12, 1.0))
    ae_a = np.abs(a["s_gt"].to_numpy(float) - a["s_pred"].to_numpy(float))
    ae_b = np.abs(b["s_gt"].to_numpy(float) - b["s_pred"].to_numpy(float))
    c_a = 100.0 * COST_FN(y, Pa, 10.0)
    c_b = 100.0 * COST_FN(y, Pb, 10.0)
    idx = rng.integers(0, n, size=(B, n))
    dnll = nll_a[idx].mean(axis=1) - nll_b[idx].mean(axis=1)
    dmae = ae_a[idx].mean(axis=1) - ae_b[idx].mean(axis=1)
    dcost = c_a[idx].mean(axis=1) - c_b[idx].mean(axis=1)
    return dict(
        dNLL=float(nll_a.mean() - nll_b.mean()),
        dNLL_CI95=[round(float(np.quantile(dnll, 0.025)), 5), round(float(np.quantile(dnll, 0.975)), 5)],
        dSevMAE_pp=float(ae_a.mean() - ae_b.mean()),
        dSevMAE_CI95=[round(float(np.quantile(dmae, 0.025)), 4), round(float(np.quantile(dmae, 0.975)), 4)],
        dCost100=float(c_a.mean() - c_b.mean()),
        dCost100_CI95=[round(float(np.quantile(dcost, 0.025)), 2), round(float(np.quantile(dcost, 0.975)), 2)],
    )

boot_rows = []
for ma, mb in [
    ("mobilenetv3_large_100_SegOnly", "resnet34_stage2_V2_SegCORAL"),
    ("convnext_tiny_SegOnly", "resnet34_stage2_V2_SegCORAL"),
    ("convnext_tiny_SegCORAL", "resnet34_stage2_V2_SegCORAL"),
    ("mobilenetv3_large_100_SegCORAL", "mobilenetv3_large_100_SegOnly"),
]:
    res = paired_boot(cal_test_dfs[ma], cal_test_dfs[mb])
    res.update(comp_A=ma, comp_B=mb)
    boot_rows.append(res)
boot_df = pd.DataFrame(boot_rows)[["comp_A", "comp_B", "dNLL", "dNLL_CI95", "dSevMAE_pp", "dSevMAE_CI95", "dCost100", "dCost100_CI95"]]
boot_df.to_csv(OUT / "paired_bootstrap_clean_test.csv", index=False)
print("\n  Paired Bootstrap (2000 reps, A - B, Locked Test n=97):")
print(boot_df.to_string(index=False))

# ---------------------------------------------------------------------------
# [5/6] S6 Header Lock Audit + random_occlusion_L3 Triage w/ Random Baseline
# ---------------------------------------------------------------------------
print("\n[5/6] S6 Header Lock Audit (QWK_seg vs QWK_m4 | Width_Dis_pp vs Width_All_pp) ...")
s6_te = s6[s6["split"] == "test"].copy()
hl_rows = []
for cond, g in s6_te.groupby("condition", sort=True):
    P = g[PCOLS].to_numpy(float)
    m = calc_metrics(
        g["severity_idx"], P, s_gt=g["s_gt"], s_pred=g["s_pred"],
        lo90=g["interval_lo90"], hi90=g["interval_hi90"], seg_pred=g["seg_pred_idx"],
    )
    hl_rows.append(dict(
        condition=cond,
        family=g["family"].iloc[0],
        level=int(g["level"].iloc[0]),
        QWK_seg=m["QWK_seg"],
        QWK_m4=m["QWK_m4"],
        dQWK_m4_minus_seg=m["QWK_m4"] - m["QWK_seg"],
        NLL_m4=m["NLL"],
        Sev_MAE_pp=m["Sev_MAE_pp"],
        DisDice=float(g.loc[g["gt_diseased"] == 1, "lesion_dice_diseased"].mean()),
        HFP_seg_pct=m["HFP_seg_pct"],
        HFP_m4_pct=m["HFP_m4_pct"],
        Conf90_Cov_Dis=m["Conf90_Cov_Dis"],
        Conf90_Width_Dis_pp=m["Conf90_Width_Dis_pp"],
        Conf90_Cov_All=m["Conf90_Cov_All"],
        Conf90_Width_All_pp=m["Conf90_Width_All_pp"],
    ))
hl_df = pd.DataFrame(hl_rows).sort_values(["family", "level"]).reset_index(drop=True)
hl_df.to_csv(OUT / "s6_header_lock_audit.csv", index=False)
print(hl_df[hl_df["condition"].isin([
    "clean", "brightness_shadow_L3", "gaussian_blur_L3", "jpeg_compression_L3",
    "overexposure_glare_L3", "random_occlusion_L3", "white_balance_drift_L3",
])].round(4).to_string(index=False))

# Triage slice audit: Clean, L2_Mod_All6, L3_Sev_All6, random_occlusion_L3, white_balance_drift_L3, ALL_CORRUPTED
print("\n  Uncertainty Triage (lambda=10) incl. random_occlusion_L3 & random deferral baseline (MC=200) ...")
s6_te["entropy"] = -np.sum(s6_te[PCOLS].to_numpy(float) * np.log(np.clip(s6_te[PCOLS].to_numpy(float), 1e-12, 1.0)), axis=1)
s6_te["one_minus_maxp"] = 1.0 - s6_te[PCOLS].to_numpy(float).max(axis=1)

COHORTS = {
    "Clean": s6_te[s6_te["condition"] == "clean"],
    "L2_Mod_All6": s6_te[s6_te["level"] == 2],
    "L3_Sev_All6": s6_te[s6_te["level"] == 3],
    "random_occlusion_L3": s6_te[s6_te["condition"] == "random_occlusion_L3"],
    "white_balance_drift_L3": s6_te[s6_te["condition"] == "white_balance_drift_L3"],
    "ALL_CORRUPTED": s6_te[s6_te["condition"] != "clean"],
}

rng_t = np.random.default_rng(42)
tri_rows = []
for cname, g in COHORTS.items():
    P = g[PCOLS].to_numpy(float)
    y = g["severity_idx"].to_numpy(int)
    c_vec = COST_FN(y, P, 10.0)
    n = len(g)
    tot_err = float(c_vec.sum())
    for dpct in [0, 10, 20, 30]:
        k_def = int(round(n * dpct / 100.0))
        frac = k_def / n
        for proxy in ["entropy", "sigma_pred", "one_minus_maxp"]:
            if k_def == 0:
                ret = c_vec
                cap = 0.0
            else:
                order = np.argsort(-g[proxy].to_numpy(float), kind="mergesort")
                keep = order[k_def:]
                def_i = order[:k_def]
                ret = c_vec[keep]
                cap = 100.0 * float(c_vec[def_i].sum()) / tot_err if tot_err > 0 else 0.0
            auto_c100 = 100.0 * float(ret.mean()) if len(ret) else 0.0
            rem_c100 = 100.0 * float(ret.sum()) / n
            tri_rows.append(dict(
                cohort=cname, n=n, proxy=proxy, defer_pct=dpct,
                auto_cost100_retained=auto_c100, capture_cost_pct=cap,
                total_cost100_c25=rem_c100 + 100.0 * 0.25 * frac,
                total_cost100_c50=rem_c100 + 100.0 * 0.50 * frac,
            ))
        # Random deferral baseline (MC=200)
        if k_def == 0:
            tri_rows.append(dict(
                cohort=cname, n=n, proxy="random_MC200", defer_pct=dpct,
                auto_cost100_retained=100.0 * float(c_vec.mean()), capture_cost_pct=0.0,
                total_cost100_c25=100.0 * float(c_vec.mean()),
                total_cost100_c50=100.0 * float(c_vec.mean()),
            ))
        else:
            caps, rcs = [], []
            for _ in range(200):
                perm = rng_t.permutation(n)
                def_i, keep = perm[:k_def], perm[k_def:]
                caps.append(100.0 * float(c_vec[def_i].sum()) / tot_err if tot_err > 0 else 0.0)
                rcs.append(100.0 * float(c_vec[keep].sum()) / n)
            rc_m = float(np.mean(rcs))
            tri_rows.append(dict(
                cohort=cname, n=n, proxy="random_MC200", defer_pct=dpct,
                auto_cost100_retained=100.0 * rc_m / max(1.0 - frac, 1e-9) if frac < 1 else 0.0,
                capture_cost_pct=float(np.mean(caps)),
                total_cost100_c25=rc_m + 100.0 * 0.25 * frac,
                total_cost100_c50=rc_m + 100.0 * 0.50 * frac,
            ))

tri_df = pd.DataFrame(tri_rows)
tri_df.to_csv(OUT / "triage_with_random_baseline.csv", index=False)
print(tri_df[(tri_df["defer_pct"].isin([0, 20, 30])) & (tri_df["cohort"].isin(["Clean", "random_occlusion_L3", "L3_Sev_All6"]))].round(2).to_string(index=False))

# Seal summary JSON
stage9c_summary = dict(
    image_version="images_v4",
    dataset_sha256=expected_sha,
    sha_verification=sha_report,
    severity_cuts_right_true=B_CUTS,
    verified_m4_formula=dict(
        eps_logit=best_eps, eps_max_err=best_eps_err,
        sigma_spec=best_sig_name if best_sig_err <= 1e-4 else sig_fit_fallback_note,
        sigma_max_err=best_sig_err,
        student_t_df=NU_T, bin_mode=best_bin_mode, bin_max_err=best_bin_err,
    ),
    fusion_p99_flip_all_pct=fusion_sum.get("p99_flip_all_pct"),
    cost_tier_grouping=COST_LABEL,
    mbv3_segonly_hurdle_ceiling=dict(
        C_loo=mp["hurdle_best_C_loo"], hit_ceiling_loo=mp["hit_upper_ceiling_loo"],
        C_5f=mp["hurdle_best_C_5f"], hit_ceiling_5f=mp["hit_upper_ceiling_5f"],
    ),
    runtime_sec=round(time.time() - t0_all, 2),
)
(OUT / "stage9c_summary.json").write_text(json.dumps(stage9c_summary, indent=2))
print(f"\nSEALED {OUT} in {stage9c_summary['runtime_sec']}s")

# ---------------------------------------------------------------------------
# [6/6] Quick Peek for Error-Free Cell 11 | EXP-09 (TorchScript + Gradio)
# ---------------------------------------------------------------------------
print("\n[6/6] Checkpoint state_dict peek & Drive scripts check (for Cell 11 EXP-09) ...")
import torch
for label, rel in [
    ("R34_V2_SegCORAL_s42", "02_visual_models/models/V2_SegCORAL_s42/best.pt"),
    ("MBV3_SegOnly_s42", "07_backbone_ablation/models/mobilenetv3_large_100_SegOnly_s42/best.pt"),
    ("ConvNeXt_SegCORAL_s42", "07_backbone_ablation/models/convnext_tiny_SegCORAL_s42/best.pt"),
]:
    p = V4 / rel
    if not p.exists():
        print(f"  [{label}] MISSING: {p}")
        continue
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else (
        ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    )
    keys = list(sd.keys())
    top_info = list(ckpt.keys()) if isinstance(ckpt, dict) else ["raw_sd"]
    print(f"  [{label}] size={p.stat().st_size/1e6:.2f}MB | n_keys={len(keys)} | ckpt_keys={top_info}")
    print(f"    head: {[(k, tuple(sd[k].shape)) for k in keys[:5]]}")
    print(f"    tail: {[(k, tuple(sd[k].shape)) for k in keys[-8:]]}")

if s8_dir.exists():
    print("\n  [08_monthly_fusion_utility files]", [p.name for p in sorted(s8_dir.iterdir())])
    print("  [stage8_summary keys]", list(s8_sum.keys()))
    for k in ["cost_matrix", "tiers", "tier_mapping", "lambda_grid"]:
        if k in s8_sum:
            print(f"    {k}: {s8_sum[k]}")

script_dir = ROOT / "Script"
if script_dir.exists():
    print("\n  [Script/]", [p.name for p in sorted(script_dir.iterdir())])


# # **`Cell 11 | EXP-09 Pre-Flight: Read-Only Exact Schema, Formula & Architecture Extractor`**

# In[ ]:

# === CELL 11 | EXP-09 PRE-FLIGHT: READ-ONLY EXACT EXTRACTOR ===
# Runtime: T4 GPU or CPU (~3-5 sec) | Modifies NOTHING on Drive.
import os, re, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

if not os.path.exists("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

BASE = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
V4 = BASE / "runs" / "images_v4"
V1 = BASE / "runs" / "images_v1"
SCRIPTS = BASE / "Script"

def clip_obj(obj, max_list=20, max_str=200):
    if isinstance(obj, dict):
        return {k: clip_obj(v, max_list, max_str) for k, v in obj.items()}
    if isinstance(obj, list):
        out = [clip_obj(x, max_list, max_str) for x in obj[:max_list]]
        if len(obj) > max_list:
            out.append(f"...(+{len(obj)-max_list} items)")
        return out
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str] + "..."
    return obj

def dump_json(label, path):
    print(f"\n--- {label}: {path.name} ---")
    if not path.exists():
        print("  [MISSING]")
        return None
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    print(json.dumps(clip_obj(data), indent=2, ensure_ascii=False))
    return data

def extract_blocks(path, patterns, pre=1, post=40, max_hits=6, max_chars=4200):
    if not path.exists():
        print(f"  [MISSING] {path}")
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rx = re.compile("|".join(patterns))
    ranges = []
    for i, line in enumerate(lines):
        if rx.search(line):
            s = max(0, i - pre)
            e = min(len(lines), i + post)
            if ranges and s <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(ranges[-1][1], e))
            else:
                ranges.append((s, e))
            if len(ranges) >= max_hits:
                break
    if not ranges:
        print(f"  [no hits] {path.name}")
        return
    print(f"\n[{path.name}] ({len(ranges)} merged block(s)):")
    used = 0
    for s, e in ranges:
        chunk = "\n".join(f"{j+1:4d}: {lines[j]}" for j in range(s, e))
        if used + len(chunk) > max_chars:
            rem = max_chars - used
            if rem > 150:
                print(chunk[:rem] + "\n  ...(truncated)")
            break
        print(chunk)
        print("  " + "-" * 50)
        used += len(chunk)

# [1] Runtime & Package Check
print("=== [1/6] HARDWARE & PACKAGES ===")
print(f"torch={torch.__version__} | cuda={torch.cuda.is_available()}", end="")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f" | GPU={props.name} | VRAM={props.total_memory/1e9:.2f}GB")
else:
    print()
pkgs = {}
for p in ["timm", "onnx", "onnxruntime", "gradio", "albumentations", "sklearn", "scipy", "cv2"]:
    try:
        m = __import__(p)
        pkgs[p] = getattr(m, "__version__", True)
    except Exception:
        pkgs[p] = False
print("pkgs:", pkgs)

# [2] Calibration Params & S3 2-Row Boundary Check
print("\n=== [2/6] CALIBRATION PARAMS & S3 BOUNDARY CHECK ===")
dump_json("V4 calibration_params", V4 / "03_calibration" / "calibration_params.json")
s3_path = V4 / "03_calibration" / "visual_probs_calibrated.parquet"
if s3_path.exists():
    s3 = pd.read_parquet(s3_path)
    print("s3 shape:", s3.shape, "| cols:", list(s3.columns))
    if {"s_pred", "seg_pred_idx"}.issubset(s3.columns):
        exact_idx = np.where(
            s3["s_pred"] == 0, 0,
            np.where(s3["s_pred"] < 10.0, 1,
            np.where(s3["s_pred"] < 20.0, 2,
            np.where(s3["s_pred"] < 30.0, 3, 4)))
        )
        mism = s3[exact_idx != s3["seg_pred_idx"].to_numpy()]
        print(f"s3 vs exact [0, <10, <20, <30, >=30] mismatches: {len(mism)}")
        if len(mism):
            show_cols = [c for c in ["image_id", "split", "s_pred", "s_gt", "seg_pred_idx", "y_cls"] if c in mism.columns]
            print(mism[show_cols].head(10).to_string())

# [3] Stage 8 Summary & Cost Sweep Details
print("\n=== [3/6] STAGE 8 HASHES & COST SWEEP ===")
dump_json("V4 stage8_summary", V4 / "08_monthly_fusion_utility" / "stage8_summary.json")
cs_path = V4 / "08_monthly_fusion_utility" / "cost_utility_3tier_sweep.csv"
if cs_path.exists():
    cs = pd.read_csv(cs_path)
    print("cost_utility_3tier_sweep cols:", list(cs.columns), "| shape:", cs.shape)
    print(cs.head(10).to_string())

# [4] Script Extractions
print("\n=== [4/6] SCRIPT EXTRACTIONS ===")
py_core = SCRIPTS / "01_plb_phase2_core_pipeline_stages0_5_v1.py"
py_ext  = SCRIPTS / "02_plb_phase2_extensions_stages6_9_v1.py"

print("\n-- (a) M4 Hurdle / Sigma / Student-t / Conformal --")
extract_blocks(
    py_core,
    [r"linear_centered", r"exp_quad", r"trunc_0_inf", r"M4_ZI", r"interval_hi90", r"q_hat", r"def fit_student", r"def predict_m4"],
    pre=2, post=28, max_hits=6, max_chars=4500
)

print("\n-- (b) EXP-08 Cost Matrix / Action Tiers --")
extract_blocks(
    py_ext,
    [r"cost_matrix", r"COST_MAT", r"cost100", r"lambda_FN", r"t_star", r"def expected_cost", r"tier_map", r"C_ACT"],
    pre=2, post=24, max_hits=5, max_chars=3200
)

print("\n-- (c) Model Class Definitions (ResNet34 / Timm Backbones) --")
extract_blocks(
    py_core,
    [r"class ConvBNAct", r"class UpBlock", r"class MultiTaskUNet", r"IMAGENET_MEAN"],
    pre=0, post=55, max_hits=4, max_chars=4200
)
extract_blocks(
    py_ext,
    [r"class MultiTaskUNet", r"class .*Backbone", r"class .*Timm", r"dec_widths", r"timm\.create_model"],
    pre=0, post=60, max_hits=4, max_chars=4500
)

print("\n-- (d) Stage 6 Corruption Specs & Normalization --")
extract_blocks(
    py_ext,
    [r"def apply_corruption", r"CORRUPT", r"white_balance_drift", r"overexposure_glare", r"random_occlusion", r"brightness_shadow", r"gaussian_blur", r"jpeg_compression"],
    pre=1, post=35, max_hits=4, max_chars=3600
)

print("\n-- (e) Stage 9 QC Filter Bounds & Leaf-Mask Logic --")
extract_blocks(
    py_ext,
    [r"qc_prefilter", r"compute_qc", r"shadow", r"luma", r"laplacian", r"deployment_bundle"],
    pre=1, post=28, max_hits=4, max_chars=2800
)

print("\n-- (f) Dataset.__getitem__ Augmentation (Methods Doc Check) --")
extract_blocks(
    py_core,
    [r"def __getitem__", r"class PLBDataset", r"class LeafDataset", r"ColorJitter", r"RandomHorizontalFlip"],
    pre=0, post=30, max_hits=2, max_chars=1800
)

# [5] Checkpoint Inventory (images_v4)
print("\n=== [5/6] CHECKPOINT INVENTORY (images_v4) ===")
for sub in ["02_visual_models", "07_backbone_ablation"]:
    d = V4 / sub
    print(f"\n[{sub}] exists={d.exists()}")
    if d.exists():
        pts = sorted(d.rglob("*.pt"))
        print(f"  .pt count = {len(pts)}")
        for fp in pts:
            print(f"  {str(fp.relative_to(d)):55s} | {fp.stat().st_size/1e6:6.2f} MB")

# [6] Existing V1 Summary JSONs & dataset.tar Check
print("\n=== [6/6] V1 SUMMARY CHECK & DATASET.TAR ===")
for rel in [
    "01_manifest/audit_report.json",
    "02_visual_models/winner_info.json",
    "03_calibration/calibration_params.json",
    "04_fusion/fusion_summary.json",
    "05_final_audit/final_audit_report.json",
    "06_robustness_stress/stage6_summary.json",
    "07_backbone_ablation/stage7_summary.json",
    "08_monthly_fusion_utility/stage8_summary.json",
    "09_deploy_demo/stage9_summary.json",
    "09b_alignment_edge_cal/stage9b_summary.json",
]:
    fp = V1 / rel
    print(f"  V1 {rel:45s}: {'OK' if fp.exists() else 'MISSING'}")

v4_tar = BASE / "data_registry" / "images_v4" / "dataset.tar"
if v4_tar.exists():
    print(f"  V4 dataset.tar OK: {v4_tar.stat().st_size/1e6:.2f} MB")
else:
    cands = list((BASE / "data_registry").rglob("*.tar")) if (BASE / "data_registry").exists() else []
    print("  dataset.tar candidates:", [str(c.relative_to(BASE)) for c in cands[:10]])

v1_inf = V1 / "09_deploy_demo" / "plb_triage_inference.py"
print(f"  V1 plb_triage_inference.py: {'OK' if v1_inf.exists() else 'MISSING'}")
print("\nDONE — Paste full stdout for exact strict=True Cell 12 (EXP-09 + GPU Stress + Export + QC + Master Table).")


# # **`Cell 11b | EXP-09 Pre-Flight (Compact Zero-Truncation): Exact M4, Model Classes, Corruptions, Cost Matrix & QC Extractor`**

# In[ ]:

import ast, json, re
from pathlib import Path
import pandas as pd
import torch

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
SCR = ROOT / "Script"
F1 = SCR / "01_plb_phase2_core_pipeline_stages0_5_v1.py"
F2 = SCR / "02_plb_phase2_extensions_stages6_9_v1.py"
RUN_V4 = ROOT / "runs/images_v4"
RUN_V1 = ROOT / "runs/images_v1"

out = []
def emit(s=""):
    out.append(str(s))

def clean_lines(lines, start_ln=1, max_lines=45):
    kept = []
    for off, ln in enumerate(lines):
        st = ln.strip()
        if not st or re.fullmatch(r"#\s*[-=]{5,}.*", st):
            continue
        kept.append(f"{start_ln + off}: {ln.rstrip()}")
        if len(kept) >= max_lines:
            kept.append(f"... (capped at {max_lines} lines)")
            break
    return kept

def parse_ast_defs(path, kind, name_pat, max_lines=50):
    src = path.read_text(encoding="utf-8", errors="replace")
    raw_lines = src.splitlines()
    safe_src = "\n".join(("# " + l if l.lstrip().startswith(("!", "%")) else l) for l in raw_lines)
    hits = []
    try:
        tree = ast.parse(safe_src)
        for node in tree.body:
            if isinstance(node, kind) and re.search(name_pat, node.name, re.I):
                seg = raw_lines[node.lineno - 1: node.end_lineno]
                hits.append(f"--- {path.name}::{node.name} (L{node.lineno}-{node.end_lineno}) ---")
                hits.extend(clean_lines(seg, node.lineno, max_lines=max_lines))
    except SyntaxError as e:
        hits.append(f"[AST SyntaxError in {path.name}: {e}]")
    return hits, raw_lines

# [A] M4 calibration functions & constants from 01_...py
emit("=== [A] M4 CALIBRATION FUNCTIONS (01_...py) ===")
m4_pat = r"^(fit_best_hurdle|fit_hurdle|predict_hurdle|fit_cond_family|compute_mu_sig|cond_probs_from_cdf|combine_hurdle_cond|compute_conformal_intervals|fit_coral_temp|pred_coral_temp)$"
m4_hits, lines1 = parse_ast_defs(F1, ast.FunctionDef, m4_pat, max_lines=40)
const_pat = re.compile(r"\b(EPS_PROB|DF_T|T_DF|STUDENT|CUTS|BOUNDS|C_GRID|SIG_FLOOR|SIG_MIN|MIN_SIG|BIN_EDGES)\b\s*=")
consts = [f"{i+1}: {l.rstrip()}" for i, l in enumerate(lines1[2350:2790], start=2350) if const_pat.search(l)]
if consts:
    emit("--- nearby constants ---")
    out.extend(consts[:20])
out.extend(m4_hits if m4_hits else ["[NO AST MATCHES for M4 funcs]"])

# [B] Model class defs (01_...py + 02_...py helpers) & actual ckpt keys
emit("\n=== [B] MODEL CLASSES & CKPT STRUCTURE ===")
cls1_hits, _ = parse_ast_defs(F1, ast.ClassDef, r"(Conv|Up|UNet|ResNet)", max_lines=65)
out.extend(cls1_hits)

cls2_hits, lines2 = parse_ast_defs(F2, ast.ClassDef, r"^(ConvBlock|UpBlock)$", max_lines=30)
out.extend(cls2_hits)
# Timm forward + coral tail we didn't get (lines ~2080-2105 and ~4018-4048)
emit("--- 02_...py L2080-2105 (Timm forward tail) ---")
out.extend(clean_lines(lines2[2079:2105], 2080, max_lines=26))
emit("--- 02_...py L4018-4050 (Timm #2 coral/forward) ---")
out.extend(clean_lines(lines2[4017:4050], 4018, max_lines=33))

# Check actual saved .pt checkpoints (s42 structure + all-seed inventory)
pt_files = []
for sub in sorted(RUN_V4.iterdir()) if RUN_V4.exists() else []:
    if sub.is_dir() and any(k in sub.name for k in ("02_", "07_")):
        pt_files.extend(sorted(sub.rglob("*.pt")))
emit(f"--- V4 .pt files found: {len(pt_files)} ---")
seen_arch = set()
for p in pt_files:
    rel = p.relative_to(RUN_V4)
    sz = p.stat().st_size / (1024 * 1024)
    emit(f"  {rel} ({sz:.2f} MB)")
    arch_tag = re.sub(r"_s\d+.*", "", p.parent.name if p.name == "best.pt" else p.stem)
    if arch_tag not in seen_arch and ("s42" in str(rel) or len(seen_arch) < 5):
        seen_arch.add(arch_tag)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        meta = {k: v for k, v in ck.items() if k != "model_state_dict"} if isinstance(ck, dict) else {}
        emit(f"    meta={meta}")
        keys = list(sd.keys())
        prefixes = {}
        for k in keys:
            pref = k.split(".")[0]
            prefixes[pref] = prefixes.get(pref, 0) + 1
        emit(f"    n_keys={len(keys)} prefixes={prefixes}")
        head_keys = [(k, tuple(sd[k].shape)) for k in keys if re.match(r"^(up|final|seg_head|coral)", k)]
        enc_edge = [(keys[0], tuple(sd[keys[0]].shape))]
        emit(f"    first={enc_edge} | head/up({len(head_keys)})={head_keys[:14]}")
        if len(head_keys) > 14:
            emit(f"    head/up_tail={head_keys[-8:]}")

# [C] Stage 6 WB/occlusion + inference/TTA snippet
emit("\n=== [C] CORRUPTIONS (WB + OCCLUSION) & TTA ===")
emit("--- 02_...py L1072-1090 (apply_corruption header) ---")
out.extend(clean_lines(lines2[1071:1090], 1072, max_lines=19))
emit("--- 02_...py L1116-1149 (WB drift + random_occlusion) ---")
out.extend(clean_lines(lines2[1115:1149], 1116, max_lines=34))
tta_hits, _ = parse_ast_defs(F2, ast.FunctionDef, r"(tta|predict_.*ensemble|infer_.*batch|run_.*infer)", max_lines=25)
out.extend(tta_hits[:35])

# [D] Stage 8 cost matrix check + Stage 9 QC filter & v1 bundle config
emit("\n=== [D] STAGE 8 COST MATRIX & STAGE 9 QC FILTER ===")
cm_lns = [i + 1 for i, l in enumerate(lines2) if re.search(r"def .*cost_mat|cost_utility_3tier_sweep", l)]
emit(f"02_...py cost refs at lines: {cm_lns}")
for ln in cm_lns:
    if "def " in lines2[ln - 1] and abs(ln - 2886) > 5:
        emit(f"--- 02_...py L{ln}-{ln+22} ---")
        out.extend(clean_lines(lines2[ln - 1:ln + 22], ln, max_lines=23))
    elif "cost_utility_3tier_sweep" in lines2[ln - 1]:
        s = max(0, ln - 2)
        emit(f"--- ctx L{s+1}-{min(len(lines2), ln+3)} ---")
        out.extend(clean_lines(lines2[s:min(len(lines2), ln+3)], s + 1, max_lines=6))

csv_p = RUN_V4 / "08_monthly_fusion_utility/cost_utility_3tier_sweep.csv"
if csv_p.exists():
    dfc = pd.read_csv(csv_p)
    emit("V4 cost_utility_3tier_sweep (lam=10):")
    emit(dfc[dfc["lambda_FN_FP"] == 10][["cohort", "cost100_B0_Hard", "cost100_M4_Calibrated", "cost100_M4_W_Static_Conc", "cost100_M4_W_MonthlyAligned_Conc"]].to_string(index=False))

qc_hits, _ = parse_ast_defs(F2, ast.FunctionDef, r"(qc|prefilter|quality|shadow|sharpness)", max_lines=30)
if qc_hits:
    out.extend(qc_hits[:45])
else:
    qcl = [i + 1 for i, l in enumerate(lines2) if re.search(r"UNDEREXPOSURE_SHADOW|WB_RG_SHIFT|LOW_SHARPNESS", l)]
    emit(f"QC flag string lines: {qcl[:10]}")
    if qcl:
        s = max(0, qcl[0] - 20)
        out.extend(clean_lines(lines2[s:qcl[0] + 15], s + 1, max_lines=35))

v1_cfg = RUN_V1 / "09_deploy_demo/deployment_bundle_config.json"
if v1_cfg.exists():
    cfg = json.loads(v1_cfg.read_text())
    emit(f"v1 deployment_bundle_config keys: {list(cfg.keys())}")
    for k in cfg:
        if any(t in k.lower() for t in ("qc", "bound", "filter", "thresh", "luma")):
            emit(f"  {k}: {cfg[k]}")

# [E] Compact workspace inventory
emit("\n=== [E] WORKSPACE INVENTORY ===")
emit(f"V4 runs dirs: {sorted(d.name for d in RUN_V4.iterdir() if d.is_dir()) if RUN_V4.exists() else 'MISSING'}")
tar_p = ROOT / "data_registry/images_v4/dataset.tar"
emit(f"V4 dataset.tar: {'OK ' + str(round(tar_p.stat().st_size/1e6, 2)) + ' MB' if tar_p.exists() else 'MISSING'}")
v1_dep = RUN_V1 / "09_deploy_demo"
emit(f"V1 09_deploy_demo: {sorted(f.name for f in v1_dep.iterdir()) if v1_dep.exists() else 'MISSING'}")

txt = "\n".join(out)
out_p = Path("/content/cell11b_extract.txt")
out_p.write_text(txt, encoding="utf-8")
emit_hdr = f"Saved {out_p} ({len(txt)} chars, {len(out)} lines)"
print(emit_hdr)
print(txt)
print(f"=== END_CELL11B ({len(txt)} chars) ===")


# # **`Cell 12 | EXP-09 & 09b: Calibrated Edge Benchmark, 19-Cond Stress Test, TorchScript Export, Leaf-Masked QC & Triage Bundle (T4 GPU)`**

# In[ ]:

# ==============================================================================
# Cell 12 | EXP-09 & 09b: Calibrated Edge Benchmark, 19-Cond Stress Test,
# TorchScript Export, Leaf-Masked QC, Triage Bundle & V1-vs-V4 Master Table
# Notebook: plb_phase2_images_v4_pipeline.ipynb
# Outputs : runs/images_v4/09_deploy_demo/  &  runs/images_v4/09b_alignment_edge_cal/
# Safety  : frozen_sensor/, data_registry/, runs/images_v1/, 01..08/, 09c/ READ-ONLY
# ==============================================================================
import os
import io
import gc
import json
import math
import time
import shutil
import hashlib
import tarfile
import warnings
import importlib.util
from pathlib import Path
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

# ---- Toggle here: False = 2 primary variants (~10-14 min); True = all 4 (~20-24 min) ----
STRESS_ALL_4 = False
BENCH_CPU_ITERS = 30
BENCH_GPU_ITERS = 80
N_BOOT = 2000
MC_TRIAGE = 200
SEED = 42

# ---- Drive mount (safe if already mounted) ----
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

import yaml
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageFilter
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import LeaveOneOut

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import timm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# ---- Workspace paths ----
ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
V4 = ROOT / "runs/images_v4"
V1 = ROOT / "runs/images_v1"
SENSOR_PQ = ROOT / "frozen_sensor/sensor_fusion_ready.parquet"
TAR_PATH = ROOT / "data_registry/images_v4/dataset.tar"
WORK_DIR = Path("/content/work_images_v4")

OUT9 = V4 / "09_deploy_demo"
OUT9B = V4 / "09b_alignment_edge_cal"
TS_DIR = OUT9 / "models_ts"
FIG_DIR = OUT9 / "figures"
CACHE_DIR = OUT9B / "stress_cache"
for d in [OUT9, OUT9B, TS_DIR, FIG_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

N_CLASSES = 5
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
EPS_PROB = 1e-6
T_DF_DEFAULT = 4.0
ALPHA_CONF = 0.10
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FAMILIES = [
    "brightness_shadow",
    "overexposure_glare",
    "gaussian_blur",
    "jpeg_compression",
    "white_balance_drift",
    "random_occlusion",
]
CONDITIONS = [("clean", 0, "clean")] + [(f, lv, f"{f}_L{lv}") for f in FAMILIES for lv in (1, 2, 3)]
C_GRID_EXT = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 1e6]
EXPECTED_SHA_PREFIX = "0ef013a4b62aa80d"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def stable_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)

def normalize_probs(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=np.float64), 1e-12, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def severity_to_cls(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    out = np.zeros_like(s, dtype=np.int64)
    out[(s > 0.0) & (s < 10.0)] = 1
    out[(s >= 10.0) & (s < 20.0)] = 2
    out[(s >= 20.0) & (s < 30.0)] = 3
    out[s >= 30.0] = 4
    return out

def safe_qwk(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(np.unique(y_true)) < 2 and len(np.unique(y_pred)) < 2:
        return 1.0 if np.array_equal(y_true, y_pred) else 0.0
    if np.all(y_true == y_true[0]) and np.all(y_pred == y_pred[0]):
        return 1.0 if y_true[0] == y_pred[0] else 0.0
    try:
        v = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
        return 0.0 if np.isnan(v) else v
    except Exception:
        return 0.0

def rps_ordinal(y_true: np.ndarray, P: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    P = normalize_probs(P)
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = (y_true[:, None] <= np.arange(N_CLASSES - 1)[None, :]).astype(np.float64)
    return float(np.mean(np.sum((cdf_p - cdf_y) ** 2, axis=1) / (N_CLASSES - 1)))

def ece_score(y_true: np.ndarray, P: np.ndarray, n_bins: int = 10) -> float:
    P = normalize_probs(P)
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    corr = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(ece)

def metrics_5cls(y_true: np.ndarray, P: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    P = normalize_probs(P)
    n = len(y_true)
    pred = P.argmax(axis=1)
    p_true = P[np.arange(n), y_true]
    nll = float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))
    y_oh = np.eye(N_CLASSES, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((P - y_oh) ** 2, axis=1)))
    rps = rps_ordinal(y_true, P)
    ece = ece_score(y_true, P, 10)
    # AURC on 1 - max_prob
    risk = (pred != y_true).astype(np.float64)
    unc = 1.0 - P.max(axis=1)
    order = np.argsort(unc, kind="mergesort")
    cum_risk = np.cumsum(risk[order]) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))
    qwk = safe_qwk(y_true, pred)
    mf1 = float(f1_score(y_true, pred, labels=list(range(N_CLASSES)), average="macro", zero_division=0))
    acc = float(np.mean(pred == y_true))
    c0_m = (y_true == 0)
    hfp = 100.0 * float(np.mean(pred[c0_m] >= 1)) if c0_m.any() else 0.0
    return {
        "n": int(n), "NLL": nll, "Brier": brier, "RPS": rps,
        "ECE_10": ece, "AURC": aurc, "QWK": qwk, "macro_F1": mf1,
        "acc": acc, "HFP_pct": hfp,
    }

def paired_boot_metric(y, P_a, P_b, key="NLL", n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    # Vectorized fast path for NLL / RPS
    if key == "NLL":
        la = -np.log(np.clip(normalize_probs(P_a)[np.arange(n), y], 1e-12, 1.0))
        lb = -np.log(np.clip(normalize_probs(P_b)[np.arange(n), y], 1e-12, 1.0))
        d = la - lb
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(axis=1)
        return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    elif key == "RPS":
        Pa, Pb = normalize_probs(P_a), normalize_probs(P_b)
        cy = (y[:, None] <= np.arange(N_CLASSES - 1)[None, :]).astype(np.float64)
        ra = np.sum((np.cumsum(Pa, axis=1)[:, :-1] - cy) ** 2, axis=1) / (N_CLASSES - 1)
        rb = np.sum((np.cumsum(Pb, axis=1)[:, :-1] - cy) ** 2, axis=1) / (N_CLASSES - 1)
        d = ra - rb
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(axis=1)
        return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    elif key == "QWK":
        pa = normalize_probs(P_a).argmax(axis=1)
        pb = normalize_probs(P_b).argmax(axis=1)
        pt = safe_qwk(y, pa) - safe_qwk(y, pb)
        boots = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            ii = rng.integers(0, n, size=n)
            boots[i] = safe_qwk(y[ii], pa[ii]) - safe_qwk(y[ii], pb[ii])
        return float(pt), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    raise ValueError(key)

def fuse_ipf_batch(P_vis: np.ndarray, W_sen: np.ndarray, p_clim_R: np.ndarray, R_given_C: np.ndarray, tol=1e-11, max_it=80):
    """Exact prior-corrected Bayesian IPF coupling matching EXP-04/EXP-08."""
    P_vis = normalize_probs(P_vis)
    W_sen = np.clip(np.asarray(W_sen, dtype=np.float64), 1e-12, 1.0)
    if W_sen.ndim == 1:
        W_sen = np.broadcast_to(W_sen[None, :], (len(P_vis), len(W_sen)))
    W_sen = W_sen / W_sen.sum(axis=1, keepdims=True)
    p_c = np.clip(np.asarray(p_clim_R, dtype=np.float64), 1e-12, 1.0)
    p_c = p_c / p_c.sum()
    M = np.clip(np.asarray(R_given_C, dtype=np.float64), 1e-12, 1.0)
    # Likelihood ratio from weather posterior: L(C) = sum_R (W(R)/p_clim(R)) * P(R|C)
    lr = (W_sen / p_c[None, :]) @ M  # (N, 5)
    out = normalize_probs(P_vis * np.clip(lr, 1e-12, 1e12))
    return out

def build_3tier_cost_matrix(lam: float, severe_mult: float = 1.0, scale: float = 1.0) -> np.ndarray:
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
    return scale * L

def bayes_opt_cost_vec(P: np.ndarray, y_true: np.ndarray, L_mat: np.ndarray):
    exp_loss = normalize_probs(P) @ L_mat.T
    acts = np.argmin(exp_loss, axis=1)
    realized = L_mat[acts, np.asarray(y_true, dtype=int)]
    return acts, realized

# ==============================================================================
# [1/8] ENVIRONMENT, CONTRACTS & LOCAL SSD EXTRACT
# ==============================================================================
print("=" * 84)
print(f"CELL 12 | EXP-09 & 09b SUITE | Device={DEVICE} | STRESS_ALL_4={STRESS_ALL_4}")
if torch.cuda.is_available():
    print(f"GPU={torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.2f}GB")
print(f"torch={torch.__version__} | timm={timm.__version__} | onnx={importlib.util.find_spec('onnx') is not None} | gradio={importlib.util.find_spec('gradio') is not None}")

cfg = yaml.safe_load((ROOT / "pipeline_config.yaml").read_text())
assert cfg.get("active_image_version") == "images_v4", f"Expected images_v4, got {cfg.get('active_image_version')}"

winner_info = json.loads((V4 / "02_visual_models/winner_info.json").read_text())
cal_r34 = json.loads((V4 / "03_calibration/calibration_params.json").read_text())
fus_sum = json.loads((V4 / "04_fusion/fusion_summary.json").read_text())
s6_sum = json.loads((V4 / "06_robustness_stress/stage6_summary.json").read_text())
s7_sum = json.loads((V4 / "07_backbone_ablation/stage7_summary.json").read_text())
s8_sum = json.loads((V4 / "08_monthly_fusion_utility/stage8_summary.json").read_text())

sha_map = {
    "S2": winner_info["dataset_sha256"],
    "S3": cal_r34["dataset_sha256"],
    "S4": fus_sum["dataset_sha256"],
    "S6": s6_sum["dataset_sha256"],
    "S7": s7_sum["dataset_sha256"],
    "S8_S3": s8_sum["upstream_hashes"]["S3"],
    "S8_S4": s8_sum["upstream_hashes"]["S4"],
    "S8_S6": s8_sum["upstream_hashes"]["S6"],
}
uniq_sha = set(sha_map.values())
assert len(uniq_sha) == 1, f"dataset_sha256 mismatch: {sha_map}"
DS_SHA = next(iter(uniq_sha))
assert DS_SHA.startswith(EXPECTED_SHA_PREFIX), f"Unexpected SHA prefix: {DS_SHA}"
sensor_sha = sha256_file(SENSOR_PQ)
assert sensor_sha == s8_sum["sensor_parquet_sha256"], "frozen_sensor SHA mismatch!"
print(f"[1/8] Contracts LOCKED | S2..S8 dataset_sha256={DS_SHA[:16]}... | sensor_sha={sensor_sha[:16]}...")

# Extract dataset.tar to local SSD (idempotent)
manifest_df = pd.read_csv(V4 / "01_manifest/image_manifest.csv")
assert len(manifest_df) == 643, f"Expected 643 manifest rows, got {len(manifest_df)}"
need_extract = not WORK_DIR.exists() or sum(1 for _ in WORK_DIR.rglob("*.png")) + sum(1 for _ in WORK_DIR.rglob("*.jpg")) < 643
if need_extract:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r:*") as tf:
        try:
            tf.extractall(WORK_DIR, filter="data")
        except TypeError:
            tf.extractall(WORK_DIR)
print(f"  Manifest rows={len(manifest_df)} | Splits={manifest_df['split'].value_counts().to_dict()}")
print(f"  Manifest cols={list(manifest_df.columns)}")

# Dynamic column & path resolver for dataset.tar
def find_col(df, candidates):
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in low:
            return low[cand.lower()]
    for c in df.columns:
        cl = c.lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c
    raise KeyError(f"Could not match {candidates} in {list(df.columns)}")

all_files_idx = {}
for p in WORK_DIR.rglob("*"):
    if p.is_file():
        rel = str(p.relative_to(WORK_DIR))
        all_files_idx[rel] = p
        all_files_idx[p.name] = all_files_idx.get(p.name, p)

def resolve_tar_path(val: str) -> Path:
    s = str(val).strip().lstrip("/")
    p_direct = WORK_DIR / s
    if p_direct.exists():
        return p_direct
    if s in all_files_idx:
        return all_files_idx[s]
    # Try matching tail suffix
    parts = Path(s).parts
    for k in range(1, len(parts)):
        tail = "/".join(parts[k:])
        if tail in all_files_idx:
            return all_files_idx[tail]
    bn = Path(s).name
    if bn in all_files_idx:
        return all_files_idx[bn]
    raise FileNotFoundError(f"Cannot resolve {val} inside {WORK_DIR}")

IMG_COL = find_col(manifest_df, ["rgb_rel", "image_path", "img_path", "rgb_path", "rel_image_path", "file_path", "rel_path"])
LEAF_COL = find_col(manifest_df, ["leaf_rel", "leaf_mask_path", "gt_leaf_path", "mask_leaf_path", "leaf_path"])
LES_COL = find_col(manifest_df, ["lesion_rel", "lesion_mask_path", "gt_lesion_path", "mask_lesion_path", "lesion_path"])
SGT_COL = find_col(manifest_df, ["s_gt", "severity_pct", "gt_severity_pct"])
IDX_COL = find_col(manifest_df, ["severity_idx", "class_idx", "y_idx"])
print(f"  Resolved paths: img={IMG_COL}, leaf={LEAF_COL}, lesion={LES_COL} | sample={resolve_tar_path(manifest_df[IMG_COL].iloc[0]).relative_to(WORK_DIR)}")

# Preload ALL 643 images + GT masks into RAM (~150 MB uncompressed at 256-384px)
sample_im = np.array(Image.open(resolve_tar_path(manifest_df[IMG_COL].iloc[0])).convert("RGB"))
print(f"  Native sample RGB shape: {sample_im.shape} | dtype={sample_im.dtype}")
IMG_CACHE = {}
LEAF_CACHE = {}
LES_CACHE = {}
for row in manifest_df.itertuples(index=False):
    rd = row._asdict()
    iid = rd["image_id"]
    IMG_CACHE[iid] = np.array(Image.open(resolve_tar_path(rd[IMG_COL])).convert("RGB"), dtype=np.uint8)
    lf = np.array(Image.open(resolve_tar_path(rd[LEAF_COL])).convert("L"), dtype=np.uint8)
    ls = np.array(Image.open(resolve_tar_path(rd[LES_COL])).convert("L"), dtype=np.uint8)
    LEAF_CACHE[iid] = (lf > 127).astype(np.uint8) if lf.max() > 1 else (lf > 0).astype(np.uint8)
    LES_CACHE[iid] = (ls > 127).astype(np.uint8) if ls.max() > 1 else (ls > 0).astype(np.uint8)

# Load upstream parquets
s2_df = pd.read_parquet(V4 / "02_visual_models/visual_preds_raw.parquet")
s3_df = pd.read_parquet(V4 / "03_calibration/visual_probs_calibrated.parquet")
s6_df = pd.read_parquet(V4 / "06_robustness_stress/stress_per_image_preds.parquet")
s7_df = pd.read_parquet(V4 / "07_backbone_ablation/visual_preds_raw_all.parquet")
s8_sweep = pd.read_csv(V4 / "08_monthly_fusion_utility/cost_utility_3tier_sweep.csv")
print(f"  Loaded s2={s2_df.shape}, s3={s3_df.shape}, s6={s6_df.shape}, s7={s7_df.shape}, s8_sweep={s8_sweep.shape}")
print(f"  s7 model identifiers: {[c for c in s7_df.columns if s7_df[c].dtype == 'object' and c not in {'image_id','split','severity_class','seg_pred_cls','coral_pred_cls'}]}")

# Identify Stage 7 ensemble subset names cleanly
s7_obj_cols = [c for c in s7_df.columns if c in {"backbone", "variant", "model_arch", "seed_tag", "model_name"}]
print("  s7 unique combos:", s7_df[s7_obj_cols].drop_duplicates().to_dict("records")[:20])

# ==============================================================================
# [2/8] EXACT MODEL ARCHITECTURES (strict=True) & PARITY GATE
# ==============================================================================
print("\n[2/8] Verifying exact strict=True model classes & Clean 4x TTA parity ...")

class ConvBNReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, drop: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_c: int, skip_c: int, out_c: int, drop: float = 0.0):
        super().__init__()
        self.conv = ConvBNReLU(in_c + skip_c, out_c, drop=drop)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))

class MultiTaskUNetResNet34(nn.Module):
    def __init__(self, use_coral: bool = False, pretrained: bool = False):
        super().__init__()
        self.use_coral = use_coral
        enc = tvm.resnet34(weights=None)
        self.enc0 = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.enc1 = enc.layer1
        self.enc2 = enc.layer2
        self.enc3 = enc.layer3
        self.enc4 = enc.layer4
        self.up4 = UpBlock(512, 256, 256, drop=0.05)
        self.up3 = UpBlock(256, 128, 128, drop=0.05)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 48)
        self.final_up = nn.Sequential(
            ConvBNReLU(48, 32),
            nn.Conv2d(32, 2, kernel_size=1),
        )
        if self.use_coral:
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(512 * 2, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.tensor([1.0, 0.2, -0.5, -1.2], dtype=torch.float32))

    def forward(self, x):
        H, W = x.shape[-2:]
        c1 = self.enc0(x)
        c2 = self.enc1(self.pool(c1))
        c3 = self.enc2(c2)
        c4 = self.enc3(c3)
        c5 = self.enc4(c4)
        d4 = self.up4(c5, c4)
        d3 = self.up3(d4, c3)
        d2 = self.up2(d3, c2)
        d1 = self.up1(d2, c1)
        d0 = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)
        seg_logits = self.final_up(d0)
        if self.use_coral:
            gap = c5.mean(dim=(-2, -1))
            gmp = c5.amax(dim=(-2, -1))
            cl = self.coral_mlp(torch.cat([gap, gmp], dim=1)) + self.coral_bias[None, :]
            return seg_logits, cl
        return seg_logits, None

class MultiTaskUNetTimmV4(nn.Module):
    """Exact images_v4 EXP-07 architecture matching up_blocks.* + final_up.* state_dicts."""
    def __init__(self, backbone_name: str, dec_widths: list, use_coral: bool = False, upsample_before_final: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_coral = use_coral
        self.upsample_before_final = upsample_before_final
        self.encoder = timm.create_model(backbone_name, pretrained=False, features_only=True)
        self.enc_channels = list(self.encoder.feature_info.channels())
        self.up_blocks = nn.ModuleList()
        cur_ch = self.enc_channels[-1]
        for i, out_ch in enumerate(dec_widths):
            skip_ch = self.enc_channels[-(i + 2)]
            self.up_blocks.append(UpBlock(cur_ch, skip_ch, out_ch))
            cur_ch = out_ch
        self.final_up = nn.Sequential(
            ConvBNReLU(cur_ch, 32),
            nn.Conv2d(32, 2, kernel_size=1),
        )
        if self.use_coral:
            c_last = self.enc_channels[-1]
            self.coral_mlp = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(2 * c_last, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(128, 1, bias=False),
            )
            self.coral_bias = nn.Parameter(torch.linspace(1.0, -1.0, 4))

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.encoder(x)
        # Ensure NCHW
        out_f = []
        for f, ec in zip(feats, self.enc_channels):
            if f.ndim == 4 and f.shape[1] != ec and f.shape[-1] == ec:
                f = f.permute(0, 3, 1, 2).contiguous()
            out_f.append(f)
        d = out_f[-1]
        for i, up in enumerate(self.up_blocks):
            d = up(d, out_f[-(i + 2)])
        if self.upsample_before_final:
            d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
            seg_logits = self.final_up(d)
        else:
            seg_logits = self.final_up(d)
            if seg_logits.shape[-2:] != (H, W):
                seg_logits = F.interpolate(seg_logits, size=(H, W), mode="bilinear", align_corners=False)
        if self.use_coral:
            el = out_f[-1]
            gap = el.mean(dim=(-2, -1))
            gmp = el.amax(dim=(-2, -1))
            cl = self.coral_mlp(torch.cat([gap, gmp], dim=1)) + self.coral_bias[None, :]
            return seg_logits, cl
        return seg_logits, None

class SegExportOnly(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        out = self.inner(x)
        return out[0] if isinstance(out, (tuple, list)) else out

def load_ckpt_model(ckpt_path: Path, upsample_before_final: bool = True, device=DEVICE):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    if "backbone" in ckpt:
        m = MultiTaskUNetTimmV4(
            backbone_name=ckpt["backbone"],
            dec_widths=list(ckpt["dec_widths"]),
            use_coral=bool(ckpt["use_coral"]),
            upsample_before_final=upsample_before_final,
        )
    else:
        m = MultiTaskUNetResNet34(use_coral=bool(ckpt["use_coral"]), pretrained=False)
    m.load_state_dict(sd, strict=True)
    m.eval().to(device)
    return m, ckpt

def img_to_tensor(img_u8: np.ndarray, size: int) -> torch.Tensor:
    if img_u8.shape[0] != size or img_u8.shape[1] != size:
        img_u8 = cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_LINEAR)
    arr = (img_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))

def compute_seg_stats_from_probs(leaf_p: np.ndarray, les_p: np.ndarray, gt_leaf: np.ndarray, gt_les: np.ndarray):
    # Resize GT masks if needed for Dice computation
    H, W = leaf_p.shape
    if gt_leaf.shape != (H, W):
        gt_leaf = cv2.resize(gt_leaf, (W, H), interpolation=cv2.INTER_NEAREST)
        gt_les = cv2.resize(gt_les, (W, H), interpolation=cv2.INTER_NEAREST)
    lf_pred = leaf_p >= 0.5
    ls_pred = lf_pred & (les_p >= 0.5)
    lf_area = int(lf_pred.sum())
    ls_area = int(ls_pred.sum())
    s_pred = 100.0 * ls_area / max(lf_area, 1) if lf_area > 0 else 0.0
    s_lo = 100.0 * int((lf_pred & (les_p >= 0.65)).sum()) / max(lf_area, 1) if lf_area > 0 else 0.0
    s_hi = 100.0 * int((lf_pred & (les_p >= 0.35)).sum()) / max(lf_area, 1) if lf_area > 0 else 0.0
    s_soft = 100.0 * float(les_p[lf_pred].sum()) / max(lf_area, 1) if lf_area > 0 else 0.0
    u_thresh = 0.5 * abs(s_hi - s_lo)
    maxp_in = float(les_p[lf_pred].max()) if lf_area > 0 else 0.0

    lf_gt = gt_leaf > 0
    ls_gt = gt_les > 0
    lf_den = int(lf_pred.sum() + lf_gt.sum())
    lf_dice = (2.0 * int((lf_pred & lf_gt).sum()) / lf_den) if lf_den > 0 else 1.0
    gt_dis = bool(ls_gt.sum() > 0)
    if gt_dis:
        ls_den = int(ls_pred.sum() + ls_gt.sum())
        ls_dice_dis = (2.0 * int((ls_pred & ls_gt).sum()) / ls_den) if ls_den > 0 else 0.0
    else:
        ls_dice_dis = np.nan
    return {
        "s_pred": s_pred, "s_soft": s_soft, "s_lo_t065": s_lo, "s_hi_t035": s_hi,
        "u_thresh": u_thresh, "lesion_max_prob_in_leaf": maxp_in,
        "leaf_dice": lf_dice, "lesion_dice_diseased": ls_dice_dis,
        "leaf_area_pred_px": lf_area,
    }

@torch.no_grad()
def predict_ensemble_4xtta(models: list, img_list: list, gt_leaf_list: list, gt_les_list: list, size: int, bs: int = 16, use_amp: bool = True):
    """Exact pixel-level 3-seed x 4x flip TTA ensemble returning per-image DataFrame."""
    n = len(img_list)
    x_all = torch.stack([img_to_tensor(im, size) for im in img_list], dim=0)
    # Accumulate pixel probs in float32 CPU memory (fast for n=193)
    lf_sum = np.zeros((n, size, size), dtype=np.float32)
    ls_sum = np.zeros((n, size, size), dtype=np.float32)
    s_per_seed = np.zeros((len(models), n), dtype=np.float32)

    flips = [
        lambda t: t,
        lambda t: torch.flip(t, dims=[3]),
        lambda t: torch.flip(t, dims=[2]),
        lambda t: torch.flip(t, dims=[2, 3]),
    ]
    unflips = [
        lambda t: t,
        lambda t: torch.flip(t, dims=[3]),
        lambda t: torch.flip(t, dims=[2]),
        lambda t: torch.flip(t, dims=[2, 3]),
    ]

    amp_on = bool(use_amp and DEVICE.type == "cuda")
    for mi, m in enumerate(models):
        for start in range(0, n, bs):
            xb = x_all[start:start+bs].to(DEVICE, non_blocking=True)
            pb_acc = None
            for fl, ufl in zip(flips, unflips):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                    logits, _ = m(fl(xb))
                probs = ufl(torch.sigmoid(logits.float()))
                pb_acc = probs if pb_acc is None else (pb_acc + probs)
            pb = (pb_acc / 4.0).cpu().numpy()
            lf_sum[start:start+bs] += pb[:, 0]
            ls_sum[start:start+bs] += pb[:, 1]
            # Per-seed severity for u_ens
            for j in range(pb.shape[0]):
                lf_m = pb[j, 0] >= 0.5
                fa = int(lf_m.sum())
                s_per_seed[mi, start + j] = 100.0 * int((lf_m & (pb[j, 1] >= 0.5)).sum()) / max(fa, 1) if fa > 0 else 0.0

    lf_mean = lf_sum / len(models)
    ls_mean = ls_sum / len(models)
    rows = []
    for i in range(n):
        d = compute_seg_stats_from_probs(lf_mean[i], ls_mean[i], gt_leaf_list[i], gt_les_list[i])
        d["s_seed_std"] = float(s_per_seed[:, i].std(ddof=0))
        d["seg_pred_idx"] = int(severity_to_cls(np.array([d["s_pred"]]))[0])
        rows.append(d)
    return pd.DataFrame(rows), lf_mean

# Determine exact EVAL_SIZE by checking R34 V2_SegCORAL s42/102/202 parity vs s3
r34_paths = [V4 / f"02_visual_models/models/V2_SegCORAL_s{sd}/best.pt" for sd in [42, 102, 202]]
r34_models = [load_ckpt_model(p, device=DEVICE)[0] for p in r34_paths]
probe_df = s3_df[s3_df["split"] == "valid"].head(12).reset_index(drop=True)
probe_imgs = [IMG_CACHE[iid] for iid in probe_df["image_id"]]
probe_glf = [LEAF_CACHE[iid] for iid in probe_df["image_id"]]
probe_gls = [LES_CACHE[iid] for iid in probe_df["image_id"]]

EVAL_SIZE = None
best_ds = 1e9
for cand_sz in [sample_im.shape[0], 256, 384, 512]:
    if cand_sz <= 0:
        continue
    if cand_sz in [256, 384, 512] and cand_sz == sample_im.shape[0] and EVAL_SIZE is not None:
        continue
    pr, _ = predict_ensemble_4xtta(r34_models, probe_imgs, probe_glf, probe_gls, size=cand_sz, bs=12, use_amp=False)
    ds = float(np.mean(np.abs(pr["s_pred"].values - probe_df["s_pred"].values)))
    print(f"  R34 size probe {cand_sz}px -> mean|dS|={ds:.6f} pp")
    if ds < best_ds:
        best_ds, EVAL_SIZE = ds, cand_sz
    if ds < 0.01:
        break
assert best_ds < 0.05, f"R34 parity probe failed! best mean|dS|={best_ds:.4f} pp"
print(f"  LOCKED EVAL_SIZE={EVAL_SIZE}px | R34 3-seed strict=True parity mean|dS|={best_ds:.6f} pp")

# Free R34 temporarily after checking key counts
del r34_models
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Verify TimmV4 upsample placement (before vs after final_up) on MBV3_SegOnly
def get_s7_ens_df(backbone: str, variant: str):
    # Flexible lookup across Stage 7 schema
    sub = s7_df.copy()
    if "backbone" in sub.columns:
        sub = sub[sub["backbone"] == backbone]
    if "variant" in sub.columns:
        sub = sub[sub["variant"] == variant]
    if "model_arch" in sub.columns and len(sub) == 0:
        sub = s7_df[s7_df["model_arch"].str.contains(backbone) & s7_df["model_arch"].str.contains(variant)]
    if "seed_tag" in sub.columns:
        ens_tags = [t for t in sub["seed_tag"].unique() if "ens" in str(t).lower() or "3seed" in str(t).lower()]
        if ens_tags:
            sub = sub[sub["seed_tag"] == ens_tags[0]]
    return sub.reset_index(drop=True)

mbv3_ref = get_s7_ens_df("mobilenetv3_large_100", "SegOnly")
assert len(mbv3_ref) == 193 and set(mbv3_ref["split"]) == {"valid", "test"}, (
    f"Expected 193 valid+test MBV3_SegOnly rows in s7, got {len(mbv3_ref)} "
    f"(splits={mbv3_ref['split'].value_counts().to_dict()})"
)

mbv3_probe = mbv3_ref[mbv3_ref["split"] == "valid"].head(12).reset_index(drop=True)
mbv3_p_imgs = [IMG_CACHE[iid] for iid in mbv3_probe["image_id"]]
mbv3_p_glf = [LEAF_CACHE[iid] for iid in mbv3_probe["image_id"]]
mbv3_p_gls = [LES_CACHE[iid] for iid in mbv3_probe["image_id"]]

TIMM_UPSAMPLE_BEFORE = True
best_tds = 1e9
for flag in [True, False]:
    ms = [load_ckpt_model(V4 / f"07_backbone_ablation/models/mobilenetv3_large_100_SegOnly_s{sd}/best.pt", upsample_before_final=flag)[0] for sd in [42, 102, 202]]
    pr, _ = predict_ensemble_4xtta(ms, mbv3_p_imgs, mbv3_p_glf, mbv3_p_gls, size=EVAL_SIZE, bs=12, use_amp=False)
    ds = float(np.mean(np.abs(pr["s_pred"].values - mbv3_probe["s_pred"].values)))
    print(f"  MBV3_SegOnly strict=True (upsample_before={flag}) -> mean|dS|={ds:.6f} pp")
    del ms
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if ds < best_tds:
        best_tds, TIMM_UPSAMPLE_BEFORE = ds, flag
    if ds < 0.02:
        break
assert best_tds < 0.10, f"MBV3_SegOnly parity failed: mean|dS|={best_tds:.4f} pp"
print(f"  LOCKED TIMM_UPSAMPLE_BEFORE={TIMM_UPSAMPLE_BEFORE} (mean|dS|={best_tds:.6f} pp)")

# ==============================================================================
# [3/8] EXACT M4_ZI_HeteroThresh_T4 REPRODUCTION + STAGE 9b CALIBRATION
# ==============================================================================
print("\n[3/8] Exact M4_ZI_HeteroThresh_T4 reproduction & Stage 9b Edge Calibration ...")

def predict_hurdle(h_params: dict, df_sub: pd.DataFrame) -> np.ndarray:
    x = df_sub["lesion_max_prob_in_leaf"].to_numpy(dtype=np.float64)
    logits = h_params["w"] * (x - 0.5) + h_params["b"]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

def fit_best_hurdle_loo(df_val: pd.DataFrame, c_grid=C_GRID_EXT) -> dict:
    X = (df_val["lesion_max_prob_in_leaf"].to_numpy(dtype=np.float64) - 0.5)[:, None]
    y = df_val["gt_diseased"].astype(int).to_numpy()
    loo = LeaveOneOut()
    best_nll = 1e18
    best_c = None
    best_oof = None
    for C in c_grid:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in loo.split(X):
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        nll = float(-np.mean(y * np.log(np.clip(oof, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1.0 - oof, 1e-12, 1.0))))
        if nll < best_nll - 1e-12:
            best_nll, best_c, best_oof = nll, float(C), oof.copy()
    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000)
    clf.fit(X, y)
    return {
        "kind": "logit_maxp",
        "C": best_c,
        "w": float(clf.coef_[0, 0]),
        "b": float(clf.intercept_[0]),
        "loo_binary_nll": best_nll,
        "at_ceiling": bool(best_c >= max(c_grid)),
        "oof_p_dis": best_oof,
    }

def compute_mu_sig_ht(df_sub: pd.DataFrame, theta: np.ndarray):
    s = df_sub["s_pred"].to_numpy(dtype=np.float64)
    ut = df_sub["u_thresh"].to_numpy(dtype=np.float64)
    sig0 = math.exp(float(np.clip(theta[0], -5.0, 4.0)))
    a = math.exp(float(np.clip(theta[1], -6.0, 4.0)))
    return s, np.sqrt(sig0 ** 2 + (a * ut) ** 2)

def cond_probs_from_cdf_t(mu: np.ndarray, sig: np.ndarray, t_df: float = T_DF_DEFAULT) -> np.ndarray:
    sig = np.clip(sig, 1e-3, 100.0)
    def cdf_fn(val):
        return stats.t.cdf((val - mu) / sig, df=t_df)
    c0 = cdf_fn(0.0)
    den = np.maximum(1.0 - c0, 1e-12)
    q1 = np.maximum(0.0, cdf_fn(10.0) - c0) / den
    q2 = np.maximum(0.0, cdf_fn(20.0) - cdf_fn(10.0)) / den
    q3 = np.maximum(0.0, cdf_fn(30.0) - cdf_fn(20.0)) / den
    q4 = np.maximum(0.0, 1.0 - cdf_fn(30.0)) / den
    Q = np.clip(np.stack([q1, q2, q3, q4], axis=1), 1e-12, 1.0)
    return Q / Q.sum(axis=1, keepdims=True)

def combine_hurdle_cond(p_dis: np.ndarray, Q: np.ndarray) -> np.ndarray:
    pd_c = np.clip(p_dis, EPS_PROB, 1.0 - EPS_PROB)[:, None]
    return normalize_probs(np.concatenate([1.0 - pd_c, pd_c * Q], axis=1))

def fit_cond_hetero_t(df_fit: pd.DataFrame, reg: float = 1e-4, t_df: float = T_DF_DEFAULT) -> np.ndarray:
    sub = df_fit[df_fit["gt_diseased"].astype(bool)].copy()
    yk = sub["severity_idx"].to_numpy(dtype=int) - 1
    def obj(th):
        mu, sig = compute_mu_sig_ht(sub, th)
        Q = cond_probs_from_cdf_t(mu, sig, t_df=t_df)
        nll = -np.mean(np.log(np.clip(Q[np.arange(len(yk)), yk], 1e-12, 1.0)))
        return float(nll + reg * np.sum(th ** 2))
    res = minimize(obj, x0=np.array([math.log(0.6), math.log(1.0)]), method="L-BFGS-B", bounds=[(-5.0, 4.0), (-6.0, 4.0)])
    return res.x.astype(np.float64)

def apply_m4(df_sub: pd.DataFrame, h_params: dict, theta: np.ndarray, q_hat: float, sig_floor: float = 0.05, t_df: float = T_DF_DEFAULT):
    p_dis = predict_hurdle(h_params, df_sub)
    mu, sig = compute_mu_sig_ht(df_sub, theta)
    Q = cond_probs_from_cdf_t(mu, sig, t_df=t_df)
    P = combine_hurdle_cond(p_dis, Q)
    half = q_hat * np.maximum(sig, sig_floor)
    lo = np.maximum(0.0, mu - half)
    hi = np.minimum(100.0, mu + half)
    return P, p_dis, mu, sig, lo, hi

# Verify exact reproduction on R34 s3 (locks exact L2 reg & conformal sig_floor!)
s3_val = s3_df[s3_df["split"] == "valid"].sort_values("image_id").reset_index(drop=True)
s3_tst = s3_df[s3_df["split"] == "test"].sort_values("image_id").reset_index(drop=True)
r34_h_ref = cal_r34["hurdle_params"]
r34_th_ref = np.array(cal_r34["cond_theta_raw"], dtype=np.float64)
r34_q_ref = float(cal_r34["conformal_q_hat"])

r34_h_fit = fit_best_hurdle_loo(s3_val, C_GRID_EXT)
best_reg, best_dth = 0.0, 1e9
for reg_c in [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 1e-2]:
    th_c = fit_cond_hetero_t(s3_val, reg=reg_c, t_df=T_DF_DEFAULT)
    dth = float(np.max(np.abs(th_c - r34_th_ref)))
    if dth < best_dth:
        best_dth, best_reg = dth, reg_c
LOCKED_REG = best_reg

# Verify conformal q_hat formula (LOO vs in-sample + sig_floor)
s3_val_dis = s3_val[s3_val["gt_diseased"].astype(bool)].reset_index(drop=True)
mu_vd, sig_vd = compute_mu_sig_ht(s3_val_dis, r34_th_ref)
best_sf, best_dq = 0.05, 1e9
for sf in [1e-3, 0.01, 0.05, 0.1, 0.25]:
    sc = np.abs(s3_val_dis["s_gt"].to_numpy(dtype=np.float64) - mu_vd) / np.maximum(sig_vd, sf)
    k = min(len(sc), int(math.ceil((len(sc) + 1) * (1.0 - ALPHA_CONF))))
    q_cand = float(np.sort(sc)[k - 1])
    if abs(q_cand - r34_q_ref) < best_dq:
        best_dq, best_sf = abs(q_cand - r34_q_ref), sf
# Also check LOO scores if in-sample wasn't close
USE_LOO_CONFORMAL = False
if best_dq > 0.05:
    sc_loo = np.zeros(len(s3_val_dis), dtype=np.float64)
    for i in range(len(s3_val_dis)):
        tr = s3_val_dis.drop(index=i)
        th_i = fit_cond_hetero_t(tr, reg=LOCKED_REG, t_df=T_DF_DEFAULT)
        mui, sigi = compute_mu_sig_ht(s3_val_dis.iloc[[i]], th_i)
        sc_loo[i] = abs(float(s3_val_dis.iloc[i]["s_gt"]) - float(mui[0])) / max(float(sigi[0]), best_sf)
    k = min(len(sc_loo), int(math.ceil((len(sc_loo) + 1) * (1.0 - ALPHA_CONF))))
    q_loo = float(np.sort(sc_loo)[k - 1])
    if abs(q_loo - r34_q_ref) < best_dq:
        USE_LOO_CONFORMAL = True
        best_dq = abs(q_loo - r34_q_ref)

P_r34_chk, _, _, _, _, _ = apply_m4(s3_tst, r34_h_ref, r34_th_ref, r34_q_ref, sig_floor=best_sf)
max_dp_r34 = float(np.max(np.abs(P_r34_chk - s3_tst[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64))))
print(f"  R34 Parity Check: reg={LOCKED_REG} (max|dtheta|={best_dth:.5f}) | sig_floor={best_sf} loo_conf={USE_LOO_CONFORMAL} (|dq|={best_dq:.4f}) | max|dP|={max_dp_r34:.2e}")
print(f"  R34 Hurdle ref (C={r34_h_ref['C']}, w={r34_h_ref['w']:.4f}, b={r34_h_ref['b']:.4f}) vs fit (C={r34_h_fit['C']}, w={r34_h_fit['w']:.4f}, b={r34_h_fit['b']:.4f}, loo_nll={r34_h_fit['loo_binary_nll']:.5f})")
assert max_dp_r34 < 1e-4, f"R34 M4 probability parity failed: {max_dp_r34}"

def fit_m4_full(df_all: pd.DataFrame, name: str):
    df = df_all.copy()
    if "u_thresh" not in df.columns:
        df["u_thresh"] = 0.5 * np.abs(df["s_hi_t035"].to_numpy(dtype=np.float64) - df["s_lo_t065"].to_numpy(dtype=np.float64))
    val = df[df["split"] == "valid"].sort_values("image_id").reset_index(drop=True)
    tst = df[df["split"] == "test"].sort_values("image_id").reset_index(drop=True)
    h_fit = fit_best_hurdle_loo(val, C_GRID_EXT)
    th_fit = fit_cond_hetero_t(val, reg=LOCKED_REG, t_df=T_DF_DEFAULT)
    val_dis = val[val["gt_diseased"].astype(bool)].reset_index(drop=True)
    if USE_LOO_CONFORMAL:
        sc = np.zeros(len(val_dis), dtype=np.float64)
        for i in range(len(val_dis)):
            th_i = fit_cond_hetero_t(val_dis.drop(index=i), reg=LOCKED_REG, t_df=T_DF_DEFAULT)
            mui, sigi = compute_mu_sig_ht(val_dis.iloc[[i]], th_i)
            sc[i] = abs(float(val_dis.iloc[i]["s_gt"]) - float(mui[0])) / max(float(sigi[0]), best_sf)
    else:
        mu_vd, sig_vd = compute_mu_sig_ht(val_dis, th_fit)
        sc = np.abs(val_dis["s_gt"].to_numpy(dtype=np.float64) - mu_vd) / np.maximum(sig_vd, best_sf)
    k = min(len(sc), int(math.ceil((len(sc) + 1) * (1.0 - ALPHA_CONF))))
    q_hat = float(np.sort(sc)[k - 1])

    # Apply to Test (locked, zero leakage)
    P_t, pd_t, mu_t, sig_t, lo_t, hi_t = apply_m4(tst, h_fit, th_fit, q_hat, sig_floor=best_sf)
    y_t = tst["severity_idx"].to_numpy(dtype=int)
    s_t = tst["s_gt"].to_numpy(dtype=np.float64)
    dis_t = tst["gt_diseased"].astype(bool).to_numpy()
    m_t = metrics_5cls(y_t, P_t)
    m_seg_qwk = safe_qwk(y_t, tst["seg_pred_idx"].to_numpy(dtype=int))
    cov_dis = float(np.mean((s_t[dis_t] >= lo_t[dis_t]) & (s_t[dis_t] <= hi_t[dis_t])))
    wid_dis = float(np.mean(hi_t[dis_t] - lo_t[dis_t]))
    cov_all = float(np.mean((s_t >= lo_t) & (s_t <= hi_t)))
    wid_all = float(np.mean(hi_t - lo_t))
    mae_pp = float(np.mean(np.abs(tst["s_pred"].to_numpy(dtype=np.float64) - s_t)))
    dis_dice = float(tst.loc[dis_t, "lesion_dice_diseased"].mean())
    c0_m = (y_t == 0)
    hfp_seg = 100.0 * float(np.mean(tst["seg_pred_idx"].to_numpy(dtype=int)[c0_m] >= 1))

    params = {
        "name": name,
        "hurdle_params": {k: v for k, v in h_fit.items() if k != "oof_p_dis"},
        "cond_theta_raw": th_fit.tolist(),
        "conformal_q_hat": q_hat,
        "conformal_sig_floor": best_sf,
        "conformal_loo": USE_LOO_CONFORMAL,
        "cond_reg": LOCKED_REG,
        "t_df": T_DF_DEFAULT,
    }
    test_out = tst[["image_id", "split", "s_gt", "severity_idx", "gt_diseased", "s_pred", "u_thresh", "lesion_max_prob_in_leaf", "seg_pred_idx", "lesion_dice_diseased"]].copy()
    for c in range(N_CLASSES):
        test_out[f"p_cal_c{c}"] = P_t[:, c]
    test_out["p_dis_pred"] = pd_t
    test_out["sigma_pred"] = sig_t
    test_out["interval_lo90"] = lo_t
    test_out["interval_hi90"] = hi_t
    test_out["pred_idx_cal"] = P_t.argmax(axis=1)

    row = {
        "model": name, "n_test": len(tst),
        "C_loo": h_fit["C"], "C_at_ceiling": h_fit["at_ceiling"], "loo_bin_nll": round(h_fit["loo_binary_nll"], 6),
        "w": round(h_fit["w"], 4), "b": round(h_fit["b"], 4), "q_hat": round(q_hat, 4),
        "NLL_m4": round(m_t["NLL"], 5), "Brier": round(m_t["Brier"], 5), "RPS": round(m_t["RPS"], 5),
        "ECE_10": round(m_t["ECE_10"], 5), "AURC": round(m_t["AURC"], 5),
        "QWK_seg": round(m_seg_qwk, 4), "QWK_m4": round(m_t["QWK"], 4),
        "macro_F1_m4": round(m_t["macro_F1"], 4), "Sev_MAE_pp": round(mae_pp, 4),
        "DisDice": round(dis_dice, 4), "HFP_seg_pct": round(hfp_seg, 2), "HFP_m4_pct": round(m_t["HFP_pct"], 2),
        "Conf90_Cov_Dis": round(cov_dis, 4), "Conf90_Width_Dis_pp": round(wid_dis, 3),
        "Conf90_Cov_All": round(cov_all, 4), "Conf90_Width_All_pp": round(wid_all, 3),
    }
    return params, test_out, row

edge_specs = [
    ("MBV3_SegOnly", "mobilenetv3_large_100", "SegOnly"),
    ("MBV3_SegCORAL", "mobilenetv3_large_100", "SegCORAL"),
    ("ConvNeXt_SegOnly", "convnext_tiny", "SegOnly"),
    ("ConvNeXt_SegCORAL", "convnext_tiny", "SegCORAL"),
]
CAL_PARAMS_ALL = {"R34_V2_SegCORAL": {"name": "R34_V2_SegCORAL", "hurdle_params": r34_h_ref, "cond_theta_raw": r34_th_ref.tolist(), "conformal_q_hat": r34_q_ref, "conformal_sig_floor": best_sf, "conformal_loo": USE_LOO_CONFORMAL, "cond_reg": LOCKED_REG, "t_df": T_DF_DEFAULT}}
TEST_PROBS_ALL = {"R34_V2_SegCORAL": s3_tst}

y_r34 = s3_tst["severity_idx"].to_numpy(dtype=int)
P_r34 = s3_tst[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
m_r34 = metrics_5cls(y_r34, P_r34)
dis_r34 = s3_tst["gt_diseased"].astype(bool).to_numpy()
edge_rows = [{
    "model": "R34_V2_SegCORAL", "n_test": len(s3_tst),
    "C_loo": r34_h_ref["C"], "C_at_ceiling": False, "loo_bin_nll": np.nan,
    "w": round(r34_h_ref["w"], 4), "b": round(r34_h_ref["b"], 4), "q_hat": round(r34_q_ref, 4),
    "NLL_m4": round(m_r34["NLL"], 5), "Brier": round(m_r34["Brier"], 5), "RPS": round(m_r34["RPS"], 5),
    "ECE_10": round(m_r34["ECE_10"], 5), "AURC": round(m_r34["AURC"], 5),
    "QWK_seg": round(safe_qwk(y_r34, s3_tst["seg_pred_idx"].to_numpy(dtype=int)), 4),
    "QWK_m4": round(m_r34["QWK"], 4), "macro_F1_m4": round(m_r34["macro_F1"], 4),
    "Sev_MAE_pp": round(float(np.mean(np.abs(s3_tst["s_pred"].values - s3_tst["s_gt"].values))), 4),
    "DisDice": round(float(s3_tst.loc[dis_r34, "lesion_dice_diseased"].mean()), 4),
    "HFP_seg_pct": round(100.0 * float(np.mean(s3_tst["seg_pred_idx"].values[y_r34 == 0] >= 1)), 2),
    "HFP_m4_pct": round(m_r34["HFP_pct"], 2),
    "Conf90_Cov_Dis": round(float(np.mean((s3_tst["s_gt"].values[dis_r34] >= s3_tst["interval_lo90"].values[dis_r34]) & (s3_tst["s_gt"].values[dis_r34] <= s3_tst["interval_hi90"].values[dis_r34]))), 4),
    "Conf90_Width_Dis_pp": round(float(np.mean(s3_tst["interval_hi90"].values[dis_r34] - s3_tst["interval_lo90"].values[dis_r34])), 3),
    "Conf90_Cov_All": round(float(np.mean((s3_tst["s_gt"].values >= s3_tst["interval_lo90"].values) & (s3_tst["s_gt"].values <= s3_tst["interval_hi90"].values))), 4),
    "Conf90_Width_All_pp": round(float(np.mean(s3_tst["interval_hi90"].values - s3_tst["interval_lo90"].values)), 3),
}]

for nm, bb, var in edge_specs:
    sub_df = get_s7_ens_df(bb, var)
    pr, tst_df, rw = fit_m4_full(sub_df, nm)
    CAL_PARAMS_ALL[nm] = pr
    TEST_PROBS_ALL[nm] = tst_df
    edge_rows.append(rw)
    tst_df.to_parquet(OUT9B / f"{nm}_test_calibrated.parquet", index=False)

edge_cmp = pd.DataFrame(edge_rows)
edge_cmp.to_csv(OUT9B / "edge_calibration_comparison.csv", index=False)
(OUT9B / "mbv3_convnext_m4_calibration_params.json").write_text(json.dumps(CAL_PARAMS_ALL, indent=2))
print(edge_cmp[["model", "C_loo", "C_at_ceiling", "NLL_m4", "RPS", "QWK_seg", "QWK_m4", "HFP_m4_pct", "Conf90_Cov_Dis", "Conf90_Width_Dis_pp"]].to_string(index=False))

# Paired bootstrap head-to-head
boot_pairs = [
    ("MBV3_SegOnly", "R34_V2_SegCORAL"),
    ("ConvNeXt_SegCORAL", "R34_V2_SegCORAL"),
    ("ConvNeXt_SegOnly", "R34_V2_SegCORAL"),
    ("MBV3_SegCORAL", "MBV3_SegOnly"),
    ("ConvNeXt_SegCORAL", "ConvNeXt_SegOnly"),
]
boot_rows = []
for a, b in boot_pairs:
    Pa = TEST_PROBS_ALL[a][[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
    Pb = TEST_PROBS_ALL[b][[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
    dn, nlo, nhi = paired_boot_metric(y_r34, Pa, Pb, "NLL", N_BOOT, SEED)
    dr, rlo, rhi = paired_boot_metric(y_r34, Pa, Pb, "RPS", N_BOOT, SEED)
    dq, qlo, qhi = paired_boot_metric(y_r34, Pa, Pb, "QWK", N_BOOT, SEED)
    boot_rows.append({"A_minus_B": f"{a} - {b}", "dNLL": round(dn, 5), "dNLL_CI95": f"[{nlo:.5f}, {nhi:.5f}]", "dRPS": round(dr, 5), "dRPS_CI95": f"[{rlo:.5f}, {rhi:.5f}]", "dQWK": round(dq, 5), "dQWK_CI95": f"[{qlo:.5f}, {qhi:.5f}]"})
boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv(OUT9B / "edge_paired_bootstrap.csv", index=False)
print("\nPaired Bootstrap (Locked Test n=97):")
print(boot_df.to_string(index=False))

# ==============================================================================
# [4/8] 19-CONDITION STRESS TEST + EXP-08 COST MATRIX & FIXED TRIAGE AUDIT
# ==============================================================================
print("\n[4/8] Running 19-Condition Stress Test (T4 GPU, crash-safe cache) & Cost/Triage Audit ...")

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

# Locked test cohort (n=97) for fast, honest robustness comparisons
tst_meta = manifest_df[manifest_df["split"] == "test"].sort_values("image_id").reset_index(drop=True)
tst_ids = list(tst_meta["image_id"])
tst_glf = [LEAF_CACHE[iid] for iid in tst_ids]
tst_gls = [LES_CACHE[iid] for iid in tst_ids]

def summarize_stress_df(df_preds: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows = []
    for fam, lv, cname in CONDITIONS:
        sub = df_preds[df_preds["condition"] == cname]
        y = sub["severity_idx"].to_numpy(dtype=int)
        P = sub[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
        s_gt = sub["s_gt"].to_numpy(dtype=np.float64)
        dis = sub["gt_diseased"].astype(bool).to_numpy()
        m = metrics_5cls(y, P)
        q_seg = safe_qwk(y, sub["seg_pred_idx"].to_numpy(dtype=int))
        c0_m = (y == 0)
        hfp_seg = 100.0 * float(np.mean(sub["seg_pred_idx"].to_numpy(dtype=int)[c0_m] >= 1))
        lo = sub["interval_lo90"].to_numpy(dtype=np.float64)
        hi = sub["interval_hi90"].to_numpy(dtype=np.float64)
        rows.append({
            "model": model_name, "condition": cname, "family": fam, "level": int(lv),
            "QWK_seg": round(q_seg, 4), "QWK_m4": round(m["QWK"], 4),
            "NLL_m4": round(m["NLL"], 4), "Sev_MAE_pp": round(float(np.mean(np.abs(sub["s_pred"].values - s_gt))), 4),
            "DisDice": round(float(sub.loc[dis, "lesion_dice_diseased"].mean()), 4),
            "HFP_seg_pct": round(hfp_seg, 2), "HFP_m4_pct": round(m["HFP_pct"], 2),
            "Conf90_Cov_Dis": round(float(np.mean((s_gt[dis] >= lo[dis]) & (s_gt[dis] <= hi[dis]))), 4),
            "Conf90_Width_Dis_pp": round(float(np.mean(hi[dis] - lo[dis])), 3),
            "Conf90_Cov_All": round(float(np.mean((s_gt >= lo) & (s_gt <= hi))), 4),
            "Conf90_Width_All_pp": round(float(np.mean(hi - lo)), 3),
        })
    return pd.DataFrame(rows)

STRESS_RUN_LIST = edge_specs if STRESS_ALL_4 else [
    ("MBV3_SegOnly", "mobilenetv3_large_100", "SegOnly"),
    ("ConvNeXt_SegCORAL", "convnext_tiny", "SegCORAL"),
]
stress_dfs = {"R34_V2_SegCORAL": s6_df[s6_df["split"] == "test"].copy().reset_index(drop=True)}
stress_summaries = [summarize_stress_df(stress_dfs["R34_V2_SegCORAL"], "R34_V2_SegCORAL")]

for nm, bb, var in STRESS_RUN_LIST:
    tc0 = time.time()
    m_dir = CACHE_DIR / nm
    m_dir.mkdir(exist_ok=True)
    # Check if all 19 cached
    ck_paths = [V4 / f"07_backbone_ablation/models/{bb}_{var}_s{sd}/best.pt" for sd in [42, 102, 202]]
    models = None
    cal_p = CAL_PARAMS_ALL[nm]
    per_cond = []
    for ci, (fam, lv, cname) in enumerate(CONDITIONS, 1):
        cp = m_dir / f"{cname}.parquet"
        if cp.exists():
            per_cond.append(pd.read_parquet(cp))
            continue
        if models is None:
            models = [load_ckpt_model(p, upsample_before_final=TIMM_UPSAMPLE_BEFORE, device=DEVICE)[0] for p in ck_paths]
        cor_imgs = []
        for iid, glf in zip(tst_ids, tst_glf):
            cim, _ = apply_corruption(IMG_CACHE[iid], glf, fam, lv, iid)
            cor_imgs.append(cim)
        res_df, _ = predict_ensemble_4xtta(models, cor_imgs, tst_glf, tst_gls, size=EVAL_SIZE, bs=16, use_amp=True)
        res_df.insert(0, "condition", cname)
        res_df.insert(1, "family", fam)
        res_df.insert(2, "level", int(lv))
        res_df["image_id"] = tst_ids
        res_df["split"] = "test"
        res_df["s_gt"] = tst_meta[SGT_COL].to_numpy(dtype=np.float64)
        res_df["severity_idx"] = tst_meta[IDX_COL].to_numpy(dtype=int)
        res_df["gt_diseased"] = (res_df["severity_idx"] > 0)
        P_c, pd_c, mu_c, sig_c, lo_c, hi_c = apply_m4(
            res_df, cal_p["hurdle_params"], np.array(cal_p["cond_theta_raw"]),
            cal_p["conformal_q_hat"], sig_floor=cal_p["conformal_sig_floor"],
        )
        for c in range(N_CLASSES):
            res_df[f"p_cal_c{c}"] = P_c[:, c]
        res_df["p_dis_pred"] = pd_c
        res_df["sigma_pred"] = sig_c
        res_df["interval_lo90"] = lo_c
        res_df["interval_hi90"] = hi_c
        res_df["pred_idx_cal"] = P_c.argmax(axis=1)
        res_df.to_parquet(cp, index=False)
        per_cond.append(res_df)
    if models is not None:
        del models
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    full_s = pd.concat(per_cond, ignore_index=True)
    full_s.to_parquet(OUT9B / f"{nm}_stress_per_image.parquet", index=False)
    stress_dfs[nm] = full_s
    ssum = summarize_stress_df(full_s, nm)
    stress_summaries.append(ssum)
    all_cor = ssum[ssum["level"] > 0]
    wb3 = ssum[ssum["condition"] == "white_balance_drift_L3"].iloc[0]
    cln = ssum[ssum["condition"] == "clean"].iloc[0]
    print(f"  [DONE] {nm} ({time.time()-tc0:.1f}s) | Clean QWK_m4={cln['QWK_m4']:.4f} NLL={cln['NLL_m4']:.4f} | AllCor mean QWK_seg={all_cor['QWK_seg'].mean():.4f} QWK_m4={all_cor['QWK_m4'].mean():.4f} NLL={all_cor['NLL_m4'].mean():.4f} | WB_L3 QWK_m4={wb3['QWK_m4']:.4f} HFP_m4={wb3['HFP_m4_pct']:.1f}%")

stress_all_df = pd.concat(stress_summaries, ignore_index=True)
stress_all_df.to_csv(OUT9B / "stress_3arch_header_locked.csv", index=False)

# ---- EXP-08 Cost Matrix 0.5x Offset Audit & Bug-Fixed Triage Table ----
print("\n  --- EXP-08 Cost Matrix Audit (R34 Clean, lambda=10) ---")
r34_cln = stress_dfs["R34_V2_SegCORAL"][stress_dfs["R34_V2_SegCORAL"]["condition"] == "clean"].sort_values("image_id").reset_index(drop=True)
y_cln = r34_cln["severity_idx"].to_numpy(dtype=int)
P_b0_cln = np.eye(N_CLASSES)[r34_cln["seg_pred_idx"].to_numpy(dtype=int)]
P_m4_cln = r34_cln[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
mis_idx = np.where(r34_cln["seg_pred_idx"].to_numpy(dtype=int) != y_cln)[0]
print(f"  Clean misclassified rows (n={len(mis_idx)}):", [(r34_cln.iloc[i]["image_id"], int(y_cln[i]), int(r34_cln.iloc[i]["seg_pred_idx"]), round(float(r34_cln.iloc[i]["s_gt"]), 2), round(float(r34_cln.iloc[i]["s_pred"]), 2)) for i in mis_idx])

s8_ref_b0_l10 = float(s8_sweep[(s8_sweep["cohort"] == "Clean") & (s8_sweep["lambda_FN_FP"] == 10)]["cost100_B0_Hard"].iloc[0])
c_full = 100.0 * float(bayes_opt_cost_vec(P_b0_cln, y_cln, build_3tier_cost_matrix(10.0, scale=1.0))[1].mean())
c_half = 100.0 * float(bayes_opt_cost_vec(P_b0_cln, y_cln, build_3tier_cost_matrix(10.0, scale=0.5))[1].mean())
COST_SCALE = 0.5 if abs(c_half - s8_ref_b0_l10) < abs(c_full - s8_ref_b0_l10) else 1.0
print(f"  S8 CSV Clean B0_Hard lam=10={s8_ref_b0_l10:.2f} | L_script={c_full:.2f} | 0.5*L_script={c_half:.2f} -> MATCHED scale={COST_SCALE}x")

def compute_triage_fixed(df_sub: pd.DataFrame, model_name: str, cohort_name: str, lam: float = 10.0, scale: float = COST_SCALE):
    L_mat = build_3tier_cost_matrix(lam, scale=scale)
    y = df_sub["severity_idx"].to_numpy(dtype=int)
    P = df_sub[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
    _, rl = bayes_opt_cost_vec(P, y, L_mat)  # unit cost per leaf (NOT yet *100)
    n = len(rl)
    tot_rl = max(float(rl.sum()), 1e-12)
    Pn = normalize_probs(P)
    ent = -np.sum(Pn * np.log(np.clip(Pn, 1e-12, 1.0)), axis=1)
    proxies = {
        "entropy": ent,
        "sigma_pred": df_sub["sigma_pred"].to_numpy(dtype=np.float64),
        "one_minus_maxp": 1.0 - Pn.max(axis=1),
    }
    rng = np.random.default_rng(SEED)
    out = []
    for d_pct in [0, 20, 30]:
        k_def = int(round(n * d_pct / 100.0))
        for pnm, score in proxies.items():
            if k_def == 0:
                ret_100 = 100.0 * float(rl.mean())
                cap = 0.0
                tc25 = tc50 = ret_100
            else:
                order = np.argsort(-score, kind="mergesort")
                def_i, keep_i = order[:k_def], order[k_def:]
                ret_100 = 100.0 * float(rl[keep_i].mean()) if len(keep_i) > 0 else 0.0
                cap = 100.0 * float(rl[def_i].sum()) / tot_rl
                tc25 = 100.0 * float(rl[keep_i].sum() + k_def * 0.25) / n
                tc50 = 100.0 * float(rl[keep_i].sum() + k_def * 0.50) / n
            out.append({"model": model_name, "cohort": cohort_name, "proxy": pnm, "defer_pct": d_pct, "auto_cost100_retained": round(ret_100, 2), "capture_cost_pct": round(cap, 2), "total_cost100_c25": round(tc25, 2), "total_cost100_c50": round(tc50, 2)})
        # Bug-fixed random_MC200 (multiplies by 100.0 EXACTLY ONCE!)
        if k_def == 0:
            rm = 100.0 * float(rl.mean())
            out.append({"model": model_name, "cohort": cohort_name, "proxy": "random_MC200", "defer_pct": 0, "auto_cost100_retained": round(rm, 2), "capture_cost_pct": 0.0, "total_cost100_c25": round(rm, 2), "total_cost100_c50": round(rm, 2)})
        else:
            r_ret, r_cap, r_c25, r_c50 = [], [], [], []
            for _ in range(MC_TRIAGE):
                perm = rng.permutation(n)
                def_i, keep_i = perm[:k_def], perm[k_def:]
                r_ret.append(100.0 * float(rl[keep_i].mean()) if len(keep_i) > 0 else 0.0)
                r_cap.append(100.0 * float(rl[def_i].sum()) / tot_rl)
                r_c25.append(100.0 * float(rl[keep_i].sum() + k_def * 0.25) / n)
                r_c50.append(100.0 * float(rl[keep_i].sum() + k_def * 0.50) / n)
            rm_ret = float(np.mean(r_ret))
            assert rm_ret <= 100.0 * float(rl.max()) + 1e-5, f"100x bug guard triggered: {rm_ret}"
            out.append({"model": model_name, "cohort": cohort_name, "proxy": "random_MC200", "defer_pct": d_pct, "auto_cost100_retained": round(rm_ret, 2), "capture_cost_pct": round(float(np.mean(r_cap)), 2), "total_cost100_c25": round(float(np.mean(r_c25)), 2), "total_cost100_c50": round(float(np.mean(r_c50)), 2)})
    return out

triage_rows = []
for mnm, df_s in stress_dfs.items():
    for c_lbl, filt in [
        ("Clean", df_s["condition"] == "clean"),
        ("L3_Sev_All6", df_s["level"] == 3),
        ("random_occlusion_L3", df_s["condition"] == "random_occlusion_L3"),
    ]:
        triage_rows.extend(compute_triage_fixed(df_s[filt], mnm, c_lbl, lam=10.0, scale=COST_SCALE))
triage_df = pd.DataFrame(triage_rows)
triage_df.to_csv(OUT9B / "triage_fixed_3arch_lam10.csv", index=False)
print("  Fixed Triage Snapshot (defer=20%, lam=10, cost_scale={}):".format(COST_SCALE))
print(triage_df[(triage_df["defer_pct"] == 20) & (triage_df["cohort"].isin(["Clean", "random_occlusion_L3"]))].to_string(index=False))

# ==============================================================================
# [5/8] TORCHSCRIPT EXPORT, NUMERICAL CHECK & CPU + T4 GPU LATENCY BENCHMARK
# ==============================================================================
print("\n[5/8] Exporting TorchScript FP32 models & running CPU + T4 latency benchmarks ...")

export_specs = [
    ("mbv3_segonly_s42", V4 / "07_backbone_ablation/models/mobilenetv3_large_100_SegOnly_s42/best.pt"),
    ("mbv3_segonly_s102", V4 / "07_backbone_ablation/models/mobilenetv3_large_100_SegOnly_s102/best.pt"),
    ("mbv3_segonly_s202", V4 / "07_backbone_ablation/models/mobilenetv3_large_100_SegOnly_s202/best.pt"),
    ("r34_segcoral_s42", V4 / "02_visual_models/models/V2_SegCORAL_s42/best.pt"),
    ("convnext_segcoral_s42", V4 / "07_backbone_ablation/models/convnext_tiny_SegCORAL_s42/best.pt"),
]

# Test inputs for numerical check
ex_imgs = torch.stack([img_to_tensor(IMG_CACHE[iid], EVAL_SIZE) for iid in tst_ids[:3]], dim=0)
bench_rows = []
exported_files = {}

for tag, ck_p in export_specs:
    m_cpu, ck_meta = load_ckpt_model(ck_p, upsample_before_final=TIMM_UPSAMPLE_BEFORE, device="cpu")
    params_M = sum(p.numel() for p in m_cpu.parameters()) / 1e6
    wrap = SegExportOnly(m_cpu).eval()
    with torch.no_grad():
        ex_one = ex_imgs[0:1]
        ts = torch.jit.trace(wrap, ex_one, check_trace=False)
        ts = torch.jit.freeze(ts)
        eager_out = wrap(ex_imgs)
        ts_out = ts(ex_imgs)
        max_err = float((eager_out - ts_out).abs().max().item())
    assert max_err < 1e-3, f"TorchScript parity error for {tag}: {max_err}"
    ts_p = TS_DIR / f"{tag}.ts.pt"
    ts.save(str(ts_p))
    sz_mb = ts_p.stat().st_size / (1024 ** 2)
    exported_files[tag] = str(ts_p)

    # Benchmark CPU B=1 (single seed) only on primary s42 tags
    if tag.endswith("_s42"):
        ts_cpu = torch.jit.load(str(ts_p), map_location="cpu").eval()
        with torch.no_grad():
            for _ in range(5):
                _ = ts_cpu(ex_one)
            t_cpu = []
            for _ in range(BENCH_CPU_ITERS):
                ta = time.perf_counter()
                _ = ts_cpu(ex_one)
                t_cpu.append((time.perf_counter() - ta) * 1000.0)
        cpu_med, cpu_p95 = float(np.median(t_cpu)), float(np.quantile(t_cpu, 0.95))

        gpu_med = gpu_p95 = np.nan
        if torch.cuda.is_available():
            ts_gpu = torch.jit.load(str(ts_p), map_location="cuda").eval()
            ex_g = ex_one.cuda()
            with torch.no_grad():
                for _ in range(15):
                    _ = ts_gpu(ex_g)
                torch.cuda.synchronize()
                t_gpu = []
                for _ in range(BENCH_GPU_ITERS):
                    ta = time.perf_counter()
                    _ = ts_gpu(ex_g)
                    torch.cuda.synchronize()
                    t_gpu.append((time.perf_counter() - ta) * 1000.0)
            gpu_med, gpu_p95 = float(np.median(t_gpu)), float(np.quantile(t_gpu, 0.95))
            del ts_gpu, ex_g
        del ts_cpu
        bench_rows.append({
            "model_tag": tag, "params_M": round(params_M, 2), "ts_size_MB": round(sz_mb, 2),
            "ts_max_abs_err": max_err, "cpu_med_ms": round(cpu_med, 2), "cpu_p95_ms": round(cpu_p95, 2),
            "cpu_fps": round(1000.0 / cpu_med, 2), "gpu_med_ms": round(gpu_med, 2),
            "gpu_p95_ms": round(gpu_p95, 2), "gpu_fps": round(1000.0 / gpu_med, 2) if gpu_med > 0 else np.nan,
        })
    del m_cpu, wrap, ts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

bench_df = pd.DataFrame(bench_rows)
bench_df.to_csv(OUT9 / "torchscript_latency_benchmark.csv", index=False)
print(bench_df.to_string(index=False))

# ==============================================================================
# [6/8] LEAF-MASKED LUMA VS WHOLE-IMAGE LUMA QC PRE-FILTER AUDIT
# ==============================================================================
print("\n[6/8] Auditing Leaf-Masked Luma vs Whole-Image Luma Shadow QC (zero test leakage) ...")

def compute_qc_features(img_u8: np.ndarray, pred_leaf_mask: np.ndarray) -> dict:
    arr = img_u8.astype(np.float32)
    luma_map = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    gray_u8 = np.clip(luma_map, 0, 255).astype(np.uint8)
    sharp = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    hi_clip = 100.0 * float(np.mean(img_u8.max(axis=2) >= 250))

    lm_whole = float(luma_map.mean())
    rg_whole = float(arr[..., 0].mean() / max(arr[..., 1].mean(), 1.0))
    bg_whole = float(arr[..., 2].mean() / max(arr[..., 1].mean(), 1.0))

    lf = pred_leaf_mask > 0
    if lf.sum() >= 50:
        lm_leaf = float(luma_map[lf].mean())
        rg_leaf = float(arr[..., 0][lf].mean() / max(arr[..., 1][lf].mean(), 1.0))
        bg_leaf = float(arr[..., 2][lf].mean() / max(arr[..., 1][lf].mean(), 1.0))
    else:
        lm_leaf, rg_leaf, bg_leaf = lm_whole, rg_whole, bg_whole
    return {
        "luma_whole": lm_whole, "luma_leaf": lm_leaf,
        "rg_whole": rg_whole, "bg_whole": bg_whole,
        "rg_leaf": rg_leaf, "bg_leaf": bg_leaf,
        "hi_clip_pct": hi_clip, "sharpness": sharp,
        "leaf_frac": float(lf.mean()),
    }

# Compute predicted leaf masks for Train+Valid (clean) using exported MBV3_SegOnly 3-seed TS
tv_meta = manifest_df[manifest_df["split"].isin(["train", "valid"])].sort_values("image_id").reset_index(drop=True)
ts_mbv3_list = [torch.jit.load(exported_files[f"mbv3_segonly_s{sd}"], map_location=DEVICE).eval() for sd in [42, 102, 202]]

@torch.no_grad()
def get_pred_leaf_masks(img_list: list, size: int = EVAL_SIZE, bs: int = 32):
    x = torch.stack([img_to_tensor(im, size) for im in img_list], dim=0)
    out = np.zeros((len(img_list), size, size), dtype=np.float32)
    for m in ts_mbv3_list:
        for st in range(0, len(img_list), bs):
            pb = torch.sigmoid(m(x[st:st+bs].to(DEVICE))[:, 0]).cpu().numpy()
            out[st:st+bs] += pb
    out = (out / len(ts_mbv3_list)) >= 0.5
    return [cv2.resize(out[i].astype(np.uint8), (img_list[i].shape[1], img_list[i].shape[0]), interpolation=cv2.INTER_NEAREST) for i in range(len(img_list))]

tv_imgs = [IMG_CACHE[iid] for iid in tv_meta["image_id"]]
tv_plf = get_pred_leaf_masks(tv_imgs)
tv_qc = pd.DataFrame([compute_qc_features(im, m) for im, m in zip(tv_imgs, tv_plf)])

# Lock QC thresholds strictly on Clean Train+Valid (no test leakage!)
QC_BOUNDS = {
    "luma_whole_min": round(float(np.quantile(tv_qc["luma_whole"], 0.02)), 2),
    "luma_leaf_min": round(float(np.quantile(tv_qc["luma_leaf"], 0.02)), 2),
    "rg_leaf_lo": round(float(np.quantile(tv_qc["rg_leaf"], 0.005)), 4),
    "rg_leaf_hi": round(float(np.quantile(tv_qc["rg_leaf"], 0.995)), 4),
    "bg_leaf_lo": round(float(np.quantile(tv_qc["bg_leaf"], 0.005)), 4),
    "bg_leaf_hi": round(float(np.quantile(tv_qc["bg_leaf"], 0.995)), 4),
    "sharp_min": round(float(np.quantile(tv_qc["sharpness"], 0.01)), 2),
    "hi_clip_max": round(float(max(np.quantile(tv_qc["hi_clip_pct"], 0.995), 5.0)), 2),
}
print(f"  Clean Train+Valid QC bounds locked: {QC_BOUNDS}")

def eval_qc_flags(q_dict: dict, use_leaf_luma: bool = True):
    flags = []
    lum = q_dict["luma_leaf"] if use_leaf_luma else q_dict["luma_whole"]
    if lum < QC_BOUNDS["luma_leaf_min" if use_leaf_luma else "luma_whole_min"]:
        flags.append("UNDEREXPOSURE_SHADOW")
    if q_dict["hi_clip_pct"] > QC_BOUNDS["hi_clip_max"]:
        flags.append("OVEREXPOSURE_GLARE")
    if (q_dict["rg_leaf"] < QC_BOUNDS["rg_leaf_lo"]) or (q_dict["rg_leaf"] > QC_BOUNDS["rg_leaf_hi"]) or (q_dict["bg_leaf"] < QC_BOUNDS["bg_leaf_lo"]) or (q_dict["bg_leaf"] > QC_BOUNDS["bg_leaf_hi"]):
        flags.append("WB_RG_BG_SHIFT")
    if q_dict["sharpness"] < QC_BOUNDS["sharp_min"]:
        flags.append("LOW_SHARPNESS_BLUR")
    return flags

qc_rows = []
for fam, lv, cname in CONDITIONS:
    cor_imgs = [apply_corruption(IMG_CACHE[iid], glf, fam, lv, iid)[0] for iid, glf in zip(tst_ids, tst_glf)]
    plfs = get_pred_leaf_masks(cor_imgs)
    qfs = [compute_qc_features(im, m) for im, m in zip(cor_imgs, plfs)]
    f_leaf = [eval_qc_flags(q, use_leaf_luma=True) for q in qfs]
    f_whole = [eval_qc_flags(q, use_leaf_luma=False) for q in qfs]
    qc_rows.append({
        "condition": cname, "family": fam, "level": int(lv),
        "any_flag_leaf_pct": round(100.0 * np.mean([len(x) > 0 for x in f_leaf]), 1),
        "shadow_flag_leaf_pct": round(100.0 * np.mean(["UNDEREXPOSURE_SHADOW" in x for x in f_leaf]), 1),
        "shadow_flag_whole_pct": round(100.0 * np.mean(["UNDEREXPOSURE_SHADOW" in x for x in f_whole]), 1),
        "glare_flag_pct": round(100.0 * np.mean(["OVEREXPOSURE_GLARE" in x for x in f_leaf]), 1),
        "wb_flag_pct": round(100.0 * np.mean(["WB_RG_BG_SHIFT" in x for x in f_leaf]), 1),
        "blur_flag_pct": round(100.0 * np.mean(["LOW_SHARPNESS_BLUR" in x for x in f_leaf]), 1),
    })
qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(OUT9 / "qc_prefilter_audit.csv", index=False)
del ts_mbv3_list
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print(qc_df[qc_df["level"].isin([0, 3])].to_string(index=False))

# ==============================================================================
# [7/8] DEPLOYMENT BUNDLE (plb_triage_inference.py + app_gradio.py) & PARITY
# ==============================================================================
print("\n[7/8] Writing standalone deployment bundle & running end-to-end parity test ...")

# Compute dynamic Stage 4 parity reference (NO hardcoded 3.77!)
s4_grid = pd.read_csv(V4 / "04_fusion/fusion_cartesian_grid.csv")
p99_flip_ref = float(fus_sum["p99_flip_all_pct"])
p99_flip_dyn = None
for cand_c in ["p99_flip", "flip_p99", "class_changed"]:
    if cand_c in s4_grid.columns:
        p99_flip_dyn = 100.0 * float(s4_grid[cand_c].mean())
        break
print(f"  Dynamic Stage 4 P99 flip ref={p99_flip_ref:.2f}% (grid_check={p99_flip_dyn})")

deploy_cfg = {
    "image_version": "images_v4",
    "dataset_sha256": DS_SHA,
    "eval_size": int(EVAL_SIZE),
    "imagenet_mean": IMAGENET_MEAN.tolist(),
    "imagenet_std": IMAGENET_STD.tolist(),
    "primary_edge_model_tags": ["mbv3_segonly_s42", "mbv3_segonly_s102", "mbv3_segonly_s202"],
    "model_paths": exported_files,
    "edge_calibration_m4": CAL_PARAMS_ALL["MBV3_SegOnly"],
    "r34_calibration_m4": CAL_PARAMS_ALL["R34_V2_SegCORAL"],
    "qc_bounds": QC_BOUNDS,
    "fusion": {
        "sensor_posterior_cols": fus_sum["sensor_posterior_cols"],
        "p_clim_R": fus_sum["p_clim_R"],
        "default_gamma": fus_sum["default_gamma"],
        "coupling_matrix_default": fus_sum["coupling_matrix_default"],
        "p99_flip_all_pct": p99_flip_ref,
    },
    "cost_scale_matched_s8": COST_SCALE,
    "known_field_limitations": {
        "unlinked_cohorts": "Visual and AgroClim weather records are unlinked cohorts (no 1-to-1 paired timestamps/plots).",
        "illustrative_cost_ratios": "lambda in {1..20} and c_scout in {0.25, 0.50} are illustrative sensitivity parameters.",
        "wb_drift_L3_r34": stress_all_df[(stress_all_df["model"] == "R34_V2_SegCORAL") & (stress_all_df["condition"] == "white_balance_drift_L3")][["QWK_seg", "QWK_m4", "HFP_m4_pct"]].iloc[0].to_dict(),
        "occ_L3_r34_cov90_dis": float(stress_all_df[(stress_all_df["model"] == "R34_V2_SegCORAL") & (stress_all_df["condition"] == "random_occlusion_L3")]["Conf90_Cov_Dis"].iloc[0]),
    },
    "onnx_exported": False,
    "onnx_note": "onnx/onnxruntime not installed in Colab environment; TorchScript FP32 exported and verified.",
}
(OUT9 / "deployment_bundle_config.json").write_text(json.dumps(deploy_cfg, indent=2))

INFER_CODE = r'''"""Standalone PLB Phase 2 Visual + Bayesian Weather Triage Inference Bundle (images_v4)."""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from scipy import stats
import torch

class PLBTriageEngine:
    CLASS_NAMES = ["C0 (Healthy)", "C1 (0-10%)", "C2 (10-20%)", "C3 (20-30%)", "C4+ (>=30%)"]
    ACTIONS = ["A0: Monitor / No Spray", "A1: Scout / Preventive", "A2: Urgent Curative / Spray"]

    def __init__(self, bundle_dir: str, device: str = "cpu", use_3seed: bool = True):
        self.bundle_dir = Path(bundle_dir)
        self.cfg = json.loads((self.bundle_dir / "deployment_bundle_config.json").read_text())
        self.device = torch.device(device)
        self.size = int(self.cfg["eval_size"])
        self.mean = np.array(self.cfg["imagenet_mean"], dtype=np.float32)
        self.std = np.array(self.cfg["imagenet_std"], dtype=np.float32)
        tags = self.cfg["primary_edge_model_tags"] if use_3seed else self.cfg["primary_edge_model_tags"][:1]
        self.models = []
        for t in tags:
            p = Path(self.cfg["model_paths"][t])
            if not p.exists():
                p = self.bundle_dir / "models_ts" / f"{t}.ts.pt"
            self.models.append(torch.jit.load(str(p), map_location=self.device).eval())
        self.cal = self.cfg["edge_calibration_m4"]
        self.qb = self.cfg["qc_bounds"]
        self.p_clim_R = np.array(self.cfg["fusion"]["p_clim_R"], dtype=np.float64)
        self.M_rc = np.array(self.cfg["fusion"]["coupling_matrix_default"], dtype=np.float64)

    def _preprocess(self, img_rgb_u8: np.ndarray) -> torch.Tensor:
        im = cv2.resize(img_rgb_u8, (self.size, self.size), interpolation=cv2.INTER_LINEAR) if img_rgb_u8.shape[:2] != (self.size, self.size) else img_rgb_u8
        arr = (im.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def _segment_4xtta(self, img_rgb_u8: np.ndarray):
        xb = self._preprocess(img_rgb_u8)
        flips = [lambda t: t, lambda t: torch.flip(t, [3]), lambda t: torch.flip(t, [2]), lambda t: torch.flip(t, [2, 3])]
        acc = np.zeros((2, self.size, self.size), dtype=np.float32)
        for m in self.models:
            pm = None
            for fl in flips:
                pr = fl(torch.sigmoid(m(fl(xb)).float()))
                pm = pr if pm is None else pm + pr
            acc += (pm / 4.0)[0].cpu().numpy()
        acc /= len(self.models)
        return acc[0], acc[1]

    def _qc_check(self, img_rgb_u8: np.ndarray, lf_mask: np.ndarray):
        arr = img_rgb_u8.astype(np.float32)
        luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        sharp = float(cv2.Laplacian(np.clip(luma, 0, 255).astype(np.uint8), cv2.CV_64F).var())
        hi_clip = 100.0 * float(np.mean(img_rgb_u8.max(axis=2) >= 250))
        lf_full = cv2.resize(lf_mask.astype(np.uint8), (img_rgb_u8.shape[1], img_rgb_u8.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if lf_full.sum() >= 50:
            lm = float(luma[lf_full].mean())
            rg = float(arr[..., 0][lf_full].mean() / max(arr[..., 1][lf_full].mean(), 1.0))
            bg = float(arr[..., 2][lf_full].mean() / max(arr[..., 1][lf_full].mean(), 1.0))
        else:
            lm = float(luma.mean())
            rg = float(arr[..., 0].mean() / max(arr[..., 1].mean(), 1.0))
            bg = float(arr[..., 2].mean() / max(arr[..., 1].mean(), 1.0))
        flags = []
        if lm < self.qb["luma_leaf_min"]: flags.append("UNDEREXPOSURE_SHADOW")
        if hi_clip > self.qb["hi_clip_max"]: flags.append("OVEREXPOSURE_GLARE")
        if rg < self.qb["rg_leaf_lo"] or rg > self.qb["rg_leaf_hi"] or bg < self.qb["bg_leaf_lo"] or bg > self.qb["bg_leaf_hi"]:
            flags.append("WB_RG_BG_SHIFT")
        if sharp < self.qb["sharp_min"]: flags.append("LOW_SHARPNESS_BLUR")
        return flags, {"luma_leaf": round(lm, 2), "rg_leaf": round(rg, 3), "bg_leaf": round(bg, 3), "hi_clip_pct": round(hi_clip, 2), "sharpness": round(sharp, 1)}

    def predict_probs_m4(self, s_pred: float, u_thresh: float, maxp_in: float):
        hp = self.cal["hurdle_params"]
        logit = hp["w"] * (maxp_in - 0.5) + hp["b"]
        p_dis = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))
        p_dis = min(max(p_dis, 1e-6), 1.0 - 1e-6)
        th = self.cal["cond_theta_raw"]
        sig = max(math.sqrt(math.exp(th[0])**2 + (math.exp(th[1]) * u_thresh)**2), 1e-3)
        df = float(self.cal["t_df"])
        c0 = stats.t.cdf((0.0 - s_pred) / sig, df=df)
        den = max(1.0 - c0, 1e-12)
        q = np.array([
            max(0.0, stats.t.cdf((10.0 - s_pred) / sig, df=df) - c0) / den,
            max(0.0, stats.t.cdf((20.0 - s_pred) / sig, df=df) - stats.t.cdf((10.0 - s_pred) / sig, df=df)) / den,
            max(0.0, stats.t.cdf((30.0 - s_pred) / sig, df=df) - stats.t.cdf((20.0 - s_pred) / sig, df=df)) / den,
            max(0.0, 1.0 - stats.t.cdf((30.0 - s_pred) / sig, df=df)) / den,
        ], dtype=np.float64)
        q = np.clip(q, 1e-12, 1.0); q /= q.sum()
        P = np.concatenate([[1.0 - p_dis], p_dis * q])
        P /= P.sum()
        half = float(self.cal["conformal_q_hat"]) * max(sig, float(self.cal["conformal_sig_floor"]))
        return P, p_dis, sig, max(0.0, s_pred - half), min(100.0, s_pred + half)

    def fuse_weather(self, P_vis: np.ndarray, weather_probs=None):
        if weather_probs is None:
            return P_vis.copy()
        w = np.clip(np.asarray(weather_probs, dtype=np.float64), 1e-12, 1.0); w /= w.sum()
        lr = (w / np.clip(self.p_clim_R, 1e-12, 1.0)) @ self.M_rc
        Pf = np.clip(P_vis * np.clip(lr, 1e-12, 1e12), 1e-12, 1.0)
        return Pf / Pf.sum()

    def predict(self, img_rgb_u8: np.ndarray, weather_probs=None, lam: float = 10.0):
        leaf_p, les_p = self._segment_4xtta(img_rgb_u8)
        lf = leaf_p >= 0.5
        fa = int(lf.sum())
        s_pred = 100.0 * int((lf & (les_p >= 0.5)).sum()) / max(fa, 1) if fa > 0 else 0.0
        s_lo = 100.0 * int((lf & (les_p >= 0.65)).sum()) / max(fa, 1) if fa > 0 else 0.0
        s_hi = 100.0 * int((lf & (les_p >= 0.35)).sum()) / max(fa, 1) if fa > 0 else 0.0
        u_th = 0.5 * abs(s_hi - s_lo)
        maxp = float(les_p[lf].max()) if fa > 0 else 0.0
        flags, qc_vals = self._qc_check(img_rgb_u8, lf)
        Pv, p_dis, sig, lo90, hi90 = self.predict_probs_m4(s_pred, u_th, maxp)
        Pf = self.fuse_weather(Pv, weather_probs)
        L = np.zeros((3, 5), dtype=np.float64)
        L[1, 0], L[2, 0], L[2, 1] = 1.0, 2.0, 1.0
        L[0, 1], L[0, 2], L[1, 2] = 0.5 * lam, 1.5 * lam, 0.75 * lam
        L[0, 3] = L[0, 4] = 2.5 * lam
        L[1, 3] = L[1, 4] = 1.25 * lam
        act_idx = int(np.argmin(L @ Pf))
        ent = float(-np.sum(Pv * np.log(np.clip(Pv, 1e-12, 1.0))))
        return {
            "severity_pct": round(s_pred, 2),
            "conf90_interval_pp": [round(lo90, 2), round(hi90, 2)],
            "sigma_pred": round(sig, 3),
            "entropy": round(ent, 4),
            "p_diseased": round(p_dis, 4),
            "visual_probs": {c: round(float(v), 4) for c, v in zip(self.CLASS_NAMES, Pv)},
            "fused_probs": {c: round(float(v), 4) for c, v in zip(self.CLASS_NAMES, Pf)},
            "recommended_action": self.ACTIONS[act_idx],
            "qc_flags": flags,
            "qc_metrics": qc_vals,
            "re_capture_warning": len(flags) > 0,
        }
'''
(OUT9 / "plb_triage_inference.py").write_text(INFER_CODE)

GRADIO_CODE = r'''"""Minimal Gradio 6.x UI for PLB Phase 2 Leaf Triage (images_v4)."""
from pathlib import Path
import gradio as gr
from plb_triage_inference import PLBTriageEngine

ENGINE = PLBTriageEngine(str(Path(__file__).resolve().parent), device="cpu", use_3seed=True)

def run_triage(img, p_low, p_mod, p_high, lam):
    if img is None:
        return {"error": "Upload a potato leaf image first."}
    return ENGINE.predict(img, weather_probs=[p_low, p_mod, p_high], lam=lam)

with gr.Blocks(title="PLB Phase 2 Leaf Triage (images_v4)") as demo:
    gr.Markdown("## Potato Late Blight Severity & Weather-Fused Triage (`MBV3_SegOnly` TorchScript + M4 Calibration)")
    with gr.Row():
        im_in = gr.Image(type="numpy", label="Leaf Photo (RGB)")
        with gr.Column():
            p_low = gr.Slider(0.0, 1.0, value=0.52, step=0.01, label="Weather P(Low Risk)")
            p_mod = gr.Slider(0.0, 1.0, value=0.33, step=0.01, label="Weather P(Moderate Risk)")
            p_high = gr.Slider(0.0, 1.0, value=0.15, step=0.01, label="Weather P(High Risk)")
            lam = gr.Slider(1, 20, value=10, step=1, label="Illustrative C_FN/C_FP Ratio (lambda)")
            btn = gr.Button("Analyze Leaf", variant="primary")
    out_json = gr.JSON(label="Calibrated Triage Output & QC Flags")
    btn.click(run_triage, [im_in, p_low, p_mod, p_high, lam], out_json)

if __name__ == "__main__":
    demo.launch()
'''
(OUT9 / "app_gradio.py").write_text(GRADIO_CODE)

# End-to-end standalone parity check vs MBV3_SegOnly calibrated test table (n=97)
spec = importlib.util.spec_from_file_location("plb_triage_inference", str(OUT9 / "plb_triage_inference.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
eng = mod.PLBTriageEngine(str(OUT9), device=str(DEVICE), use_3seed=True)
mbv_ref_t = TEST_PROBS_ALL["MBV3_SegOnly"].sort_values("image_id").reset_index(drop=True)
ds_list, dp_list = [], []
for row in mbv_ref_t.itertuples(index=False):
    rd = row._asdict()
    res = eng.predict(IMG_CACHE[rd["image_id"]], weather_probs=None, lam=10.0)
    ds_list.append(abs(res["severity_pct"] - rd["s_pred"]))
    pv_arr = np.array(list(res["visual_probs"].values()))
    pr_arr = np.array([rd[f"p_cal_c{k}"] for k in range(5)])
    dp_list.append(float(np.max(np.abs(pv_arr - pr_arr))))
PARITY_DS = float(np.mean(ds_list))
PARITY_DP = float(np.mean(dp_list))
print(f"  Standalone PLBTriageEngine parity (n=97, MBV3_SegOnly TS 3-seed): mean|dS|={PARITY_DS:.4f} pp | mean|dP|={PARITY_DP:.6f} | max|dP|={max(dp_list):.6f}")
del eng
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Generate 3 compact publication figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for mnm in stress_all_df["model"].unique():
    sub = stress_all_df[(stress_all_df["model"] == mnm) & (stress_all_df["family"] == "white_balance_drift")].sort_values("level")
    ax[0].plot(sub["level"], sub["QWK_m4"], marker="o", label=mnm)
    sub2 = stress_all_df[(stress_all_df["model"] == mnm) & (stress_all_df["family"] == "random_occlusion")].sort_values("level")
    ax[1].plot(sub2["level"], sub2["Conf90_Cov_Dis"], marker="s", label=mnm)
ax[0].set_title("White Balance Drift (QWK_m4)"); ax[0].set_xlabel("Severity Level"); ax[0].set_xticks([1,2,3]); ax[0].grid(alpha=0.3); ax[0].legend()
ax[1].set_title("Random Occlusion (90% Conf. Cov., Dis.)"); ax[1].axhline(0.90, ls="--", c="k", lw=0.8); ax[1].set_xlabel("Severity Level"); ax[1].set_xticks([1,2,3]); ax[1].grid(alpha=0.3); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "fig_edge_robustness_3arch.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.8, 3.8))
sub_qc = qc_df[qc_df["family"].isin(["clean", "brightness_shadow"])].copy()
x = np.arange(len(sub_qc))
ax.bar(x - 0.18, sub_qc["shadow_flag_whole_pct"], 0.36, label="Whole-Image Luma")
ax.bar(x + 0.18, sub_qc["shadow_flag_leaf_pct"], 0.36, label="Leaf-Masked Luma")
ax.set_xticks(x); ax.set_xticklabels(sub_qc["condition"], rotation=15); ax.set_ylabel("Shadow Flag (%)")
ax.set_title("Shadow QC: Whole-Image vs Leaf-Masked Luma"); ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "fig_qc_leaf_masked_vs_whole.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.9))
qwk_map = {r["model"]: r["QWK_m4"] for _, r in edge_cmp.iterrows()}
tag_to_model = {"mbv3_segonly_s42": "MBV3_SegOnly", "r34_segcoral_s42": "R34_V2_SegCORAL", "convnext_segcoral_s42": "ConvNeXt_SegCORAL"}
for _, r in bench_df.iterrows():
    mm = tag_to_model[r["model_tag"]]
    ax.scatter(r["cpu_med_ms"], qwk_map[mm], s=max(40, r["params_M"] * 8), label=f"{mm} ({r['params_M']}M)")
ax.set_xlabel("CPU Median Latency (ms, B=1, FP32 TS)"); ax.set_ylabel("Locked Test QWK_m4 (n=97)")
ax.set_title("Accuracy vs CPU Latency Trade-off (images_v4)"); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "fig_latency_vs_qwk_pareto.png", dpi=150); plt.close(fig)

# ==============================================================================
# [8/8] DYNAMIC V1 (HISTORICAL) VS V4 (CLEAN) MASTER TABLE & SEALED SUMMARIES
# ==============================================================================
print("\n[8/8] Building dynamic images_v1 vs images_v4 Master Table & sealing JSONs ...")

def try_read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else {}

v1_cal = try_read_json(V1 / "03_calibration/calibration_params.json")
v1_fus = try_read_json(V1 / "04_fusion/fusion_summary.json")
v1_s9 = try_read_json(V1 / "09_deploy_demo/stage9_summary.json")

master_rows = [
    {"metric": "dataset_n_total", "images_v1_historical": 1108, "images_v4_clean": 643, "note": "Pre-dedup vs DINOv2+CLAHE-SIFT+RANSAC"},
    {"metric": "test_locked_n", "images_v1_historical": 106, "images_v4_clean": 97, "note": "Group-stratified 70/15/15"},
    {"metric": "R34_M4_Test_NLL", "images_v1_historical": v1_cal.get("test_locked_metrics", {}).get("NLL", np.nan), "images_v4_clean": cal_r34["test_locked_metrics"]["NLL"], "note": "Valid-LOO winner M4_ZI_HeteroThresh_T4"},
    {"metric": "R34_M4_Test_RPS", "images_v1_historical": v1_cal.get("test_locked_metrics", {}).get("RPS", np.nan), "images_v4_clean": cal_r34["test_locked_metrics"]["RPS"], "note": "Ordinal cumulative Brier"},
    {"metric": "R34_M4_Test_QWK", "images_v1_historical": v1_cal.get("test_locked_metrics", {}).get("QWK", np.nan), "images_v4_clean": cal_r34["test_locked_metrics"]["QWK"], "note": "Locked test"},
    {"metric": "R34_M4_Conf90_Width_Dis_pp", "images_v1_historical": v1_cal.get("conformal_coverage", {}).get("test_mean_width_dis_pp", np.nan), "images_v4_clean": cal_r34["conformal_coverage"]["test_mean_width_dis_pp"], "note": "Diseased-only 90% split-conformal width"},
    {"metric": "Fusion_P99_Flip_pct", "images_v1_historical": v1_fus.get("p99_flip_all_pct", np.nan), "images_v4_clean": fus_sum["p99_flip_all_pct"], "note": "Dynamic Stage 4 summary"},
    {"metric": "Stage8_AprSep_MeanAbs_RatioR2_Minus1", "images_v1_historical": np.nan, "images_v4_clean": s8_sum["apr_sep_mean_abs_ratio_R2_minus_1"]["Monthly_Aligned_meanP"], "note": "Aligned monthly denominator"},
    {"metric": "MBV3_SegOnly_M4_NLL", "images_v1_historical": np.nan, "images_v4_clean": float(edge_cmp[edge_cmp["model"] == "MBV3_SegOnly"]["NLL_m4"].iloc[0]), "note": "Extended C grid (no ceiling)"},
    {"metric": "MBV3_SegOnly_M4_QWK", "images_v1_historical": np.nan, "images_v4_clean": float(edge_cmp[edge_cmp["model"] == "MBV3_SegOnly"]["QWK_m4"].iloc[0]), "note": "Locked test n=97"},
    {"metric": "ConvNeXt_SegCORAL_M4_NLL", "images_v1_historical": np.nan, "images_v4_clean": float(edge_cmp[edge_cmp["model"] == "ConvNeXt_SegCORAL"]["NLL_m4"].iloc[0]), "note": "Locked test n=97"},
    {"metric": "ConvNeXt_SegCORAL_M4_QWK", "images_v1_historical": np.nan, "images_v4_clean": float(edge_cmp[edge_cmp["model"] == "ConvNeXt_SegCORAL"]["QWK_m4"].iloc[0]), "note": "Locked test n=97"},
    {"metric": "QC_Clean_Shadow_FalseFlag_Leaf_pct", "images_v1_historical": np.nan, "images_v4_clean": float(qc_df[qc_df["condition"] == "clean"]["shadow_flag_leaf_pct"].iloc[0]), "note": "Leaf-masked luma"},
    {"metric": "QC_Clean_Shadow_FalseFlag_Whole_pct", "images_v1_historical": np.nan, "images_v4_clean": float(qc_df[qc_df["condition"] == "clean"]["shadow_flag_whole_pct"].iloc[0]), "note": "Whole-image luma"},
]
master_df = pd.DataFrame(master_rows)
master_df.to_csv(OUT9 / "master_v1_vs_v4_table.csv", index=False)

elapsed = round(time.time() - T0, 2)
stage9_summary = {
    "stage": "EXP-09_deploy_demo",
    "image_version": "images_v4",
    "dataset_sha256": DS_SHA,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "elapsed_sec": elapsed,
    "eval_size": int(EVAL_SIZE),
    "timm_upsample_before_final": TIMM_UPSAMPLE_BEFORE,
    "standalone_parity_mbv3_ts": {"mean_abs_dS_pp": round(PARITY_DS, 5), "mean_abs_dP": round(PARITY_DP, 6), "max_abs_dP": round(float(max(dp_list)), 6)},
    "qc_bounds_clean_train_valid": QC_BOUNDS,
    "cost_scale_matched_s8": COST_SCALE,
    "onnx_exported": False,
    "exported_models": exported_files,
}
stage9b_summary = {
    "stage": "EXP-09b_alignment_edge_cal",
    "image_version": "images_v4",
    "dataset_sha256": DS_SHA,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "stress_variants_run": [x[0] for x in STRESS_RUN_LIST],
    "r34_m4_parity": {"reg": LOCKED_REG, "sig_floor": best_sf, "loo_conformal": USE_LOO_CONFORMAL, "max_abs_dP": max_dp_r34},
    "edge_c_grid_extended": C_GRID_EXT,
    "mbv3_at_ceiling": bool(edge_cmp[edge_cmp["model"] == "MBV3_SegOnly"]["C_at_ceiling"].iloc[0]),
    "apr_sep_mean_abs_ratio_R2_minus_1": s8_sum["apr_sep_mean_abs_ratio_R2_minus_1"],
}
(OUT9 / "stage9_summary.json").write_text(json.dumps(stage9_summary, indent=2))
(OUT9B / "stage9b_summary.json").write_text(json.dumps(stage9b_summary, indent=2))

print("\nMaster V1 (Historical) vs V4 (Clean) Table:")
print(master_df.to_string(index=False))
print("\n" + "=" * 84)
print(f"SEALED EXP-09 & 09b in {elapsed:.1f}s ({elapsed/60:.2f} min)")
print(f"  09_deploy_demo         -> {OUT9}")
print(f"  09b_alignment_edge_cal -> {OUT9B}")
print("=== END_CELL12 ===")


# # **`Cell 13 (Read-Only Final Audit & Master Paper Table Lock — CPU)`**

# In[1]:

# === CELL 13 | READ-ONLY FINAL AUDIT, COST-MATRIX RECONCILIATION & MASTER PAPER TABLE LOCK ===
# Zero writes by default (pure CPU, reads sealed runs/images_v4 & optional runs/images_v1 artifacts).
import json
from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 220)

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
if not ROOT.exists():
    from google.colab import drive
    drive.mount("/content/drive")
assert ROOT.exists(), f"Workspace not found: {ROOT}"

V4 = ROOT / "runs/images_v4"
V1 = ROOT / "runs/images_v1"

print("=== START_CELL13 | READ-ONLY AUDIT | images_v4 ===")

# -------------------------------------------------------------------------
# Helper functions (defensive schema resolution, zero hard assumptions)
# -------------------------------------------------------------------------
def find_col(df, candidates, required=True):
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for c in df.columns:
            if cand.lower() in c.lower():
                return c
    if required:
        raise KeyError(f"Could not find any of {candidates} in {list(df.columns)}")
    return None

def find_prob_cols(df, prefix_groups):
    cols_lower = {c.lower(): c for c in df.columns}
    for grp in prefix_groups:
        if all(g.lower() in cols_lower for g in grp):
            return [cols_lower[g.lower()] for g in grp]
    return None

def digitize_exact_cuts(s_vals):
    s = np.asarray(s_vals, dtype=np.float64)
    return np.where(s <= 0.0, 0, np.where(s < 10.0, 1, np.where(s < 20.0, 2, np.where(s < 30.0, 3, 4))))

def make_b0_hard(y_pred_seg, n_cls=5, eps=1e-6):
    P = np.full((len(y_pred_seg), n_cls), eps / (n_cls - 1), dtype=np.float64)
    P[np.arange(len(y_pred_seg)), np.asarray(y_pred_seg, dtype=int)] = 1.0 - eps
    return P

def safe_probs(P):
    P = np.clip(np.asarray(P, dtype=np.float64), 1e-12, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def build_L_script(lam):
    L = np.zeros((3, 5), dtype=np.float64)
    L[1, 0], L[2, 0], L[2, 1] = 1.0, 2.0, 1.0
    L[0, 1] = 0.50 * lam
    L[0, 2] = 1.50 * lam
    L[1, 2] = 0.75 * lam
    L[0, 3] = L[0, 4] = 2.50 * lam
    L[1, 3] = L[1, 4] = 1.25 * lam
    return L

def build_L_custom(lam, tier_map, fp_step, fn_01, fn_02, fn_12, fn_03, fn_13, fn_04=None, fn_14=None):
    # tier_map: "0_1_234" -> {0}->A0, {1}->A1, {2,3,4}->A2 ; "0_12_34" -> {0}->A0, {1,2}->A1, {3,4}->A2
    fn_04 = fn_03 if fn_04 is None else fn_04
    fn_14 = fn_13 if fn_14 is None else fn_14
    L = np.zeros((3, 5), dtype=np.float64)
    if tier_map == "0_1_234":
        L[1, 0] = fp_step
        L[2, 0] = 2.0 * fp_step
        L[2, 1] = fp_step
        L[0, 1] = fn_01 * lam
        L[0, 2] = fn_02 * lam
        L[1, 2] = fn_12 * lam
        L[0, 3] = fn_03 * lam
        L[1, 3] = fn_13 * lam
        L[0, 4] = fn_04 * lam
        L[1, 4] = fn_14 * lam
    else:  # "0_12_34"
        L[1, 0] = fp_step
        L[2, 0] = 2.0 * fp_step
        L[2, 1] = fp_step
        L[2, 2] = fp_step
        L[0, 1] = fn_01 * lam
        L[0, 2] = fn_02 * lam
        L[0, 3] = fn_03 * lam
        L[1, 3] = fn_13 * lam
        L[0, 4] = fn_04 * lam
        L[1, 4] = fn_14 * lam
    return L

def eval_cost100(P, y_true, L_mat):
    exp_loss = P @ L_mat.T
    acts = np.argmin(exp_loss, axis=1)
    return 100.0 * float(np.mean(L_mat[acts, y_true]))

# -------------------------------------------------------------------------
# [1/6] Cross-Stage SHA-256, Params & Deployment Bundle Parity Check
# -------------------------------------------------------------------------
print("\n[1/6] Cross-Stage SHA-256 & Key Contract Verification")
def read_json(p):
    return json.loads(p.read_text()) if p.exists() else None

s1_rep = read_json(V4 / "01_manifest/audit_report.json")
s2_win = read_json(V4 / "02_visual_models/winner_info.json")
s3_cal = read_json(V4 / "03_calibration/calibration_params.json")
s4_fus = read_json(V4 / "04_fusion/fusion_summary.json")
s5_aud = read_json(V4 / "05_final_audit/final_audit_report.json")
s6_sum = read_json(V4 / "06_robustness_stress/stage6_summary.json")
s7_sum = read_json(V4 / "07_backbone_ablation/stage7_summary.json")
s8_sum = read_json(V4 / "08_monthly_fusion_utility/stage8_summary.json")
s9_sum = read_json(V4 / "09_deploy_demo/stage9_summary.json")
s9b_sum = read_json(V4 / "09b_alignment_edge_cal/stage9b_summary.json")
bundle_cfg = read_json(V4 / "09_deploy_demo/deployment_bundle_config.json")

sha_map = {
    "S1_manifest": (s1_rep or {}).get("dataset_sha256"),
    "S2_visual": (s2_win or {}).get("dataset_sha256"),
    "S3_cal": (s3_cal or {}).get("dataset_sha256"),
    "S4_fusion": (s4_fus or {}).get("dataset_sha256"),
    "S5_audit": (s5_aud or {}).get("dataset_sha256"),
    "S6_stress": (s6_sum or {}).get("dataset_sha256"),
    "S7_ablation": (s7_sum or {}).get("dataset_sha256"),
    "S8_upstream_S3": ((s8_sum or {}).get("upstream_hashes") or {}).get("S3"),
    "S8_upstream_S4": ((s8_sum or {}).get("upstream_hashes") or {}).get("S4"),
    "S8_upstream_S6": ((s8_sum or {}).get("upstream_hashes") or {}).get("S6"),
    "S9_deploy": (s9_sum or {}).get("dataset_sha256"),
    "S9b_edge_cal": (s9b_sum or {}).get("dataset_sha256"),
}
uniq_shas = {v for v in sha_map.values() if v is not None}
for k, v in sha_map.items():
    print(f"  {k:<16}: {v[:16] + '...' if v else 'MISSING'}")
print(f"  -> Unique non-null SHAs: {len(uniq_shas)} (expected 1) | match={len(uniq_shas)==1}")

print("\n  Key JSON locks:")
print("  S3 R34 locked   :", {
    "winner": s3_cal["winner_calibrator"],
    "C": s3_cal["hurdle_params"].get("C"),
    "w": round(s3_cal["hurdle_params"]["w"], 4),
    "b": round(s3_cal["hurdle_params"]["b"], 4),
    "cond_theta_raw": [round(x, 4) for x in s3_cal["cond_theta_raw"]],
    "conformal_q_hat": round(s3_cal["conformal_q_hat"], 4),
    "cov_dis_test": s3_cal["conformal_coverage"]["test_diseased"],
    "width_dis_pp": s3_cal["conformal_coverage"]["test_mean_width_dis_pp"],
})
print("  S4 fusion       :", {
    "default_gamma": s4_fus["default_gamma"],
    "p99_flip_all_pct": s4_fus["p99_flip_all_pct"],
    "p99_flip_healthy_pct": s4_fus["p99_flip_healthy_pct"],
    "test_matched_dNLL": s4_fus["test_matched_gamma15_dNLL"],
    "test_adv_dNLL": s4_fus["test_adversarial_gamma15_dNLL"],
})
print("  S8 summary      :", {
    "apr_sep_ratio_err": s8_sum["apr_sep_mean_abs_ratio_R2_minus_1"],
    "s6_clean_vs_s3_mean_abs_dP": s8_sum["parity_checks"].get("s6_clean_vs_s3_mean_abs_dP"),
    "artifacts": sorted(p.name for p in (V4 / "08_monthly_fusion_utility").iterdir()),
})
print("  S9 / S9b locks  :", {
    "cost_scale_matched_s8": s9_sum.get("cost_scale_matched_s8"),
    "r34_m4_parity": s9b_sum.get("r34_m4_parity"),
    "mbv3_at_ceiling": s9b_sum.get("mbv3_at_ceiling"),
    "edge_c_grid_extended": s9b_sum.get("edge_c_grid_extended"),
})
if bundle_cfg is not None:
    ec = bundle_cfg.get("edge_calibration_m4", {})
    print("  Bundle cfg      :", {
        "primary_edge_model_tags": bundle_cfg.get("primary_edge_model_tags"),
        "edge_C": (ec.get("hurdle_params") or {}).get("C"),
        "edge_q_hat": round(float(ec["conformal_q_hat"]), 4) if "conformal_q_hat" in ec else None,
        "fusion_p99_flip_all_pct": (bundle_cfg.get("fusion") or {}).get("p99_flip_all_pct"),
    })
else:
    print("  Bundle cfg      : MISSING")

# Check Drive root for TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md
ts_v4_drive = ROOT / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md"
print(f"  Drive root TRUTH_SOURCE_V4 synced: {ts_v4_drive.exists()} ({ts_v4_drive})")

# -------------------------------------------------------------------------
# [2/6] EXP-08 Cost Matrix Scale Reconciliation (S8 10.82 vs Cell 12 8.25)
# -------------------------------------------------------------------------
print("\n[2/6] EXP-08 Cost Matrix Reconciliation (All 21 rows of cost_utility_3tier_sweep.csv)")
s8_sweep = pd.read_csv(V4 / "08_monthly_fusion_utility/cost_utility_3tier_sweep.csv")
s8_triage = pd.read_csv(V4 / "08_monthly_fusion_utility/scouting_triage_curves.csv")
s3_df = pd.read_parquet(V4 / "03_calibration/visual_probs_calibrated.parquet")
s6_df = pd.read_parquet(V4 / "06_robustness_stress/stress_per_image_preds.parquet")

print("  s3 cols:", list(s3_df.columns))
print("  s6 cols:", list(s6_df.columns))

split_col_s3 = find_col(s3_df, ["split"])
id_col_s3 = find_col(s3_df, ["image_id"])
y_col_s3 = find_col(s3_df, ["severity_idx", "y_true", "true_idx", "label_idx"])
p_cols_s3 = find_prob_cols(s3_df, [
    ["p_cal_c0", "p_cal_c1", "p_cal_c2", "p_cal_c3", "p_cal_c4"],
    ["p_m4_c0", "p_m4_c1", "p_m4_c2", "p_m4_c3", "p_m4_c4"],
    ["p_vis_c0", "p_vis_c1", "p_vis_c2", "p_vis_c3", "p_vis_c4"],
    ["p_c0", "p_c1", "p_c2", "p_c3", "p_c4"],
    ["prob_c0", "prob_c1", "prob_c2", "prob_c3", "prob_c4"],
])
assert p_cols_s3 is not None, f"Could not resolve 5 probability cols in s3: {list(s3_df.columns)}"

s3_test = s3_df[s3_df[split_col_s3].astype(str).str.lower() == "test"].sort_values(id_col_s3).reset_index(drop=True)
test_ids = set(s3_test[id_col_s3])
y_true_clean = s3_test[y_col_s3].to_numpy(dtype=int)

yp_col_s3 = find_col(s3_test, ["seg_pred_idx", "y_pred_seg", "pred_seg_idx", "pred_cls_seg", "pred_idx"], required=False)
spred_col_s3 = find_col(s3_test, ["s_pred", "sev_pred"], required=False)
if yp_col_s3 is not None:
    yp_clean_col = s3_test[yp_col_s3].to_numpy(dtype=int)
elif spred_col_s3 is not None:
    yp_clean_col = digitize_exact_cuts(s3_test[spred_col_s3].to_numpy(dtype=np.float64))
else:
    yp_clean_col = np.argmax(s3_test[p_cols_s3].to_numpy(dtype=np.float64), axis=1)

# Build Clean, L2_Mod_All6, L3_Sev_All6 cohorts from Stage 6 parquet
id_col_s6 = find_col(s6_df, ["image_id"])
cond_col_s6 = find_col(s6_df, ["condition"])
split_col_s6 = find_col(s6_df, ["split"], required=False)
y_col_s6 = find_col(s6_df, ["severity_idx", "y_true", "true_idx", "label_idx"], required=False)
p_cols_s6 = find_prob_cols(s6_df, [
    ["p_cal_c0", "p_cal_c1", "p_cal_c2", "p_cal_c3", "p_cal_c4"],
    ["p_m4_c0", "p_m4_c1", "p_m4_c2", "p_m4_c3", "p_m4_c4"],
])
assert p_cols_s6 is not None, f"Could not resolve s6 prob cols: {list(s6_df.columns)}"

s6_test = s6_df[s6_df[split_col_s6].astype(str).str.lower() == "test"].copy() if split_col_s6 else s6_df[s6_df[id_col_s6].isin(test_ids)].copy()
s6_test["_cond_l"] = s6_test[cond_col_s6].astype(str).str.lower()
yp_col_s6 = find_col(s6_test, ["seg_pred_idx", "y_pred_seg", "pred_seg_idx", "pred_idx"], required=False)
spred_col_s6 = find_col(s6_test, ["s_pred", "sev_pred"], required=False)

id2y = dict(zip(s3_test[id_col_s3], y_true_clean))
cohorts_s6 = {
    "Clean": s6_test[s6_test["_cond_l"] == "clean"].sort_values(id_col_s6).reset_index(drop=True),
    "L2_Mod_All6": s6_test[s6_test["_cond_l"].str.endswith("_l2")].reset_index(drop=True),
    "L3_Sev_All6": s6_test[s6_test["_cond_l"].str.endswith("_l3")].reset_index(drop=True),
}
cohort_arrays = {}
for cname, cdf in cohorts_s6.items():
    yc = cdf[y_col_s6].to_numpy(dtype=int) if y_col_s6 else np.array([id2y[i] for i in cdf[id_col_s6]], dtype=int)
    Pm = safe_probs(cdf[p_cols_s6].to_numpy(dtype=np.float64))
    if yp_col_s6 is not None:
        yp = cdf[yp_col_s6].to_numpy(dtype=int)
    elif spred_col_s6 is not None:
        yp = digitize_exact_cuts(cdf[spred_col_s6].to_numpy(dtype=np.float64))
    else:
        yp = np.argmax(Pm, axis=1)
    cohort_arrays[cname] = (Pm, make_b0_hard(yp), yc, yp)
    print(f"  Cohort {cname:<12}: n={len(cdf)} rows")

# Print Clean confusion pairs (pred vs true)
clean_Pm, clean_Pb0, clean_y, clean_yp = cohort_arrays["Clean"]
errs = [(str(cohorts_s6["Clean"].loc[i, id_col_s6]), int(clean_y[i]), int(clean_yp[i]), int(np.argmax(clean_Pm[i])))
        for i in range(len(clean_y)) if (clean_y[i] != clean_yp[i]) or (clean_y[i] != np.argmax(clean_Pm[i]))]
print(f"  Clean misclassified (image_id, y_true, y_pred_seg, y_pred_m4): n={len(errs)}")
for e in errs:
    print("   ", e)

# Print exact L_script confusion breakdown on Clean
print("\n  Exact 21-row fit check against cost_utility_3tier_sweep.csv (target: max|err| <= 0.01):")
def score_candidate(make_fn):
    b0_errs, m4_errs, rows = [], [], []
    for _, r in s8_sweep.iterrows():
        cname = r["cohort"]
        lam = float(r["lambda_FN_FP"])
        Pm, Pb0, yc, _ = cohort_arrays[cname]
        L = make_fn(lam)
        cb0 = eval_cost100(Pb0, yc, L)
        cm4 = eval_cost100(Pm, yc, L)
        b0_errs.append(abs(cb0 - float(r["cost100_B0_Hard"])))
        m4_errs.append(abs(cm4 - float(r["cost100_M4_Calibrated"])))
        rows.append((cname, int(lam), float(r["cost100_B0_Hard"]), round(cb0, 2), float(r["cost100_M4_Calibrated"]), round(cm4, 2)))
    return max(b0_errs), max(m4_errs), float(np.mean(b0_errs)), float(np.mean(m4_errs)), rows

named_cands = [
    ("L_script (plb_triage_inference.py)", build_L_script),
    ("0.5 * L_script (Cell 12)", lambda lam: 0.5 * build_L_script(lam)),
    ("L_01234_halfstep_0.5_1.0_1.5", lambda lam: build_L_custom(lam, "0_1_234", 0.5, 0.5, 1.0, 0.5, 1.5, 1.0)),
    ("L_01234_halfstep_0.5_1.5_2.5", lambda lam: build_L_custom(lam, "0_1_234", 0.5, 0.5, 1.5, 0.5, 2.5, 1.0)),
    ("L_01234_halfstep_0.5_1.5_2.0", lambda lam: build_L_custom(lam, "0_1_234", 0.5, 0.5, 1.5, 0.5, 2.0, 1.0)),
    ("L_01234_halfstep_0.5_1.0_2.0", lambda lam: build_L_custom(lam, "0_1_234", 0.5, 0.5, 1.0, 0.5, 2.0, 1.0)),
    ("L_01234_unitstep_1_1_1.5_2.5", lambda lam: build_L_custom(lam, "0_1_234", 1.0, 0.5, 1.5, 0.5, 2.5, 1.25)),
    ("L_01234_halfstep_0.5_1.0_1.5_1.25", lambda lam: build_L_custom(lam, "0_1_234", 0.5, 0.5, 1.0, 0.5, 1.5, 1.25)),
    ("L_012_34_unit_1_1.0", lambda lam: build_L_custom(lam, "0_12_34", 1.0, 1.0, 1.0, 0.0, 2.0, 1.0)),
    ("L_012_34_half_0.5_1.0", lambda lam: build_L_custom(lam, "0_12_34", 0.5, 0.5, 0.5, 0.0, 1.5, 1.0)),
]
for label, fn in named_cands:
    mb0, mm4, ab0, am4, _ = score_candidate(fn)
    print(f"    {label:<36} | B0 max|err|={mb0:6.2f} (mean={ab0:5.2f}) | M4 max|err|={mm4:6.2f} (mean={am4:5.2f})")

# Systematic grid search over clean canonical cost weights to recover exact EXP-08 matrix
best = (1e9, None, None, None)
for tier_map in ("0_1_234", "0_12_34"):
    for fp_step in (0.5, 1.0, 2.0):
        for fn_01 in (0.25, 0.5, 1.0):
            for fn_02 in (0.5, 0.75, 1.0, 1.5, 2.0):
                fn_12_opts = (0.0,) if tier_map == "0_12_34" else (0.25, 0.375, 0.5, 0.75, 1.0)
                for fn_12 in fn_12_opts:
                    for fn_03 in (1.0, 1.5, 2.0, 2.5, 3.0):
                        for fn_13 in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                            def _mk(lam, tm=tier_map, fs=fp_step, a=fn_01, b=fn_02, c=fn_12, d=fn_03, e=fn_13):
                                return build_L_custom(lam, tm, fs, a, b, c, d, e)
                            mb0, mm4, ab0, am4, _ = score_candidate(_mk)
                            sc = max(mb0, mm4) + 0.01 * (ab0 + am4)
                            if sc < best[0]:
                                best = (sc, (tier_map, fp_step, fn_01, fn_02, fn_12, fn_03, fn_13), (mb0, mm4, ab0, am4), _mk)

_, bparams, berrs, best_fn = best
print(f"\n  BEST GRID MATCH: tier={bparams[0]}, fp_step={bparams[1]}, (fn_01={bparams[2]}, fn_02={bparams[3]}, fn_12={bparams[4]}, fn_03={bparams[5]}, fn_13={bparams[6]})")
print(f"    B0 max|err|={berrs[0]:.3f} (mean={berrs[2]:.3f}) | M4 max|err|={berrs[1]:.3f} (mean={berrs[3]:.3f})")
print("  Exact BEST L(lam=10) matrix [rows=A0,A1,A2 | cols=C0,C1,C2,C3,C4+]:")
print(pd.DataFrame(best_fn(10.0), index=["A0","A1","A2"], columns=["C0","C1","C2","C3","C4+"]))
_, _, _, _, detail_rows = score_candidate(best_fn)
det_df = pd.DataFrame(detail_rows, columns=["cohort","lam","s8_B0","fit_B0","s8_M4","fit_M4"])
det_df["dB0"] = (det_df["fit_B0"] - det_df["s8_B0"]).round(2)
det_df["dM4"] = (det_df["fit_M4"] - det_df["s8_M4"]).round(2)
print(det_df.to_string(index=False))

# Compare L_script(lam=10) vs 0.5*L_script(lam=10) side by side
print("\n  L_script (plb_triage_inference.py) at lam=10:")
print(pd.DataFrame(build_L_script(10.0), index=["A0","A1","A2"], columns=["C0","C1","C2","C3","C4+"]))

# Check if EXP-08 scouting_triage_curves.csv defer=0 matches S8 M4 lam=10
print("\n  S8 scouting_triage_curves.csv defer_pct=0 sanity:")
print(s8_triage[s8_triage["defer_pct"] == 0][["cohort","lambda_FN_FP","uncertainty_proxy","auto_cost100_retained","total_cost100_c25"]].drop_duplicates(["cohort","uncertainty_proxy"]).to_string(index=False))

# Also print exact B0_Hard & M4_Calibrated Cost100 for R34/MBV3/ConvNeXt under BOTH 0.5*L_script and best_fn (if per-image parquets exist)
print("\n  NOTE: Reconciling 09b triage_fixed_3arch_lam10.csv (0.5*L_script) vs EXP-08 best-fit matrix at lam=10, defer=0%:")
for label_m, pfile in [
    ("R34_V2_SegCORAL", V4 / "06_robustness_stress/stress_per_image_preds.parquet"),
    ("MBV3_SegOnly", V4 / "09b_alignment_edge_cal/MBV3_SegOnly_stress_per_image.parquet"),
    ("ConvNeXt_SegCORAL", V4 / "09b_alignment_edge_cal/ConvNeXt_SegCORAL_stress_per_image.parquet"),
]:
    if not pfile.exists():
        print(f"    {label_m}: parquet missing")
        continue
    dfm = pd.read_parquet(pfile)
    if split_col := find_col(dfm, ["split"], required=False):
        dfm = dfm[dfm[split_col].astype(str).str.lower() == "test"].copy()
    else:
        dfm = dfm[dfm[find_col(dfm, ["image_id"])].isin(test_ids)].copy()
    dfm["_cond_l"] = dfm[find_col(dfm, ["condition"])].astype(str).str.lower()
    pcols_m = find_prob_cols(dfm, [
        ["p_cal_c0","p_cal_c1","p_cal_c2","p_cal_c3","p_cal_c4"],
        ["p_m4_c0","p_m4_c1","p_m4_c2","p_m4_c3","p_m4_c4"],
    ])
    ycol_m = find_col(dfm, ["severity_idx","y_true","true_idx","label_idx"], required=False)
    idcol_m = find_col(dfm, ["image_id"])
    if pcols_m is None:
        print(f"    {label_m}: prob cols not found in {list(dfm.columns)}")
        continue
    for cname, mask in [
        ("Clean", dfm["_cond_l"] == "clean"),
        ("L2_Mod_All6", dfm["_cond_l"].str.endswith("_l2")),
        ("L3_Sev_All6", dfm["_cond_l"].str.endswith("_l3")),
        ("random_occlusion_L3", dfm["_cond_l"] == "random_occlusion_l3"),
    ]:
        sub = dfm[mask]
        if len(sub) == 0:
            continue
        Pm = safe_probs(sub[pcols_m].to_numpy(dtype=np.float64))
        ym = sub[ycol_m].to_numpy(dtype=int) if ycol_m else np.array([id2y[i] for i in sub[idcol_m]], dtype=int)
        c_half = eval_cost100(Pm, ym, 0.5 * build_L_script(10.0))
        c_full = eval_cost100(Pm, ym, build_L_script(10.0))
        c_s8fit = eval_cost100(Pm, ym, best_fn(10.0))
        print(f"    {label_m:<18} | {cname:<20} (n={len(sub):3d}) | 0.5*L_script={c_half:6.2f} | 1.0*L_script={c_full:6.2f} | S8_fit={c_s8fit:6.2f}")

# -------------------------------------------------------------------------
# [3/6] Full 19-Condition Side-by-Side Stress Table (R34 vs ConvNeXt vs MBV3)
# -------------------------------------------------------------------------
print("\n[3/6] Full 19-Condition Stress Comparison: R34_V2_SegCORAL vs ConvNeXt_SegCORAL vs MBV3_SegOnly")
st3 = pd.read_csv(V4 / "09b_alignment_edge_cal/stress_3arch_header_locked.csv")
cond_order = [
    "clean",
    "brightness_shadow_L1","brightness_shadow_L2","brightness_shadow_L3",
    "overexposure_glare_L1","overexposure_glare_L2","overexposure_glare_L3",
    "gaussian_blur_L1","gaussian_blur_L2","gaussian_blur_L3",
    "jpeg_compression_L1","jpeg_compression_L2","jpeg_compression_L3",
    "white_balance_drift_L1","white_balance_drift_L2","white_balance_drift_L3",
    "random_occlusion_L1","random_occlusion_L2","random_occlusion_L3",
]
short = {"R34_V2_SegCORAL": "R34", "ConvNeXt_SegCORAL": "CNX", "MBV3_SegOnly": "MBV3"}
st3["m"] = st3["model"].map(short)

for metric, label in [
    ("QWK_m4", "QWK_m4 (higher better)"),
    ("NLL_m4", "NLL_m4 (lower better)"),
    ("Sev_MAE_pp", "Sev_MAE_pp (lower better)"),
    ("DisDice", "DisDice (higher better)"),
    ("HFP_m4_pct", "HFP_m4_pct (lower better)"),
    ("Conf90_Cov_Dis", "Conf90_Cov_Dis (target 0.90)"),
]:
    piv = st3.pivot(index="condition", columns="m", values=metric).reindex(cond_order)[["R34","CNX","MBV3"]]
    piv["CNX-R34"] = (piv["CNX"] - piv["R34"]).round(4)
    print(f"\n  --- {label} ---")
    print(piv.round(4).to_string())

# Aggregates by slice
print("\n  --- Aggregate Stress Summary (R34 vs CNX vs MBV3) ---")
agg_rows = []
for sname, sdf in [
    ("Clean (1)", st3[st3["level"] == 0]),
    ("Mean L1 (6)", st3[st3["level"] == 1]),
    ("Mean L2 (6)", st3[st3["level"] == 2]),
    ("Mean L3 (6)", st3[st3["level"] == 3]),
    ("Mean All 18 Corr", st3[st3["level"] > 0]),
]:
    for mod in ["R34_V2_SegCORAL", "ConvNeXt_SegCORAL", "MBV3_SegOnly"]:
        sub = sdf[sdf["model"] == mod]
        agg_rows.append({
            "Slice": sname, "Model": short[mod],
            "QWK_m4": round(sub["QWK_m4"].mean(), 4),
            "QWK_m4_min": round(sub["QWK_m4"].min(), 4),
            "NLL_m4": round(sub["NLL_m4"].mean(), 4),
            "NLL_m4_max": round(sub["NLL_m4"].max(), 4),
            "MAE_pp": round(sub["Sev_MAE_pp"].mean(), 3),
            "DisDice": round(sub["DisDice"].mean(), 4),
            "HFP_m4%": round(sub["HFP_m4_pct"].mean(), 2),
            "Cov90_Dis": round(sub["Conf90_Cov_Dis"].mean(), 4),
            "Width_Dis": round(sub["Conf90_Width_Dis_pp"].mean(), 3),
        })
print(pd.DataFrame(agg_rows).to_string(index=False))

# Head-to-head win counts across 18 corrupted conditions (R34 vs CNX)
p_qwk = st3[st3["level"]>0].pivot(index="condition", columns="m", values="QWK_m4")
p_nll = st3[st3["level"]>0].pivot(index="condition", columns="m", values="NLL_m4")
p_hfp = st3[st3["level"]>0].pivot(index="condition", columns="m", values="HFP_m4_pct")
print("\n  Head-to-head across 18 corrupted conditions (R34 vs CNX):")
print(f"    QWK_m4 : R34 wins={(p_qwk['R34']>p_qwk['CNX']).sum()} | CNX wins={(p_qwk['CNX']>p_qwk['R34']).sum()} | ties={(p_qwk['R34']==p_qwk['CNX']).sum()}")
print(f"    NLL_m4 : R34 wins={(p_nll['R34']<p_nll['CNX']).sum()} | CNX wins={(p_nll['CNX']<p_nll['R34']).sum()} | ties={(p_nll['R34']==p_nll['CNX']).sum()}")
print(f"    HFP_m4%: R34 wins={(p_hfp['R34']<p_hfp['CNX']).sum()} | CNX wins={(p_hfp['CNX']<p_hfp['R34']).sum()} | ties={(p_hfp['R34']==p_hfp['CNX']).sum()}")

# -------------------------------------------------------------------------
# [4/6] Spot-Check [2/8]-[3/8] Calibration, Triage (Final 3 ConvNeXt Rows) & QC Footnotes
# -------------------------------------------------------------------------
print("\n[4/6] Calibration Table, Paired Bootstrap, Full Triage Tail & QC Footnotes")
ec_df = pd.read_csv(V4 / "09b_alignment_edge_cal/edge_calibration_comparison.csv")
print("\n  edge_calibration_comparison.csv:")
print(ec_df[["model","n_test","C_loo","C_at_ceiling","loo_bin_nll","q_hat","NLL_m4","RPS","ECE_10","QWK_seg","QWK_m4","Sev_MAE_pp","HFP_seg_pct","HFP_m4_pct","Conf90_Cov_Dis","Conf90_Width_Dis_pp"]].to_string(index=False))

epb_df = pd.read_csv(V4 / "09b_alignment_edge_cal/edge_paired_bootstrap.csv")
print("\n  edge_paired_bootstrap.csv:")
print(epb_df.to_string(index=False))

tr_df = pd.read_csv(V4 / "09b_alignment_edge_cal/triage_fixed_3arch_lam10.csv")
print(f"\n  triage_fixed_3arch_lam10.csv total rows={len(tr_df)} | last 12 rows (ConvNeXt random_occlusion_L3):")
print(tr_df.tail(12).to_string(index=False))

qc_df = pd.read_csv(V4 / "09_deploy_demo/qc_prefilter_audit.csv")
print("\n  QC footnote key rows (clean, gaussian_blur_L3, overexposure_glare_L3, random_occlusion_L3, white_balance_drift_L3):")
key_qc = ["clean","gaussian_blur_L3","overexposure_glare_L3","random_occlusion_L3","white_balance_drift_L3"]
print(qc_df[qc_df["condition"].isin(key_qc)].to_string(index=False))

# -------------------------------------------------------------------------
# [5/6] Final Backfilled Master Paper Table (images_v1 vs images_v4)
# -------------------------------------------------------------------------
print("\n[5/6] Master Paper Table Backfill Verification (images_v1 historical vs images_v4 clean)")
mt = pd.read_csv(V4 / "09_deploy_demo/master_v1_vs_v4_table.csv")

v1_s4 = read_json(V1 / "04_fusion/fusion_summary.json")
v1_s9 = read_json(V1 / "09_deploy_demo/stage9_summary.json")
v1_s9b = read_json(V1 / "09b_alignment_edge_cal/stage9b_summary.json")
v1_qc = pd.read_csv(V1 / "09_deploy_demo/qc_prefilter_audit.csv") if (V1 / "09_deploy_demo/qc_prefilter_audit.csv").exists() else None

backfill = {}
if v1_s9:
    backfill["Fusion_P99_Flip_pct"] = (v1_s9.get("standalone_parity_test_n106") or {}).get("p99_flip_ref_pct")
if v1_s9b:
    backfill["Stage8_AprSep_MeanAbs_RatioR2_Minus1"] = (v1_s9b.get("estimator_alignment_mean_abs_ratioR2_minus_1_aprsep") or {}).get("aligned_meanp_non_test")
    for row in v1_s9b.get("headline_comparison", []):
        if row.get("group") == "Clean" and "MobileNetV3" in str(row.get("model", "")):
            backfill["MBV3_SegOnly_M4_NLL"] = row.get("NLL")
            backfill["MBV3_SegOnly_M4_QWK"] = row.get("QWK")
if v1_qc is not None:
    cl_r = v1_qc[v1_qc["condition"] == "clean"]
    if len(cl_r):
        backfill["QC_Clean_Shadow_FalseFlag_Whole_pct"] = float(cl_r["flag_shadow_pct"].iloc[0])

mt_locked = mt.copy()
mt_locked["images_v1_verified_backfill"] = mt_locked.apply(
    lambda r: r["images_v1_historical"] if pd.notna(r["images_v1_historical"]) else backfill.get(r["metric"], np.nan),
    axis=1,
)
print(mt_locked[["metric","images_v1_verified_backfill","images_v4_clean","note"]].to_string(index=False))

# -------------------------------------------------------------------------
# [6/6] Directory Inventory for New-Notebook Handoff
# -------------------------------------------------------------------------
print("\n[6/6] Saved Artifact Inventory Check")
for sub in ["08_monthly_fusion_utility", "09_deploy_demo", "09b_alignment_edge_cal"]:
    d = V4 / sub
    files = sorted(p.name for p in d.iterdir()) if d.exists() else []
    print(f"  {sub} ({len(files)}): {files}")

print("\n=== END_CELL13 ===")
