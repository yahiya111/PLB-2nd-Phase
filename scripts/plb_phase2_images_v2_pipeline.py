#!/usr/bin/env python
# coding: utf-8

# Exported from: notebooks/plb_phase2_images_v2_pipeline.ipynb
# Format: nbconvert-style Python export; cell order preserved.
# Markdown cells are comments. Notebook outputs are intentionally omitted.

# <a href="https://colab.research.google.com/github/yahiya111/PLB-2nd-Phase/blob/main/plb_phase2_images_v2_pipeline.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# # **`EXP-00 | Workspace Pre-Flight, Immutability Check, Schema Inspector & Hardcoded v1 Reference Scanner`**

# In[2]:

# ==============================================================================
# EXP-00 | Workspace Pre-Flight, Immutability Check & Hardcoded v1 Scanner
# Strictly READ-ONLY (does not write anything to Google Drive)
# ==============================================================================
import hashlib
import json
import os
import re
import tarfile
from pathlib import Path

import pandas as pd
import torch
import yaml
from google.colab import drive

# --- 1. Mount Drive & Verify Workspace ---
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
assert ROOT.exists(), f"Workspace root not found: {ROOT}"

FROZEN_SENSOR = ROOT / "frozen_sensor"
REG_V1 = ROOT / "data_registry" / "images_v1"
REG_V2 = ROOT / "data_registry" / "images_v2"
RUNS_V1 = ROOT / "runs" / "images_v1"
RUNS_V2 = ROOT / "runs" / "images_v2"
CFG_PATH = ROOT / "pipeline_config.yaml"

EXPECTED_SENSOR_SHA = "e846c3b44c1089a6b43fa31156cf72244eb19249eaed176bdbe828338a968cac"
OLD_V1_DATASET_SHA = "e918913b10bac7b6cb75b22db49c8b09f1af47346ac600dd3114c2f9e4ce5f09"
EXPECTED_V2_TAR_PREFIX = "efb1c6362881303f"

print("=" * 78)
print("EXP-00 | PLB PHASE 2 PRE-FLIGHT AUDIT (READ-ONLY)")
print("=" * 78)
print(f"Workspace Root : {ROOT}")
print(f"CUDA available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device     : {torch.cuda.get_device_name(0)}")
else:
    print("REMINDER       : CPU-only runtime is OK for EXP-00/EXP-01. Switch to T4 GPU before EXP-02!")

# Check possible duplicate workspace folder names in MyDrive root
dup_ws = [p.name for p in Path("/content/drive/MyDrive").iterdir() if "2nd Phase PLB" in p.name]
print(f"MyDrive matches: {dup_ws}")

# --- 2. Check pipeline_config.yaml ---
print("\n[1/6] Checking pipeline_config.yaml ...")
assert CFG_PATH.exists(), f"Missing config: {CFG_PATH}"
with open(CFG_PATH, "r", encoding="utf-8") as f:
    cfg_text = f.read()
cfg = yaml.safe_load(cfg_text) or {}
active_ver = cfg.get("active_image_version")
print(f"  active_image_version = {active_ver}")
print(f"  top-level keys       = {list(cfg.keys())}")
print(f"  backup bak_v1 exists = {(ROOT / 'pipeline_config.yaml.bak_v1').exists()}")
if active_ver != "images_v2":
    raise AssertionError(f"Expected active_image_version == 'images_v2', got {active_ver!r}")

# --- 3. Verify frozen_sensor/ locked_split_sha256 ---
print("\n[2/6] Checking frozen_sensor/ immutability hash ...")
assert FROZEN_SENSOR.exists(), f"Missing {FROZEN_SENSOR}"
freeze_manifest_path = FROZEN_SENSOR / "FREEZE_MANIFEST.json"
found_sensor_hash = False
if freeze_manifest_path.exists():
    fm_text = freeze_manifest_path.read_text(encoding="utf-8")
    found_sensor_hash = EXPECTED_SENSOR_SHA in fm_text
    print(f"  FREEZE_MANIFEST.json found | locked_split_sha256 match = {found_sensor_hash}")
else:
    print("  WARNING: FREEZE_MANIFEST.json not found!")

# --- 4. Verify data_registry/images_v2/ bundle ---
print("\n[3/6] Inspecting data_registry/images_v2/ bundle ...")
req_v2_files = ["dataset.tar", "bundle_manifest.json", "source_info.json", "dedup_audit_map.csv"]
for fname in req_v2_files:
    p = REG_V2 / fname
    status = f"{p.stat().st_size / (1024*1024):.2f} MB" if p.exists() else "MISSING"
    print(f"  {fname:<25s}: {status}")
    assert p.exists(), f"Missing required v2 bundle file: {p}"

def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()

v2_tar_path = REG_V2 / "dataset.tar"
v2_tar_sha = sha256_file(v2_tar_path)
print(f"  dataset.tar sha256      : {v2_tar_sha}")
assert v2_tar_sha.startswith(EXPECTED_V2_TAR_PREFIX), (
    f"tar_sha256 mismatch! Expected prefix {EXPECTED_V2_TAR_PREFIX}, got {v2_tar_sha}"
)

with tarfile.open(v2_tar_path, "r:*") as tf:
    members = [m.name for m in tf.getmembers() if m.isfile()]
    print(f"  tar total files         : {len(members)}")
    print(f"  tar sample paths (first 6): {members[:6]}")

bm = json.loads((REG_V2 / "bundle_manifest.json").read_text(encoding="utf-8"))
si = json.loads((REG_V2 / "source_info.json").read_text(encoding="utf-8"))
dm = pd.read_csv(REG_V2 / "dedup_audit_map.csv")
print(f"  bundle_manifest keys    : {list(bm.keys())}")
print(f"  source_info keys        : {list(si.keys())}")
print(f"  dedup_audit_map shape   : {dm.shape} | cols = {list(dm.columns)}")

# --- 5. Read-only Schema Check of runs/images_v1/01_manifest/ ---
print("\n[4/6] Inspecting runs/images_v1/01_manifest/ contract (READ-ONLY) ...")
v1_m_dir = RUNS_V1 / "01_manifest"
v1_csv = v1_m_dir / "image_manifest.csv"
if v1_csv.exists():
    v1_df = pd.read_csv(v1_csv)
    print(f"  v1 image_manifest shape : {v1_df.shape}")
    print(f"  v1 columns              : {list(v1_df.columns)}")
    if "S_GT" in v1_df.columns and "severity_class" in v1_df.columns:
        print("  v1 S_GT range per severity_class:")
        grp = v1_df.groupby("severity_class")["S_GT"].agg(["count", "min", "max"])
        print(grp.to_string())
    if "near_boundary" in v1_df.columns:
        print(f"  v1 near_boundary counts : {v1_df['near_boundary'].value_counts(dropna=False).to_dict()}")
    print("  v1 sample row[0] keys/vals (truncated):")
    for k, v in v1_df.iloc[0].to_dict().items():
        print(f"    {k}: {str(v)[:90]}")
else:
    print("  WARNING: runs/images_v1/01_manifest/image_manifest.csv not found.")

for jname in ["stage1_audit_report.json", "audit_report.json"]:
    jp = v1_m_dir / jname
    if jp.exists():
        jobj = json.loads(jp.read_text(encoding="utf-8"))
        print(f"  v1 {jname} keys: {list(jobj.keys())}")

# Quick check of runs/images_v2 existing files
print("\n[5/6] Checking runs/images_v2/ state ...")
if RUNS_V2.exists():
    existing_v2 = sorted(p.name for p in RUNS_V2.iterdir())
    print(f"  runs/images_v2/ exists with: {existing_v2}")
else:
    print("  runs/images_v2/ does not exist yet (will be created cleanly by EXP-01).")

# --- 6. Scan Notebooks & Scripts for Hardcoded v1 References ---
print("\n[6/6] Scanning .ipynb / .py / .yaml files for hardcoded v1 references ...")
PRUNE_DIRS = {
    "runs", "data_registry", "frozen_sensor", "clean_outputs",
    "annotation_cvat_2026-12-30", "claude mask",
    "claude_mask_check_outputs_2026-12-29", ".git", "__pycache__", "archive"
}
PATTERNS = {
    "n_1108": re.compile(r"(?<![.\d])1,?108(?![.\d])"),
    "n_895": re.compile(r"(?<![.\d])895(?![.\d])"),
    "n_107": re.compile(r"(?<![.\d])107(?![.\d])"),
    "n_106": re.compile(r"(?<![.\d])106(?![.\d])"),
    "images_v1": re.compile(r"images_v1"),
    "old_sha256": re.compile(r"e918913b10bac7b6"),
    "clean_outputs_manifest": re.compile(r"clean_outputs/image_manifest"),
}

hits = []
for cur_root, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in sorted(dirnames) if d not in PRUNE_DIRS]
    for fn in sorted(filenames):
        if not fn.endswith((".ipynb", ".py", ".yaml", ".yml")):
            continue
        fp = Path(cur_root) / fn
        rel = str(fp.relative_to(ROOT))
        if fn == "pipeline_config.yaml.bak_v1":
            continue
        try:
            if fn.endswith(".ipynb"):
                nb = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
                for ci, cell in enumerate(nb.get("cells", [])):
                    if cell.get("cell_type") != "code":
                        continue
                    src = cell.get("source", "")
                    if isinstance(src, list):
                        src = "".join(src)
                    matched = [k for k, rgx in PATTERNS.items() if rgx.search(src)]
                    if matched:
                        hits.append((rel, f"cell#{ci}", matched))
            else:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                matched = [k for k, rgx in PATTERNS.items() if rgx.search(txt)]
                if matched:
                    hits.append((rel, "file", matched))
        except Exception as e:
            print(f"  SKIP {rel}: {e}")

if hits:
    print(f"  Found {len(hits)} file/cell location(s) with hardcoded v1 references:")
    for rel, loc, matched in hits[:60]:
        print(f"    - {rel} [{loc}] -> {matched}")
    if len(hits) > 60:
        print(f"    ... (+{len(hits) - 60} more)")
else:
    print("  No hardcoded v1 references found in active root .ipynb/.py/.yaml files.")

print("\nEXP-00 COMPLETE. Share any warnings/schema output above before EXP-02.")


# # **`EXP-01 | Stage 01 — images_v2 Registry Unpack, Full Pixel Audit, Leakage Gate & Canonical Manifest`**

# In[5]:

# ==============================================================================
# EXP-01 | Stage 01: images_v2 Unpack, Full Pixel Audit, Leakage Gate & Manifest
# Fixed after EXP-00:
#   1. Inspects ALL frozen_sensor/ metadata files for locked_split_sha256
#      (prints full FREEZE_MANIFEST.json before failing if mismatch persists).
#   2. Matches actual tar layout (dataset_index.csv + images/leaf_masks/lesion_masks).
#   3. Emits 100% exact 26-column v1 image_manifest.csv contract + both JSON schemas.
#   4. Cross-checks all 742 rows against dedup_audit_map.csv & bundle_manifest.json.
#   5. Uses PIL LANCZOS 64-bit dHash (D4 8-orientation) + cv2.INTER_AREA cross-check.
# Writes STRICTLY to: runs/images_v2/01_manifest/
# ==============================================================================
import hashlib
import inspect
import json
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from google.colab import drive
from PIL import Image

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

# --- 0. Paths & Immutability Guards ---
ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = ROOT / "pipeline_config.yaml"
cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8")) or {}
VERSION = cfg.get("active_image_version")
assert VERSION == "images_v2", f"Refusing to run: active_image_version={VERSION!r} (expected 'images_v2')"

REG_DIR = ROOT / "data_registry" / VERSION
FROZEN_SENSOR = ROOT / "frozen_sensor"
V1_MANIFEST_CSV = ROOT / "runs" / "images_v1" / "01_manifest" / "image_manifest.csv"
OUT_DIR = (ROOT / "runs" / VERSION / "01_manifest").resolve()
LOCAL_ROOT = Path("/content/datasets") / VERSION

for forbidden in ("images_v1", "data_registry", "frozen_sensor"):
    assert forbidden not in OUT_DIR.parts, f"Unsafe OUT_DIR contains {forbidden!r}: {OUT_DIR}"
assert str(OUT_DIR).endswith(f"runs/{VERSION}/01_manifest"), f"Unexpected OUT_DIR: {OUT_DIR}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SENSOR_SHA = "e846c3b44c1089a6b43fa31156cf72244eb19249eaed176bdbe828338a968cac"
EXPECTED_SENSOR_PREFIX = EXPECTED_SENSOR_SHA[:16]
OLD_V1_DATASET_SHA = "e918913b10bac7b6cb75b22db49c8b09f1af47346ac600dd3114c2f9e4ce5f09"
EXPECTED_V2_TAR_SHA = "efb1c6362881303f45487f836eec2a89e35dcccd9e8badee9fc208d69e14b846"

EXPECTED_TOTAL = 742
EXPECTED_SPLITS = {"train": 518, "valid": 112, "test": 112}
EXPECTED_DISEASE = {"Potato Healthy": 286, "Potato Late Blight": 456}
EXPECTED_SEV_BY_SPLIT = {
    "train": {"C0": 200, "C1": 114, "C2": 92, "C3": 58, "C4+": 54},
    "valid": {"C0": 43,  "C1": 25,  "C2": 20, "C3": 12, "C4+": 12},
    "test":  {"C0": 43,  "C1": 25,  "C2": 20, "C3": 12, "C4+": 12},
}
CLASS_ORDER = ["C0", "C1", "C2", "C3", "C4+"]
V1_EXACT_COLS = [
    "image_id", "split", "disease_label", "leaf_source", "H", "W",
    "rgb_rel", "leaf_rel", "lesion_rel", "rgb_sha256", "dhash_hex",
    "size_mismatch", "empty_leaf", "non_binary_leaf", "non_binary_lesion",
    "leaf_area_px", "lesion_raw_px", "lesion_in_leaf_px", "spillover_px",
    "spillover_ratio", "s_gt", "severity_class", "severity_idx",
    "boundary_dist_pp", "near_boundary", "label_mismatch",
]

RESAMPLE_LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS

def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()

print("=" * 78)
print(f"STAGE 1: REGISTRY UNPACK, PIXEL AUDIT & LEAKAGE GATE | VERSION = {VERSION}")
print("=" * 78)

# --- 1. Verify frozen_sensor/ Immutability (Inspect ALL metadata files) ---
print("[1/6] Verifying frozen_sensor/ & data_registry/images_v2/ integrity ...")
sensor_matches = []
sensor_hash_summary = {}
for p in sorted(FROZEN_SENSOR.rglob("*")):
    if not p.is_file() or p.stat().st_size > 2 * 1024 * 1024:
        continue
    if p.suffix.lower() not in (".json", ".yaml", ".yml", ".txt", ".md"):
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    rel = str(p.relative_to(FROZEN_SENSOR))
    if EXPECTED_SENSOR_SHA in txt:
        sensor_matches.append((rel, "exact_64"))
    elif EXPECTED_SENSOR_PREFIX in txt:
        sensor_matches.append((rel, "prefix_16"))
    if p.name in ("FREEZE_MANIFEST.json", "sensor_metadata.json"):
        try:
            obj = json.loads(txt)
            sensor_hash_summary[rel] = {
                k: v for k, v in obj.items()
                if any(tok in k.lower() for tok in ("sha", "hash", "split", "lock", "version", "freeze"))
            }
        except Exception:
            sensor_hash_summary[rel] = txt[:400]

print(f"      frozen_sensor metadata matches for {EXPECTED_SENSOR_PREFIX}... : {sensor_matches}")
if not sensor_matches:
    print("      DIAGNOSTIC — FREEZE_MANIFEST.json / sensor_metadata.json hash fields:")
    print(json.dumps(sensor_hash_summary, indent=2, default=str))
    fm_p = FROZEN_SENSOR / "FREEZE_MANIFEST.json"
    if fm_p.exists():
        print("      FULL FREEZE_MANIFEST.json:")
        print(fm_p.read_text(encoding="utf-8")[:2500])
    raise AssertionError(
        f"STOP: {EXPECTED_SENSOR_SHA} not found in any frozen_sensor/ metadata file! "
        "Review the printed FREEZE_MANIFEST.json above before proceeding."
    )

# Also record actual parquet sha256s in report for auditability (read-only)
sensor_file_hashes = {}
for sf in ("FREEZE_MANIFEST.json", "sensor_fusion_ready.parquet", "sensor_risk_predictions.parquet", "p_clim_monthly_prior.parquet"):
    sp = FROZEN_SENSOR / sf
    if sp.exists():
        sensor_file_hashes[sf] = sha256_file(sp)

# --- 2. Verify v2 Bundle & Unpack dataset.tar to Fast Local Disk ---
tar_path = REG_DIR / "dataset.tar"
bm_path = REG_DIR / "bundle_manifest.json"
si_path = REG_DIR / "source_info.json"
dm_path = REG_DIR / "dedup_audit_map.csv"
for p in (tar_path, bm_path, si_path, dm_path):
    assert p.exists(), f"Missing bundle file: {p}"

tar_sha256 = sha256_file(tar_path)
tar_bytes = int(tar_path.stat().st_size)
print(f"      Verified dataset.tar ({tar_bytes / (1024*1024):.2f} MiB / {tar_bytes / 1e6:.2f} MB) | sha256={tar_sha256}")
assert tar_sha256 == EXPECTED_V2_TAR_SHA, f"tar_sha256 mismatch: {tar_sha256} != {EXPECTED_V2_TAR_SHA}"

bundle_manifest = json.loads(bm_path.read_text(encoding="utf-8"))
source_info = json.loads(si_path.read_text(encoding="utf-8"))
dedup_map_df = pd.read_csv(dm_path)

if bundle_manifest.get("dataset_tar_sha256"):
    assert bundle_manifest["dataset_tar_sha256"] == tar_sha256, "bundle_manifest dataset_tar_sha256 mismatch!"
if bundle_manifest.get("dataset_tar_bytes"):
    assert int(bundle_manifest["dataset_tar_bytes"]) == tar_bytes, "bundle_manifest dataset_tar_bytes mismatch!"

if LOCAL_ROOT.exists():
    shutil.rmtree(LOCAL_ROOT)
LOCAL_ROOT.mkdir(parents=True, exist_ok=True)

with tarfile.open(tar_path, "r:*") as tf:
    if "filter" in inspect.signature(tarfile.TarFile.extractall).parameters:
        tf.extractall(LOCAL_ROOT, filter="data")
    else:
        tf.extractall(LOCAL_ROOT)

idx_candidates = sorted(LOCAL_ROOT.rglob("dataset_index.csv"))
assert len(idx_candidates) == 1, f"Expected exactly 1 dataset_index.csv, found: {idx_candidates}"
idx_path = idx_candidates[0]
DATASET_BASE = idx_path.parent
df_idx = pd.read_csv(idx_path)
print(f"      Extracted cleanly -> {DATASET_BASE} | dataset_index.csv shape={df_idx.shape} | cols={list(df_idx.columns)}")
assert len(df_idx) == EXPECTED_TOTAL, f"dataset_index row mismatch: {len(df_idx)} != {EXPECTED_TOTAL}"
for req_c in ("image_id", "split", "rgb_rel", "leaf_rel", "lesion_rel"):
    assert req_c in df_idx.columns, f"Missing required column {req_c!r} in dataset_index.csv: {list(df_idx.columns)}"

# --- 3. Align & Verify Exact v1 Contract Formulas (Severity, Spillover, Boundary) ---
print("[2/6] Verifying exact v1 contract formulas (read-only) ...")
v1_df = pd.read_csv(V1_MANIFEST_CSV)
assert list(v1_df.columns) == V1_EXACT_COLS, f"v1 columns changed unexpectedly: {list(v1_df.columns)}"

def infer_severity_rules(df_ref: pd.DataFrame):
    c0_max = float(df_ref.loc[df_ref["severity_class"] == "C0", "s_gt"].max())
    assert c0_max == 0.0, f"Expected C0 max s_gt == 0.0, got {c0_max}"
    cuts = []
    for i in range(1, len(CLASS_ORDER) - 1):
        lo_cls, hi_cls = CLASS_ORDER[i], CLASS_ORDER[i + 1]
        hi_of_lo = float(df_ref.loc[df_ref["severity_class"] == lo_cls, "s_gt"].max())
        lo_of_hi = float(df_ref.loc[df_ref["severity_class"] == hi_cls, "s_gt"].min())
        assert hi_of_lo <= lo_of_hi, f"Overlapping v1 ranges {lo_cls} vs {hi_cls}"
        cand_list = []
        for step in (1.0, 0.5):
            for n in range(int(np.floor(hi_of_lo / step)), int(np.ceil(lo_of_hi / step)) + 1):
                val = round(n * step, 4)
                if hi_of_lo <= val <= lo_of_hi:
                    cand_list.append(val)
        cand_list.append(round((hi_of_lo + lo_of_hi) / 2.0, 6))
        picked = None
        for val in cand_list:
            for op in ("<=", "<"):
                ok_lo = (hi_of_lo <= val) if op == "<=" else (hi_of_lo < val)
                ok_hi = (lo_of_hi > val) if op == "<=" else (lo_of_hi >= val)
                if ok_lo and ok_hi:
                    picked = (val, op)
                    break
            if picked is not None:
                break
        assert picked is not None, f"Could not separate {lo_cls} vs {hi_cls}"
        cuts.append(picked)
    return cuts

def classify_severity(s_gt: float, cuts) -> str:
    if s_gt == 0.0:
        return "C0"
    for idx, (thr, op) in enumerate(cuts, start=1):
        if (op == "<=" and s_gt <= thr) or (op == "<" and s_gt < thr):
            return CLASS_ORDER[idx]
    return CLASS_ORDER[-1]

SEV_CUTS = infer_severity_rules(v1_df)
SEV_IDX_MAP = {c: i for i, c in enumerate(CLASS_ORDER)}
assert (v1_df["s_gt"].apply(lambda x: classify_severity(float(x), SEV_CUTS)) == v1_df["severity_class"]).all()
assert (v1_df["severity_class"].map(SEV_IDX_MAP) == v1_df["severity_idx"]).all()

# Verify exact spillover_ratio denominator on v1
nz_les = v1_df[v1_df["lesion_raw_px"] > 0]
err_by_les = float(np.max(np.abs(nz_les["spillover_ratio"] - nz_les["spillover_px"] / nz_les["lesion_raw_px"])))
err_by_leaf = float(np.max(np.abs(nz_les["spillover_ratio"] - nz_les["spillover_px"] / nz_les["leaf_area_px"])))
if err_by_les < 1e-6:
    SPILL_MODE = "lesion_raw_px"
elif err_by_leaf < 1e-6:
    SPILL_MODE = "leaf_area_px"
else:
    raise AssertionError(f"Could not match v1 spillover_ratio formula (err_les={err_by_les}, err_leaf={err_by_leaf})")

# Verify exact boundary_dist_pp & near_boundary threshold on v1
v1_nz = v1_df[v1_df["s_gt"] > 0]
bdist_check = v1_nz["s_gt"].apply(lambda x: min(abs(float(x) - thr) for thr, _ in SEV_CUTS))
bdist_max_err = float(np.max(np.abs(v1_nz["boundary_dist_pp"] - bdist_check)))
assert bdist_max_err < 1e-4, f"boundary_dist_pp mismatch vs v1: max_err={bdist_max_err}"

pos_d = v1_nz.loc[v1_nz["near_boundary"], "boundary_dist_pp"]
neg_d = v1_nz.loc[~v1_nz["near_boundary"], "boundary_dist_pp"]
assert pos_d.max() <= neg_d.min(), "v1 near_boundary is not separable by boundary_dist_pp!"
mid = float((pos_d.max() + neg_d.min()) / 2.0)
near_tol_pp = round(mid * 2) / 2
if not (pos_d.max() <= near_tol_pp <= neg_d.min()):
    near_tol_pp = round(mid, 4)
# Check <= vs < operator parity
if ((v1_nz["boundary_dist_pp"] <= near_tol_pp) == v1_nz["near_boundary"]).all():
    NEAR_OP = "<="
elif ((v1_nz["boundary_dist_pp"] < near_tol_pp) == v1_nz["near_boundary"]).all():
    NEAR_OP = "<"
else:
    raise AssertionError(f"near_boundary parity failed at tol={near_tol_pp}")

# Verify v1 label_mismatch rule
v1_lm_rule = (
    ((v1_df["disease_label"] == "Potato Healthy") & (v1_df["lesion_raw_px"] > 0))
    | ((v1_df["disease_label"] != "Potato Healthy") & (v1_df["lesion_in_leaf_px"] == 0))
)
v1_lm_rule_sgt = (
    ((v1_df["disease_label"] == "Potato Healthy") & (v1_df["s_gt"] > 0))
    | ((v1_df["disease_label"] != "Potato Healthy") & (v1_df["s_gt"] == 0))
)
if (v1_lm_rule_sgt == v1_df["label_mismatch"]).all():
    LM_MODE = "s_gt"
elif (v1_lm_rule == v1_df["label_mismatch"]).all():
    LM_MODE = "lesion_px"
else:
    LM_MODE = "s_gt"  # fallback if v1 had special annotations
    print(f"      NOTE: v1 label_mismatch had {(v1_lm_rule_sgt != v1_df['label_mismatch']).sum()} diffs vs s_gt rule")

print(f"      SEV_CUTS={SEV_CUTS} | SPILL_MODE={SPILL_MODE} | near_tol={near_tol_pp} ({NEAR_OP}) | LM_MODE={LM_MODE}")

# --- 4. Direct Pixel Audit on All 742 Rows ---
print("[3/6] Running direct pixel-level audit & computing hashes (PIL + cv2 D4) ...")

def read_mask_checked(path: Path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"Failed to read mask: {path}")
    non_bin = False
    if m.ndim == 3:
        if m.shape[2] >= 3 and np.array_equal(m[:, :, 0], m[:, :, 1]) and np.array_equal(m[:, :, 1], m[:, :, 2]):
            m = m[:, :, 0]
        else:
            non_bin = True
            return None, True
    uniq = set(np.unique(m).tolist())
    if not uniq.issubset({0, 1}) and not uniq.issubset({0, 255}):
        non_bin = True
    return (m > 0), non_bin

def compute_d4_pil(gray_np: np.ndarray):
    vecs = []
    for k in range(4):
        rot = np.rot90(gray_np, k)
        for flip in (False, True):
            im = np.fliplr(rot) if flip else rot
            small = np.asarray(Image.fromarray(im).resize((9, 8), RESAMPLE_LANCZOS), dtype=np.float32)
            bits = (small[:, 1:] > small[:, :-1]).ravel()
            vecs.append(bits)
    return np.stack(vecs, axis=0)  # (8, 64) bool

def compute_d4_cv2(gray_np: np.ndarray):
    vecs = []
    for k in range(4):
        rot = np.rot90(gray_np, k)
        for flip in (False, True):
            im = np.fliplr(rot) if flip else rot
            small = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
            bits = (small[:, 1:] > small[:, :-1]).ravel()
            vecs.append(bits)
    return np.stack(vecs, axis=0)  # (8, 64) bool

def bits_to_hex(bits_bool: np.ndarray) -> str:
    val = 0
    for b in bits_bool.astype(int).tolist():
        val = (val << 1) | b
    return f"{val:016x}"

df_idx_sorted = df_idx.sort_values(["split", "image_id"]).reset_index(drop=True)
rows = []
pix_shas = []
pil_d4_list = []
cv2_d4_list = []
sat_white_gt5_leaf = 0
sat_white_gt5_full = 0
healthy_gex_lt5 = 0
res_counter = {}

for _, ir in df_idx_sorted.iterrows():
    img_id = str(ir["image_id"])
    split = str(ir["split"])
    rgb_rel = str(ir["rgb_rel"])
    leaf_rel = str(ir["leaf_rel"])
    lesion_rel = str(ir["lesion_rel"])
    disease_label = str(ir["disease_label"]) if "disease_label" in df_idx_sorted.columns else (
        "Potato Healthy" if "healthy" in img_id.lower() else "Potato Late Blight"
    )
    leaf_source = str(ir["leaf_source"]) if "leaf_source" in df_idx_sorted.columns else "images_v2_bundle"

    img_p = DATASET_BASE / rgb_rel
    leaf_p = DATASET_BASE / leaf_rel
    lesion_p = DATASET_BASE / lesion_rel
    assert img_p.is_file(), f"Missing image: {img_p}"
    assert leaf_p.is_file(), f"Missing leaf mask: {leaf_p}"
    assert lesion_p.is_file(), f"Missing lesion mask: {lesion_p}"

    with Image.open(img_p) as im_pil:
        rgb_pil = im_pil.convert("RGB")
        rgb_np = np.asarray(rgb_pil, dtype=np.uint8)
        gray_np = np.asarray(rgb_pil.convert("L"), dtype=np.uint8)
    H, W = rgb_np.shape[:2]
    res_counter[f"{H}x{W}"] = res_counter.get(f"{H}x{W}", 0) + 1

    leaf_bin, non_bin_leaf = read_mask_checked(leaf_p)
    lesion_bin, non_bin_lesion = read_mask_checked(lesion_p)
    size_mismatch = (
        leaf_bin is None or lesion_bin is None
        or leaf_bin.shape != (H, W) or lesion_bin.shape != (H, W)
    )
    if size_mismatch or non_bin_leaf or non_bin_lesion:
        leaf_area_px = 0
        lesion_raw_px = 0
        lesion_in_leaf_px = 0
        spillover_px = 0
        empty_leaf = True
        spillover_ratio = 0.0
        s_gt = 0.0
    else:
        leaf_area_px = int(leaf_bin.sum())
        empty_leaf = (leaf_area_px == 0)
        lesion_raw_px = int(lesion_bin.sum())
        lesion_in_leaf_px = int((lesion_bin & leaf_bin).sum())
        spillover_px = int((lesion_bin & (~leaf_bin)).sum())
        if SPILL_MODE == "lesion_raw_px":
            spillover_ratio = float(spillover_px / lesion_raw_px) if lesion_raw_px > 0 else 0.0
        else:
            spillover_ratio = float(spillover_px / leaf_area_px) if leaf_area_px > 0 else 0.0
        s_gt = float(100.0 * lesion_in_leaf_px / leaf_area_px) if not empty_leaf else 0.0

        # Non-blocking residual quality diagnostics (matching handoff notes)
        white_mask = np.all(rgb_np >= 250, axis=-1)
        if not empty_leaf and (100.0 * white_mask[leaf_bin].mean()) > 5.0:
            sat_white_gt5_leaf += 1
        if (100.0 * white_mask.mean()) > 5.0:
            sat_white_gt5_full += 1
        if disease_label == "Potato Healthy" and not empty_leaf:
            rf = rgb_np[leaf_bin].astype(np.float32)
            gex_med = float(np.median(2.0 * rf[:, 1] - rf[:, 0] - rf[:, 2]))
            if gex_med < 5.0:
                healthy_gex_lt5 += 1

    sev_cls = classify_severity(s_gt, SEV_CUTS)
    sev_idx = SEV_IDX_MAP[sev_cls]
    if s_gt == 0.0:
        bdist = np.nan
        near_bnd = False
    else:
        bdist = float(min(abs(s_gt - thr) for thr, _ in SEV_CUTS))
        near_bnd = bool(bdist <= near_tol_pp) if NEAR_OP == "<=" else bool(bdist < near_tol_pp)

    if LM_MODE == "lesion_px":
        label_mismatch = bool(
            (disease_label == "Potato Healthy" and lesion_raw_px > 0)
            or (disease_label != "Potato Healthy" and lesion_in_leaf_px == 0)
        )
    else:
        label_mismatch = bool(
            (disease_label == "Potato Healthy" and s_gt > 0.0)
            or (disease_label != "Potato Healthy" and s_gt == 0.0)
        )

    pil_v = compute_d4_pil(gray_np)
    cv2_v = compute_d4_cv2(gray_np)
    pil_d4_list.append(pil_v)
    cv2_d4_list.append(cv2_v)
    dhash_hex = bits_to_hex(pil_v[0])
    rgb_sha = sha256_file(img_p)
    pix_shas.append(hashlib.sha256(rgb_np.tobytes()).hexdigest())

    rows.append({
        "image_id": img_id,
        "split": split,
        "disease_label": disease_label,
        "leaf_source": leaf_source,
        "H": int(H),
        "W": int(W),
        "rgb_rel": rgb_rel,
        "leaf_rel": leaf_rel,
        "lesion_rel": lesion_rel,
        "rgb_sha256": rgb_sha,
        "dhash_hex": dhash_hex,
        "size_mismatch": bool(size_mismatch),
        "empty_leaf": bool(empty_leaf),
        "non_binary_leaf": bool(non_bin_leaf),
        "non_binary_lesion": bool(non_bin_lesion),
        "leaf_area_px": int(leaf_area_px),
        "lesion_raw_px": int(lesion_raw_px),
        "lesion_in_leaf_px": int(lesion_in_leaf_px),
        "spillover_px": int(spillover_px),
        "spillover_ratio": float(spillover_ratio),
        "s_gt": float(s_gt),
        "severity_class": sev_cls,
        "severity_idx": int(sev_idx),
        "boundary_dist_pp": bdist,
        "near_boundary": bool(near_bnd),
        "label_mismatch": bool(label_mismatch),
    })

df = pd.DataFrame(rows, columns=V1_EXACT_COLS)
assert list(df.columns) == V1_EXACT_COLS
N = len(df)

# --- 5. Integrity, Split Counts & dedup_audit_map.csv Cross-Check ---
print("[4/6] Checking integrity flags, sealed counts & dedup_audit_map parity ...")
for flag in ("size_mismatch", "empty_leaf", "non_binary_leaf", "non_binary_lesion", "label_mismatch"):
    cnt_f = int(df[flag].sum())
    print(f"      {flag:<20s}: {cnt_f}")
    assert cnt_f == 0, f"Integrity check FAILED: {flag}={cnt_f}"

assert N == EXPECTED_TOTAL
split_counts = df["split"].value_counts().to_dict()
disease_counts = df["disease_label"].value_counts().to_dict()
sev_total = {c: int((df["severity_class"] == c).sum()) for c in CLASS_ORDER}
sev_by_split = {
    s: {c: int(((df["split"] == s) & (df["severity_class"] == c)).sum()) for c in CLASS_ORDER}
    for s in ("train", "valid", "test")
}
assert split_counts == EXPECTED_SPLITS, f"Split mismatch: {split_counts}"
assert disease_counts == EXPECTED_DISEASE, f"Disease mismatch: {disease_counts}"
assert sev_by_split == EXPECTED_SEV_BY_SPLIT, f"Severity-by-split mismatch: {sev_by_split}"

# Cross-check bundle_manifest counts
for k_bm, expected_d in [
    ("split_counts", split_counts),
    ("class_counts", disease_counts),
    ("severity_counts", sev_total),
]:
    if k_bm in bundle_manifest and isinstance(bundle_manifest[k_bm], dict):
        bm_d = {str(k): int(v) for k, v in bundle_manifest[k_bm].items()}
        assert bm_d == expected_d, f"bundle_manifest[{k_bm}] mismatch: {bm_d} != {expected_d}"

# Cross-check dedup_audit_map.csv (all 742 canonical kept rows)
kept_flag = dedup_map_df["kept_canonical"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
dm_kept = dedup_map_df[kept_flag].copy()
assert len(dm_kept) == EXPECTED_TOTAL, f"dedup_audit_map kept_canonical count={len(dm_kept)} != {EXPECTED_TOTAL}"
merged = df.merge(
    dm_kept[["image_id", "new_split_v2", "disease_label", "severity_class", "s_gt", "spillover_ratio", "cluster_v2"]],
    on="image_id", suffixes=("", "_dm"), how="inner"
)
assert len(merged) == EXPECTED_TOTAL, f"image_id merge mismatch with dedup_audit_map: {len(merged)}"
assert (merged["split"] == merged["new_split_v2"]).all(), "split != new_split_v2!"
assert (merged["disease_label"] == merged["disease_label_dm"]).all(), "disease_label mismatch vs dedup_audit_map!"
assert (merged["severity_class"] == merged["severity_class_dm"]).all(), "severity_class mismatch vs dedup_audit_map!"
max_sgt_diff = float(np.max(np.abs(merged["s_gt"] - merged["s_gt_dm"])))
max_spill_diff = float(np.max(np.abs(merged["spillover_ratio"] - merged["spillover_ratio_dm"])))
print(f"      dedup_audit_map parity: 742/742 OK | max |ds_gt|={max_sgt_diff:.6f} | max |dspill|={max_spill_diff:.6f}")
assert max_sgt_diff < 1e-3, f"s_gt mismatch vs dedup_audit_map: {max_sgt_diff}"

# --- 6. Zero-Leakage Duplicate Gate (Exact SHA-256 + Pixel Hash + D4 dHash) ---
print("[5/6] Running independent leakage gate (SHA-256, pixel, PIL/cv2 D4 dHash) ...")
exact_file_dups = int(df["rgb_sha256"].duplicated(keep=False).sum())
exact_pixel_dups = int(pd.Series(pix_shas).duplicated(keep=False).sum())
assert exact_file_dups == 0, f"EXACT FILE SHA-256 DUPS: {exact_file_dups}"
assert exact_pixel_dups == 0, f"EXACT PIXEL DUPS: {exact_pixel_dups}"

splits_arr = df["split"].to_numpy()
cross_mask = splits_arr[:, None] != splits_arr[None, :]
within_mask = ~cross_mask
np.fill_diagonal(within_mask, False)

def eval_dhash_matrix(d4_bool_list):
    V = (2.0 * np.stack(d4_bool_list, axis=0).astype(np.float32) - 1.0)  # (N, 8, 64)
    U = V[:, 0, :]                                                         # (N, 64)
    h_id = np.rint((64.0 - (U @ U.T)) / 2.0).astype(np.int32)
    np.fill_diagonal(h_id, 64)
    dots_d4 = (U @ V.reshape(N * 8, 64).T).reshape(N, N, 8).max(axis=2)
    h_d4 = np.rint((64.0 - dots_d4) / 2.0).astype(np.int32)
    h_d4 = np.minimum(h_d4, h_d4.T)
    np.fill_diagonal(h_d4, 64)
    stats = {
        "id_min_cross": int(h_id[cross_mask].min()),
        "id_min_within": int(h_id[within_mask].min()),
        "id_cross_le4": int((np.triu(h_id <= 4, k=1) & cross_mask).sum()),
        "d4_min_cross": int(h_d4[cross_mask].min()),
        "d4_min_within": int(h_d4[within_mask].min()),
        "d4_cross_le4": int((np.triu(h_d4 <= 4, k=1) & cross_mask).sum()),
        "d4_within_le4": int((np.triu(h_d4 <= 4, k=1) & within_mask).sum()),
    }
    tri_cross = np.triu(np.where(cross_mask, h_d4, 99), k=1)
    top_pairs = []
    for fi in np.argsort(tri_cross.ravel())[:5]:
        i, j = divmod(int(fi), N)
        dval = int(tri_cross[i, j])
        if dval < 99:
            top_pairs.append({
                "d4_h": dval,
                "a": f"{df.loc[i, 'split']}/{df.loc[i, 'image_id']}",
                "b": f"{df.loc[j, 'split']}/{df.loc[j, 'image_id']}",
            })
    stats["top5_cross_d4_pairs"] = top_pairs
    return stats

pil_stats = eval_dhash_matrix(pil_d4_list)
cv2_stats = eval_dhash_matrix(cv2_d4_list)
print(f"      exact_SHA256_dups (file/pixel) : {exact_file_dups} / {exact_pixel_dups}")
print(f"      PIL LANCZOS D4 min cross/in    : {pil_stats['d4_min_cross']} / {pil_stats['d4_min_within']} | cross<=4: {pil_stats['d4_cross_le4']} | within<=4: {pil_stats['d4_within_le4']}")
print(f"      cv2 INTER_AREA D4 min cross/in : {cv2_stats['d4_min_cross']} / {cv2_stats['d4_min_within']} | cross<=4: {cv2_stats['d4_cross_le4']} | within<=4: {cv2_stats['d4_within_le4']}")
print(f"      Top-5 closest cross-split (PIL): {pil_stats['top5_cross_d4_pairs']}")

assert pil_stats["id_cross_le4"] == 0, f"Cross-split identity PIL dHash<=4: {pil_stats['id_cross_le4']}"
assert pil_stats["d4_cross_le4"] == 0, (
    f"GATE STOP: PIL D4 dHash<=4 cross-split pairs={pil_stats['d4_cross_le4']}! "
    f"Inspect top-5 above vs cv2_stats={cv2_stats['d4_cross_le4']} and bundle_manifest."
)

# --- 7. Compute Fresh Canonical dataset_sha256 & Save Outputs ---
print("[6/6] Computing canonical dataset_sha256 & writing runs/images_v2/01_manifest/ ...")
h_ds = hashlib.sha256()
for _, r in df.iterrows():
    rec = [
        VERSION, r["split"], r["image_id"], r["rgb_rel"], r["leaf_rel"], r["lesion_rel"],
        r["rgb_sha256"], r["dhash_hex"], int(r["leaf_area_px"]), int(r["lesion_in_leaf_px"]),
        int(r["spillover_px"]), round(float(r["s_gt"]), 8), r["severity_class"],
    ]
    h_ds.update((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
dataset_sha256 = h_ds.hexdigest()
assert dataset_sha256 != OLD_V1_DATASET_SHA, "ERROR: dataset_sha256 collided with old images_v1 hash!"

manifest_out = OUT_DIR / "image_manifest.csv"
df.to_csv(manifest_out, index=False)

now_utc = datetime.now(timezone.utc).isoformat()
top_res = sorted(res_counter.items(), key=lambda kv: -kv[1])

stage1_report = {
    "stage": "01_manifest",
    "image_version": VERSION,
    "dataset_sha256": dataset_sha256,
    "dataset_sha256_recipe": (
        "sha256 over sorted UTF-8 JSON lines: [image_version, split, image_id, rgb_rel, leaf_rel, "
        "lesion_rel, rgb_sha256, dhash_hex, leaf_area_px, lesion_in_leaf_px, spillover_px, s_gt_round8, severity_class]"
    ),
    "previous_v1_dataset_sha256": OLD_V1_DATASET_SHA,
    "tar_path": str(tar_path),
    "tar_sha256": tar_sha256,
    "tar_bytes": tar_bytes,
    "manifest_path": str(manifest_out),
    "audited_utc": now_utc,
    "gate_status": "PASS",
    "counts": {
        "n_total": int(N),
        "splits": split_counts,
        "disease": disease_counts,
        "severity_total": sev_total,
        "severity_by_split": sev_by_split,
        "near_boundary_true": int(df["near_boundary"].sum()),
        "near_boundary_tol_pp": near_tol_pp,
        "near_boundary_op": NEAR_OP,
    },
    "integrity_checks": {
        "size_mismatch": 0,
        "empty_leaf": 0,
        "non_binary_leaf": 0,
        "non_binary_lesion": 0,
        "label_mismatch": 0,
        "severity_cutoffs": [{"class_upper": CLASS_ORDER[i], "thr_pp": thr, "op": op} for i, (thr, op) in enumerate(SEV_CUTS, start=1)],
        "spillover_ratio_denominator": SPILL_MODE,
        "label_mismatch_mode": LM_MODE,
        "dedup_audit_map_max_abs_ds_gt": max_sgt_diff,
        "dedup_audit_map_max_abs_dspill": max_spill_diff,
        "sensor_sha_matches": sensor_matches,
        "sensor_file_sha256": sensor_file_hashes,
        "residual_quality_diagnostics_nonblocking": {
            "sat_white_gt5pct_leaf": int(sat_white_gt5_leaf),
            "sat_white_gt5pct_full": int(sat_white_gt5_full),
            "healthy_gex_median_lt5": int(healthy_gex_lt5),
        },
    },
    "leakage_checks": {
        "exact_file_sha256_dups": exact_file_dups,
        "exact_pixel_sha256_dups": exact_pixel_dups,
        "pil_lanczos_d4": pil_stats,
        "cv2_inter_area_d4": cv2_stats,
        "gate_passed": True,
    },
    "baseline_parity": {
        "exact_v1_26_columns_matched": True,
        "v1_severity_parity_100pct": True,
        "v1_boundary_dist_max_err": bdist_max_err,
        "bundle_manifest_ref": bundle_manifest,
        "source_info_ref": source_info,
    },
}

audit_report = {
    "image_version": VERSION,
    "generated_utc": now_utc,
    "bundle_tar_path": str(tar_path),
    "bundle_tar_sha256": tar_sha256,
    "dataset_sha256": dataset_sha256,
    "n_total": int(N),
    "split_counts": split_counts,
    "severity_counts": sev_total,
    "quality_flags": {
        "size_mismatch": 0,
        "empty_leaf": 0,
        "non_binary_leaf": 0,
        "non_binary_lesion": 0,
        "label_mismatch": 0,
        "near_boundary_true": int(df["near_boundary"].sum()),
        "sat_white_gt5pct_leaf_diag": int(sat_white_gt5_leaf),
        "healthy_gex_median_lt5_diag": int(healthy_gex_lt5),
    },
    "leakage_gate": {
        "status": "PASS",
        "exact_file_sha256_dups": exact_file_dups,
        "exact_pixel_sha256_dups": exact_pixel_dups,
        "pil_d4_min_cross": pil_stats["d4_min_cross"],
        "pil_d4_min_within": pil_stats["d4_min_within"],
        "pil_d4_cross_le4": pil_stats["d4_cross_le4"],
        "cv2_d4_min_cross": cv2_stats["d4_min_cross"],
        "cv2_d4_cross_le4": cv2_stats["d4_cross_le4"],
    },
    "top_resolutions": top_res[:10],
}

(OUT_DIR / "stage1_audit_report.json").write_text(json.dumps(stage1_report, indent=2, default=json_default), encoding="utf-8")
(OUT_DIR / "audit_report.json").write_text(json.dumps(audit_report, indent=2, default=json_default), encoding="utf-8")

print("\n" + "=" * 78)
print("STAGE 1 COMPLETE — ALL CHECKS & GATES PASSED")
print(f"  Output dir     : {OUT_DIR}")
print(f"  Files saved    : image_manifest.csv, stage1_audit_report.json, audit_report.json")
print(f"  Rows / Columns : {df.shape} (exact 26-column v1 schema)")
print(f"  near_boundary  : {int(df['near_boundary'].sum())} (tol={near_tol_pp} pp, {NEAR_OP})")
print(f"  dataset_sha256 : {dataset_sha256}")
print("=" * 78)


# ## **`EXP-01-DIAG | Read-Only Inspector for images_v2 D4 dHash <= 4 Flagged Pairs`**

# In[ ]:

# ==============================================================================
# EXP-01-DIAG | Read-Only Inspector for images_v2 D4 dHash <= 4 Flagged Pairs
# Strictly READ-ONLY on Drive (saves visual grid & CSV only to /content/)
# Fixes the np.triu(..., 0) lower-triangle display bug via np.triu_indices(N, 1)
# ==============================================================================
import json
import tarfile
import inspect
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from IPython.display import display, Image as IPyImage

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
REG_V2 = ROOT / "data_registry" / "images_v2"
LOCAL_ROOT = Path("/content/datasets/images_v2")

# Re-extract only if local ephemeral folder is missing
if not (LOCAL_ROOT / "dataset_index.csv").exists():
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(REG_V2 / "dataset.tar", "r:*") as tf:
        if "filter" in inspect.signature(tarfile.TarFile.extractall).parameters:
            tf.extractall(LOCAL_ROOT, filter="data")
        else:
            tf.extractall(LOCAL_ROOT)

# --- 1. Load metadata (strictly read-only) ---
df = pd.read_csv(LOCAL_ROOT / "dataset_index.csv").reset_index(drop=True)
bm = json.loads((REG_V2 / "bundle_manifest.json").read_text(encoding="utf-8"))
dm = pd.read_csv(REG_V2 / "dedup_audit_map.csv")
N = len(df)

print("=" * 80)
print(f"EXP-01-DIAG | n={N} | splits={df['split'].value_counts().to_dict()}")
print("=" * 80)

# Print relevant bundle_manifest.json keys/fields to verify exact builder d4 rule
print("\n[1/4] bundle_manifest.json keys & rule/gate/hash fields:")
print("  keys:", list(bm.keys()))
for k, v in bm.items():
    if any(t in k.lower() for t in ("rule", "gate", "hash", "d4", "leak", "bridge", "metric", "dedup", "assert", "tie", "min_", "max_")):
        txt = json.dumps(v, ensure_ascii=False)
        print(f"  {k}: {txt[:400]}{'...' if len(txt) > 400 else ''}")

# Map cluster_id / metadata from dedup_audit_map.csv if available
cluster_map = {}
id_col_dm = next((c for c in ("kept_image_id", "canonical_id", "image_id") if c in dm.columns), None)
cl_col_dm = next((c for c in ("cluster_id", "cluster", "physical_cluster_id") if c in dm.columns), None)
if id_col_dm and cl_col_dm:
    if "is_kept" in dm.columns:
        sub_dm = dm[dm["is_kept"].astype(bool)]
    elif "status" in dm.columns:
        sub_dm = dm[dm["status"].astype(str).str.lower().isin(["kept", "keep", "canonical"])]
    else:
        sub_dm = dm
    if len(sub_dm) == 0:
        sub_dm = dm
    cluster_map = dict(zip(sub_dm[id_col_dm].astype(str), sub_dm[cl_col_dm].astype(str)))
print(f"\n  dedup_audit_map cols={list(dm.columns)} | cluster_map size={len(cluster_map)}")

# --- 2. Load images & compute D4 hashes/vectors in single aligned index order ---
print("\n[2/4] Computing PIL LANCZOS, cv2 INTER_AREA D4 dHash & crop-gray cosine ...")

def d4_views(arr: np.ndarray):
    views = []
    for k in range(4):
        r = np.rot90(arr, k)
        views.append(r)            # idx 0, 2, 4, 6
        views.append(np.fliplr(r)) # idx 1, 3, 5, 7
    return views

def dhash_bits_pil(gray_u8: np.ndarray, resample=Image.Resampling.LANCZOS) -> np.ndarray:
    im = Image.fromarray(gray_u8).resize((9, 8), resample)
    a = np.asarray(im, dtype=np.int16)
    return (2.0 * (a[:, 1:] > a[:, :-1]).astype(np.float32).ravel() - 1.0)

def dhash_bits_cv2(gray_u8: np.ndarray, interp=cv2.INTER_AREA) -> np.ndarray:
    a = cv2.resize(gray_u8, (9, 8), interpolation=interp).astype(np.int16)
    return (2.0 * (a[:, 1:] > a[:, :-1]).astype(np.float32).ravel() - 1.0)

def norm_vec_gray(gray_u8: np.ndarray, size: int = 64, crop_frac: float = 1.0) -> np.ndarray:
    h, w = gray_u8.shape
    if crop_frac < 1.0:
        dh = int(h * (1.0 - crop_frac) / 2.0)
        dw = int(w * (1.0 - crop_frac) / 2.0)
        gray_u8 = gray_u8[dh:h - dh, dw:w - dw]
    a = cv2.resize(gray_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 1e-8 else np.zeros_like(a)

def read_mask_bool(p: Path) -> np.ndarray:
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[:, :, 0]
    return m > 0

pil_id = np.empty((N, 64), dtype=np.float32)
pil_d4 = np.empty((N, 8, 64), dtype=np.float32)
cv2_id = np.empty((N, 64), dtype=np.float32)
cv2_d4 = np.empty((N, 8, 64), dtype=np.float32)
g64_id = np.empty((N, 64 * 64), dtype=np.float32)
g64_d4 = np.empty((N, 8, 64 * 64), dtype=np.float32)
gc_id = np.empty((N, 64 * 64), dtype=np.float32)
gc_d4 = np.empty((N, 8, 64 * 64), dtype=np.float32)
gray_stds = np.empty(N, dtype=np.float32)

# Store RGB + gray in RAM (742 * 256 * 256 * 3 ≈ 145 MB) for instant pair inspection
rgbs = []
grays = []
leaf_paths = []
lesion_paths = []

for i, r in enumerate(df.itertuples(index=False)):
    p_rgb = LOCAL_ROOT / r.rgb_rel
    p_leaf = LOCAL_ROOT / r.leaf_rel
    p_les = LOCAL_ROOT / r.lesion_rel
    leaf_paths.append(p_leaf)
    lesion_paths.append(p_les)

    im_pil = Image.open(p_rgb).convert("RGB")
    rgb = np.asarray(im_pil)
    gray_pil = np.asarray(im_pil.convert("L"))
    gray_cv2 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    rgbs.append(rgb)
    grays.append(gray_cv2)
    gray_stds[i] = float(gray_cv2.std())

    views_p = d4_views(gray_pil)
    views_c = d4_views(gray_cv2)
    pil_id[i] = dhash_bits_pil(views_p[0])
    cv2_id[i] = dhash_bits_cv2(views_c[0])
    g64_id[i] = norm_vec_gray(views_c[0], 64, 1.0)
    gc_id[i] = norm_vec_gray(views_c[0], 64, 0.85)
    for s in range(8):
        pil_d4[i, s] = dhash_bits_pil(views_p[s])
        cv2_d4[i, s] = dhash_bits_cv2(views_c[s])
        g64_d4[i, s] = norm_vec_gray(views_c[s], 64, 1.0)
        gc_d4[i, s] = norm_vec_gray(views_c[s], 64, 0.85)

# Also check if any image has near-zero contrast/std
low_std = np.where(gray_stds < 10.0)[0]
print(f"  gray_std min={gray_stds.min():.2f}, median={np.median(gray_stds):.2f}, <10 count={len(low_std)}")

# Compute exact pairwise Hamming matrices & best sym index
def pairwise_d4_hamming(U_id, V_d4):
    # dots[i, j, s] = dot(U_id[i], V_d4[j, s])
    dots = (U_id @ V_d4.reshape(N * 8, 64).T).reshape(N, N, 8)
    best_s = np.argmax(dots, axis=2)
    best_d = dots.max(axis=2)
    h_dir = np.rint((64.0 - best_d) / 2.0).astype(np.int32)
    h_id = np.rint((64.0 - (U_id @ U_id.T)) / 2.0).astype(np.int32)
    h_sym = np.minimum(h_dir, h_dir.T)
    return h_id, h_dir, h_sym, best_s

def pairwise_d4_cos(U_id, V_d4):
    dots = (U_id @ V_d4.reshape(N * 8, -1).T).reshape(N, N, 8)
    best_c = dots.max(axis=2)
    return np.maximum(best_c, best_c.T)

pil_hid, pil_hd4_dir, pil_hd4_sym, pil_sym_idx = pairwise_d4_hamming(pil_id, pil_d4)
cv2_hid, cv2_hd4_dir, cv2_hd4_sym, cv2_sym_idx = pairwise_d4_hamming(cv2_id, cv2_d4)
cos_full = pairwise_d4_cos(g64_id, g64_d4)
cos_crop = pairwise_d4_cos(gc_id, gc_d4)

# Strictly upper triangle i < j (ZERO chance of fake lower-triangle 0s!)
ru, cu = np.triu_indices(N, k=1)
splits = df["split"].to_numpy()
is_cross = splits[ru] != splits[cu]
is_within = ~is_cross

print("\n[3/4] Exact strictly-upper-triangle (i < j) statistics:")
for name, hid, hd_dir, hd_sym in [
    ("PIL_LANCZOS", pil_hid, pil_hd4_dir, pil_hd4_sym),
    ("CV2_INTER_AREA", cv2_hid, cv2_hd4_dir, cv2_hd4_sym),
]:
    v_id_c, v_id_w = hid[ru[is_cross], cu[is_cross]], hid[ru[is_within], cu[is_within]]
    v_dir_c, v_dir_w = hd_dir[ru[is_cross], cu[is_cross]], hd_dir[ru[is_within], cu[is_within]]
    v_sym_c, v_sym_w = hd_sym[ru[is_cross], cu[is_cross]], hd_sym[ru[is_within], cu[is_within]]
    print(f"  {name}:")
    print(f"    identity   min cross/in = {v_id_c.min():2d}/{v_id_w.min():2d} | cross<=4: {(v_id_c<=4).sum()} | within<=4: {(v_id_w<=4).sum()}")
    print(f"    D4 (dir)   min cross/in = {v_dir_c.min():2d}/{v_dir_w.min():2d} | cross<=4: {(v_dir_c<=4).sum()} | within<=4: {(v_dir_w<=4).sum()}")
    print(f"    D4 (sym)   min cross/in = {v_sym_c.min():2d}/{v_sym_w.min():2d} | cross<=4: {(v_sym_c<=4).sum()} | within<=4: {(v_sym_w<=4).sum()}")

# Collect ALL pairs flagged by EITHER PIL or CV2 D4 (sym) <= 4
flag_mask = (pil_hd4_sym[ru, cu] <= 4) | (cv2_hd4_sym[ru, cu] <= 4)
# Also inspect top closest cross-split pairs even if >4 (total top 12)
cross_idx = np.where(is_cross)[0]
top_cross_order = cross_idx[np.argsort(pil_hd4_sym[ru[cross_idx], cu[cross_idx]])[:10]]
flag_idx = np.where(flag_mask)[0]

rows_out = []
for idx_u in flag_idx:
    i, j = int(ru[idx_u]), int(cu[idx_u])
    s_best = int(pil_sym_idx[i, j])
    gi = grays[i]
    gj_s = d4_views(grays[j])[s_best]
    mae_px = float(np.mean(np.abs(gi.astype(np.float32) - gj_s.astype(np.float32))))
    leaf_i = read_mask_bool(leaf_paths[i])
    leaf_j_s = d4_views(read_mask_bool(leaf_paths[j]))[s_best]
    inter = int((leaf_i & leaf_j_s).sum())
    union = int((leaf_i | leaf_j_s).sum())
    iou = (inter / union) if union > 0 else 0.0

    les_i = read_mask_bool(lesion_paths[i])
    les_j = read_mask_bool(lesion_paths[j])
    s_gt_i = 100.0 * (les_i & leaf_i).sum() / leaf_i.sum()
    s_gt_j = 100.0 * (les_j & read_mask_bool(leaf_paths[j])).sum() / read_mask_bool(leaf_paths[j]).sum()

    # Check all 8x8 symmetry cross-check for exact PIL match
    id_a, id_b = str(df.loc[i, "image_id"]), str(df.loc[j, "image_id"])
    rows_out.append({
        "kind": "CROSS" if splits[i] != splits[j] else "WITHIN",
        "split_a": splits[i],
        "split_b": splits[j],
        "cls_a": df.loc[i, "disease_label"],
        "cls_b": df.loc[j, "disease_label"],
        "cl_a": cluster_map.get(id_a, "?"),
        "cl_b": cluster_map.get(id_b, "?"),
        "s_gt_a": round(s_gt_i, 2),
        "s_gt_b": round(s_gt_j, 2),
        "pil_id_h": int(pil_hid[i, j]),
        "pil_d4_h": int(pil_hd4_sym[i, j]),
        "cv2_d4_h": int(cv2_hd4_sym[i, j]),
        "pil_dir_ij": int(pil_hd4_dir[i, j]),
        "pil_dir_ji": int(pil_hd4_dir[j, i]),
        "sym_idx": s_best,
        "cos_full": round(float(cos_full[i, j]), 4),
        "cos_crop85": round(float(cos_crop[i, j]), 4),
        "iou_d4": round(float(iou), 4),
        "gray_mae": round(mae_px, 2),
        "std_a": round(float(gray_stds[i]), 1),
        "std_b": round(float(gray_stds[j]), 1),
        "i": i,
        "j": j,
        "id_a": id_a,
        "id_b": id_b,
        "leaf_src_a": df.loc[i, "leaf_source"],
        "leaf_src_b": df.loc[j, "leaf_source"],
    })

out_df = pd.DataFrame(rows_out)
if len(out_df):
    out_df = out_df.sort_values(["kind", "pil_d4_h", "cos_full"], ascending=[True, True, False]).reset_index(drop=True)
    out_csv = Path("/content/v2_gate_flagged_pairs.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"\n[4/4] ALL flagged pairs (PIL or CV2 D4 dHash <= 4): total={len(out_df)} "
          f"(CROSS={(out_df['kind']=='CROSS').sum()}, WITHIN={(out_df['kind']=='WITHIN').sum()})")
    show_cols = [
        "kind", "split_a", "split_b", "cls_a", "cls_b", "cl_a", "cl_b",
        "s_gt_a", "s_gt_b", "pil_id_h", "pil_d4_h", "cv2_d4_h",
        "sym_idx", "cos_full", "cos_crop85", "iou_d4", "gray_mae", "id_a", "id_b"
    ]
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(out_df[show_cols].to_string(index=False))

    # --- Save side-by-side visual audit grid ---
    n_plot = min(len(out_df), 24)
    fig, axes = plt.subplots(n_plot, 3, figsize=(11, 3.0 * n_plot))
    if n_plot == 1:
        axes = axes[None, :]
    for r_i in range(n_plot):
        row = out_df.iloc[r_i]
        ia, ib, sb = int(row["i"]), int(row["j"]), int(row["sym_idx"])
        im_a = rgbs[ia]
        im_b = rgbs[ib]
        im_b_al = d4_views(im_b)[sb]

        axes[r_i, 0].imshow(im_a)
        axes[r_i, 0].set_title(
            f"[{row['kind']}] A: {row['split_a']} | {row['cls_a'].replace('Potato ', '')} | {row['s_gt_a']:.1f}% | cl={row['cl_a']}\n{row['id_a'][:38]}",
            fontsize=7,
        )
        axes[r_i, 1].imshow(im_b)
        axes[r_i, 1].set_title(
            f"B (raw): {row['split_b']} | {row['cls_b'].replace('Potato ', '')} | {row['s_gt_b']:.1f}% | cl={row['cl_b']}\n{row['id_b'][:38]}",
            fontsize=7,
        )
        axes[r_i, 2].imshow(im_b_al)
        axes[r_i, 2].set_title(
            f"B D4-aligned (sym={sb}) | h_pil={row['pil_d4_h']} h_cv2={row['cv2_d4_h']} | "
            f"cos={row['cos_full']:.3f} crop={row['cos_crop85']:.3f} | iou={row['iou_d4']:.3f} | MAE={row['gray_mae']:.1f}",
            fontsize=7,
        )
        for c_i in range(3):
            axes[r_i, c_i].axis("off")

    plt.tight_layout()
    grid_path = Path("/content/v2_gate_flagged_pairs.png")
    plt.savefig(grid_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved visual grid -> {grid_path} & CSV -> {out_csv}")
    display(IPyImage(filename=str(grid_path)))
else:
    print("\n[4/4] NO pairs found with D4 dHash <= 4! (If so, the earlier assertion was purely from code mismatch.)")

# Also print top 8 closest CROSS-split pairs by PIL D4 dHash
print("\nTop-10 closest CROSS-split pairs (strictly i < j):")
for idx_u in top_cross_order:
    i, j = int(ru[idx_u]), int(cu[idx_u])
    print(
        f"  {splits[i]:5s} vs {splits[j]:5s} | pil_d4={pil_hd4_sym[i,j]:2d} cv2_d4={cv2_hd4_sym[i,j]:2d} "
        f"| cos_full={cos_full[i,j]:.4f} cos_crop85={cos_crop[i,j]:.4f} | "
        f"{df.loc[i,'image_id'][:32]} <-> {df.loc[j,'image_id'][:32]}"
    )

# Print exact min d4_cos check against builder's reported max_d4_cos=0.9378
print(f"\nOverall max D4 cos_full={cos_full[ru, cu].max():.4f} | max D4 cos_crop85={cos_crop[ru, cu].max():.4f}")


# In[6]:

# ==============================================================================
# EXP-01-DIAG | Read-Only Inspector for images_v2 D4 dHash <= 4 Flagged Pairs
# Strictly READ-ONLY on Drive (saves visual grid & CSV only to /content/)
# Fixes the np.triu(..., 0) lower-triangle display bug via np.triu_indices(N, 1)
# ==============================================================================
import json
import tarfile
import inspect
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from IPython.display import display, Image as IPyImage

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
REG_V2 = ROOT / "data_registry" / "images_v2"
LOCAL_ROOT = Path("/content/datasets/images_v2")

# Re-extract only if local ephemeral folder is missing
if not (LOCAL_ROOT / "dataset_index.csv").exists():
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(REG_V2 / "dataset.tar", "r:*") as tf:
        if "filter" in inspect.signature(tarfile.TarFile.extractall).parameters:
            tf.extractall(LOCAL_ROOT, filter="data")
        else:
            tf.extractall(LOCAL_ROOT)

# --- 1. Load metadata (strictly read-only) ---
df = pd.read_csv(LOCAL_ROOT / "dataset_index.csv").reset_index(drop=True)
bm = json.loads((REG_V2 / "bundle_manifest.json").read_text(encoding="utf-8"))
dm = pd.read_csv(REG_V2 / "dedup_audit_map.csv")
N = len(df)

print("=" * 80)
print(f"EXP-01-DIAG | n={N} | splits={df['split'].value_counts().to_dict()}")
print("=" * 80)

# Print relevant bundle_manifest.json keys/fields to verify exact builder d4 rule
print("\n[1/4] bundle_manifest.json keys & rule/gate/hash fields:")
print("  keys:", list(bm.keys()))
for k, v in bm.items():
    if any(t in k.lower() for t in ("rule", "gate", "hash", "d4", "leak", "bridge", "metric", "dedup", "assert", "tie", "min_", "max_")):
        txt = json.dumps(v, ensure_ascii=False)
        print(f"  {k}: {txt[:400]}{'...' if len(txt) > 400 else ''}")

# Map cluster_id / metadata from dedup_audit_map.csv if available
cluster_map = {}
id_col_dm = next((c for c in ("kept_image_id", "canonical_id", "image_id") if c in dm.columns), None)
cl_col_dm = next((c for c in ("cluster_id", "cluster", "physical_cluster_id") if c in dm.columns), None)
if id_col_dm and cl_col_dm:
    if "is_kept" in dm.columns:
        sub_dm = dm[dm["is_kept"].astype(bool)]
    elif "status" in dm.columns:
        sub_dm = dm[dm["status"].astype(str).str.lower().isin(["kept", "keep", "canonical"])]
    else:
        sub_dm = dm
    if len(sub_dm) == 0:
        sub_dm = dm
    cluster_map = dict(zip(sub_dm[id_col_dm].astype(str), sub_dm[cl_col_dm].astype(str)))
print(f"\n  dedup_audit_map cols={list(dm.columns)} | cluster_map size={len(cluster_map)}")

# --- 2. Load images & compute D4 hashes/vectors in single aligned index order ---
print("\n[2/4] Computing PIL LANCZOS, cv2 INTER_AREA D4 dHash & crop-gray cosine ...")

def d4_views(arr: np.ndarray):
    views = []
    for k in range(4):
        r = np.rot90(arr, k)
        views.append(r)            # idx 0, 2, 4, 6
        views.append(np.fliplr(r)) # idx 1, 3, 5, 7
    return views

def dhash_bits_pil(gray_u8: np.ndarray, resample=Image.Resampling.LANCZOS) -> np.ndarray:
    im = Image.fromarray(gray_u8).resize((9, 8), resample)
    a = np.asarray(im, dtype=np.int16)
    return (2.0 * (a[:, 1:] > a[:, :-1]).astype(np.float32).ravel() - 1.0)

def dhash_bits_cv2(gray_u8: np.ndarray, interp=cv2.INTER_AREA) -> np.ndarray:
    a = cv2.resize(gray_u8, (9, 8), interpolation=interp).astype(np.int16)
    return (2.0 * (a[:, 1:] > a[:, :-1]).astype(np.float32).ravel() - 1.0)

def norm_vec_gray(gray_u8: np.ndarray, size: int = 64, crop_frac: float = 1.0) -> np.ndarray:
    h, w = gray_u8.shape
    if crop_frac < 1.0:
        dh = int(h * (1.0 - crop_frac) / 2.0)
        dw = int(w * (1.0 - crop_frac) / 2.0)
        gray_u8 = gray_u8[dh:h - dh, dw:w - dw]
    a = cv2.resize(gray_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 1e-8 else np.zeros_like(a)

def read_mask_bool(p: Path) -> np.ndarray:
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[:, :, 0]
    return m > 0

pil_id = np.empty((N, 64), dtype=np.float32)
pil_d4 = np.empty((N, 8, 64), dtype=np.float32)
cv2_id = np.empty((N, 64), dtype=np.float32)
cv2_d4 = np.empty((N, 8, 64), dtype=np.float32)
g64_id = np.empty((N, 64 * 64), dtype=np.float32)
g64_d4 = np.empty((N, 8, 64 * 64), dtype=np.float32)
gc_id = np.empty((N, 64 * 64), dtype=np.float32)
gc_d4 = np.empty((N, 8, 64 * 64), dtype=np.float32)
gray_stds = np.empty(N, dtype=np.float32)

# Store RGB + gray in RAM (742 * 256 * 256 * 3 ≈ 145 MB) for instant pair inspection
rgbs = []
grays = []
leaf_paths = []
lesion_paths = []

for i, r in enumerate(df.itertuples(index=False)):
    p_rgb = LOCAL_ROOT / r.rgb_rel
    p_leaf = LOCAL_ROOT / r.leaf_rel
    p_les = LOCAL_ROOT / r.lesion_rel
    leaf_paths.append(p_leaf)
    lesion_paths.append(p_les)

    im_pil = Image.open(p_rgb).convert("RGB")
    rgb = np.asarray(im_pil)
    gray_pil = np.asarray(im_pil.convert("L"))
    gray_cv2 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    rgbs.append(rgb)
    grays.append(gray_cv2)
    gray_stds[i] = float(gray_cv2.std())

    views_p = d4_views(gray_pil)
    views_c = d4_views(gray_cv2)
    pil_id[i] = dhash_bits_pil(views_p[0])
    cv2_id[i] = dhash_bits_cv2(views_c[0])
    g64_id[i] = norm_vec_gray(views_c[0], 64, 1.0)
    gc_id[i] = norm_vec_gray(views_c[0], 64, 0.85)
    for s in range(8):
        pil_d4[i, s] = dhash_bits_pil(views_p[s])
        cv2_d4[i, s] = dhash_bits_cv2(views_c[s])
        g64_d4[i, s] = norm_vec_gray(views_c[s], 64, 1.0)
        gc_d4[i, s] = norm_vec_gray(views_c[s], 64, 0.85)

# Also check if any image has near-zero contrast/std
low_std = np.where(gray_stds < 10.0)[0]
print(f"  gray_std min={gray_stds.min():.2f}, median={np.median(gray_stds):.2f}, <10 count={len(low_std)}")

# Compute exact pairwise Hamming matrices & best sym index
def pairwise_d4_hamming(U_id, V_d4):
    # dots[i, j, s] = dot(U_id[i], V_d4[j, s])
    dots = (U_id @ V_d4.reshape(N * 8, 64).T).reshape(N, N, 8)
    best_s = np.argmax(dots, axis=2)
    best_d = dots.max(axis=2)
    h_dir = np.rint((64.0 - best_d) / 2.0).astype(np.int32)
    h_id = np.rint((64.0 - (U_id @ U_id.T)) / 2.0).astype(np.int32)
    h_sym = np.minimum(h_dir, h_dir.T)
    return h_id, h_dir, h_sym, best_s

def pairwise_d4_cos(U_id, V_d4):
    dots = (U_id @ V_d4.reshape(N * 8, -1).T).reshape(N, N, 8)
    best_c = dots.max(axis=2)
    return np.maximum(best_c, best_c.T)

pil_hid, pil_hd4_dir, pil_hd4_sym, pil_sym_idx = pairwise_d4_hamming(pil_id, pil_d4)
cv2_hid, cv2_hd4_dir, cv2_hd4_sym, cv2_sym_idx = pairwise_d4_hamming(cv2_id, cv2_d4)
cos_full = pairwise_d4_cos(g64_id, g64_d4)
cos_crop = pairwise_d4_cos(gc_id, gc_d4)

# Strictly upper triangle i < j (ZERO chance of fake lower-triangle 0s!)
ru, cu = np.triu_indices(N, k=1)
splits = df["split"].to_numpy()
is_cross = splits[ru] != splits[cu]
is_within = ~is_cross

print("\n[3/4] Exact strictly-upper-triangle (i < j) statistics:")
for name, hid, hd_dir, hd_sym in [
    ("PIL_LANCZOS", pil_hid, pil_hd4_dir, pil_hd4_sym),
    ("CV2_INTER_AREA", cv2_hid, cv2_hd4_dir, cv2_hd4_sym),
]:
    v_id_c, v_id_w = hid[ru[is_cross], cu[is_cross]], hid[ru[is_within], cu[is_within]]
    v_dir_c, v_dir_w = hd_dir[ru[is_cross], cu[is_cross]], hd_dir[ru[is_within], cu[is_within]]
    v_sym_c, v_sym_w = hd_sym[ru[is_cross], cu[is_cross]], hd_sym[ru[is_within], cu[is_within]]
    print(f"  {name}:")
    print(f"    identity   min cross/in = {v_id_c.min():2d}/{v_id_w.min():2d} | cross<=4: {(v_id_c<=4).sum()} | within<=4: {(v_id_w<=4).sum()}")
    print(f"    D4 (dir)   min cross/in = {v_dir_c.min():2d}/{v_dir_w.min():2d} | cross<=4: {(v_dir_c<=4).sum()} | within<=4: {(v_dir_w<=4).sum()}")
    print(f"    D4 (sym)   min cross/in = {v_sym_c.min():2d}/{v_sym_w.min():2d} | cross<=4: {(v_sym_c<=4).sum()} | within<=4: {(v_sym_w<=4).sum()}")

# Collect ALL pairs flagged by EITHER PIL or CV2 D4 (sym) <= 4
flag_mask = (pil_hd4_sym[ru, cu] <= 4) | (cv2_hd4_sym[ru, cu] <= 4)
# Also inspect top closest cross-split pairs even if >4 (total top 12)
cross_idx = np.where(is_cross)[0]
top_cross_order = cross_idx[np.argsort(pil_hd4_sym[ru[cross_idx], cu[cross_idx]])[:10]]
flag_idx = np.where(flag_mask)[0]

rows_out = []
for idx_u in flag_idx:
    i, j = int(ru[idx_u]), int(cu[idx_u])
    s_best = int(pil_sym_idx[i, j])
    gi = grays[i]
    gj_s = d4_views(grays[j])[s_best]
    mae_px = float(np.mean(np.abs(gi.astype(np.float32) - gj_s.astype(np.float32))))
    leaf_i = read_mask_bool(leaf_paths[i])
    leaf_j_s = d4_views(read_mask_bool(leaf_paths[j]))[s_best]
    inter = int((leaf_i & leaf_j_s).sum())
    union = int((leaf_i | leaf_j_s).sum())
    iou = (inter / union) if union > 0 else 0.0

    les_i = read_mask_bool(lesion_paths[i])
    les_j = read_mask_bool(lesion_paths[j])
    s_gt_i = 100.0 * (les_i & leaf_i).sum() / leaf_i.sum()
    s_gt_j = 100.0 * (les_j & read_mask_bool(leaf_paths[j])).sum() / read_mask_bool(leaf_paths[j]).sum()

    # Check all 8x8 symmetry cross-check for exact PIL match
    id_a, id_b = str(df.loc[i, "image_id"]), str(df.loc[j, "image_id"])
    rows_out.append({
        "kind": "CROSS" if splits[i] != splits[j] else "WITHIN",
        "split_a": splits[i],
        "split_b": splits[j],
        "cls_a": df.loc[i, "disease_label"],
        "cls_b": df.loc[j, "disease_label"],
        "cl_a": cluster_map.get(id_a, "?"),
        "cl_b": cluster_map.get(id_b, "?"),
        "s_gt_a": round(s_gt_i, 2),
        "s_gt_b": round(s_gt_j, 2),
        "pil_id_h": int(pil_hid[i, j]),
        "pil_d4_h": int(pil_hd4_sym[i, j]),
        "cv2_d4_h": int(cv2_hd4_sym[i, j]),
        "pil_dir_ij": int(pil_hd4_dir[i, j]),
        "pil_dir_ji": int(pil_hd4_dir[j, i]),
        "sym_idx": s_best,
        "cos_full": round(float(cos_full[i, j]), 4),
        "cos_crop85": round(float(cos_crop[i, j]), 4),
        "iou_d4": round(float(iou), 4),
        "gray_mae": round(mae_px, 2),
        "std_a": round(float(gray_stds[i]), 1),
        "std_b": round(float(gray_stds[j]), 1),
        "i": i,
        "j": j,
        "id_a": id_a,
        "id_b": id_b,
        "leaf_src_a": df.loc[i, "leaf_source"],
        "leaf_src_b": df.loc[j, "leaf_source"],
    })

out_df = pd.DataFrame(rows_out)
if len(out_df):
    out_df = out_df.sort_values(["kind", "pil_d4_h", "cos_full"], ascending=[True, True, False]).reset_index(drop=True)
    out_csv = Path("/content/v2_gate_flagged_pairs.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"\n[4/4] ALL flagged pairs (PIL or CV2 D4 dHash <= 4): total={len(out_df)} "
          f"(CROSS={(out_df['kind']=='CROSS').sum()}, WITHIN={(out_df['kind']=='WITHIN').sum()})")
    show_cols = [
        "kind", "split_a", "split_b", "cls_a", "cls_b", "cl_a", "cl_b",
        "s_gt_a", "s_gt_b", "pil_id_h", "pil_d4_h", "cv2_d4_h",
        "sym_idx", "cos_full", "cos_crop85", "iou_d4", "gray_mae", "id_a", "id_b"
    ]
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(out_df[show_cols].to_string(index=False))

    # --- Save side-by-side visual audit grid ---
    n_plot = min(len(out_df), 24)
    fig, axes = plt.subplots(n_plot, 3, figsize=(11, 3.0 * n_plot))
    if n_plot == 1:
        axes = axes[None, :]
    for r_i in range(n_plot):
        row = out_df.iloc[r_i]
        ia, ib, sb = int(row["i"]), int(row["j"]), int(row["sym_idx"])
        im_a = rgbs[ia]
        im_b = rgbs[ib]
        im_b_al = d4_views(im_b)[sb]

        axes[r_i, 0].imshow(im_a)
        axes[r_i, 0].set_title(
            f"[{row['kind']}] A: {row['split_a']} | {row['cls_a'].replace('Potato ', '')} | {row['s_gt_a']:.1f}% | cl={row['cl_a']}\n{row['id_a'][:38]}",
            fontsize=7,
        )
        axes[r_i, 1].imshow(im_b)
        axes[r_i, 1].set_title(
            f"B (raw): {row['split_b']} | {row['cls_b'].replace('Potato ', '')} | {row['s_gt_b']:.1f}% | cl={row['cl_b']}\n{row['id_b'][:38]}",
            fontsize=7,
        )
        axes[r_i, 2].imshow(im_b_al)
        axes[r_i, 2].set_title(
            f"B D4-aligned (sym={sb}) | h_pil={row['pil_d4_h']} h_cv2={row['cv2_d4_h']} | "
            f"cos={row['cos_full']:.3f} crop={row['cos_crop85']:.3f} | iou={row['iou_d4']:.3f} | MAE={row['gray_mae']:.1f}",
            fontsize=7,
        )
        for c_i in range(3):
            axes[r_i, c_i].axis("off")

    plt.tight_layout()
    grid_path = Path("/content/v2_gate_flagged_pairs.png")
    plt.savefig(grid_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved visual grid -> {grid_path} & CSV -> {out_csv}")
    display(IPyImage(filename=str(grid_path)))
else:
    print("\n[4/4] NO pairs found with D4 dHash <= 4! (If so, the earlier assertion was purely from code mismatch.)")

# Also print top 8 closest CROSS-split pairs by PIL D4 dHash
print("\nTop-10 closest CROSS-split pairs (strictly i < j):")
for idx_u in top_cross_order:
    i, j = int(ru[idx_u]), int(cu[idx_u])
    print(
        f"  {splits[i]:5s} vs {splits[j]:5s} | pil_d4={pil_hd4_sym[i,j]:2d} cv2_d4={cv2_hd4_sym[i,j]:2d} "
        f"| cos_full={cos_full[i,j]:.4f} cos_crop85={cos_crop[i,j]:.4f} | "
        f"{df.loc[i,'image_id'][:32]} <-> {df.loc[j,'image_id'][:32]}"
    )

# Print exact min d4_cos check against builder's reported max_d4_cos=0.9378
print(f"\nOverall max D4 cos_full={cos_full[ru, cu].max():.4f} | max D4 cos_crop85={cos_crop[ru, cu].max():.4f}")


# # **`Read-only ফরেনসিক ডায়াগনস্টিক (Drive-এ কিছু লিখবে না)`**

# In[9]:

from pathlib import Path
import tarfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

# --- 1. Load images_v1 read-only (does NOT touch Drive) ---
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)

WS = next(
    p for p in sorted(Path("/content/drive/MyDrive").glob("*PLB*"))
    if (p / "runs/images_v1/01_manifest/image_manifest.csv").is_file()
    and (p / "data_registry/images_v1/dataset.tar").is_file()
)
df = pd.read_csv(WS / "runs/images_v1/01_manifest/image_manifest.csv").reset_index(drop=True)
N = len(df)
LOCAL_V1 = Path("/content/datasets/images_v1")
if not (LOCAL_V1 / df["rgb_rel"].iloc[0]).is_file():
    LOCAL_V1.mkdir(parents=True, exist_ok=True)
    with tarfile.open(WS / "data_registry/images_v1/dataset.tar", "r") as tf:
        tf.extractall(LOCAL_V1, filter="data")

def resolve_v1(rel_path: str) -> Path:
    p = LOCAL_V1 / rel_path
    return p if p.is_file() else next(LOCAL_V1.rglob(Path(rel_path).name))

def d4_views(arr):
    out = []
    for k in range(4):
        r = np.ascontiguousarray(np.rot90(arr, k))
        out.append(r)
        out.append(np.ascontiguousarray(np.fliplr(r)))
    return out

def center_crop85(arr):
    h, w = arr.shape[:2]
    dy, dx = int(round(h * 0.075)), int(round(w * 0.075))
    return arr[dy:h - dy, dx:w - dx] if (h - 2 * dy > 16 and w - 2 * dx > 16) else arr

def dhash_pil(gray_u8, resample):
    small = np.asarray(Image.fromarray(gray_u8).resize((9, 8), resample), dtype=np.float32)
    return (small[:, 1:] > small[:, :-1]).astype(np.float32).ravel() * 2.0 - 1.0

def dhash_cv(gray_u8):
    small = cv2.resize(gray_u8, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small[:, 1:] > small[:, :-1]).astype(np.float32).ravel() * 2.0 - 1.0

def gray_vec16(gray_u8):
    small = np.asarray(Image.fromarray(gray_u8).resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-8)

def norm_highpass(gray_f32, mask_f32, sigma=2.5):
    num = cv2.GaussianBlur(gray_f32 * mask_f32, (0, 0), sigma)
    den = cv2.GaussianBlur(mask_f32, (0, 0), sigma)
    return gray_f32 - num / np.maximum(den, 1e-5)

def d4_ham(H0, H8):
    h = ((64.0 - (H0 @ H8.T).reshape(N, N, 8).max(axis=2)) / 2.0).round().astype(np.int32)
    return np.minimum(h, h.T)

def d4_cos_sym(G0, G8):
    c = (G0 @ G8.T).reshape(N, N, 8).max(axis=2)
    return np.maximum(c, c.T)

# --- 2. Compute builder crop D4 AND full-frame D4 ---
rgbs_full, leaves_full, crops_gray, crops_mask, bboxes = [], [], [], [], []
Hc0, Hc8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Gc0, Gc8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)
Hfl0, Hfl8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Hfc0, Hfc8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Gf0, Gf8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)
G85_0, G85_8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)

print(f"Loading & hashing {N} images_v1 rows (crop + full-frame) ...")
for i, row in df.iterrows():
    rgb = np.asarray(Image.open(resolve_v1(row["rgb_rel"])).convert("RGB"))
    leaf = np.asarray(Image.open(resolve_v1(row["leaf_rel"])).convert("L")) > 127
    rgbs_full.append(rgb)
    leaves_full.append(leaf)

    ys, xs = np.where(leaf)
    y0, y1, x0, x1 = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if len(ys) else (0, rgb.shape[0], 0, rgb.shape[1])
    bboxes.append((y0, y1, x0, x1))

    crop_g = np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).convert("L"))
    crops_gray.append(crop_g)
    crops_mask.append(leaf[y0:y1, x0:x1])
    cv_views = d4_views(crop_g)
    Hc0[i] = dhash_pil(cv_views[0], Image.BILINEAR)
    Gc0[i] = gray_vec16(cv_views[0])
    for s_idx, v in enumerate(cv_views):
        Hc8[i * 8 + s_idx] = dhash_pil(v, Image.BILINEAR)
        Gc8[i * 8 + s_idx] = gray_vec16(v)

    full_g = np.asarray(Image.fromarray(rgb).convert("L"))
    fv_views = d4_views(full_g)
    Hfl0[i] = dhash_pil(fv_views[0], Image.LANCZOS)
    Hfc0[i] = dhash_cv(fv_views[0])
    Gf0[i] = gray_vec16(fv_views[0])
    G85_0[i] = gray_vec16(center_crop85(fv_views[0]))
    for s_idx, v in enumerate(fv_views):
        Hfl8[i * 8 + s_idx] = dhash_pil(v, Image.LANCZOS)
        Hfc8[i * 8 + s_idx] = dhash_cv(v)
        Gf8[i * 8 + s_idx] = gray_vec16(v)
        G85_8[i * 8 + s_idx] = gray_vec16(center_crop85(v))

# Reconstruct exact v2 adjacency
crop_h = d4_ham(Hc0, Hc8)
crop_c = d4_cos_sym(Gc0, Gc8)
adj_base = (
    (crop_h <= 4)
    | ((crop_h <= 8) & (crop_c >= 0.93))
    | ((crop_h <= 12) & (crop_c >= 0.95))
    | (crop_c >= 0.985)
)
np.fill_diagonal(adj_base, False)

def d4_shape_and_hp(i, j):
    gi = cv2.resize(crops_gray[i], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    mi = (cv2.resize(crops_mask[i].astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0)
    hpi = norm_highpass(gi, mi.astype(np.float32), sigma=2.5)
    k_er = np.ones((3, 3), np.uint8)
    mi_e = cv2.erode(mi.astype(np.uint8), k_er, iterations=1) > 0
    best_hp, best_iou = -1.0, 0.0
    for gj_raw, mj_raw in zip(d4_views(crops_gray[j]), d4_views(crops_mask[j])):
        gj = cv2.resize(gj_raw, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        mj = (cv2.resize(mj_raw.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0)
        iou = float((mi & mj).sum()) / max(int((mi | mj).sum()), 1)
        mj_e = cv2.erode(mj.astype(np.uint8), k_er, iterations=1) > 0
        valid = mi_e & mj_e
        if valid.sum() < 120:
            continue
        hpj = norm_highpass(gj, mj.astype(np.float32), sigma=2.5)
        a, b = hpi[valid] - hpi[valid].mean(), hpj[valid] - hpj[valid].mean()
        hp_c = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        if hp_c > best_hp:
            best_hp, best_iou = hp_c, iou
    return best_iou, best_hp

adj_v2 = adj_base.copy()
ci, cj = np.where(np.triu((crop_h <= 12) & (crop_c >= 0.90) & (~adj_base), k=1))
for i, j in zip(ci, cj):
    iou, hp_c = d4_shape_and_hp(int(i), int(j))
    if (hp_c >= 0.42 and iou >= 0.94) or (iou >= 0.96):
        adj_v2[i, j] = adj_v2[j, i] = True

# Full-frame D4 similarity
full_hl = d4_ham(Hfl0, Hfl8)
full_hc = d4_ham(Hfc0, Hfc8)
full_hmin = np.minimum(full_hl, full_hc)
full_cf = d4_cos_sym(Gf0, Gf8)
full_c85 = d4_cos_sym(G85_0, G85_8)
best_fsym = (Gf0 @ Gf8.T).reshape(N, N, 8).argmax(axis=2)

# --- 3. Forensic printout on the 9 EXP-01-DIAG pairs ---
def find_id(exact_id):
    hits = df.index[df["image_id"] == exact_id].tolist()
    return hits[0] if len(hits) == 1 else None

diag_pairs = [
    ("CROSS 149-17",  "149_potato_late_blight_train_jpg.rf.db4a1257ae0c16f910f436ab76573719", "17_potato_late_blight_train_jpg.rf.0a92681f48145e6e6c42d806249e9698"),
    ("CROSS 33-34",   "33_potato_healthy_train_jpg.rf.6901df3eb72e85f6483b3bf396ec5c65",      "34_potato_healthy_train_jpg.rf.db30fa9bd4a95793a9eab350b6a08143"),
    ("CROSS 33-37",   "33_potato_healthy_train_jpg.rf.6901df3eb72e85f6483b3bf396ec5c65",      "37_potato_healthy_train_jpg.rf.806f7728e4d834de8386a43e8a7cf5f1"),
    ("CROSS 114-408", "114_potato_healthy_train_jpg.rf.1628cafd6b8703bc949e993d21654989",     "408_potato_healthy_train_jpg.rf.0819f9c1d9652efc731da9118356c59b"),
    ("WITHIN 146-222","146_potato_late_blight_train_jpg.rf.32f547de53e8d586876d19d067cefc1b", "222_potato_late_blight_train_jpg.rf.685c0da1203306261c60439a7736dcc7"),
    ("WITHIN 34-37",  "34_potato_healthy_train_jpg.rf.db30fa9bd4a95793a9eab350b6a08143",      "37_potato_healthy_train_jpg.rf.806f7728e4d834de8386a43e8a7cf5f1"),
    ("WITHIN 306-397","306_potato_healthy_train_jpg.rf.39fc1fff8a94646f042fa58539a64710",     "397_potato_healthy_train_jpg.rf.491dbb20ebd295c3cbdb934b7b44bb34"),
    ("WITHIN 388-89", "388_potato_healthy_train_jpg.rf.f01f517f0d5847f56c2d66625737f0b9",     "89_potato_healthy_train_jpg.rf.2a679110ac2ec52aaeb8a5f889af56e8"),
    ("FP 253-67",     "253_potato_late_blight_train_jpg.rf.dffbd8bc83b029d099a20755fddd61f3", "67_potato_healthy_train_jpg.rf.004a3cec3c0764f7eb1e3fb04f1edff1"),
]

print("\n=== FORENSIC COMPARISON: BUILDER CROP-D4 vs FULL-FRAME D4 (aligned leaf bbox shift) ===")
print(f"{'tag':15s} {'v2':3s} {'crop_h':>6s} {'crop_c':>7s} {'fl_h':>4s} {'fc_h':>4s} {'f_cos':>6s} {'c85':>6s} {'bbox_diff(y0,y1,x0,x1)':>24s} {'bbox_a -> aligned_b'}")
for tag, ida, idb in diag_pairs:
    a, b = find_id(ida), find_id(idb)
    if a is None or b is None:
        print(f"{tag:15s} NOT FOUND")
        continue
    la = leaves_full[a]
    lb_rot = d4_views(leaves_full[b])[int(best_fsym[a, b])]
    ya, xa = np.where(la)
    yb, xb = np.where(lb_rot)
    ba = (int(ya.min()), int(ya.max()) + 1, int(xa.min()), int(xa.max()) + 1)
    bb = (int(yb.min()), int(yb.max()) + 1, int(xb.min()), int(xb.max()) + 1)
    bdiff = tuple(abs(x - y) for x, y in zip(ba, bb)) if la.shape == lb_rot.shape else ("shp", la.shape, lb_rot.shape)
    print(f"{tag:15s} {str(bool(adj_v2[a,b]))[0]:3s} {crop_h[a,b]:6d} {crop_c[a,b]:7.4f} {full_hl[a,b]:4d} {full_hc[a,b]:4d} "
          f"{full_cf[a,b]:6.4f} {full_c85[a,b]:6.4f} {str(bdiff):>24s} {ba} -> {bb}")

# --- 4. Sweep candidate full-frame safety net across ALL 1,108 images_v1 pairs ---
adj_full_cand = (
    ((full_hmin <= 4) & (full_c85 >= 0.85))
    | ((full_hmin <= 8) & (full_c85 >= 0.93))
    | (full_c85 >= 0.975)
)
np.fill_diagonal(adj_full_cand, False)

iu, ju = np.triu_indices(N, k=1)
new_mask = adj_full_cand[iu, ju] & (~adj_v2[iu, ju])
ni, nj = iu[new_mask], ju[new_mask]
order = np.argsort(-full_c85[ni, nj])
ni, nj = ni[order], nj[order]
same_cls = df["disease_label"].values[ni] == df["disease_label"].values[nj]

print(f"\n=== ALL NEW EDGES FROM FULL-FRAME CLAUSE ON images_v1 (n={N}) ===")
print(f"New edges (not in adj_v2): total={len(ni)} | same_cls={same_cls.sum()} | MIXED_CLS={(~same_cls).sum()}")
for a, b in zip(ni[:40], nj[:40]):
    cflag = "SAME" if df.loc[a, "disease_label"] == df.loc[b, "disease_label"] else "DIFF"
    print(f"  [{cflag}] ({a:4d},{b:4d}) ch={crop_h[a,b]:2d} cc={crop_c[a,b]:.3f} | "
          f"fh={full_hl[a,b]:2d}/{full_hc[a,b]:2d} fc={full_cf[a,b]:.3f} c85={full_c85[a,b]:.3f} | "
          f"{df.loc[a,'image_id'][:22]} <-> {df.loc[b,'image_id'][:22]}")

# Check borderline unflagged pairs
border_mask = (~adj_v2[iu, ju]) & (~adj_full_cand[iu, ju]) & ((full_hmin[iu, ju] <= 8) | (full_c85[iu, ju] >= 0.88))
bi, bj = iu[border_mask], ju[border_mask]
order_b = np.argsort(-full_c85[bi, bj])
bi, bj = bi[order_b], bj[order_b]
print(f"\nBorderline UNFLAGGED pairs (full_hmin<=8 OR c85>=0.88, not in v2 or full_cand): {len(bi)}")
for a, b in zip(bi[:25], bj[:25]):
    cflag = "SAME" if df.loc[a, "disease_label"] == df.loc[b, "disease_label"] else "DIFF"
    print(f"  [{cflag}] ({a:4d},{b:4d}) ch={crop_h[a,b]:2d} cc={crop_c[a,b]:.3f} | "
          f"fh={full_hl[a,b]:2d}/{full_hc[a,b]:2d} fc={full_cf[a,b]:.3f} c85={full_c85[a,b]:.3f} | "
          f"{df.loc[a,'image_id'][:22]} <-> {df.loc[b,'image_id'][:22]}")

# Check landmark separation & transitive edges under adj_v3 = adj_v2 | adj_full_cand
adj_v3 = adj_v2 | adj_full_cand
parent = list(range(N))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for i, j in zip(*np.where(np.triu(adj_v3, k=1))):
    ri, rj = find(i), find(j)
    if ri != rj:
        parent[ri] = rj
_, cl_v3 = np.unique([find(i) for i in range(N)], return_inverse=True)

def idx_pref(pref):
    return df.index[df["image_id"].str.startswith(pref)].tolist()[0]

i_48, i_366 = idx_pref("117_potato_late_blight_train_jpg.rf.72d335520333d8c8"), idx_pref("232_potato_late_blight_train_jpg.rf.527b5a49c9d490d7")
i_441, i_615 = idx_pref("267_potato_late_blight_train_jpg.rf.a81688a3b7265545"), idx_pref("335_potato_late_blight_train_jpg.rf.08b19512c4c656a2")
i_765, i_946 = idx_pref("395_potato_late_blight_train_jpg.rf.2f172cf79bf93930"), idx_pref("52_potato_late_blight_train_jpg.rf.50b5f4382d0cb6a9f")
must_sep = [(i_441, i_48, "441-48"), (i_441, i_366, "441-366"), (i_441, i_615, "441-615"),
            (i_441, i_765, "441-765"), (i_441, i_946, "441-946"), (350, 802, "#41 LB"),
            (45, 799, "#37 H"), (42, 799, "#38 H"), (43, 799, "#48 H"),
            (1058, 1059, "#36 H"), (954, 1050, "#54 H")]
sep_fails = [t for a, b, t in must_sep if cl_v3[a] == cl_v3[b]]
mixed_cl = int((df.assign(cl=cl_v3).groupby("cl")["disease_label"].nunique() > 1).sum())
print(f"\nCandidate images_v3 clusters: {len(np.unique(cl_v3))} | mixed_class_clusters={mixed_cl} | must_sep_fails={sep_fails}")
for a, b, t in [(428, 430, "#21 H"), (624, 1100, "#35 H"), (83, 171, "#39 H"), (717, 937, "#55 H")]:
    print(f"  transitive {t}: direct_v3={bool(adj_v3[a,b])} same_cl_v3={cl_v3[a]==cl_v3[b]}")

# Save visual grids (green = leaf contour, red = crop bbox)
def save_bbox_grid(ia_list, ib_list, out_path, max_n=24):
    n_show = min(len(ia_list), max_n)
    if n_show == 0:
        print(f"No pairs for {out_path}")
        return
    fig, axes = plt.subplots(n_show, 2, figsize=(7.0, 2.35 * n_show))
    if n_show == 1:
        axes = np.expand_dims(axes, 0)
    for r in range(n_show):
        a, b = int(ia_list[r]), int(ib_list[r])
        for c, k in enumerate([a, b]):
            vis = rgbs_full[k].copy()
            cnts, _ = cv2.findContours(leaves_full[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
            y0, y1, x0, x1 = bboxes[k]
            cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 0), 2)
            axes[r, c].imshow(vis)
            axes[r, c].axis("off")
            axes[r, c].set_title(f"{k} | {df.loc[k,'image_id'][:28]}", fontsize=6.5)
        axes[r, 0].text(1.03, 0.5, f"ch={crop_h[a,b]}\ncc={crop_c[a,b]:.2f}\nfh={full_hl[a,b]}/{full_hc[a,b]}\nc85={full_c85[a,b]:.3f}",
                        transform=axes[r, 0].transAxes, ha="center", va="center", fontsize=6.5, color="crimson",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="crimson", lw=0.6))
    plt.tight_layout()
    plt.savefig(out_path, dpi=115)
    plt.close(fig)
    print(f"Saved -> {out_path} ({n_show} pairs)")

save_bbox_grid(ni, nj, "/content/v3_new_full_d4_edges.png")
save_bbox_grid(bi, bj, "/content/v3_borderline_pairs.png")


# # **`data_registry/images_v3/ বিল্ডার (প্যারেন্ট: images_v1)`**

# In[11]:

from pathlib import Path
import hashlib, json, shutil, tarfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# ==================== CONTROLS ====================
WRITE_BUNDLE = True             # 1) Run False to verify summary; 2) flip True to seal images_v3
VAL_FRAC = 0.15
TEST_FRAC = 0.15
SPLIT_SEED = 42
CLUSTER_695_ACTION = "keep_1057"   # Options: "keep_1057", "keep_698", "drop_both"
NEW_VERSION = "images_v3"
# ==================================================

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)

WS = next(
    p for p in sorted(Path("/content/drive/MyDrive").glob("*PLB*"))
    if (p / "runs/images_v1/01_manifest/image_manifest.csv").is_file()
    and (p / "data_registry/images_v1/dataset.tar").is_file()
)
df = pd.read_csv(WS / "runs/images_v1/01_manifest/image_manifest.csv").reset_index(drop=True)
N = len(df)
LOCAL_V1 = Path("/content/datasets/images_v1")
if not (LOCAL_V1 / df["rgb_rel"].iloc[0]).is_file():
    LOCAL_V1.mkdir(parents=True, exist_ok=True)
    with tarfile.open(WS / "data_registry/images_v1/dataset.tar", "r") as tf:
        tf.extractall(LOCAL_V1, filter="data")

def resolve_v1(rel_path: str) -> Path:
    p = LOCAL_V1 / rel_path
    return p if p.is_file() else next(LOCAL_V1.rglob(Path(rel_path).name))

def d4_views(arr):
    out = []
    for k in range(4):
        r = np.ascontiguousarray(np.rot90(arr, k))
        out.append(r)
        out.append(np.ascontiguousarray(np.fliplr(r)))
    return out

def center_crop85(arr):
    h, w = arr.shape[:2]
    dy, dx = int(round(h * 0.075)), int(round(w * 0.075))
    return arr[dy:h - dy, dx:w - dx] if (h - 2 * dy > 16 and w - 2 * dx > 16) else arr

def dhash_pil(gray_u8, resample):
    small = np.asarray(Image.fromarray(gray_u8).resize((9, 8), resample), dtype=np.float32)
    return (small[:, 1:] > small[:, :-1]).astype(np.float32).ravel() * 2.0 - 1.0

def dhash_cv(gray_u8):
    small = cv2.resize(gray_u8, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small[:, 1:] > small[:, :-1]).astype(np.float32).ravel() * 2.0 - 1.0

def gray_vec16(gray_u8):
    small = np.asarray(Image.fromarray(gray_u8).resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-8)

def norm_highpass(gray_f32, mask_f32, sigma=2.5):
    num = cv2.GaussianBlur(gray_f32 * mask_f32, (0, 0), sigma)
    den = cv2.GaussianBlur(mask_f32, (0, 0), sigma)
    return gray_f32 - num / np.maximum(den, 1e-5)

def d4_ham(H0, H8):
    h = ((64.0 - (H0 @ H8.T).reshape(N, N, 8).max(axis=2)) / 2.0).round().astype(np.int32)
    return np.minimum(h, h.T)

def d4_cos_sym(G0, G8):
    c = (G0 @ G8.T).reshape(N, N, 8).max(axis=2)
    return np.maximum(c, c.T)

# 1) Load quality metrics + crop-D4 + full-frame D4
crops_gray, crops_mask = [], []
black_pad_pct = np.zeros(N, dtype=np.float32)
sat_white_pct = np.zeros(N, dtype=np.float32)
green_excess = np.zeros(N, dtype=np.float32)

Hc0, Hc8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Gc0, Gc8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)
Hfl0, Hfl8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Hfc0, Hfc8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
G85_0, G85_8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)

for i, row in df.iterrows():
    rgb = np.asarray(Image.open(resolve_v1(row["rgb_rel"])).convert("RGB"))
    leaf = np.asarray(Image.open(resolve_v1(row["leaf_rel"])).convert("L")) > 127
    black_pad_pct[i] = float((rgb.max(axis=2) < 8).mean())
    if leaf.any():
        lpx = rgb[leaf]
        sat_white_pct[i] = float((lpx.min(axis=1) >= 245).mean())
        lpx_f = lpx.astype(np.float32)
        green_excess[i] = float((lpx_f[:, 1] - 0.5 * (lpx_f[:, 0] + lpx_f[:, 2])).mean())

    ys, xs = np.where(leaf)
    y0, y1, x0, x1 = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if len(ys) else (0, rgb.shape[0], 0, rgb.shape[1])
    crop_g = np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).convert("L"))
    crops_gray.append(crop_g)
    crops_mask.append(leaf[y0:y1, x0:x1])

    cv_views = d4_views(crop_g)
    Hc0[i] = dhash_pil(cv_views[0], Image.BILINEAR)
    Gc0[i] = gray_vec16(cv_views[0])
    for s_idx, v in enumerate(cv_views):
        Hc8[i * 8 + s_idx] = dhash_pil(v, Image.BILINEAR)
        Gc8[i * 8 + s_idx] = gray_vec16(v)

    full_g = np.asarray(Image.fromarray(rgb).convert("L"))
    fv_views = d4_views(full_g)
    Hfl0[i] = dhash_pil(fv_views[0], Image.LANCZOS)
    Hfc0[i] = dhash_cv(fv_views[0])
    G85_0[i] = gray_vec16(center_crop85(fv_views[0]))
    for s_idx, v in enumerate(fv_views):
        Hfl8[i * 8 + s_idx] = dhash_pil(v, Image.LANCZOS)
        Hfc8[i * 8 + s_idx] = dhash_cv(v)
        G85_8[i * 8 + s_idx] = gray_vec16(center_crop85(v))

df["black_pad_pct"] = black_pad_pct
df["sat_white_pct"] = sat_white_pct
df["green_excess"] = green_excess

# 2) Combine v2 crop-D4 rule + full-frame D4 safety net
crop_h, crop_c = d4_ham(Hc0, Hc8), d4_cos_sym(Gc0, Gc8)
adj_base = (
    (crop_h <= 4)
    | ((crop_h <= 8) & (crop_c >= 0.93))
    | ((crop_h <= 12) & (crop_c >= 0.95))
    | (crop_c >= 0.985)
)
np.fill_diagonal(adj_base, False)

def d4_shape_and_hp(i, j):
    gi = cv2.resize(crops_gray[i], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    mi = (cv2.resize(crops_mask[i].astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0)
    hpi = norm_highpass(gi, mi.astype(np.float32), sigma=2.5)
    k_er = np.ones((3, 3), np.uint8)
    mi_e = cv2.erode(mi.astype(np.uint8), k_er, iterations=1) > 0
    best_hp, best_iou = -1.0, 0.0
    for gj_raw, mj_raw in zip(d4_views(crops_gray[j]), d4_views(crops_mask[j])):
        gj = cv2.resize(gj_raw, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        mj = (cv2.resize(mj_raw.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0)
        iou = float((mi & mj).sum()) / max(int((mi | mj).sum()), 1)
        mj_e = cv2.erode(mj.astype(np.uint8), k_er, iterations=1) > 0
        valid = mi_e & mj_e
        if valid.sum() < 120:
            continue
        hpj = norm_highpass(gj, mj.astype(np.float32), sigma=2.5)
        a, b = hpi[valid] - hpi[valid].mean(), hpj[valid] - hpj[valid].mean()
        hp_c = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        if hp_c > best_hp:
            best_hp, best_iou = hp_c, iou
    return best_iou, best_hp

adj_v2 = adj_base.copy()
ci, cj = np.where(np.triu((crop_h <= 12) & (crop_c >= 0.90) & (~adj_base), k=1))
rescued_tex = 0
for i, j in zip(ci, cj):
    iou, hp_c = d4_shape_and_hp(int(i), int(j))
    if (hp_c >= 0.42 and iou >= 0.94) or (iou >= 0.96):
        adj_v2[i, j] = adj_v2[j, i] = True
        rescued_tex += 1

full_hmin = np.minimum(d4_ham(Hfl0, Hfl8), d4_ham(Hfc0, Hfc8))
full_c85 = d4_cos_sym(G85_0, G85_8)
adj_full = (
    ((full_hmin <= 4) & (full_c85 >= 0.85))
    | ((full_hmin <= 8) & (full_c85 >= 0.93))
    | (full_c85 >= 0.975)
)
np.fill_diagonal(adj_full, False)

adj_v3 = adj_v2 | adj_full
n_new_full_edges = int(np.triu(adj_full & (~adj_v2), k=1).sum())

parent = list(range(N))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for i, j in zip(*np.where(np.triu(adj_v3, k=1))):
    ri, rj = find(i), find(j)
    if ri != rj:
        parent[ri] = rj
_, df["cluster_v3"] = np.unique([find(i) for i in range(N)], return_inverse=True)

# 3) Updated forensic assertions
def same_cl(a, b):
    return int(df.loc[a, "cluster_v3"]) == int(df.loc[b, "cluster_v3"])

def idx_pref(pref):
    hits = df.index[df["image_id"].str.startswith(pref)].tolist()
    assert len(hits) == 1, f"Expected 1 match for {pref}, got {hits}"
    return hits[0]

i_698  = idx_pref("369_potato_late_blight_train_jpg.rf.6de0e1797758d19c")
i_1057 = idx_pref("80_potato_late_blight_train_jpg.rf.3f06636cb4d9ecc18")
i_48, i_366 = idx_pref("117_potato_late_blight_train_jpg.rf.72d335520333d8c8"), idx_pref("232_potato_late_blight_train_jpg.rf.527b5a49c9d490d7")
i_441, i_615 = idx_pref("267_potato_late_blight_train_jpg.rf.a81688a3b7265545"), idx_pref("335_potato_late_blight_train_jpg.rf.08b19512c4c656a2")
i_765, i_946 = idx_pref("395_potato_late_blight_train_jpg.rf.2f172cf79bf93930"), idx_pref("52_potato_late_blight_train_jpg.rf.50b5f4382d0cb6a9f")

assert (df.groupby("cluster_v3")["disease_label"].nunique() == 1).all(), "Mixed disease_label in cluster!"

must_merge = [
    (724, 732, "#02 LB"), (294, 477, "#05 LB"), (102, 104, "#14 LB"),
    (113, 135, "#08 LB/cl620"), (725, 748, "#44 H"), (782, 1024, "#26 H"),
    (i_765, i_946, "765-946"), (i_698, i_1057, "698-1057"),
    # Confirmed full-frame duplicates that previously slipped past crop-D4:
    (129, 214, "149-17"), (125, 339, "146-222"), (623, 649, "33-34"),
    (649, 725, "34-37"), (540, 768, "306-397"), (746, 1071, "388-89"),
    (45, 799, "#37 H (116-408)"), (42, 799, "#38 H (114-408)"), (43, 799, "#48 H (115-408)"),
    (428, 430, "#21 H"), (624, 1100, "#35 H"), (83, 171, "#39 H"), (717, 937, "#55 H"),
]
for a, b, tag in must_merge:
    assert same_cl(a, b), f"ASSERT FAIL: expected {tag} ({a},{b}) merged!"

must_separate = [
    (i_441, i_48, "441-48"), (i_441, i_366, "441-366"), (i_441, i_615, "441-615"),
    (i_441, i_765, "441-765"), (i_441, i_946, "441-946"), (350, 802, "#41 LB"),
    (1058, 1059, "#36 H"), (954, 1050, "#54 H"),
]
for a, b, tag in must_separate:
    assert not same_cl(a, b), f"ASSERT FAIL: expected {tag} ({a},{b}) SEPARATED!"

print(f"=== {NEW_VERSION} DEDUP SUMMARY (all {1 + len(must_merge) + len(must_separate)} assertions PASSED) ===")
print(f"v1 rows={N} -> unique clusters={df['cluster_v3'].nunique()} | new_full_frame_edges={n_new_full_edges} | rescued_tex_iou={rescued_tex}")
print(f"Cluster size dist: {df.groupby('cluster_v3').size().value_counts().sort_index().to_dict()}")

# 4) Select 1 canonical representative per cluster (exposure & color-cast guarded)
kept_indices, drop_reasons = [], {}
for cid, grp in df.groupby("cluster_v3"):
    idxs = grp.index.tolist()
    if i_698 in idxs and i_1057 in idxs:
        if CLUSTER_695_ACTION == "drop_both":
            for k in idxs:
                drop_reasons[k] = "manual_drop_ambiguous_695"
            continue
        chosen = i_1057 if CLUSTER_695_ACTION == "keep_1057" else i_698
    else:
        med_s = float(grp["s_gt"].median())
        chosen = min(
            idxs,
            key=lambda k: (
                int(df.loc[k, "black_pad_pct"] > 0.01),
                round(float(df.loc[k, "spillover_ratio"]), 4),
                abs(float(df.loc[k, "s_gt"]) - med_s),
                int(df.loc[k, "sat_white_pct"] > 0.05),
                int(df.loc[k, "green_excess"] < 5.0) if df.loc[k, "disease_label"] == "Potato Healthy" else 0,
                str(df.loc[k, "image_id"]),
            )
        )
    kept_indices.append(chosen)
    for k in idxs:
        if k != chosen:
            drop_reasons[k] = f"dup_of_{df.loc[chosen, 'image_id'][:24]}"

canon_df = df.loc[sorted(kept_indices)].copy().reset_index(drop=True)
kept_set = set(canon_df["image_id"])

# 5) Deterministic Group-Stratified Split (70/15/15 by severity_class)
rng = np.random.default_rng(SPLIT_SEED)
new_splits = np.empty(len(canon_df), dtype=object)
for _, grp in canon_df.groupby("severity_class"):
    pos = grp.index.values.copy()
    rng.shuffle(pos)
    n_c = len(pos)
    n_val = max(1, int(round(n_c * VAL_FRAC)))
    n_tst = max(1, int(round(n_c * TEST_FRAC)))
    new_splits[pos[:n_val]] = "valid"
    new_splits[pos[n_val:n_val + n_tst]] = "test"
    new_splits[pos[n_val + n_tst:]] = "train"
canon_df["new_split"] = new_splits

print(f"\n=== FINAL {NEW_VERSION} CANONICAL SPLIT (seed={SPLIT_SEED}) ===")
print(pd.crosstab(canon_df["disease_label"], canon_df["new_split"], margins=True))
print()
print(pd.crosstab(canon_df["severity_class"], canon_df["new_split"], margins=True))

# Verify ZERO leakage in canonical set (crop-D4 AND full-frame D4)
orig_idx_map = {img_id: i for i, img_id in enumerate(df["image_id"])}
c_orig = np.array([orig_idx_map[x] for x in canon_df["image_id"]])
sub_adj = adj_v3[np.ix_(c_orig, c_orig)]
np.fill_diagonal(sub_adj, False)
assert not sub_adj.any(), "CRITICAL: adj_v3 edge remains inside canonical set!"
assert canon_df["rgb_sha256"].nunique() == len(canon_df), "CRITICAL: duplicate SHA-256 remains!"
iu_c, ju_c = np.triu_indices(len(c_orig), k=1)
print(f"\nLeakage gate PASSED: SHA256_dups=0 | adj_v3_edges=0 | min_full_h={full_hmin[np.ix_(c_orig, c_orig)][iu_c, ju_c].min()} | max_c85={full_c85[np.ix_(c_orig, c_orig)][iu_c, ju_c].max():.4f}")

# 6) Write immutable data_registry/images_v3/ bundle
if not WRITE_BUNDLE:
    print("\n[DRY RUN ONLY] Nothing written to Drive. Set WRITE_BUNDLE = True to seal images_v3.")
else:
    OUT_DIR = WS / "data_registry" / NEW_VERSION
    assert not (OUT_DIR / "dataset.tar").exists(), f"{OUT_DIR / 'dataset.tar'} already exists!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_DIR = Path(f"/content/_build_{NEW_VERSION}")
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    for sp in ["train", "valid", "test"]:
        for sub in ["images", "leaf_masks", "lesion_masks"]:
            (STAGE_DIR / sub / sp).mkdir(parents=True, exist_ok=True)

    index_rows = []
    for _, row in canon_df.iterrows():
        sp = row["new_split"]
        rgb_rel_new = f"images/{sp}/{Path(row['rgb_rel']).name}"
        lf_rel_new = f"leaf_masks/{sp}/{Path(row['leaf_rel']).name}"
        ls_rel_new = f"lesion_masks/{sp}/{Path(row['lesion_rel']).name}"
        shutil.copy2(resolve_v1(row["rgb_rel"]), STAGE_DIR / rgb_rel_new)
        shutil.copy2(resolve_v1(row["leaf_rel"]), STAGE_DIR / lf_rel_new)
        shutil.copy2(resolve_v1(row["lesion_rel"]), STAGE_DIR / ls_rel_new)
        index_rows.append({
            "image_id": row["image_id"], "split": sp, "disease_label": row["disease_label"],
            "rgb_rel": rgb_rel_new, "leaf_rel": lf_rel_new, "lesion_rel": ls_rel_new,
            "leaf_source": row["leaf_source"],
        })

    idx_df = pd.DataFrame(index_rows)
    idx_df.to_csv(STAGE_DIR / "dataset_index.csv", index=False)

    tar_out = OUT_DIR / "dataset.tar"
    with tarfile.open(tar_out, "w") as tf:
        tf.add(STAGE_DIR / "dataset_index.csv", arcname="dataset_index.csv")
        for sub in ["images", "leaf_masks", "lesion_masks"]:
            tf.add(STAGE_DIR / sub, arcname=sub)

    h = hashlib.sha256()
    with open(tar_out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    tar_sha = h.hexdigest()

    split_lookup = dict(zip(canon_df["image_id"], canon_df["new_split"]))
    audit_map = df[["image_id", "split", "disease_label", "severity_class", "s_gt", "cluster_v3", "black_pad_pct", "spillover_ratio", "sat_white_pct", "green_excess"]].copy()
    audit_map.rename(columns={"split": "old_split_v1"}, inplace=True)
    audit_map["kept_canonical"] = audit_map["image_id"].isin(kept_set)
    audit_map["new_split_v3"] = audit_map["image_id"].map(split_lookup).fillna("")
    audit_map["drop_reason"] = [drop_reasons.get(i, "") for i in range(N)]
    audit_map.to_csv(OUT_DIR / "dedup_audit_map.csv", index=False)

    bundle_manifest = {
        "image_version": NEW_VERSION,
        "parent_version": "images_v1",
        "dedup_rule": "v2_crop_d4_plus_tex_iou OR ((full_hmin<=4)&(full_c85>=0.85)) | ((full_hmin<=8)&(full_c85>=0.93)) | (full_c85>=0.975)",
        "canonical_tie_break": "unpadded -> lowest_spillover -> closest_median_s_gt -> not_overexposed(sat_white<=5%) -> healthy_natural_green(gex>=5) -> image_id",
        "cluster_695_action": CLUSTER_695_ACTION,
        "split_strategy": f"group_stratified_by_severity_class_seed{SPLIT_SEED}_{int(round((1-VAL_FRAC-TEST_FRAC)*100))}_{int(round(VAL_FRAC*100))}_{int(round(TEST_FRAC*100))}",
        "n_source_v1": int(N),
        "n_canonical": int(len(idx_df)),
        "n_new_full_frame_edges": n_new_full_edges,
        "n_rescued_tex_iou": int(rescued_tex),
        "split_counts": idx_df["split"].value_counts().to_dict(),
        "class_counts": idx_df["disease_label"].value_counts().to_dict(),
        "severity_counts": canon_df["severity_class"].value_counts().to_dict(),
        "dataset_tar_bytes": int(tar_out.stat().st_size),
        "dataset_tar_sha256": tar_sha,
    }
    (OUT_DIR / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, indent=2), encoding="utf-8")
    source_info = {
        "source_bundle": "data_registry/images_v1/dataset.tar",
        "notes": "Physical-leaf deduplicated (v2 crop-D4 + full-frame D4 safety net fixing bbox-shift misses) and re-split.",
    }
    (OUT_DIR / "source_info.json").write_text(json.dumps(source_info, indent=2), encoding="utf-8")
    print(f"\n[SEALED] {tar_out} ({tar_out.stat().st_size / 1e6:.2f} MB | sha256={tar_sha[:16]}...)")


# # **`কনফিগ সুইচ করো: pipeline_config.yaml-এ active_image_version: images_v3 সেট করো:`**

# In[12]:

from pathlib import Path
import json, shutil, yaml

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
cfg_path = WS / "pipeline_config.yaml"
bak_path = WS / "pipeline_config.yaml.bak_v2"
v3_dir = WS / "data_registry/images_v3"

for fn in ["dataset.tar", "bundle_manifest.json", "source_info.json", "dedup_audit_map.csv"]:
    assert (v3_dir / fn).is_file(), f"Missing {v3_dir / fn}"

if not bak_path.exists():
    shutil.copy2(cfg_path, bak_path)

txt = cfg_path.read_text(encoding="utf-8")
new_txt = "\n".join(
    "active_image_version: images_v3" if line.strip().startswith("active_image_version:") else line
    for line in txt.splitlines()
) + "\n"
cfg_path.write_text(new_txt, encoding="utf-8")

cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
assert cfg["active_image_version"] == "images_v3"
bm = json.loads((v3_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
print(f"active_image_version -> {cfg['active_image_version']} | n={bm['n_canonical']} | splits={bm['split_counts']} | sha={bm['dataset_tar_sha256'][:16]}...")


# # **`(img_v3) EXP-01-DIAG`**

# In[13]:

from pathlib import Path
import json, tarfile
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
import matplotlib.pyplot as plt

# ==================== 1. CONFIG & UNPACK ====================
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)

WS = next(
    p for p in sorted(Path("/content/drive/MyDrive").glob("*PLB*"))
    if (p / "pipeline_config.yaml").is_file()
)
cfg = yaml.safe_load((WS / "pipeline_config.yaml").read_text(encoding="utf-8"))
VER = cfg["active_image_version"]
REG_DIR = WS / "data_registry" / VER
TAR_PATH = REG_DIR / "dataset.tar"
BM_PATH = REG_DIR / "bundle_manifest.json"
AM_PATH = REG_DIR / "dedup_audit_map.csv"
LOCAL_DIR = Path(f"/content/datasets/{VER}")

assert TAR_PATH.is_file(), f"Missing {TAR_PATH}"
assert BM_PATH.is_file(), f"Missing {BM_PATH}"

if not (LOCAL_DIR / "dataset_index.csv").is_file():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r") as tf:
        tf.extractall(LOCAL_DIR, filter="data")

df = pd.read_csv(LOCAL_DIR / "dataset_index.csv").reset_index(drop=True)
N = len(df)
split_counts = df["split"].value_counts().to_dict()

print("=" * 80)
print(f"EXP-01-DIAG | version={VER} | n={N} | splits={split_counts}")
print("=" * 80)

# ==================== 2. MANIFEST & CLUSTER MAP ====================
bm = json.loads(BM_PATH.read_text(encoding="utf-8"))
print("\n[1/4] bundle_manifest.json keys & rule/gate/hash fields:")
print(f"  keys: {list(bm.keys())}")
for k in ["dedup_rule", "canonical_tie_break", "n_source_v1", "n_canonical",
          "n_new_full_frame_edges", "n_rescued_tex_iou", "dataset_tar_sha256"]:
    if k in bm:
        print(f"  {k}: {bm[k]}")

def norm_key(x):
    return str(x).strip().lower()

def stem_key(x):
    return Path(str(x).strip().lower()).stem

cluster_map = {}
s_gt_map = {}
if AM_PATH.is_file():
    am = pd.read_csv(AM_PATH)
    cl_col = next((c for c in ["cluster_v3", "cluster_v2", "cluster_d4", "cluster_id"] if c in am.columns), None)
    if cl_col is not None and "image_id" in am.columns:
        for _, r in am.iterrows():
            k1 = norm_key(r["image_id"])
            k2 = stem_key(r["image_id"])
            cluster_map[k1] = str(r[cl_col])
            cluster_map[k2] = str(r[cl_col])
            if "s_gt" in am.columns and pd.notna(r["s_gt"]):
                s_gt_map[k1] = float(r["s_gt"])
                s_gt_map[k2] = float(r["s_gt"])
    print(f"\n  dedup_audit_map cols={list(am.columns)} | cl_col={cl_col} | mapped_ids={sum(norm_key(i) in cluster_map or stem_key(i) in cluster_map for i in df['image_id'])}/{N}")
else:
    print("\n  [WARN] dedup_audit_map.csv not found.")

def get_cl(img_id):
    return cluster_map.get(norm_key(img_id), cluster_map.get(stem_key(img_id), "?"))

def get_sgt(img_id):
    return s_gt_map.get(norm_key(img_id), s_gt_map.get(stem_key(img_id), float("nan")))

# ==================== 3. LOAD IMAGES & D4 METRICS ====================
print("\n[2/4] Computing PIL LANCZOS, cv2 INTER_AREA D4 dHash & crop85-gray cosine ...")

def d4_views(arr):
    out = []
    for k in range(4):
        r = np.ascontiguousarray(np.rot90(arr, k))
        out.append(r)
        out.append(np.ascontiguousarray(np.fliplr(r)))
    return out

def center_crop85(arr):
    h, w = arr.shape[:2]
    dy, dx = int(round(h * 0.075)), int(round(w * 0.075))
    return arr[dy:h - dy, dx:w - dx] if (h - 2 * dy > 16 and w - 2 * dx > 16) else arr

def dhash_pil(gray_u8):
    small = np.asarray(Image.fromarray(gray_u8).resize((9, 8), Image.LANCZOS), dtype=np.float32)
    return (small[:, 1:] > small[:, :-1]).astype(np.float32).ravel() * 2.0 - 1.0

def dhash_cv(gray_u8):
    small = cv2.resize(gray_u8, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small[:, 1:] > small[:, :-1]).astype(np.float32).ravel() * 2.0 - 1.0

def gray_vec16(gray_u8):
    small = np.asarray(Image.fromarray(gray_u8).resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-8)

rgbs, grays, leaves = [], [], []
Hp0, Hp8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Hc0, Hc8 = np.zeros((N, 64), np.float32), np.zeros((N * 8, 64), np.float32)
Gf0, Gf8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)
G85_0, G85_8 = np.zeros((N, 256), np.float32), np.zeros((N * 8, 256), np.float32)
gray_stds = np.zeros(N, np.float32)

for i, row in df.iterrows():
    rgb = np.asarray(Image.open(LOCAL_DIR / row["rgb_rel"]).convert("RGB"))
    leaf = np.asarray(Image.open(LOCAL_DIR / row["leaf_rel"]).convert("L")) > 127
    g = np.asarray(Image.fromarray(rgb).convert("L"))
    rgbs.append(rgb)
    grays.append(g)
    leaves.append(leaf)
    gray_stds[i] = float(g.std())

    views = d4_views(g)
    Hp0[i] = dhash_pil(views[0])
    Hc0[i] = dhash_cv(views[0])
    Gf0[i] = gray_vec16(views[0])
    G85_0[i] = gray_vec16(center_crop85(views[0]))
    for s_idx, v in enumerate(views):
        Hp8[i * 8 + s_idx] = dhash_pil(v)
        Hc8[i * 8 + s_idx] = dhash_cv(v)
        Gf8[i * 8 + s_idx] = gray_vec16(v)
        G85_8[i * 8 + s_idx] = gray_vec16(center_crop85(v))

print(f"  gray_std min={gray_stds.min():.2f}, median={np.median(gray_stds):.2f}, <10 count={(gray_stds < 10).sum()}")

def ham_dir(H0, H8):
    return ((64.0 - (H0 @ H8.T).reshape(N, N, 8).max(axis=2)) / 2.0).round().astype(np.int32)

def ham_id(H0):
    return ((64.0 - (H0 @ H0.T)) / 2.0).round().astype(np.int32)

pil_id = ham_id(Hp0)
pil_d4_dir = ham_dir(Hp0, Hp8)
pil_d4_sym = np.minimum(pil_d4_dir, pil_d4_dir.T)

cv2_id = ham_id(Hc0)
cv2_d4_dir = ham_dir(Hc0, Hc8)
cv2_d4_sym = np.minimum(cv2_d4_dir, cv2_d4_dir.T)

cos_full_dir = (Gf0 @ Gf8.T).reshape(N, N, 8).max(axis=2)
cos_full = np.maximum(cos_full_dir, cos_full_dir.T)
best_sym = (Gf0 @ Gf8.T).reshape(N, N, 8).argmax(axis=2)

cos_c85_dir = (G85_0 @ G85_8.T).reshape(N, N, 8).max(axis=2)
cos_c85 = np.maximum(cos_c85_dir, cos_c85_dir.T)

# ==================== 4. STRICT UPPER-TRIANGLE STATS ====================
iu, ju = np.triu_indices(N, k=1)
splits = df["split"].values
is_cross = splits[iu] != splits[ju]

print("\n[3/4] Exact strictly-upper-triangle (i < j) statistics:")
for label, mat_id, mat_dir, mat_sym in [
    ("PIL_LANCZOS", pil_id, pil_d4_dir, pil_d4_sym),
    ("CV2_INTER_AREA", cv2_id, cv2_d4_dir, cv2_d4_sym),
]:
    print(f"  {label}:")
    for name, m in [("identity", mat_id), ("D4 (dir)", mat_dir), ("D4 (sym)", mat_sym)]:
        vals_c = m[iu[is_cross], ju[is_cross]]
        vals_w = m[iu[~is_cross], ju[~is_cross]]
        print(f"    {name:10s} min cross/in = {vals_c.min():2d}/{vals_w.min():2d} | "
              f"cross<=4: {(vals_c <= 4).sum():2d} | within<=4: {(vals_w <= 4).sum():2d} | "
              f"cross<=8: {(vals_c <= 8).sum():2d} | within<=8: {(vals_w <= 8).sum():2d}")

print(f"\n  Overall max D4 cos_full={cos_full[iu, ju].max():.4f} | max D4 cos_crop85={cos_c85[iu, ju].max():.4f}")

# ==================== 5. WIDER GATE FILTER & VISUAL GRID ====================
flag_mask = (
    (pil_d4_sym[iu, ju] <= 8)
    | (cv2_d4_sym[iu, ju] <= 8)
    | (cos_c85[iu, ju] >= 0.88)
)
fi, fj = iu[flag_mask], ju[flag_mask]
order = np.argsort(-(cos_c85[fi, fj] * 100.0 - 2.0 * np.minimum(pil_d4_sym[fi, fj], cv2_d4_sym[fi, fj])))
fi, fj = fi[order], fj[order]

rows_out = []
for a, b in zip(fi, fj):
    a, b = int(a), int(b)
    sid = int(best_sym[a, b])
    ga = grays[a].astype(np.float32)
    gb_r = d4_views(grays[b])[sid].astype(np.float32)
    la = leaves[a]
    lb_r = d4_views(leaves[b])[sid]
    if ga.shape == gb_r.shape:
        gray_mae = float(np.abs(ga - gb_r).mean())
        inter = int((la & lb_r).sum())
        union = int((la | lb_r).sum())
        iou_d4 = float(inter / max(union, 1))
    else:
        gray_mae = float("nan")
        iou_d4 = float("nan")

    rows_out.append({
        "kind": "CROSS" if splits[a] != splits[b] else "WITHIN",
        "split_a": splits[a], "split_b": splits[b],
        "cls_a": df.loc[a, "disease_label"], "cls_b": df.loc[b, "disease_label"],
        "cl_a": get_cl(df.loc[a, "image_id"]), "cl_b": get_cl(df.loc[b, "image_id"]),
        "s_gt_a": round(get_sgt(df.loc[a, "image_id"]), 2),
        "s_gt_b": round(get_sgt(df.loc[b, "image_id"]), 2),
        "pil_id_h": int(pil_id[a, b]),
        "pil_d4_h": int(pil_d4_sym[a, b]),
        "cv2_d4_h": int(cv2_d4_sym[a, b]),
        "sym_idx": sid,
        "cos_full": round(float(cos_full[a, b]), 4),
        "cos_crop85": round(float(cos_c85[a, b]), 4),
        "iou_d4": round(iou_d4, 4),
        "gray_mae": round(gray_mae, 2),
        "id_a": df.loc[a, "image_id"], "id_b": df.loc[b, "image_id"],
        "_a": a, "_b": b,
    })

res_df = pd.DataFrame(rows_out)
n_cross = int((res_df["kind"] == "CROSS").sum()) if len(res_df) else 0
n_within = int((res_df["kind"] == "WITHIN").sum()) if len(res_df) else 0
print(f"\n[4/4] ALL flagged pairs (pil_d4<=8 | cv2_d4<=8 | cos_crop85>=0.88): total={len(res_df)} (CROSS={n_cross}, WITHIN={n_within})")

csv_out = f"/content/{VER}_gate_flagged_pairs.csv"
png_out = f"/content/{VER}_gate_flagged_pairs.png"
if len(res_df):
    show_cols = [c for c in res_df.columns if not c.startswith("_")]
    res_df[show_cols].to_csv(csv_out, index=False)
    print(res_df[show_cols].head(30).to_string(index=False))

    # Render top-24 flagged pairs sorted by risk (strictly all CROSS first, then highest cos_crop85)
    grid_df = pd.concat([
        res_df[res_df["kind"] == "CROSS"].sort_values("cos_crop85", ascending=False),
        res_df[res_df["kind"] == "WITHIN"].sort_values("cos_crop85", ascending=False),
    ]).head(24).reset_index(drop=True)

    fig, axes = plt.subplots(len(grid_df), 3, figsize=(9.5, 2.35 * len(grid_df)))
    if len(grid_df) == 1:
        axes = np.expand_dims(axes, 0)
    for r, rr in grid_df.iterrows():
        a, b, sid = int(rr["_a"]), int(rr["_b"]), int(rr["sym_idx"])
        img_a = rgbs[a]
        img_b = rgbs[b]
        img_ba = d4_views(img_b)[sid]
        axes[r, 0].imshow(img_a)
        axes[r, 0].set_title(f"{rr['kind']} | {rr['split_a']} | cl={rr['cl_a']} | s={rr['s_gt_a']:.1f}\n{rr['id_a'][:28]}", fontsize=6.5)
        axes[r, 1].imshow(img_b)
        axes[r, 1].set_title(f"{rr['split_b']} | cl={rr['cl_b']} | s={rr['s_gt_b']:.1f}\n{rr['id_b'][:28]}", fontsize=6.5)
        axes[r, 2].imshow(img_ba)
        axes[r, 2].set_title(f"aligned sym={sid} | pH={rr['pil_d4_h']} cH={rr['cv2_d4_h']}\ncos={rr['cos_full']:.3f} c85={rr['cos_crop85']:.3f} IoU={rr['iou_d4']:.3f}", fontsize=6.5)
        for ax in axes[r]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(png_out, dpi=115)
    plt.close(fig)
    print(f"\nSaved visual grid (top {len(grid_df)}) -> {png_out} & CSV -> {csv_out}")
else:
    print("No pairs flagged! Saving empty CSV.")
    pd.DataFrame().to_csv(csv_out, index=False)

# Top-10 closest CROSS-split pairs
cross_idx = np.where(is_cross)[0]
c_ord = np.argsort(-cos_c85[iu[cross_idx], ju[cross_idx]])[:10]
print("\nTop-10 closest CROSS-split pairs (by cos_crop85, strictly i < j):")
for idx_k in cross_idx[c_ord]:
    a, b = int(iu[idx_k]), int(ju[idx_k])
    print(f"  {splits[a]:5s} vs {splits[b]:5s} | pil_d4={pil_d4_sym[a,b]:2d} cv2_d4={cv2_d4_sym[a,b]:2d} "
          f"| cos_full={cos_full[a,b]:.4f} cos_crop85={cos_c85[a,b]:.4f} | {df.loc[a,'image_id'][:24]} <-> {df.loc[b,'image_id'][:24]}")


# In[2]:

from pathlib import Path
import tarfile
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import models, transforms

# 1) Load active dataset (images_v3) read-only
WS = next(
    p for p in sorted(Path("/content/drive/MyDrive").glob("*PLB*"))
    if (p / "pipeline_config.yaml").is_file()
)
cfg = yaml.safe_load((WS / "pipeline_config.yaml").read_text(encoding="utf-8"))
VER = cfg["active_image_version"]
LOCAL_DIR = Path(f"/content/datasets/{VER}")
if not (LOCAL_DIR / "dataset_index.csv").is_file():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(WS / "data_registry" / VER / "dataset.tar", "r") as tf:
        tf.extractall(LOCAL_DIR, filter="data")

df = pd.read_csv(LOCAL_DIR / "dataset_index.csv").reset_index(drop=True)
N = len(df)
print(f"Running SIFT + Embedding audit on {VER} (n={N}) ...")

# 2) Compute MobileNetV3-Small embeddings (fast candidate filter across all 730x730 pairs)
#    using D4 views to shortlist pairs that share visual/structural semantics
device = "cuda" if torch.cuda.is_available() else "cpu"
net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT).to(device).eval()
feat_net = torch.nn.Sequential(net.features, net.avgpool, torch.nn.Flatten()).to(device).eval()
tf_emb = transforms.Compose([
    transforms.Resize((192, 192)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

rgbs, grays_clahe = [], []
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
for _, row in df.iterrows():
    rgb = np.asarray(Image.open(LOCAL_DIR / row["rgb_rel"]).convert("RGB"))
    rgbs.append(rgb)
    # CLAHE-normalized grayscale reduces overexposure impact for SIFT
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grays_clahe.append(clahe.apply(g))

@torch.no_grad()
def embed_rot_list(imgs, rot_k=0, flip=False, bs=64):
    feats = []
    for s in range(0, len(imgs), bs):
        batch_imgs = []
        for x in imgs[s:s + bs]:
            v = np.rot90(x, rot_k)
            if flip:
                v = np.fliplr(v)
            batch_imgs.append(tf_emb(Image.fromarray(np.ascontiguousarray(v))))
        z = F.normalize(feat_net(torch.stack(batch_imgs).to(device)).float(), dim=1).cpu().numpy()
        feats.append(z)
    return np.vstack(feats)

E0 = embed_rot_list(rgbs, 0, False)
emb_max = E0 @ E0.T
for k in range(4):
    for fl in ([True] if k == 0 else [False, True]):
        Es = embed_rot_list(rgbs, k, fl)
        emb_max = np.maximum(emb_max, E0 @ Es.T)
emb_max = np.maximum(emb_max, emb_max.T)

# 3) Precompute SIFT keypoints + descriptors on CLAHE grayscale
sift = cv2.SIFT_create(nfeatures=600)
kps, descs = [], []
for g in grays_clahe:
    kp, des = sift.detectAndCompute(g, None)
    kps.append(kp)
    descs.append(des)

# Candidate pairs: same disease_label AND emb_max >= 0.80 (very generous recall)
iu, ju = np.triu_indices(N, k=1)
same_cls = df["disease_label"].values[iu] == df["disease_label"].values[ju]
cand_idx = np.where(same_cls & (emb_max[iu, ju] >= 0.80))[0]
print(f"Candidate same-class pairs (emb_max >= 0.80): {len(cand_idx)} (checking SIFT+RANSAC ...)")

# 4) Verify with SIFT Lowe ratio test + affine/homography RANSAC inliers
bf = cv2.BFMatcher(cv2.NORM_L2)
rows = []
for p in cand_idx:
    a, b = int(iu[p]), int(ju[p])
    da, db = descs[a], descs[b]
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        continue
    matches = bf.knnMatch(da, db, k=2)
    good = [m for m, n in matches if len((m, n)) == 2 and m.distance < 0.72 * n.distance]
    if len(good) < 8:
        continue
    pts_a = np.float32([kps[a][m.queryIdx].pt for m in good])
    pts_b = np.float32([kps[b][m.trainIdx].pt for m in good])
    # Partial 2D affine (handles arbitrary rotation + shift + uniform scale + flip check via homography)
    _, inl_mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 5.0)
    inliers = int(inl_mask.sum()) if inl_mask is not None else 0
    if inliers >= 10:
        rows.append({
            "kind": "CROSS" if df.loc[a, "split"] != df.loc[b, "split"] else "WITHIN",
            "split_a": df.loc[a, "split"], "split_b": df.loc[b, "split"],
            "cls": "LB" if "Blight" in df.loc[a, "disease_label"] else "H",
            "inliers": inliers, "good": len(good),
            "emb_max": round(float(emb_max[a, b]), 4),
            "id_a": df.loc[a, "image_id"][:26], "id_b": df.loc[b, "image_id"][:26],
            "_a": a, "_b": b,
        })

sift_df = pd.DataFrame(rows)
if len(sift_df):
    sift_df = sift_df.sort_values(["inliers", "emb_max"], ascending=False).reset_index(drop=True)
    n_c = (sift_df["kind"] == "CROSS").sum()
    n_w = (sift_df["kind"] == "WITHIN").sum()
    print(f"\n=== SIFT+RANSAC INLIERS >= 10: total={len(sift_df)} (CROSS={n_c}, WITHIN={n_w}) ===")
    for thr in [12, 15, 20, 30]:
        sub = sift_df[sift_df["inliers"] >= thr]
        print(f"  inliers >= {thr:2d}: total={len(sub):3d} (CROSS={(sub['kind']=='CROSS').sum():3d}, WITHIN={(sub['kind']=='WITHIN').sum():3d})")
    print("\nTop 25 SIFT+RANSAC pairs:")
    print(sift_df.drop(columns=["_a", "_b"]).head(25).to_string(index=False))

    # Save large, readable 2-column grid of top 20 pairs
    show = sift_df.head(20)
    fig, axes = plt.subplots(len(show), 2, figsize=(8, 2.8 * len(show)))
    if len(show) == 1:
        axes = np.expand_dims(axes, 0)
    for r, rr in show.iterrows():
        axes[r, 0].imshow(rgbs[int(rr["_a"])]); axes[r, 0].axis("off")
        axes[r, 0].set_title(f"{rr['kind']} | {rr['split_a']} | {rr['cls']} | {rr['id_a']}", fontsize=8)
        axes[r, 1].imshow(rgbs[int(rr["_b"])]); axes[r, 1].axis("off")
        axes[r, 1].set_title(f"{rr['split_b']} | inl={rr['inliers']} good={rr['good']} emb={rr['emb_max']:.3f} | {rr['id_b']}", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"/content/{VER}_sift_matches.png", dpi=110)
    plt.close(fig)
    sift_df.drop(columns=["_a", "_b"]).to_csv(f"/content/{VER}_sift_matches.csv", index=False)
    print(f"\nSaved -> /content/{VER}_sift_matches.png & .csv")
else:
    print("No pairs found with inliers >= 10.")


# # **`EXP-01-RESEARCH-AUDIT: DINOv2 (D4) + CLAHE-SIFT + RANSAC Leakage Audit (Read-Only)`**

# In[5]:

# @title EXP-01-RESEARCH-AUDIT-FAST: DINOv2 (Top-K) + CLAHE-SIFT + RANSAC (~1-2 min)
from pathlib import Path
import time, tarfile
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import transforms

t0 = time.time()

# ==================== 1. LOAD ACTIVE DATASET (READ-ONLY) ====================
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)

WS = next(
    p for p in sorted(Path("/content/drive/MyDrive").glob("*PLB*"))
    if (p / "pipeline_config.yaml").is_file()
)
cfg = yaml.safe_load((WS / "pipeline_config.yaml").read_text(encoding="utf-8"))
VER = cfg["active_image_version"]
LOCAL_DIR = Path(f"/content/datasets/{VER}")
if not (LOCAL_DIR / "dataset_index.csv").is_file():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(WS / "data_registry" / VER / "dataset.tar", "r") as tf:
        tf.extractall(LOCAL_DIR, filter="data")

df = pd.read_csv(LOCAL_DIR / "dataset_index.csv").reset_index(drop=True)
N = len(df)
print(f"=== EXP-01-RESEARCH-AUDIT-FAST | version={VER} | n={N} | read-only ===")

# ==================== 2. DINOV2 8x D4 EMBEDDINGS ====================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading DINOv2 ViT-S/14 on {device} ...")
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True).to(device).eval()
emb_name = "DINOv2-ViT-S/14"

tf_emb = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

rgbs, grays_clahe = [], []
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
for _, row in df.iterrows():
    rgb = np.asarray(Image.open(LOCAL_DIR / row["rgb_rel"]).convert("RGB"))
    rgbs.append(rgb)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grays_clahe.append(clahe.apply(g))

@torch.no_grad()
def embed_d4_view(imgs, rot_k=0, flip=False, bs=64):
    outs = []
    for s in range(0, len(imgs), bs):
        batch = []
        for x in imgs[s:s + bs]:
            v = np.rot90(x, rot_k)
            if flip:
                v = np.fliplr(v)
            batch.append(tf_emb(Image.fromarray(np.ascontiguousarray(v))))
        z = F.normalize(backbone(torch.stack(batch).to(device)).float(), dim=1).cpu().numpy()
        outs.append(z)
    return np.vstack(outs)

E0 = embed_d4_view(rgbs, 0, False)
emb_max = E0 @ E0.T
for k in range(4):
    for fl in ([True] if k == 0 else [False, True]):
        Es = embed_d4_view(rgbs, k, fl)
        emb_max = np.maximum(emb_max, E0 @ Es.T)
emb_max = np.maximum(emb_max, emb_max.T)
np.fill_diagonal(emb_max, -1.0)

# Print distribution so we know the real DINOv2 scale
iu_all, ju_all = np.triu_indices(N, k=1)
q = np.quantile(emb_max[iu_all, ju_all], [0.50, 0.90, 0.95, 0.99, 0.999, 1.0])
print(f"DINOv2 max-D4 cosine quantiles [50/90/95/99/99.9/100%]: {[round(float(x), 3) for x in q]}")

# ==================== 3. FAST CANDIDATE SHORTLIST (TOP-K + HIGH COSINE) ====================
TOP_K = 25
COS_FLOOR = 0.85
cand_set = set()
for i in range(N):
    nbrs = np.argpartition(emb_max[i], -TOP_K)[-TOP_K:]
    for j in nbrs:
        a, b = (i, int(j)) if i < j else (int(j), i)
        cand_set.add((a, b))

# Also include any pair above COS_FLOOR even if outside Top-K
hi_i, hi_j = np.where((emb_max >= COS_FLOOR) & (np.triu(np.ones((N, N), dtype=bool), k=1)))
for a, b in zip(hi_i, hi_j):
    cand_set.add((int(a), int(b)))

cand_pairs = sorted(cand_set)
print(f"Shortlisted pairs (Top-{TOP_K} union cos>={COS_FLOOR}): {len(cand_pairs)} / {len(iu_all)} ({time.time()-t0:.1f}s)")

# ==================== 4. CLAHE-SIFT + RANSAC WITH PROGRESS ====================
t1 = time.time()
sift = cv2.SIFT_create(nfeatures=500)
kps, descs = [], []
for g in grays_clahe:
    kp, des = sift.detectAndCompute(g, None)
    kps.append(kp)
    descs.append(des)
print(f"SIFT extraction done in {time.time()-t1:.1f}s. Matching {len(cand_pairs)} pairs ...")

bf = cv2.BFMatcher(cv2.NORM_L2)
rows = []
match_cache = {}
t2 = time.time()
for idx_p, (a, b) in enumerate(cand_pairs, 1):
    if idx_p % 2500 == 0 or idx_p == len(cand_pairs):
        print(f"  progress: {idx_p}/{len(cand_pairs)} ({time.time()-t2:.1f}s) | flagged={len(rows)}")
    da, db = descs[a], descs[b]
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        continue
    knn = bf.knnMatch(da, db, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        continue

    pts_a = np.float32([kps[a][m.queryIdx].pt for m in good])
    pts_b = np.float32([kps[b][m.trainIdx].pt for m in good])
    _, h_mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 5.0)
    h_inliers = int(h_mask.sum()) if h_mask is not None else 0

    if h_inliers >= 10:
        same_cls = (df.loc[a, "disease_label"] == df.loc[b, "disease_label"])
        kind = "CROSS" if df.loc[a, "split"] != df.loc[b, "split"] else "WITHIN"
        rows.append({
            "kind": kind,
            "same_cls": bool(same_cls),
            "split_a": df.loc[a, "split"], "split_b": df.loc[b, "split"],
            "cls_a": "LB" if "Blight" in df.loc[a, "disease_label"] else "H",
            "cls_b": "LB" if "Blight" in df.loc[b, "disease_label"] else "H",
            "inliers": h_inliers, "good": len(good),
            "inlier_ratio": round(h_inliers / max(len(good), 1), 3),
            "emb_max": round(float(emb_max[a, b]), 4),
            "id_a": df.loc[a, "image_id"][:28], "id_b": df.loc[b, "image_id"][:28],
            "_a": a, "_b": b,
        })
        if h_inliers >= 12:
            inl_matches = [m for m, flag in zip(good, h_mask.ravel().tolist()) if flag]
            match_cache[(a, b)] = inl_matches[:40]

# ==================== 5. SENSITIVITY TABLE & VISUAL GRID ====================
res = pd.DataFrame(rows)
csv_out = f"/content/{VER}_dinov2_sift_audit.csv"
png_out = f"/content/{VER}_dinov2_sift_top24.png"

if len(res):
    res = res.sort_values(["inliers", "emb_max"], ascending=False).reset_index(drop=True)
    res.drop(columns=["_a", "_b"]).to_csv(csv_out, index=False)

    print(f"\n=== SENSITIVITY TABLE ({emb_name} Top-{TOP_K} + CLAHE-SIFT + RANSAC) ===")
    print(f"{'inliers>=':>10s} | {'TOTAL':>6s} | {'CROSS':>6s} | {'WITHIN':>6s} | {'CROSS_CLS_FP':>12s}")
    print("-" * 52)
    for thr in [10, 12, 15, 20, 25, 30]:
        sub = res[res["inliers"] >= thr]
        print(f"{thr:>10d} | {len(sub):>6d} | {(sub['kind']=='CROSS').sum():>6d} | "
              f"{(sub['kind']=='WITHIN').sum():>6d} | {(~sub['same_cls']).sum():>12d}")

    print("\nTop 25 Verified Pairs (sorted by RANSAC inliers):")
    print(res.drop(columns=["_a", "_b"]).head(25).to_string(index=False))

    grid_df = pd.concat([
        res[res["kind"] == "CROSS"].sort_values(["inliers", "emb_max"], ascending=False),
        res[res["kind"] == "WITHIN"].sort_values(["inliers", "emb_max"], ascending=False),
    ]).head(24).reset_index(drop=True)

    fig, axes = plt.subplots(len(grid_df), 1, figsize=(11, 3.0 * len(grid_df)))
    if len(grid_df) == 1:
        axes = [axes]
    for r, rr in grid_df.iterrows():
        a, b = int(rr["_a"]), int(rr["_b"])
        vis = cv2.drawMatches(
            rgbs[a], kps[a], rgbs[b], kps[b], match_cache.get((a, b), []), None,
            matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        axes[r].imshow(vis)
        axes[r].set_title(
            f"{rr['kind']} | {rr['split_a']}({rr['cls_a']}) vs {rr['split_b']}({rr['cls_b']}) | "
            f"inliers={rr['inliers']}/{rr['good']} ({rr['inlier_ratio']:.2f}) | emb={rr['emb_max']:.3f} | "
            f"{rr['id_a']} <-> {rr['id_b']}",
            fontsize=8
        )
        axes[r].axis("off")

    plt.tight_layout()
    plt.savefig(png_out, dpi=110)
    plt.close(fig)
    print(f"\nSaved CSV -> {csv_out}\nSaved Grid -> {png_out} | total_time={time.time()-t0:.1f}s")
else:
    print(f"No pairs found with RANSAC inliers >= 10. | total_time={time.time()-t0:.1f}s")


# BUILD-IMAGES-V4: Merge Verified DINOv2+SIFT+RANSAC Duplicates (from Audit CSV)
# # **`from pathlib import Path`**

# In[9]:

# @title BUILD-IMAGES-V4-CLEAN: Resolve 3 Ambiguous SIFT Edges & Seal images_v4
from pathlib import Path
import hashlib, json, shutil, tarfile
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

# ==================== 1. TOGGLES & PATHS ====================
WRITE_BUNDLE = True   # <-- আগে False রেখে ৩টি এজ রিজলভ দেখো, তারপর True করে সিল করো
INLIER_THR = 15
SEED = 42

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)

WS = next(
    p for p in sorted(Path("/content/drive/MyDrive").glob("*PLB*"))
    if (p / "pipeline_config.yaml").is_file()
)
V3_DIR = WS / "data_registry/images_v3"
V4_DIR = WS / "data_registry/images_v4"
AUDIT_CSV = Path("/content/images_v3_dinov2_sift_audit.csv")
LOCAL_V3 = Path("/content/datasets/images_v3")

if not (LOCAL_V3 / "dataset_index.csv").is_file():
    LOCAL_V3.mkdir(parents=True, exist_ok=True)
    with tarfile.open(V3_DIR / "dataset.tar", "r") as tf:
        tf.extractall(LOCAL_V3, filter="data")

df_v3 = pd.read_csv(LOCAL_V3 / "dataset_index.csv").reset_index(drop=True)
am_v3 = pd.read_csv(V3_DIR / "dedup_audit_map.csv")
audit = pd.read_csv(AUDIT_CSV)
edges = audit[(audit["inliers"] >= INLIER_THR) & (audit["same_cls"] == True)].copy()

# ==================== 2. PREFIX MAP & UNION-FIND ====================
prefix_to_idx = {}
for i, img_id in enumerate(df_v3["image_id"].astype(str)):
    prefix_to_idx.setdefault(img_id[:28], []).append(i)

parent = list(range(len(df_v3)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(x, y):
    rx, ry = find(x), find(y)
    if rx != ry:
        parent[ry] = rx

# Helper: fast CLAHE-SIFT+RANSAC inlier count for resolving ambiguous prefix hits
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
sift = cv2.SIFT_create(nfeatures=500)
bf = cv2.BFMatcher(cv2.NORM_L2)

def sift_inliers(idx_a, idx_b):
    ga = clahe.apply(cv2.imread(str(LOCAL_V3 / df_v3.loc[idx_a, "rgb_rel"]), cv2.IMREAD_GRAYSCALE))
    gb = clahe.apply(cv2.imread(str(LOCAL_V3 / df_v3.loc[idx_b, "rgb_rel"]), cv2.IMREAD_GRAYSCALE))
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    knn = bf.knnMatch(da, db, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    pts_a = np.float32([ka[m.queryIdx].pt for m in good])
    pts_b = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0

resolved_edges = []
exact_edge_pairs = []
for _, r in edges.iterrows():
    pa, pb = str(r["id_a"]), str(r["id_b"])
    ia, ib = prefix_to_idx.get(pa, []), prefix_to_idx.get(pb, [])
    if len(ia) == 1 and len(ib) == 1:
        a, b = ia[0], ib[0]
        if df_v3.loc[a, "disease_label"] == df_v3.loc[b, "disease_label"]:
            union(a, b)
            exact_edge_pairs.append((a, b))
    elif len(ia) >= 1 and len(ib) >= 1:
        best_inl, best_pair = -1, None
        for a in ia:
            for b in ib:
                if a == b or df_v3.loc[a, "disease_label"] != df_v3.loc[b, "disease_label"]:
                    continue
                inl = sift_inliers(a, b)
                if inl > best_inl:
                    best_inl, best_pair = inl, (a, b)
        if best_pair is not None and best_inl >= INLIER_THR:
            a, b = best_pair
            union(a, b)
            exact_edge_pairs.append((a, b))
            resolved_edges.append((best_inl, int(r["inliers"]), df_v3.loc[a, "image_id"], df_v3.loc[b, "image_id"]))
        else:
            print(f"[WARN] Could not resolve {pa} <-> {pb} (best_inl={best_inl})")

df_v3["cluster_v4"] = [find(i) for i in range(len(df_v3))]
print(f"Resolved {len(resolved_edges)}/3 ambiguous edges directly via CLAHE-SIFT+RANSAC:")
for inl_now, inl_csv, id_a, id_b in resolved_edges:
    print(f"  inl={inl_now} (csv={inl_csv}) | {id_a} <-> {id_b}")
print(f"Total merged same-class edges: {len(exact_edge_pairs)} -> {df_v3['cluster_v4'].nunique()} unique clusters (down from {len(df_v3)})")

# ==================== 3. CANONICAL SELECTION (WITH severity_class FROM audit_map) ====================
q_cols = ["image_id", "severity_class", "black_pad_pct", "spillover_ratio", "sat_white_pct", "green_excess", "s_gt"]
q_df = am_v3[[c for c in q_cols if c in am_v3.columns]].drop_duplicates("image_id")
merged = df_v3.merge(q_df, on="image_id", how="left", suffixes=("", "_am"))
assert "severity_class" in merged.columns and merged["severity_class"].notna().all(), "Missing severity_class!"

def pick_canonical(grp):
    g = grp.copy()
    g["is_padded"] = (g["black_pad_pct"].fillna(0) > 0.5).astype(int)
    g["sp"] = g["spillover_ratio"].fillna(0)
    med_s = g["s_gt"].median() if "s_gt" in g.columns and g["s_gt"].notna().any() else 0.0
    g["s_dist"] = (g["s_gt"].fillna(med_s) - med_s).abs()
    g["is_overexp"] = (g["sat_white_pct"].fillna(0) > 5.0).astype(int)
    g["bad_gex"] = ((g["disease_label"] == "Potato Healthy") & (g["green_excess"].fillna(10) < 5.0)).astype(int)
    g = g.sort_values(["is_padded", "sp", "s_dist", "is_overexp", "bad_gex", "image_id"])
    return g.index[0]

kept_idx = [pick_canonical(grp) for _, grp in merged.groupby("cluster_v4", sort=True)]
canon = merged.loc[kept_idx].sort_values("image_id").reset_index(drop=True)

# ==================== 4. STRATIFIED 70/15/15 SPLIT (seed=42) ====================
sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
train_idx, tmp_idx = next(sss1.split(canon, canon["severity_class"]))
tmp_df = canon.iloc[tmp_idx].reset_index(drop=True)
sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
valid_rel, test_rel = next(sss2.split(tmp_df, tmp_df["severity_class"]))

canon["split"] = ""
canon.loc[train_idx, "split"] = "train"
canon.loc[tmp_idx[valid_rel], "split"] = "valid"
canon.loc[tmp_idx[test_rel], "split"] = "test"
assert (canon["split"] != "").all()

print(f"\n=== FINAL images_v4 CANONICAL SPLIT (seed={SEED}, inliers>={INLIER_THR}) ===")
print(pd.crosstab(canon["disease_label"], canon["split"], margins=True))
print()
print(pd.crosstab(canon["severity_class"], canon["split"], margins=True))

canon_ids = set(canon["image_id"].astype(str))
rem_edges = sum(
    1 for a, b in exact_edge_pairs
    if df_v3.loc[a, "image_id"] in canon_ids and df_v3.loc[b, "image_id"] in canon_ids
)
assert rem_edges == 0, f"Leakage gate FAILED: {rem_edges} remaining edges!"
print(f"\nLeakage gate PASSED: remaining_sift_edges={rem_edges} | unique_clusters={len(canon)}")

# ==================== 5. SEAL BUNDLE & UPDATE CONFIG ====================
if not WRITE_BUNDLE:
    print("\n[DRY RUN ONLY] Nothing written to Drive. Set WRITE_BUNDLE = True to seal images_v4.")
else:
    stage = Path("/content/stage_images_v4")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    rel_cols = [c for c in canon.columns if c.endswith("_rel")]
    for _, row in canon.iterrows():
        for rc in rel_cols:
            src = LOCAL_V3 / str(row[rc])
            dst = stage / str(row[rc])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    idx_cols = [c for c in df_v3.columns if c != "cluster_v4"]
    canon[idx_cols].to_csv(stage / "dataset_index.csv", index=False)

    V4_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = V4_DIR / "dataset.tar"
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(stage).as_posix())

    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    audit_map = merged[["image_id", "disease_label", "severity_class", "s_gt", "cluster_v4",
                        "black_pad_pct", "spillover_ratio", "sat_white_pct", "green_excess"]].copy()
    audit_map["kept_canonical"] = audit_map["image_id"].isin(canon_ids)
    audit_map["new_split_v4"] = audit_map["image_id"].map(dict(zip(canon["image_id"], canon["split"]))).fillna("")
    audit_map.to_csv(V4_DIR / "dedup_audit_map.csv", index=False)

    bm = {
        "image_version": "images_v4",
        "parent_version": "images_v3",
        "dedup_rule": f"v3_hybrid_d4_tex_iou OR (DINOv2_ViTS14_Top25 + CLAHE_SIFT + Homography_RANSAC_inliers>={INLIER_THR})",
        "n_source_v3": int(len(df_v3)),
        "n_canonical": int(len(canon)),
        "n_sift_edges_merged": int(len(exact_edge_pairs)),
        "n_ambiguous_edges_resolved": int(len(resolved_edges)),
        "split_counts": canon["split"].value_counts().to_dict(),
        "class_counts": canon["disease_label"].value_counts().to_dict(),
        "severity_counts": canon["severity_class"].value_counts().to_dict(),
        "dataset_tar_bytes": int(tar_path.stat().st_size),
        "dataset_tar_sha256": sha,
    }
    (V4_DIR / "bundle_manifest.json").write_text(json.dumps(bm, indent=2), encoding="utf-8")

    cfg_path = WS / "pipeline_config.yaml"
    txt = cfg_path.read_text(encoding="utf-8")
    new_txt = "\n".join(
        "active_image_version: images_v4" if line.strip().startswith("active_image_version:") else line
        for line in txt.splitlines()
    ) + "\n"
    cfg_path.write_text(new_txt, encoding="utf-8")
    print(f"\n[SEALED] {tar_path} ({tar_path.stat().st_size/1e6:.2f} MB | sha256={sha[:16]}...)")
    print("active_image_version -> images_v4")
