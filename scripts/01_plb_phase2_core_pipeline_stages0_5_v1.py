# -*- coding: utf-8 -*-
"""01_plb_phase2_core_pipeline_stages0_5_v1.ipynb

Automatically generated from the Google Colab notebook.

Original file is located at
    https://colab.research.google.com/drive/1-KgNmnKMFQa4pZpJ3rxTVsB2XUKqiFMx?authuser=1

Google account: abm.yahiya.67@gmail.com
"""

"""
# **`Stage 0 — Single-Cell Master Setup & Sensor Freeze Script`**
"""

# ==============================================================================
# STAGE 0: MASTER PIPELINE SETUP, SENSOR FREEZE & WORKSPACE INVENTORY (SINGLE CELL)
# ==============================================================================
import os
import json
import yaml
import shutil
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

# 1) Mount Google Drive safely
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
except Exception:
    pass

# 2) Core paths (Single Source of Truth)
WORKSPACE_ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
EXP3_BASE      = WORKSPACE_ROOT / "clean_outputs" / "agroclim_clean"
EXP3_PRED_SRC  = EXP3_BASE / "exp3_run_v3_direct_prob_and_resilience" / "exp3b_predictions_all.parquet"
EXP3_FEAT_SRC  = EXP3_BASE / "agroclim_exp3_features_v2.parquet"
EXP3_PUB_SRC   = EXP3_BASE / "exp3_publication_package"

FROZEN_SENSOR_DIR = WORKSPACE_ROOT / "frozen_sensor"
DATA_REGISTRY_DIR = WORKSPACE_ROOT / "data_registry"
RUNS_DIR          = WORKSPACE_ROOT / "runs"

ACTIVE_IMAGE_VERSION = "images_v1"
LOCKED_SPLIT_SHA256  = "e846c3b44c1089a6b43fa31156cf72244eb19249eaed176bdbe828338a968cac"

# Create contract-driven directory structure (non-destructive)
for d in [
    FROZEN_SENSOR_DIR,
    DATA_REGISTRY_DIR / ACTIVE_IMAGE_VERSION,
    RUNS_DIR / ACTIVE_IMAGE_VERSION / "01_manifest",
    RUNS_DIR / ACTIVE_IMAGE_VERSION / "02_visual_models",
    RUNS_DIR / ACTIVE_IMAGE_VERSION / "03_calibration",
    RUNS_DIR / ACTIVE_IMAGE_VERSION / "04_fusion_exp4",
    RUNS_DIR / ACTIVE_IMAGE_VERSION / "05_publication_package",
]:
    d.mkdir(parents=True, exist_ok=True)

def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

print("=" * 80)
print("STAGE 0: CONTRACT-DRIVEN PIPELINE SETUP & SENSOR FREEZE")
print("=" * 80)

# 3) Write Master Pipeline Plan & Central Config (swap-ready for images_v2+)
pipeline_plan_md = f"""# PLB Phase 2 — Contract-Driven Serial Pipeline Plan
Locked on: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

## Architecture Principle
- `frozen_sensor/` is READ-ONLY once Stage 0 (+ optional OOD check) completes.
- Raw images/masks live strictly under `data_registry/<image_version>/` and are NEVER overwritten.
- Every downstream run writes strictly to `runs/<image_version>/`.
- Upgrading masks/images requires ONLY adding `data_registry/images_v2/` and switching `active_image_version` in `pipeline_config.yaml`.

## Strict Serial Order
- **Stage 0 (Sensor Freeze):** Lock Exp 3B/3D/3E predictions, train-only monthly prior `P_clim(R)`, OOD sensor decision, `sensor_metadata.json`, and `fusion_config.yaml`.
- **Stage 1 (Image Audit & Manifest):** Build `01_manifest/image_manifest.csv` at original resolution (`S_GT`, `C0-C4+`, `near_boundary`, `spillover_px`, duplicate audit, `dataset_sha256`).
- **Stage 2 (Visual Training):** Val-only tuning, V1 vs V2 CORAL comparison, 3-seed winner training -> `02_visual_models/`.
- **Stage 3 (Visual Calibration — Exp 2):** Fit shared scalar temperature `T` on Val only; single locked Test evaluation -> `03_calibration/visual_probs_calibrated.parquet`.
- **Stage 4 (Decoupled Fusion & Progression — Exp 4):** Consumes ONLY `frozen_sensor/` + `03_calibration/visual_probs_calibrated.parquet` -> `04_fusion_exp4/`.
- **Stage 5 (Auto Publication Builder):** Metrics, paired bootstrap CIs, confusion matrices, and version-to-version diff (`images_v1` vs `images_v2`) -> `05_publication_package/`.
"""
(WORKSPACE_ROOT / "PIPELINE_PLAN.md").write_text(pipeline_plan_md, encoding="utf-8")

pipeline_config = {
    "project": "PLB_Phase2_Multimodal_Framework",
    "workspace_root": str(WORKSPACE_ROOT),
    "active_image_version": ACTIVE_IMAGE_VERSION,
    "paths": {
        "frozen_sensor_dir": str(FROZEN_SENSOR_DIR),
        "data_registry_root": str(DATA_REGISTRY_DIR),
        "runs_root": str(RUNS_DIR),
        "exp3_source_dir": str(EXP3_BASE),
    },
    "image_contract": {
        "severity_scale": "C0_to_C4plus",
        "severity_bins_pct": {
            "C0": [0.0, 0.0],
            "C1": [0.0, 10.0],
            "C2": [10.0, 20.0],
            "C3": [20.0, 30.0],
            "C4plus": [30.0, 100.0],
        },
        "near_boundary_margin_pct": 3.0,
        "mask_binarization_threshold": 127,
        "cvat_overlap_policy": "manual_wins",
    },
    "sensor_contract": {
        "locked_split_sha256": LOCKED_SPLIT_SHA256,
        "simcast_ms_cutoffs": {"Low_max": 4, "Mod_min": 5, "Mod_max": 14, "High_min": 15},
        "edge_imputation": "Causal_LOCF_3h (temp_c & rh_pct only; rain_mm untouched)",
        "safety_cost_lambda_high_miss": 2.0,
        "prior_gating_rule": "rh_nan >= 0.85 | all_nan >= 0.60",
    },
}
with open(WORKSPACE_ROOT / "pipeline_config.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(pipeline_config, f, sort_keys=False, allow_unicode=True)

# 4) Verify & Freeze Exp 3 Predictions
print("\n[1/4] Verifying & Freezing Exp 3 Sensor Artifacts...")
assert EXP3_PRED_SRC.exists(), f"Missing predictions file: {EXP3_PRED_SRC}"

pred_dst = FROZEN_SENSOR_DIR / "sensor_risk_predictions.parquet"
shutil.copy2(EXP3_PRED_SRC, pred_dst)
df_pred = pd.read_parquet(pred_dst)

print(f"  - Copied predictions -> {pred_dst.name} | shape={df_pred.shape}")
print(f"  - Columns ({len(df_pred.columns)}): {df_pred.columns.tolist()}")

# Detect split/track columns & summarize distribution
for col in df_pred.columns:
    if any(k in col.lower() for k in ["track", "split", "fold", "set"]):
        vc = df_pred[col].value_counts(dropna=False).to_dict()
        if len(vc) <= 12:
            print(f"  - {col} distribution: {vc}")

# 5) Compute Leak-Free Train-Only Monthly Prior P_clim(R)
print("\n[2/4] Building Leak-Free Train-Only Climatological Prior P_clim(R)...")
prior_status = "UNBUILT"
prior_df = None

# Prefer features file if it has Train rows, otherwise inspect pred file
candidate_sources = []
if EXP3_FEAT_SRC.exists():
    candidate_sources.append(("features_v2", EXP3_FEAT_SRC))
candidate_sources.append(("predictions_all", pred_dst))

def find_col(cols, exact_candidates, substr_candidates):
    lower_map = {c.lower(): c for c in cols}
    for e in exact_candidates:
        if e.lower() in lower_map:
            return lower_map[e.lower()]
    for c in cols:
        cl = c.lower()
        if any(s in cl for s in substr_candidates):
            return c
    return None

for src_name, src_path in candidate_sources:
    tmp = pd.read_parquet(src_path)
    cols = tmp.columns.tolist()
    print(f"  - Inspecting {src_name} ({src_path.name}): shape={tmp.shape}")

    split_col = find_col(cols, ["split", "track", "dataset_split", "eval_track"], ["split", "track"])
    y_col     = find_col(cols, ["y_class", "risk_class", "y_true", "target_class", "label"], ["y_class", "risk_class", "y_true"])
    bu_col    = find_col(cols, ["bu_144", "simcast_bu", "bu_6d", "target_bu", "y_bu"], ["bu_144", "simcast_bu", "bu_6d", "y_bu"])
    month_col = find_col(cols, ["month", "end_month", "win_month"], ["month"])
    date_col  = find_col(cols, ["end_time", "window_end", "date", "timestamp", "datetime", "end_date"], ["date", "time"])

    if split_col is not None:
        vals = tmp[split_col].astype(str).str.lower()
        train_mask = vals.isin(["train", "tr", "training"])
        if train_mask.sum() > 0:
            tr = tmp.loc[train_mask].copy()
            # Resolve class 0/1/2
            if y_col is not None:
                y_vals = tr[y_col].astype(int)
            elif bu_col is not None:
                y_vals = pd.cut(tr[bu_col], bins=[-1, 4, 14, 1e9], labels=[0, 1, 2]).astype(int)
            else:
                print(f"    ! Found Train rows in {src_name}, but no class/BU column detected.")
                continue

            # Resolve month
            if month_col is not None:
                months = tr[month_col].astype(int)
            elif date_col is not None:
                months = pd.to_datetime(tr[date_col]).dt.month.astype(int)
            else:
                print(f"    ! Found Train rows in {src_name}, but no month/date column detected.")
                continue

            tr["_month"] = months
            tr["_y"] = y_vals

            rows = []
            # Global train prior (month = 0)
            g_counts = tr["_y"].value_counts().reindex([0, 1, 2], fill_value=0)
            g_probs = (g_counts + 1.0) / (g_counts.sum() + 3.0)  # Laplace-smoothed
            rows.append({
                "month": 0, "scope": "global_train", "n_windows": int(g_counts.sum()),
                "p_low": float(g_probs[0]), "p_mod": float(g_probs[1]), "p_high": float(g_probs[2]),
            })
            # Monthly train priors
            for m, grp in tr.groupby("_month"):
                mc = grp["_y"].value_counts().reindex([0, 1, 2], fill_value=0)
                mp = (mc + 1.0) / (mc.sum() + 3.0)
                rows.append({
                    "month": int(m), "scope": "monthly_train", "n_windows": int(mc.sum()),
                    "p_low": float(mp[0]), "p_mod": float(mp[1]), "p_high": float(mp[2]),
                })
            prior_df = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
            prior_path = FROZEN_SENSOR_DIR / "p_clim_monthly_prior.parquet"
            prior_df.to_parquet(prior_path, index=False)
            prior_status = f"BUILT_FROM_{src_name.upper()} (n_train={len(tr)})"
            print(f"  - Saved leak-free train prior -> {prior_path.name} ({prior_status})")
            print(prior_df.to_string(index=False))
            break
        else:
            print(f"    (No 'train' rows under {split_col} in {src_name}; unique={tmp[split_col].unique()[:10]})")

if prior_df is None:
    print("  ! WARNING: Could not auto-locate Train split rows for P_clim(R). Paste column list above so we lock it cleanly.")

# 6) Write Frozen Sensor Metadata, Fusion Config, and Freeze Manifest
print("\n[3/4] Writing sensor_metadata.json, fusion_config.yaml, and FREEZE_MANIFEST.json...")
sensor_metadata = {
    "frozen_utc": datetime.now(timezone.utc).isoformat(),
    "dataset_primary": "INRAE AgroClim (40 stations, 53,858 windows, 144h SimCast MS)",
    "locked_split_sha256": LOCKED_SPLIT_SHA256,
    "tracks": ["Temporal", "Pure_Spatial", "Spatio_Temporal"],
    "feature_set": {
        "file": str(EXP3_FEAT_SRC),
        "n_features": 78,
        "lwd_free_physics_verified": True,
        "hourly_parity_verified": "78/78 against agroclim_clean_elig47_v2.parquet",
    },
    "production_models_exp3b": {
        "clean_ensemble_weights_5fold_valid": {"Tweedie": 0.259, "DirectOrd": 0.533, "DirectMC": 0.208},
        "resilient_model_files": "lgbm_directord_resil_ge1/ge2_s{42,102,202}.txt",
        "smart_monthly_prior_gating": "rh_nan>=0.85 | all_nan>=0.60",
        "locked_safety_cost_lambda_high_miss": 2.0,
    },
    "edge_imputation_exp3d": {
        "optimal_policy": "Causal_LOCF_3h",
        "applied_channels": ["temp_c", "rh_pct"],
        "untouched_channels": ["rain_mm"],
        "recovery_benchmark_30pct_drop": {"ST_RPS": "0.266->0.137", "SafeLam2_SevMiss": "51.3%->4.43%"},
    },
    "publication_package_exp3e": str(EXP3_PUB_SRC),
    "p_clim_prior_status": prior_status,
    "ood_external_sensor_status": "PENDING_DECISION_FROM_INVENTORY",
    "license_and_provenance_notes": "TODO: Verify AgroClim Etalab/CC license citation & LWD sensor model note before submission.",
}
with open(FROZEN_SENSOR_DIR / "sensor_metadata.json", "w", encoding="utf-8") as f:
    json.dump(sensor_metadata, f, indent=2)

fusion_config = {
    "status": "PRE_REGISTERED_LOCKED_STRUCTURE",
    "window_hours": 144,
    "risk_strata_simcast_ms": {
        "R0_Low": {"bu_max": 4},
        "R1_Mod": {"bu_min": 5, "bu_max": 14},
        "R2_High": {"bu_min": 15},
    },
    "coupling_strength_controls_alpha": [0.0, 0.5, 1.0],
    "pre_registered_pairing_matrix_P_R_given_S": {
        "Healthy_S0":       {"R0_Low": 0.50, "R1_Mod": 0.35, "R2_High": 0.15},
        "Mild_0_to_13_5":   {"R0_Low": 0.15, "R1_Mod": 0.45, "R2_High": 0.40},
        "Severe_gt_13_5":   {"R0_Low": 0.05, "R1_Mod": 0.25, "R2_High": 0.70},
    },
    "evaluation_slices": ["overall", "concordant", "discordant"],
    "progression_literature_params": {
        "status": "PENDING_EXACT_VALUE_LOCK",
        "sources_to_lock": ["BLIGHTSIM", "LATEBLIGHT/LB2004", "Mizubuti & Fry (1998)"],
        "monotonicity_enforced": True,
    },
}
with open(FROZEN_SENSOR_DIR / "fusion_config.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(fusion_config, f, sort_keys=False)

freeze_manifest = {}
for p in sorted(FROZEN_SENSOR_DIR.glob("*")):
    if p.is_file() and p.name != "FREEZE_MANIFEST.json":
        freeze_manifest[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
with open(FROZEN_SENSOR_DIR / "FREEZE_MANIFEST.json", "w", encoding="utf-8") as f:
    json.dump(freeze_manifest, f, indent=2)

print("  - Frozen files & SHA-256 hashes:")
for k, v in freeze_manifest.items():
    print(f"    * {k:36s} | {v['bytes']/1e6:7.2f} MB | {v['sha256'][:16]}...")

# 7) Full Workspace Inventory Scan (Pending OOD Sensors + Raw Image/CVAT Files)
print("\n[4/4] Scanning Workspace for (A) External/OOD Sensor Files & (B) Raw Image/CVAT Files...")
sensor_hits, image_hits = [], []
skip_dirs = {"__pycache__", ".ipynb_checkpoints", "images", "masks", "lesion_masks", "leaf_masks"}

for root, dirs, files in os.walk(WORKSPACE_ROOT):
    rel_depth = len(Path(root).relative_to(WORKSPACE_ROOT).parts)
    dirs[:] = [d for d in dirs if d not in skip_dirs and rel_depth < 4]
    for fn in files:
        fl = fn.lower()
        fp = Path(root) / fn
        rel = str(fp.relative_to(WORKSPACE_ROOT))
        if any(k in fl for k in ["agri", "pilot", "polit", "meteo", "era5", "bangla", "traj", "haly", "agroclim_stations"]):
            if fp.suffix.lower() in {".csv", ".gz", ".parquet", ".zip", ".json"}:
                sensor_hits.append((rel, fp.stat().st_size / 1e6))
        if any(k in fl for k in ["dedup", "cvat", "train_400", "train_rest", "val_set", "test_set", "potato", "manifest", "leaf_seg"]):
            if fp.suffix.lower() in {".zip", ".xml", ".csv", ".parquet"}:
                image_hits.append((rel, fp.stat().st_size / 1e6))

print("\n  (A) External / OOD / Trajectory Sensor Candidates Found:")
if sensor_hits:
    for rel, mb in sorted(sensor_hits):
        print(f"      - {rel} ({mb:.2f} MB)")
else:
    print("      - None found in workspace.")

print("\n  (B) Raw Image / CVAT / Manifest Candidates Found:")
if image_hits:
    for rel, mb in sorted(image_hits):
        print(f"      - {rel} ({mb:.2f} MB)")
else:
    print("      - None found in workspace.")

print("\n[STAGE 0 CHECK COMPLETE]")

"""
# **`Stage 0B (Fixed) — Exact Schema Sensor Seal & Image Source Peek`**
"""

# ==============================================================================
# STAGE 0B (FINAL): AIRTIGHT SENSOR SEAL & READ-ONLY IMAGE SOURCE PEEK
# ==============================================================================
import os
import json
import zipfile
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

WORKSPACE_ROOT    = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
EXP3_BASE         = WORKSPACE_ROOT / "clean_outputs" / "agroclim_clean"
EXP3_FEAT_SRC     = EXP3_BASE / "agroclim_exp3_features_v2.parquet"
EXP3_PUB_SRC      = EXP3_BASE / "exp3_publication_package"
FROZEN_SENSOR_DIR = WORKSPACE_ROOT / "frozen_sensor"
PRED_FROZEN       = FROZEN_SENSOR_DIR / "sensor_risk_predictions.parquet"

def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def year_to_era(y: pd.Series) -> pd.Series:
    return np.where(y <= 2019, "hist", np.where(y <= 2022, "val_era", "fut_era"))

print("=" * 80)
print("STAGE 0B (FINAL): ZERO-LEAKAGE SENSOR SEAL & AUDIT")
print("=" * 80)

# ------------------------------------------------------------------------------
# 1) Airtight 4-Way Row Alignment & Locked Split Check
# ------------------------------------------------------------------------------
df_pred = pd.read_parquet(PRED_FROZEN)
df_feat = pd.read_parquet(EXP3_FEAT_SRC)

start_yr = pd.to_datetime(df_feat["start_ts"]).dt.year
end_yr   = pd.to_datetime(df_feat["end_ts"]).dt.year
same_era = (year_to_era(start_yr) == year_to_era(end_yr))
df_feat_clean = df_feat.loc[same_era].reset_index(drop=True)

assert len(df_feat_clean) == len(df_pred), f"Row mismatch: {len(df_feat_clean)} vs {len(df_pred)}"

st_match  = (df_feat_clean["station_id"].astype(str).values == df_pred["station_id"].astype(str).values).all()
bu_match  = np.allclose(df_feat_clean["bu_144_ms"].to_numpy(dtype=float), df_pred["y_bu"].to_numpy(dtype=float), equal_nan=True)
yr_match  = (pd.to_datetime(df_feat_clean["end_ts"]).dt.year.values == df_pred["_end_year"].values).all()
apr_match = (df_feat_clean["is_apr_sep"].astype(bool).values == df_pred["_is_apr_sep"].astype(bool).values).all()

print(f"\n[1/5] 4-Way Exact Row Alignment (n={len(df_pred)}):")
print(f"  - station_id={st_match}, y_bu={bu_match}, end_year={yr_match}, is_apr_sep={apr_match}")
assert st_match and bu_match and yr_match and apr_match, "4-way alignment failed!"

# Diagnose which features_v2 spatial_split column matches locked df_pred['spatial_split']
for cand in ["spatial_split_v2", "spatial_split_v3"]:
    if cand in df_feat_clean.columns:
        eq = (df_feat_clean[cand].astype(str).values == df_pred["spatial_split"].astype(str).values).mean()
        print(f"  - Match rate vs locked pred spatial_split -> {cand}: {eq*100:.2f}%")

# Print locked station counts per split (Single Source of Truth = df_pred['spatial_split'])
st_split_counts = df_pred.groupby("spatial_split")["station_id"].nunique().to_dict()
print(f"  - Locked Exp 3B station counts ({df_pred['station_id'].nunique()} total): {st_split_counts}")

# Attach verified timestamps & month onto df_pred
df_fus = df_pred.copy()
df_fus["start_ts"] = pd.to_datetime(df_feat_clean["start_ts"])
df_fus["end_ts"]   = pd.to_datetime(df_feat_clean["end_ts"])
df_fus["month"]    = df_feat_clean["month"].astype(np.int8)

# Build STRICT Zero-Leakage Train_Core Prior (spatial_split == 'train' & time_era == 'hist')
tr_core = df_fus[(df_fus["spatial_split"] == "train") & (df_fus["time_era"] == "hist")].copy()
prior_rows = []

gc = tr_core["y_cls"].value_counts().reindex([0, 1, 2], fill_value=0)
gp = gc / gc.sum()
prior_rows.append({"month": 0, "scope": "train_core_all_year", "n_windows": int(gc.sum()),
                   "p_low": float(gp[0]), "p_mod": float(gp[1]), "p_high": float(gp[2])})

gs = tr_core[tr_core["_is_apr_sep"].astype(bool)]
gsc = gs["y_cls"].value_counts().reindex([0, 1, 2], fill_value=0)
gsp = gsc / gsc.sum()
prior_rows.append({"month": -1, "scope": "train_core_apr_sep", "n_windows": int(gsc.sum()),
                   "p_low": float(gsp[0]), "p_mod": float(gsp[1]), "p_high": float(gsp[2])})

for m, grp in tr_core.groupby("month"):
    mc = grp["y_cls"].value_counts().reindex([0, 1, 2], fill_value=0)
    mp = (mc + 1.0) / (mc.sum() + 3.0)
    prior_rows.append({"month": int(m), "scope": "monthly_train_core_laplace", "n_windows": int(mc.sum()),
                       "p_low": float(mp[0]), "p_mod": float(mp[1]), "p_high": float(mp[2])})

prior_clean = pd.DataFrame(prior_rows).sort_values("month").reset_index(drop=True)
prior_clean.to_parquet(FROZEN_SENSOR_DIR / "p_clim_monthly_prior.parquet", index=False)

print(f"\n[VERIFIED] Zero-Leakage Train_Core P_clim(R) (n_all={len(tr_core)}, n_apr_sep={len(gs)}):")
print(f"  - Apr-Sep [Low, Mod, High] = [{gsp[0]:.4f}, {gsp[1]:.4f}, {gsp[2]:.4f}]")
print(prior_clean.to_string(index=False))

# ------------------------------------------------------------------------------
# 2) Tag All 9 Exp 3 Partitions & Save sensor_fusion_ready.parquet
# ------------------------------------------------------------------------------
print("\n[2/5] Exporting sensor_fusion_ready.parquet...")
partition_map = {
    ("train", "hist"):    "Train_Core",
    ("train", "val_era"): "Valid_Temporal",
    ("valid", "hist"):    "Valid_Pure_Spatial",
    ("valid", "val_era"): "Valid_Spatio_Temporal",
    ("train", "fut_era"): "Test_Temporal",
    ("test",  "hist"):    "Test_Pure_Spatial",
    ("test",  "fut_era"): "Test_Spatio_Temporal",
    ("test",  "val_era"): "Unused_Test_ValEra",
    ("valid", "fut_era"): "Unused_Valid_FutEra",
}
df_fus["eval_track"] = [
    partition_map[(s, e)] for s, e in zip(df_fus["spatial_split"], df_fus["time_era"])
]

for prefix in ["ens", "ord", "resil"]:
    P = df_fus[[f"{prefix}_p_low", f"{prefix}_p_mod", f"{prefix}_p_high"]].to_numpy(dtype=np.float64)
    P = np.clip(P, 0.0, 1.0)
    P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
    df_fus[f"{prefix}_pred_argmax"] = np.argmax(P, axis=1).astype(np.int8)
    df_fus[f"{prefix}_expected_risk_ord"] = (P[:, 1] + 2.0 * P[:, 2]).astype(np.float32)

track_summary = df_fus.groupby("eval_track").agg(
    n_all=("y_cls", "size"),
    n_apr_sep=("_is_apr_sep", lambda s: int(s.sum())),
    n_stations=("station_id", "nunique"),
    high_pct_apr_sep=("y_cls", lambda s: 100.0 * float((s[df_fus.loc[s.index, "_is_apr_sep"].astype(bool)] == 2).mean())),
)
print(track_summary.to_string())

fus_path = FROZEN_SENSOR_DIR / "sensor_fusion_ready.parquet"
df_fus.to_parquet(fus_path, index=False)
print(f"Saved -> {fus_path.name} | shape={df_fus.shape}")

# ------------------------------------------------------------------------------
# 3) Audit Exp 3 Publication Package, agroclim_stations.csv & trajectories.csv.gz
# ------------------------------------------------------------------------------
print("\n[3/5] Auditing Exp 3 Publication Package & Auxiliary Sensor Files...")
pub_files = sorted([p.name for p in EXP3_PUB_SRC.glob("*")]) if EXP3_PUB_SRC.exists() else []
print(f"  - exp3_publication_package ({len(pub_files)} files): {pub_files}")

st_files = list(WORKSPACE_ROOT.rglob("agroclim_stations.csv"))
if st_files:
    df_st = pd.read_csv(st_files[0])
    print(f"  - {st_files[0].relative_to(WORKSPACE_ROOT)}: shape={df_st.shape}, cols={df_st.columns.tolist()}")

traj_files = list(WORKSPACE_ROOT.rglob("trajectories.csv.gz"))
if traj_files:
    df_traj = pd.read_csv(traj_files[0], nrows=5)
    df_traj_full = pd.read_csv(traj_files[0], usecols=[0])
    print(f"  - {traj_files[0].relative_to(WORKSPACE_ROOT)}: total_rows={len(df_traj_full)}, cols={df_traj.columns.tolist()}")
    print(df_traj.head(3).to_string(index=False))

# ------------------------------------------------------------------------------
# 4) Re-Seal sensor_metadata.json & FREEZE_MANIFEST.json
# ------------------------------------------------------------------------------
print("\n[4/5] Sealing sensor_metadata.json & FREEZE_MANIFEST.json...")
meta_path = FROZEN_SENSOR_DIR / "sensor_metadata.json"
with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["p_clim_prior_status"] = f"SEALED_ZERO_LEAKAGE_TRAIN_CORE (n_all={len(tr_core)}, n_apr_sep={len(gs)}, era=hist<=2019)"
meta["locked_station_counts"] = {k: int(v) for k, v in st_split_counts.items()}
meta["p_clim_apr_sep_train_core"] = {"low": round(float(gsp[0]), 6), "mod": round(float(gsp[1]), 6), "high": round(float(gsp[2]), 6)}
meta["sensor_fusion_ready_file"] = str(fus_path)
meta["eval_track_counts_apr_sep"] = {k: int(v) for k, v in track_summary["n_apr_sep"].items()}
meta["exp3_publication_files"] = pub_files
meta["sealed_utc"] = datetime.now(timezone.utc).isoformat()
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

freeze_manifest = {}
for p in sorted(FROZEN_SENSOR_DIR.glob("*")):
    if p.is_file() and p.name != "FREEZE_MANIFEST.json":
        freeze_manifest[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
with open(FROZEN_SENSOR_DIR / "FREEZE_MANIFEST.json", "w", encoding="utf-8") as f:
    json.dump(freeze_manifest, f, indent=2)

for k, v in freeze_manifest.items():
    print(f"  * {k:36s} | {v['bytes']/1e6:7.2f} MB | {v['sha256'][:16]}...")

# ------------------------------------------------------------------------------
# 5) Read-Only Peek at Image Candidates (for Stage 1 Dataset Registry)
# ------------------------------------------------------------------------------
print("\n[5/5] Read-Only Peek at Image Manifest & CVAT/Refinement Candidates...")

old_manifest = WORKSPACE_ROOT / "clean_outputs" / "image_manifest.csv"
if old_manifest.exists():
    dm = pd.read_csv(old_manifest)
    print(f"\n  (A) clean_outputs/image_manifest.csv: shape={dm.shape}")
    print(f"      cols={dm.columns.tolist()}")
    for sc in ["severity_class", "class", "sev_class", "grade", "sev_grade", "label"]:
        if "split" in dm.columns and sc in dm.columns:
            print(pd.crosstab(dm["split"], dm[sc], margins=True))
            break

rev_manifest = WORKSPACE_ROOT / "annotation_cvat_2026-12-30" / "review_manifest.csv"
if rev_manifest.exists():
    dr = pd.read_csv(rev_manifest)
    print(f"\n  (B) annotation_cvat_2026-12-30/review_manifest.csv: shape={dr.shape}")
    print(f"      cols={dr.columns.tolist()}")
    print(dr.head(3).to_string(index=False))

for rel_z in [
    "Potato_Severity_Dataset_DEDUPED_FINAL.zip",
    "annotation_cvat_2026-12-30/cvat_PLB_leaf_lesion_train.zip",
    "claude mask/potato_leaf_refinement.zip",
]:
    zp = WORKSPACE_ROOT / rel_z
    if zp.exists():
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            print(f"\n  (C) ZIP Peek [{rel_z}]: {len(names)} entries | sample={names[:6]}")

print("\n[STAGE 0B COMPLETE — SENSOR BRANCH 100% SEALED]")

"""
# **`Stage 1 (Self-Healing Persistent Bundle) — Single-Cell Registry, Pixel Audit & Leakage Gate`**
"""

# ==============================================================================
# STAGE 1 (FIXED): PERSISTENT DATASET.TAR, PIXEL AUDIT & LEAKAGE GATE (1 CELL)
# ==============================================================================
import os
import re
import json
import yaml
import shutil
import tarfile
import zipfile
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# 1) Load Central Config (Single Source of Truth — swap-ready for images_v2+)
# Mount Google Drive automatically in a fresh Colab runtime
from google.colab import drive
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

WORKSPACE_ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH       = WORKSPACE_ROOT / "pipeline_config.yaml"

if not CFG_PATH.exists():
    if not WORKSPACE_ROOT.exists():
        my_drive_items = sorted([p.name for p in Path("/content/drive/MyDrive").iterdir()])
        raise FileNotFoundError(
            f"Workspace folder not found: {WORKSPACE_ROOT}\n"
            f"Top-level MyDrive items: {my_drive_items[:25]}"
        )
    hits = list(WORKSPACE_ROOT.rglob("pipeline_config.yaml"))
    if hits:
        CFG_PATH = hits[0]
        print(f"  - Found config at: {CFG_PATH}")
    else:
        ws_items = sorted([p.name for p in WORKSPACE_ROOT.iterdir()])
        raise FileNotFoundError(
            f"pipeline_config.yaml missing inside {WORKSPACE_ROOT}\n"
            f"Workspace contents: {ws_items[:30]}"
        )

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER      = CFG["active_image_version"]
REGISTRY_DIR = Path(CFG["paths"]["data_registry_root"]) / IMG_VER
MANIFEST_DIR = Path(CFG["paths"]["runs_root"]) / IMG_VER / "01_manifest"
REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

TAR_PATH    = REGISTRY_DIR / "dataset.tar"
BUNDLE_META = REGISTRY_DIR / "bundle_manifest.json"
LOCAL_ROOT  = Path("/content/datasets") / IMG_VER

BIN_THRESH  = int(CFG["image_contract"]["mask_binarization_threshold"])
NB_MARGIN   = float(CFG["image_contract"]["near_boundary_margin_pct"])

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

print("=" * 80)
print(f"STAGE 1 (FIXED): BUNDLE, PIXEL AUDIT & LEAKAGE GATE | VERSION = {IMG_VER}")
print("=" * 80)

def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def norm_split(s: str) -> str:
    s = str(s).strip().lower()
    return {"val": "valid", "validation": "valid"}.get(s, s)

def strip_img_ext(name: str) -> str:
    """Strip ONLY real image extensions so Roboflow '.rf.<hash>' is NEVER truncated."""
    base = Path(str(name).replace("\\", "/")).name
    return re.sub(r"\.(jpg|jpeg|png|bmp|webp|tif|tiff)$", "", base, flags=re.IGNORECASE)

def norm_stem(name: str) -> str:
    st = strip_img_ext(name).lower()
    st = re.sub(r"^\d+__", "", st)
    st = re.sub(r"_(leaf|lesion)(_mask)?$", "", st)
    st = re.sub(r"_mask$", "", st)
    return st

def find_file_in_workspace(target_name: str) -> Path | None:
    skip = {"runs", "frozen_sensor", "__pycache__", ".ipynb_checkpoints"}
    t_low = target_name.lower()
    for root, dirs, files in os.walk(WORKSPACE_ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for fn in files:
            if fn.lower() == t_low:
                return Path(root) / fn
    return None

def extract_tar_safe(tar_path: Path, dst_dir: Path):
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        try:
            tf.extractall(dst_dir, filter="data")
        except TypeError:
            tf.extractall(dst_dir)

def pack_bundle_tar(src_root: Path, dst_tar: Path) -> str:
    tmp_tar = Path("/content/tmp_dataset_verified.tar")
    if tmp_tar.exists():
        tmp_tar.unlink()
    with tarfile.open(tmp_tar, "w") as tf:
        tf.add(src_root / "dataset_index.csv", arcname="dataset_index.csv")
        for sub in ["images", "leaf_masks", "lesion_masks"]:
            sub_p = src_root / sub
            if sub_p.exists():
                tf.add(sub_p, arcname=sub)
    with tarfile.open(tmp_tar, "r") as tf:
        assert "dataset_index.csv" in tf.getnames(), "dataset_index.csv missing from new tar root!"
    shutil.move(str(tmp_tar), str(dst_tar))
    return sha256_file(dst_tar)

def severity_to_class(s_pct: float) -> tuple[str, int]:
    if s_pct <= 0.0:    return "C0", 0
    elif s_pct <= 10.0: return "C1", 1
    elif s_pct <= 20.0: return "C2", 2
    elif s_pct <= 30.0: return "C3", 3
    else:               return "C4+", 4

def index_tree_files(root_dir: Path):
    rgb_idx, leaf_idx, lesion_idx = {}, {}, {}
    for fp in root_dir.rglob("*"):
        if not fp.is_file() or fp.suffix.lower() not in IMG_EXTS:
            continue
        parts_low = [p.lower() for p in fp.relative_to(root_dir).parts]
        sp_found = None
        for cand in ["train", "valid", "val", "test"]:
            if cand in parts_low:
                sp_found = norm_split(cand)
                break
        if sp_found is None:
            continue
        key = (sp_found, norm_stem(fp.name))
        if "lesion_masks" in parts_low or "lesion" in parts_low:
            lesion_idx[key] = fp
        elif "leaf_masks" in parts_low or "leaf" in parts_low:
            leaf_idx[key] = fp
        elif "images" in parts_low or "rgb" in parts_low:
            rgb_idx[key] = fp
    return rgb_idx, leaf_idx, lesion_idx

def resolve_stems_against_index(df_old: pd.DataFrame, rgb_idx: dict) -> pd.Series:
    s_id = df_old["image_id"].map(norm_stem)
    s_path = df_old["image_path"].map(norm_stem) if "image_path" in df_old.columns else s_id
    s_les = df_old["lesion_path"].map(norm_stem) if "lesion_path" in df_old.columns else s_id
    resolved = []
    for sp, a, b, c in zip(df_old["split_norm"], s_id, s_path, s_les):
        if (sp, a) in rgb_idx:
            resolved.append(a)
        elif (sp, b) in rgb_idx:
            resolved.append(b)
        elif (sp, c) in rgb_idx:
            resolved.append(c)
        else:
            resolved.append(a)
    return pd.Series(resolved, index=df_old.index)

def check_parity_against_legacy(root_dir: Path, df_idx: pd.DataFrame, df_old: pd.DataFrame):
    old_map = df_old.set_index("image_id")
    cls_ok = lf_exact = lf_50 = n_chk = 0
    max_ds = 0.0
    for _, r in df_idx.iterrows():
        iid = str(r["image_id"])
        if iid not in old_map.index:
            continue
        ref = old_map.loc[iid]
        with Image.open(root_dir / r["leaf_rel"]) as im_lf:
            lf_a = np.asarray(im_lf.convert("L"))
        with Image.open(root_dir / r["lesion_rel"]) as im_ls:
            ls_a = np.asarray(im_ls.convert("L"))
        lf_b = (lf_a > BIN_THRESH) if lf_a.max() > 1 else (lf_a > 0)
        ls_b = (ls_a > BIN_THRESH) if ls_a.max() > 1 else (ls_a > 0)
        lf_px = int(lf_b.sum())
        d_px = abs(lf_px - int(ref["leaf_area_px"]))
        if d_px == 0:
            lf_exact += 1
        if d_px <= 50:
            lf_50 += 1
        if lf_a.shape == ls_a.shape and lf_px > 0:
            s_new = 100.0 * float((ls_b & lf_b).sum()) / lf_px
        else:
            s_new = np.nan
        c_new = severity_to_class(s_new)[0] if not np.isnan(s_new) else "ERR"
        if c_new == str(ref["severity_class"]):
            cls_ok += 1
        if not np.isnan(s_new) and pd.notna(ref["S_GT"]):
            max_ds = max(max_ds, abs(s_new - float(ref["S_GT"])))
        n_chk += 1
    if n_chk == 0:
        return {"n_chk": 0, "cls_agree_pct": 0.0, "exact_lf_pct": 0.0, "lf_50_pct": 0.0, "max_ds": 999.0}
    return {
        "n_chk": n_chk,
        "cls_agree_pct": 100.0 * cls_ok / n_chk,
        "exact_lf_pct": 100.0 * lf_exact / n_chk,
        "lf_50_pct": 100.0 * lf_50 / n_chk,
        "max_ds": float(max_ds),
    }

# CVAT XML helpers
def parse_cvat_points(pts_str: str):
    pts = []
    if not pts_str:
        return pts
    for pair in pts_str.strip().split(";"):
        if pair.strip():
            xs, ys = pair.split(",")
            pts.append((float(xs), float(ys)))
    return pts

def decode_cvat_rle(rle_str: str, left: int, top: int, w: int, h: int, H: int, W: int) -> np.ndarray:
    if not rle_str or not rle_str.strip():
        return np.zeros((H, W), dtype=np.uint8)
    runs = np.fromstring(rle_str, dtype=np.int64, sep=",")
    out = np.zeros(w * h, dtype=np.uint8)
    pos, val = 0, 0
    for r in runs:
        end = min(pos + int(r), out.size)
        if val == 1 and end > pos:
            out[pos:end] = 1
        pos = end
        val = 1 - val
    patch = out.reshape((h, w))
    canvas = np.zeros((H, W), dtype=np.uint8)
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(H, top + h), min(W, left + w)
    if y1 > y0 and x1 > x0:
        canvas[y0:y1, x0:x1] = patch[y0 - top:y1 - top, x0 - left:x1 - left]
    return canvas

def rasterize_shapes(shapes, H: int, W: int, mode: str = "pil") -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for sh in sorted(shapes, key=lambda d: d.get("z_order", 0)):
        lbl = sh["label"].lower()
        fill_val = 0 if any(k in lbl for k in ["hole", "cutout", "background", "bg_"]) else 1
        tag = sh["tag"]
        if tag == "polygon":
            pts = sh["points"]
            if len(pts) < 3:
                continue
            if mode == "cv2" and HAS_CV2:
                arr = np.rint(np.array(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [arr], fill_val)
            else:
                im = Image.fromarray(mask)
                ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=fill_val)
                mask = np.asarray(im, dtype=np.uint8).copy()
        elif tag == "mask":
            m_rle = decode_cvat_rle(sh["rle"], sh["left"], sh["top"], sh["width"], sh["height"], H, W)
            mask[m_rle > 0] = fill_val
        elif tag == "box":
            xtl, ytl = int(round(sh["xtl"])), int(round(sh["ytl"]))
            xbr, ybr = int(round(sh["xbr"])), int(round(sh["ybr"]))
            mask[max(0, ytl):min(H, ybr + 1), max(0, xtl):min(W, xbr + 1)] = fill_val
    return (mask * 255).astype(np.uint8)

def rebuild_images_v1_bundle(df_old: pd.DataFrame):
    print("\n  [REBUILD] Reconstructing verified images_v1 from DEDUPED_FINAL + 4 CVAT XML zips...")
    dedup_zip = find_file_in_workspace("Potato_Severity_Dataset_DEDUPED_FINAL.zip")
    assert dedup_zip is not None, "Missing Potato_Severity_Dataset_DEDUPED_FINAL.zip!"
    leaf_zip_names = ["train_400_first.zip", "train_restAll.zip", "val_set.zip", "test_set.zip"]
    leaf_zips = {}
    for zn in leaf_zip_names:
        zp = find_file_in_workspace(zn)
        if zp is not None:
            leaf_zips[zn.lower()] = zp
    print(f"    - DEDUPED zip: {dedup_zip.relative_to(WORKSPACE_ROOT)}")
    print(f"    - CVAT leaf zips ({len(leaf_zips)}/4): {sorted(leaf_zips.keys())}")
    if "leaf_source_zip" in df_old.columns:
        print(f"    - Legacy leaf_source_zip: {df_old['leaf_source_zip'].fillna('NONE').value_counts().to_dict()}")
    if "leaf_merge_status" in df_old.columns:
        print(f"    - Legacy leaf_merge_status: {df_old['leaf_merge_status'].fillna('NONE').value_counts().to_dict()}")

    raw_dir = Path("/content/work_plb_raw")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dedup_zip, "r") as zf:
        zf.extractall(raw_dir)

    rgb_idx, orig_leaf_idx, lesion_idx = index_tree_files(raw_dir)
    print(f"    - DEDUPED indexed: rgb={len(rgb_idx)}, lesion={len(lesion_idx)}, orig_leaf={len(orig_leaf_idx)}")

    # Resolve df_old stems cleanly against rgb_idx (handles extensionless image_id & image_path fallback)
    df_old = df_old.copy()
    df_old["stem_norm"] = resolve_stems_against_index(df_old, rgb_idx)
    sample_rgb_key = next(iter(rgb_idx.keys()))
    sample_old_key = (df_old["split_norm"].iloc[0], df_old["stem_norm"].iloc[0])
    print(f"    - Key sanity check -> sample rgb_idx={sample_rgb_key} | sample df_old={sample_old_key}")

    # Parse all CVAT XML leaf zips
    xml_by_zip_id, xml_by_zip_stem, xml_by_stem = {}, {}, {}
    all_tags, all_lbls = set(), set()
    for zn_low, zp in leaf_zips.items():
        with zipfile.ZipFile(zp, "r") as zf:
            xml_files = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            n_imgs = n_annot = 0
            for xf in xml_files:
                root = ET.fromstring(zf.read(xf))
                for img_el in root.findall(".//image"):
                    n_imgs += 1
                    cvat_id = str(img_el.attrib.get("id", "")).strip()
                    name    = img_el.attrib.get("name", "")
                    W_x     = int(round(float(img_el.attrib.get("width", 0))))
                    H_x     = int(round(float(img_el.attrib.get("height", 0))))
                    st_x    = norm_stem(name)
                    shapes = []
                    for ch in img_el:
                        tag = ch.tag.lower()
                        if tag not in {"polygon", "mask", "box"} or str(ch.attrib.get("outside", "0")) == "1":
                            continue
                        lbl = str(ch.attrib.get("label", "leaf"))
                        if "lesion" in lbl.lower() and "leaf" not in lbl.lower():
                            continue
                        all_tags.add(tag)
                        all_lbls.add(lbl)
                        rec = {"tag": tag, "label": lbl, "z_order": int(float(ch.attrib.get("z_order", 0)))}
                        if tag == "polygon":
                            rec["points"] = parse_cvat_points(ch.attrib.get("points", ""))
                        elif tag == "mask":
                            rec.update({
                                "rle": ch.attrib.get("rle", ""),
                                "left": int(round(float(ch.attrib.get("left", 0)))),
                                "top": int(round(float(ch.attrib.get("top", 0)))),
                                "width": int(round(float(ch.attrib.get("width", 0)))),
                                "height": int(round(float(ch.attrib.get("height", 0)))),
                            })
                        elif tag == "box":
                            rec.update({
                                "xtl": float(ch.attrib.get("xtl", 0)),
                                "ytl": float(ch.attrib.get("ytl", 0)),
                                "xbr": float(ch.attrib.get("xbr", 0)),
                                "ybr": float(ch.attrib.get("ybr", 0)),
                            })
                        shapes.append(rec)
                    if shapes:
                        n_annot += 1
                        ent = {"H": H_x, "W": W_x, "name": name, "cvat_id": cvat_id, "shapes": shapes, "zip": zn_low}
                        xml_by_zip_id[(zn_low, cvat_id)] = ent
                        xml_by_zip_stem[(zn_low, st_x)]  = ent
                        xml_by_stem.setdefault(st_x, []).append(ent)
            print(f"      * {zn_low:22s}: xml={len(xml_files)}, images={n_imgs}, annotated_leaf={n_annot}")
    print(f"    - CVAT XML tags={sorted(all_tags)}, labels={sorted(all_lbls)}")

    def pick_xml_primary(row):
        st = row["stem_norm"]
        src_z = Path(str(row["leaf_source_zip"])).name.lower() if ("leaf_source_zip" in row and pd.notna(row["leaf_source_zip"])) else ""
        cid_raw = row["cvat_xml_id"] if ("cvat_xml_id" in row and pd.notna(row["cvat_xml_id"])) else ""
        cid = str(int(float(cid_raw))) if str(cid_raw).replace(".", "", 1).isdigit() else str(cid_raw).strip()
        if src_z and (src_z, st) in xml_by_zip_stem:
            return xml_by_zip_stem[(src_z, st)], f"xml:{src_z}"
        if st in xml_by_stem:
            ent = xml_by_stem[st][-1]
            return ent, f"xml:{ent['zip']}"
        if src_z and cid and (src_z, cid) in xml_by_zip_id:
            return xml_by_zip_id[(src_z, cid)], f"xml:{src_z}:id"
        return None, ""

    # Auto-select rasterizer (PIL vs cv2) using median |d_px| against legacy leaf_area_px
    best_mode = "pil"
    if HAS_CV2:
        errs = {"pil": [], "cv2": []}
        for _, r in df_old.iterrows():
            ent, _ = pick_xml_primary(r)
            if ent is None or ent["H"] <= 0 or ent["W"] <= 0 or pd.isna(r["leaf_area_px"]):
                continue
            target_px = float(r["leaf_area_px"])
            for m in ["pil", "cv2"]:
                mm = rasterize_shapes(ent["shapes"], ent["H"], ent["W"], mode=m)
                errs[m].append(abs(int((mm > BIN_THRESH).sum()) - target_px))
            if len(errs["pil"]) >= 40:
                break
        if errs["pil"]:
            med_p, med_c = float(np.median(errs["pil"])), float(np.median(errs["cv2"]))
            mean_p, mean_c = float(np.mean(errs["pil"])), float(np.mean(errs["cv2"]))
            best_mode = "cv2" if (med_c, mean_c) < (med_p, mean_p) else "pil"
            print(f"    - Rasterizer match (n={len(errs['pil'])}): median |d_px| PIL={med_p:.1f} vs cv2={med_c:.1f} (mean {mean_p:.1f} vs {mean_c:.1f}) -> '{best_mode}'")

    stage_dir = Path("/content/staging_" + IMG_VER)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    for sp in ["train", "valid", "test"]:
        for sub in ["images", "leaf_masks", "lesion_masks"]:
            (stage_dir / sub / sp).mkdir(parents=True, exist_ok=True)

    rows_idx, seen_keys = [], set()
    leaf_src_counts = {}
    miss_rgb = miss_lesion = miss_leaf = 0
    parity_diffs = []

    for _, row in df_old.iterrows():
        img_id = str(row["image_id"])
        sp     = row["split_norm"]
        st     = row["stem_norm"]
        dlbl   = str(row["disease_label"])

        rgb_src    = rgb_idx.get((sp, st))
        lesion_src = lesion_idx.get((sp, st))
        if rgb_src is None:
            miss_rgb += 1
        if lesion_src is None:
            miss_lesion += 1
        if rgb_src is None or lesion_src is None:
            continue

        # Collision-free filename using real extension stripping (preserves Roboflow hash)
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", strip_img_ext(img_id))
        if (sp, safe_id) in seen_keys or len(safe_id) < 8:
            safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", strip_img_ext(rgb_src.name))
        assert (sp, safe_id) not in seen_keys, f"Filename collision: {(sp, safe_id)}"
        seen_keys.add((sp, safe_id))

        rgb_rel    = f"images/{sp}/{safe_id}{rgb_src.suffix.lower()}"
        lesion_rel = f"lesion_masks/{sp}/{safe_id}.png"
        leaf_rel   = f"leaf_masks/{sp}/{safe_id}.png"
        shutil.copy2(rgb_src, stage_dir / rgb_rel)
        shutil.copy2(lesion_src, stage_dir / lesion_rel)

        with Image.open(rgb_src) as im:
            W_rgb, H_rgb = im.size

        target_lf_px = float(row["leaf_area_px"]) if pd.notna(row["leaf_area_px"]) else None
        ent, src_lbl = pick_xml_primary(row)
        leaf_arr, leaf_source_used = None, "MISSING"

        if ent is not None:
            H_t = ent["H"] if ent["H"] > 0 else H_rgb
            W_t = ent["W"] if ent["W"] > 0 else W_rgb
            xml_arr = rasterize_shapes(ent["shapes"], H_t, W_t, mode=best_mode)
            leaf_arr, leaf_source_used = xml_arr, src_lbl

            # If primary XML differs from recorded leaf_area_px by >20px, compare all valid candidates
            if target_lf_px is not None and abs(int((xml_arr > BIN_THRESH).sum()) - target_lf_px) > 20:
                cands = [(abs(int((xml_arr > BIN_THRESH).sum()) - target_lf_px), xml_arr, src_lbl)]

                # Other XML entries matching the same stem (e.g., train_400_first vs train_restall)
                same_stem_ents = xml_by_stem.get(st, [])
                xml_masks_same = []
                for e2 in same_stem_ents:
                    if e2["H"] == H_t and e2["W"] == W_t:
                        m2 = rasterize_shapes(e2["shapes"], H_t, W_t, mode=best_mode)
                        xml_masks_same.append(m2)
                        cands.append((abs(int((m2 > BIN_THRESH).sum()) - target_lf_px), m2, f"xml:{e2['zip']}"))
                if len(xml_masks_same) >= 2:
                    u_xml = xml_masks_same[0].copy()
                    for m2 in xml_masks_same[1:]:
                        u_xml = np.maximum(u_xml, m2)
                    cands.append((abs(int((u_xml > BIN_THRESH).sum()) - target_lf_px), u_xml, "xml:multi_union"))

                # DEDUP original leaf mask & union with primary XML
                if (sp, st) in orig_leaf_idx:
                    with Image.open(orig_leaf_idx[(sp, st)]) as im_l:
                        alt = np.asarray(im_l.convert("L"))
                    if alt.shape == xml_arr.shape:
                        alt_bin = ((alt > BIN_THRESH) if alt.max() > 1 else (alt > 0)).astype(np.uint8) * 255
                        cands.append((abs(int((alt_bin > BIN_THRESH).sum()) - target_lf_px), alt_bin, "dedup_orig_leaf"))
                        u_ao = np.maximum(xml_arr, alt_bin)
                        cands.append((abs(int((u_ao > BIN_THRESH).sum()) - target_lf_px), u_ao, src_lbl + "+orig_union"))

                _, leaf_arr, leaf_source_used = min(cands, key=lambda x: x[0])

        elif (sp, st) in orig_leaf_idx:
            with Image.open(orig_leaf_idx[(sp, st)]) as im_l:
                alt = np.asarray(im_l.convert("L"))
            leaf_arr = ((alt > BIN_THRESH) if alt.max() > 1 else (alt > 0)).astype(np.uint8) * 255
            leaf_source_used = "dedup_orig_leaf"

        if leaf_arr is None:
            miss_leaf += 1
            continue

        Image.fromarray(leaf_arr).save(stage_dir / leaf_rel)
        leaf_src_counts[leaf_source_used] = leaf_src_counts.get(leaf_source_used, 0) + 1
        new_lf_px = int((leaf_arr > BIN_THRESH).sum())
        if target_lf_px is not None:
            parity_diffs.append((img_id, sp, leaf_source_used, int(target_lf_px), new_lf_px, abs(new_lf_px - int(target_lf_px))))

        rows_idx.append({
            "image_id": img_id, "split": sp, "disease_label": dlbl,
            "rgb_rel": rgb_rel, "leaf_rel": leaf_rel, "lesion_rel": lesion_rel,
            "leaf_source": leaf_source_used,
        })

    print(f"    - Matched={len(rows_idx)}/{len(df_old)} | miss_rgb={miss_rgb}, miss_lesion={miss_lesion}, miss_leaf={miss_leaf}")
    print(f"    - Leaf sources: {leaf_src_counts}")
    if miss_rgb > 0 or miss_lesion > 0 or miss_leaf > 0:
        raise RuntimeError(f"Incomplete reconstruction: miss_rgb={miss_rgb}, miss_lesion={miss_lesion}, miss_leaf={miss_leaf}")

    df_idx_new = pd.DataFrame(rows_idx)
    df_idx_new.to_csv(stage_dir / "dataset_index.csv", index=False)

    parity = check_parity_against_legacy(stage_dir, df_idx_new, df_old)
    print(f"    - Parity gate: cls_agree={parity['cls_agree_pct']:.2f}% | exact_leaf_px={parity['exact_lf_pct']:.2f}% | <=50px={parity['lf_50_pct']:.2f}% | max|dS_GT|={parity['max_ds']:.4f} pp")
    if parity_diffs:
        df_pd = pd.DataFrame(parity_diffs, columns=["image_id", "split", "src", "old_px", "new_px", "abs_diff"])
        if df_pd["abs_diff"].max() > 100:
            print("    - Top leaf_px diffs (diagnostic):")
            print(df_pd.sort_values("abs_diff", ascending=False).head(6).to_string(index=False))

    assert parity["cls_agree_pct"] >= 99.0, f"Parity FAILED ({parity['cls_agree_pct']:.2f}% < 99.0%)!"

    tar_sha = pack_bundle_tar(stage_dir, TAR_PATH)
    bundle_info = {
        "image_version": IMG_VER,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": "rebuilt_from_deduped_and_4_cvat_xml",
        "tar_file": TAR_PATH.name,
        "tar_bytes": TAR_PATH.stat().st_size,
        "tar_sha256": tar_sha,
        "n_images": len(df_idx_new),
        "leaf_rasterizer_used": best_mode,
        "leaf_source_counts": leaf_src_counts,
        "parity_vs_legacy_manifest": parity,
    }
    with open(BUNDLE_META, "w", encoding="utf-8") as f:
        json.dump(bundle_info, f, indent=2)
    print(f"    - SEALED verified bundle: {TAR_PATH.name} ({TAR_PATH.stat().st_size/1e6:.2f} MB | sha256={tar_sha[:16]}...)")

    if LOCAL_ROOT.exists():
        shutil.rmtree(LOCAL_ROOT)
    shutil.move(str(stage_dir), str(LOCAL_ROOT))
    return LOCAL_ROOT

# ------------------------------------------------------------------------------
# 2) Inspect Existing dataset.tar -> Adopt (if valid) OR Backup & Rebuild
# ------------------------------------------------------------------------------
old_man_path = WORKSPACE_ROOT / "clean_outputs" / "image_manifest.csv"
df_old = pd.read_csv(old_man_path) if (IMG_VER == "images_v1" and old_man_path.exists()) else None
if df_old is not None:
    df_old["split_norm"] = df_old["split"].map(norm_split)

bundle_ready = False
active_root = LOCAL_ROOT

if TAR_PATH.exists():
    print(f"\n[1/4] Inspecting existing bundle -> {TAR_PATH.name} ({TAR_PATH.stat().st_size/1e6:.2f} MB)")
    if not LOCAL_ROOT.exists() or not any(LOCAL_ROOT.iterdir()):
        extract_tar_safe(TAR_PATH, LOCAL_ROOT)
    found_idx = list(LOCAL_ROOT.rglob("dataset_index.csv"))
    if found_idx:
        active_root = found_idx[0].parent
        df_cand = pd.read_csv(found_idx[0])
        if df_old is not None and {"image_id", "split", "rgb_rel", "leaf_rel", "lesion_rel"}.issubset(df_cand.columns):
            p_chk = check_parity_against_legacy(active_root, df_cand, df_old)
            print(f"  - Existing dataset_index.csv parity: cls_agree={p_chk['cls_agree_pct']:.2f}% | exact_leaf={p_chk['exact_lf_pct']:.2f}% | max|dS_GT|={p_chk['max_ds']:.4f} pp")
            if len(df_cand) == len(df_old) and p_chk["cls_agree_pct"] >= 99.0:
                bundle_ready = True
                print("  - Existing bundle VERIFIED & ADOPTED.")
        elif df_old is None:
            bundle_ready = True
    else:
        rgb_e, lf_e, ls_e = index_tree_files(LOCAL_ROOT)
        print(f"  - Extracted media counts (no index): rgb={len(rgb_e)}, leaf={len(lf_e)}, lesion={len(ls_e)}")
        if df_old is not None and len(rgb_e) == len(df_old) and len(lf_e) == len(df_old) and len(ls_e) == len(df_old):
            df_old_res = df_old.copy()
            df_old_res["stem_norm"] = resolve_stems_against_index(df_old_res, rgb_e)
            sample_rgb = next(iter(rgb_e.values()))
            base_root = sample_rgb
            while base_root != LOCAL_ROOT and base_root.name.lower() not in {"images", "rgb"}:
                base_root = base_root.parent
            if base_root.name.lower() in {"images", "rgb"}:
                base_root = base_root.parent

            rows_adopt, all_ok = [], True
            for _, row in df_old_res.iterrows():
                k = (row["split_norm"], row["stem_norm"])
                if k not in rgb_e or k not in lf_e or k not in ls_e:
                    all_ok = False
                    break
                rows_adopt.append({
                    "image_id": str(row["image_id"]),
                    "split": row["split_norm"],
                    "disease_label": str(row["disease_label"]),
                    "rgb_rel": str(rgb_e[k].relative_to(base_root)),
                    "leaf_rel": str(lf_e[k].relative_to(base_root)),
                    "lesion_rel": str(ls_e[k].relative_to(base_root)),
                    "leaf_source": str(row.get("leaf_source_zip", "existing_tar")),
                })
            if all_ok:
                df_adopt = pd.DataFrame(rows_adopt)
                p_chk = check_parity_against_legacy(base_root, df_adopt, df_old)
                print(f"  - Reconstructed index parity: cls_agree={p_chk['cls_agree_pct']:.2f}% | exact_leaf={p_chk['exact_lf_pct']:.2f}% | max|dS_GT|={p_chk['max_ds']:.4f} pp")
                if p_chk["cls_agree_pct"] >= 99.0:
                    df_adopt.to_csv(base_root / "dataset_index.csv", index=False)
                    tar_sha = pack_bundle_tar(base_root, TAR_PATH)
                    with open(BUNDLE_META, "w", encoding="utf-8") as f:
                        json.dump({
                            "image_version": IMG_VER,
                            "created_utc": datetime.now(timezone.utc).isoformat(),
                            "source_mode": "adopted_existing_tar_indexed",
                            "tar_file": TAR_PATH.name,
                            "tar_bytes": TAR_PATH.stat().st_size,
                            "tar_sha256": tar_sha,
                            "n_images": len(df_adopt),
                            "parity_vs_legacy_manifest": p_chk,
                        }, f, indent=2)
                    active_root = base_root
                    bundle_ready = True
                    print(f"  - REPACKED & SEALED existing bundle (sha256={tar_sha[:16]}...)")

    if not bundle_ready:
        if IMG_VER == "images_v1" and df_old is not None:
            bak_path = REGISTRY_DIR / f"dataset.tar.bak_{datetime.now().strftime('%H%M%S')}"
            shutil.move(str(TAR_PATH), str(bak_path))
            print(f"  ! Existing tar unverified -> backed up to {bak_path.name}")
            active_root = rebuild_images_v1_bundle(df_old)
        else:
            raise FileNotFoundError(f"Bundle {TAR_PATH} for '{IMG_VER}' lacks valid dataset_index.csv.")
else:
    if IMG_VER == "images_v1" and df_old is not None:
        print(f"\n[1/4] No dataset.tar yet -> building verified immutable {IMG_VER} bundle...")
        active_root = rebuild_images_v1_bundle(df_old)
    else:
        raise FileNotFoundError(f"Missing bundle for '{IMG_VER}': {TAR_PATH}")

# ------------------------------------------------------------------------------
# 3) Full Pixel-Level Audit at Original Resolution + Cross-Split Leakage Gate
# ------------------------------------------------------------------------------
print(f"\n[2/4] Running full original-resolution pixel audit & leakage gate (root={active_root})...")
df_idx = pd.read_csv(active_root / "dataset_index.csv")

def compute_dhash(img_rgb: Image.Image, hash_size: int = 8) -> np.uint64:
    gray = img_rgb.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return val

records = []
dhashes = np.zeros(len(df_idx), dtype=np.uint64)

for i, row in df_idx.iterrows():
    rgb_p    = active_root / row["rgb_rel"]
    leaf_p   = active_root / row["leaf_rel"]
    lesion_p = active_root / row["lesion_rel"]

    with Image.open(rgb_p) as im_rgb:
        im_rgb = im_rgb.convert("RGB")
        W, H = im_rgb.size
        dhashes[i] = compute_dhash(im_rgb)

    with Image.open(leaf_p) as im_lf:
        lf_arr = np.asarray(im_lf.convert("L"))
    with Image.open(lesion_p) as im_ls:
        ls_arr = np.asarray(im_ls.convert("L"))

    size_mismatch     = (lf_arr.shape != (H, W)) or (ls_arr.shape != (H, W))
    non_binary_leaf   = not set(np.unique(lf_arr).tolist()).issubset({0, 1, 255})
    non_binary_lesion = not set(np.unique(ls_arr).tolist()).issubset({0, 1, 255})

    lf_bin = (lf_arr > BIN_THRESH) if lf_arr.max() > 1 else (lf_arr > 0)
    ls_bin = (ls_arr > BIN_THRESH) if ls_arr.max() > 1 else (ls_arr > 0)

    leaf_area_px      = int(lf_bin.sum())
    lesion_raw_px     = int(ls_bin.sum())
    lesion_in_leaf_px = int((ls_bin & lf_bin).sum()) if not size_mismatch else 0
    spillover_px      = int((ls_bin & (~lf_bin)).sum()) if not size_mismatch else 0
    spillover_ratio   = float(spillover_px / lesion_raw_px) if lesion_raw_px > 0 else 0.0

    empty_leaf = (leaf_area_px == 0)
    s_gt = (100.0 * lesion_in_leaf_px / leaf_area_px) if leaf_area_px > 0 else np.nan
    sev_cls, sev_idx = severity_to_class(s_gt) if not np.isnan(s_gt) else ("ERR", -1)

    if np.isnan(s_gt) or s_gt == 0.0:
        min_bdist, near_boundary = np.nan, False
    else:
        min_bdist = float(min(abs(s_gt - 10.0), abs(s_gt - 20.0), abs(s_gt - 30.0)))
        near_boundary = bool(min_bdist <= NB_MARGIN)

    is_healthy_lbl = ("healthy" in str(row["disease_label"]).lower())
    label_mismatch = bool((is_healthy_lbl and lesion_in_leaf_px > 0) or ((not is_healthy_lbl) and lesion_in_leaf_px == 0))

    records.append({
        "image_id":          row["image_id"],
        "split":             row["split"],
        "disease_label":     row["disease_label"],
        "leaf_source":       row.get("leaf_source", ""),
        "H":                 H,
        "W":                 W,
        "rgb_rel":           row["rgb_rel"],
        "leaf_rel":          row["leaf_rel"],
        "lesion_rel":        row["lesion_rel"],
        "rgb_sha256":        sha256_file(rgb_p),
        "dhash_hex":         f"{int(dhashes[i]):016x}",
        "size_mismatch":     size_mismatch,
        "empty_leaf":        empty_leaf,
        "non_binary_leaf":   non_binary_leaf,
        "non_binary_lesion": non_binary_lesion,
        "leaf_area_px":      leaf_area_px,
        "lesion_raw_px":     lesion_raw_px,
        "lesion_in_leaf_px": lesion_in_leaf_px,
        "spillover_px":      spillover_px,
        "spillover_ratio":   round(spillover_ratio, 6),
        "s_gt":              round(float(s_gt), 6) if not np.isnan(s_gt) else np.nan,
        "severity_class":    sev_cls,
        "severity_idx":      sev_idx,
        "boundary_dist_pp":  round(min_bdist, 4) if not np.isnan(min_bdist) else np.nan,
        "near_boundary":     near_boundary,
        "label_mismatch":    label_mismatch,
    })

df_man = pd.DataFrame(records)

# Leakage gate (exact SHA-256 + 64-bit dHash <= 4)
sha_splits = df_man.groupby("rgb_sha256")["split"].nunique()
exact_cross_groups   = int((sha_splits > 1).sum())
exact_dup_extra_rows = int(df_man.duplicated(subset=["rgb_sha256"]).sum())

popcount8 = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
xor_mat = np.bitwise_xor(dhashes[:, None], dhashes[None, :])
hamming = np.zeros(xor_mat.shape, dtype=np.uint8)
for shift in range(0, 64, 8):
    hamming += popcount8[(xor_mat >> np.uint64(shift)) & np.uint64(0xFF)]
iu, ju = np.triu_indices(len(df_man), k=1)
near_idx = np.where(hamming[iu, ju] <= 4)[0]

near_cross_pairs, near_within_pairs = [], []
sp_arr, id_arr = df_man["split"].values, df_man["image_id"].values
for k in near_idx:
    a, b = int(iu[k]), int(ju[k])
    item = (id_arr[a], sp_arr[a], id_arr[b], sp_arr[b], int(hamming[a, b]))
    if sp_arr[a] != sp_arr[b]:
        near_cross_pairs.append(item)
    else:
        near_within_pairs.append(item)

# ------------------------------------------------------------------------------
# 4) Save Contract Outputs & Print Summary
# ------------------------------------------------------------------------------
print("\n[3/4] Saving Stage 1 Contract Outputs...")
hash_cols = ["image_id", "split", "H", "W", "leaf_area_px", "lesion_in_leaf_px", "s_gt", "severity_class"]
dataset_sha256 = hashlib.sha256(
    df_man.sort_values("image_id")[hash_cols].to_csv(index=False).encode("utf-8")
).hexdigest()

out_manifest = MANIFEST_DIR / "image_manifest.csv"
df_man.to_csv(out_manifest, index=False)

res_counts = (df_man["H"].astype(str) + "x" + df_man["W"].astype(str)).value_counts().head(6).to_dict()
audit_report = {
    "image_version": IMG_VER,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "bundle_tar_path": str(TAR_PATH),
    "bundle_tar_sha256": sha256_file(TAR_PATH),
    "dataset_sha256": dataset_sha256,
    "n_total": int(len(df_man)),
    "split_counts": df_man["split"].value_counts().to_dict(),
    "severity_counts": df_man["severity_class"].value_counts().to_dict(),
    "quality_flags": {
        "size_mismatch":     int(df_man["size_mismatch"].sum()),
        "empty_leaf":        int(df_man["empty_leaf"].sum()),
        "non_binary_leaf":   int(df_man["non_binary_leaf"].sum()),
        "non_binary_lesion": int(df_man["non_binary_lesion"].sum()),
        "label_mismatch":    int(df_man["label_mismatch"].sum()),
        "near_boundary":     int(df_man["near_boundary"].sum()),
        "any_spillover":     int((df_man["spillover_px"] > 0).sum()),
        "spillover_gt_5pct": int((df_man["spillover_ratio"] > 0.05).sum()),
        "median_spillover_px_nonzero": float(df_man.loc[df_man["spillover_px"] > 0, "spillover_px"].median()) if (df_man["spillover_px"] > 0).any() else 0.0,
    },
    "leakage_gate": {
        "exact_cross_split_groups": exact_cross_groups,
        "exact_dup_extra_rows": exact_dup_extra_rows,
        "near_cross_split_dhash_le4": len(near_cross_pairs),
        "near_within_split_dhash_le4": len(near_within_pairs),
        "gate_passed_exact": (exact_cross_groups == 0),
    },
    "top_resolutions": res_counts,
}
with open(MANIFEST_DIR / "audit_report.json", "w", encoding="utf-8") as f:
    json.dump(audit_report, f, indent=2)

print(f"  - Saved -> {out_manifest} | shape={df_man.shape}")
print(f"  - dataset_sha256 = {dataset_sha256}")
print("\nSplit x Severity Class (Original Resolution S_GT):")
ct = pd.crosstab(df_man["split"], df_man["severity_class"], margins=True)
cols_order = [c for c in ["C0", "C1", "C2", "C3", "C4+", "All"] if c in ct.columns]
print(ct[cols_order].to_string())

print("\nQuality & Leakage Summary:")
for k, v in audit_report["quality_flags"].items():
    print(f"  * {k:30s}: {v}")
print(f"  * exact_cross_split_groups      : {exact_cross_groups}")
print(f"  * exact_dup_extra_rows          : {exact_dup_extra_rows}")
print(f"  * near_cross_split_dhash_le4    : {len(near_cross_pairs)}")
print(f"  * near_within_split_dhash_le4   : {len(near_within_pairs)}")
print(f"  * Top resolutions               : {res_counts}")
if near_cross_pairs:
    print("  ! Cross-split near-duplicate pairs (top 5):")
    for p in near_cross_pairs[:5]:
        print(f"    {p}")

# ------------------------------------------------------------------------------
# 5) Reference Context: Pilot Results, Refinement README & CVAT Review Flags
# ------------------------------------------------------------------------------
print("\n[4/4] Reference Check: pilot_v1_v2_results.csv, Refinement README & CVAT Flags...")
pilot_csv = find_file_in_workspace("pilot_v1_v2_results.csv")
if pilot_csv:
    print(f"\n  (A) {pilot_csv.relative_to(WORKSPACE_ROOT)}:")
    print(pd.read_csv(pilot_csv).to_string(index=False))

ref_zip = find_file_in_workspace("potato_leaf_refinement.zip")
if ref_zip:
    with zipfile.ZipFile(ref_zip, "r") as zf:
        readmes = [n for n in zf.namelist() if n.lower().endswith("readme.md")]
        if readmes:
            txt = zf.read(readmes[0]).decode("utf-8", errors="ignore")
            print(f"\n  (B) {readmes[0]} (first 25 lines):")
            print("\n".join(txt.splitlines()[:25]))

rev_csv = WORKSPACE_ROOT / "annotation_cvat_2026-12-30" / "review_manifest.csv"
if rev_csv.exists():
    dr = pd.read_csv(rev_csv)
    print(f"\n  (C) annotation_cvat_2026-12-30/review_manifest.csv (n={len(dr)}) top flags:")
    print(dr["flags"].fillna("NONE").value_counts().head(8).to_string())

print(f"\n[STAGE 1 COMPLETE — {IMG_VER} PERSISTENT BUNDLE & MANIFEST LOCKED]")

"""
# **`Stage 2 — Single-Cell Swap-Ready Visual Training (V1 vs V2 CORAL + 3-Seed Winner)`**
"""

# ==============================================================================
# STAGE 2: SWAP-READY VISUAL TRAINING (V1 vs V2 CORAL + 3-SEED ENSEMBLE) — 1 CELL
# ==============================================================================
import os
import gc
import json
import yaml
import math
import time
import random
import shutil
import tarfile
import hashlib
import warnings
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm
from sklearn.metrics import cohen_kappa_score, f1_score

warnings.filterwarnings("ignore", category=UserWarning)
cv2.setNumThreads(0)

# ------------------------------------------------------------------------------
# 1) Load Central Pipeline Config (ZERO hardcoded dataset versions!)
# ------------------------------------------------------------------------------
from google.colab import drive

MYDRIVE = Path("/content/drive/MyDrive")
if not MYDRIVE.exists() or not any(MYDRIVE.iterdir()):
    print("  - Mounting Google Drive...")
    drive.mount("/content/drive")

WORKSPACE_ROOT = MYDRIVE / "2nd Phase PLB Workspace"
CFG_PATH       = WORKSPACE_ROOT / "pipeline_config.yaml"

if not WORKSPACE_ROOT.exists():
    top_items = sorted([p.name for p in MYDRIVE.iterdir()])
    raise FileNotFoundError(
        f"Workspace folder missing: {WORKSPACE_ROOT}\n"
        f"Right Google account? MyDrive items: {top_items[:30]}"
    )

if not CFG_PATH.exists():
    hits = list(WORKSPACE_ROOT.rglob("pipeline_config.yaml"))
    if hits:
        CFG_PATH = hits[0]
        print(f"  - Config found at: {CFG_PATH}")
    else:
        ws_items = sorted([p.name for p in WORKSPACE_ROOT.iterdir()])
        raise FileNotFoundError(
            f"pipeline_config.yaml missing inside {WORKSPACE_ROOT}\n"
            f"Workspace contents: {ws_items[:40]}"
        )

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

reg_tar = Path(CFG["paths"]["data_registry_root"]) / CFG["active_image_version"] / "dataset.tar"
print(f"  - [OK] Config loaded: {CFG_PATH}")
print(f"  - [OK] dataset.tar exists: {reg_tar.exists()}")
print(f"  - [OK] frozen_sensor exists: {(WORKSPACE_ROOT / 'frozen_sensor' / 'sensor_fusion_ready.parquet').exists()}")

IMG_VER       = CFG["active_image_version"]
REGISTRY_DIR  = Path(CFG["paths"]["data_registry_root"]) / IMG_VER
RUN_VER_DIR   = Path(CFG["paths"]["runs_root"]) / IMG_VER
MANIFEST_DIR  = RUN_VER_DIR / "01_manifest"
VIS_DIR       = RUN_VER_DIR / "02_visual_models"
MODELS_DIR    = VIS_DIR / "models"
VIS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TAR_PATH      = REGISTRY_DIR / "dataset.tar"
LOCAL_ROOT    = Path("/content/datasets") / IMG_VER
MANIFEST_CSV  = MANIFEST_DIR / "image_manifest.csv"
AUDIT_JSON    = MANIFEST_DIR / "audit_report.json"

BIN_THRESH    = int(CFG["image_contract"]["mask_binarization_threshold"])

# Training Config (locked protocol across versions for apples-to-apples comparison)
TRAIN_SIZE    = 256
EPOCHS        = 65
WARMUP_EPOCHS = 3
BATCH_SIZE    = 16
LR            = 3e-4
WEIGHT_DECAY  = 1e-4
SCREEN_SEED   = 42
FINAL_SEEDS   = [42, 102, 202]
CORAL_WEIGHT  = 0.35
CLS_NAMES     = ["C0", "C1", "C2", "C3", "C4+"]
NUM_CLASSES   = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = (DEVICE.type == "cuda")
NUM_WORKERS = 2 if DEVICE.type == "cuda" else 0

print("=" * 80)
print(f"STAGE 2: VISUAL TRAINING PIPELINE | VERSION = {IMG_VER} | DEVICE = {DEVICE}")
print("=" * 80)
if DEVICE.type != "cuda":
    print("! WARNING: GPU not detected! Switch Colab Runtime -> GPU (T4) for fast training.")
    print("! Proceeding on CPU would be very slow — aborting to protect session.")
    raise RuntimeError("CUDA GPU required for Stage 2. Enable T4 GPU and re-run this cell.")
print(f"  - GPU: {torch.cuda.get_device_name(0)} | AMP={USE_AMP} | Epochs={EPOCHS} | Batch={BATCH_SIZE} | Seeds={FINAL_SEEDS}")

# Verify Stage 1 manifest & unpack local dataset cache if missing
assert MANIFEST_CSV.exists() and AUDIT_JSON.exists(), "Run Stage 1 first!"
with open(AUDIT_JSON, "r", encoding="utf-8") as f:
    AUDIT = json.load(f)
DATASET_SHA256 = AUDIT["dataset_sha256"]

if not (LOCAL_ROOT / "dataset_index.csv").exists():
    assert TAR_PATH.exists(), f"Missing immutable bundle: {TAR_PATH}"
    print(f"  - Extracting {TAR_PATH.name} -> {LOCAL_ROOT} ...")
    if LOCAL_ROOT.exists():
        shutil.rmtree(LOCAL_ROOT)
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_PATH, "r") as tf:
        try:
            tf.extractall(LOCAL_ROOT, filter="data")
        except TypeError:
            tf.extractall(LOCAL_ROOT)

# Resolve active root (handles optional nested dir inside tar)
ACTIVE_ROOT = next(LOCAL_ROOT.rglob("dataset_index.csv")).parent
df_man = pd.read_csv(MANIFEST_CSV)
df_man["split"] = df_man["split"].str.lower().str.strip()
print(f"  - Loaded manifest: n={len(df_man)} | splits={df_man['split'].value_counts().to_dict()}")
print(f"  - Verified dataset_sha256: {DATASET_SHA256[:16]}...")

# ------------------------------------------------------------------------------
# 2) Determinism, Severity Utilities & Dataset with Physically Valid Augmentations
# ------------------------------------------------------------------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id: int):
    ws = torch.initial_seed() % (2**32)
    np.random.seed(ws)
    random.seed(ws)

def severity_to_idx(s_pct: float) -> int:
    if s_pct <= 0.0:    return 0
    elif s_pct <= 10.0: return 1
    elif s_pct <= 20.0: return 2
    elif s_pct <= 30.0: return 3
    else:               return 4

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class PLBMultiTaskDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, train: bool = False, img_size: int = 256):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.train = train
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def _augment(self, img: np.ndarray, lf: np.ndarray, ls: np.ndarray):
        # Exact lossless dihedral symmetries (ratio-preserving)
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            lf  = np.ascontiguousarray(lf[:, ::-1])
            ls  = np.ascontiguousarray(ls[:, ::-1])
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :])
            lf  = np.ascontiguousarray(lf[::-1, :])
            ls  = np.ascontiguousarray(ls[::-1, :])
        k90 = random.randint(0, 3)
        if k90 > 0:
            img = np.ascontiguousarray(np.rot90(img, k90))
            lf  = np.ascontiguousarray(np.rot90(lf, k90))
            ls  = np.ascontiguousarray(np.rot90(ls, k90))

        # Mild affine perturbation (preserves full leaf context)
        if random.random() < 0.6:
            h, w = img.shape[:2]
            angle = random.uniform(-15.0, 15.0)
            scale = random.uniform(0.90, 1.10)
            tx = random.uniform(-0.05, 0.05) * w
            ty = random.uniform(-0.05, 0.05) * h
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            lf  = cv2.warpAffine(lf,  M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ls  = cv2.warpAffine(ls,  M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Mild photometric jitter (keeps necrotic blight hue faithful)
        if random.random() < 0.7:
            img_f = img.astype(np.float32)
            alpha = random.uniform(0.88, 1.12)   # contrast
            beta  = random.uniform(-14.0, 14.0)  # brightness
            img_f = np.clip(img_f * alpha + beta, 0, 255)
            # subtle per-channel gain
            gain = np.array([random.uniform(0.95, 1.05) for _ in range(3)], dtype=np.float32)
            img = np.clip(img_f * gain[None, None, :], 0, 255).astype(np.uint8)
        return img, lf, ls

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(self.root / row["rgb_rel"]) as im_rgb:
            img = np.asarray(im_rgb.convert("RGB"), dtype=np.uint8)
        with Image.open(self.root / row["leaf_rel"]) as im_lf:
            lf_raw = np.asarray(im_lf.convert("L"), dtype=np.uint8)
        with Image.open(self.root / row["lesion_rel"]) as im_ls:
            ls_raw = np.asarray(im_ls.convert("L"), dtype=np.uint8)

        H_orig, W_orig = img.shape[:2]
        lf_bin = ((lf_raw > BIN_THRESH) if lf_raw.max() > 1 else (lf_raw > 0)).astype(np.uint8)
        ls_bin = ((ls_raw > BIN_THRESH) if ls_raw.max() > 1 else (ls_raw > 0)).astype(np.uint8)
        # Ground-truth lesion strictly inside leaf (matches exact S_GT definition)
        ls_in_leaf = (ls_bin & lf_bin).astype(np.uint8)

        if self.train:
            if (H_orig, W_orig) != (self.img_size, self.img_size):
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                lf_bin = cv2.resize(lf_bin, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
                ls_in_leaf = cv2.resize(ls_in_leaf, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            img, lf_bin, ls_in_leaf = self._augment(img, lf_bin, ls_in_leaf)
            # Recompute ordinal class strictly from augmented crop so CORAL target stays exact!
            lf_area = float(lf_bin.sum())
            s_aug = (100.0 * float((ls_in_leaf & lf_bin).sum()) / lf_area) if lf_area > 0 else 0.0
            y_cls = severity_to_idx(s_aug)
            img_t = ((img.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
            img_t = torch.from_numpy(img_t.transpose(2, 0, 1))
            masks_t = torch.from_numpy(np.stack([lf_bin, ls_in_leaf], axis=0).astype(np.float32))
            return img_t, masks_t, torch.tensor(y_cls, dtype=torch.long)
        else:
            # Resize input only; evaluate masks strictly against original-res GT in eval function!
            img_in = img if (H_orig, W_orig) == (self.img_size, self.img_size) else cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            img_t = ((img_in.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
            img_t = torch.from_numpy(img_t.transpose(2, 0, 1))
            return img_t, idx

# ------------------------------------------------------------------------------
# 3) Clean Zero-Dependency Multi-Task ResNet-34 U-Net (+ Exact Rank-Consistent CORAL)
# ------------------------------------------------------------------------------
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
    def __init__(self, use_coral: bool = False, num_classes: int = 5, pretrained: bool = True):
        super().__init__()
        self.use_coral = use_coral
        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        enc = tvm.resnet34(weights=weights)

        self.enc0 = nn.Sequential(enc.conv1, enc.bn1, enc.relu)   # 64,  H/2
        self.pool = enc.maxpool                                    # 64,  H/4
        self.enc1 = enc.layer1                                     # 64,  H/4
        self.enc2 = enc.layer2                                     # 128, H/8
        self.enc3 = enc.layer3                                     # 256, H/16
        self.enc4 = enc.layer4                                     # 512, H/32

        self.up4 = UpBlock(512, 256, 256, drop=0.05)
        self.up3 = UpBlock(256, 128, 128, drop=0.05)
        self.up2 = UpBlock(128,  64,  64)
        self.up1 = UpBlock( 64,  64,  48)
        self.final_up = nn.Sequential(
            ConvBNReLU(48, 32),
            nn.Conv2d(32, 2, kernel_size=1),  # ch0=leaf_logit, ch1=lesion_logit
        )

        if self.use_coral:
            # Exact rank-consistent CORAL (Cao, Mirjalili & Raschka 2020):
            # shared projection w^T h(x) + K-1 threshold biases b_0..b_{K-2}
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

        coral_logits = None
        if self.use_coral:
            gap = c5.mean(dim=(-2, -1))
            gmp = c5.amax(dim=(-2, -1))
            h = torch.cat([gap, gmp], dim=1)
            coral_logits = self.coral_mlp(h) + self.coral_bias[None, :]
        return seg_logits, coral_logits

# ------------------------------------------------------------------------------
# 4) Losses, Metrics & Exact Original-Resolution + 4x Dihedral TTA Evaluation
# ------------------------------------------------------------------------------
def soft_dice_loss_batch(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    # Per-image Dice across all items
    dice_all = (2.0 * inter + smooth) / (denom + smooth)
    # Micro/batch Dice stabilizes small-lesion gradients across Healthy-heavy batches
    inter_b = (probs * targets).sum()
    denom_b = probs.sum() + targets.sum()
    dice_b = (2.0 * inter_b + smooth) / (denom_b + smooth)
    return 0.5 * (1.0 - dice_b) + 0.5 * (1.0 - dice_all.mean())

def compute_multitask_loss(seg_logits, masks_t, coral_logits=None, y_cls=None):
    lf_logits, ls_logits = seg_logits[:, 0], seg_logits[:, 1]
    lf_gt, ls_gt         = masks_t[:, 0], masks_t[:, 1]

    bce_lf  = F.binary_cross_entropy_with_logits(lf_logits, lf_gt)
    dice_lf = soft_dice_loss_batch(lf_logits, lf_gt)
    loss_lf = 0.5 * bce_lf + 0.5 * dice_lf

    bce_ls  = F.binary_cross_entropy_with_logits(ls_logits, ls_gt)
    probs_ls = torch.sigmoid(ls_logits)
    # Batch soft Dice (handles empty C0 leaves smoothly without NaN/distortion)
    inter_b = (probs_ls * ls_gt).sum()
    denom_b = probs_ls.sum() + ls_gt.sum()
    dice_ls_b = 1.0 - (2.0 * inter_b + 1.0) / (denom_b + 1.0)
    # Per-image Dice strictly on diseased leaves in the batch (crisp C1/C2 gradients)
    gt_pos = (ls_gt.sum(dim=(1, 2)) > 0)
    if gt_pos.any():
        p_pos = probs_ls[gt_pos]
        g_pos = ls_gt[gt_pos]
        d_pos = (2.0 * (p_pos * g_pos).sum(dim=(1, 2)) + 1.0) / (p_pos.sum(dim=(1, 2)) + g_pos.sum(dim=(1, 2)) + 1.0)
        dice_ls_pos = 1.0 - d_pos.mean()
    else:
        dice_ls_pos = torch.tensor(0.0, device=seg_logits.device)
    loss_ls = 0.5 * bce_ls + 0.25 * dice_ls_b + 0.25 * dice_ls_pos

    loss_coral = torch.tensor(0.0, device=seg_logits.device)
    if coral_logits is not None and y_cls is not None:
        thresh = torch.arange(NUM_CLASSES - 1, device=seg_logits.device)[None, :]
        t_ord = (y_cls[:, None] > thresh).float()
        loss_coral = F.binary_cross_entropy_with_logits(coral_logits, t_ord)

    total = 0.40 * loss_lf + 0.60 * loss_ls + (CORAL_WEIGHT * loss_coral if coral_logits is not None else 0.0)
    return total, float(loss_lf.detach()), float(loss_ls.detach()), float(loss_coral.detach())

def coral_logits_to_probs_np(logits_row: np.ndarray) -> np.ndarray:
    q = 1.0 / (1.0 + np.exp(-np.clip(logits_row, -30, 30)))
    q = np.minimum.accumulate(q)  # enforce monotonic P(Y>0) >= P(Y>1) >= P(Y>2) >= P(Y>3)
    p = np.array([1.0 - q[0], q[0] - q[1], q[1] - q[2], q[2] - q[3], q[3]], dtype=np.float64)
    p = np.clip(p, 0.0, 1.0)
    s = p.sum()
    return p / s if s > 0 else np.ones(5) / 5.0

def load_gt_masks_orig(row) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(ACTIVE_ROOT / row["leaf_rel"]) as im_lf:
        lf_r = np.asarray(im_lf.convert("L"))
    with Image.open(ACTIVE_ROOT / row["lesion_rel"]) as im_ls:
        ls_r = np.asarray(im_ls.convert("L"))
    lf_b = (lf_r > BIN_THRESH) if lf_r.max() > 1 else (lf_r > 0)
    ls_b = ((ls_r > BIN_THRESH) if ls_r.max() > 1 else (ls_r > 0)) & lf_b
    return lf_b, ls_b

@torch.inference_mode()
def predict_df(models_list: list[nn.Module], df_sub: pd.DataFrame, use_tta: bool = True, batch_size: int = 32):
    """Evaluate 1 model or true pixel-level N-seed ensemble at original resolution."""
    for m in models_list:
        m.eval()
    ds = PLBMultiTaskDataset(df_sub, ACTIVE_ROOT, train=False, img_size=TRAIN_SIZE)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    use_coral = models_list[0].use_coral
    n_models = len(models_list)
    rows_out = []
    # Micro Dice accumulators
    lf_inter_tot = lf_sum_tot = ls_inter_tot = ls_sum_tot = 0.0

    # 4 dihedral views: (flip_h, flip_v)
    tta_specs = [(False, False), (True, False), (False, True), (True, True)] if use_tta else [(False, False)]

    for imgs_t, idxs_t in dl:
        imgs_t = imgs_t.to(DEVICE, non_blocking=True)
        B = imgs_t.shape[0]

        seg_prob_sum = torch.zeros((B, 2, TRAIN_SIZE, TRAIN_SIZE), dtype=torch.float32, device=DEVICE)
        # Per-view severities (for geometric + seed uncertainty estimation)
        view_sev_list = []
        seed_sev_sums = [torch.zeros((B,), dtype=torch.float32, device=DEVICE) for _ in range(n_models)]
        coral_logit_sum = torch.zeros((B, NUM_CLASSES - 1), dtype=torch.float32, device=DEVICE) if use_coral else None

        for m_i, model in enumerate(models_list):
            m_prob_sum = torch.zeros((B, 2, TRAIN_SIZE, TRAIN_SIZE), dtype=torch.float32, device=DEVICE)
            for fh, fv in tta_specs:
                x_v = imgs_t
                if fh: x_v = torch.flip(x_v, dims=[3])
                if fv: x_v = torch.flip(x_v, dims=[2])
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    seg_l, cor_l = model(x_v)
                    p_v = torch.sigmoid(seg_l).float()
                if fv: p_v = torch.flip(p_v, dims=[2])
                if fh: p_v = torch.flip(p_v, dims=[3])

                # Quick per-view clipped severity at TRAIN_SIZE for view-variance proxy
                lf_v = (p_v[:, 0] >= 0.5)
                ls_v = (p_v[:, 1] >= 0.5) & lf_v
                s_v = 100.0 * ls_v.sum(dim=(1, 2)).float() / lf_v.sum(dim=(1, 2)).clamp(min=1).float()
                view_sev_list.append(s_v.cpu().numpy())
                seed_sev_sums[m_i] += s_v / len(tta_specs)

                m_prob_sum += p_v / len(tta_specs)
                if use_coral and cor_l is not None:
                    coral_logit_sum += cor_l.float() / (n_models * len(tta_specs))
            seg_prob_sum += m_prob_sum / n_models

        seg_prob_np = seg_prob_sum.cpu().numpy()
        view_sev_mat = np.stack(view_sev_list, axis=1)  # (B, n_models * n_tta)
        seed_sev_mat = np.stack([t.cpu().numpy() for t in seed_sev_sums], axis=1)  # (B, n_models)
        coral_np = coral_logit_sum.cpu().numpy() if use_coral else None

        for b in range(B):
            row = df_sub.iloc[int(idxs_t[b])]
            lf_gt, ls_gt = load_gt_masks_orig(row)
            H_o, W_o = lf_gt.shape

            p_lf = seg_prob_np[b, 0]
            p_ls = seg_prob_np[b, 1]
            if (H_o, W_o) != (TRAIN_SIZE, TRAIN_SIZE):
                p_lf = cv2.resize(p_lf, (W_o, H_o), interpolation=cv2.INTER_LINEAR)
                p_ls = cv2.resize(p_ls, (W_o, H_o), interpolation=cv2.INTER_LINEAR)

            lf_pred = (p_lf >= 0.5)
            ls_raw_pred = (p_ls >= 0.5)
            ls_clip_pred = ls_raw_pred & lf_pred
            pred_spill_px = int((ls_raw_pred & (~lf_pred)).sum())

            lf_area_p = int(lf_pred.sum())
            ls_area_p = int(ls_clip_pred.sum())
            s_pred = float(100.0 * ls_area_p / lf_area_p) if lf_area_p > 0 else 0.0
            s_pred_unclip = float(100.0 * int(ls_raw_pred.sum()) / lf_area_p) if lf_area_p > 0 else 0.0

            # Soft & threshold-band severities (uncertainty proxies for Stage 3!)
            p_lf_sum = float(p_lf.sum())
            s_soft = float(100.0 * float((p_ls * p_lf).sum()) / p_lf_sum) if p_lf_sum > 1e-6 else 0.0
            s_lo_t065 = float(100.0 * int(((p_ls >= 0.65) & lf_pred).sum()) / max(lf_area_p, 1))
            s_hi_t035 = float(100.0 * int(((p_ls >= 0.35) & lf_pred).sum()) / max(lf_area_p, 1))

            if lf_area_p > 0:
                p_ls_in = p_ls[lf_pred]
                ls_max_p = float(p_ls_in.max())
                ls_mean_p = float(p_ls_in.mean())
            else:
                ls_max_p = ls_mean_p = 0.0

            # Dice metrics
            lf_i = float((lf_pred & lf_gt).sum())
            lf_d_sum = float(lf_pred.sum() + lf_gt.sum())
            lf_dice = (2.0 * lf_i / lf_d_sum) if lf_d_sum > 0 else 1.0

            ls_i = float((ls_clip_pred & ls_gt).sum())
            ls_d_sum = float(ls_clip_pred.sum() + ls_gt.sum())
            ls_dice_empty1 = (2.0 * ls_i / ls_d_sum) if ls_d_sum > 0 else 1.0
            ls_dice_empty0 = (2.0 * ls_i / ls_d_sum) if ls_gt.sum() > 0 else 0.0
            ls_dice_dis = (2.0 * ls_i / ls_d_sum) if ls_gt.sum() > 0 else np.nan

            lf_inter_tot += lf_i; lf_sum_tot += lf_d_sum
            ls_inter_tot += ls_i; ls_sum_tot += ls_d_sum

            pred_idx_seg = severity_to_idx(s_pred)

            rec = {
                "image_id": str(row["image_id"]),
                "split": str(row["split"]),
                "s_gt": float(row["s_gt"]),
                "severity_class": str(row["severity_class"]),
                "severity_idx": int(row["severity_idx"]),
                "near_boundary": bool(row["near_boundary"]),
                "gt_diseased": bool(ls_gt.sum() > 0),
                "leaf_area_pred_px": lf_area_p,
                "lesion_area_pred_px": ls_area_p,
                "pred_spillover_px": pred_spill_px,
                "leaf_dice": lf_dice,
                "lesion_dice_empty1": ls_dice_empty1,
                "lesion_dice_empty0": ls_dice_empty0,
                "lesion_dice_diseased": ls_dice_dis,
                "s_pred": s_pred,
                "s_pred_unclip": s_pred_unclip,
                "s_soft": s_soft,
                "s_lo_t065": s_lo_t065,
                "s_hi_t035": s_hi_t035,
                "s_tta_mean": float(view_sev_mat[b].mean()),
                "s_tta_std": float(view_sev_mat[b].std(ddof=0)),
                "s_seed_std": float(seed_sev_mat[b].std(ddof=0)) if n_models > 1 else 0.0,
                "lesion_max_prob_in_leaf": ls_max_p,
                "lesion_mean_prob_in_leaf": ls_mean_p,
                "seg_pred_idx": int(pred_idx_seg),
                "seg_pred_cls": CLS_NAMES[pred_idx_seg],
            }

            if use_coral and coral_np is not None:
                lg = coral_np[b]
                cp = coral_logits_to_probs_np(lg)
                c_idx = int(np.argmax(cp))
                for k in range(4):
                    rec[f"coral_logit_{k}"] = float(lg[k])
                for k in range(5):
                    rec[f"coral_p_c{k}"] = float(cp[k])
                rec["coral_pred_idx"] = c_idx
                rec["coral_pred_cls"] = CLS_NAMES[c_idx]
            else:
                for k in range(4):
                    rec[f"coral_logit_{k}"] = np.nan
                for k in range(5):
                    rec[f"coral_p_c{k}"] = np.nan
                rec["coral_pred_idx"] = -1
                rec["coral_pred_cls"] = ""

            rows_out.append(rec)

    df_p = pd.DataFrame(rows_out)
    micro_lf = (2.0 * lf_inter_tot / lf_sum_tot) if lf_sum_tot > 0 else 1.0
    micro_ls = (2.0 * ls_inter_tot / ls_sum_tot) if ls_sum_tot > 0 else 1.0
    return df_p, micro_lf, micro_ls

def summarize_preds(df_p: pd.DataFrame, pred_col: str, micro_lf: float, micro_ls: float) -> dict:
    yt = df_p["severity_idx"].to_numpy(dtype=int)
    yp = df_p[pred_col].to_numpy(dtype=int)
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=[0, 1, 2, 3, 4]))
    ord_mae = float(np.mean(np.abs(yt - yp)))
    mf1 = float(f1_score(yt, yp, average="macro", labels=[0, 1, 2, 3, 4], zero_division=0))
    acc = float(np.mean(yt == yp))
    sev_mae = float(np.mean(np.abs(df_p["s_gt"].values - df_p["s_pred"].values)))
    lf_dice = float(df_p["leaf_dice"].mean())
    ls_dis = float(df_p.loc[df_p["gt_diseased"], "lesion_dice_diseased"].mean()) if df_p["gt_diseased"].any() else np.nan
    ls_all1 = float(df_p["lesion_dice_empty1"].mean())
    ls_all0 = float(df_p["lesion_dice_empty0"].mean())
    healthy_df = df_p[~df_p["gt_diseased"]]
    h_fp_pct = float(100.0 * (healthy_df["lesion_area_pred_px"] > 0).mean()) if len(healthy_df) > 0 else 0.0
    return {
        "n": int(len(df_p)),
        "QWK": round(qwk, 4),
        "ordinal_MAE": round(ord_mae, 4),
        "macro_F1": round(mf1, 4),
        "acc": round(acc, 4),
        "severity_MAE_pct": round(sev_mae, 4),
        "leaf_Dice": round(lf_dice, 4),
        "lesion_Dice_diseased": round(ls_dis, 4),
        "lesion_Dice_all_empty1": round(ls_all1, 4),
        "lesion_Dice_all_empty0_legacy": round(ls_all0, 4),
        "micro_lesion_Dice": round(float(micro_ls), 4),
        "healthy_FP_rate_pct": round(h_fp_pct, 2),
    }

# ------------------------------------------------------------------------------
# 5) Resumable Single-Run Trainer (Strictly Val-Only Checkpointing!)
# ------------------------------------------------------------------------------
df_tr = df_man[df_man["split"] == "train"].reset_index(drop=True)
df_va = df_man[df_man["split"] == "valid"].reset_index(drop=True)
df_te = df_man[df_man["split"] == "test"].reset_index(drop=True)

def train_one_run(arch_name: str, use_coral: bool, seed: int) -> dict:
    run_dir = MODELS_DIR / f"{arch_name}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    done_path = run_dir / "done.json"

    if done_path.exists() and ckpt_path.exists():
        info = json.loads(done_path.read_text(encoding="utf-8"))
        if info.get("dataset_sha256") == DATASET_SHA256:
            print(f"  [SKIP] {arch_name}_s{seed} already complete (dataset_sha256 match). Best Val ep={info['best_epoch']}, QWK={info['val_metrics']['QWK']:.4f}, DisDice={info['val_metrics']['lesion_Dice_diseased']:.4f}")
            return info

    print(f"\n  [TRAIN] {arch_name}_s{seed} (use_coral={use_coral}, epochs={EPOCHS}) ...")
    t0 = time.time()
    seed_everything(seed)

    ds_tr = PLBMultiTaskDataset(df_tr, ACTIVE_ROOT, train=True, img_size=TRAIN_SIZE)
    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(
        ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=True, worker_init_fn=seed_worker, generator=g,
    )

    model = MultiTaskUNetResNet34(use_coral=use_coral, num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    def lr_lambda(ep):
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(max(WARMUP_EPOCHS, 1))
        prog = (ep - WARMUP_EPOCHS) / float(max(EPOCHS - WARMUP_EPOCHS, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1e9
    best_epoch = -1
    hist = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_l = lf_l = ls_l = co_l = 0.0
        n_steps = 0
        for imgs_t, masks_t, y_t in dl_tr:
            imgs_t = imgs_t.to(DEVICE, non_blocking=True)
            masks_t = masks_t.to(DEVICE, non_blocking=True)
            y_t = y_t.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                seg_out, cor_out = model(imgs_t)
                loss, l_lf, l_ls, l_co = compute_multitask_loss(seg_out, masks_t, cor_out, y_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            tot_l += float(loss.detach())
            lf_l += l_lf; ls_l += l_ls; co_l += l_co
            n_steps += 1
        scheduler.step()

        # Fast Val eval every 2 epochs (and every epoch in final 15 epochs + ep 1)
        do_eval = (ep == 1) or (ep % 2 == 0) or (ep >= EPOCHS - 15)
        if do_eval:
            va_df, va_mlf, va_mls = predict_df([model], df_va, use_tta=False, batch_size=32)
            m_seg = summarize_preds(va_df, "seg_pred_idx", va_mlf, va_mls)
            # Smooth continuous checkpoint criterion (avoids jagged discrete QWK overfitting on n=107)
            sel_score = 0.25 * m_seg["leaf_Dice"] + 0.75 * m_seg["lesion_Dice_diseased"] - 0.002 * m_seg["healthy_FP_rate_pct"]
            if use_coral:
                m_cor = summarize_preds(va_df, "coral_pred_idx", va_mlf, va_mls)
                sel_score += 0.05 * m_cor["QWK"]
            else:
                m_cor = None

            hist.append({
                "epoch": ep,
                "lr": round(optimizer.param_groups[0]["lr"], 7),
                "train_loss": round(tot_l / max(n_steps, 1), 5),
                "train_lf_loss": round(lf_l / max(n_steps, 1), 5),
                "train_ls_loss": round(ls_l / max(n_steps, 1), 5),
                "train_coral_loss": round(co_l / max(n_steps, 1), 5),
                "val_leaf_dice": m_seg["leaf_Dice"],
                "val_lesion_dice_dis": m_seg["lesion_Dice_diseased"],
                "val_healthy_fp_pct": m_seg["healthy_FP_rate_pct"],
                "val_seg_qwk": m_seg["QWK"],
                "val_seg_sev_mae": m_seg["severity_MAE_pct"],
                "val_coral_qwk": m_cor["QWK"] if m_cor else np.nan,
                "sel_score": round(float(sel_score), 5),
            })

            if sel_score > best_score:
                best_score = sel_score
                best_epoch = ep
                torch.save(model.state_dict(), ckpt_path)

            if ep == 1 or ep % 10 == 0 or ep == EPOCHS:
                cor_str = f" | CORAL_QWK={m_cor['QWK']:.4f}" if m_cor else ""
                print(f"    ep {ep:02d}/{EPOCHS} | loss={tot_l/n_steps:.4f} | Val LfD={m_seg['leaf_Dice']:.4f} LsD(dis)={m_seg['lesion_Dice_diseased']:.4f} HFP={m_seg['healthy_FP_rate_pct']:.1f}% | SegQWK={m_seg['QWK']:.4f} MAE={m_seg['severity_MAE_pct']:.3f}%{cor_str}")

    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

    # Reload best checkpoint and evaluate with 4x TTA on Valid (and read-only diagnostic Test)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    va_df, va_mlf, va_mls = predict_df([model], df_va, use_tta=True, batch_size=32)
    te_df, te_mlf, te_mls = predict_df([model], df_te, use_tta=True, batch_size=32)

    val_seg_m = summarize_preds(va_df, "seg_pred_idx", va_mlf, va_mls)
    te_seg_m  = summarize_preds(te_df, "seg_pred_idx", te_mlf, te_mls)
    val_cor_m = summarize_preds(va_df, "coral_pred_idx", va_mlf, va_mls) if use_coral else None
    te_cor_m  = summarize_preds(te_df, "coral_pred_idx", te_mlf, te_mls) if use_coral else None

    elapsed = time.time() - t0
    info = {
        "arch": arch_name,
        "use_coral": use_coral,
        "seed": seed,
        "image_version": IMG_VER,
        "dataset_sha256": DATASET_SHA256,
        "best_epoch": int(best_epoch),
        "best_sel_score": round(float(best_score), 5),
        "runtime_sec": round(elapsed, 1),
        "val_metrics": val_seg_m,
        "test_metrics_diag": te_seg_m,
        "val_coral_metrics": val_cor_m,
        "test_coral_metrics_diag": te_cor_m,
    }
    done_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  [DONE] {arch_name}_s{seed} in {elapsed:.1f}s | best_ep={best_epoch} | Val(TTA) QWK={val_seg_m['QWK']:.4f}, MacroF1={val_seg_m['macro_F1']:.4f}, MAE={val_seg_m['severity_MAE_pct']:.3f}%, DisDice={val_seg_m['lesion_Dice_diseased']:.4f}")

    del model, optimizer, scaler, scheduler, dl_tr, ds_tr
    gc.collect()
    torch.cuda.empty_cache()
    return info

# ------------------------------------------------------------------------------
# 6) Screen Round (Seed 42): V1_SegOnly vs V2_SegCORAL -> Strict Val-Only Winner
# ------------------------------------------------------------------------------
print("\n[1/4] Screen Round (Seed 42): V1_SegOnly vs V2_SegCORAL ...")
info_v1 = train_one_run("V1_SegOnly",  use_coral=False, seed=SCREEN_SEED)
info_v2 = train_one_run("V2_SegCORAL", use_coral=True,  seed=SCREEN_SEED)

screen_rows = [
    {"model": "V1_SegOnly_seg_head",    "split": "valid", **info_v1["val_metrics"]},
    {"model": "V1_SegOnly_seg_head",    "split": "test",  **info_v1["test_metrics_diag"]},
    {"model": "V2_SegCORAL_seg_head",   "split": "valid", **info_v2["val_metrics"]},
    {"model": "V2_SegCORAL_seg_head",   "split": "test",  **info_v2["test_metrics_diag"]},
    {"model": "V2_SegCORAL_coral_head", "split": "valid", **info_v2["val_coral_metrics"]},
    {"model": "V2_SegCORAL_coral_head", "split": "test",  **info_v2["test_coral_metrics_diag"]},
]
df_screen = pd.DataFrame(screen_rows)
df_screen.to_csv(VIS_DIR / "screen_comparison.csv", index=False)

print("\nScreen Round Summary (4x Dihedral TTA, Original Resolution):")
print(df_screen[["model", "split", "QWK", "ordinal_MAE", "macro_F1", "severity_MAE_pct", "leaf_Dice", "lesion_Dice_diseased", "lesion_Dice_all_empty1", "healthy_FP_rate_pct"]].to_string(index=False))

# Strict Val-only selection rule: maximize (QWK, -ordinal_MAE, macro_F1, -severity_MAE_pct)
def rank_key(m: dict):
    return (m["QWK"], -m["ordinal_MAE"], m["macro_F1"], -m["severity_MAE_pct"])

k_v1_seg = rank_key(info_v1["val_metrics"])
k_v2_seg = rank_key(info_v2["val_metrics"])
k_v2_cor = rank_key(info_v2["val_coral_metrics"])

best_v2_head = "coral_head" if k_v2_cor > k_v2_seg else "seg_head"
best_v2_key  = max(k_v2_seg, k_v2_cor)

if best_v2_key > k_v1_seg:
    WINNER_ARCH, WINNER_CORAL, WINNER_PRIMARY_HEAD = "V2_SegCORAL", True, best_v2_head
else:
    WINNER_ARCH, WINNER_CORAL, WINNER_PRIMARY_HEAD = "V1_SegOnly", False, "seg_head"

print(f"\n[2/4] STRICT VAL-ONLY WINNER -> {WINNER_ARCH} (primary_head={WINNER_PRIMARY_HEAD}) | V1_seg={k_v1_seg} vs V2_best={best_v2_key}")

# ------------------------------------------------------------------------------
# 7) Full 3-Seed Training of Winner (reuses Seed 42!)
# ------------------------------------------------------------------------------
print(f"\n[3/4] Running 3-Seed Winner Suite ({WINNER_ARCH}, seeds={FINAL_SEEDS}) ...")
seed_infos = []
for s in FINAL_SEEDS:
    seed_infos.append(train_one_run(WINNER_ARCH, use_coral=WINNER_CORAL, seed=s))

# Load all 3 winner checkpoints for per-seed + TRUE pixel-level 3-seed ensemble export
loaded_models = []
for s in FINAL_SEEDS:
    m = MultiTaskUNetResNet34(use_coral=WINNER_CORAL, num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    m.load_state_dict(torch.load(MODELS_DIR / f"{WINNER_ARCH}_s{s}" / "best.pt", map_location=DEVICE, weights_only=True))
    m.eval()
    loaded_models.append(m)

print("\n[4/4] Exporting Per-Seed & True Pixel-Level 3-Seed Ensemble Predictions (TTA=4x) ...")
all_pred_dfs = []
primary_col = "coral_pred_idx" if (WINNER_CORAL and WINNER_PRIMARY_HEAD == "coral_head") else "seg_pred_idx"

per_seed_summary_rows = []
for s, m in zip(FINAL_SEEDS, loaded_models):
    for sp_name, sp_df in [("valid", df_va), ("test", df_te)]:
        p_df, mlf, mls = predict_df([m], sp_df, use_tta=True, batch_size=32)
        p_df["model_arch"] = WINNER_ARCH
        p_df["seed_tag"] = f"s{s}"
        p_df["in_sample_train"] = False
        all_pred_dfs.append(p_df)
        per_seed_summary_rows.append({"seed_tag": f"s{s}", "split": sp_name, **summarize_preds(p_df, primary_col, mlf, mls)})

# True Pixel-Level 3-Seed Ensemble (12 views/image: 3 seeds x 4 dihedral flips)
ens_summary_rows = []
ens_valid_df = ens_test_df = None
for sp_name, sp_df, is_tr in [("train", df_tr, True), ("valid", df_va, False), ("test", df_te, False)]:
    p_df, mlf, mls = predict_df(loaded_models, sp_df, use_tta=True, batch_size=32)
    p_df["model_arch"] = WINNER_ARCH
    p_df["seed_tag"] = "ensemble_3seed"
    p_df["in_sample_train"] = is_tr
    all_pred_dfs.append(p_df)
    if sp_name == "valid": ens_valid_df = p_df
    if sp_name == "test":  ens_test_df = p_df
    ens_summary_rows.append({"seed_tag": "ensemble_3seed", "split": sp_name, "in_sample": is_tr, **summarize_preds(p_df, primary_col, mlf, mls)})

# Also attach cross-seed std of s_pred onto ensemble rows explicitly from per-seed predictions
df_all_preds = pd.concat(all_pred_dfs, ignore_index=True)
preds_out_path = VIS_DIR / "visual_preds_raw.parquet"
df_all_preds.to_parquet(preds_out_path, index=False)

df_seed_sum = pd.DataFrame(per_seed_summary_rows + ens_summary_rows)
df_seed_sum.to_csv(VIS_DIR / "winner_3seed_summary.csv", index=False)

winner_info = {
    "image_version": IMG_VER,
    "dataset_sha256": DATASET_SHA256,
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "winner_arch": WINNER_ARCH,
    "use_coral": WINNER_CORAL,
    "primary_head": WINNER_PRIMARY_HEAD,
    "primary_pred_col": primary_col,
    "seeds": FINAL_SEEDS,
    "selection_rule": "Val-only lexicographic: (QWK, -ordinal_MAE, macro_F1, -severity_MAE_pct)",
    "train_config": {
        "train_size": TRAIN_SIZE, "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
        "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY, "coral_weight": CORAL_WEIGHT,
        "tta": "4x_dihedral",
    },
    "preds_parquet": str(preds_out_path),
    "ensemble_valid_metrics": ens_summary_rows[1],
    "ensemble_test_metrics": ens_summary_rows[2],
}
with open(VIS_DIR / "winner_info.json", "w", encoding="utf-8") as f:
    json.dump(winner_info, f, indent=2)

# Save quick diagnostic training curve plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for label, d_dir in [
    ("V1_SegOnly (s42)", MODELS_DIR / f"V1_SegOnly_s{SCREEN_SEED}"),
    ("V2_SegCORAL (s42)", MODELS_DIR / f"V2_SegCORAL_s{SCREEN_SEED}"),
]:
    h = pd.read_csv(d_dir / "history.csv")
    axes[0].plot(h["epoch"], h["train_loss"], label=label, lw=1.8)
    axes[1].plot(h["epoch"], h["val_lesion_dice_dis"], label=label, lw=1.8)
    axes[2].plot(h["epoch"], h["val_seg_qwk"], label=label, lw=1.8)
axes[0].set_title("Train Total Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
axes[1].set_title("Val Lesion Dice (Diseased Only)"); axes[1].set_xlabel("Epoch"); axes[1].legend()
axes[2].set_title("Val QWK (Seg Mask-to-Severity)"); axes[2].set_xlabel("Epoch"); axes[2].legend()
for ax in axes:
    ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(VIS_DIR / "stage2_training_curves.png", dpi=200)
plt.close(fig)

print("\nWinner 3-Seed + True Pixel-Level Ensemble Summary:")
print(df_seed_sum[["seed_tag", "split", "QWK", "ordinal_MAE", "macro_F1", "severity_MAE_pct", "leaf_Dice", "lesion_Dice_diseased", "micro_lesion_Dice", "healthy_FP_rate_pct"]].to_string(index=False))
print(f"\nSaved contract -> {preds_out_path} | shape={df_all_preds.shape}")
print(f"Saved winner info -> {VIS_DIR / 'winner_info.json'}")
print(f"\n[STAGE 2 COMPLETE — {IMG_VER} READY FOR STAGE 3 VISUAL CALIBRATION (EXP 2)]")

"""
# **`Stage 3 — Single-Cell Visual Calibration & Uncertainty Quantification (Exp 2)`**
"""

# ==============================================================================
# STAGE 3 (EXP 2): ZERO-INFLATED ORDINAL VISUAL CALIBRATION & UNCERTAINTY (1 CELL)
# ==============================================================================
import os
import json
import yaml
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1) Auto-Mount Drive & Load Central Config (Zero Hardcoded Dataset Versions)
# ------------------------------------------------------------------------------
try:
    from google.colab import drive
    MYDRIVE = Path("/content/drive/MyDrive")
    if not MYDRIVE.exists() or not any(MYDRIVE.iterdir()):
        drive.mount("/content/drive")
except ImportError:
    MYDRIVE = Path("/content/drive/MyDrive")

WORKSPACE_ROOT = MYDRIVE / "2nd Phase PLB Workspace"
CFG_PATH       = WORKSPACE_ROOT / "pipeline_config.yaml"
if not CFG_PATH.exists():
    hits = list(WORKSPACE_ROOT.rglob("pipeline_config.yaml"))
    assert hits, f"pipeline_config.yaml not found in {WORKSPACE_ROOT}"
    CFG_PATH = hits[0]

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER     = CFG["active_image_version"]
RUN_VER_DIR = Path(CFG["paths"]["runs_root"]) / IMG_VER
VIS_DIR     = RUN_VER_DIR / "02_visual_models"
CAL_DIR     = RUN_VER_DIR / "03_calibration"
CAL_DIR.mkdir(parents=True, exist_ok=True)

RAW_PARQUET = VIS_DIR / "visual_preds_raw.parquet"
WINNER_JSON = VIS_DIR / "winner_info.json"
MANIFEST_CSV = RUN_VER_DIR / "01_manifest" / "image_manifest.csv"

assert RAW_PARQUET.exists() and WINNER_JSON.exists(), "Run Stage 2 first!"
WINNER_INFO = json.loads(WINNER_JSON.read_text(encoding="utf-8"))
df_raw = pd.read_parquet(RAW_PARQUET)
df_man = pd.read_csv(MANIFEST_CSV)

CLS_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
BOUNDS    = np.array([0.0, 10.0, 20.0, 30.0, np.inf], dtype=np.float64)
EPS_PROB  = 1e-9
T_DF      = 4.0

print("=" * 80)
print(f"STAGE 3 (EXP 2): VISUAL CALIBRATION & UNCERTAINTY | VERSION = {IMG_VER}")
print("=" * 80)
print(f"  - Stage 2 winner: {WINNER_INFO['winner_arch']} (primary_head={WINNER_INFO['primary_head']})")
print(f"  - Dataset SHA256: {WINNER_INFO['dataset_sha256'][:16]}...")

# Extract ensemble_3seed slice & engineer inference-time uncertainty proxies
df_ens = df_raw[df_raw["seed_tag"] == "ensemble_3seed"].copy().reset_index(drop=True)
df_ens["split"] = df_ens["split"].str.lower().str.strip()
df_ens["u_thresh"] = np.maximum(0.0, 0.5 * (df_ens["s_hi_t035"].values - df_ens["s_lo_t065"].values))
df_ens["u_ens"]    = np.sqrt(df_ens["s_seed_std"].values**2 + df_ens["s_tta_std"].values**2)
df_ens["pred_bdist_pp"] = np.where(
    df_ens["s_pred"].values <= 0.0,
    np.nan,
    np.minimum.reduce([
        np.abs(df_ens["s_pred"].values - 10.0),
        np.abs(df_ens["s_pred"].values - 20.0),
        np.abs(df_ens["s_pred"].values - 30.0),
    ]),
)
df_ens["abs_err_s"] = np.abs(df_ens["s_gt"].values - df_ens["s_pred"].values)
df_ens["signed_err_s"] = df_ens["s_gt"].values - df_ens["s_pred"].values
df_ens["cls_err"] = (df_ens["seg_pred_idx"].values != df_ens["severity_idx"].values).astype(int)

df_tr = df_ens[df_ens["split"] == "train"].copy().reset_index(drop=True)
df_va = df_ens[df_ens["split"] == "valid"].copy().reset_index(drop=True)
df_te = df_ens[df_ens["split"] == "test"].copy().reset_index(drop=True)

print(f"  - Splits (ensemble_3seed): train={len(df_tr)} (in-sample, NOT used for fit), valid={len(df_va)}, test={len(df_te)}")
print(f"  - Valid errors: seg_cls_err={df_va['cls_err'].sum()}/{len(df_va)} | healthy_FP={int(((~df_va['gt_diseased']) & (df_va['s_pred']>0)).sum())} | diseased_FN={int((df_va['gt_diseased'] & (df_va['s_pred']==0)).sum())}")
print(f"  - Valid diseased residual (s_gt - s_pred): mean={df_va.loc[df_va['gt_diseased'], 'signed_err_s'].mean():.3f}%, median={df_va.loc[df_va['gt_diseased'], 'signed_err_s'].median():.3f}%, MAE={df_va.loc[df_va['gt_diseased'], 'abs_err_s'].mean():.3f}%, max|e|={df_va.loc[df_va['gt_diseased'], 'abs_err_s'].max():.3f}%")

# Print per-seed Stage 2 mean +/- SD summary for quick paper reference
df_seeds = df_raw[df_raw["seed_tag"].isin([f"s{s}" for s in WINNER_INFO["seeds"]])].copy()
seed_stats = []
for sp in ["valid", "test"]:
    q_l, o_l, f_l, m_l, ld_l, hd_l = [], [], [], [], [], []
    for st in sorted(df_seeds["seed_tag"].unique()):
        sub = df_seeds[(df_seeds["seed_tag"] == st) & (df_seeds["split"] == sp)]
        yt, yp = sub["severity_idx"].values, sub["seg_pred_idx"].values
        q_l.append(cohen_kappa_score(yt, yp, weights="quadratic", labels=[0,1,2,3,4]))
        o_l.append(np.mean(np.abs(yt - yp)))
        f_l.append(f1_score(yt, yp, average="macro", labels=[0,1,2,3,4], zero_division=0))
        m_l.append(np.mean(np.abs(sub["s_gt"].values - sub["s_pred"].values)))
        ld_l.append(sub["leaf_dice"].mean())
        hd_l.append(sub.loc[sub["gt_diseased"], "lesion_dice_diseased"].mean())
    seed_stats.append({
        "split": sp,
        "QWK": f"{np.mean(q_l):.4f} +/- {np.std(q_l, ddof=1):.4f}",
        "ord_MAE": f"{np.mean(o_l):.4f} +/- {np.std(o_l, ddof=1):.4f}",
        "macro_F1": f"{np.mean(f_l):.4f} +/- {np.std(f_l, ddof=1):.4f}",
        "sev_MAE%": f"{np.mean(m_l):.4f} +/- {np.std(m_l, ddof=1):.4f}",
        "leaf_Dice": f"{np.mean(ld_l):.4f} +/- {np.std(ld_l, ddof=1):.4f}",
        "lesion_Dice_dis": f"{np.mean(hd_l):.4f} +/- {np.std(hd_l, ddof=1):.4f}",
    })
print("\n  - Stage 2 Per-Seed (n=3) Mean +/- SD:")
print(pd.DataFrame(seed_stats).to_string(index=False))

# ------------------------------------------------------------------------------
# 2) Scoring Metrics (Strictly Proper + Ordinal + Calibration + Selective Risk)
# ------------------------------------------------------------------------------
def normalize_probs(P: np.ndarray, eps: float = EPS_PROB) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=np.float64), eps, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def compute_ece(P: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / len(y)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)

def compute_rps(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-sample Ranked Probability Score for K=5 ordered classes."""
    K = P.shape[1]
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = (np.arange(K - 1)[None, :] >= y[:, None]).astype(np.float64)
    return np.mean((cdf_p - cdf_y) ** 2, axis=1)

def compute_aurc(P: np.ndarray, y: np.ndarray) -> float:
    """Area Under Risk-Coverage curve ranked by max probability (lower is better)."""
    conf = P.max(axis=1)
    err  = (P.argmax(axis=1) != y).astype(np.float64)
    order = np.argsort(-conf)
    cum_err = np.cumsum(err[order])
    cov = np.arange(1, len(y) + 1)
    risk = cum_err / cov
    return float(np.mean(risk))

def eval_probs(P: np.ndarray, df_sub: pd.DataFrame) -> dict:
    P = normalize_probs(P)
    y = df_sub["severity_idx"].to_numpy(dtype=int)
    yp = P.argmax(axis=1)
    nll_vec   = -np.log(P[np.arange(len(y)), y])
    y_oh      = np.eye(5, dtype=np.float64)[y]
    brier_vec = np.sum((P - y_oh) ** 2, axis=1)
    rps_vec   = compute_rps(P, y)

    nb = df_sub["near_boundary"].to_numpy(dtype=bool)
    return {
        "n": int(len(y)),
        "NLL": round(float(nll_vec.mean()), 5),
        "Brier": round(float(brier_vec.mean()), 5),
        "RPS": round(float(rps_vec.mean()), 5),
        "ECE_10": round(compute_ece(P, y, 10), 5),
        "AURC": round(compute_aurc(P, y), 5),
        "QWK": round(float(cohen_kappa_score(y, yp, weights="quadratic", labels=[0,1,2,3,4])), 4),
        "ord_MAE": round(float(np.mean(np.abs(y - yp))), 4),
        "macro_F1": round(float(f1_score(y, yp, average="macro", labels=[0,1,2,3,4], zero_division=0)), 4),
        "acc": round(float(np.mean(y == yp)), 4),
        "mean_conf": round(float(P.max(axis=1).mean()), 4),
        "NB_NLL": round(float(nll_vec[nb].mean()), 5) if nb.any() else np.nan,
        "NB_RPS": round(float(rps_vec[nb].mean()), 5) if nb.any() else np.nan,
    }

def paired_bootstrap_ci(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    """CI for mean(vals_a - vals_b); negative means A has lower loss than B."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

# ------------------------------------------------------------------------------
# 3) Zero-Inflated Hurdle Models + Conditional Truncated Ordinal Families
# ------------------------------------------------------------------------------
def fit_hurdle_jeffreys(df_fit: pd.DataFrame, prior_ab=(0.5, 0.5)) -> dict:
    """Empirical Bayes Beta-Binomial disease presence gate P(S_GT > 0 | s_pred > 0)."""
    a, b = prior_ab
    s_pos = df_fit["s_pred"].values > 0.0
    z     = df_fit["gt_diseased"].values.astype(int)
    n0 = int((~s_pos).sum()); k0 = int(z[~s_pos].sum())
    n1 = int(s_pos.sum());    k1 = int(z[s_pos].sum())
    return {
        "kind": "jeffreys_step",
        "p_dis_when_spred0": float((k0 + a) / (n0 + a + b)),
        "p_dis_when_spredpos": float((k1 + a) / (n1 + a + b)),
    }

def predict_hurdle(h_params: dict, df_sub: pd.DataFrame) -> np.ndarray:
    if h_params["kind"] == "jeffreys_step":
        return np.where(df_sub["s_pred"].values > 0.0, h_params["p_dis_when_spredpos"], h_params["p_dis_when_spred0"])
    elif h_params["kind"] == "logit_maxp":
        x = df_sub["lesion_max_prob_in_leaf"].values
        logits = h_params["w"] * (x - 0.5) + h_params["b"]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    raise ValueError(h_params["kind"])

def fit_hurdle_logit_maxp(df_fit: pd.DataFrame, l2_w: float = 0.08) -> dict:
    """Mildly L2-regularized logistic hurdle on lesion_max_prob_in_leaf (handles separation)."""
    x = df_fit["lesion_max_prob_in_leaf"].values - 0.5
    z = df_fit["gt_diseased"].values.astype(np.float64)
    def nll(theta):
        log_w, b = theta
        w = np.exp(np.clip(log_w, -3, 3.0))
        lg = np.clip(w * x + b, -30, 30)
        loss = np.mean(np.logaddexp(0.0, lg) - z * lg)
        # Weak prior centered at slope~8, intercept~0 to prevent separation blow-up
        reg = l2_w * ((np.log(w) - np.log(8.0))**2 + 0.1 * b**2)
        return float(loss + reg)
    res = minimize(nll, x0=[np.log(8.0), 0.0], method="BFGS")
    w = float(np.exp(np.clip(res.x[0], -3, 3.0)))
    b = float(res.x[1])
    return {"kind": "logit_maxp", "w": w, "b": b}

def cond_probs_from_cdf(mu: np.ndarray, sig: np.ndarray, dist: str = "gauss") -> np.ndarray:
    """Truncate predictive severity CDF to (0, inf) and integrate over [0,10,20,30,inf]."""
    sig = np.clip(sig, 1e-3, 100.0)
    def cdf_fn(val):
        z = (val - mu) / sig
        return stats.norm.cdf(z) if dist == "gauss" else stats.t.cdf(z, df=T_DF)
    c0 = cdf_fn(0.0)
    denom = np.maximum(1.0 - c0, 1e-12)
    q1 = np.maximum(0.0, cdf_fn(10.0) - c0) / denom
    q2 = np.maximum(0.0, cdf_fn(20.0) - cdf_fn(10.0)) / denom
    q3 = np.maximum(0.0, cdf_fn(30.0) - cdf_fn(20.0)) / denom
    q4 = np.maximum(0.0, 1.0 - cdf_fn(30.0)) / denom
    Q = np.stack([q1, q2, q3, q4], axis=1)
    Q = np.clip(Q, 1e-12, 1.0)
    return Q / Q.sum(axis=1, keepdims=True)

def combine_hurdle_cond(p_dis: np.ndarray, Q: np.ndarray) -> np.ndarray:
    p_dis = np.clip(p_dis, EPS_PROB, 1.0 - EPS_PROB)[:, None]
    P = np.concatenate([1.0 - p_dis, p_dis * Q], axis=1)
    return normalize_probs(P)

# Parameterized conditional severity families
def compute_mu_sig(df_sub: pd.DataFrame, family: str, theta: np.ndarray):
    s = df_sub["s_pred"].values
    ut = df_sub["u_thresh"].values
    ue = df_sub["u_ens"].values
    if family == "homosced":
        sig0 = np.exp(np.clip(theta[0], -5.0, 4.0))
        return s, np.full_like(s, sig0, dtype=np.float64)
    elif family == "hetero_thresh":
        sig0 = np.exp(np.clip(theta[0], -5.0, 4.0))
        a    = np.exp(np.clip(theta[1], -6.0, 4.0))
        return s, np.sqrt(sig0**2 + (a * ut)**2)
    elif family == "hetero_combined":
        sig0 = np.exp(np.clip(theta[0], -5.0, 4.0))
        a    = np.exp(np.clip(theta[1], -6.0, 4.0))
        b    = np.exp(np.clip(theta[2], -6.0, 4.0))
        return s, np.sqrt(sig0**2 + (a * ut)**2 + (b * ue)**2)
    elif family == "hetero_prop":
        sig0 = np.exp(np.clip(theta[0], -5.0, 4.0))
        g    = np.exp(np.clip(theta[1], -6.0, 2.0))
        return s, np.sqrt(sig0**2 + (g * s)**2)
    elif family == "bias_homosced":
        bias = np.clip(theta[0], -5.0, 5.0)
        sig0 = np.exp(np.clip(theta[1], -5.0, 4.0))
        return np.maximum(0.0, s + bias), np.full_like(s, sig0, dtype=np.float64)
    raise ValueError(family)

def fit_cond_family(df_fit: pd.DataFrame, family: str, dist: str = "gauss") -> np.ndarray:
    """Fit conditional diseased severity model strictly by minimizing diseased ordinal NLL (mildly regularized)."""
    sub = df_fit[df_fit["gt_diseased"]].copy()
    yk = sub["severity_idx"].to_numpy(dtype=int) - 1  # 0..3 for C1..C4+
    x0_map = {
        "homosced":        [np.log(1.0)],
        "hetero_thresh":   [np.log(0.6), np.log(1.0)],
        "hetero_combined": [np.log(0.5), np.log(0.8), np.log(0.5)],
        "hetero_prop":     [np.log(0.5), np.log(0.05)],
        "bias_homosced":   [0.0, np.log(1.0)],
    }
    def obj(theta):
        mu, sig = compute_mu_sig(sub, family, theta)
        Q = cond_probs_from_cdf(mu, sig, dist=dist)
        nll = -np.log(Q[np.arange(len(yk)), yk]).mean()
        # Very mild ridge keeps scale/weight parameters well-behaved on n~56 diseased valid leaves
        reg = 1e-3 * float(np.sum(np.square(theta)))
        return float(nll + reg)
    res = minimize(obj, x0=np.array(x0_map[family], dtype=np.float64), method="Nelder-Mead",
                   options={"maxiter": 1000, "xatol": 1e-5, "fatol": 1e-6})
    return res.x

# Baseline: CORAL temperature scaling
def fit_coral_temp(df_fit: pd.DataFrame) -> float:
    lg_cols = [f"coral_logit_{k}" for k in range(4)]
    L = df_fit[lg_cols].to_numpy(dtype=np.float64)
    y = df_fit["severity_idx"].to_numpy(dtype=int)
    if np.isnan(L).any():
        return 1.0
    def coral_p(T):
        q = 1.0 / (1.0 + np.exp(-np.clip(L / T, -30, 30)))
        q = np.minimum.accumulate(q, axis=1)
        P = np.stack([1 - q[:,0], q[:,0]-q[:,1], q[:,1]-q[:,2], q[:,2]-q[:,3], q[:,3]], axis=1)
        return normalize_probs(P, eps=1e-9)
    def obj(log_T):
        T = float(np.exp(np.clip(log_T[0], -2.0, 3.0)))
        P = coral_p(T)
        return float(-np.log(P[np.arange(len(y)), y]).mean())
    res = minimize(obj, x0=[0.0], method="Nelder-Mead")
    return float(np.exp(np.clip(res.x[0], -2.0, 3.0)))

def pred_coral_temp(df_sub: pd.DataFrame, T: float) -> np.ndarray:
    lg_cols = [f"coral_logit_{k}" for k in range(4)]
    L = df_sub[lg_cols].to_numpy(dtype=np.float64)
    q = 1.0 / (1.0 + np.exp(-np.clip(L / T, -30, 30)))
    q = np.minimum.accumulate(q, axis=1)
    P = np.stack([1 - q[:,0], q[:,0]-q[:,1], q[:,1]-q[:,2], q[:,2]-q[:,3], q[:,3]], axis=1)
    return normalize_probs(P, eps=1e-9)

def pred_hard_baseline(df_sub: pd.DataFrame, eps: float = 1e-3) -> np.ndarray:
    P = np.full((len(df_sub), 5), eps / 4.0, dtype=np.float64)
    yp = df_sub["seg_pred_idx"].to_numpy(dtype=int)
    P[np.arange(len(df_sub)), yp] = 1.0 - eps
    return normalize_probs(P)

# ------------------------------------------------------------------------------
# 4) Step A: Compare Hurdle Gate (Valid LOO Binary NLL)
# ------------------------------------------------------------------------------
print("\n[1/4] Selecting Zero-Inflated Hurdle Gate via Valid LOO-CV ...")
hurdle_oof = {"jeffreys_step": np.zeros(len(df_va)), "logit_maxp": np.zeros(len(df_va))}
z_va = df_va["gt_diseased"].values.astype(np.float64)
for i in range(len(df_va)):
    df_in = df_va.drop(index=i)
    row_out = df_va.iloc[[i]]
    h1 = fit_hurdle_jeffreys(df_in)
    h2 = fit_hurdle_logit_maxp(df_in)
    hurdle_oof["jeffreys_step"][i] = predict_hurdle(h1, row_out)[0]
    hurdle_oof["logit_maxp"][i]    = predict_hurdle(h2, row_out)[0]

h_scores = {}
for name, p in hurdle_oof.items():
    p_c = np.clip(p, 1e-9, 1.0 - 1e-9)
    bnll = float(-np.mean(z_va * np.log(p_c) + (1.0 - z_va) * np.log(1.0 - p_c)))
    bbri = float(np.mean((z_va - p_c) ** 2))
    h_scores[name] = (bnll, bbri)
    print(f"  * {name:16s} | LOO Binary NLL={bnll:.5f} | Brier={bbri:.5f} | mean P(dis|healthy)={p_c[z_va==0].mean():.4f} | mean P(dis|diseased)={p_c[z_va==1].mean():.4f}")

BEST_HURDLE_KIND = min(h_scores, key=lambda k: h_scores[k][0])
print(f"  -> Selected hurdle gate (Val LOO): '{BEST_HURDLE_KIND}'")

def fit_best_hurdle(df_fit: pd.DataFrame) -> dict:
    return fit_hurdle_jeffreys(df_fit) if BEST_HURDLE_KIND == "jeffreys_step" else fit_hurdle_logit_maxp(df_fit)

# ------------------------------------------------------------------------------
# 5) Step B: Strict Valid LOO-CV Comparison of All Calibration Families
# ------------------------------------------------------------------------------
print("\n[2/4] Comparing Calibration Families via Strict Valid LOO-CV (n=107) ...")
HAS_CORAL = not df_va["coral_logit_0"].isna().all()

SPECS = [
    ("B0_Hard_OneHot_e1e3",        "baseline_hard", None,              None,      0),
]
if HAS_CORAL:
    SPECS.append(("B1_CORAL_TempScaled",   "baseline_coral", None,             None,      1))
SPECS += [
    ("M1_ZI_Homosced_Gauss",       "zi", "homosced",        "gauss",     1),
    ("M2_ZI_Homosced_StudentT4",   "zi", "homosced",        "student_t", 1),
    ("M3_ZI_HeteroThresh_Gauss",   "zi", "hetero_thresh",   "gauss",     2),
    ("M4_ZI_HeteroThresh_T4",      "zi", "hetero_thresh",   "student_t", 2),
    ("M5_ZI_HeteroCombined_Gauss", "zi", "hetero_combined", "gauss",     3),
    ("M6_ZI_HeteroProp_Gauss",     "zi", "hetero_prop",     "gauss",     2),
    ("M7_ZI_HeteroProp_T4",        "zi", "hetero_prop",     "student_t", 2),
    ("M8_ZI_BiasHomosced_Gauss",   "zi", "bias_homosced",   "gauss",     2),
]

loo_preds_map = {}
loo_rows = []
for mname, kind, fam, dist, dof in SPECS:
    if kind == "baseline_hard":
        P_oof = pred_hard_baseline(df_va, eps=1e-3)
    elif kind == "baseline_coral":
        P_oof = np.zeros((len(df_va), 5))
        for i in range(len(df_va)):
            T_i = fit_coral_temp(df_va.drop(index=i))
            P_oof[i] = pred_coral_temp(df_va.iloc[[i]], T_i)[0]
    else:
        P_oof = np.zeros((len(df_va), 5))
        for i in range(len(df_va)):
            df_in = df_va.drop(index=i)
            row_out = df_va.iloc[[i]]
            hp = fit_best_hurdle(df_in)
            th = fit_cond_family(df_in, fam, dist=dist)
            p_d = predict_hurdle(hp, row_out)
            mu, sig = compute_mu_sig(row_out, fam, th)
            Q = cond_probs_from_cdf(mu, sig, dist=dist)
            P_oof[i] = combine_hurdle_cond(p_d, Q)[0]
    loo_preds_map[mname] = P_oof
    met = eval_probs(P_oof, df_va)
    loo_rows.append({"model": mname, "dof_cond": dof, **met})

df_loo = pd.DataFrame(loo_rows)
df_loo.to_csv(CAL_DIR / "calibration_comparison_valid_loo.csv", index=False)
print(df_loo[["model", "dof_cond", "NLL", "Brier", "RPS", "ECE_10", "AURC", "QWK", "macro_F1", "NB_NLL"]].to_string(index=False))

# Strict Val-LOO winner selection (only among principled ZI models; tie-break RPS -> Brier -> fewer DOF)
zi_candidates = [r for r in loo_rows if r["model"].startswith("M")]
winner_row = min(zi_candidates, key=lambda r: (r["NLL"], r["RPS"], r["Brier"], r["dof_cond"]))
WIN_NAME = winner_row["model"]
WIN_SPEC = next(sp for sp in SPECS if sp[0] == WIN_NAME)
_, _, WIN_FAM, WIN_DIST, WIN_DOF = WIN_SPEC
print(f"\n  -> STRICT VAL-LOO WINNER: {WIN_NAME} (NLL={winner_row['NLL']:.5f}, RPS={winner_row['RPS']:.5f}, Brier={winner_row['Brier']:.5f}, ECE={winner_row['ECE_10']:.5f})")

# ------------------------------------------------------------------------------
# 6) Step C: Refit Winner on Full Valid -> SINGLE Locked Test Evaluation
# ------------------------------------------------------------------------------
print("\n[3/4] Refitting on full Valid & running SINGLE locked Test evaluation ...")
hurdle_full = fit_best_hurdle(df_va)
theta_full  = fit_cond_family(df_va, WIN_FAM, dist=WIN_DIST)

def apply_zi_model(df_sub: pd.DataFrame, h_p: dict, fam: str, th: np.ndarray, dist: str):
    p_d = predict_hurdle(h_p, df_sub)
    mu, sig = compute_mu_sig(df_sub, fam, th)
    Q = cond_probs_from_cdf(mu, sig, dist=dist)
    P = combine_hurdle_cond(p_d, Q)
    return P, mu, sig, p_d

P_te_win, mu_te, sig_te, pdis_te = apply_zi_model(df_te, hurdle_full, WIN_FAM, theta_full, WIN_DIST)
P_va_fit, mu_va, sig_va, pdis_va = apply_zi_model(df_va, hurdle_full, WIN_FAM, theta_full, WIN_DIST)
P_tr_fit, mu_tr, sig_tr, pdis_tr = apply_zi_model(df_tr, hurdle_full, WIN_FAM, theta_full, WIN_DIST)

# Also compute baseline & M1 on Test strictly for table comparison (NOT for selection!)
P_te_b0 = pred_hard_baseline(df_te, eps=1e-3)
h_m1    = fit_best_hurdle(df_va)
th_m1   = fit_cond_family(df_va, "homosced", dist="gauss")
P_te_m1, _, _, _ = apply_zi_model(df_te, h_m1, "homosced", th_m1, "gauss")

test_rows = [
    {"model": "B0_Hard_OneHot_e1e3", **eval_probs(P_te_b0, df_te)},
]
if HAS_CORAL:
    T_cor_full = fit_coral_temp(df_va)
    P_te_b1 = pred_coral_temp(df_te, T_cor_full)
    test_rows.append({"model": f"B1_CORAL_TempScaled(T={T_cor_full:.2f})", **eval_probs(P_te_b1, df_te)})
test_rows.append({"model": "M1_ZI_Homosced_Gauss", **eval_probs(P_te_m1, df_te)})
if WIN_NAME != "M1_ZI_Homosced_Gauss":
    test_rows.append({"model": f"{WIN_NAME} [LOCKED WINNER]", **eval_probs(P_te_win, df_te)})
else:
    test_rows[-1]["model"] = "M1_ZI_Homosced_Gauss [LOCKED WINNER]"

df_test_tbl = pd.DataFrame(test_rows)
df_test_tbl.to_csv(CAL_DIR / "calibration_test_locked.csv", index=False)
print("\nLocked Test Calibration Results (Fit strictly on Valid):")
print(df_test_tbl[["model", "NLL", "Brier", "RPS", "ECE_10", "AURC", "QWK", "macro_F1", "NB_NLL"]].to_string(index=False))

# Paired Bootstrap 95% CIs on Test: Winner vs B0_Hard and Winner vs M1
y_te = df_te["severity_idx"].to_numpy(dtype=int)
y_te_oh = np.eye(5)[y_te]
nll_win = -np.log(P_te_win[np.arange(len(y_te)), y_te])
nll_b0  = -np.log(P_te_b0[np.arange(len(y_te)), y_te])
nll_m1  = -np.log(P_te_m1[np.arange(len(y_te)), y_te])
rps_win = compute_rps(P_te_win, y_te)
rps_b0  = compute_rps(P_te_b0, y_te)
rps_m1  = compute_rps(P_te_m1, y_te)

print("\nPaired Bootstrap 95% CIs on Test (n=2000; negative = Winner better):")
for label, a, b in [
    ("Winner - B0 (NLL)", nll_win, nll_b0),
    ("Winner - B0 (RPS)", rps_win, rps_b0),
    ("Winner - M1 (NLL)", nll_win, nll_m1),
    ("Winner - M1 (RPS)", rps_win, rps_m1),
]:
    m, lo, hi = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    print(f"  * {label:20s}: {m:+.5f}  [95% CI: {lo:+.5f}, {hi:+.5f}]")

# Split-Conformal 90% Predictive Interval for continuous severity (calibrated on Valid diseased)
alpha_conf = 0.10
def compute_conformal_intervals(df_cal: pd.DataFrame, sig_cal: np.ndarray, mu_cal: np.ndarray,
                                mu_tgt: np.ndarray, sig_tgt: np.ndarray, s_pred_tgt: np.ndarray):
    # Normalized nonconformity scores on diseased valid leaves: |y - mu| / sig
    dis_m = df_cal["gt_diseased"].values
    scores = np.abs(df_cal.loc[dis_m, "s_gt"].values - mu_cal[dis_m]) / np.maximum(sig_cal[dis_m], 1e-3)
    n_c = len(scores)
    q_lvl = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha_conf)) / n_c)
    q_hat = float(np.quantile(scores, q_lvl))
    # Healthy predictions (s_pred == 0) get tight [0, 0] unless hurdle detects risk, else mu +/- q*sig
    lo = np.where(s_pred_tgt > 0, np.maximum(0.0, mu_tgt - q_hat * sig_tgt), 0.0)
    hi = np.where(s_pred_tgt > 0, np.minimum(100.0, mu_tgt + q_hat * sig_tgt), 0.0)
    return lo, hi, q_hat

# Honest LOO conformal check on valid
lo_va_loo, hi_va_loo = np.zeros(len(df_va)), np.zeros(len(df_va))
for i in range(len(df_va)):
    df_in = df_va.drop(index=i)
    row_out = df_va.iloc[[i]]
    th_i = fit_cond_family(df_in, WIN_FAM, dist=WIN_DIST)
    mu_in, sg_in = compute_mu_sig(df_in, WIN_FAM, th_i)
    mu_o, sg_o   = compute_mu_sig(row_out, WIN_FAM, th_i)
    lo_i, hi_i, _ = compute_conformal_intervals(df_in, sg_in, mu_in, mu_o, sg_o, row_out["s_pred"].values)
    lo_va_loo[i], hi_va_loo[i] = lo_i[0], hi_i[0]

lo_te_c, hi_te_c, q_hat_full = compute_conformal_intervals(df_va, sig_va, mu_va, mu_te, sig_te, df_te["s_pred"].values)
lo_va_c, hi_va_c, _          = compute_conformal_intervals(df_va, sig_va, mu_va, mu_va, sig_va, df_va["s_pred"].values)
lo_tr_c, hi_tr_c, _          = compute_conformal_intervals(df_va, sig_va, mu_va, mu_tr, sig_tr, df_tr["s_pred"].values)

cov_va_dis = float(np.mean((df_va.loc[df_va["gt_diseased"], "s_gt"].values >= lo_va_loo[df_va["gt_diseased"].values]) &
                           (df_va.loc[df_va["gt_diseased"], "s_gt"].values <= hi_va_loo[df_va["gt_diseased"].values])))
cov_te_dis = float(np.mean((df_te.loc[df_te["gt_diseased"], "s_gt"].values >= lo_te_c[df_te["gt_diseased"].values]) &
                           (df_te.loc[df_te["gt_diseased"], "s_gt"].values <= hi_te_c[df_te["gt_diseased"].values])))
cov_te_all = float(np.mean((df_te["s_gt"].values >= lo_te_c) & (df_te["s_gt"].values <= hi_te_c)))
wid_te_dis = float(np.mean(hi_te_c[df_te["gt_diseased"].values] - lo_te_c[df_te["gt_diseased"].values]))
print(f"\nSplit-Conformal 90% Severity Interval (q_hat={q_hat_full:.3f}):")
print(f"  * Valid LOO coverage (diseased): {100*cov_va_dis:.1f}% | Test coverage (diseased): {100*cov_te_dis:.1f}% | Test coverage (all): {100*cov_te_all:.1f}% | Test mean width (dis): {wid_te_dis:.2f} pp")

# Error-vs-Uncertainty Spearman Diagnostics (Test diseased-only & all)
unc_rows = []
P_va_win_loo = loo_preds_map[WIN_NAME]
for sp_nm, d_s, P_s, sg_s in [("valid_loo", df_va, P_va_win_loo, sig_va), ("test_locked", df_te, P_te_win, sig_te)]:
    ent = -np.sum(P_s * np.log(np.clip(P_s, EPS_PROB, 1.0)), axis=1)
    mp  = P_s.max(axis=1)
    err_s = d_s["abs_err_s"].values
    err_c = (P_s.argmax(axis=1) != d_s["severity_idx"].values).astype(float)
    dis_m = d_s["gt_diseased"].values
    for u_nm, u_vec in [
        ("u_thresh (0.5*(hi-lo))", d_s["u_thresh"].values),
        ("s_tta_std", d_s["s_tta_std"].values),
        ("s_seed_std", d_s["s_seed_std"].values),
        ("u_ens", d_s["u_ens"].values),
        ("sigma_pred", sg_s),
        ("entropy", ent),
        ("1 - max_prob", 1.0 - mp),
    ]:
        rho_dis, p_dis = stats.spearmanr(u_vec[dis_m], err_s[dis_m])
        rho_all, _     = stats.spearmanr(u_vec, err_c)
        unc_rows.append({
            "split": sp_nm, "proxy": u_nm,
            "spearman_vs_sevErr_diseased": round(float(rho_dis), 4) if not np.isnan(rho_dis) else 0.0,
            "pval_diseased": round(float(p_dis), 4) if not np.isnan(p_dis) else 1.0,
            "spearman_vs_clsErr_all": round(float(rho_all), 4) if not np.isnan(rho_all) else 0.0,
        })
df_unc = pd.DataFrame(unc_rows)
df_unc.to_csv(CAL_DIR / "uncertainty_diagnostics.csv", index=False)
print("\nError-vs-Uncertainty Spearman Correlation (Test locked):")
print(df_unc[df_unc["split"] == "test_locked"][["proxy", "spearman_vs_sevErr_diseased", "pval_diseased", "spearman_vs_clsErr_all"]].to_string(index=False))

# ------------------------------------------------------------------------------
# 7) Step D: Export Stage 4 Contract Parquet + Params + Publication Plots
# ------------------------------------------------------------------------------
print("\n[4/4] Saving Stage 3 Contract & Publication Figures ...")
def build_export_df(df_sub, P_cal, mu_s, sig_s, p_dis, lo90, hi90, in_sample_flag, P_loo=None):
    out = df_sub[[
        "image_id", "split", "s_gt", "severity_class", "severity_idx",
        "near_boundary", "gt_diseased", "leaf_dice", "lesion_dice_diseased",
        "s_pred", "s_soft", "s_lo_t065", "s_hi_t035",
        "s_tta_mean", "s_tta_std", "s_seed_std", "u_thresh", "u_ens",
        "lesion_max_prob_in_leaf", "pred_bdist_pp", "seg_pred_idx", "seg_pred_cls",
    ]].copy()
    out["in_sample_train"] = in_sample_flag
    out["mu_pred"] = mu_s
    out["sigma_pred"] = sig_s
    out["p_dis_pred"] = p_dis
    out["interval_lo90"] = lo90
    out["interval_hi90"] = hi90
    for k in range(5):
        out[f"p_cal_c{k}"] = P_cal[:, k]
    out["entropy"] = -np.sum(P_cal * np.log(np.clip(P_cal, EPS_PROB, 1.0)), axis=1)
    out["max_prob"] = P_cal.max(axis=1)
    out["pred_idx_cal"] = P_cal.argmax(axis=1)
    out["pred_cls_cal"] = [CLS_NAMES[i] for i in out["pred_idx_cal"].values]
    if P_loo is not None:
        for k in range(5):
            out[f"p_cal_loo_c{k}"] = P_loo[:, k]
    else:
        for k in range(5):
            out[f"p_cal_loo_c{k}"] = np.nan
    return out

df_exp = pd.concat([
    build_export_df(df_tr, P_tr_fit, mu_tr, sig_tr, pdis_tr, lo_tr_c, hi_tr_c, True,  None),
    build_export_df(df_va, P_va_fit, mu_va, sig_va, pdis_va, lo_va_loo, hi_va_loo, False, P_va_win_loo),
    build_export_df(df_te, P_te_win, mu_te, sig_te, pdis_te, lo_te_c, hi_te_c, False, None),
], ignore_index=True)

# Sanity assertions on exported contract
prob_cols = [f"p_cal_c{k}" for k in range(5)]
assert not df_exp[prob_cols].isna().any().any(), "NaN in calibrated probabilities!"
assert np.allclose(df_exp[prob_cols].sum(axis=1).values, 1.0, atol=1e-6), "Probabilities do not sum to 1!"

# Class priors from train (needed for prior-corrected Bayes fusion in Stage 4!)
tr_cls_counts = df_tr["severity_idx"].value_counts().reindex([0,1,2,3,4], fill_value=0).to_numpy(dtype=np.float64)
p_img_train_prior = (tr_cls_counts / tr_cls_counts.sum()).tolist()

out_parquet = CAL_DIR / "visual_probs_calibrated.parquet"
df_exp.to_parquet(out_parquet, index=False)

cal_params = {
    "image_version": IMG_VER,
    "dataset_sha256": WINNER_INFO["dataset_sha256"],
    "stage2_winner_arch": WINNER_INFO["winner_arch"],
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "winner_calibrator": WIN_NAME,
    "cond_family": WIN_FAM,
    "cond_dist": WIN_DIST,
    "hurdle_kind": BEST_HURDLE_KIND,
    "hurdle_params": hurdle_full,
    "cond_theta_raw": [float(x) for x in theta_full],
    "conformal_alpha": alpha_conf,
    "conformal_q_hat": q_hat_full,
    "conformal_coverage": {
        "valid_loo_diseased": round(cov_va_dis, 4),
        "test_diseased": round(cov_te_dis, 4),
        "test_all": round(cov_te_all, 4),
        "test_mean_width_dis_pp": round(wid_te_dis, 3),
    },
    "p_img_train_prior": [round(x, 6) for x in p_img_train_prior],
    "valid_loo_winner_metrics": winner_row,
    "test_locked_metrics": test_rows[-1],
    "stage2_3seed_mean_sd": seed_stats,
}
(CAL_DIR / "calibration_params.json").write_text(json.dumps(cal_params, indent=2), encoding="utf-8")

# Plot 1: Reliability Diagram + Test Scoring Comparison + Uncertainty Binned Curve
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
# (a) Reliability Diagram (Test)
for lbl, P_p, col, mk in [
    ("Uncal Hard", P_te_b0, "#8c8c8c", "s"),
    (f"Winner ({WIN_NAME.replace('ZI_', '')})", P_te_win, "#b22222", "o"),
]:
    conf = P_p.max(axis=1); corr = (P_p.argmax(axis=1) == y_te).astype(float)
    edges = np.linspace(0.5, 1.0, 6)
    xs, ys, ns = [], [], []
    for i in range(len(edges)-1):
        m = (conf >= edges[i]) & (conf <= edges[i+1]) if i==0 else (conf > edges[i]) & (conf <= edges[i+1])
        if m.sum() > 0:
            xs.append(conf[m].mean()); ys.append(corr[m].mean()); ns.append(m.sum())
    axes[0].plot(xs, ys, marker=mk, lw=2, color=col, label=lbl)
axes[0].plot([0.5, 1.0], [0.5, 1.0], "--", color="#333333", lw=1, label="Perfect")
axes[0].set_title("Reliability Diagram (Test, n=106)"); axes[0].set_xlabel("Mean Top-1 Confidence"); axes[0].set_ylabel("Empirical Accuracy")
axes[0].set_xlim(0.48, 1.02); axes[0].set_ylim(0.48, 1.02); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

# (b) Proper Scoring Rules (Valid LOO vs Test)
m_labels = ["Hard B0", "Homosced M1", "Winner"]
nll_vals = [eval_probs(P_te_b0, df_te)["NLL"], eval_probs(P_te_m1, df_te)["NLL"], eval_probs(P_te_win, df_te)["NLL"]]
rps_vals = [eval_probs(P_te_b0, df_te)["RPS"], eval_probs(P_te_m1, df_te)["RPS"], eval_probs(P_te_win, df_te)["RPS"]]
x_pos = np.arange(len(m_labels))
w = 0.35
axes[1].bar(x_pos - w/2, nll_vals, w, label="NLL (lower better)", color="#2b5c8f")
axes[1].bar(x_pos + w/2, rps_vals, w, label="RPS x 10 (ordinal)", color="#d97a2b")
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(m_labels, fontsize=9)
axes[1].set_title("Locked Test Proper Scoring Rules"); axes[1].set_ylabel("Score")
# Scale RPS visually? Better keep true RPS values without misleading scaling!
axes[1].clear()
axes[1].bar(x_pos - w/2, nll_vals, w, label="NLL", color="#2b5c8f")
axes[1].bar(x_pos + w/2, [v for v in rps_vals], w, label="RPS", color="#d97a2b")
for i in range(len(m_labels)):
    axes[1].text(i - w/2, nll_vals[i] + 0.005, f"{nll_vals[i]:.3f}", ha="center", fontsize=8)
    axes[1].text(i + w/2, rps_vals[i] + 0.005, f"{rps_vals[i]:.3f}", ha="center", fontsize=8)
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(m_labels, fontsize=9)
axes[1].set_title("Locked Test Scoring Rules (Lower = Better)"); axes[1].set_ylabel("Loss"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)

# (c) Uncertainty vs Absolute Severity Error (Test diseased)
dis_te = df_te["gt_diseased"].values
axes[2].scatter(sig_te[dis_te], df_te.loc[dis_te, "abs_err_s"].values, c="#b22222", alpha=0.75, s=36, edgecolors="white", lw=0.4)
# Fit visual trend line
xs_u = sig_te[dis_te]; ys_u = df_te.loc[dis_te, "abs_err_s"].values
if np.std(xs_u) > 1e-6:
    sl, ic = np.polyfit(xs_u, ys_u, 1)
    xg = np.linspace(xs_u.min(), xs_u.max(), 50)
    axes[2].plot(xg, sl * xg + ic, "--", color="#222222", lw=1.5, label="Linear trend")
rho_p, _ = stats.spearmanr(xs_u, ys_u)
axes[2].set_title(f"Predictive $\\sigma$ vs |Error| (Test Dis., $\\rho$={rho_p:.2f})" if not np.isnan(rho_p) else "Predictive $\\sigma$ vs |Error| (Test Dis.)")
axes[2].set_xlabel("Calibrated $\\sigma_{pred}$ (percentage points)"); axes[2].set_ylabel("|S_GT - S_pred| (pp)"); axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(CAL_DIR / "reliability_and_uncertainty.png", dpi=200)
plt.close(fig)

# Plot 2: Continuous Severity Calibration + 90% Conformal Intervals
fig, ax = plt.subplots(figsize=(6.8, 6.2))
dis_m_t = df_te["gt_diseased"].values
ord_i = np.argsort(df_te["s_pred"].values)
ax.errorbar(
    df_te["s_pred"].values[dis_m_t],
    df_te["s_gt"].values[dis_m_t],
    yerr=np.vstack([
        np.maximum(0.0, mu_te[dis_m_t] - lo_te_c[dis_m_t]),
        np.maximum(0.0, hi_te_c[dis_m_t] - mu_te[dis_m_t]),
    ]),
    fmt="o", markersize=4.5, elinewidth=1.0, capsize=2, color="#b22222", alpha=0.8, label=f"Diseased (90% CI cov={100*cov_te_dis:.1f}%)"
)
ax.scatter(df_te["s_pred"].values[~dis_m_t], df_te["s_gt"].values[~dis_m_t], color="#2a7f62", s=35, zorder=5, label="Healthy (C0, 0% FP)")
mx = float(max(df_te["s_gt"].max(), df_te["s_pred"].max()) + 4.0)
ax.plot([0, mx], [0, mx], "k--", lw=1.2, label="Identity (y = x)")
for b in [10, 20, 30]:
    ax.axvline(b, color="#888888", ls=":", lw=0.9)
    ax.axhline(b, color="#888888", ls=":", lw=0.9)
ax.set_xlim(-1.5, mx); ax.set_ylim(-1.5, mx)
ax.set_xlabel("Predicted Severity $S_{pred}$ (%) — 3-Seed Ensemble + 4x TTA")
ax.set_ylabel("Ground-Truth Severity $S_{GT}$ (%) — Original Resolution")
ax.set_title(f"PLB Severity Calibration & 90% Conformal Intervals ({IMG_VER}, Test n=106)")
ax.legend(loc="upper left", fontsize=8.5); ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(CAL_DIR / "severity_residuals_and_intervals.png", dpi=200)
plt.close(fig)

print(f"  - Saved contract -> {out_parquet} | shape={df_exp.shape}")
print(f"  - Saved params   -> {CAL_DIR / 'calibration_params.json'}")
print(f"  - Saved plots    -> reliability_and_uncertainty.png, severity_residuals_and_intervals.png")
print(f"  - Train class prior P_img(C): {[round(x,4) for x in p_img_train_prior]}")
print(f"\n[STAGE 3 COMPLETE — {IMG_VER} READY FOR STAGE 4 BAYESIAN WEATHER x VISUAL FUSION (EXP 3)]")

"""
# **`Stage 4 — Single-Cell Exact Prior-Corrected Bayesian Weather × Visual Fusion (Exp 3)`**
"""

# ==============================================================================
# STAGE 4 (EXP 3): EXACT PRIOR-CORRECTED BAYESIAN WEATHER x VISUAL FUSION (1 CELL)
# ==============================================================================
import os
import re
import json
import yaml
import hashlib
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# Optional manual override if multiple probability sets exist in sensor_fusion_ready.parquet
# Example: SENSOR_OVERRIDE = {"prob_cols": ["p_r0", "p_r1", "p_r2"], "risk_scores": [0.0, 0.5, 1.0], "split_col": "split", "label_col": "y_true"}
SENSOR_OVERRIDE = None

# ------------------------------------------------------------------------------
# 1) Auto-Mount Drive & Load Pipeline Config (Swap-Ready for images_v2+)
# ------------------------------------------------------------------------------
try:
    from google.colab import drive
    MYDRIVE = Path("/content/drive/MyDrive")
    if not MYDRIVE.exists() or not any(MYDRIVE.iterdir()):
        drive.mount("/content/drive")
except ImportError:
    MYDRIVE = Path("/content/drive/MyDrive")

WORKSPACE_ROOT = MYDRIVE / "2nd Phase PLB Workspace"
CFG_PATH       = WORKSPACE_ROOT / "pipeline_config.yaml"
if not CFG_PATH.exists():
    hits = list(WORKSPACE_ROOT.rglob("pipeline_config.yaml"))
    assert hits, f"pipeline_config.yaml not found under {WORKSPACE_ROOT}"
    CFG_PATH = hits[0]

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER     = CFG["active_image_version"]
RUN_VER_DIR = Path(CFG["paths"]["runs_root"]) / IMG_VER
CAL_DIR     = RUN_VER_DIR / "03_calibration"
FUSION_DIR  = RUN_VER_DIR / "04_fusion"
FUSION_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_DIR     = WORKSPACE_ROOT / "frozen_sensor"
SENSOR_PARQUET = SENSOR_DIR / "sensor_fusion_ready.parquet"
VIS_PARQUET    = CAL_DIR / "visual_probs_calibrated.parquet"
CAL_JSON       = CAL_DIR / "calibration_params.json"

assert SENSOR_PARQUET.exists(), f"Missing frozen sensor file: {SENSOR_PARQUET}"
assert VIS_PARQUET.exists() and CAL_JSON.exists(), "Run Stage 3 first!"

CLS_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
EPS = 1e-9

print("=" * 80)
print(f"STAGE 4 (EXP 3): BAYESIAN WEATHER x VISUAL FUSION | VERSION = {IMG_VER}")
print("=" * 80)

# ------------------------------------------------------------------------------
# 2) Verify & Auto-Inspect Frozen Sensor Branch
# ------------------------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

print("\n[1/5] Inspecting & Verifying frozen_sensor/ ...")
sensor_files = sorted([p for p in SENSOR_DIR.rglob("*") if p.is_file()])
for p in sensor_files:
    print(f"  - {p.relative_to(SENSOR_DIR)} ({p.stat().st_size/1e6:.2f} MB)")

sensor_sha_actual = sha256_file(SENSOR_PARQUET)
saved_json_blobs = {}
sha_checks = []
for p in sensor_files:
    if p.suffix.lower() == ".json":
        try:
            blob = json.loads(p.read_text(encoding="utf-8"))
            saved_json_blobs[p.name] = blob
            # Recursively check if sensor_fusion_ready.parquet sha256 appears anywhere in manifest
            def walk_sha(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, str) and v.lower() == sensor_sha_actual.lower():
                            sha_checks.append((p.name, k, True))
                        elif isinstance(v, (dict, list)):
                            walk_sha(v)
                elif isinstance(obj, list):
                    for it in obj:
                        walk_sha(it)
            walk_sha(blob)
        except Exception as e:
            print(f"  ! Could not parse JSON {p.name}: {e}")

if sha_checks:
    print(f"  - [OK] SHA-256 verified against {sha_checks[0][0]} ({sensor_sha_actual[:16]}...)")
else:
    print(f"  - [INFO] sensor_fusion_ready.parquet sha256 = {sensor_sha_actual[:16]}... (no exact hash string matched in JSON)")

df_sen = pd.read_parquet(SENSOR_PARQUET)
print(f"  - Loaded sensor_fusion_ready.parquet | shape={df_sen.shape}")
print(f"  - Columns: {list(df_sen.columns)}")

# Print concise summary of any prior JSON metadata found in frozen_sensor
p_clim_from_json = None
for jn, blob in saved_json_blobs.items():
    if isinstance(blob, dict):
        keys_preview = list(blob.keys())[:12]
        print(f"  - JSON '{jn}' keys: {keys_preview}")
        for k, v in blob.items():
            if "clim" in k.lower() and isinstance(v, (dict, list)):
                print(f"      * {k}: {v}")
                if isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
                    p_clim_from_json = v
                elif isinstance(v, dict) and all(isinstance(x, (int, float)) for x in v.values()):
                    p_clim_from_json = v

# Auto-detect split column, station column, target label column, and probability columns
def detect_sensor_schema(df: pd.DataFrame):
    cols = list(df.columns)
    low_map = {c: c.lower() for c in cols}

    # Split column
    split_col = None
    for cand in ["split", "data_split", "dataset_split", "subset", "set"]:
        hits = [c for c in cols if low_map[c] == cand]
        if hits:
            split_col = hits[0]
            break
    if split_col is None:
        hits = [c for c in cols if "split" in low_map[c]]
        split_col = hits[0] if hits else None

    # Station column
    station_col = None
    for c in cols:
        if any(k in low_map[c] for k in ["station", "loc_id", "site", "wmo"]):
            station_col = c
            break

    # Label / target column (optional, for standalone check)
    label_col = None
    for c in cols:
        lc = low_map[c]
        if lc in {"y_true", "target", "label", "risk_label", "regime", "regime_idx", "y_risk", "y", "risk_class", "outbreak"}:
            label_col = c
            break
        if any(k in lc for k in ["true_regime", "y_regime", "y_class", "risk_true", "gt_"]) and "prob" not in lc:
            label_col = c
            break

    # Detect numeric columns bounded in [0, 1]
    prob_unit_cols = []
    for c in cols:
        s = df[c]
        if not np.issubdtype(s.dtype, np.number):
            continue
        vals = s.dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        if vals.min() >= -1e-4 and vals.max() <= 1.0001 and np.unique(vals[:5000]).size > 2:
            lc = low_map[c]
            if any(k in lc for k in ["lat", "lon", "year", "month", "day", "doy", "hour", "id", "index", "idx", "std", "var", "ent", "brier", "nll", "ece", "loss", "err"]):
                continue
            prob_unit_cols.append(c)

    # Group multi-class probability vectors by prefix (e.g., p_r0, p_r1, p_r2 -> prefix 'p_r')
    groups = {}
    for c in prob_unit_cols:
        m = re.match(r"^(.*?)[_]?([0-9]+)$", c)
        if m:
            pref = m.group(1).rstrip("_")
            idx_n = int(m.group(2))
            groups.setdefault(pref, []).append((idx_n, c))
        # Also detect named regimes like *_low, *_mod, *_high, *_very_high, *_severe, *_extreme
        for rg_tok, rg_ord in [("none", 0), ("zero", 0), ("very_low", 0), ("low", 1), ("mild", 2),
                               ("mod", 3), ("moderate", 3), ("med", 3), ("medium", 3),
                               ("elevated", 4), ("high", 5), ("severe", 6), ("very_high", 6),
                               ("extreme", 7), ("crit", 7), ("critical", 7)]:
            m2 = re.match(rf"^(.*?)_{rg_tok}$", c.lower())
            if m2:
                pref2 = "named::" + m2.group(1)
                groups.setdefault(pref2, []).append((rg_ord, c))
                break

    valid_groups = []
    for pref, items in groups.items():
        items_sorted = sorted(items, key=lambda x: x[0])
        gcols = [c for _, c in items_sorted]
        if len(gcols) < 2 or len(set(gcols)) != len(gcols):
            continue
        mat = df[gcols].dropna().to_numpy(dtype=np.float64)
        if len(mat) == 0:
            continue
        rsums = mat.sum(axis=1)
        if np.allclose(rsums, 1.0, atol=2e-2):
            # Score preference: calibrated / post / ensemble / risk / p_
            p_low = pref.lower()
            score = 0
            if "cal" in p_low: score += 5
            if "post" in p_low or "ens" in p_low or "fuse" in p_low: score += 3
            if "prob" in p_low or p_low.startswith("p_") or "p_r" in p_low or "risk" in p_low: score += 2
            if "raw" in p_low or "uncal" in p_low: score -= 2
            if "prior" in p_low or "clim" in p_low: score -= 6
            valid_groups.append((score, pref, gcols, "multiclass"))

    # Scalar binary probability candidates
    scalar_cands = []
    for c in prob_unit_cols:
        lc = low_map[c]
        if any(k in lc for k in ["prob", "p_risk", "p_pos", "p_outbreak", "p_blight", "p_high", "p_cal", "p_ens", "risk_p", "p_r"]):
            if "prior" in lc or "clim" in lc:
                continue
            sc = 0
            if "cal" in lc: sc += 5
            if "post" in lc or "ens" in lc: sc += 3
            if "risk" in lc or "blight" in lc or "outbreak" in lc or "high" in lc: sc += 2
            if "raw" in lc or "uncal" in lc: sc -= 2
            scalar_cands.append((sc, c, [c], "binary"))

    # Also detect explicit p_clim_* columns inside dataframe if any
    clim_cols = [c for c in cols if "clim" in low_map[c] and np.issubdtype(df[c].dtype, np.number)]

    return {
        "split_col": split_col,
        "station_col": station_col,
        "label_col": label_col,
        "prob_unit_cols": prob_unit_cols,
        "valid_groups": sorted(valid_groups, key=lambda x: (-x[0], -len(x[2]))),
        "scalar_cands": sorted(scalar_cands, key=lambda x: -x[0]),
        "clim_cols": clim_cols,
    }

schema = detect_sensor_schema(df_sen)
print(f"  - Detected split_col={schema['split_col']} | station_col={schema['station_col']} | label_col={schema['label_col']}")
print(f"  - Multi-class probability groups: {[(g[1], g[2]) for g in schema['valid_groups']]}")
print(f"  - Scalar binary prob candidates : {[(s[1], s[0]) for s in schema['scalar_cands'][:8]]}")
if schema["clim_cols"]:
    print(f"  - Embedded clim columns         : {schema['clim_cols']}")

if SENSOR_OVERRIDE is not None:
    PROB_COLS   = list(SENSOR_OVERRIDE["prob_cols"])
    MODE_SEN    = "binary" if len(PROB_COLS) == 1 else "multiclass"
    RISK_SCORES = np.array(SENSOR_OVERRIDE["risk_scores"], dtype=np.float64)
    SPLIT_COL   = SENSOR_OVERRIDE.get("split_col", schema["split_col"])
    LABEL_COL   = SENSOR_OVERRIDE.get("label_col", schema["label_col"])
elif schema["valid_groups"]:
    _, pref_sel, PROB_COLS, MODE_SEN = schema["valid_groups"][0]
    RISK_SCORES = np.linspace(0.0, 1.0, len(PROB_COLS), dtype=np.float64)
    SPLIT_COL   = schema["split_col"]
    LABEL_COL   = schema["label_col"]
elif schema["scalar_cands"]:
    _, col_sel, PROB_COLS, MODE_SEN = schema["scalar_cands"][0]
    RISK_SCORES = np.array([0.0, 1.0], dtype=np.float64)
    SPLIT_COL   = schema["split_col"]
    LABEL_COL   = schema["label_col"]
else:
    raise RuntimeError(
        "Could not auto-detect probability columns in sensor_fusion_ready.parquet!\n"
        f"Available columns: {list(df_sen.columns)}\n"
        "Set SENSOR_OVERRIDE at top of cell and re-run."
    )

print(f"  -> SELECTED SENSOR POSTERIOR: mode={MODE_SEN}, cols={PROB_COLS}, risk_scores={RISK_SCORES.tolist()}")

def extract_P_R(df_s: pd.DataFrame) -> np.ndarray:
    if MODE_SEN == "binary":
        p1 = np.clip(df_s[PROB_COLS[0]].to_numpy(dtype=np.float64), EPS, 1.0 - EPS)
        return np.stack([1.0 - p1, p1], axis=1)
    P = np.clip(df_s[PROB_COLS].to_numpy(dtype=np.float64), EPS, 1.0)
    return P / P.sum(axis=1, keepdims=True)

P_R_all = extract_P_R(df_sen)
K_R = P_R_all.shape[1]
r_expected_all = P_R_all @ RISK_SCORES
df_sen = df_sen.copy()
df_sen["_r_mean"] = r_expected_all
df_sen["_r_high"] = P_R_all[:, -1] if K_R == 2 else P_R_all[:, max(1, K_R - (1 if K_R <= 3 else 2)):].sum(axis=1)

# Clean split slicing for sensor branch
if SPLIT_COL is not None:
    sp_norm = df_sen[SPLIT_COL].astype(str).str.strip().str.lower().replace({"val": "valid", "validation": "valid"})
    df_sen["_split"] = sp_norm
    sp_counts = sp_norm.value_counts().to_dict()
    print(f"  - Sensor splits: {sp_counts}")
    m_sen_tr = (sp_norm == "train").to_numpy()
    m_sen_va = (sp_norm == "valid").to_numpy()
    m_sen_te = (sp_norm == "test").to_numpy()
    if m_sen_tr.sum() == 0:
        m_sen_tr = np.ones(len(df_sen), dtype=bool)
    if m_sen_te.sum() == 0:
        m_sen_te = np.ones(len(df_sen), dtype=bool)
else:
    df_sen["_split"] = "all"
    m_sen_tr = m_sen_te = np.ones(len(df_sen), dtype=bool)
    m_sen_va = np.zeros(len(df_sen), dtype=bool)

# Leak-free train-only P_clim(R)
p_clim_train_emp = P_R_all[m_sen_tr].mean(axis=0)
p_clim_train_emp = p_clim_train_emp / p_clim_train_emp.sum()

# Check if embedded clim column or JSON matches train-only P_clim(R)
p_clim_R = p_clim_train_emp.copy()
if isinstance(p_clim_from_json, list) and len(p_clim_from_json) == K_R:
    pj = np.array(p_clim_from_json, dtype=np.float64)
    pj = pj / pj.sum()
    max_d = float(np.max(np.abs(pj - p_clim_train_emp)))
    print(f"  - P_clim(R) JSON vs train-mean max diff = {max_d:.6f} | train-mean={np.round(p_clim_train_emp, 5).tolist()}")
    if max_d < 0.02:
        p_clim_R = pj
elif schema["clim_cols"] and len(schema["clim_cols"]) == K_R:
    pc_emb = df_sen.loc[m_sen_tr, schema["clim_cols"]].iloc[0].to_numpy(dtype=np.float64)
    if np.isclose(pc_emb.sum(), 1.0, atol=0.02):
        pc_emb = pc_emb / pc_emb.sum()
        print(f"  - Embedded P_clim(R) = {np.round(pc_emb, 5).tolist()} vs train-mean = {np.round(p_clim_train_emp, 5).tolist()}")
        p_clim_R = pc_emb
else:
    print(f"  - Computed leak-free train-only P_clim(R) = {np.round(p_clim_R, 5).tolist()}")

P_R_test = P_R_all[m_sen_te]
r_test   = r_expected_all[m_sen_te]
r_clim_mean = float(p_clim_R @ RISK_SCORES)
n_stations = int(df_sen[schema["station_col"]].nunique()) if schema["station_col"] else -1

print(f"  - Stations={n_stations} | Test windows={len(P_R_test)} | E[r|W] clim={r_clim_mean:.4f} | Test quantiles P10={np.quantile(r_test,0.1):.3f}, P50={np.quantile(r_test,0.5):.3f}, P90={np.quantile(r_test,0.9):.3f}, P99={np.quantile(r_test,0.99):.3f}")

# Optional standalone sensor metric check if GT label exists
sensor_standalone_metrics = {}
if LABEL_COL is not None and LABEL_COL in df_sen.columns:
    try:
        yt_s = df_sen.loc[m_sen_te, LABEL_COL].to_numpy()
        valid_m = ~pd.isna(yt_s)
        yt_s = yt_s[valid_m].astype(int)
        P_eval_s = P_R_test[valid_m]
        if set(np.unique(yt_s)).issubset(set(range(K_R))):
            nll_s = float(-np.log(np.clip(P_eval_s[np.arange(len(yt_s)), yt_s], EPS, 1.0)).mean())
            y_oh_s = np.eye(K_R)[yt_s]
            bri_s = float(np.sum((P_eval_s - y_oh_s) ** 2, axis=1).mean())
            sensor_standalone_metrics = {"label_col": LABEL_COL, "n_test": int(len(yt_s)), "NLL": round(nll_s, 5), "Brier": round(bri_s, 5)}
            if K_R == 2 and len(np.unique(yt_s)) == 2:
                sensor_standalone_metrics["AUROC"] = round(float(roc_auc_score(yt_s, P_eval_s[:, 1])), 4)
            print(f"  - Standalone sensor check (Test, '{LABEL_COL}'): {sensor_standalone_metrics}")
    except Exception as e:
        print(f"  - Standalone sensor metric skipped ({e})")

# ------------------------------------------------------------------------------
# 3) Load Stage 3 Calibrated Visual Posteriors & Build Exact IPF Coupling
# ------------------------------------------------------------------------------
print("\n[2/5] Building IPF-Exact Weather-Conditioned Prior P_env(C | R; gamma) ...")
CAL_PARAMS = json.loads(CAL_JSON.read_text(encoding="utf-8"))
df_vis = pd.read_parquet(VIS_PARQUET)
df_vis["split"] = df_vis["split"].str.lower().str.strip()

P_img = np.array(CAL_PARAMS["p_img_train_prior"], dtype=np.float64)
P_img = np.clip(P_img, EPS, 1.0); P_img /= P_img.sum()

df_v_va = df_vis[df_vis["split"] == "valid"].copy().reset_index(drop=True)
df_v_te = df_vis[df_vis["split"] == "test"].copy().reset_index(drop=True)

# Strictly honest out-of-fold probabilities on Valid (LOO) & locked Test
P_vis_va = df_v_va[[f"p_cal_loo_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
P_vis_te = df_v_te[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)

def make_hard_b0(df_sub: pd.DataFrame, eps: float = 1e-3) -> np.ndarray:
    P = np.full((len(df_sub), 5), eps / 4.0, dtype=np.float64)
    yp = df_sub["seg_pred_idx"].to_numpy(dtype=int)
    P[np.arange(len(df_sub)), yp] = 1.0 - eps
    return P / P.sum(axis=1, keepdims=True)

P_b0_va = make_hard_b0(df_v_va, eps=1e-3)
P_b0_te = make_hard_b0(df_v_te, eps=1e-3)

Z_ORD = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
Z_CEN = Z_ORD - float(P_img @ Z_ORD)

def build_ipf_coupling(gamma: float, p_clim: np.ndarray, p_base_c: np.ndarray, r_scores: np.ndarray) -> np.ndarray:
    """
    Construct P_env(C=k | R=m; gamma) via exponential ordinal tilt + IPF intercept matching
    so that sum_m P_clim(R=m) * P_env(C=k | R=m; gamma) == P_base_c(k) EXACTLY.
    """
    r_bar = float(p_clim @ r_scores)
    dr = (r_scores - r_bar)[:, None]           # (K_R, 1)
    shift = gamma * dr * Z_CEN[None, :]        # (K_R, 5)
    log_a = np.log(np.clip(p_base_c, EPS, 1.0)).copy()
    for _ in range(300):
        L = log_a[None, :] + shift
        L -= logsumexp(L, axis=1, keepdims=True)
        T = np.exp(L)
        marg = p_clim @ T
        err = np.max(np.abs(marg - p_base_c))
        if err < 1e-11:
            return T
        log_a += np.log(np.clip(p_base_c, EPS, 1.0)) - np.log(np.clip(marg, EPS, 1.0))
        log_a -= log_a.mean()
    return T

def bayes_fuse(P_vis: np.ndarray, P_env_C: np.ndarray, P_ref_prior: np.ndarray, lam_w: float = 1.0) -> np.ndarray:
    """
    Exact prior-corrected Bayesian fusion:
      P(C | I, W) propto P(C | I) * (P_env(C | W) / P_ref_prior(C))^lam_w
    When P_env(C | W) == P_ref_prior(C) (climatology), returns P_vis IDENTICALLY.
    """
    lv = np.log(np.clip(P_vis, EPS, 1.0))
    lw = np.log(np.clip(P_env_C, EPS, 1.0)) - np.log(np.clip(P_ref_prior, EPS, 1.0))
    L = lv + lam_w * lw
    L -= logsumexp(L, axis=1, keepdims=True)
    return np.exp(L)

# Unit test: verify exact climatology invariance!
DEFAULT_GAMMA = 1.5
T_chk = build_ipf_coupling(DEFAULT_GAMMA, p_clim_R, P_img, RISK_SCORES)
marg_chk = p_clim_R @ T_chk
p_env_clim = np.repeat((p_clim_R @ T_chk)[None, :], len(P_vis_te), axis=0)
p_fuse_clim = bayes_fuse(P_vis_te, p_env_clim, P_img, lam_w=1.0)
clim_inv_err = float(np.max(np.abs(p_fuse_clim - P_vis_te)))
marg_err = float(np.max(np.abs(marg_chk - P_img)))
print(f"  - IPF marginal exactness err = {marg_err:.2e} | Climatology invariance err = {clim_inv_err:.2e}")
assert marg_err < 1e-8 and clim_inv_err < 1e-7, "Climatology invariance check failed!"

print(f"  - P_env(C | R; gamma={DEFAULT_GAMMA}) rows=low->high risk, cols={CLS_NAMES}:")
print(np.round(T_chk, 4))

# ------------------------------------------------------------------------------
# 4) Analysis A: Exact Cartesian Regime x Test-Image Grid (NO pseudo-pairing!)
# ------------------------------------------------------------------------------
print("\n[3/5] Running Cartesian Quantile Grid (Real Test Images x Real Weather Quantiles) ...")
q_defs = [("P10_LowRisk", 0.10), ("P25_BelowAvg", 0.25), ("P50_Median", 0.50),
          ("P75_Elevated", 0.75), ("P90_HighRisk", 0.90), ("P99_Extreme", 0.99)]
grid_rows = []
vis_pred_te = P_vis_te.argmax(axis=1)
nb_te = df_v_te["near_boundary"].to_numpy(dtype=bool)
h_te  = ~df_v_te["gt_diseased"].to_numpy(dtype=bool)
conf_te = P_vis_te.max(axis=1)

# Pick real Test weather windows closest to each quantile of E[r | W]
sel_win_info = {}
for q_nm, q_val in q_defs:
    tgt = float(np.quantile(r_test, q_val))
    idx_w = int(np.argmin(np.abs(r_test - tgt)))
    pr_w = P_R_test[idx_w]
    sel_win_info[q_nm] = {"r_mean": float(r_test[idx_w]), "P_R": np.round(pr_w, 4).tolist()}
    p_env_w = np.repeat((pr_w @ T_chk)[None, :], len(P_vis_te), axis=0)
    p_f_cal = bayes_fuse(P_vis_te, p_env_w, P_img, lam_w=1.0)
    p_f_b0  = bayes_fuse(P_b0_te,  p_env_w, P_img, lam_w=1.0)

    flips_all = (p_f_cal.argmax(axis=1) != vis_pred_te)
    flips_b0  = (p_f_b0.argmax(axis=1) != P_b0_te.argmax(axis=1))
    l1_shift  = np.abs(p_f_cal - P_vis_te).sum(axis=1) / 2.0  # Total Variation distance

    grid_rows.append({
        "weather_quantile": q_nm,
        "E_r_given_W": round(float(r_test[idx_w]), 4),
        "P_env_C0": round(float(p_env_w[0, 0]), 4),
        "P_env_C4plus": round(float(p_env_w[0, 4]), 4),
        "M4_flip_all_pct": round(100.0 * float(flips_all.mean()), 2),
        "M4_flip_nearBound_pct": round(100.0 * float(flips_all[nb_te].mean()), 2) if nb_te.any() else 0.0,
        "M4_flip_nonBound_pct": round(100.0 * float(flips_all[~nb_te].mean()), 2) if (~nb_te).any() else 0.0,
        "M4_flip_healthy_pct": round(100.0 * float(flips_all[h_te].mean()), 2) if h_te.any() else 0.0,
        "M4_mean_TV_shift": round(float(l1_shift.mean()), 5),
        "M4_mean_TV_conf_gt95": round(float(l1_shift[conf_te > 0.95].mean()), 5) if (conf_te > 0.95).any() else 0.0,
        "M4_mean_TV_conf_le80": round(float(l1_shift[conf_te <= 0.80].mean()), 5) if (conf_te <= 0.80).any() else np.nan,
        "B0_flip_all_pct": round(100.0 * float(flips_b0.mean()), 2),
    })

df_grid = pd.DataFrame(grid_rows)
df_grid.to_csv(FUSION_DIR / "fusion_cartesian_grid.csv", index=False)
print(df_grid[["weather_quantile", "E_r_given_W", "P_env_C0", "P_env_C4plus", "M4_flip_all_pct", "M4_flip_nearBound_pct", "M4_flip_healthy_pct", "M4_mean_TV_shift", "B0_flip_all_pct"]].to_string(index=False))

# ------------------------------------------------------------------------------
# 5) Analysis B: Semi-Synthetic Paired Benchmark (Test & Valid-LOO) + Prior-Shift
# ------------------------------------------------------------------------------
print("\n[4/5] Running Semi-Synthetic Paired Benchmarks (Matched, Adversarial, Prior-Shift, Gamma Sweep) ...")

def score_vec(P: np.ndarray, y: np.ndarray) -> dict:
    P = np.clip(P, EPS, 1.0); P = P / P.sum(axis=1, keepdims=True)
    yp = P.argmax(axis=1)
    nll = float(-np.log(P[np.arange(len(y)), y]).mean())
    y_oh = np.eye(5)[y]
    brier = float(np.sum((P - y_oh) ** 2, axis=1).mean())
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = (np.arange(4)[None, :] >= y[:, None]).astype(float)
    rps = float(np.mean((cdf_p - cdf_y) ** 2))
    qwk = float(cohen_kappa_score(y, yp, weights="quadratic", labels=[0,1,2,3,4]))
    mf1 = float(f1_score(y, yp, average="macro", labels=[0,1,2,3,4], zero_division=0))
    acc = float(np.mean(y == yp))
    return {"NLL": nll, "Brier": brier, "RPS": rps, "QWK": qwk, "macro_F1": mf1, "acc": acc}

def run_semisyn_mc(df_pool, P_vis_pool, P_b0_pool, P_R_pool, gamma_true, gamma_model,
                   n_repeats=40, n_draws=250, adversarial=False, seed=42, pool_label="test"):
    rng = np.random.default_rng(seed)
    T_true  = build_ipf_coupling(gamma_true, p_clim_R, P_img, RISK_SCORES)
    T_model = build_ipf_coupling(gamma_model, p_clim_R, P_img, RISK_SCORES)

    y_pool = df_pool["severity_idx"].to_numpy(dtype=int)
    cls_idxs = [np.where(y_pool == k)[0] for k in range(5)]
    assert all(len(ix) > 0 for ix in cls_idxs), f"Empty class in {pool_label} pool!"

    methods = ["Weather_Only", "Visual_Hard_B0", "Visual_Cal_M4", "Fusion_Hard_B0_W", "Fusion_Bayes_M4_W"]
    accum = {m: {k: [] for k in ["NLL", "Brier", "RPS", "QWK", "macro_F1", "acc"]} for m in methods}

    for _ in range(n_repeats):
        w_idx = rng.integers(0, len(P_R_pool), size=n_draws)
        P_R_draw = P_R_pool[w_idx]  # (n_draws, K_R)
        # True weather regime R ~ P(R | W)
        cdf_r = np.cumsum(P_R_draw, axis=1)
        u_r = rng.random(n_draws)[:, None]
        R_true = np.clip((u_r > cdf_r).sum(axis=1), 0, K_R - 1)

        # True disease class C ~ P_env(C | R_true; gamma_true)
        P_C_r = T_true[R_true]
        cdf_c = np.cumsum(P_C_r, axis=1)
        u_c = rng.random(n_draws)[:, None]
        C_true = np.clip((u_c > cdf_c).sum(axis=1), 0, 4)

        # Sample REAL leaf image from pool matching C_true (preserves real errors & calibration!)
        img_pick = np.array([rng.choice(cls_idxs[c]) for c in C_true], dtype=int)
        Pv = P_vis_pool[img_pick]
        Pb = P_b0_pool[img_pick]

        # Weather posterior seen by model (adversarial flips risk regimes!)
        P_R_obs = P_R_draw[:, ::-1] if adversarial else P_R_draw
        P_env_W = P_R_obs @ T_model

        P_f_b0  = bayes_fuse(Pb, P_env_W, P_img, lam_w=1.0)
        P_f_cal = bayes_fuse(Pv, P_env_W, P_img, lam_w=1.0)

        for mn, P_pred in [
            ("Weather_Only", P_env_W),
            ("Visual_Hard_B0", Pb),
            ("Visual_Cal_M4", Pv),
            ("Fusion_Hard_B0_W", P_f_b0),
            ("Fusion_Bayes_M4_W", P_f_cal),
        ]:
            sc = score_vec(P_pred, C_true)
            for k, v in sc.items():
                accum[mn][k].append(v)

    rows = []
    for mn in methods:
        d = {
            "pool": pool_label,
            "scenario": "adversarial" if adversarial else f"matched_g{gamma_true}",
            "gamma_true": gamma_true,
            "gamma_model": gamma_model,
            "method": mn,
        }
        for k in ["NLL", "Brier", "RPS", "QWK", "macro_F1", "acc"]:
            arr = np.array(accum[mn][k])
            d[f"{k}_mean"] = round(float(arr.mean()), 5)
            d[f"{k}_sd"]   = round(float(arr.std(ddof=1)), 5)
        rows.append(d)

    # Exact paired delta: Fusion_Bayes_M4_W - Visual_Cal_M4
    d_nll = np.array(accum["Fusion_Bayes_M4_W"]["NLL"]) - np.array(accum["Visual_Cal_M4"]["NLL"])
    d_rps = np.array(accum["Fusion_Bayes_M4_W"]["RPS"]) - np.array(accum["Visual_Cal_M4"]["RPS"])
    paired_info = {
        "dNLL_mean": round(float(d_nll.mean()), 5),
        "dNLL_p05_p95": [round(float(np.quantile(d_nll, 0.05)), 5), round(float(np.quantile(d_nll, 0.95)), 5)],
        "dRPS_mean": round(float(d_rps.mean()), 5),
        "dRPS_p05_p95": [round(float(np.quantile(d_rps, 0.05)), 5), round(float(np.quantile(d_rps, 0.95)), 5)],
    }
    return rows, paired_info

# Run Matched (gamma=1.5) & Adversarial on both Test & Valid-LOO
bench_rows = []
paired_summary = {}
for p_lbl, d_p, Pv_p, Pb_p in [
    ("test_n106", df_v_te, P_vis_te, P_b0_te),
    ("valid_loo_n107", df_v_va, P_vis_va, P_b0_va),
]:
    r_m, p_m = run_semisyn_mc(d_p, Pv_p, Pb_p, P_R_test, gamma_true=DEFAULT_GAMMA, gamma_model=DEFAULT_GAMMA,
                              n_repeats=40, n_draws=250, adversarial=False, seed=42, pool_label=p_lbl)
    r_a, p_a = run_semisyn_mc(d_p, Pv_p, Pb_p, P_R_test, gamma_true=DEFAULT_GAMMA, gamma_model=DEFAULT_GAMMA,
                              n_repeats=40, n_draws=250, adversarial=True, seed=99, pool_label=p_lbl)
    bench_rows.extend(r_m + r_a)
    paired_summary[f"{p_lbl}_matched"] = p_m
    paired_summary[f"{p_lbl}_adversarial"] = p_a

# Prior-Shift Deployment Stress Test (Low-Risk Q25 season vs High-Risk Q75 season)
m_low_w  = r_test <= np.quantile(r_test, 0.25)
m_high_w = r_test >= np.quantile(r_test, 0.75)
ps_rows = []
for s_nm, P_R_sub in [("LowRisk_Q25_Season", P_R_test[m_low_w]), ("HighRisk_Q75_Season", P_R_test[m_high_w])]:
    r_ps, p_ps = run_semisyn_mc(df_v_va, P_vis_va, P_b0_va, P_R_sub, gamma_true=2.5, gamma_model=2.5,
                                n_repeats=40, n_draws=250, adversarial=False, seed=123, pool_label=s_nm)
    for row in r_ps:
        row["scenario"] = "prior_shift_g2.5"
    ps_rows.extend(r_ps)
    paired_summary[f"prior_shift_{s_nm}"] = p_ps

df_bench = pd.DataFrame(bench_rows + ps_rows)
df_bench.to_csv(FUSION_DIR / "fusion_semisynthetic_benchmark.csv", index=False)

print("\nSemi-Synthetic Matched Benchmark (gamma=1.5, Real Test Weather & Real Leaf Images):")
sub_m = df_bench[df_bench["scenario"] == f"matched_g{DEFAULT_GAMMA}"]
print(sub_m[["pool", "method", "NLL_mean", "Brier_mean", "RPS_mean", "QWK_mean", "macro_F1_mean"]].to_string(index=False))

print("\nPaired Delta (Fusion_Bayes_M4_W - Visual_Cal_M4; negative = Fusion better):")
for k, v in paired_summary.items():
    print(f"  * {k:32s}: dNLL={v['dNLL_mean']:+.5f} {v['dNLL_p05_p95']} | dRPS={v['dRPS_mean']:+.5f} {v['dRPS_p05_p95']}")

# Gamma Sensitivity Sweep (true gamma = 1.5, sweep assumed gamma in [0.0..3.0])
sens_rows = []
for g_mod in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    r_s, _ = run_semisyn_mc(df_v_va, P_vis_va, P_b0_va, P_R_test, gamma_true=DEFAULT_GAMMA, gamma_model=g_mod,
                            n_repeats=30, n_draws=250, adversarial=False, seed=7, pool_label="valid_loo_n107")
    f_row = next(x for x in r_s if x["method"] == "Fusion_Bayes_M4_W")
    sens_rows.append({"gamma_model": g_mod, "NLL": f_row["NLL_mean"], "NLL_sd": f_row["NLL_sd"],
                      "RPS": f_row["RPS_mean"], "Brier": f_row["Brier_mean"], "QWK": f_row["QWK_mean"]})
df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv(FUSION_DIR / "fusion_gamma_sensitivity.csv", index=False)

# ------------------------------------------------------------------------------
# 6) Analysis C: Operational 3-Tier Decision Surface (Visual vs Latent Weather)
# ------------------------------------------------------------------------------
print("\n[5/5] Computing Factorial 3-Tier Agronomic Policy Matrix & Exporting Figures ...")
# Separates VISIBLE lesion severity from PRE-SYMPTOMATIC environmental risk!
w_hi_thr = 0.65
w_md_thr = 0.35
w_bins = [
    ("Low (E[r]<0.35)", r_test < w_md_thr),
    ("Moderate (0.35-0.65)", (r_test >= w_md_thr) & (r_test < w_hi_thr)),
    ("High (E[r]>=0.65)", r_test >= w_hi_thr),
]
# Fallback to terciles if weather scores are tightly clustered
if any(m.sum() == 0 for _, m in w_bins):
    q33, q67 = float(np.quantile(r_test, 1/3)), float(np.quantile(r_test, 2/3))
    w_bins = [
        (f"Low (<{q33:.2f})", r_test < q33),
        (f"Moderate ({q33:.2f}-{q67:.2f})", (r_test >= q33) & (r_test < q67)),
        (f"High (>={q67:.2f})", r_test >= q67),
    ]

act_rows = []
for c_lbl, c_mask in [
    ("C0 (Healthy Leaf)", df_v_te["severity_idx"].values == 0),
    ("C1 (1-10% Mild)",   df_v_te["severity_idx"].values == 1),
    ("C2 (10-20% Mod)",   df_v_te["severity_idx"].values == 2),
    ("C3+ (>20% Severe)", df_v_te["severity_idx"].values >= 3),
]:
    Pv_c = P_vis_te[c_mask]
    for w_lbl, w_mask in w_bins:
        pr_avg = P_R_test[w_mask].mean(axis=0)
        p_env = np.repeat((pr_avg @ T_chk)[None, :], len(Pv_c), axis=0)
        Pf_c = bayes_fuse(Pv_c, p_env, P_img, lam_w=1.0)
        p_dis_post = 1.0 - Pf_c[:, 0]
        p_mod_post = Pf_c[:, 2:].sum(axis=1)
        r_bin_mean = float(pr_avg @ RISK_SCORES)

        # Transparent 3-tier advisory logic:
        # 0 = Monitor, 1 = Preventive / Inspect (latent risk or mild lesion), 2 = Immediate Action (moderate+ lesion or mild+high weather)
        tiers = np.zeros(len(Pv_c), dtype=int)
        preventive = (r_bin_mean >= float(np.quantile(r_test, 0.67))) | (p_dis_post >= 0.25)
        immediate  = (p_mod_post >= 0.50) | ((p_dis_post >= 0.50) & (r_bin_mean >= float(np.quantile(r_test, 0.67))))
        tiers[preventive] = 1
        tiers[immediate]  = 2

        act_rows.append({
            "GT_visual_class": c_lbl,
            "n_test_images": int(c_mask.sum()),
            "weather_bin": w_lbl,
            "n_test_windows": int(w_mask.sum()),
            "weather_share_pct": round(100.0 * float(w_mask.mean()), 1),
            "mean_E_r": round(r_bin_mean, 3),
            "mean_P_dis_fused": round(float(p_dis_post.mean()), 4),
            "mean_P_C2plus_fused": round(float(p_mod_post.mean()), 4),
            "pct_Monitor": round(100.0 * float((tiers == 0).mean()), 1),
            "pct_Preventive": round(100.0 * float((tiers == 1).mean()), 1),
            "pct_Immediate": round(100.0 * float((tiers == 2).mean()), 1),
            "dominant_tier": ["Monitor", "Preventive/Inspect", "Immediate Action"][int(np.bincount(tiers, minlength=3).argmax())],
        })

df_act = pd.DataFrame(act_rows)
df_act.to_csv(FUSION_DIR / "fusion_action_matrix.csv", index=False)
print("\nFactorial 3-Tier Decision Surface (Unlinked Cohort Scenario Matrix):")
print(df_act[["GT_visual_class", "weather_bin", "weather_share_pct", "mean_P_dis_fused", "mean_P_C2plus_fused", "dominant_tier"]].to_string(index=False))

# Export Stage 4 Contract JSON
fusion_summary = {
    "image_version": IMG_VER,
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "cohort_note": "Images (n=1108) and weather windows (47 stations) are unlinked cohorts; Stage 4 reports analytic quantile grids, factorial scenario matrices, and semi-synthetic Monte Carlo benchmarks (never fake 1-to-1 field pairings).",
    "dataset_sha256": CAL_PARAMS["dataset_sha256"],
    "sensor_parquet_sha256": sensor_sha_actual,
    "sensor_sha_manifest_verified": bool(sha_checks),
    "sensor_schema": {
        "n_rows_total": int(len(df_sen)),
        "n_rows_test": int(len(P_R_test)),
        "n_stations": n_stations,
        "mode": MODE_SEN,
        "prob_cols": PROB_COLS,
        "risk_scores": RISK_SCORES.tolist(),
        "split_col": SPLIT_COL,
        "label_col": LABEL_COL,
        "p_clim_R": [round(float(x), 6) for x in p_clim_R],
        "standalone_test_metrics": sensor_standalone_metrics,
    },
    "visual_p_img_train_prior": [round(float(x), 6) for x in P_img],
    "visual_calibrator": CAL_PARAMS["winner_calibrator"],
    "coupling_default_gamma": DEFAULT_GAMMA,
    "coupling_matrix_default": np.round(T_chk, 5).tolist(),
    "invariance_checks": {
        "ipf_marginal_max_err": marg_err,
        "climatology_fusion_max_err": clim_inv_err,
    },
    "selected_weather_quantiles": sel_win_info,
    "paired_deltas_fusion_minus_visual": paired_summary,
}
(FUSION_DIR / "fusion_summary.json").write_text(json.dumps(fusion_summary, indent=2), encoding="utf-8")

# Publication Figure 1: Semi-Synthetic NLL, Quantile Boundary-Selectivity, Gamma Sensitivity
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))

# (a) Valid-LOO Semi-Synthetic Matched vs Adversarial NLL
m_order = ["Weather_Only", "Visual_Hard_B0", "Visual_Cal_M4", "Fusion_Hard_B0_W", "Fusion_Bayes_M4_W"]
m_lbls  = ["Weather\nOnly", "Hard\nB0", "Calib\nM4", "Hard\nB0+W", "Bayes\nM4+W"]
v_match = [float(df_bench[(df_bench["pool"]=="valid_loo_n107") & (df_bench["scenario"]==f"matched_g{DEFAULT_GAMMA}") & (df_bench["method"]==m)]["NLL_mean"].iloc[0]) for m in m_order]
v_adv   = [float(df_bench[(df_bench["pool"]=="valid_loo_n107") & (df_bench["scenario"]=="adversarial") & (df_bench["method"]==m)]["NLL_mean"].iloc[0]) for m in m_order]
xp = np.arange(len(m_order)); bw = 0.36
axes[0].bar(xp - bw/2, v_match, bw, label=f"Matched (γ={DEFAULT_GAMMA})", color="#2b5c8f")
axes[0].bar(xp + bw/2, v_adv,   bw, label="Adversarial Weather", color="#c45c4b", alpha=0.88)
axes[0].set_xticks(xp); axes[0].set_xticklabels(m_lbls, fontsize=8.5)
axes[0].set_ylabel("NLL (lower = better)")
axes[0].set_title("Semi-Synthetic Fusion (Valid-LOO Pool)")
axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.25)

# (b) Boundary-Selective Flip Rate across Real Weather Quantiles (Test n=106)
xq = np.arange(len(df_grid))
axes[1].plot(xq, df_grid["M4_flip_nearBound_pct"], marker="o", lw=2.0, color="#b22222", label="Near-Boundary (±1.5 pp)")
axes[1].plot(xq, df_grid["M4_flip_all_pct"],       marker="s", lw=1.8, color="#2b5c8f", label="All Test Leaves (n=106)")
axes[1].plot(xq, df_grid["M4_flip_healthy_pct"],   marker="^", lw=1.6, ls="--", color="#2a7f62", label="Healthy C0 Leaves")
axes[1].set_xticks(xq); axes[1].set_xticklabels([q.split("_")[0] for q in df_grid["weather_quantile"]], fontsize=8.5)
axes[1].set_ylabel("Class Flip Rate (%)"); axes[1].set_xlabel("Weather Risk Quantile (Frozen Sensor Test)")
axes[1].set_title("Boundary-Selective Posterior Updating")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)

# (c) Gamma Sensitivity Sweep
axes[2].errorbar(df_sens["gamma_model"], df_sens["NLL"], yerr=df_sens["NLL_sd"], marker="o", lw=2, capsize=3, color="#2b5c8f", label="Bayes Fusion (M4+W)")
base_v_nll = float(df_bench[(df_bench["pool"]=="valid_loo_n107") & (df_bench["scenario"]==f"matched_g{DEFAULT_GAMMA}") & (df_bench["method"]=="Visual_Cal_M4")]["NLL_mean"].iloc[0])
axes[2].axhline(base_v_nll, ls="--", color="#666666", lw=1.2, label="Visual-Only M4 (γ=0)")
axes[2].axvline(DEFAULT_GAMMA, ls=":", color="#b22222", lw=1.2, label=f"True γ*={DEFAULT_GAMMA}")
axes[2].set_xlabel("Assumed Coupling Strength γ"); axes[2].set_ylabel("NLL (lower = better)")
axes[2].set_title("Coupling Misspecification Sensitivity")
axes[2].legend(fontsize=8); axes[2].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(FUSION_DIR / "fusion_ablation_and_sensitivity.png", dpi=200)
plt.close(fig)

# Publication Figure 2: Prior-Shift Benefit + 3-Tier Policy Heatmap
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

# (a) Prior-Shift Seasons (LowRisk Q25 vs HighRisk Q75)
ps_methods = ["Visual_Hard_B0", "Visual_Cal_M4", "Fusion_Bayes_M4_W"]
ps_lbls = ["Hard B0", "Calib M4\n(fixed prior)", "Bayes M4+W\n(prior-shifted)"]
l_vals = [float(df_bench[(df_bench["pool"]=="LowRisk_Q25_Season") & (df_bench["method"]==m)]["NLL_mean"].iloc[0]) for m in ps_methods]
h_vals = [float(df_bench[(df_bench["pool"]=="HighRisk_Q75_Season") & (df_bench["method"]==m)]["NLL_mean"].iloc[0]) for m in ps_methods]
xps = np.arange(len(ps_methods)); bwp = 0.34
axes[0].bar(xps - bwp/2, l_vals, bwp, label="Low-Risk Season (Q25)", color="#2a7f62")
axes[0].bar(xps + bwp/2, h_vals, bwp, label="High-Risk Season (Q75)", color="#b22222")
for i in range(len(ps_methods)):
    axes[0].text(i - bwp/2, l_vals[i] + 0.01, f"{l_vals[i]:.3f}", ha="center", fontsize=8)
    axes[0].text(i + bwp/2, h_vals[i] + 0.01, f"{h_vals[i]:.3f}", ha="center", fontsize=8)
axes[0].set_xticks(xps); axes[0].set_xticklabels(ps_lbls, fontsize=9)
axes[0].set_ylabel("NLL (lower = better)")
axes[0].set_title("Seasonal Prior-Shift Adaptation (γ=2.5)")
axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.25)

# (b) 3-Tier Policy Heatmap (dominant tier & P(C>=1 | I,W))
c_order = ["C0 (Healthy Leaf)", "C1 (1-10% Mild)", "C2 (10-20% Mod)", "C3+ (>20% Severe)"]
w_order = [wb[0] for wb in w_bins]
mat_tier = np.zeros((len(c_order), len(w_order)))
mat_txt  = np.empty((len(c_order), len(w_order)), dtype=object)
tier_to_num = {"Monitor": 0, "Preventive/Inspect": 1, "Immediate Action": 2}
for i, cl in enumerate(c_order):
    for j, wl in enumerate(w_order):
        r = df_act[(df_act["GT_visual_class"]==cl) & (df_act["weather_bin"]==wl)].iloc[0]
        mat_tier[i, j] = tier_to_num[r["dominant_tier"]]
        mat_txt[i, j] = f"{r['dominant_tier'].split('/')[0]}\nP(dis)={r['mean_P_dis_fused']:.2f}"
cmap = matplotlib.colors.ListedColormap(["#cfe8d5", "#f6dfad", "#e5a39e"])
axes[1].imshow(mat_tier, cmap=cmap, vmin=-0.5, vmax=2.5, aspect="auto")
for i in range(len(c_order)):
    for j in range(len(w_order)):
        axes[1].text(j, i, mat_txt[i, j], ha="center", va="center", fontsize=8.5, fontweight="bold", color="#222222")
axes[1].set_xticks(range(len(w_order))); axes[1].set_xticklabels(w_order, fontsize=8.5)
axes[1].set_yticks(range(len(c_order))); axes[1].set_yticklabels(c_order, fontsize=8.5)
axes[1].set_title("3-Tier Policy Surface (Visual × Weather)")

plt.tight_layout()
plt.savefig(FUSION_DIR / "fusion_prior_shift_and_policy.png", dpi=200)
plt.close(fig)

print(f"\n  - Saved contract -> {FUSION_DIR / 'fusion_summary.json'}")
print(f"  - Saved CSVs     -> fusion_cartesian_grid.csv, fusion_semisynthetic_benchmark.csv, fusion_gamma_sensitivity.csv, fusion_action_matrix.csv")
print(f"  - Saved figures  -> fusion_ablation_and_sensitivity.png, fusion_prior_shift_and_policy.png")
print(f"\n[STAGE 4 COMPLETE — {IMG_VER} READY FOR STAGE 5 FINAL AUDIT, SENSITIVITY & MANUSCRIPT PACK]")

"""
# **`Stage 5 — Single-Cell Final Audit, Sensitivity Suite & Manuscript Pack`**
"""

# ==============================================================================
# STAGE 5: FINAL AUDIT, SENSITIVITY SUITE, SWAP CHECK & MANUSCRIPT PACK (1 CELL)
# ==============================================================================
import json, yaml, hashlib, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import (
    cohen_kappa_score, f1_score, confusion_matrix,
    classification_report, roc_auc_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1) Auto-Mount Drive & Load Central Config (Zero Hardcoded Dataset Versions)
# ------------------------------------------------------------------------------
try:
    from google.colab import drive
    MYDRIVE = Path("/content/drive/MyDrive")
    if not MYDRIVE.exists() or not any(MYDRIVE.iterdir()):
        drive.mount("/content/drive")
except ImportError:
    MYDRIVE = Path("/content/drive/MyDrive")

WORKSPACE_ROOT = MYDRIVE / "2nd Phase PLB Workspace"
CFG_PATH = WORKSPACE_ROOT / "pipeline_config.yaml"
if not CFG_PATH.exists():
    hits = list(WORKSPACE_ROOT.rglob("pipeline_config.yaml"))
    assert hits, f"pipeline_config.yaml not found under {WORKSPACE_ROOT}"
    CFG_PATH = hits[0]

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER     = CFG["active_image_version"]
REG_DIR     = Path(CFG["paths"]["data_registry_root"]) / IMG_VER
RUN_VER_DIR = Path(CFG["paths"]["runs_root"]) / IMG_VER
MAN_DIR     = RUN_VER_DIR / "01_manifest"
VIS_DIR     = RUN_VER_DIR / "02_visual_models"
CAL_DIR     = RUN_VER_DIR / "03_calibration"
FUS_DIR     = RUN_VER_DIR / "04_fusion"
AUD_DIR     = RUN_VER_DIR / "05_final_audit"
AUD_DIR.mkdir(parents=True, exist_ok=True)
SENSOR_DIR  = WORKSPACE_ROOT / "frozen_sensor"

CLS_NAMES = ["C0", "C1", "C2", "C3", "C4+"]
EPS = 1e-9

print("=" * 80)
print(f"STAGE 5: FINAL AUDIT, SENSITIVITY & MANUSCRIPT PACK | VERSION = {IMG_VER}")
print("=" * 80)

def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def norm_probs(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def compute_ece(P: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = P.max(axis=1)
    corr = (P.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf <= edges[i + 1]) if i == 0 else (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(corr[m].mean() - conf[m].mean())
    return float(ece)

def compute_rps_vec(P: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    cdf_p = np.cumsum(P, axis=1)[:, :-1]
    cdf_y = (np.arange(K - 1)[None, :] >= y[:, None]).astype(np.float64)
    return np.mean((cdf_p - cdf_y) ** 2, axis=1)

def score_multiclass(P: np.ndarray, y: np.ndarray, K: int = 5) -> dict:
    P = norm_probs(P)
    yp = P.argmax(axis=1)
    nll = float(-np.log(P[np.arange(len(y)), y]).mean())
    brier = float(np.sum((P - np.eye(K)[y]) ** 2, axis=1).mean())
    rps = float(compute_rps_vec(P, y, K).mean())
    ece = compute_ece(P, y, 10)
    qwk = float(cohen_kappa_score(y, yp, weights="quadratic", labels=list(range(K))))
    ord_mae = float(np.mean(np.abs(y - yp)))
    mf1 = float(f1_score(y, yp, average="macro", labels=list(range(K)), zero_division=0))
    acc = float(np.mean(y == yp))
    return {
        "n": int(len(y)), "NLL": round(nll, 5), "Brier": round(brier, 5), "RPS": round(rps, 5),
        "ECE_10": round(ece, 5), "QWK": round(qwk, 4), "ord_MAE": round(ord_mae, 4),
        "macro_F1": round(mf1, 4), "acc": round(acc, 4),
    }

def fmt_ens_metrics(df_sp: pd.DataFrame):
    yt = df_sp["severity_idx"].to_numpy(dtype=int)
    yp = df_sp["seg_pred_idx"].to_numpy(dtype=int)
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic", labels=[0, 1, 2, 3, 4]))
    omae = float(np.mean(np.abs(yt - yp)))
    mf1 = float(f1_score(yt, yp, average="macro", labels=[0, 1, 2, 3, 4], zero_division=0))
    smae = float(np.mean(np.abs(df_sp["s_gt"].values - df_sp["s_pred"].values)))
    lfd = float(df_sp["leaf_dice"].mean())
    lsd = float(df_sp.loc[df_sp["gt_diseased"], "lesion_dice_diseased"].mean())
    hm = ~df_sp["gt_diseased"].to_numpy(dtype=bool)
    hfp = 100.0 * float(np.mean(df_sp.loc[hm, "s_pred"].values > 0)) if hm.any() else 0.0
    txt = f"{qwk:.4f} / {omae:.4f} / {mf1:.4f} / {smae:.4f} / {lfd:.4f} / {lsd:.4f} / {hfp:.1f}%"
    dct = dict(QWK=round(qwk, 4), ord_MAE=round(omae, 4), macro_F1=round(mf1, 4),
               sev_MAE_pct=round(smae, 4), leaf_Dice=round(lfd, 4),
               lesion_Dice_diseased=round(lsd, 4), healthy_FP_rate_pct=round(hfp, 2))
    return txt, dct

# ------------------------------------------------------------------------------
# 2) [1/5] Cross-Stage Contract & SHA-256 Audit
# ------------------------------------------------------------------------------
print("\n[1/5] Cross-Stage Hash Chain & Frozen Sensor Integrity Audit ...")
bundle_meta = json.loads((REG_DIR / "bundle_manifest.json").read_text(encoding="utf-8"))
audit_s1    = json.loads((MAN_DIR / "audit_report.json").read_text(encoding="utf-8"))
winner_s2   = json.loads((VIS_DIR / "winner_info.json").read_text(encoding="utf-8"))
cal_s3      = json.loads((CAL_DIR / "calibration_params.json").read_text(encoding="utf-8"))
fus_s4      = json.loads((FUS_DIR / "fusion_summary.json").read_text(encoding="utf-8"))
freeze_man  = json.loads((SENSOR_DIR / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
sensor_meta = json.loads((SENSOR_DIR / "sensor_metadata.json").read_text(encoding="utf-8"))

sha_vals = [
    audit_s1.get("dataset_sha256"), winner_s2.get("dataset_sha256"),
    cal_s3.get("dataset_sha256"), fus_s4.get("dataset_sha256"),
]
dataset_chain_ok = (len(set(sha_vals)) == 1 and sha_vals[0] is not None)
tar_sha_actual = sha256_file(REG_DIR / "dataset.tar")
tar_ok = (
    tar_sha_actual == bundle_meta.get("tar_sha256")
    and tar_sha_actual == audit_s1.get("bundle_tar_sha256", tar_sha_actual)
)
ver_vals = [
    IMG_VER, audit_s1.get("image_version"), winner_s2.get("image_version"),
    cal_s3.get("image_version"), fus_s4.get("image_version"),
]
version_chain_ok = (len(set(ver_vals)) == 1)

frozen_checks = []
for fn, rec in freeze_man.items():
    fp = SENSOR_DIR / fn
    if isinstance(rec, dict) and "sha256" in rec and fp.exists():
        frozen_checks.append((fn, sha256_file(fp) == rec["sha256"], fp.stat().st_size))
frozen_all_ok = bool(frozen_checks) and all(ok for _, ok, _ in frozen_checks)

print(f"  - Version chain consistent ({IMG_VER}) : {version_chain_ok}")
print(f"  - dataset_sha256 chain (S1..S4)       : {dataset_chain_ok} ({str(sha_vals[0])[:16]}...)")
print(f"  - dataset.tar SHA-256 verified        : {tar_ok} ({tar_sha_actual[:16]}...)")
print(f"  - frozen_sensor/ ALL files SHA-256 ok : {frozen_all_ok} ({len(frozen_checks)}/{len(freeze_man)} files)")
for fn, ok, sz in frozen_checks:
    print(f"      * [{'OK' if ok else 'FAIL'}] {fn:35s} ({sz/1e6:.2f} MB)")
assert dataset_chain_ok and version_chain_ok and tar_ok and frozen_all_ok, "Hash-chain integrity failure!"

# ------------------------------------------------------------------------------
# 3) [2/5] Image-Side Sensitivity Audit & Error Inspection
# ------------------------------------------------------------------------------
print("\n[2/5] Image-Side Sensitivity, Per-Class Report & Failure-Mode Inspection ...")
df_man = pd.read_csv(MAN_DIR / "image_manifest.csv")
df_raw = pd.read_parquet(VIS_DIR / "visual_preds_raw.parquet")
df_cal = pd.read_parquet(CAL_DIR / "visual_probs_calibrated.parquet")

for df_tmp in (df_man, df_raw, df_cal):
    df_tmp["split"] = df_tmp["split"].astype(str).str.strip().str.lower()

df_ens = df_raw[df_raw["seed_tag"] == "ensemble_3seed"].copy()
man_cols = [c for c in [
    "image_id", "split", "disease_label", "dhash_hex", "leaf_area_px",
    "lesion_raw_px", "lesion_in_leaf_px", "spillover_px", "spillover_ratio",
    "boundary_dist_pp", "leaf_source",
] if c in df_man.columns]
ens_cols = [c for c in [
    "image_id", "split", "s_pred_unclip", "pred_spillover_px",
    "lesion_dice_empty1", "lesion_dice_empty0", "leaf_area_pred_px", "lesion_area_pred_px",
] if c in df_ens.columns]

df_m = df_cal.merge(df_man[man_cols], on=["image_id", "split"], how="left", validate="one_to_one")
df_m = df_m.merge(df_ens[ens_cols], on=["image_id", "split"], how="left", validate="one_to_one")
assert len(df_m) == len(df_cal), "Merge cardinality mismatch!"

for col_fb, default_val in [
    ("spillover_px", 0.0), ("spillover_ratio", 0.0), ("boundary_dist_pp", np.nan),
    ("leaf_area_px", 0.0), ("lesion_raw_px", 0.0),
]:
    if col_fb not in df_m.columns:
        df_m[col_fb] = default_val
if "s_pred_unclip" not in df_m.columns:
    df_m["s_pred_unclip"] = df_m["s_pred"]

# Cross-split near-duplicate detection (dHash <= 4)
cross_neardup_ids, cross_neardup_pairs = set(), []
if "dhash_hex" in df_man.columns and df_man["dhash_hex"].notna().all():
    dhashes = np.array([int(str(h), 16) for h in df_man["dhash_hex"].values], dtype=np.uint64)
    pop8 = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
    xor_m = np.bitwise_xor(dhashes[:, None], dhashes[None, :])
    ham = np.zeros(xor_m.shape, dtype=np.uint8)
    for sh in range(0, 64, 8):
        ham += pop8[(xor_m >> np.uint64(sh)) & np.uint64(0xFF)]
    iu, ju = np.triu_indices(len(df_man), k=1)
    sp_man, id_man = df_man["split"].values, df_man["image_id"].astype(str).values
    for k in np.where(ham[iu, ju] <= 4)[0]:
        a, b = int(iu[k]), int(ju[k])
        if sp_man[a] != sp_man[b]:
            cross_neardup_ids.update([id_man[a], id_man[b]])
            cross_neardup_pairs.append((id_man[a], sp_man[a], id_man[b], sp_man[b], int(ham[a, b])))

df_m["is_cross_neardup"] = df_m["image_id"].astype(str).isin(cross_neardup_ids)
df_m["s_gt_unclip"] = np.where(df_m["leaf_area_px"] > 0, 100.0 * df_m["lesion_raw_px"] / df_m["leaf_area_px"], 0.0)

def sev_idx_arr(arr: np.ndarray) -> np.ndarray:
    return np.select([arr <= 0.0, arr <= 10.0, arr <= 20.0, arr <= 30.0], [0, 1, 2, 3], default=4)

df_m["severity_idx_unclip"] = sev_idx_arr(df_m["s_gt_unclip"].values)
df_m["pred_idx_unclip"]     = sev_idx_arr(df_m["s_pred_unclip"].values)
n_gt_shift_unclip = int((df_m["severity_idx_unclip"] != df_m["severity_idx"]).sum())
print(f"  - Cross-split near-dup flagged IDs (dHash<=4): {len(cross_neardup_ids)} ({len(cross_neardup_pairs)} pairs)")
print(f"  - GT class shift if lesion spillover NOT clipped: {n_gt_shift_unclip}/{len(df_m)} images")

sens_img_rows = []
for sp_nm, p_cols in [
    ("valid", [f"p_cal_loo_c{k}" for k in range(5)]),
    ("test",  [f"p_cal_c{k}" for k in range(5)]),
]:
    d_sp = df_m[df_m["split"] == sp_nm].copy().reset_index(drop=True)
    subsets = [
        ("all_locked", np.ones(len(d_sp), dtype=bool)),
        ("excl_cross_neardup", ~d_sp["is_cross_neardup"].values),
        ("excl_spillover_gt5pct", d_sp["spillover_ratio"].values <= 0.05),
        ("excl_any_spillover", d_sp["spillover_px"].values == 0),
        ("near_boundary_only", d_sp["near_boundary"].values.astype(bool)),
        ("non_boundary_only", ~d_sp["near_boundary"].values.astype(bool)),
        ("diseased_only", d_sp["gt_diseased"].values.astype(bool)),
        ("healthy_only", ~d_sp["gt_diseased"].values.astype(bool)),
    ]
    for sub_nm, mask in subsets:
        if mask.sum() < 2:
            continue
        ds = d_sp.loc[mask]
        P_s = ds[p_cols].to_numpy(dtype=np.float64)
        y_s = ds["severity_idx"].to_numpy(dtype=int)
        sc = score_multiclass(P_s, y_s, K=5)
        if np.unique(y_s).size < 2 and np.unique(P_s.argmax(axis=1)).size < 2:
            sc["QWK"] = np.nan
        hd_m = float(ds.loc[ds["gt_diseased"], "lesion_dice_diseased"].mean()) if ds["gt_diseased"].any() else np.nan
        sens_img_rows.append({
            "split": sp_nm, "subset": sub_nm, **sc,
            "sev_MAE_pp": round(float(np.mean(np.abs(ds["s_gt"].values - ds["s_pred"].values))), 4),
            "leaf_Dice": round(float(ds["leaf_dice"].mean()), 4),
            "lesion_Dice_dis": round(hd_m, 4) if not np.isnan(hd_m) else np.nan,
        })
    y_u, yp_u = d_sp["severity_idx_unclip"].to_numpy(dtype=int), d_sp["pred_idx_unclip"].to_numpy(dtype=int)
    sens_img_rows.append({
        "split": sp_nm, "subset": "unclipped_s_gt_vs_unclip_pred",
        "n": int(len(d_sp)), "NLL": np.nan, "Brier": np.nan, "RPS": np.nan, "ECE_10": np.nan,
        "QWK": round(float(cohen_kappa_score(y_u, yp_u, weights="quadratic", labels=[0, 1, 2, 3, 4])), 4),
        "ord_MAE": round(float(np.mean(np.abs(y_u - yp_u))), 4),
        "macro_F1": round(float(f1_score(y_u, yp_u, average="macro", labels=[0, 1, 2, 3, 4], zero_division=0)), 4),
        "acc": round(float(np.mean(y_u == yp_u)), 4),
        "sev_MAE_pp": round(float(np.mean(np.abs(d_sp["s_gt_unclip"].values - d_sp["s_pred_unclip"].values))), 4),
        "leaf_Dice": round(float(d_sp["leaf_dice"].mean()), 4),
        "lesion_Dice_dis": round(float(d_sp.loc[d_sp["gt_diseased"], "lesion_dice_diseased"].mean()), 4),
    })

df_sens_img = pd.DataFrame(sens_img_rows)
df_sens_img.to_csv(AUD_DIR / "image_sensitivity_audit.csv", index=False)
print("\nImage Sensitivity Audit (Valid-LOO & Test-Locked):")
print(df_sens_img[["split", "subset", "n", "NLL", "RPS", "QWK", "macro_F1", "sev_MAE_pp", "lesion_Dice_dis"]].to_string(index=False))

df_vt = df_m[df_m["split"].isin(["valid", "test"])].copy()
df_err = df_vt[df_vt["seg_pred_idx"] != df_vt["severity_idx"]].sort_values(["split", "boundary_dist_pp"])
err_cols = [c for c in [
    "split", "image_id", "severity_class", "seg_pred_cls", "s_gt", "s_pred",
    "interval_lo90", "interval_hi90", "boundary_dist_pp", "u_thresh",
    "max_prob", "spillover_px", "leaf_dice", "lesion_dice_diseased", "leaf_source",
] if c in df_err.columns]
df_err[err_cols].to_csv(AUD_DIR / "misclassified_cases.csv", index=False)
print(f"\nExact Misclassified Cases (Valid + Test total = {len(df_err)}/{len(df_vt)}):")
if len(df_err) > 0:
    disp_err = [c for c in ["split", "severity_class", "seg_pred_cls", "s_gt", "s_pred", "boundary_dist_pp", "spillover_px", "lesion_dice_diseased", "max_prob", "image_id"] if c in df_err.columns]
    print(df_err[disp_err].to_string(index=False))

te_sub = df_m[df_m["split"] == "test"]
print("\nPer-Class Test Report (ensemble_3seed):")
print(classification_report(te_sub["severity_idx"], te_sub["seg_pred_idx"], target_names=CLS_NAMES, digits=4))

# ------------------------------------------------------------------------------
# 4) [3/5] Frozen Sensor Standalone Audit
# ------------------------------------------------------------------------------
print("\n[3/5] Frozen Sensor Standalone Verification & Prior Alignment Check ...")
df_sen = pd.read_parquet(SENSOR_DIR / "sensor_fusion_ready.parquet")
df_sen["_split"] = df_sen["spatial_split"].astype(str).str.strip().str.lower()

def decode_y_cls(ser: pd.Series) -> np.ndarray:
    if np.issubdtype(ser.dtype, np.number):
        return ser.to_numpy(dtype=np.float64)
    mp = {"low": 0.0, "mod": 1.0, "moderate": 1.0, "med": 1.0, "high": 2.0, "severe": 2.0}
    return ser.astype(str).str.strip().str.lower().map(mp).to_numpy(dtype=np.float64)

df_sen["_y"] = decode_y_cls(df_sen["y_cls"])
print(f"  - y_cls unique raw={df_sen['y_cls'].unique().tolist()} | decoded={pd.Series(df_sen['_y']).value_counts().sort_index().to_dict()}")
print(f"  - time_era counts: {df_sen['time_era'].value_counts().to_dict()}")
print(f"  - eval_track counts: {df_sen['eval_track'].value_counts().to_dict()}")
print(f"  - _is_apr_sep counts: {df_sen['_is_apr_sep'].value_counts().to_dict()}")
print(f"  - Unique stations per split: {df_sen.groupby('_split')['station_id'].nunique().to_dict()}")

pmon_path = SENSOR_DIR / "p_clim_monthly_prior.parquet"
if pmon_path.exists():
    df_pmon = pd.read_parquet(pmon_path)
    print(f"  - p_clim_monthly_prior.parquet shape={df_pmon.shape} | cols={list(df_pmon.columns)}")
    print(df_pmon.head(8).to_string(index=False))

def find_key_recursive(obj, key_substr):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if key_substr in k.lower():
                return k, v
            hit = find_key_recursive(v, key_substr)
            if hit is not None:
                return hit
    return None

p_clim_meta_aprsep = None
hit_pc = find_key_recursive(sensor_meta, "p_clim_apr_sep_train_core")
if hit_pc is not None and isinstance(hit_pc[1], dict):
    dpc = hit_pc[1]
    p_clim_meta_aprsep = np.array([dpc["low"], dpc["mod"], dpc["high"]], dtype=np.float64)
    p_clim_meta_aprsep /= p_clim_meta_aprsep.sum()
    print(f"  - sensor_metadata['{hit_pc[0]}'] = {np.round(p_clim_meta_aprsep, 6).tolist()}")

sen_models = [
    ("ens_p",   ["ens_p_low", "ens_p_mod", "ens_p_high"]),
    ("ord_p",   ["ord_p_low", "ord_p_mod", "ord_p_high"]),
    ("resil_p", ["resil_p_low", "resil_p_mod", "resil_p_high"]),
]
m_te = (df_sen["_split"] == "test").to_numpy()
slice_specs = [("test_all", m_te), ("test_apr_sep", m_te & df_sen["_is_apr_sep"].astype(bool).to_numpy())]
for tv in sorted(df_sen.loc[m_te, "eval_track"].dropna().unique().tolist()):
    slice_specs.append((f"test_track_{tv}", m_te & (df_sen["eval_track"].values == tv)))

sen_aud_rows = []
for sl_nm, sl_mask in slice_specs:
    if sl_mask.sum() == 0:
        continue
    ys = df_sen.loc[sl_mask, "_y"].to_numpy(dtype=np.float64)
    valid_m = ~np.isnan(ys)
    if not valid_m.any():
        continue
    ys_i = ys[valid_m].astype(int)
    for mn, cols in sen_models:
        if not all(c in df_sen.columns for c in cols):
            continue
        Pm = norm_probs(df_sen.loc[sl_mask, cols].to_numpy(dtype=np.float64))[valid_m]
        sc = score_multiclass(Pm, ys_i, K=3)
        y_hi = (ys_i == 2).astype(int)
        auc_hi = float(roc_auc_score(y_hi, Pm[:, 2])) if np.unique(y_hi).size == 2 else np.nan
        sen_aud_rows.append({"slice": sl_nm, "model": mn, **sc, "AUROC_high": round(auc_hi, 4) if not np.isnan(auc_hi) else np.nan})

df_sen_aud = pd.DataFrame(sen_aud_rows)
df_sen_aud.to_csv(AUD_DIR / "sensor_standalone_audit.csv", index=False)
print("\nFrozen Sensor Standalone Test Metrics (y_cls, 3-class low/mod/high):")
print(df_sen_aud[["slice", "model", "n", "NLL", "Brier", "RPS", "ECE_10", "QWK", "macro_F1", "AUROC_high"]].to_string(index=False))

# ------------------------------------------------------------------------------
# 5) [4/5] Fusion Sensitivity: Sensor Variant & P_clim Choice
# ------------------------------------------------------------------------------
print("\n[4/5] Fusion Sensitivity: Sensor Variant (ens/ord/resil) & P_clim(train_all vs apr_sep_core) ...")
P_img = np.array(cal_s3["p_img_train_prior"], dtype=np.float64)
P_img /= P_img.sum()
RISK_SCORES = np.array([0.0, 0.5, 1.0], dtype=np.float64)
Z_CEN = np.arange(5, dtype=np.float64) - float(P_img @ np.arange(5, dtype=np.float64))

def build_ipf_coupling(gamma, p_clim, p_base_c):
    shift = gamma * (RISK_SCORES - float(p_clim @ RISK_SCORES))[:, None] * Z_CEN[None, :]
    log_a = np.log(np.clip(p_base_c, EPS, 1.0)).copy()
    for _ in range(300):
        L = log_a[None, :] + shift
        L -= logsumexp(L, axis=1, keepdims=True)
        T = np.exp(L)
        marg = p_clim @ T
        if np.max(np.abs(marg - p_base_c)) < 1e-11:
            return T
        log_a += np.log(np.clip(p_base_c, EPS, 1.0)) - np.log(np.clip(marg, EPS, 1.0))
        log_a -= log_a.mean()
    return T

def bayes_fuse(P_vis, P_env_C, P_ref_prior):
    L = np.log(np.clip(P_vis, EPS, 1.0)) + np.log(np.clip(P_env_C, EPS, 1.0)) - np.log(np.clip(P_ref_prior, EPS, 1.0))
    L -= logsumexp(L, axis=1, keepdims=True)
    return np.exp(L)

df_v_va = df_cal[df_cal["split"] == "valid"].reset_index(drop=True)
df_v_te = df_cal[df_cal["split"] == "test"].reset_index(drop=True)
P_vis_va = df_v_va[[f"p_cal_loo_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
P_vis_te = df_v_te[[f"p_cal_c{k}" for k in range(5)]].to_numpy(dtype=np.float64)
cls_idxs_va = [np.where(df_v_va["severity_idx"].to_numpy(dtype=int) == k)[0] for k in range(5)]

m_tr_all = (df_sen["_split"] == "train").to_numpy()
m_te_apr = m_te & df_sen["_is_apr_sep"].astype(bool).to_numpy()

fus_var_rows = []
for mn, cols, pc_mode, w_mask, g_val in [
    ("ens_p",   ["ens_p_low", "ens_p_mod", "ens_p_high"],     "train_all",    m_te,     1.5),
    ("ens_p",   ["ens_p_low", "ens_p_mod", "ens_p_high"],     "apr_sep_core", m_te_apr, 1.5),
    ("ord_p",   ["ord_p_low", "ord_p_mod", "ord_p_high"],     "train_all",    m_te,     1.5),
    ("resil_p", ["resil_p_low", "resil_p_mod", "resil_p_high"], "train_all",  m_te,     1.5),
    ("ens_p",   ["ens_p_low", "ens_p_mod", "ens_p_high"],     "train_all",    m_te,     2.5),
    ("ens_p",   ["ens_p_low", "ens_p_mod", "ens_p_high"],     "apr_sep_core", m_te_apr, 2.5),
]:
    P_R_tr = norm_probs(df_sen.loc[m_tr_all, cols].to_numpy(dtype=np.float64))
    P_R_te = norm_probs(df_sen.loc[w_mask, cols].to_numpy(dtype=np.float64))
    if pc_mode == "apr_sep_core" and p_clim_meta_aprsep is not None and mn == "ens_p":
        p_clim_use = p_clim_meta_aprsep
    elif pc_mode == "apr_sep_core":
        m_tr_apr = m_tr_all & df_sen["_is_apr_sep"].astype(bool).to_numpy()
        p_clim_use = norm_probs(df_sen.loc[m_tr_apr, cols].to_numpy(dtype=np.float64)).mean(axis=0)
        p_clim_use /= p_clim_use.sum()
    else:
        p_clim_use = P_R_tr.mean(axis=0)
        p_clim_use /= p_clim_use.sum()

    T_g = build_ipf_coupling(g_val, p_clim_use, P_img)
    r_te = P_R_te @ RISK_SCORES
    idx_p99 = int(np.argmin(np.abs(r_te - np.quantile(r_te, 0.99))))
    pf_99 = bayes_fuse(P_vis_te, np.repeat((P_R_te[idx_p99] @ T_g)[None, :], len(P_vis_te), axis=0), P_img)
    flip_p99_pct = 100.0 * float((pf_99.argmax(axis=1) != P_vis_te.argmax(axis=1)).mean())
    flip_p99_c0 = 100.0 * float((pf_99[df_v_te["severity_idx"].values == 0].argmax(axis=1) != 0).mean())

    rng = np.random.default_rng(42)
    dnlls, drpss = [], []
    for _ in range(40):
        PRd = P_R_te[rng.integers(0, len(P_R_te), size=250)]
        Rt = np.clip((rng.random(250)[:, None] > np.cumsum(PRd, axis=1)).sum(axis=1), 0, 2)
        Ct = np.clip((rng.random(250)[:, None] > np.cumsum(T_g[Rt], axis=1)).sum(axis=1), 0, 4)
        Pv = P_vis_va[np.array([rng.choice(cls_idxs_va[c]) for c in Ct], dtype=int)]
        Pf = bayes_fuse(Pv, PRd @ T_g, P_img)
        dnlls.append(float(-np.log(np.clip(Pf[np.arange(250), Ct], EPS, 1.0)).mean()
                           + np.log(np.clip(Pv[np.arange(250), Ct], EPS, 1.0)).mean()))
        drpss.append(float(compute_rps_vec(Pf, Ct, 5).mean() - compute_rps_vec(Pv, Ct, 5).mean()))

    fus_var_rows.append({
        "sensor_model": mn, "p_clim_mode": pc_mode, "n_test_windows": int(len(P_R_te)),
        "gamma": g_val, "p_clim_low": round(float(p_clim_use[0]), 4), "p_clim_high": round(float(p_clim_use[2]), 4),
        "P99_flip_all_pct": round(flip_p99_pct, 2), "P99_flip_C0_pct": round(flip_p99_c0, 2),
        "dNLL_mean": round(float(np.mean(dnlls)), 5), "dRPS_mean": round(float(np.mean(drpss)), 5),
    })

df_fus_var = pd.DataFrame(fus_var_rows)
df_fus_var.to_csv(AUD_DIR / "fusion_variant_sensitivity.csv", index=False)
print(df_fus_var.to_string(index=False))

# ------------------------------------------------------------------------------
# 6) [5/5] Figures, Paper Master Table, Manuscript Pack & Dataset Swap Guide
# ------------------------------------------------------------------------------
print("\n[5/5] Generating Publication Figures, Master Metrics CSV & Manuscript Pack ...")

# Figure 1: Valid & Test Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
for ax, sp_nm, ttl in [(axes[0], "valid", "Valid (n=107)"), (axes[1], "test", "Test Locked (n=106)")]:
    d_sp = df_m[df_m["split"] == sp_nm]
    cm = confusion_matrix(d_sp["severity_idx"], d_sp["seg_pred_idx"], labels=[0, 1, 2, 3, 4])
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i,j]}\n({100*cm_norm[i,j]:.0f}%)", ha="center", va="center",
                    fontsize=8.5, color="white" if cm_norm[i, j] > 0.55 else "#222222",
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5)); ax.set_xticklabels(CLS_NAMES)
    ax.set_yticks(range(5)); ax.set_yticklabels(CLS_NAMES)
    ax.set_xlabel("Predicted Severity Class"); ax.set_ylabel("Ground-Truth Severity Class")
    qwk_v = cohen_kappa_score(d_sp["severity_idx"], d_sp["seg_pred_idx"], weights="quadratic", labels=[0, 1, 2, 3, 4])
    ax.set_title(f"{ttl} | QWK = {qwk_v:.4f}")
plt.suptitle(f"PLB Severity Confusion Matrices — {winner_s2['winner_arch']} (3-Seed Ensemble + 4x TTA, {IMG_VER})", fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(AUD_DIR / "confusion_matrices_valid_test.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 2: 3-Panel Error, Sensor Standalone & Robustness Summary
fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6))
d_dis = df_vt[df_vt["gt_diseased"]].copy()
is_err = (d_dis["seg_pred_idx"] != d_dis["severity_idx"]).values
axes[0].scatter(d_dis.loc[~is_err, "boundary_dist_pp"], np.abs(d_dis.loc[~is_err, "s_gt"] - d_dis.loc[~is_err, "s_pred"]),
                c="#2b5c8f", alpha=0.65, s=30, label="Correct Class")
axes[0].scatter(d_dis.loc[is_err, "boundary_dist_pp"], np.abs(d_dis.loc[is_err, "s_gt"] - d_dis.loc[is_err, "s_pred"]),
                c="#b22222", s=65, marker="X", zorder=5, label=f"Misclassified (n={is_err.sum()})")
axes[0].axvline(1.5, ls=":", color="#444444", lw=1.1, label="Near-boundary +/-1.5 pp")
axes[0].set_xlabel("Distance to Nearest Class Boundary (pp)"); axes[0].set_ylabel("|S_GT - S_pred| (pp)")
axes[0].set_title("Diseased Errors Concentrate at Boundaries"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

s_sub = df_sen_aud[df_sen_aud["slice"] == "test_all"]
if len(s_sub) > 0:
    xs = np.arange(len(s_sub))
    axes[1].bar(xs - 0.18, s_sub["NLL"], 0.34, label="NLL (3-class)", color="#2b5c8f")
    axes[1].bar(xs + 0.18, s_sub["RPS"], 0.34, label="RPS (ordinal)", color="#d97a2b")
    for i, r in enumerate(s_sub.itertuples()):
        axes[1].text(i - 0.18, r.NLL + 0.015, f"{r.NLL:.3f}", ha="center", fontsize=8)
        axes[1].text(i + 0.18, r.RPS + 0.015, f"{r.RPS:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(s_sub["model"], fontsize=9)
    axes[1].set_ylabel("Score (lower = better)"); axes[1].set_title(f"Frozen Sensor Standalone (Test, n={s_sub['n'].iloc[0]})")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)

va_sp = df_sens_img[df_sens_img["split"] == "valid"].set_index("subset")
sub_defs = [("all_locked", "All"), ("excl_cross_neardup", "No Near-Dup"),
            ("excl_spillover_gt5pct", "Spill<=5%"), ("excl_any_spillover", "Zero Spill")]
plot_keys = [(k, lbl) for k, lbl in sub_defs if k in va_sp.index]
if plot_keys:
    vals_n = [float(va_sp.loc[k, "NLL"]) for k, _ in plot_keys]
    vals_q = [float(va_sp.loc[k, "QWK"]) for k, _ in plot_keys]
    lbls_u = [f"{lbl}\n(n={int(va_sp.loc[k, 'n'])})" for k, lbl in plot_keys]
    xp = np.arange(len(vals_n))
    ax_r = axes[2].twinx()
    axes[2].bar(xp, vals_n, 0.45, color="#5c8ab8", alpha=0.85, label="Valid-LOO NLL")
    ax_r.plot(xp, vals_q, color="#b22222", marker="o", lw=2, label="Valid QWK")
    axes[2].set_xticks(xp); axes[2].set_xticklabels(lbls_u, fontsize=8.2)
    axes[2].set_ylabel("NLL (lower = better)", color="#2b5c8f")
    ax_r.set_ylabel("QWK (higher = better)", color="#b22222"); ax_r.set_ylim(0.95, 1.002)
    axes[2].set_title("Valid-LOO Robustness to Flagged Images"); axes[2].grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(AUD_DIR / "error_and_sensitivity_summary.png", dpi=200)
plt.close(fig)

# Master Paper Metrics CSV (computed directly, zero backslash-in-fstring syntax)
ens_va_txt, ens_va_d = fmt_ens_metrics(df_m[df_m["split"] == "valid"])
ens_te_txt, ens_te_d = fmt_ens_metrics(df_m[df_m["split"] == "test"])
n_exact_cross = audit_s1.get("leakage_gate", {}).get("exact_cross_split_groups", "N/A")

master_rows = [
    {"stage": "Stage 1", "component": f"Dataset ({IMG_VER})", "split": "all",
     "metric": "n_images / exact_cross_dup / near_cross_dup",
     "value": f"{len(df_man)} / {n_exact_cross} / {len(cross_neardup_pairs)}"},
]
scr_path = VIS_DIR / "screen_comparison.csv"
if scr_path.exists():
    df_scr = pd.read_csv(scr_path)
    v1_m = df_scr[(df_scr["model"] == "V1_SegOnly_seg_head") & (df_scr["split"] == "test")]
    if len(v1_m) > 0:
        r1 = v1_m.iloc[0]
        master_rows.append({
            "stage": "Stage 2", "component": "V1_SegOnly (s42)", "split": "test",
            "metric": "QWK / macro_F1 / sev_MAE% / DisDice",
            "value": f"{r1['QWK']:.4f} / {r1['macro_F1']:.4f} / {r1['severity_MAE_pct']:.4f} / {r1['lesion_Dice_diseased']:.4f}",
        })

ps_q75 = fus_s4["paired_deltas_fusion_minus_visual"]["prior_shift_HighRisk_Q75_Season"]
inv_ck = fus_s4["invariance_checks"]
cal_tm = cal_s3["test_locked_metrics"]
cal_cv = cal_s3["conformal_coverage"]
master_rows.extend([
    {"stage": "Stage 2", "component": f"{winner_s2['winner_arch']} (3-seed ens)", "split": "valid",
     "metric": "QWK / ord_MAE / macro_F1 / sev_MAE% / LfDice / DisDice / HFP%", "value": ens_va_txt},
    {"stage": "Stage 2", "component": f"{winner_s2['winner_arch']} (3-seed ens)", "split": "test",
     "metric": "QWK / ord_MAE / macro_F1 / sev_MAE% / LfDice / DisDice / HFP%", "value": ens_te_txt},
    {"stage": "Stage 3", "component": cal_s3["winner_calibrator"], "split": "test_locked",
     "metric": "NLL / Brier / RPS / ECE_10 / AURC / Conformal90_dis",
     "value": f"{cal_tm['NLL']:.5f} / {cal_tm['Brier']:.5f} / {cal_tm['RPS']:.5f} / {cal_tm['ECE_10']:.5f} / {cal_tm['AURC']:.5f} / {100*cal_cv['test_diseased']:.1f}%"},
    {"stage": "Stage 4", "component": "Invariance Check", "split": "all",
     "metric": "IPF_marg_err / clim_inv_err",
     "value": f"{inv_ck['ipf_marginal_max_err']:.2e} / {inv_ck['climatology_fusion_max_err']:.2e}"},
    {"stage": "Stage 4", "component": "Prior-Shift Q75 (g=2.5)", "split": "semi_syn_val_loo",
     "metric": "dNLL [p05, p95]", "value": f"{ps_q75['dNLL_mean']:+.5f} {ps_q75['dNLL_p05_p95']}"},
])
ens_te_sen = df_sen_aud[(df_sen_aud["slice"] == "test_all") & (df_sen_aud["model"] == "ens_p")]
if len(ens_te_sen) > 0:
    er = ens_te_sen.iloc[0]
    master_rows.append({
        "stage": "Stage 0", "component": "Frozen Sensor (ens_p)", "split": "test_all",
        "metric": "n / NLL / Brier / RPS / QWK / macro_F1 / AUROC_high",
        "value": f"{int(er['n'])} / {er['NLL']:.5f} / {er['Brier']:.5f} / {er['RPS']:.5f} / {er['QWK']:.4f} / {er['macro_F1']:.4f} / {er['AUROC_high']:.4f}",
    })
pd.DataFrame(master_rows).to_csv(AUD_DIR / "paper_master_metrics.csv", index=False)

final_audit = {
    "image_version": IMG_VER,
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "integrity": {
        "version_chain_ok": version_chain_ok,
        "dataset_sha256_chain_ok": dataset_chain_ok,
        "dataset_sha256": sha_vals[0],
        "bundle_tar_sha256_ok": tar_ok,
        "frozen_sensor_all_sha256_ok": frozen_all_ok,
        "frozen_sensor_files_verified": len(frozen_checks),
    },
    "image_audit_flags": {
        "cross_split_near_dup_pairs": len(cross_neardup_pairs),
        "cross_split_near_dup_ids": sorted(cross_neardup_ids),
        "gt_class_shifts_if_unclipped": n_gt_shift_unclip,
        "n_misclassified_valid": int((df_m[df_m["split"] == "valid"]["seg_pred_idx"] != df_m[df_m["split"] == "valid"]["severity_idx"]).sum()),
        "n_misclassified_test": int((df_m[df_m["split"] == "test"]["seg_pred_idx"] != df_m[df_m["split"] == "test"]["severity_idx"]).sum()),
    },
    "ensemble_valid_metrics": ens_va_d,
    "ensemble_test_metrics": ens_te_d,
    "sensor_standalone_test_all": ens_te_sen.to_dict(orient="records")[0] if len(ens_te_sen) > 0 else {},
    "p_clim_meta_apr_sep_core": p_clim_meta_aprsep.tolist() if p_clim_meta_aprsep is not None else None,
}
(AUD_DIR / "final_audit_report.json").write_text(json.dumps(final_audit, indent=2), encoding="utf-8")

# Manuscript Pack & Swap Guide (no literal triple-backticks inside Python code!)
BT = chr(96) * 3
md_lines = [
    f"# PLB Phase-2 Final Manuscript Pack ({IMG_VER})",
    f"- Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
    f"- dataset_sha256: {sha_vals[0]}",
    f"- Sensor Branch: frozen_sensor/ (47 stations, {len(df_sen)} windows, SHA-256 verified={frozen_all_ok})",
    "",
    "## Key Paper Claims (Strictly Verified)",
    f"1. **Visual Ensemble ({winner_s2['winner_arch']}, 3-seed + 4x TTA):** Valid QWK={ens_va_d['QWK']:.4f}, Test QWK={ens_te_d['QWK']:.4f}, ord_MAE={ens_te_d['ord_MAE']:.4f}, macro_F1={ens_te_d['macro_F1']:.4f}, sev_MAE={ens_te_d['sev_MAE_pct']:.4f}%, leaf_Dice={ens_te_d['leaf_Dice']:.4f}, lesion_Dice(dis)={ens_te_d['lesion_Dice_diseased']:.4f}, healthy_FP={ens_te_d['healthy_FP_rate_pct']:.1f}%.",
    f"2. **Zero-Inflated Calibration:** {cal_s3['winner_calibrator']} achieves Test NLL={cal_tm['NLL']:.5f}, RPS={cal_tm['RPS']:.5f}, ECE={cal_tm['ECE_10']:.5f}, AURC={cal_tm['AURC']:.5f}, and 90% Split-Conformal diseased coverage={100*cal_cv['test_diseased']:.1f}% ({cal_cv['test_mean_width_dis_pp']:.2f} pp mean width).",
    f"3. **Bayesian Weather x Visual Fusion:** Exact climatology invariance={inv_ck['climatology_fusion_max_err']:.2e}; High-Risk Q75 prior-shift (gamma=2.5) dNLL={ps_q75['dNLL_mean']:+.5f} {ps_q75['dNLL_p05_p95']}. Images and weather stations are unlinked cohorts.",
    "",
    "## Mandatory Limitations & Disclosure",
    f"- Cross-split near-duplicate check found {len(cross_neardup_pairs)} pairs (dHash <= 4); see image_sensitivity_audit.csv.",
    f"- GT class shifts if lesion spillover is NOT clipped: {n_gt_shift_unclip}/{len(df_m)} images.",
    "- Stage 4 paired benchmarks are semi-synthetic Monte Carlo using real weather posteriors and real leaf residuals.",
]
(AUD_DIR / "manuscript_pack.md").write_text("\n".join(md_lines), encoding="utf-8")

swap_guide = "\n".join([
    "# How to Swap in a New Image Dataset (images_v2, images_v3, ...)",
    "",
    "Zero downstream code changes are required:",
    f"1. Place verified dataset.tar at {Path(CFG['paths']['data_registry_root'])}/images_v2/dataset.tar",
    "   (root files: dataset_index.csv, images/{train,valid,test}/*, leaf_masks/..., lesion_masks/...).",
    "2. Edit ONLY ONE line in pipeline_config.yaml:",
    f"{BT}yaml",
    "active_image_version: images_v2",
    BT,
    "3. Run Stages 1 -> 2 (T4 GPU) -> 3 -> 4 -> 5 serially. Outputs land in runs/images_v2/.",
])
(Path(CFG["paths"]["data_registry_root"]) / "SWAP_DATASET_GUIDE.md").write_text(swap_guide, encoding="utf-8")

print(f"\n  - Saved -> {AUD_DIR / 'final_audit_report.json'}")
print(f"  - Saved -> {AUD_DIR / 'paper_master_metrics.csv'}")
print(f"  - Saved -> {AUD_DIR / 'image_sensitivity_audit.csv'}")
print(f"  - Saved -> {AUD_DIR / 'misclassified_cases.csv'}")
print(f"  - Saved -> {AUD_DIR / 'sensor_standalone_audit.csv'}")
print(f"  - Saved -> {AUD_DIR / 'fusion_variant_sensitivity.csv'}")
print(f"  - Saved -> {AUD_DIR / 'manuscript_pack.md'}")
print(f"  - Saved -> {AUD_DIR / 'confusion_matrices_valid_test.png'}, error_and_sensitivity_summary.png")
print(f"  - Saved -> {Path(CFG['paths']['data_registry_root']) / 'SWAP_DATASET_GUIDE.md'}")
print(f"\n[STAGE 5 COMPLETE — ENTIRE PHASE-2 PIPELINE (STAGES 0-5) SEALED FOR {IMG_VER}]")

"""
# New Section
"""

import yaml
from pathlib import Path

try:
    from google.colab import drive
    MYDRIVE = Path("/content/drive/MyDrive")
    if not MYDRIVE.exists() or not any(MYDRIVE.iterdir()):
        drive.mount("/content/drive")
except ImportError:
    MYDRIVE = Path("/content/drive/MyDrive")

WS = MYDRIVE / "2nd Phase PLB Workspace"
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing config on Drive: {CFG_PATH}"

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER = CFG["active_image_version"]
REG_DIR = Path(CFG["paths"]["data_registry_root"])
RUN_DIR = Path(CFG["paths"]["runs_root"]) / IMG_VER

required = [
    CFG_PATH,
    WS / "frozen_sensor" / "sensor_fusion_ready.parquet",
    WS / "frozen_sensor" / "FREEZE_MANIFEST.json",
    REG_DIR / IMG_VER / "dataset.tar",
    REG_DIR / "SWAP_DATASET_GUIDE.md",
    RUN_DIR / "01_manifest" / "image_manifest.csv",
    RUN_DIR / "02_visual_models" / "visual_preds_raw.parquet",
    RUN_DIR / "02_visual_models" / "winner_info.json",
    RUN_DIR / "03_calibration" / "visual_probs_calibrated.parquet",
    RUN_DIR / "03_calibration" / "calibration_params.json",
    RUN_DIR / "04_fusion" / "fusion_summary.json",
    RUN_DIR / "05_final_audit" / "final_audit_report.json",
    RUN_DIR / "05_final_audit" / "paper_master_metrics.csv",
    RUN_DIR / "05_final_audit" / "manuscript_pack.md",
]

missing = 0
for p in required:
    try:
        label = str(p.relative_to(WS))
    except ValueError:
        label = str(p)
    if p.exists():
        print(f"  [OK]   {label} ({p.stat().st_size/1e6:.2f} MB)")
    else:
        print(f"  [MISS] {label}")
        missing += 1

print("\nStatus:", "ALL ARTIFACTS SAVED ON GOOGLE DRIVE!" if missing == 0 else f"MISSING {missing} FILE(S)!")
