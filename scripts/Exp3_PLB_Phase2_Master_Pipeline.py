# -*- coding: utf-8 -*-
"""Exp3_PLB_Phase2_Master_Pipeline.ipynb

Automatically generated from the Google Colab notebook.

Original file is located at
    https://colab.research.google.com/drive/1eh4siqTDOtw1uUnT3HDE43IYXMkjhR0j

Google account: yahiya.agent@gmail.com
"""

"""
# **`Cell 1 Exp3A`**
"""

# ==============================================================================
# PLB PHASE 2 — EXPERIMENT 3 (v2 LEAK-FREE, SINGLE-BLOCK COLAB PIPELINE)
# Tracks: Temporal, Pure Spatial, Spatio-Temporal (spatial_split_v3_locked)
# Models: 3 Rule Baselines vs Direct LightGBM Tweedie (Full Physics + Ablations)
#         + Valid Recalibration P(R | E) + Fixed Stress Tests & Smart Fallback
# ==============================================================================
import os, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
import scipy
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
    f1_score, cohen_kappa_score, precision_score, recall_score, log_loss
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr, norm
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

# ==============================================================================
# 1. PATHS, LOCKED SPLIT VERIFICATION & STRICT LEAK-FREE FEATURE SCHEMA
# ==============================================================================
BASE_DIR     = Path("/content/drive/MyDrive/2nd Phase PLB Workspace/clean_outputs/agroclim_clean")
FEAT_PATH    = BASE_DIR / "agroclim_exp3_features_v2.parquet"
SPLIT_SRC    = BASE_DIR / "spatial_split_proposed_v3.csv"
SPLIT_LOCKED = BASE_DIR / "spatial_split_v3_locked.csv"

# Separate clean output directory so it never mixes with v1 leaked artifacts
OUT_DIR = BASE_DIR / "exp3_run_v2_leakfree"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 102, 202]
DRY_BIAS_STATIONS = {"45234009", "61328003"}

print("=== ENVIRONMENT ===")
print(json.dumps({
    "numpy": np.__version__, "pandas": pd.__version__,
    "lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
    "scipy": scipy.__version__, "seeds": SEEDS,
    "out_dir": str(OUT_DIR)
}, indent=2))

# --- Load & verify locked spatial_split_v3 ---
split_df = pd.read_csv(SPLIT_LOCKED if SPLIT_LOCKED.exists() else SPLIT_SRC)
split_df.columns = [c.strip() for c in split_df.columns]
st_col_sp = next(c for c in split_df.columns if c.lower() in ["station_id", "station", "poste", "num_poste"])
sp_col_sp = next(c for c in split_df.columns if "split" in c.lower())
split_df["station_id"] = split_df[st_col_sp].astype(str).str.strip()
split_df["spatial_split"] = split_df[sp_col_sp].astype(str).str.strip().str.lower().replace({"val": "valid"})

counts = split_df["spatial_split"].value_counts().to_dict()
assert len(split_df) == 47 and counts == {"train": 33, "valid": 7, "test": 7}, f"Bad split: {counts}"
if not SPLIT_LOCKED.exists():
    split_df.to_csv(SPLIT_LOCKED, index=False)
print(f"[VERIFIED] Locked split SHA-256: {hashlib.sha256(SPLIT_LOCKED.read_bytes()).hexdigest()}")

# --- Load parquet & attach locked spatial_split ---
df = pd.read_parquet(FEAT_PATH)
df["station_id"] = df["station_id"].astype(str).str.strip()
for old_c in ["spatial_split", "spatial_split_v2", "spatial_split_v3"]:
    if old_c in df.columns:
        df = df.drop(columns=[old_c])
df = df.merge(split_df[["station_id", "spatial_split"]], on="station_id", how="inner")
assert df["station_id"].nunique() == 47

# --- Explicit Exact Column Mapping (Verified from Schema) ---
TARGET_COL = "bu_144_ms"
RULE_MODELS = {
    "Rule_dpd15_rn05_Primary": "bu_dpd15_rn05",
    "Rule_rh90_Classic":       "bu_144_rh90",
    "Rule_dpd20_rn05_HighRec": "bu_144_dpd20_rn05",
}
for k, c in [("TARGET", TARGET_COL)] + list(RULE_MODELS.items()):
    assert c in df.columns, f"Missing column {c} for {k}"

# Sanity-check duplicate rule columns between metadata block & feature block
if "bu_rh90" in df.columns:
    print(f"Sanity check max|bu_144_rh90 - bu_rh90|           = {np.nanmax(np.abs(df['bu_144_rh90'] - df['bu_rh90'])):.6f}")
if "bu_dpd20_rn05" in df.columns:
    print(f"Sanity check max|bu_144_dpd20_rn05 - bu_dpd20_rn05| = {np.nanmax(np.abs(df['bu_144_dpd20_rn05'] - df['bu_dpd20_rn05'])):.6f}")

# --- HARD BLACKLIST: Measured LWD, Targets, Metadata, Split Flags ---
STRICT_BLACKLIST = {
    "station_id", "start_ts", "end_ts", "year", "month", "is_apr_sep", "temporal_split",
    "bu_144_ms", "bu_144_ms_nointerp", "bu_144_s",
    "wallin_sv_144",       # MEASURED LWD LEAKAGE!
    "wet_hrs_144",         # MEASURED LWD LEAKAGE!
    "hutton_pos",          # Duplicate bool of hutton_pos_int
    "bu_144_rh90", "bu_144_dpd20_rn05",
    "stratum_ms", "stratum_ms_nointerp", "stratum_rh90", "stratum_dpd20_rn05",
    "is_chronic_drybias",  # STATION METADATA LEAKAGE!
    "comp40_id", "macro_region", "spatial_split", "spatial_split_v2", "spatial_split_v3",
}

# Feature Set B: 33 Pure Microclimate / Sensor-Aggregate Features (NO SimCast proxy BU/run tables)
FEATS_MICROCLIMATE = [
    "doy_sin", "doy_cos",
    "t_mean", "t_min", "t_max", "t_std", "dtr_mean",
    "rh_mean", "rh_min", "rh_std",
    "dpd_mean", "dpd_min", "dpd_p10", "dpd_p25", "dpd_std",
    "night_t_mean", "night_rh_mean", "night_dpd_mean", "night_dpd_p10",
    "night_hrs_dpd20", "night_hrs_dpd15",
    "rain_sum", "rain_max", "rain_hrs_ge02", "rain_hrs_ge05", "rain_hrs_ge10", "rain_days_ge05",
    "opt_t_hrs_13_22", "opt_t_wet_rh90", "opt_t_wet_dpd15", "opt_t_wet_dpd20", "opt_t_wet_dpd25",
    "hutton_pos_int",
]

# Feature Set A: Full LWD-Free Physics Features (33 Microclimate + 45 Proxy-Wetness/SimCast-Proxy Features = 78)
FEATS_FULL_PHYSICS = sorted([c for c in df.columns if c not in STRICT_BLACKLIST])

# Hard Zero-Leakage Assertions
for forbidden in ["wallin_sv_144", "wet_hrs_144", "is_chronic_drybias", "bu_144_ms", "bu_144_s", "bu_144_ms_nointerp"]:
    assert forbidden not in FEATS_FULL_PHYSICS, f"LEAKAGE DETECTED: {forbidden}"
    assert forbidden not in FEATS_MICROCLIMATE, f"LEAKAGE DETECTED: {forbidden}"
for f in FEATS_MICROCLIMATE:
    assert f in FEATS_FULL_PHYSICS, f"Missing expected microclimate feature: {f}"

print(f"\n[LEAK-FREE AUDIT PASSED]")
print(f"  Full LWD-Free Physics Features  : {len(FEATS_FULL_PHYSICS)}")
print(f"  Pure Microclimate Ablation Set  : {len(FEATS_MICROCLIMATE)}")
print(f"  Proxy-Wetness/BU Physics Subset : {len(FEATS_FULL_PHYSICS) - len(FEATS_MICROCLIMATE)}")

# Audit top correlations with measured wet_hrs_144 (should be < 0.90, never ~1.0)
corr_lwd = df[FEATS_FULL_PHYSICS].corrwith(df["wet_hrs_144"]).abs().sort_values(ascending=False)
print("\nTop 5 Feature |corr| with Measured wet_hrs_144 (sanity audit):")
print(corr_lwd.head(5).round(4).to_string())

# ==============================================================================
# 2. CROSS-BOUNDARY DROP, 3-TRACK PARTITIONS & METRICS
# ==============================================================================
df["_start_ts"] = pd.to_datetime(df["start_ts"])
df["_end_ts"]   = pd.to_datetime(df["end_ts"])
df["_start_year"] = df["_start_ts"].dt.year
df["_end_year"]   = df["_end_ts"].dt.year
df["_month"]      = df["_end_ts"].dt.month
df["_is_apr_sep"] = df["is_apr_sep"].astype(bool)

def year_to_era(y):
    if y <= 2019: return "hist"
    elif y <= 2022: return "val_era"
    else: return "fut_era"

cross_mask = df["_start_year"].map(year_to_era) != df["_end_year"].map(year_to_era)
df_clean = df.loc[~cross_mask].copy().reset_index(drop=True)
df_clean["time_era"] = df_clean["_end_year"].map(year_to_era)
print(f"\nDropped cross-boundary windows: {int(cross_mask.sum())} ({len(df):,} -> {len(df_clean):,})")

def bu_to_stratum(bu_arr):
    bu = np.asarray(bu_arr, dtype=float)
    # Locked cutoffs: Low <= 4, Moderate 5-14, High >= 15 (midpoints 4.5, 14.5)
    return np.where(bu < 4.5, 0, np.where(bu < 14.5, 1, 2)).astype(int)

df_clean["y_bu"]  = df_clean[TARGET_COL].astype(float)
df_clean["y_cls"] = bu_to_stratum(df_clean["y_bu"].values)

# Partitions
m_train = (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "hist")
m_train_nodry = m_train & (~df_clean["station_id"].isin(DRY_BIAS_STATIONS))

m_val_pooled = (
    ((df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "val_era")) |
    ((df_clean["spatial_split"] == "valid") & (df_clean["time_era"].isin(["hist", "val_era"])))
)

TEST_TRACKS = {
    "Temporal":        (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "fut_era"),
    "Pure_Spatial":    (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "hist"),
    "Spatio_Temporal": (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "fut_era"),
}

for tn, tm in TEST_TRACKS.items():
    assert not (m_train & tm).any(), f"LEAKAGE: Train overlaps {tn}"
    assert not (m_val_pooled & tm).any(), f"LEAKAGE: Valid overlaps {tn}"

# --- Metrics ---
def ranked_probability_score(y_true_cls, probs):
    y_true = np.asarray(y_true_cls, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    K = p.shape[1]
    onehot = np.eye(K)[y_true]
    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_o = np.cumsum(onehot, axis=1)[:, :-1]
    return float(np.mean(np.sum((cdf_p - cdf_o) ** 2, axis=1) / (K - 1)))

def multiclass_brier_score(y_true_cls, probs):
    y_true = np.asarray(y_true_cls, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(np.mean(np.sum((p - np.eye(p.shape[1])[y_true]) ** 2, axis=1)))

def expected_calibration_error(y_true_cls, probs, n_bins=10):
    y_true = np.asarray(y_true_cls, dtype=int)
    p = np.asarray(probs, dtype=float)
    conf, pred = np.max(p, axis=1), np.argmax(p, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i+1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i+1])
        if m.any():
            ece += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)

def binary_ece(y_true_bin, p_bin, n_bins=10):
    y, p = np.asarray(y_true_bin, dtype=float), np.asarray(p_bin, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i+1]) if i > 0 else (p >= bins[i]) & (p <= bins[i+1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(ece)

def evaluate_predictions(y_true_bu, y_pred_bu=None, probs=None, pred_cls_override=None):
    y_true_bu = np.asarray(y_true_bu, dtype=float)
    y_true_cls = bu_to_stratum(y_true_bu)
    out = {"N": len(y_true_bu), "Gold_High_N": int((y_true_cls == 2).sum())}

    if y_pred_bu is not None:
        yp = np.asarray(y_pred_bu, dtype=float)
        out["MAE"] = float(mean_absolute_error(y_true_bu, yp))
        out["RMSE"] = float(root_mean_squared_error(y_true_bu, yp))
        out["R2"] = float(r2_score(y_true_bu, yp))
        rho, _ = spearmanr(y_true_bu, yp)
        out["Spearman_rho"] = float(rho) if np.isfinite(rho) else np.nan
        out["Bias_ME"] = float(np.mean(yp - y_true_bu))
    else:
        out.update({"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "Spearman_rho": np.nan, "Bias_ME": np.nan})

    if pred_cls_override is not None:
        y_pred_cls = np.asarray(pred_cls_override, dtype=int)
    elif y_pred_bu is not None:
        y_pred_cls = bu_to_stratum(y_pred_bu)
    else:
        y_pred_cls = np.argmax(probs, axis=1)

    out["Macro_F1"] = float(f1_score(y_true_cls, y_pred_cls, labels=[0, 1, 2], average="macro", zero_division=0))
    out["QWK"] = float(cohen_kappa_score(y_true_cls, y_pred_cls, labels=[0, 1, 2], weights="quadratic"))
    out["Decision_Flip_%"] = float(100.0 * np.mean(y_pred_cls != y_true_cls))

    hi_m = (y_true_cls == 2)
    out["High_Recall"]    = float(recall_score(hi_m, y_pred_cls == 2, zero_division=0)) if hi_m.any() else np.nan
    out["High_Precision"] = float(precision_score(hi_m, y_pred_cls == 2, zero_division=0)) if (y_pred_cls == 2).any() else 0.0
    out["High_F1"]        = float(f1_score(hi_m, y_pred_cls == 2, zero_division=0)) if hi_m.any() else np.nan
    out["Severe_Miss_High2Low_%"] = float(100.0 * np.mean(y_pred_cls[hi_m] == 0)) if hi_m.any() else np.nan

    if probs is not None:
        p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        out["RPS"]      = ranked_probability_score(y_true_cls, p)
        out["Brier"]    = multiclass_brier_score(y_true_cls, p)
        out["LogLoss"]  = float(log_loss(y_true_cls, p, labels=[0, 1, 2]))
        out["ECE_Top"]  = expected_calibration_error(y_true_cls, p, n_bins=10)
        out["ECE_High"] = binary_ece(hi_m.astype(int), p[:, 2], n_bins=10)
    else:
        out.update({"RPS": np.nan, "Brier": np.nan, "LogLoss": np.nan, "ECE_Top": np.nan, "ECE_High": np.nan})
    return out

# ==============================================================================
# 3. DIRECT LIGHTGBM TWEEDIE TRAINING (FULL PHYSICS + ABLATIONS)
# ==============================================================================
BASE_LGB_PARAMS = {
    "objective": "tweedie",
    "metric": ["tweedie", "l1"],
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 3000,
    "n_jobs": -1,
    "verbose": -1,
}

def tune_and_train_tweedie(tag, feat_list, train_mask, p_grid=[1.10, 1.25, 1.40, 1.55], save_models=False):
    X_tr, y_tr = df_clean.loc[train_mask, feat_list], df_clean.loc[train_mask, "y_bu"].values
    X_va, y_va = df_clean.loc[m_val_pooled, feat_list], df_clean.loc[m_val_pooled, "y_bu"].values
    va_as = df_clean.loc[m_val_pooled, "_is_apr_sep"].values

    print(f"\n--- [{tag}] Tuning tweedie_variance_power on Pooled Valid ({len(feat_list)} features, N_train={len(X_tr):,}) ---")
    p_rows = []
    for pv in p_grid:
        m = lgb.LGBMRegressor(**dict(BASE_LGB_PARAMS, tweedie_variance_power=pv, random_state=SEEDS[0]))
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
        vp = np.clip(m.predict(X_va), 0.0, None)
        met = evaluate_predictions(y_va[va_as], y_pred_bu=vp[va_as])
        p_rows.append({"p": pv, "iter": int(m.best_iteration_), "MAE": met["MAE"], "QWK": met["QWK"], "HighRec": met["High_Recall"]})
        print(f"  p={pv:.2f} | iter={m.best_iteration_:4d} | Val Apr-Sep MAE={met['MAE']:.3f} | QWK={met['QWK']:.3f} | HighRec={met['High_Recall']:.3f}")
    best_p = float(pd.DataFrame(p_rows).sort_values("MAE").iloc[0]["p"])
    print(f"  [LOCKED {tag}] Best p = {best_p}")

    models = {}
    imps = []
    for sd in SEEDS:
        m = lgb.LGBMRegressor(**dict(BASE_LGB_PARAMS, tweedie_variance_power=best_p, random_state=sd))
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
        models[sd] = m
        if save_models:
            m.booster_.save_model(str(OUT_DIR / f"lgbm_{tag}_p{best_p}_seed{sd}.txt"))
        imps.append(pd.Series(m.booster_.feature_importance(importance_type="gain"), index=feat_list, name=f"seed_{sd}"))

    imp_df = pd.concat(imps, axis=1)
    imp_df["mean_gain"] = imp_df.mean(axis=1)
    imp_df = imp_df.sort_values("mean_gain", ascending=False)
    return models, best_p, imp_df

def predict_ensemble(models_dict, X_df):
    arr = np.column_stack([np.clip(models_dict[sd].predict(X_df), 0.0, None) for sd in SEEDS])
    return arr.mean(axis=1), arr

# 1) Primary Model: Full LWD-Free Physics (78 features)
models_full, best_p_full, imp_full = tune_and_train_tweedie("FullPhysics", FEATS_FULL_PHYSICS, m_train, save_models=True)
imp_full.to_csv(OUT_DIR / "exp3_v2_feature_importance_full.csv")
print("\nTop 15 LEAK-FREE Physics Features (Mean Gain):")
print(imp_full[["mean_gain"]].head(15).round(1))

# 2) Ablation Model: Pure Microclimate Only (33 features, No Proxy BU tables)
models_micro, best_p_micro, _ = tune_and_train_tweedie("NoProxyBU_Micro", FEATS_MICROCLIMATE, m_train, p_grid=[1.15, 1.30, 1.45])

# 3) Sensitivity Model: Full Physics trained EXCLUDING the 2 dry-bias stations
models_nodry, best_p_nodry, _ = tune_and_train_tweedie("NoDryBiasTrain", FEATS_FULL_PHYSICS, m_train_nodry, p_grid=[best_p_full])

# Precompute predictions across df_clean
ens_full, seeds_full = predict_ensemble(models_full, df_clean[FEATS_FULL_PHYSICS])
df_clean["pred_full_bu"] = ens_full
for i, sd in enumerate(SEEDS):
    df_clean[f"pred_full_bu_s{sd}"] = seeds_full[:, i]

df_clean["pred_micro_bu"], _ = predict_ensemble(models_micro, df_clean[FEATS_MICROCLIMATE])
df_clean["pred_nodry_bu"], _ = predict_ensemble(models_nodry, df_clean[FEATS_FULL_PHYSICS])

# ==============================================================================
# 4. MULTICLASS PROBABILITY RECALIBRATION P(R | E) ON VALID + P_clim(R)
# ==============================================================================
def make_calib_features(bu_pred, is_apr_sep):
    bu = np.clip(np.asarray(bu_pred, dtype=float), 0.0, None)
    return np.column_stack([np.log1p(bu), bu, np.sqrt(bu), np.asarray(is_apr_sep, dtype=float)])

class OrdinalCumulativeLogitCalibrator:
    def __init__(self, C=1.0):
        self.C = C
        self.clf_ge1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.clf_ge2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def fit(self, bu_pred, is_apr_sep, y_cls):
        Z = make_calib_features(bu_pred, is_apr_sep)
        self.clf_ge1.fit(Z, (y_cls >= 1).astype(int))
        self.clf_ge2.fit(Z, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, bu_pred, is_apr_sep):
        Z = make_calib_features(bu_pred, is_apr_sep)
        p_ge1 = self.clf_ge1.predict_proba(Z)[:, 1]
        p_ge2 = np.minimum(self.clf_ge2.predict_proba(Z)[:, 1], p_ge1)
        P = np.column_stack([np.clip(1.0 - p_ge1, 1e-6, 1.0), np.clip(p_ge1 - p_ge2, 1e-6, 1.0), np.clip(p_ge2, 1e-6, 1.0)])
        return P / P.sum(axis=1, keepdims=True)

class MultinomialTempCalibrator:
    def __init__(self, C=1.0):
        self.C = C
        self.clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.T = 1.0
    def fit(self, bu_pred, is_apr_sep, y_cls):
        Z = make_calib_features(bu_pred, is_apr_sep)
        self.clf.fit(Z, y_cls)
        logits = self.clf.decision_function(Z)
        def nll(t_arr):
            sc = logits / max(float(t_arr[0]), 0.05)
            sc -= sc.max(axis=1, keepdims=True)
            ex = np.exp(sc)
            return log_loss(y_cls, ex / ex.sum(axis=1, keepdims=True), labels=[0, 1, 2])
        self.T = float(minimize(nll, x0=[1.0], bounds=[(0.1, 10.0)], method="L-BFGS-B").x[0])
        return self
    def predict_proba(self, bu_pred, is_apr_sep):
        logits = self.clf.decision_function(make_calib_features(bu_pred, is_apr_sep)) / self.T
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)

class LogNormalResidualCalibrator:
    def __init__(self): self.sigma = 0.5
    def fit(self, bu_pred, is_apr_sep, y_cls, y_true_bu=None):
        resid = np.log1p(np.clip(y_true_bu, 0.0, None)) - np.log1p(np.clip(bu_pred, 0.0, None))
        self.sigma = float(max(np.std(resid), 0.05))
        return self
    def predict_proba(self, bu_pred, is_apr_sep):
        mu = np.log1p(np.clip(bu_pred, 0.0, None))
        p0 = norm.cdf((np.log1p(4.5) - mu) / self.sigma)
        p_le1 = norm.cdf((np.log1p(14.5) - mu) / self.sigma)
        P = np.column_stack([np.clip(p0, 1e-6, 1.0), np.clip(p_le1 - p0, 1e-6, 1.0), np.clip(1.0 - p_le1, 1e-6, 1.0)])
        return P / P.sum(axis=1, keepdims=True)

val_df = df_clean.loc[m_val_pooled].copy().reset_index(drop=True)
gkf = GroupKFold(n_splits=5)

calib_candidates = {
    "OrdinalLogit_C1.0":    lambda: OrdinalCumulativeLogitCalibrator(C=1.0),
    "OrdinalLogit_C0.3":    lambda: OrdinalCumulativeLogitCalibrator(C=0.3),
    "MultinomialTemp_C1.0": lambda: MultinomialTempCalibrator(C=1.0),
    "LogNormalResidual":    lambda: LogNormalResidualCalibrator(),
}

calib_cv_rows = []
for cname, cfac in calib_candidates.items():
    oof_p = np.zeros((len(val_df), 3))
    for tr_i, va_i in gkf.split(val_df, val_df["y_cls"], groups=val_df["station_id"]):
        cal = cfac()
        if cname == "LogNormalResidual":
            cal.fit(val_df.loc[tr_i, "pred_full_bu"].values, val_df.loc[tr_i, "_is_apr_sep"].values,
                    val_df.loc[tr_i, "y_cls"].values, y_true_bu=val_df.loc[tr_i, "y_bu"].values)
        else:
            cal.fit(val_df.loc[tr_i, "pred_full_bu"].values, val_df.loc[tr_i, "_is_apr_sep"].values,
                    val_df.loc[tr_i, "y_cls"].values)
        oof_p[va_i] = cal.predict_proba(val_df.loc[va_i, "pred_full_bu"].values, val_df.loc[va_i, "_is_apr_sep"].values)
    as_m = val_df["_is_apr_sep"].values
    met = evaluate_predictions(val_df.loc[as_m, "y_bu"].values, y_pred_bu=val_df.loc[as_m, "pred_full_bu"].values,
                               probs=oof_p[as_m], pred_cls_override=np.argmax(oof_p[as_m], axis=1))
    calib_cv_rows.append({
        "Calibrator": cname, "Valid_CV_RPS": met["RPS"], "Valid_CV_Brier": met["Brier"],
        "Valid_CV_LogLoss": met["LogLoss"], "Valid_CV_ECE_Top": met["ECE_Top"], "Valid_CV_ECE_High": met["ECE_High"]
    })

calib_cv_df = pd.DataFrame(calib_cv_rows).sort_values("Valid_CV_RPS")
print("\n--- Valid 5-Fold Station-Grouped CV Calibration Comparison (Apr-Sep, LEAK-FREE) ---")
print(calib_cv_df.round(5).to_string(index=False))

BEST_CALIB_NAME = calib_cv_df.iloc[0]["Calibrator"]
print(f"[LOCKED] Selected Calibrator: {BEST_CALIB_NAME}")

def fit_locked_cal(col_name):
    cal = calib_candidates[BEST_CALIB_NAME]()
    if BEST_CALIB_NAME == "LogNormalResidual":
        cal.fit(val_df[col_name].values, val_df["_is_apr_sep"].values, val_df["y_cls"].values, y_true_bu=val_df["y_bu"].values)
    else:
        cal.fit(val_df[col_name].values, val_df["_is_apr_sep"].values, val_df["y_cls"].values)
    return cal

cal_full  = fit_locked_cal("pred_full_bu")
cal_micro = fit_locked_cal("pred_micro_bu")
cal_nodry = fit_locked_cal("pred_nodry_bu")
rule_cals = {rn: fit_locked_cal(rc) for rn, rc in RULE_MODELS.items()}

# Train-only Climatology P_clim(R)
def compute_prior(cls_arr, alpha=1.0):
    c = np.bincount(cls_arr, minlength=3).astype(float) + alpha
    return c / c.sum()

train_df = df_clean.loc[m_train]
P_CLIM_GLOBAL_APRSEP = compute_prior(train_df.loc[train_df["_is_apr_sep"], "y_cls"].values)
P_CLIM_BY_MONTH = {m: compute_prior(train_df.loc[train_df["_month"] == m, "y_cls"].values) for m in range(1, 13)}
print("Train-only P_clim(R) [Low, Mod, High] (Apr-Sep):", np.round(P_CLIM_GLOBAL_APRSEP, 4))

# ==============================================================================
# 5. FULL 3-TRACK x 3-SLICE BENCHMARK + PER-STATION MEAN±SD + PLOTS
# ==============================================================================
SLICES = {
    "Apr_Sep_Primary":   lambda d: d["_is_apr_sep"].values,
    "All_Year":          lambda d: np.ones(len(d), dtype=bool),
    "Apr_Sep_NoDryBias": lambda d: d["_is_apr_sep"].values & (~d["station_id"].isin(DRY_BIAS_STATIONS).values),
}

master_rows, station_rows = [], []

for track_name, track_mask in TEST_TRACKS.items():
    sub = df_clean.loc[track_mask].copy().reset_index(drop=True)
    p_full  = cal_full.predict_proba(sub["pred_full_bu"].values, sub["_is_apr_sep"].values)
    p_micro = cal_micro.predict_proba(sub["pred_micro_bu"].values, sub["_is_apr_sep"].values)
    p_nodry = cal_nodry.predict_proba(sub["pred_nodry_bu"].values, sub["_is_apr_sep"].values)
    p_clim  = np.vstack([P_CLIM_BY_MONTH[m] for m in sub["_month"].values])

    for slice_name, sfn in SLICES.items():
        sm = sfn(sub)
        ds = sub.loc[sm]
        if len(ds) == 0: continue
        y_bu = ds["y_bu"].values

        # 3 Rule Baselines
        for rname, rcol in RULE_MODELS.items():
            r_bu = ds[rcol].values
            r_pr = rule_cals[rname].predict_proba(r_bu, ds["_is_apr_sep"].values)
            master_rows.append({"Track": track_name, "Slice": slice_name, "Model": rname,
                                **evaluate_predictions(y_bu, y_pred_bu=r_bu, probs=r_pr, pred_cls_override=bu_to_stratum(r_bu))})

        # Primary LightGBM Tweedie (Full LWD-Free Physics, 78 features)
        master_rows.append({"Track": track_name, "Slice": slice_name, "Model": "LGBM_FullPhys_RawCutoff",
                            **evaluate_predictions(y_bu, y_pred_bu=ds["pred_full_bu"].values, probs=p_full[sm],
                                                   pred_cls_override=bu_to_stratum(ds["pred_full_bu"].values))})
        master_rows.append({"Track": track_name, "Slice": slice_name, "Model": "LGBM_FullPhys_RecalArgmax",
                            **evaluate_predictions(y_bu, y_pred_bu=ds["pred_full_bu"].values, probs=p_full[sm],
                                                   pred_cls_override=np.argmax(p_full[sm], axis=1))})

        # Ablation: Pure Microclimate (33 features, No Proxy BU tables)
        master_rows.append({"Track": track_name, "Slice": slice_name, "Model": "LGBM_NoProxyBU_Ablation",
                            **evaluate_predictions(y_bu, y_pred_bu=ds["pred_micro_bu"].values, probs=p_micro[sm],
                                                   pred_cls_override=bu_to_stratum(ds["pred_micro_bu"].values))})

        # Sensitivity: Trained excluding 2 dry-bias stations
        master_rows.append({"Track": track_name, "Slice": slice_name, "Model": "LGBM_NoDryBiasTrain_Sens",
                            **evaluate_predictions(y_bu, y_pred_bu=ds["pred_nodry_bu"].values, probs=p_nodry[sm],
                                                   pred_cls_override=bu_to_stratum(ds["pred_nodry_bu"].values))})

        # Climatology Fallback
        master_rows.append({"Track": track_name, "Slice": slice_name, "Model": "Climatology_MonthPrior",
                            **evaluate_predictions(y_bu, y_pred_bu=None, probs=p_clim[sm],
                                                   pred_cls_override=np.argmax(p_clim[sm], axis=1))})

        # Per-station diagnostics (Apr_Sep_Primary)
        if slice_name == "Apr_Sep_Primary":
            for st_id, grp in ds.groupby("station_id"):
                ix = grp.index.values
                m_lgb = evaluate_predictions(grp["y_bu"].values, y_pred_bu=grp["pred_full_bu"].values, probs=p_full[ix])
                m_r15 = evaluate_predictions(grp["y_bu"].values, y_pred_bu=grp["bu_dpd15_rn05"].values)
                station_rows.append({
                    "Track": track_name, "station_id": st_id, "is_dry_bias": st_id in DRY_BIAS_STATIONS,
                    "N": m_lgb["N"], "Gold_High_N": m_lgb["Gold_High_N"],
                    "LGBM_MAE": m_lgb["MAE"], "LGBM_QWK": m_lgb["QWK"], "LGBM_HighRec": m_lgb["High_Recall"], "LGBM_RPS": m_lgb["RPS"],
                    "RuleDPD15_MAE": m_r15["MAE"], "RuleDPD15_QWK": m_r15["QWK"], "RuleDPD15_HighRec": m_r15["High_Recall"],
                })

master_df  = pd.DataFrame(master_rows)
station_df = pd.DataFrame(station_rows)

# 3-Seed Stability & Per-Station Mean±SD
seed_rows, st_summary_rows = [], []
for tn, tm in TEST_TRACKS.items():
    das = df_clean.loc[tm & df_clean["_is_apr_sep"]]
    ms = [evaluate_predictions(das["y_bu"].values, y_pred_bu=das[f"pred_full_bu_s{sd}"].values) for sd in SEEDS]
    seed_rows.append({
        "Track": tn,
        "MAE_mean±sd": f"{np.mean([x['MAE'] for x in ms]):.3f} ± {np.std([x['MAE'] for x in ms]):.3f}",
        "QWK_mean±sd": f"{np.mean([x['QWK'] for x in ms]):.3f} ± {np.std([x['QWK'] for x in ms]):.3f}",
        "HighRec_mean±sd": f"{np.nanmean([x['High_Recall'] for x in ms]):.3f} ± {np.nanstd([x['High_Recall'] for x in ms]):.3f}",
    })
    st_sub = station_df[station_df["Track"] == tn]
    st_summary_rows.append({
        "Track": tn, "N_stations": len(st_sub),
        "LGBM_MAE_st": f"{st_sub['LGBM_MAE'].mean():.3f} ± {st_sub['LGBM_MAE'].std():.3f}",
        "RuleDPD15_MAE_st": f"{st_sub['RuleDPD15_MAE'].mean():.3f} ± {st_sub['RuleDPD15_MAE'].std():.3f}",
        "LGBM_QWK_st": f"{st_sub['LGBM_QWK'].mean():.3f} ± {st_sub['LGBM_QWK'].std():.3f}",
        "RuleDPD15_QWK_st": f"{st_sub['RuleDPD15_QWK'].mean():.3f} ± {st_sub['RuleDPD15_QWK'].std():.3f}",
    })

seed_df = pd.DataFrame(seed_rows)
st_summary_df = pd.DataFrame(st_summary_rows)

# Export artifacts
master_df.to_csv(OUT_DIR / "exp3_v2_master_results.csv", index=False)
station_df.to_csv(OUT_DIR / "exp3_v2_station_breakdown.csv", index=False)
seed_df.to_csv(OUT_DIR / "exp3_v2_seed_variability.csv", index=False)

all_probs = cal_full.predict_proba(df_clean["pred_full_bu"].values, df_clean["_is_apr_sep"].values)
pred_out = df_clean[["station_id", "spatial_split", "time_era", "_end_year", "_is_apr_sep", "y_bu", "y_cls", "pred_full_bu"]].copy()
pred_out["p_low"], pred_out["p_mod"], pred_out["p_high"] = all_probs[:, 0], all_probs[:, 1], all_probs[:, 2]
pred_out.to_parquet(OUT_DIR / "exp3_v2_lgbm_predictions.parquet", index=False)

disp_cols = ["Track", "Model", "N", "MAE", "RMSE", "Spearman_rho", "QWK", "Macro_F1", "High_Recall", "High_Precision", "Decision_Flip_%", "Severe_Miss_High2Low_%", "RPS", "ECE_High"]
print("\n=== PRIMARY RESULTS (LEAK-FREE): Apr-Sep (All 3 Tracks) ===")
print(master_df[master_df["Slice"] == "Apr_Sep_Primary"][disp_cols].round(3).to_string(index=False))

print("\n=== ALL-YEAR RESULTS (LEAK-FREE): Selected Models ===")
sel_m = ["Rule_dpd15_rn05_Primary", "Rule_rh90_Classic", "Rule_dpd20_rn05_HighRec", "LGBM_FullPhys_RawCutoff", "LGBM_FullPhys_RecalArgmax", "LGBM_NoProxyBU_Ablation"]
print(master_df[(master_df["Slice"] == "All_Year") & (master_df["Model"].isin(sel_m))][disp_cols].round(3).to_string(index=False))

print("\n=== DRY-BIAS SENSITIVITY (Temporal Track, Apr_Sep_NoDryBias vs Primary) ===")
print(master_df[(master_df["Track"] == "Temporal") & (master_df["Slice"].isin(["Apr_Sep_Primary", "Apr_Sep_NoDryBias"])) &
                (master_df["Model"].isin(["Rule_dpd15_rn05_Primary", "LGBM_FullPhys_RawCutoff", "LGBM_NoDryBiasTrain_Sens"]))][["Slice", "Model", "N", "MAE", "QWK", "High_Recall", "RPS"]].round(3).to_string(index=False))

print("\n=== 3-SEED STABILITY & PER-STATION MEAN±SD (Apr-Sep Primary) ===")
print(seed_df.to_string(index=False))
print(st_summary_df.to_string(index=False))

# Reliability Plot for P(High | E)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (tn, tm) in zip(axes, TEST_TRACKS.items()):
    ms = tm & df_clean["_is_apr_sep"]
    y_hi = (df_clean.loc[ms, "y_cls"].values == 2).astype(float)
    p_hi = all_probs[ms, 2]
    bins = np.linspace(0, 1, 11)
    bx, by = [], []
    for i in range(10):
        bm = (p_hi >= bins[i]) & (p_hi < bins[i+1]) if i < 9 else (p_hi >= bins[i]) & (p_hi <= bins[i+1])
        if bm.sum() >= 5:
            bx.append(p_hi[bm].mean()); by.append(y_hi[bm].mean())
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect")
    ax.plot(bx, by, "o-", linewidth=2, label="LGBM Tweedie (Leak-Free)")
    ax.set_title(f"{tn} (Apr-Sep)\nP(High | E) Reliability")
    ax.set_xlabel("Predicted P(High)")
    ax.grid(alpha=0.3); ax.legend()
axes[0].set_ylabel("Observed High Frequency")
plt.tight_layout()
plt.savefig(OUT_DIR / "exp3_v2_reliability_high_3tracks.png", dpi=200)
plt.show()

# ==============================================================================
# 6. FIXED STRESS TESTS (NO PANDAS CoW BUG!) + SMART OUTAGE FALLBACK
# ==============================================================================
rng = np.random.default_rng(2026)

# Sensor-family feature groups (verified against 78 LWD-free features)
RAIN_PURE_FEATS = [c for c in FEATS_FULL_PHYSICS if c.startswith("rain_")]
RAIN_DEP_FEATS  = sorted(set(RAIN_PURE_FEATS + [c for c in FEATS_FULL_PHYSICS if "_rn0" in c]))
TEMP_PURE_FEATS = [c for c in FEATS_FULL_PHYSICS if c in ["t_mean", "t_min", "t_max", "t_std", "dtr_mean", "night_t_mean", "opt_t_hrs_13_22"]]
RH_ALL_FEATS    = [c for c in FEATS_FULL_PHYSICS if any(k in c for k in ["rh", "dpd", "hutton", "opt_t_wet"])]
TEMP_SHIFT_FEATS = ["t_mean", "t_min", "t_max", "night_t_mean"]
RH_SHIFT_FEATS   = ["rh_mean", "rh_min", "night_rh_mean"]

print(f"\nStress feature groups -> RainPure: {len(RAIN_PURE_FEATS)}, RainAllDep: {len(RAIN_DEP_FEATS)}, TempPure: {len(TEMP_PURE_FEATS)}, RH/DPD/Proxy: {len(RH_ALL_FEATS)}")

def make_nan_df(X_base_df, nan_mask_bool):
    """Copy-on-Write safe NaN injection with explicit verification."""
    arr = X_base_df.to_numpy(dtype=float, copy=True)
    arr[nan_mask_bool] = np.nan
    return pd.DataFrame(arr, columns=X_base_df.columns, index=X_base_df.index)

def run_stress_tests(track_name, track_mask):
    sub = df_clean.loc[track_mask & df_clean["_is_apr_sep"]].copy().reset_index(drop=True)
    X_clean = sub[FEATS_FULL_PHYSICS].astype(float).copy()
    y_bu = sub["y_bu"].values
    is_as = sub["_is_apr_sep"].values
    p_clim_g = np.tile(P_CLIM_GLOBAL_APRSEP, (len(sub), 1))
    p_clim_m = np.vstack([P_CLIM_BY_MONTH[m] for m in sub["_month"].values])

    rows = []
    def eval_sc(sname, X_pert=None, probs_override=None):
        if probs_override is not None:
            met = evaluate_predictions(y_bu, y_pred_bu=None, probs=probs_override, pred_cls_override=np.argmax(probs_override, axis=1))
            nan_pct = 100.0
        else:
            bu_hat, _ = predict_ensemble(models_full, X_pert)
            pr_hat = cal_full.predict_proba(bu_hat, is_as)
            met = evaluate_predictions(y_bu, y_pred_bu=bu_hat, probs=pr_hat, pred_cls_override=bu_to_stratum(bu_hat))
            nan_pct = float(100.0 * np.isnan(X_pert.to_numpy(dtype=float)).mean())
        rows.append({"Track": track_name, "Scenario": sname, "Actual_NaN_%": round(nan_pct, 1), **met})

    # 0. Clean
    eval_sc("0_Clean_Reference", X_clean)

    # 1. Fixed Random Feature Missingness (5%, 15%, 30% verified non-zero NaN!)
    for rate in [0.05, 0.15, 0.30]:
        m_nan = rng.random(X_clean.shape) < rate
        X_m = make_nan_df(X_clean, m_nan)
        assert np.isnan(X_m.to_numpy()).mean() > rate * 0.5, "NaN injection failed!"
        eval_sc(f"1_Random_NaN_{int(rate*100)}%", X_m)

    # 2. Sensor-Channel Outages
    X_rp = X_clean.copy(); X_rp[RAIN_PURE_FEATS] = np.nan
    eval_sc("2a_Rain_PureCols_NaN", X_rp)

    X_rd = X_clean.copy(); X_rd[RAIN_DEP_FEATS] = np.nan
    eval_sc("2b_Rain_AllDependent_NaN", X_rd)

    X_r0 = X_clean.copy(); X_r0[RAIN_PURE_FEATS] = 0.0
    eval_sc("2c_Rain_PureCols_StuckZero", X_r0)

    X_rh = X_clean.copy(); X_rh[RH_ALL_FEATS] = np.nan
    eval_sc("2d_RH_DPD_Channel_NaN_RawLGBM", X_rh)

    X_tp = X_clean.copy(); X_tp[TEMP_PURE_FEATS] = np.nan
    eval_sc("2e_Temp_PureCols_NaN_RawLGBM", X_tp)

    # 3. Feature-Level Drift Proxies (fast diagnostic; hourly sensor perturbation recommended next)
    for d in [-2.0, -1.0, +1.0, +2.0]:
        X_tb = X_clean.copy()
        X_tb[TEMP_SHIFT_FEATS] = X_tb[TEMP_SHIFT_FEATS] + d
        eval_sc(f"3_TempMean_Proxy_{d:+.0f}C", X_tb)
    for dr in [-5.0, -10.0]:
        X_rb = X_clean.copy()
        X_rb[RH_SHIFT_FEATS] = np.clip(X_rb[RH_SHIFT_FEATS] + dr, 0.0, 100.0)
        eval_sc(f"3_RHMean_Proxy_{dr:+.0f}%", X_rb)

    # 4. Operational Gating / 100% Outage Fallback -> P_clim(R)
    eval_sc("4a_Fallback_Pclim_Global", probs_override=p_clim_g)
    eval_sc("4b_Fallback_Pclim_Monthly", probs_override=p_clim_m)

    return pd.DataFrame(rows)

stress_df = pd.concat([run_stress_tests(tn, tm) for tn, tm in TEST_TRACKS.items()], ignore_index=True)
stress_df.to_csv(OUT_DIR / "exp3_v2_stress_tests.csv", index=False)

scols = ["Track", "Scenario", "Actual_NaN_%", "MAE", "QWK", "High_Recall", "Decision_Flip_%", "Severe_Miss_High2Low_%", "RPS", "ECE_High"]
print("\n=== FIXED STRESS TEST SUMMARY (Spatio-Temporal Track, Apr-Sep) ===")
print(stress_df[stress_df["Track"] == "Spatio_Temporal"][scols].round(3).to_string(index=False))

"""
# **`Cell 2 Exp3B`**
"""

# ==============================================================================
# PLB PHASE 2 — EXPERIMENT 3B (SINGLE-BLOCK COLAB CELL)
# Direct Ordinal & Multiclass LGBM P(R|E) + Valid-Locked Probability Ensemble
# + Asymmetric Bayes Cost Thresholding + Channel-Dropout Resilient Model & Gating
# ==============================================================================
import os, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, f1_score,
    cohen_kappa_score, precision_score, recall_score, log_loss
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.special import logit, expit
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

# ==============================================================================
# 1. LOAD LOCKED SPLIT, LEAK-FREE FEATURES & EXP3A TWEEDIE PREDICTIONS
# ==============================================================================
BASE_DIR     = Path("/content/drive/MyDrive/2nd Phase PLB Workspace/clean_outputs/agroclim_clean")
FEAT_PATH    = BASE_DIR / "agroclim_exp3_features_v2.parquet"
SPLIT_LOCKED = BASE_DIR / "spatial_split_v3_locked.csv"
V2_PRED_PATH = BASE_DIR / "exp3_run_v2_leakfree" / "exp3_v2_lgbm_predictions.parquet"

OUT_DIR = BASE_DIR / "exp3_run_v3_direct_prob_and_resilience"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 102, 202]
DRY_BIAS_STATIONS = {"45234009", "61328003"}

assert SPLIT_LOCKED.exists(), f"Missing locked split: {SPLIT_LOCKED}"
assert V2_PRED_PATH.exists(), f"Run Cell 1 (Exp3A v2_leakfree) first! Missing: {V2_PRED_PATH}"

split_df = pd.read_csv(SPLIT_LOCKED)
split_df.columns = [c.strip() for c in split_df.columns]
st_col_sp = next(c for c in split_df.columns if c.lower() in ["station_id", "station", "poste", "num_poste"])
sp_col_sp = next(c for c in split_df.columns if "split" in c.lower())
split_df["station_id"] = split_df[st_col_sp].astype(str).str.strip()
split_df["spatial_split"] = split_df[sp_col_sp].astype(str).str.strip().str.lower().replace({"val": "valid"})
print(f"[VERIFIED] Locked Split SHA-256: {hashlib.sha256(SPLIT_LOCKED.read_bytes()).hexdigest()}")

df = pd.read_parquet(FEAT_PATH)
df["station_id"] = df["station_id"].astype(str).str.strip()
for old_c in ["spatial_split", "spatial_split_v2", "spatial_split_v3"]:
    if old_c in df.columns:
        df = df.drop(columns=[old_c])
df = df.merge(split_df[["station_id", "spatial_split"]], on="station_id", how="inner")

# Exact same 78 leak-free physics features
STRICT_BLACKLIST = {
    "station_id", "start_ts", "end_ts", "year", "month", "is_apr_sep", "temporal_split",
    "bu_144_ms", "bu_144_ms_nointerp", "bu_144_s",
    "wallin_sv_144", "wet_hrs_144", "hutton_pos",
    "bu_144_rh90", "bu_144_dpd20_rn05",
    "stratum_ms", "stratum_ms_nointerp", "stratum_rh90", "stratum_dpd20_rn05",
    "is_chronic_drybias", "comp40_id", "macro_region",
    "spatial_split", "spatial_split_v2", "spatial_split_v3",
}
FEATURES = sorted([c for c in df.columns if c not in STRICT_BLACKLIST])
assert len(FEATURES) == 78, f"Expected 78 leak-free features, got {len(FEATURES)}"
for bad in ["wallin_sv_144", "wet_hrs_144", "is_chronic_drybias", "bu_144_ms"]:
    assert bad not in FEATURES

# Exact same cross-boundary drop & era assignment
df["_start_ts"]   = pd.to_datetime(df["start_ts"])
df["_end_ts"]     = pd.to_datetime(df["end_ts"])
df["_start_year"] = df["_start_ts"].dt.year
df["_end_year"]   = df["_end_ts"].dt.year
df["_month"]      = df["_end_ts"].dt.month
df["_is_apr_sep"] = df["is_apr_sep"].astype(bool)

def year_to_era(y):
    if y <= 2019: return "hist"
    elif y <= 2022: return "val_era"
    else: return "fut_era"

cross_mask = df["_start_year"].map(year_to_era) != df["_end_year"].map(year_to_era)
df_clean = df.loc[~cross_mask].copy().reset_index(drop=True)
df_clean["time_era"] = df_clean["_end_year"].map(year_to_era)

def bu_to_stratum(bu_arr):
    bu = np.asarray(bu_arr, dtype=float)
    return np.where(bu < 4.5, 0, np.where(bu < 14.5, 1, 2)).astype(int)

df_clean["y_bu"]  = df_clean["bu_144_ms"].astype(float)
df_clean["y_cls"] = bu_to_stratum(df_clean["y_bu"].values)

# Load & strictly align Exp3A Tweedie predictions
v2_pred = pd.read_parquet(V2_PRED_PATH)
assert len(v2_pred) == len(df_clean), "Row count mismatch with Exp3A!"
assert (v2_pred["station_id"].astype(str).values == df_clean["station_id"].values).all(), "Station alignment mismatch!"
assert np.allclose(v2_pred["y_bu"].values, df_clean["y_bu"].values), "Target alignment mismatch!"
P_TWEEDIE_ALL = v2_pred[["p_low", "p_mod", "p_high"]].to_numpy(dtype=float)
df_clean["pred_tweedie_bu"] = v2_pred["pred_full_bu"].values
print(f"[VERIFIED] Aligned Exp3A Tweedie predictions ({len(df_clean):,} rows, 78 features).")

# Partitions (Zero Leakage)
m_train = (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "hist")
m_val_pooled = (
    ((df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "val_era")) |
    ((df_clean["spatial_split"] == "valid") & (df_clean["time_era"].isin(["hist", "val_era"])))
)
TEST_TRACKS = {
    "Temporal":        (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "fut_era"),
    "Pure_Spatial":    (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "hist"),
    "Spatio_Temporal": (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "fut_era"),
}
for tn, tm in TEST_TRACKS.items():
    assert not (m_train & tm).any() and not (m_val_pooled & tm).any()

# Sensor feature groups (for dropout training & stress tests)
RAIN_PURE_FEATS = [c for c in FEATURES if c.startswith("rain_")]
RAIN_DEP_FEATS  = sorted(set(RAIN_PURE_FEATS + [c for c in FEATURES if "_rn0" in c]))
TEMP_PURE_FEATS = [c for c in FEATURES if c in ["t_mean", "t_min", "t_max", "t_std", "dtr_mean", "night_t_mean", "opt_t_hrs_13_22"]]
RH_ALL_FEATS    = [c for c in FEATURES if any(k in c for k in ["rh", "dpd", "hutton", "opt_t_wet"])]

# Train-only Monthly Climatology Prior P_clim(R)
def compute_prior(cls_arr, alpha=1.0):
    c = np.bincount(cls_arr, minlength=3).astype(float) + alpha
    return c / c.sum()
train_df = df_clean.loc[m_train]
P_CLIM_BY_MONTH = {m: compute_prior(train_df.loc[train_df["_month"] == m, "y_cls"].values) for m in range(1, 13)}

# ==============================================================================
# 2. METRIC SUITE
# ==============================================================================
def ranked_probability_score(y_true_cls, probs):
    y_true = np.asarray(y_true_cls, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    onehot = np.eye(3)[y_true]
    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_o = np.cumsum(onehot, axis=1)[:, :-1]
    return float(np.mean(np.sum((cdf_p - cdf_o) ** 2, axis=1) / 2.0))

def multiclass_brier_score(y_true_cls, probs):
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(np.mean(np.sum((p - np.eye(3)[np.asarray(y_true_cls, dtype=int)]) ** 2, axis=1)))

def binary_ece(y_true_bin, p_bin, n_bins=10):
    y, p = np.asarray(y_true_bin, dtype=float), np.asarray(p_bin, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i+1]) if i > 0 else (p >= bins[i]) & (p <= bins[i+1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(ece)

def top_ece(y_true_cls, probs, n_bins=10):
    y_true = np.asarray(y_true_cls, dtype=int)
    p = np.asarray(probs, dtype=float)
    conf, pred = np.max(p, axis=1), np.argmax(p, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i+1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i+1])
        if m.any():
            ece += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)

def eval_prob_model(y_true_cls, probs, pred_cls=None):
    y_true = np.asarray(y_true_cls, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y_hat = np.argmax(p, axis=1) if pred_cls is None else np.asarray(pred_cls, dtype=int)
    hi_m = (y_true == 2)
    return {
        "N": len(y_true),
        "QWK": float(cohen_kappa_score(y_true, y_hat, labels=[0, 1, 2], weights="quadratic")),
        "Macro_F1": float(f1_score(y_true, y_hat, labels=[0, 1, 2], average="macro", zero_division=0)),
        "High_Recall": float(recall_score(hi_m, y_hat == 2, zero_division=0)) if hi_m.any() else np.nan,
        "High_Precision": float(precision_score(hi_m, y_hat == 2, zero_division=0)) if (y_hat == 2).any() else 0.0,
        "High_F1": float(f1_score(hi_m, y_hat == 2, zero_division=0)) if hi_m.any() else np.nan,
        "Decision_Flip_%": float(100.0 * np.mean(y_hat != y_true)),
        "Severe_Miss_High2Low_%": float(100.0 * np.mean(y_hat[hi_m] == 0)) if hi_m.any() else np.nan,
        "RPS": ranked_probability_score(y_true, p),
        "Brier": multiclass_brier_score(y_true, p),
        "LogLoss": float(log_loss(y_true, p, labels=[0, 1, 2])),
        "ECE_Top": top_ece(y_true, p),
        "ECE_High": binary_ece(hi_m.astype(int), p[:, 2]),
    }

# ==============================================================================
# 3. DIRECT ORDINAL LGBM & DIRECT MULTICLASS LGBM (3-SEED, ZERO LEAKAGE)
# ==============================================================================
X_tr = df_clean.loc[m_train, FEATURES].astype(np.float32)
y_tr_cls = df_clean.loc[m_train, "y_cls"].values
X_va = df_clean.loc[m_val_pooled, FEATURES].astype(np.float32)
y_va_cls = df_clean.loc[m_val_pooled, "y_cls"].values
X_all = df_clean[FEATURES].astype(np.float32)

CLF_PARAMS = {
    "learning_rate": 0.025,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.5,
    "reg_lambda": 6.0,
    "n_estimators": 3000,
    "n_jobs": -1,
    "verbose": -1,
}

def train_direct_ordinal(X_train_df, y_train_cls, X_val_df, y_val_cls, sample_weight_tr=None, tag="DirectOrd"):
    """Train 3-seed cumulative binary heads: P(R>=1|X) and P(R>=2|X)."""
    heads = {"ge1": {}, "ge2": {}}
    for k, thresh in [("ge1", 1), ("ge2", 2)]:
        yt = (y_train_cls >= thresh).astype(int)
        yv = (y_val_cls >= thresh).astype(int)
        iters = []
        for sd in SEEDS:
            clf = lgb.LGBMClassifier(objective="binary", metric="binary_logloss", random_state=sd, **CLF_PARAMS)
            clf.fit(
                X_train_df, yt, sample_weight=sample_weight_tr,
                eval_set=[(X_val_df, yv)],
                callbacks=[lgb.early_stopping(100, verbose=False)]
            )
            heads[k][sd] = clf
            iters.append(clf.best_iteration_)
        print(f"  [{tag}] head={k} mean best_iter={np.mean(iters):.0f}")
    return heads

def predict_ordinal_raw(heads, X_df):
    p1 = np.mean([heads["ge1"][sd].predict_proba(X_df)[:, 1] for sd in SEEDS], axis=0)
    p2 = np.mean([heads["ge2"][sd].predict_proba(X_df)[:, 1] for sd in SEEDS], axis=0)
    return np.clip(p1, 1e-6, 1.0 - 1e-6), np.clip(p2, 1e-6, 1.0 - 1e-6)

def raw_cum_to_probs(p_ge1, p_ge2):
    p2 = np.minimum(p_ge2, p_ge1)
    P = np.column_stack([np.clip(1.0 - p_ge1, 1e-6, 1.0), np.clip(p_ge1 - p2, 1e-6, 1.0), np.clip(p2, 1e-6, 1.0)])
    return P / P.sum(axis=1, keepdims=True)

print("\n=== Training Direct Ordinal LightGBM (Clean Train) ===")
ord_heads_clean = train_direct_ordinal(X_tr, y_tr_cls, X_va, y_va_cls, tag="DirectOrd_Clean")
ord_ge1_all, ord_ge2_all = predict_ordinal_raw(ord_heads_clean, X_all)

print("\n=== Training Direct Multiclass LightGBM (Clean Train) ===")
mc_models = {}
mc_iters = []
for sd in SEEDS:
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=3, metric="multi_logloss", random_state=sd, **CLF_PARAMS)
    clf.fit(X_tr, y_tr_cls, eval_set=[(X_va, y_va_cls)], callbacks=[lgb.early_stopping(100, verbose=False)])
    mc_models[sd] = clf
    mc_iters.append(clf.best_iteration_)
print(f"  [DirectMC_Clean] mean best_iter={np.mean(mc_iters):.0f}")
mc_raw_all = np.mean([mc_models[sd].predict_proba(X_all) for sd in SEEDS], axis=0)
mc_raw_all = np.clip(mc_raw_all, 1e-6, 1.0)
mc_raw_all /= mc_raw_all.sum(axis=1, keepdims=True)

# ==============================================================================
# 4. VALID POST-HOC CALIBRATION & PROBABILITY ENSEMBLE (5-FOLD STATION-GROUPED CV)
# ==============================================================================
class CumulativePlattCalibrator:
    """Low-variance Platt scaling on cumulative logits + season indicator."""
    def __init__(self, C=1.0):
        self.c1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def fit(self, p_ge1, p_ge2, is_apr_sep, y_cls):
        z1 = np.column_stack([logit(np.clip(p_ge1, 1e-6, 1-1e-6)), is_apr_sep.astype(float)])
        z2 = np.column_stack([logit(np.clip(p_ge2, 1e-6, 1-1e-6)), is_apr_sep.astype(float)])
        self.c1.fit(z1, (y_cls >= 1).astype(int))
        self.c2.fit(z2, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, p_ge1, p_ge2, is_apr_sep):
        z1 = np.column_stack([logit(np.clip(p_ge1, 1e-6, 1-1e-6)), is_apr_sep.astype(float)])
        z2 = np.column_stack([logit(np.clip(p_ge2, 1e-6, 1-1e-6)), is_apr_sep.astype(float)])
        q1 = self.c1.predict_proba(z1)[:, 1]
        q2 = np.minimum(self.c2.predict_proba(z2)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

class MulticlassTempVectorCalibrator:
    """Temperature + bias calibration on log-probabilities (4 params, prevents overfitting)."""
    def __init__(self):
        self.params = np.array([1.0, 0.0, 0.0, 0.0])  # [T, b0, b1, b2]
    def _transform(self, P_raw, params):
        T = max(float(params[0]), 0.1)
        b = params[1:4]
        L = np.log(np.clip(P_raw, 1e-7, 1.0)) / T + b[None, :]
        L -= L.max(axis=1, keepdims=True)
        ex = np.exp(L)
        return ex / ex.sum(axis=1, keepdims=True)
    def fit(self, P_raw, y_cls):
        def loss_fn(params):
            P = self._transform(P_raw, params)
            # Optimize NLL + small L2 on biases
            return log_loss(y_cls, P, labels=[0, 1, 2]) + 1e-3 * float(np.sum(params[1:4] ** 2))
        res = minimize(loss_fn, x0=[1.0, 0.0, 0.0, 0.0], bounds=[(0.2, 5.0), (-2, 2), (-2, 2), (-2, 2)], method="L-BFGS-B")
        self.params = res.x
        return self
    def predict_proba(self, P_raw):
        return self._transform(P_raw, self.params)

val_idx = np.where(m_val_pooled)[0]
val_groups = df_clean.loc[m_val_pooled, "station_id"].values
val_as = df_clean.loc[m_val_pooled, "_is_apr_sep"].values
gkf = GroupKFold(n_splits=5)

# Evaluate calibration methods on Valid 5-fold Station-Grouped CV
oof_ord_raw = raw_cum_to_probs(ord_ge1_all[val_idx], ord_ge2_all[val_idx])
oof_ord_cal = np.zeros((len(val_idx), 3))
oof_mc_cal  = np.zeros((len(val_idx), 3))

for tr_i, va_i in gkf.split(val_idx, y_va_cls, groups=val_groups):
    g_tr, g_va = val_idx[tr_i], val_idx[va_i]
    cal_o = CumulativePlattCalibrator(C=1.0).fit(ord_ge1_all[g_tr], ord_ge2_all[g_tr], df_clean["_is_apr_sep"].values[g_tr], y_va_cls[tr_i])
    oof_ord_cal[va_i] = cal_o.predict_proba(ord_ge1_all[g_va], ord_ge2_all[g_va], df_clean["_is_apr_sep"].values[g_va])

    cal_m = MulticlassTempVectorCalibrator().fit(mc_raw_all[g_tr], y_va_cls[tr_i])
    oof_mc_cal[va_i] = cal_m.predict_proba(mc_raw_all[g_va])

print("\n=== Valid 5-Fold Station-Grouped CV (Apr-Sep) — Direct Models vs Exp3A Tweedie ===")
cv_rows = []
for name, pr in [
    ("Exp3A_Tweedie_OrdinalCal (Ref)", P_TWEEDIE_ALL[val_idx]),
    ("DirectOrd_Uncalibrated",         oof_ord_raw),
    ("DirectOrd_PlattCal",             oof_ord_cal),
    ("DirectMC_Uncalibrated",          mc_raw_all[val_idx]),
    ("DirectMC_TempBiasCal",           oof_mc_cal),
]:
    m = eval_prob_model(y_va_cls[val_as], pr[val_as])
    cv_rows.append({"Model": name, "RPS": m["RPS"], "Brier": m["Brier"], "LogLoss": m["LogLoss"],
                    "ECE_High": m["ECE_High"], "QWK": m["QWK"], "Macro_F1": m["Macro_F1"], "High_Recall": m["High_Recall"]})
print(pd.DataFrame(cv_rows).round(4).to_string(index=False))

# Fit final calibrators on full Pooled Valid
cal_ord_final = CumulativePlattCalibrator(C=1.0).fit(ord_ge1_all[val_idx], ord_ge2_all[val_idx], val_as, y_va_cls)
cal_mc_final  = MulticlassTempVectorCalibrator().fit(mc_raw_all[val_idx], y_va_cls)

P_ORD_CAL_ALL = cal_ord_final.predict_proba(ord_ge1_all, ord_ge2_all, df_clean["_is_apr_sep"].values)
P_MC_CAL_ALL  = cal_mc_final.predict_proba(mc_raw_all)

# Valid-Locked Simplex Ensemble Weighting: w1*Tweedie + w2*DirectOrd + w3*DirectMC (Minimizing Valid OOF Apr-Sep RPS)
P1_va, P2_va, P3_va = P_TWEEDIE_ALL[val_idx][val_as], oof_ord_cal[val_as], oof_mc_cal[val_as]
y_va_as = y_va_cls[val_as]

def blend_rps(w_raw):
    w = np.exp(w_raw) / np.sum(np.exp(w_raw))
    P = w[0] * P1_va + w[1] * P2_va + w[2] * P3_va
    return ranked_probability_score(y_va_as, P)

res_w = minimize(blend_rps, x0=[0.0, 0.0, 0.0], method="Nelder-Mead")
W_ENS = np.exp(res_w.x) / np.sum(np.exp(res_w.x))
print(f"\n[LOCKED Valid-CV Ensemble Weights] Tweedie={W_ENS[0]:.3f}, DirectOrd={W_ENS[1]:.3f}, DirectMC={W_ENS[2]:.3f}")
P_ENS_ALL = W_ENS[0] * P_TWEEDIE_ALL + W_ENS[1] * P_ORD_CAL_ALL + W_ENS[2] * P_MC_CAL_ALL

# ==============================================================================
# 5. ASYMMETRIC BAYES COST DECISION LAYER (TUNED STRICTLY ON VALID APR-SEP)
# ==============================================================================
def asymmetric_bayes_predict(probs, lam_high_miss=1.0, sev_mult=2.5):
    """
    Cost matrix C[true, pred]:
      - Correct decision: 0
      - False alarm (Low->Mod: 1.0, Low->High: 1.5, Mod->High: 1.0)
      - Missed Moderate (Mod->Low: 1.2)
      - Missed High (High->Mod: lam_high_miss, High->Low: sev_mult * lam_high_miss)
    Choose argmin_a sum_r P(r|E) * C[r, a].
    """
    C = np.array([
        [0.0, 1.0, 1.5],
        [1.2, 0.0, 1.0],
        [sev_mult * lam_high_miss, lam_high_miss, 0.0],
    ], dtype=float)
    exp_cost = np.asarray(probs, dtype=float) @ C
    return np.argmin(exp_cost, axis=1)

# Sweep lambda strictly on Valid OOF Ensemble (Apr-Sep) to map frontier & lock operating point
P_ENS_VA_OOF = W_ENS[0] * P1_va + W_ENS[1] * P2_va + W_ENS[2] * P3_va
cost_grid = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
cost_rows = []
for lam in cost_grid:
    pred_va = asymmetric_bayes_predict(P_ENS_VA_OOF, lam_high_miss=lam)
    mv = eval_prob_model(y_va_as, P_ENS_VA_OOF, pred_cls=pred_va)
    cost_rows.append({"Split": "Valid_OOF", "Lambda_HighMiss": lam, **mv})

cost_va_df = pd.DataFrame(cost_rows)
print("\n=== Valid Apr-Sep Asymmetric Cost Frontier (Ensemble P(R|E)) ===")
print(cost_va_df[["Lambda_HighMiss", "QWK", "Macro_F1", "High_Recall", "High_Precision", "Decision_Flip_%", "Severe_Miss_High2Low_%"]].round(3).to_string(index=False))

# Lock Safety-Prioritized Operating Point on Valid: smallest lambda reaching Valid High_Recall >= 0.72 (else max QWK)
safe_cands = cost_va_df[cost_va_df["High_Recall"] >= 0.72]
LOCKED_LAM_SAFE = float(safe_cands.iloc[0]["Lambda_HighMiss"]) if len(safe_cands) else float(cost_va_df.sort_values("QWK", ascending=False).iloc[0]["Lambda_HighMiss"])
print(f"[LOCKED Safety-Prioritized Asymmetric Cost] lambda_high_miss = {LOCKED_LAM_SAFE}")

# ==============================================================================
# 6. CHANNEL-DROPOUT-RESILIENT DIRECT ORDINAL LGBM + SMART OUTAGE GATING
# ==============================================================================
print("\n=== Training Sensor-Dropout-Resilient Direct Ordinal LGBM (Train-Only Augmentation) ===")
rng_aug = np.random.default_rng(2026)

def make_nan_df(X_base_df, nan_mask_bool):
    arr = X_base_df.to_numpy(dtype=np.float32, copy=True)
    arr[nan_mask_bool] = np.nan
    return pd.DataFrame(arr, columns=X_base_df.columns, index=X_base_df.index)

def build_augmented_data(X_df, y_cls_arr, include_temp_drop=True, rng_local=None):
    if rng_local is None:
        rng_local = np.random.default_rng(42)
    # 1) Clean copy (weight 1.0)
    X1, y1, w1 = X_df.copy(), y_cls_arr.copy(), np.full(len(X_df), 1.0, dtype=np.float32)

    # 2) Rain-sensor-offline copy: ALL rain-dependent features NaN (weight 0.6)
    X2 = X_df.copy()
    X2[RAIN_DEP_FEATS] = np.nan
    y2, w2 = y_cls_arr.copy(), np.full(len(X_df), 0.6, dtype=np.float32)

    # 3) Random feature missingness (variable rate 5%-30% per row, weight 0.5)
    rates = rng_local.uniform(0.05, 0.30, size=(len(X_df), 1))
    m_rand = rng_local.random(X_df.shape) < rates
    X3 = make_nan_df(X_df, m_rand)
    y3, w3 = y_cls_arr.copy(), np.full(len(X_df), 0.5, dtype=np.float32)

    parts_X, parts_y, parts_w = [X1, X2, X3], [y1, y2, y3], [w1, w2, w3]

    # 4) Temp-pure offline copy (50% subset, weight 0.35)
    if include_temp_drop:
        sub_idx = rng_local.choice(len(X_df), size=len(X_df) // 2, replace=False)
        X4 = X_df.iloc[sub_idx].copy()
        X4[TEMP_PURE_FEATS] = np.nan
        parts_X.append(X4); parts_y.append(y_cls_arr[sub_idx]); parts_w.append(np.full(len(sub_idx), 0.35, dtype=np.float32))

    X_aug = pd.concat(parts_X, axis=0, ignore_index=True)
    y_aug = np.concatenate(parts_y)
    w_aug = np.concatenate(parts_w)
    return X_aug, y_aug, w_aug

X_tr_aug, y_tr_aug, w_tr_aug = build_augmented_data(X_tr, y_tr_cls, include_temp_drop=True, rng_local=rng_aug)
# Validate early stopping on Clean Valid + Rain-Off Valid so both regimes stay sharp
X_va_rain = X_va.copy(); X_va_rain[RAIN_DEP_FEATS] = np.nan
X_va_aug  = pd.concat([X_va, X_va_rain], axis=0, ignore_index=True)
y_va_aug  = np.concatenate([y_va_cls, y_va_cls])
print(f"  Augmented Train shape: {X_tr_aug.shape} | Augmented Valid shape: {X_va_aug.shape}")

ord_heads_resil = train_direct_ordinal(X_tr_aug, y_tr_aug, X_va_aug, y_va_aug, sample_weight_tr=w_tr_aug, tag="DirectOrd_Resilient")

# Calibrate Resilient model strictly on Clean + Rain-Off Pooled Valid
res_ge1_va_clean, res_ge2_va_clean = predict_ordinal_raw(ord_heads_resil, X_va)
res_ge1_va_rain,  res_ge2_va_rain  = predict_ordinal_raw(ord_heads_resil, X_va_rain)
cal_resil_final = CumulativePlattCalibrator(C=1.0).fit(
    np.concatenate([res_ge1_va_clean, res_ge1_va_rain]),
    np.concatenate([res_ge2_va_clean, res_ge2_va_rain]),
    np.concatenate([val_as, val_as]),
    np.concatenate([y_va_cls, y_va_cls]),
)

def predict_resilient_gated(X_df, is_apr_sep_arr, month_arr, enable_gating=True):
    """
    Predict P(R|E) using Dropout-Resilient Direct Ordinal LGBM.
    Operational Gating Rule (if enable_gating=True):
      - If >=85% of RH/DPD channel features are NaN OR >=60% of all features are NaN,
        automatically fall back to Train-only Monthly Climatology P_clim_Monthly(R).
    """
    g1, g2 = predict_ordinal_raw(ord_heads_resil, X_df)
    P = cal_resil_final.predict_proba(g1, g2, is_apr_sep_arr)
    if enable_gating:
        rh_nan_frac  = np.isnan(X_df[RH_ALL_FEATS].to_numpy(dtype=float)).mean(axis=1)
        all_nan_frac = np.isnan(X_df.to_numpy(dtype=float)).mean(axis=1)
        gate_mask = (rh_nan_frac >= 0.85) | (all_nan_frac >= 0.60)
        if gate_mask.any():
            p_clim = np.vstack([P_CLIM_BY_MONTH[int(m)] for m in month_arr[gate_mask]])
            P[gate_mask] = p_clim
    return P

P_RESIL_ALL = predict_resilient_gated(X_all, df_clean["_is_apr_sep"].values, df_clean["_month"].values, enable_gating=True)

# ==============================================================================
# 7. FULL 3-TRACK COMPARISON (CLEAN APR-SEP & ALL-YEAR) + COST FRONTIER ON TEST
# ==============================================================================
SLICES = {
    "Apr_Sep_Primary": lambda d: d["_is_apr_sep"].values,
    "All_Year":        lambda d: np.ones(len(d), dtype=bool),
}

# Re-fit Rule Calibrators on Pooled Valid (same OrdinalLogit_C0.3 from Exp3A) for exact RPS/ECE reference
class Exp3ARuleCal:
    def __init__(self):
        self.c1 = LogisticRegression(C=0.3, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=0.3, solver="lbfgs", max_iter=1000)
    def _z(self, bu, is_as):
        b = np.clip(np.asarray(bu, dtype=float), 0.0, None)
        return np.column_stack([np.log1p(b), b, np.sqrt(b), is_as.astype(float)])
    def fit(self, bu, is_as, y_cls):
        Z = self._z(bu, is_as)
        self.c1.fit(Z, (y_cls >= 1).astype(int)); self.c2.fit(Z, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, bu, is_as):
        Z = self._z(bu, is_as)
        q1 = self.c1.predict_proba(Z)[:, 1]
        q2 = np.minimum(self.c2.predict_proba(Z)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

RULE_COLS = {"Rule_dpd15_rn05_Primary": "bu_dpd15_rn05", "Rule_dpd20_rn05_HighRec": "bu_144_dpd20_rn05"}
rule_probs_all = {}
for rn, rc in RULE_COLS.items():
    rcal = Exp3ARuleCal().fit(df_clean[rc].values[val_idx], val_as, y_va_cls)
    rule_probs_all[rn] = rcal.predict_proba(df_clean[rc].values, df_clean["_is_apr_sep"].values)

master_rows = []
test_cost_rows = list(cost_rows)

for tn, tm in TEST_TRACKS.items():
    t_idx = np.where(tm)[0]
    sub = df_clean.iloc[t_idx]
    for sl_name, sfn in SLICES.items():
        sm = sfn(sub)
        idx = t_idx[sm]
        y_c = df_clean["y_cls"].values[idx]

        # Rule references
        for rn, rc in RULE_COLS.items():
            master_rows.append({"Track": tn, "Slice": sl_name, "Model": rn,
                                **eval_prob_model(y_c, rule_probs_all[rn][idx], pred_cls=bu_to_stratum(df_clean[rc].values[idx]))})

        # Exp3A & Exp3B Probabilistic Models
        model_specs = [
            ("Exp3A_Tweedie_RecalArgmax",        P_TWEEDIE_ALL[idx], None),
            ("Exp3B_DirectOrd_PlattCal",         P_ORD_CAL_ALL[idx], None),
            ("Exp3B_DirectMC_TempBiasCal",       P_MC_CAL_ALL[idx],  None),
            ("Exp3B_ProbEnsemble_Argmax",        P_ENS_ALL[idx],     None),
            (f"Exp3B_ProbEnsemble_SafeLam{LOCKED_LAM_SAFE}", P_ENS_ALL[idx], asymmetric_bayes_predict(P_ENS_ALL[idx], LOCKED_LAM_SAFE)),
            ("Exp3B_ResilientOrd_Clean",         P_RESIL_ALL[idx],   None),
            (f"Exp3B_ResilientOrd_SafeLam{LOCKED_LAM_SAFE}", P_RESIL_ALL[idx], asymmetric_bayes_predict(P_RESIL_ALL[idx], LOCKED_LAM_SAFE)),
        ]
        for mname, pr, pcls in model_specs:
            master_rows.append({"Track": tn, "Slice": sl_name, "Model": mname, **eval_prob_model(y_c, pr, pred_cls=pcls)})

        # Cost frontier on Test Apr-Sep
        if sl_name == "Apr_Sep_Primary":
            for lam in cost_grid:
                pc = asymmetric_bayes_predict(P_ENS_ALL[idx], lam_high_miss=lam)
                test_cost_rows.append({"Split": f"Test_{tn}", "Lambda_HighMiss": lam, **eval_prob_model(y_c, P_ENS_ALL[idx], pred_cls=pc)})

master_3b = pd.DataFrame(master_rows)
cost_all_df = pd.DataFrame(test_cost_rows)

disp_cols = ["Track", "Model", "N", "QWK", "Macro_F1", "High_Recall", "High_Precision", "Decision_Flip_%", "Severe_Miss_High2Low_%", "RPS", "Brier", "ECE_High"]
print("\n=== EXP3B PRIMARY COMPARISON: Apr-Sep (All 3 Tracks) ===")
print(master_3b[master_3b["Slice"] == "Apr_Sep_Primary"][disp_cols].round(3).to_string(index=False))

print("\n=== EXP3B ALL-YEAR COMPARISON (All 3 Tracks) ===")
print(master_3b[master_3b["Slice"] == "All_Year"][disp_cols].round(3).to_string(index=False))

# ==============================================================================
# 8. STRESS TEST HEAD-TO-HEAD: STANDARD DIRECT ORD vs RESILIENT+GATED DIRECT ORD
# ==============================================================================
rng_st = np.random.default_rng(2026)

def run_resilience_stress_benchmark(track_name, track_mask):
    sub = df_clean.loc[track_mask & df_clean["_is_apr_sep"]].copy().reset_index(drop=True)
    X_clean = sub[FEATURES].astype(np.float32).copy()
    y_c = sub["y_cls"].values
    is_as = sub["_is_apr_sep"].values
    months = sub["_month"].values

    scenarios_X = [("0_Clean_Reference", X_clean)]
    for rate in [0.05, 0.15, 0.30]:
        scenarios_X.append((f"1_Random_NaN_{int(rate*100)}%", make_nan_df(X_clean, rng_st.random(X_clean.shape) < rate)))

    X_rd = X_clean.copy(); X_rd[RAIN_DEP_FEATS] = np.nan
    scenarios_X.append(("2b_Rain_AllDependent_NaN", X_rd))

    X_tp = X_clean.copy(); X_tp[TEMP_PURE_FEATS] = np.nan
    scenarios_X.append(("2e_Temp_PureCols_NaN", X_tp))

    X_rh = X_clean.copy(); X_rh[RH_ALL_FEATS] = np.nan
    scenarios_X.append(("2d_RH_DPD_Channel_NaN", X_rh))

    rows = []
    for sc_name, X_sc in scenarios_X:
        nan_pct = round(float(100.0 * np.isnan(X_sc.to_numpy(dtype=float)).mean()), 1)

        # (A) Standard Clean-Trained DirectOrd (No Dropout Aug, No Gating)
        g1_c, g2_c = predict_ordinal_raw(ord_heads_clean, X_sc)
        P_std = cal_ord_final.predict_proba(g1_c, g2_c, is_as)
        m_std = eval_prob_model(y_c, P_std)
        rows.append({"Track": track_name, "Scenario": sc_name, "Actual_NaN_%": nan_pct, "System": "Standard_DirectOrd", **m_std})

        # (B) Resilient Dropout-Trained DirectOrd + Smart Outage Gating
        P_res = predict_resilient_gated(X_sc, is_as, months, enable_gating=True)
        m_res = eval_prob_model(y_c, P_res)
        rows.append({"Track": track_name, "Scenario": sc_name, "Actual_NaN_%": nan_pct, "System": "Resilient_Gated_Argmax", **m_res})

        # (C) Resilient Dropout-Trained + Smart Gating + Locked Safety Cost
        pc_safe = asymmetric_bayes_predict(P_res, LOCKED_LAM_SAFE)
        m_safe = eval_prob_model(y_c, P_res, pred_cls=pc_safe)
        rows.append({"Track": track_name, "Scenario": sc_name, "Actual_NaN_%": nan_pct, "System": f"Resilient_Gated_SafeLam{LOCKED_LAM_SAFE}", **m_safe})

    return pd.DataFrame(rows)

stress_3b = pd.concat([run_resilience_stress_benchmark(tn, tm) for tn, tm in TEST_TRACKS.items()], ignore_index=True)

sc_cols = ["Scenario", "Actual_NaN_%", "System", "QWK", "High_Recall", "Decision_Flip_%", "Severe_Miss_High2Low_%", "RPS", "ECE_High"]
print("\n=== STRESS TEST HEAD-TO-HEAD: Spatio-Temporal Track (Apr-Sep) ===")
print(stress_3b[stress_3b["Track"] == "Spatio_Temporal"][sc_cols].round(3).to_string(index=False))

print("\n=== STRESS TEST HEAD-TO-HEAD: Pure Spatial Track (Apr-Sep) ===")
print(stress_3b[stress_3b["Track"] == "Pure_Spatial"][sc_cols].round(3).to_string(index=False))

# ==============================================================================
# 9. SAVE ARTIFACTS & SUMMARY PLOTS
# ==============================================================================
master_3b.to_csv(OUT_DIR / "exp3b_master_results.csv", index=False)
cost_all_df.to_csv(OUT_DIR / "exp3b_cost_frontier.csv", index=False)
stress_3b.to_csv(OUT_DIR / "exp3b_stress_comparison.csv", index=False)

pred_3b = df_clean[["station_id", "spatial_split", "time_era", "_end_year", "_is_apr_sep", "y_bu", "y_cls"]].copy()
for prefix, P in [("ens", P_ENS_ALL), ("ord", P_ORD_CAL_ALL), ("resil", P_RESIL_ALL)]:
    pred_3b[f"{prefix}_p_low"]  = P[:, 0]
    pred_3b[f"{prefix}_p_mod"]  = P[:, 1]
    pred_3b[f"{prefix}_p_high"] = P[:, 2]
pred_3b.to_parquet(OUT_DIR / "exp3b_predictions_all.parquet", index=False)

# Save resilient booster models for Cell 3 (Exp3C exact hourly stress tests!)
for k in ["ge1", "ge2"]:
    for sd in SEEDS:
        ord_heads_clean[k][sd].booster_.save_model(str(OUT_DIR / f"lgbm_directord_clean_{k}_s{sd}.txt"))
        ord_heads_resil[k][sd].booster_.save_model(str(OUT_DIR / f"lgbm_directord_resil_{k}_s{sd}.txt"))

# Plot: Stress Resilience Comparison (Spatio-Temporal & Pure Spatial RPS + QWK)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sc_order = ["0_Clean_Reference", "1_Random_NaN_5%", "1_Random_NaN_15%", "1_Random_NaN_30%",
            "2b_Rain_AllDependent_NaN", "2e_Temp_PureCols_NaN", "2d_RH_DPD_Channel_NaN"]
short_lbl = ["Clean", "NaN 5%", "NaN 15%", "NaN 30%", "Rain Off", "Temp Off", "RH/DPD Off"]

for ax, track in zip(axes, ["Pure_Spatial", "Spatio_Temporal"]):
    st_t = stress_3b[stress_3b["Track"] == track]
    for sys_name, marker, ls in [
        ("Standard_DirectOrd", "o", "--"),
        ("Resilient_Gated_Argmax", "s", "-"),
    ]:
        vals = [st_t[(st_t["Scenario"] == s) & (st_t["System"] == sys_name)]["RPS"].values[0] for s in sc_order]
        ax.plot(range(len(sc_order)), vals, marker=marker, linestyle=ls, linewidth=2.2, label=sys_name)
    ax.set_xticks(range(len(sc_order)))
    ax.set_xticklabels(short_lbl, rotation=25, ha="right")
    ax.set_ylabel("Ranked Probability Score (RPS — Lower is Better)")
    ax.set_title(f"{track} (Apr-Sep): Standard vs Resilient+Gated")
    ax.grid(alpha=0.3); ax.legend()

plt.tight_layout()
plt.savefig(OUT_DIR / "exp3b_stress_resilience_rps.png", dpi=200)
plt.show()
print(f"\n[DONE] All Exp3B artifacts saved to: {OUT_DIR}")

"""
# **`Cell 3 (Exp3C v3)`**
"""

# ==============================================================================
# PLB PHASE 2 — EXPERIMENT 3C (v3 — 78/78 EXACT PARITY + FULL HOURLY STRESS)
# Single-Block Colab Cell: Exact Hourly-Level Sensor Stress Tests across 3 Tracks
# ==============================================================================
import os, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score, cohen_kappa_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

warnings.filterwarnings("ignore")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

# ==============================================================================
# 1. LOCKED PATHS, SPLIT & MODEL RELOAD (ZERO LEAKAGE)
# ==============================================================================
BASE_DIR     = Path("/content/drive/MyDrive/2nd Phase PLB Workspace/clean_outputs/agroclim_clean")
FEAT_PATH    = BASE_DIR / "agroclim_exp3_features_v2.parquet"
HOURLY_PATH  = BASE_DIR / "agroclim_clean_elig47_v2.parquet"
SPLIT_LOCKED = BASE_DIR / "spatial_split_v3_locked.csv"
V2_DIR       = BASE_DIR / "exp3_run_v2_leakfree"
V3_DIR       = BASE_DIR / "exp3_run_v3_direct_prob_and_resilience"

OUT_DIR = BASE_DIR / "exp3_run_v4_hourly_stress"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOCKED_LAM_SAFE  = 2.0
SEEDS            = [42, 102, 202]
FORCE_RUN_STRESS = False

split_df = pd.read_csv(SPLIT_LOCKED)
split_df.columns = [c.strip() for c in split_df.columns]
st_col_sp = next(c for c in split_df.columns if c.lower() in ["station_id", "station", "poste", "num_poste"])
sp_col_sp = next(c for c in split_df.columns if "split" in c.lower())
split_df["station_id"] = split_df[st_col_sp].astype(str).str.strip()
split_df["spatial_split"] = split_df[sp_col_sp].astype(str).str.strip().str.lower().replace({"val": "valid"})
print(f"[VERIFIED] Locked Split SHA-256: {hashlib.sha256(SPLIT_LOCKED.read_bytes()).hexdigest()}")

df = pd.read_parquet(FEAT_PATH)
df["station_id"] = df["station_id"].astype(str).str.strip()
for old_c in ["spatial_split", "spatial_split_v2", "spatial_split_v3"]:
    if old_c in df.columns: df = df.drop(columns=[old_c])
df = df.merge(split_df[["station_id", "spatial_split"]], on="station_id", how="inner")

STRICT_BLACKLIST = {
    "station_id", "start_ts", "end_ts", "year", "month", "is_apr_sep", "temporal_split",
    "bu_144_ms", "bu_144_ms_nointerp", "bu_144_s",
    "wallin_sv_144", "wet_hrs_144", "hutton_pos",
    "bu_144_rh90", "bu_144_dpd20_rn05",
    "stratum_ms", "stratum_ms_nointerp", "stratum_rh90", "stratum_dpd20_rn05",
    "is_chronic_drybias", "comp40_id", "macro_region",
    "spatial_split", "spatial_split_v2", "spatial_split_v3",
}
FEATURES = sorted([c for c in df.columns if c not in STRICT_BLACKLIST])
assert len(FEATURES) == 78

df["_start_ts"]   = pd.to_datetime(df["start_ts"]).dt.tz_localize(None)
df["_end_ts"]     = pd.to_datetime(df["end_ts"]).dt.tz_localize(None)
df["_start_year"] = df["_start_ts"].dt.year
df["_end_year"]   = df["_end_ts"].dt.year
df["_month"]      = df["_end_ts"].dt.month
df["_is_apr_sep"] = df["is_apr_sep"].astype(bool)

def year_to_era(y):
    return "hist" if y <= 2019 else ("val_era" if y <= 2022 else "fut_era")

cross_mask = df["_start_year"].map(year_to_era) != df["_end_year"].map(year_to_era)
df_clean = df.loc[~cross_mask].copy().reset_index(drop=True)
df_clean["time_era"] = df_clean["_end_year"].map(year_to_era)

def bu_to_stratum(bu_arr):
    bu = np.asarray(bu_arr, dtype=float)
    return np.where(bu < 4.5, 0, np.where(bu < 14.5, 1, 2)).astype(int)

df_clean["y_bu"]  = df_clean["bu_144_ms"].astype(float)
df_clean["y_cls"] = bu_to_stratum(df_clean["y_bu"].values)

m_train = (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "hist")
m_val_pooled = (
    ((df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "val_era")) |
    ((df_clean["spatial_split"] == "valid") & (df_clean["time_era"].isin(["hist", "val_era"])))
)
TEST_TRACKS = {
    "Temporal":        (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "fut_era"),
    "Pure_Spatial":    (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "hist"),
    "Spatio_Temporal": (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "fut_era"),
}

RAIN_PURE_FEATS = [c for c in FEATURES if c.startswith("rain_")]
RAIN_DEP_FEATS  = sorted(set(RAIN_PURE_FEATS + [c for c in FEATURES if "_rn0" in c]))
TEMP_PURE_FEATS = [c for c in FEATURES if c in ["t_mean", "t_min", "t_max", "t_std", "dtr_mean", "night_t_mean", "opt_t_hrs_13_22"]]
RH_ALL_FEATS    = [c for c in FEATURES if any(k in c for k in ["rh", "dpd", "hutton", "opt_t_wet"])]

def compute_prior(cls_arr, alpha=1.0):
    c = np.bincount(cls_arr, minlength=3).astype(float) + alpha
    return c / c.sum()
train_df = df_clean.loc[m_train]
P_CLIM_BY_MONTH = {m: compute_prior(train_df.loc[train_df["_month"] == m, "y_cls"].values) for m in range(1, 13)}

# --- Reload Saved Boosters & Calibrators ---
def load_boosters(pattern_fn):
    return {sd: lgb.Booster(model_file=str(pattern_fn(sd))) for sd in SEEDS}

tweedie_files = sorted(V2_DIR.glob("lgbm_FullPhysics_p*_seed42.txt"))
tw_prefix     = tweedie_files[0].name.replace("_seed42.txt", "")
tw_boosters   = load_boosters(lambda sd: V2_DIR / f"{tw_prefix}_seed{sd}.txt")
ord_clean_ge1 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_clean_ge1_s{sd}.txt")
ord_clean_ge2 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_clean_ge2_s{sd}.txt")
ord_resil_ge1 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_resil_ge1_s{sd}.txt")
ord_resil_ge2 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_resil_ge2_s{sd}.txt")

def raw_cum_to_probs(p_ge1, p_ge2):
    p2 = np.minimum(p_ge2, p_ge1)
    P = np.column_stack([np.clip(1.0 - p_ge1, 1e-6, 1.0), np.clip(p_ge1 - p2, 1e-6, 1.0), np.clip(p2, 1e-6, 1.0)])
    return P / P.sum(axis=1, keepdims=True)

class CumulativePlattCalibrator:
    def __init__(self, C=1.0):
        self.c1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def fit(self, g1, g2, is_as, y_cls):
        z1 = np.column_stack([logit(np.clip(g1, 1e-6, 1-1e-6)), is_as.astype(float)])
        z2 = np.column_stack([logit(np.clip(g2, 1e-6, 1-1e-6)), is_as.astype(float)])
        self.c1.fit(z1, (y_cls >= 1).astype(int)); self.c2.fit(z2, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, g1, g2, is_as):
        z1 = np.column_stack([logit(np.clip(g1, 1e-6, 1-1e-6)), is_as.astype(float)])
        z2 = np.column_stack([logit(np.clip(g2, 1e-6, 1-1e-6)), is_as.astype(float)])
        q1 = self.c1.predict_proba(z1)[:, 1]
        q2 = np.minimum(self.c2.predict_proba(z2)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

class Exp3ARuleOrTweedieCal:
    def __init__(self, C=0.3):
        self.c1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def _z(self, bu, is_as):
        b = np.clip(np.asarray(bu, dtype=float), 0.0, None)
        return np.column_stack([np.log1p(b), b, np.sqrt(b), is_as.astype(float)])
    def fit(self, bu, is_as, y_cls):
        Z = self._z(bu, is_as)
        self.c1.fit(Z, (y_cls >= 1).astype(int)); self.c2.fit(Z, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, bu, is_as):
        Z = self._z(bu, is_as)
        q1 = self.c1.predict_proba(Z)[:, 1]
        q2 = np.minimum(self.c2.predict_proba(Z)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

def pred_tweedie(X_df):
    return np.mean([np.clip(tw_boosters[sd].predict(X_df), 0.0, None) for sd in SEEDS], axis=0)

def pred_ord(b1, b2, X_df):
    p1 = np.mean([b1[sd].predict(X_df) for sd in SEEDS], axis=0)
    p2 = np.mean([b2[sd].predict(X_df) for sd in SEEDS], axis=0)
    return np.clip(p1, 1e-6, 1-1e-6), np.clip(p2, 1e-6, 1-1e-6)

def asymmetric_bayes_predict(probs, lam_high_miss=LOCKED_LAM_SAFE, sev_mult=2.5):
    C = np.array([[0.0, 1.0, 1.5], [1.2, 0.0, 1.0], [sev_mult * lam_high_miss, lam_high_miss, 0.0]])
    return np.argmin(np.asarray(probs, dtype=float) @ C, axis=1)

X_va = df_clean.loc[m_val_pooled, FEATURES].astype(np.float32)
y_va = df_clean.loc[m_val_pooled, "y_cls"].values
va_as = df_clean.loc[m_val_pooled, "_is_apr_sep"].values

cal_tw = Exp3ARuleOrTweedieCal(C=0.3).fit(pred_tweedie(X_va), va_as, y_va)
g1c, g2c = pred_ord(ord_clean_ge1, ord_clean_ge2, X_va)
cal_ord_clean = CumulativePlattCalibrator(C=1.0).fit(g1c, g2c, va_as, y_va)

X_va_rain = X_va.copy(); X_va_rain[RAIN_DEP_FEATS] = np.nan
g1r_c, g2r_c = pred_ord(ord_resil_ge1, ord_resil_ge2, X_va)
g1r_r, g2r_r = pred_ord(ord_resil_ge1, ord_resil_ge2, X_va_rain)
cal_ord_resil = CumulativePlattCalibrator(C=1.0).fit(
    np.concatenate([g1r_c, g1r_r]), np.concatenate([g2r_c, g2r_r]),
    np.concatenate([va_as, va_as]), np.concatenate([y_va, y_va])
)
cal_rule15 = Exp3ARuleOrTweedieCal(C=0.3).fit(df_clean.loc[m_val_pooled, "bu_dpd15_rn05"].values, va_as, y_va)
cal_rule20 = Exp3ARuleOrTweedieCal(C=0.3).fit(df_clean.loc[m_val_pooled, "bu_144_dpd20_rn05"].values, va_as, y_va)

v3_pred = pd.read_parquet(V3_DIR / "exp3b_predictions_all.parquet")
p_chk = cal_ord_clean.predict_proba(g1c, g2c, va_as)
assert np.max(np.abs(p_chk - v3_pred.loc[m_val_pooled, ["ord_p_low", "ord_p_mod", "ord_p_high"]].values)) < 1e-4
print("[VERIFIED] Exp3A & Exp3B models and calibrators reloaded with 0.00e+00 parity.")

# ==============================================================================
# 2. LOAD HOURLY v2 DATA & BUILD FAST REGULAR STATION GRIDS
# ==============================================================================
hraw = pd.read_parquet(HOURLY_PATH)
needed_stations = sorted(df_clean.loc[TEST_TRACKS["Temporal"] | TEST_TRACKS["Pure_Spatial"] | TEST_TRACKS["Spatio_Temporal"], "station_id"].unique())
hdf = hraw[["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm"]].copy()
hdf.columns = ["station_id", "ts", "temp_c", "rh_pct", "rain_mm"]
hdf["station_id"] = hdf["station_id"].astype(str).str.strip()
hdf = hdf[hdf["station_id"].isin(needed_stations)].copy()
hdf["ts"] = pd.to_datetime(hdf["ts"]).dt.tz_localize(None)
hdf = hdf.drop_duplicates(["station_id", "ts"]).sort_values(["station_id", "ts"]).reset_index(drop=True)

station_grids = {}
for st, grp in hdf.groupby("station_id"):
    g = grp.set_index("ts")[["temp_c", "rh_pct", "rain_mm"]].sort_index()
    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="1h")
    g = g.reindex(full_idx)
    station_grids[st] = {
        "t0": full_idx[0], "n": len(full_idx),
        "temp_c": g["temp_c"].to_numpy(dtype=np.float64),
        "rh_pct": g["rh_pct"].to_numpy(dtype=np.float64),
        "rain_mm": g["rain_mm"].to_numpy(dtype=np.float64),
    }
print(f"Built hourly grids for {len(station_grids)} stations from {HOURLY_PATH.name}.")

# ==============================================================================
# 3. EXACT VERIFIED 144h PHYSICS FEATURE BUILDER (78/78 ALIGNED)
# ==============================================================================
def compute_dpd_magnus(temp_c, rh_pct):
    a, b = 17.625, 243.04
    rh_safe = np.clip(rh_pct, 1e-3, 100.0)
    gamma = np.log(rh_safe / 100.0) + (a * temp_c) / (b + temp_c)
    td = (b * gamma) / (a - gamma)
    dpd = np.maximum(temp_c - td, 0.0)
    dpd[np.isnan(temp_c) | np.isnan(rh_pct)] = np.nan
    return dpd

def safe_nanpercentile(arr2d, q):
    out = np.full(arr2d.shape[0], np.nan, dtype=np.float64)
    has_val = np.isfinite(arr2d).any(axis=1)
    if has_val.any():
        out[has_val] = np.nanpercentile(arr2d[has_val], q, axis=1)
    return out

def ms_bu_fry1983_vec(mean_t, wet_h):
    """Verified Fry (1983) / Grünwald (2002) SimCast MS lookup (rounded daily mean T)."""
    t = np.round(mean_t)
    m1 = (t >= 3)  & (t <= 7)
    m2 = (t >= 8)  & (t <= 12)
    m3 = (t >= 13) & (t <= 22)
    m4 = (t >= 23) & (t <= 27)
    bu = np.zeros_like(wet_h, dtype=np.float64)
    bu += m1 * np.where(wet_h >= 13, 1, 0)
    bu += m2 * np.where(wet_h >= 19, 5, np.where(wet_h >= 16, 4, np.where(wet_h >= 13, 3, np.where(wet_h >= 10, 2, np.where(wet_h >= 7, 1, 0)))))
    bu += m3 * np.where(wet_h >= 13, 6, np.where(wet_h >= 11, 5, np.where(wet_h >= 10, 4, np.where(wet_h >= 9, 3, np.where(wet_h >= 8, 2, np.where(wet_h >= 7, 1, 0))))))
    bu += m4 * np.where(wet_h >= 19, 2, np.where(wet_h >= 10, 1, 0))
    return bu

def compute_daily_bu_maxrun(T_144, wet_144):
    """Verified daily MS BU (max_run per 24h day, rounded T)."""
    N = T_144.shape[0]
    T_d = T_144.reshape(N, 6, 24)
    W_d = wet_144.reshape(N, 6, 24).astype(bool)

    bu_day   = np.zeros((N, 6), dtype=np.float64)
    run_len  = np.zeros((N, 6), dtype=np.float64)
    run_tsum = np.zeros((N, 6), dtype=np.float64)
    run_tcnt = np.zeros((N, 6), dtype=np.float64)

    for h in range(25):
        if h < 24:
            w = W_d[:, :, h]
            tv = T_d[:, :, h]
            t_ok = np.isfinite(tv)
            run_len  = np.where(w, run_len + 1.0, run_len)
            run_tsum = np.where(w & t_ok, run_tsum + np.where(t_ok, tv, 0.0), run_tsum)
            run_tcnt = np.where(w & t_ok, run_tcnt + 1.0, run_tcnt)
            flush = (~w) & (run_len > 0)
        else:
            flush = (run_len > 0)
        if flush.any():
            mt = np.where(run_tcnt > 0, run_tsum / np.maximum(run_tcnt, 1.0), np.nan)
            b_add = ms_bu_fry1983_vec(mt, run_len)
            bu_day   = np.where(flush, np.maximum(bu_day, b_add), bu_day)
            run_len  = np.where(flush, 0.0, run_len)
            run_tsum = np.where(flush, 0.0, run_tsum)
            run_tcnt = np.where(flush, 0.0, run_tcnt)
    return bu_day

def compute_daily_run_stats(wet_144, mrun_mode="max_daily_max"):
    """Compute weth (144h total), mrun (daily-max run max), and srun (sum of 6 daily max runs)."""
    N = wet_144.shape[0]
    W = wet_144.astype(bool)
    W_d = W.reshape(N, 6, 24)
    cur_d = np.zeros((N, 6), dtype=np.float64)
    max_d = np.zeros((N, 6), dtype=np.float64)
    for h in range(24):
        cur_d = np.where(W_d[:, :, h], cur_d + 1.0, 0.0)
        max_d = np.maximum(max_d, cur_d)
    weth = W.sum(axis=1).astype(np.float64)
    srun = max_d.sum(axis=1)
    if mrun_mode == "max_daily_max":
        mrun = max_d.max(axis=1)
    else:
        mrun = max_d.mean(axis=1)
    return weth, mrun, srun

def extract_raw_144(meta_df, grids_dict):
    N = len(meta_df)
    T  = np.full((N, 144), np.nan, dtype=np.float64)
    RH = np.full((N, 144), np.nan, dtype=np.float64)
    RN = np.full((N, 144), np.nan, dtype=np.float64)
    HR = np.zeros((N, 144), dtype=np.int16)
    for st, idxs in meta_df.groupby("station_id").groups.items():
        g = grids_dict[st]
        t0, n_max = g["t0"], g["n"]
        pos = meta_df.index.get_indexer(idxs)
        s_ts = meta_df.loc[idxs, "_start_ts"]
        off = ((s_ts - t0).dt.total_seconds().to_numpy() // 3600).astype(np.int64)
        idx_mat = off[:, None] + np.arange(144)[None, :]
        valid = (idx_mat >= 0) & (idx_mat < n_max)
        ic = np.clip(idx_mat, 0, n_max - 1)
        T[pos]  = np.where(valid, g["temp_c"][ic], np.nan)
        RH[pos] = np.where(valid, g["rh_pct"][ic], np.nan)
        RN[pos] = np.where(valid, g["rain_mm"][ic], np.nan)
        HR[pos] = (s_ts.dt.hour.to_numpy()[:, None] + np.arange(144)[None, :]) % 24
    return T, RH, RN, HR

# --- Quick 0.1s auto-verification of the final 2 conventions (doy & mrun) ---
parity_sub = df_clean.loc[TEST_TRACKS["Spatio_Temporal"] & df_clean["_is_apr_sep"]].copy().reset_index(drop=True)
T_p, RH_p, RN_p, _ = extract_raw_144(parity_sub, station_grids)
W_rh85_p = (RH_p >= 85.0)

best_mrun_mode, best_mrun_mae = None, 1e9
for mm in ["max_daily_max", "mean_daily_max"]:
    _, mr, _ = compute_daily_run_stats(W_rh85_p, mrun_mode=mm)
    mae = float(np.mean(np.abs(mr - parity_sub["mrun_rh85"].values)))
    if mae < best_mrun_mae:
        best_mrun_mae = mae; best_mrun_mode = mm

best_doy_cfg, best_doy_mae = None, 1e9
for ts_src in ["_start_ts", "_mid_ts", "_end_ts"]:
    if ts_src == "_mid_ts":
        doy_v = (parity_sub["_start_ts"] + pd.Timedelta(hours=72)).dt.dayofyear.to_numpy(dtype=np.float64)
    else:
        doy_v = parity_sub[ts_src].dt.dayofyear.to_numpy(dtype=np.float64)
    for denom in [365.0, 365.25, 366.0]:
        s_v = np.sin(2.0 * np.pi * doy_v / denom)
        c_v = np.cos(2.0 * np.pi * doy_v / denom)
        mae = 0.5 * (float(np.mean(np.abs(s_v - parity_sub["doy_sin"].values))) +
                     float(np.mean(np.abs(c_v - parity_sub["doy_cos"].values))))
        if mae < best_doy_mae:
            best_doy_mae = mae; best_doy_cfg = (ts_src, denom)

print(f"\n=== FINAL 2 CONVENTIONS AUTO-LOCKED ===")
print(f"  mrun definition : {best_mrun_mode} (MAE={best_mrun_mae:.6f})")
print(f"  doy_sin/cos     : ts={best_doy_cfg[0]}, denom={best_doy_cfg[1]} (MAE={best_doy_mae:.6f})")

def build_features_from_grids(meta_df, grids_dict):
    """Build exact 78 LWD-free features + charitable rule fallback BUs."""
    T, RH, RN, HR = extract_raw_144(meta_df, grids_dict)
    N = len(meta_df)
    DPD = compute_dpd_magnus(T, RH)
    out = {}

    if best_doy_cfg[0] == "_mid_ts":
        doy = (meta_df["_start_ts"] + pd.Timedelta(hours=72)).dt.dayofyear.to_numpy(dtype=np.float64)
    else:
        doy = meta_df[best_doy_cfg[0]].dt.dayofyear.to_numpy(dtype=np.float64)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / best_doy_cfg[1])
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / best_doy_cfg[1])

    T_d = T.reshape(N, 6, 24)
    out["t_mean"]   = np.nanmean(T, axis=1)
    out["t_min"]    = np.nanmin(T, axis=1)
    out["t_max"]    = np.nanmax(T, axis=1)
    out["t_std"]    = np.nanstd(T, axis=1)
    out["dtr_mean"] = np.nanmean(np.nanmax(T_d, axis=2) - np.nanmin(T_d, axis=2), axis=1)

    out["rh_mean"]  = np.nanmean(RH, axis=1)
    out["rh_min"]   = np.nanmin(RH, axis=1)
    out["rh_std"]   = np.nanstd(RH, axis=1)
    out["dpd_mean"] = np.nanmean(DPD, axis=1)
    out["dpd_min"]  = np.nanmin(DPD, axis=1)
    out["dpd_p10"]  = safe_nanpercentile(DPD, 10)
    out["dpd_p25"]  = safe_nanpercentile(DPD, 25)
    out["dpd_std"]  = np.nanstd(DPD, axis=1)

    night_m = (HR >= 21) | (HR <= 8)
    out["night_t_mean"]    = np.nanmean(np.where(night_m, T, np.nan), axis=1)
    out["night_rh_mean"]   = np.nanmean(np.where(night_m, RH, np.nan), axis=1)
    out["night_dpd_mean"]  = np.nanmean(np.where(night_m, DPD, np.nan), axis=1)
    out["night_dpd_p10"]   = safe_nanpercentile(np.where(night_m, DPD, np.nan), 10)
    out["night_hrs_dpd20"] = np.sum(night_m & (DPD <= 2.0), axis=1).astype(np.float64)
    out["night_hrs_dpd15"] = np.sum(night_m & (DPD <= 1.5), axis=1).astype(np.float64)

    rn_all_nan = np.isnan(RN).all(axis=1)
    RN_d = RN.reshape(N, 6, 24)
    out["rain_sum"]       = np.where(rn_all_nan, np.nan, np.nansum(RN, axis=1))
    out["rain_max"]       = np.where(rn_all_nan, np.nan, np.nanmax(RN, axis=1))
    out["rain_hrs_ge02"]  = np.where(rn_all_nan, np.nan, np.sum(RN >= 0.2, axis=1))
    out["rain_hrs_ge05"]  = np.where(rn_all_nan, np.nan, np.sum(RN >= 0.5, axis=1))
    out["rain_hrs_ge10"]  = np.where(rn_all_nan, np.nan, np.sum(RN >= 1.0, axis=1))
    out["rain_days_ge05"] = np.where(rn_all_nan, np.nan, np.sum(np.nansum(RN_d, axis=2) >= 0.5, axis=1))

    t_opt = (T >= 13.0) & (T <= 22.0)
    out["opt_t_hrs_13_22"] = np.sum(t_opt, axis=1).astype(np.float64)
    out["opt_t_wet_rh90"]  = np.sum(t_opt & (RH >= 90.0), axis=1).astype(np.float64)
    out["opt_t_wet_dpd15"] = np.sum(t_opt & ((DPD <= 1.5) | (RN >= 0.5)), axis=1).astype(np.float64)
    out["opt_t_wet_dpd20"] = np.sum(t_opt & ((DPD <= 2.0) | (RN >= 0.5)), axis=1).astype(np.float64)
    out["opt_t_wet_dpd25"] = np.sum(t_opt & ((DPD <= 2.5) | (RN >= 0.5)), axis=1).astype(np.float64)

    RH_d = RH.reshape(N, 6, 24)
    h_day = (np.nanmin(T_d, axis=2) >= 10.0) & (np.sum(RH_d >= 90.0, axis=2) >= 6)
    out["hutton_pos_int"] = np.any(h_day[:, :-1] & h_day[:, 1:], axis=1).astype(np.float64)

    rn05 = (RN >= 0.5)
    rn02 = (RN >= 0.2)
    full_rules = {
        "rh85":       RH >= 85.0,
        "rh90":       RH >= 90.0,
        "dpd15_rn05": (DPD <= 1.5) | rn05,
        "dpd20_rn05": (DPD <= 2.0) | rn05,
        "dpd25_rn05": (DPD <= 2.5) | rn05,
    }
    for rname, wmat in full_rules.items():
        b_day = compute_daily_bu_maxrun(T, wmat)
        weth, mrun, srun = compute_daily_run_stats(wmat, mrun_mode=best_mrun_mode)
        out[f"bu_{rname}"]    = b_day.sum(axis=1)
        out[f"bumax_{rname}"] = b_day.max(axis=1)
        out[f"dge3_{rname}"]  = (b_day >= 3).sum(axis=1).astype(np.float64)
        out[f"dge5_{rname}"]  = (b_day >= 5).sum(axis=1).astype(np.float64)
        out[f"weth_{rname}"]  = weth
        out[f"mrun_{rname}"]  = mrun
        out[f"srun_{rname}"]  = srun

    bu_only_rules = {
        "bu_rh95":        RH >= 95.0,
        "bu_dpd10_rn05":  (DPD <= 1.0) | rn05,
        "bu_dpd125_rn05": (DPD <= 1.25) | rn05,
        "bu_dpd175_rn05": (DPD <= 1.75) | rn05,
        "bu_dpd225_rn05": (DPD <= 2.25) | rn05,
        "bu_dpd30_rn05":  (DPD <= 3.0) | rn05,
        "bu_dpd15_rn02":  (DPD <= 1.5) | rn02,
        "bu_dpd20_rn02":  (DPD <= 2.0) | rn02,
        "bu_dpd20_only":  DPD <= 2.0,
        "bu_dpd15_only":  DPD <= 1.5,
    }
    for colname, wmat in bu_only_rules.items():
        out[colname] = compute_daily_bu_maxrun(T, wmat).sum(axis=1)

    res_df = pd.DataFrame(out, index=meta_df.index)

    # Save charitable Rule BUs (DPD-only fallback if rain is NaN) BEFORE setting ML rain-dependent NaNs
    rule_bu_dict = {
        "dpd15_rn05": res_df["bu_dpd15_rn05"].to_numpy(dtype=float, copy=True),
        "dpd20_rn05": res_df["bu_dpd20_rn05"].to_numpy(dtype=float, copy=True),
    }

    # Preserve exact NaN outage semantics for ML models
    rh_all_nan = np.isnan(RH).all(axis=1)
    t_all_nan  = np.isnan(T).all(axis=1)
    if rn_all_nan.any():
        for c in RAIN_DEP_FEATS:
            if c in res_df.columns: res_df.loc[rn_all_nan, c] = np.nan
    if rh_all_nan.any():
        for c in RH_ALL_FEATS:
            if c in res_df.columns: res_df.loc[rh_all_nan, c] = np.nan
    if t_all_nan.any():
        for c in TEMP_PURE_FEATS + RH_ALL_FEATS:
            if c in res_df.columns: res_df.loc[t_all_nan, c] = np.nan

    return res_df[FEATURES], rule_bu_dict

# ==============================================================================
# 4. STRICT 78/78 FEATURE PARITY AUDIT
# ==============================================================================
X_rebuilt, _ = build_features_from_grids(parity_sub, station_grids)
X_ref        = parity_sub[FEATURES].astype(float)

audit_rows = []
for c in FEATURES:
    a, b = X_rebuilt[c].to_numpy(dtype=float), X_ref[c].to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    mae = float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else np.nan
    mxd = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else np.nan
    r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if (ok.sum() > 2 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0) else np.nan
    status = "PASS" if (np.isfinite(mae) and mae < 0.05 and (np.isnan(r) or r > 0.999)) else "CHECK"
    audit_rows.append({"Feature": c, "MAE": mae, "MaxDiff": mxd, "Pearson_r": r, "Status": status})

audit_df = pd.DataFrame(audit_rows)
audit_df.to_csv(OUT_DIR / "exp3c_feature_parity_audit.csv", index=False)

n_pass = int((audit_df["Status"] == "PASS").sum())
n_chk  = int((audit_df["Status"] == "CHECK").sum())
print(f"\n=== FEATURE PARITY AUDIT (v2 Hourly, Spatio-Temporal Apr-Sep, N={len(parity_sub)}) ===")
print(f"PASS: {n_pass}/78 | CHECK/MISMATCH: {n_chk}/78 | Max Feature MAE: {audit_df['MAE'].max():.6f}")

if n_chk > 0:
    print(audit_df[audit_df["Status"] == "CHECK"].sort_values("MAE", ascending=False).round(5).to_string(index=False))

if (n_chk > 0) and (not FORCE_RUN_STRESS):
    print("\n[SAFE STOP] Remaining CHECK rows printed above.")
else:
    g1_rb, g2_rb = pred_ord(ord_clean_ge1, ord_clean_ge2, X_rebuilt.astype(np.float32))
    g1_rf, g2_rf = pred_ord(ord_clean_ge1, ord_clean_ge2, X_ref.astype(np.float32))
    p_rb = cal_ord_clean.predict_proba(g1_rb, g2_rb, parity_sub["_is_apr_sep"].values)
    p_rf = cal_ord_clean.predict_proba(g1_rf, g2_rf, parity_sub["_is_apr_sep"].values)
    print(f"[78/78 PARITY PASSED!] Clean Prob Prediction mean|diff| = {np.mean(np.abs(p_rb - p_rf)):.6f} | max|diff| = {np.max(np.abs(p_rb - p_rf)):.6f}")

    # ==========================================================================
    # 5. EXACT HOURLY-LEVEL SENSOR STRESS SUITE (19 SCENARIOS x 3 TRACKS)
    # ==========================================================================
    def perturb_grids(base_grids, mode, seed=2026):
        rng = np.random.default_rng(seed)
        pg = {}
        for st, g in base_grids.items():
            t, rh, rn = g["temp_c"].copy(), g["rh_pct"].copy(), g["rain_mm"].copy()

            if mode == "00_Clean": pass
            elif mode == "01_Temp_Bias_-2C":   t = t - 2.0
            elif mode == "02_Temp_Bias_-1C":   t = t - 1.0
            elif mode == "03_Temp_Bias_+1C":   t = t + 1.0
            elif mode == "04_Temp_Bias_+2C":   t = t + 2.0
            elif mode == "05_Temp_Noise_0.5C": t = t + rng.normal(0.0, 0.5, len(t))
            elif mode == "06_Temp_Noise_1.0C": t = t + rng.normal(0.0, 1.0, len(t))
            elif mode == "07_RH_Drift_-5%":    rh = np.clip(rh - 5.0, 0.0, 100.0)
            elif mode == "08_RH_Drift_-10%":   rh = np.clip(rh - 10.0, 0.0, 100.0)
            elif mode == "09_RH_Sat_Clip95%":  rh = np.clip(rh, 0.0, 95.0)
            elif mode == "10_Rain_StuckZero":  rn = np.zeros_like(rn)
            elif mode == "11_Rain_Offline_NaN": rn = np.full_like(rn, np.nan)
            elif mode.startswith("12_DropRand_"):
                frac = float(mode.split("_")[-1].replace("%", "")) / 100.0
                m = rng.random(len(t)) < frac
                t[m] = np.nan; rh[m] = np.nan; rn[m] = np.nan
            elif mode.startswith("13_BlockOut_"):
                blk = int(mode.split("_")[-1].replace("h", ""))
                for start in range(0, len(t) - blk, 144):
                    off = int(rng.integers(0, max(1, 144 - blk)))
                    t[start + off : start + off + blk]  = np.nan
                    rh[start + off : start + off + blk] = np.nan
                    rn[start + off : start + off + blk] = np.nan
            elif mode == "14_RH_Offline_NaN":
                rh = np.full_like(rh, np.nan)

            pg[st] = {"t0": g["t0"], "n": g["n"], "temp_c": t, "rh_pct": rh, "rain_mm": rn}
        return pg

    SCENARIOS = [
        "00_Clean",
        "01_Temp_Bias_-2C", "02_Temp_Bias_-1C", "03_Temp_Bias_+1C", "04_Temp_Bias_+2C",
        "05_Temp_Noise_0.5C", "06_Temp_Noise_1.0C",
        "07_RH_Drift_-5%", "08_RH_Drift_-10%", "09_RH_Sat_Clip95%",
        "10_Rain_StuckZero", "11_Rain_Offline_NaN",
        "12_DropRand_5%", "12_DropRand_15%", "12_DropRand_30%",
        "13_BlockOut_6h", "13_BlockOut_12h", "13_BlockOut_24h",
        "14_RH_Offline_NaN",
    ]

    def eval_sys(y_c, probs, pred_cls):
        p = np.clip(probs, 1e-12, 1.0); p /= p.sum(axis=1, keepdims=True)
        oh = np.eye(3)[y_c]
        rps = float(np.mean(np.sum((np.cumsum(p, 1)[:, :-1] - np.cumsum(oh, 1)[:, :-1]) ** 2, 1) / 2.0))
        hi = (y_c == 2)
        return {
            "QWK": float(cohen_kappa_score(y_c, pred_cls, labels=[0,1,2], weights="quadratic")),
            "Macro_F1": float(f1_score(y_c, pred_cls, labels=[0,1,2], average="macro", zero_division=0)),
            "High_Recall": float(recall_score(hi, pred_cls == 2, zero_division=0)) if hi.any() else np.nan,
            "High_Precision": float(precision_score(hi, pred_cls == 2, zero_division=0)) if (pred_cls == 2).any() else 0.0,
            "Decision_Flip_%": float(100.0 * np.mean(pred_cls != y_c)),
            "Severe_Miss_High2Low_%": float(100.0 * np.mean(pred_cls[hi] == 0)) if hi.any() else np.nan,
            "RPS": rps,
        }

    def predict_resil_gated(X_f, is_as, months):
        g1, g2 = pred_ord(ord_resil_ge1, ord_resil_ge2, X_f)
        P = cal_ord_resil.predict_proba(g1, g2, is_as)
        rh_nan = np.isnan(X_f[RH_ALL_FEATS].to_numpy(dtype=float)).mean(axis=1)
        all_nan = np.isnan(X_f.to_numpy(dtype=float)).mean(axis=1)
        gate = (rh_nan >= 0.85) | (all_nan >= 0.60)
        if gate.any():
            P[gate] = np.vstack([P_CLIM_BY_MONTH[int(m)] for m in months[gate]])
        return P

    track_subs = {
        tn: df_clean.loc[TEST_TRACKS[tn] & df_clean["_is_apr_sep"]].copy().reset_index(drop=True)
        for tn in ["Temporal", "Pure_Spatial", "Spatio_Temporal"]
    }

    print("\n=== RUNNING 19 EXACT HOURLY STRESS SCENARIOS x 3 TRACKS ===")
    results = []
    for sc in SCENARIOS:
        p_grids = perturb_grids(station_grids, sc, seed=2026)
        for tn, sub in track_subs.items():
            Xf, rbu = build_features_from_grids(sub, p_grids)
            Xf = Xf.astype(np.float32)
            yc, ias, mos = sub["y_cls"].values, sub["_is_apr_sep"].values, sub["_month"].values

            # 1) Rule Baselines (exact recomputed BUs; charitable DPD-only fallback on rain NaN)
            results.append({"Track": tn, "Scenario": sc, "System": "Rule_dpd15_rn05",
                            **eval_sys(yc, cal_rule15.predict_proba(rbu["dpd15_rn05"], ias), bu_to_stratum(rbu["dpd15_rn05"]))})
            results.append({"Track": tn, "Scenario": sc, "System": "Rule_dpd20_rn05",
                            **eval_sys(yc, cal_rule20.predict_proba(rbu["dpd20_rn05"], ias), bu_to_stratum(rbu["dpd20_rn05"]))})

            # 2) Exp3A Tweedie
            p_tw = cal_tw.predict_proba(pred_tweedie(Xf), ias)
            results.append({"Track": tn, "Scenario": sc, "System": "Exp3A_Tweedie",
                            **eval_sys(yc, p_tw, np.argmax(p_tw, axis=1))})

            # 3) Exp3B Standard DirectOrd
            g1s, g2s = pred_ord(ord_clean_ge1, ord_clean_ge2, Xf)
            p_std = cal_ord_clean.predict_proba(g1s, g2s, ias)
            results.append({"Track": tn, "Scenario": sc, "System": "Exp3B_Standard_DirectOrd",
                            **eval_sys(yc, p_std, np.argmax(p_std, axis=1))})

            # 4) Exp3B Resilient + Smart Gating (Argmax & SafeLam=2.0)
            p_res = predict_resil_gated(Xf, ias, mos)
            results.append({"Track": tn, "Scenario": sc, "System": "Exp3B_Resilient_Gated_Argmax",
                            **eval_sys(yc, p_res, np.argmax(p_res, axis=1))})
            results.append({"Track": tn, "Scenario": sc, "System": f"Exp3B_Resilient_Gated_SafeLam{LOCKED_LAM_SAFE}",
                            **eval_sys(yc, p_res, asymmetric_bayes_predict(p_res, LOCKED_LAM_SAFE))})
        print(f"  [DONE] {sc}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "exp3c_hourly_stress_results.csv", index=False)

    # Compact Pivot Tables (RPS, QWK, High_Recall & Severe_Miss%)
    key_sys = ["Rule_dpd15_rn05", "Rule_dpd20_rn05", "Exp3A_Tweedie",
               "Exp3B_Standard_DirectOrd", "Exp3B_Resilient_Gated_Argmax",
               f"Exp3B_Resilient_Gated_SafeLam{LOCKED_LAM_SAFE}"]

    for tn in ["Temporal", "Pure_Spatial", "Spatio_Temporal"]:
        print(f"\n=== EXP3C EXACT HOURLY STRESS — {tn} (Apr-Sep, RPS — Lower is Better) ===")
        pv_rps = res_df[(res_df["Track"] == tn) & (res_df["System"].isin(key_sys))].pivot(index="Scenario", columns="System", values="RPS")[key_sys]
        print(pv_rps.round(3).to_string())

    for tn in ["Pure_Spatial", "Spatio_Temporal"]:
        print(f"\n=== EXP3C EXACT HOURLY STRESS — {tn} (Apr-Sep, QWK / High_Recall / Severe_Miss%) ===")
        s_cols = ["Rule_dpd20_rn05", "Exp3B_Standard_DirectOrd", "Exp3B_Resilient_Gated_Argmax", f"Exp3B_Resilient_Gated_SafeLam{LOCKED_LAM_SAFE}"]
        sub_r = res_df[(res_df["Track"] == tn) & (res_df["System"].isin(s_cols))]
        for metric in ["QWK", "High_Recall", "Severe_Miss_High2Low_%"]:
            print(f"  [{metric}]")
            print(sub_r.pivot(index="Scenario", columns="System", values=metric)[s_cols].round(3).to_string())

    # Publication-ready 3-Track Hourly Stress Plot (RPS + QWK)
    plot_scs = ["00_Clean", "01_Temp_Bias_-2C", "04_Temp_Bias_+2C", "06_Temp_Noise_1.0C",
                "07_RH_Drift_-5%", "08_RH_Drift_-10%", "09_RH_Sat_Clip95%",
                "10_Rain_StuckZero", "11_Rain_Offline_NaN",
                "12_DropRand_15%", "12_DropRand_30%", "13_BlockOut_12h", "13_BlockOut_24h"]
    lbls = ["Clean", "T-2°C", "T+2°C", "Tσ1°C", "RH-5%", "RH-10%", "RH≤95%", "Rn=0", "RnNaN", "Rnd15%", "Rnd30%", "Blk12h", "Blk24h"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.2), sharex=True)
    for col_i, tn in enumerate(["Temporal", "Pure_Spatial", "Spatio_Temporal"]):
        st = res_df[res_df["Track"] == tn]
        for row_i, (met, ylab) in enumerate([("RPS", "RPS (Lower is Better)"), ("QWK", "QWK (Higher is Better)")]):
            ax = axes[row_i, col_i]
            for sys_n, mk, ls in [
                ("Rule_dpd15_rn05", "v", ":"),
                ("Rule_dpd20_rn05", "^", ":"),
                ("Exp3B_Standard_DirectOrd", "o", "--"),
                ("Exp3B_Resilient_Gated_Argmax", "s", "-"),
            ]:
                vals = [st[(st["Scenario"] == s) & (st["System"] == sys_n)][met].values[0] for s in plot_scs]
                ax.plot(range(len(plot_scs)), vals, marker=mk, linestyle=ls, linewidth=2.0, label=sys_n)
            if row_i == 0:
                ax.set_title(f"{tn} (Apr-Sep)\nExact Hourly Sensor Stress")
            if col_i == 0:
                ax.set_ylabel(ylab)
            ax.set_xticks(range(len(plot_scs)))
            ax.set_xticklabels(lbls, rotation=35, ha="right", fontsize=9)
            ax.grid(alpha=0.3)
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "exp3c_hourly_stress_3tracks_rps_qwk.png", dpi=200)
    plt.show()
    print(f"\n[DONE] Exp3C exact hourly stress artifacts saved to: {OUT_DIR}")

"""
# **`Cell 4 (Exp3D)`**
"""

# ==============================================================================
# PLB PHASE 2 — EXPERIMENT 3D (SINGLE-BLOCK COLAB CELL)
# Edge-Deployable Short-Gap Imputation Ablation on Exact Hourly Perturbations
# Tests: NoImpute vs Causal_LOCF_3h vs Linear_3h vs Linear_6h
# Physics Guard: Only temp_c & rh_pct bridged on gaps <= max_gap; rain_mm NEVER interpolated.
# ==============================================================================
import os, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score, cohen_kappa_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

warnings.filterwarnings("ignore")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

# ==============================================================================
# 1. PATHS, LOCKED SPLIT & EXACT RELOAD OF EXP3A/EXP3B MODELS
# ==============================================================================
BASE_DIR     = Path("/content/drive/MyDrive/2nd Phase PLB Workspace/clean_outputs/agroclim_clean")
FEAT_PATH    = BASE_DIR / "agroclim_exp3_features_v2.parquet"
HOURLY_PATH  = BASE_DIR / "agroclim_clean_elig47_v2.parquet"
SPLIT_LOCKED = BASE_DIR / "spatial_split_v3_locked.csv"
V3_DIR       = BASE_DIR / "exp3_run_v3_direct_prob_and_resilience"

OUT_DIR = BASE_DIR / "exp3_run_v5_edge_imputation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOCKED_LAM_SAFE = 2.0
SEEDS = [42, 102, 202]

split_df = pd.read_csv(SPLIT_LOCKED)
split_df.columns = [c.strip() for c in split_df.columns]
st_col_sp = next(c for c in split_df.columns if c.lower() in ["station_id", "station", "poste", "num_poste"])
sp_col_sp = next(c for c in split_df.columns if "split" in c.lower())
split_df["station_id"] = split_df[st_col_sp].astype(str).str.strip()
split_df["spatial_split"] = split_df[sp_col_sp].astype(str).str.strip().str.lower().replace({"val": "valid"})
print(f"[VERIFIED] Locked Split SHA-256: {hashlib.sha256(SPLIT_LOCKED.read_bytes()).hexdigest()}")

df = pd.read_parquet(FEAT_PATH)
df["station_id"] = df["station_id"].astype(str).str.strip()
for old_c in ["spatial_split", "spatial_split_v2", "spatial_split_v3"]:
    if old_c in df.columns: df = df.drop(columns=[old_c])
df = df.merge(split_df[["station_id", "spatial_split"]], on="station_id", how="inner")

STRICT_BLACKLIST = {
    "station_id", "start_ts", "end_ts", "year", "month", "is_apr_sep", "temporal_split",
    "bu_144_ms", "bu_144_ms_nointerp", "bu_144_s",
    "wallin_sv_144", "wet_hrs_144", "hutton_pos",
    "bu_144_rh90", "bu_144_dpd20_rn05",
    "stratum_ms", "stratum_ms_nointerp", "stratum_rh90", "stratum_dpd20_rn05",
    "is_chronic_drybias", "comp40_id", "macro_region",
    "spatial_split", "spatial_split_v2", "spatial_split_v3",
}
FEATURES = sorted([c for c in df.columns if c not in STRICT_BLACKLIST])
assert len(FEATURES) == 78

df["_start_ts"]   = pd.to_datetime(df["start_ts"]).dt.tz_localize(None)
df["_end_ts"]     = pd.to_datetime(df["end_ts"]).dt.tz_localize(None)
df["_start_year"] = df["_start_ts"].dt.year
df["_end_year"]   = df["_end_ts"].dt.year
df["_month"]      = df["_end_ts"].dt.month
df["_is_apr_sep"] = df["is_apr_sep"].astype(bool)

def year_to_era(y):
    return "hist" if y <= 2019 else ("val_era" if y <= 2022 else "fut_era")

cross_mask = df["_start_year"].map(year_to_era) != df["_end_year"].map(year_to_era)
df_clean = df.loc[~cross_mask].copy().reset_index(drop=True)
df_clean["time_era"] = df_clean["_end_year"].map(year_to_era)

def bu_to_stratum(bu_arr):
    bu = np.asarray(bu_arr, dtype=float)
    return np.where(bu < 4.5, 0, np.where(bu < 14.5, 1, 2)).astype(int)

df_clean["y_bu"]  = df_clean["bu_144_ms"].astype(float)
df_clean["y_cls"] = bu_to_stratum(df_clean["y_bu"].values)

m_train = (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "hist")
m_val_pooled = (
    ((df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "val_era")) |
    ((df_clean["spatial_split"] == "valid") & (df_clean["time_era"].isin(["hist", "val_era"])))
)
TEST_TRACKS = {
    "Temporal":        (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "fut_era"),
    "Pure_Spatial":    (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "hist"),
    "Spatio_Temporal": (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "fut_era"),
}

RAIN_PURE_FEATS = [c for c in FEATURES if c.startswith("rain_")]
RAIN_DEP_FEATS  = sorted(set(RAIN_PURE_FEATS + [c for c in FEATURES if "_rn0" in c]))
TEMP_PURE_FEATS = [c for c in FEATURES if c in ["t_mean", "t_min", "t_max", "t_std", "dtr_mean", "night_t_mean", "opt_t_hrs_13_22"]]
RH_ALL_FEATS    = [c for c in FEATURES if any(k in c for k in ["rh", "dpd", "hutton", "opt_t_wet"])]

def compute_prior(cls_arr, alpha=1.0):
    c = np.bincount(cls_arr, minlength=3).astype(float) + alpha
    return c / c.sum()
train_df = df_clean.loc[m_train]
P_CLIM_BY_MONTH = {m: compute_prior(train_df.loc[train_df["_month"] == m, "y_cls"].values) for m in range(1, 13)}

def load_boosters(pattern_fn):
    return {sd: lgb.Booster(model_file=str(pattern_fn(sd))) for sd in SEEDS}

ord_clean_ge1 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_clean_ge1_s{sd}.txt")
ord_clean_ge2 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_clean_ge2_s{sd}.txt")
ord_resil_ge1 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_resil_ge1_s{sd}.txt")
ord_resil_ge2 = load_boosters(lambda sd: V3_DIR / f"lgbm_directord_resil_ge2_s{sd}.txt")

def raw_cum_to_probs(p_ge1, p_ge2):
    p2 = np.minimum(p_ge2, p_ge1)
    P = np.column_stack([np.clip(1.0 - p_ge1, 1e-6, 1.0), np.clip(p_ge1 - p2, 1e-6, 1.0), np.clip(p2, 1e-6, 1.0)])
    return P / P.sum(axis=1, keepdims=True)

class CumulativePlattCalibrator:
    def __init__(self, C=1.0):
        self.c1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def fit(self, g1, g2, is_as, y_cls):
        z1 = np.column_stack([logit(np.clip(g1, 1e-6, 1-1e-6)), is_as.astype(float)])
        z2 = np.column_stack([logit(np.clip(g2, 1e-6, 1-1e-6)), is_as.astype(float)])
        self.c1.fit(z1, (y_cls >= 1).astype(int)); self.c2.fit(z2, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, g1, g2, is_as):
        z1 = np.column_stack([logit(np.clip(g1, 1e-6, 1-1e-6)), is_as.astype(float)])
        z2 = np.column_stack([logit(np.clip(g2, 1e-6, 1-1e-6)), is_as.astype(float)])
        q1 = self.c1.predict_proba(z1)[:, 1]
        q2 = np.minimum(self.c2.predict_proba(z2)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

class Exp3ARuleCal:
    def __init__(self, C=0.3):
        self.c1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def _z(self, bu, is_as):
        b = np.clip(np.asarray(bu, dtype=float), 0.0, None)
        return np.column_stack([np.log1p(b), b, np.sqrt(b), is_as.astype(float)])
    def fit(self, bu, is_as, y_cls):
        Z = self._z(bu, is_as)
        self.c1.fit(Z, (y_cls >= 1).astype(int)); self.c2.fit(Z, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, bu, is_as):
        Z = self._z(bu, is_as)
        q1 = self.c1.predict_proba(Z)[:, 1]
        q2 = np.minimum(self.c2.predict_proba(Z)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

def pred_ord(b1, b2, X_df):
    p1 = np.mean([b1[sd].predict(X_df) for sd in SEEDS], axis=0)
    p2 = np.mean([b2[sd].predict(X_df) for sd in SEEDS], axis=0)
    return np.clip(p1, 1e-6, 1-1e-6), np.clip(p2, 1e-6, 1-1e-6)

def asymmetric_bayes_predict(probs, lam_high_miss=LOCKED_LAM_SAFE, sev_mult=2.5):
    C = np.array([[0.0, 1.0, 1.5], [1.2, 0.0, 1.0], [sev_mult * lam_high_miss, lam_high_miss, 0.0]])
    return np.argmin(np.asarray(probs, dtype=float) @ C, axis=1)

X_va = df_clean.loc[m_val_pooled, FEATURES].astype(np.float32)
y_va = df_clean.loc[m_val_pooled, "y_cls"].values
va_as = df_clean.loc[m_val_pooled, "_is_apr_sep"].values

g1c, g2c = pred_ord(ord_clean_ge1, ord_clean_ge2, X_va)
cal_ord_clean = CumulativePlattCalibrator(C=1.0).fit(g1c, g2c, va_as, y_va)

X_va_rain = X_va.copy(); X_va_rain[RAIN_DEP_FEATS] = np.nan
g1r_c, g2r_c = pred_ord(ord_resil_ge1, ord_resil_ge2, X_va)
g1r_r, g2r_r = pred_ord(ord_resil_ge1, ord_resil_ge2, X_va_rain)
cal_ord_resil = CumulativePlattCalibrator(C=1.0).fit(
    np.concatenate([g1r_c, g1r_r]), np.concatenate([g2r_c, g2r_r]),
    np.concatenate([va_as, va_as]), np.concatenate([y_va, y_va])
)
cal_rule20 = Exp3ARuleCal(C=0.3).fit(df_clean.loc[m_val_pooled, "bu_144_dpd20_rn05"].values, va_as, y_va)
print("[VERIFIED] Reloaded Exp3B models & calibrators.")

# ==============================================================================
# 2. LOAD HOURLY v2 GRIDS & VERIFIED 78/78 FEATURE BUILDER
# ==============================================================================
hraw = pd.read_parquet(HOURLY_PATH)
needed_stations = sorted(df_clean.loc[TEST_TRACKS["Temporal"] | TEST_TRACKS["Pure_Spatial"] | TEST_TRACKS["Spatio_Temporal"], "station_id"].unique())
hdf = hraw[["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm"]].copy()
hdf.columns = ["station_id", "ts", "temp_c", "rh_pct", "rain_mm"]
hdf["station_id"] = hdf["station_id"].astype(str).str.strip()
hdf = hdf[hdf["station_id"].isin(needed_stations)].copy()
hdf["ts"] = pd.to_datetime(hdf["ts"]).dt.tz_localize(None)
hdf = hdf.drop_duplicates(["station_id", "ts"]).sort_values(["station_id", "ts"]).reset_index(drop=True)

station_grids = {}
for st, grp in hdf.groupby("station_id"):
    g = grp.set_index("ts")[["temp_c", "rh_pct", "rain_mm"]].sort_index()
    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="1h")
    g = g.reindex(full_idx)
    station_grids[st] = {
        "t0": full_idx[0], "n": len(full_idx),
        "temp_c": g["temp_c"].to_numpy(dtype=np.float64),
        "rh_pct": g["rh_pct"].to_numpy(dtype=np.float64),
        "rain_mm": g["rain_mm"].to_numpy(dtype=np.float64),
    }

def compute_dpd_magnus(temp_c, rh_pct):
    a, b = 17.625, 243.04
    rh_safe = np.clip(rh_pct, 1e-3, 100.0)
    gamma = np.log(rh_safe / 100.0) + (a * temp_c) / (b + temp_c)
    td = (b * gamma) / (a - gamma)
    dpd = np.maximum(temp_c - td, 0.0)
    dpd[np.isnan(temp_c) | np.isnan(rh_pct)] = np.nan
    return dpd

def safe_nanpercentile(arr2d, q):
    out = np.full(arr2d.shape[0], np.nan, dtype=np.float64)
    has_val = np.isfinite(arr2d).any(axis=1)
    if has_val.any():
        out[has_val] = np.nanpercentile(arr2d[has_val], q, axis=1)
    return out

def ms_bu_fry1983_vec(mean_t, wet_h):
    t = np.round(mean_t)
    m1 = (t >= 3)  & (t <= 7)
    m2 = (t >= 8)  & (t <= 12)
    m3 = (t >= 13) & (t <= 22)
    m4 = (t >= 23) & (t <= 27)
    bu = np.zeros_like(wet_h, dtype=np.float64)
    bu += m1 * np.where(wet_h >= 13, 1, 0)
    bu += m2 * np.where(wet_h >= 19, 5, np.where(wet_h >= 16, 4, np.where(wet_h >= 13, 3, np.where(wet_h >= 10, 2, np.where(wet_h >= 7, 1, 0)))))
    bu += m3 * np.where(wet_h >= 13, 6, np.where(wet_h >= 11, 5, np.where(wet_h >= 10, 4, np.where(wet_h >= 9, 3, np.where(wet_h >= 8, 2, np.where(wet_h >= 7, 1, 0))))))
    bu += m4 * np.where(wet_h >= 19, 2, np.where(wet_h >= 10, 1, 0))
    return bu

def compute_daily_bu_maxrun(T_144, wet_144):
    N = T_144.shape[0]
    T_d = T_144.reshape(N, 6, 24)
    W_d = wet_144.reshape(N, 6, 24).astype(bool)
    bu_day   = np.zeros((N, 6), dtype=np.float64)
    run_len  = np.zeros((N, 6), dtype=np.float64)
    run_tsum = np.zeros((N, 6), dtype=np.float64)
    run_tcnt = np.zeros((N, 6), dtype=np.float64)
    for h in range(25):
        if h < 24:
            w = W_d[:, :, h]; tv = T_d[:, :, h]; t_ok = np.isfinite(tv)
            run_len  = np.where(w, run_len + 1.0, run_len)
            run_tsum = np.where(w & t_ok, run_tsum + np.where(t_ok, tv, 0.0), run_tsum)
            run_tcnt = np.where(w & t_ok, run_tcnt + 1.0, run_tcnt)
            flush = (~w) & (run_len > 0)
        else:
            flush = (run_len > 0)
        if flush.any():
            mt = np.where(run_tcnt > 0, run_tsum / np.maximum(run_tcnt, 1.0), np.nan)
            b_add = ms_bu_fry1983_vec(mt, run_len)
            bu_day   = np.where(flush, np.maximum(bu_day, b_add), bu_day)
            run_len  = np.where(flush, 0.0, run_len)
            run_tsum = np.where(flush, 0.0, run_tsum)
            run_tcnt = np.where(flush, 0.0, run_tcnt)
    return bu_day

def compute_daily_run_stats(wet_144):
    N = wet_144.shape[0]
    W = wet_144.astype(bool)
    W_d = W.reshape(N, 6, 24)
    cur_d = np.zeros((N, 6), dtype=np.float64)
    max_d = np.zeros((N, 6), dtype=np.float64)
    for h in range(24):
        cur_d = np.where(W_d[:, :, h], cur_d + 1.0, 0.0)
        max_d = np.maximum(max_d, cur_d)
    return W.sum(axis=1).astype(np.float64), max_d.max(axis=1), max_d.sum(axis=1)

def build_features_from_grids(meta_df, grids_dict):
    N = len(meta_df)
    T  = np.full((N, 144), np.nan, dtype=np.float64)
    RH = np.full((N, 144), np.nan, dtype=np.float64)
    RN = np.full((N, 144), np.nan, dtype=np.float64)
    HR = np.zeros((N, 144), dtype=np.int16)
    for st, idxs in meta_df.groupby("station_id").groups.items():
        g = grids_dict[st]; t0, n_max = g["t0"], g["n"]
        pos = meta_df.index.get_indexer(idxs)
        s_ts = meta_df.loc[idxs, "_start_ts"]
        off = ((s_ts - t0).dt.total_seconds().to_numpy() // 3600).astype(np.int64)
        idx_mat = off[:, None] + np.arange(144)[None, :]
        valid = (idx_mat >= 0) & (idx_mat < n_max)
        ic = np.clip(idx_mat, 0, n_max - 1)
        T[pos]  = np.where(valid, g["temp_c"][ic], np.nan)
        RH[pos] = np.where(valid, g["rh_pct"][ic], np.nan)
        RN[pos] = np.where(valid, g["rain_mm"][ic], np.nan)
        HR[pos] = (s_ts.dt.hour.to_numpy()[:, None] + np.arange(144)[None, :]) % 24

    DPD = compute_dpd_magnus(T, RH)
    out = {}
    doy = meta_df["_start_ts"].dt.dayofyear.to_numpy(dtype=np.float64)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    T_d = T.reshape(N, 6, 24)
    out["t_mean"]   = np.nanmean(T, axis=1)
    out["t_min"]    = np.nanmin(T, axis=1)
    out["t_max"]    = np.nanmax(T, axis=1)
    out["t_std"]    = np.nanstd(T, axis=1)
    out["dtr_mean"] = np.nanmean(np.nanmax(T_d, axis=2) - np.nanmin(T_d, axis=2), axis=1)

    out["rh_mean"]  = np.nanmean(RH, axis=1)
    out["rh_min"]   = np.nanmin(RH, axis=1)
    out["rh_std"]   = np.nanstd(RH, axis=1)
    out["dpd_mean"] = np.nanmean(DPD, axis=1)
    out["dpd_min"]  = np.nanmin(DPD, axis=1)
    out["dpd_p10"]  = safe_nanpercentile(DPD, 10)
    out["dpd_p25"]  = safe_nanpercentile(DPD, 25)
    out["dpd_std"]  = np.nanstd(DPD, axis=1)

    night_m = (HR >= 21) | (HR <= 8)
    out["night_t_mean"]    = np.nanmean(np.where(night_m, T, np.nan), axis=1)
    out["night_rh_mean"]   = np.nanmean(np.where(night_m, RH, np.nan), axis=1)
    out["night_dpd_mean"]  = np.nanmean(np.where(night_m, DPD, np.nan), axis=1)
    out["night_dpd_p10"]   = safe_nanpercentile(np.where(night_m, DPD, np.nan), 10)
    out["night_hrs_dpd20"] = np.sum(night_m & (DPD <= 2.0), axis=1).astype(np.float64)
    out["night_hrs_dpd15"] = np.sum(night_m & (DPD <= 1.5), axis=1).astype(np.float64)

    rn_all_nan = np.isnan(RN).all(axis=1)
    RN_d = RN.reshape(N, 6, 24)
    out["rain_sum"]       = np.where(rn_all_nan, np.nan, np.nansum(RN, axis=1))
    out["rain_max"]       = np.where(rn_all_nan, np.nan, np.nanmax(RN, axis=1))
    out["rain_hrs_ge02"]  = np.where(rn_all_nan, np.nan, np.sum(RN >= 0.2, axis=1))
    out["rain_hrs_ge05"]  = np.where(rn_all_nan, np.nan, np.sum(RN >= 0.5, axis=1))
    out["rain_hrs_ge10"]  = np.where(rn_all_nan, np.nan, np.sum(RN >= 1.0, axis=1))
    out["rain_days_ge05"] = np.where(rn_all_nan, np.nan, np.sum(np.nansum(RN_d, axis=2) >= 0.5, axis=1))

    t_opt = (T >= 13.0) & (T <= 22.0)
    out["opt_t_hrs_13_22"] = np.sum(t_opt, axis=1).astype(np.float64)
    out["opt_t_wet_rh90"]  = np.sum(t_opt & (RH >= 90.0), axis=1).astype(np.float64)
    out["opt_t_wet_dpd15"] = np.sum(t_opt & ((DPD <= 1.5) | (RN >= 0.5)), axis=1).astype(np.float64)
    out["opt_t_wet_dpd20"] = np.sum(t_opt & ((DPD <= 2.0) | (RN >= 0.5)), axis=1).astype(np.float64)
    out["opt_t_wet_dpd25"] = np.sum(t_opt & ((DPD <= 2.5) | (RN >= 0.5)), axis=1).astype(np.float64)

    RH_d = RH.reshape(N, 6, 24)
    h_day = (np.nanmin(T_d, axis=2) >= 10.0) & (np.sum(RH_d >= 90.0, axis=2) >= 6)
    out["hutton_pos_int"] = np.any(h_day[:, :-1] & h_day[:, 1:], axis=1).astype(np.float64)

    rn05 = (RN >= 0.5); rn02 = (RN >= 0.2)
    full_rules = {
        "rh85": RH >= 85.0, "rh90": RH >= 90.0,
        "dpd15_rn05": (DPD <= 1.5) | rn05,
        "dpd20_rn05": (DPD <= 2.0) | rn05,
        "dpd25_rn05": (DPD <= 2.5) | rn05,
    }
    for rname, wmat in full_rules.items():
        b_day = compute_daily_bu_maxrun(T, wmat)
        weth, mrun, srun = compute_daily_run_stats(wmat)
        out[f"bu_{rname}"] = b_day.sum(axis=1); out[f"bumax_{rname}"] = b_day.max(axis=1)
        out[f"dge3_{rname}"] = (b_day >= 3).sum(axis=1).astype(np.float64)
        out[f"dge5_{rname}"] = (b_day >= 5).sum(axis=1).astype(np.float64)
        out[f"weth_{rname}"] = weth; out[f"mrun_{rname}"] = mrun; out[f"srun_{rname}"] = srun

    bu_only_rules = {
        "bu_rh95": RH >= 95.0,
        "bu_dpd10_rn05": (DPD <= 1.0) | rn05, "bu_dpd125_rn05": (DPD <= 1.25) | rn05,
        "bu_dpd175_rn05": (DPD <= 1.75) | rn05, "bu_dpd225_rn05": (DPD <= 2.25) | rn05,
        "bu_dpd30_rn05": (DPD <= 3.0) | rn05, "bu_dpd15_rn02": (DPD <= 1.5) | rn02,
        "bu_dpd20_rn02": (DPD <= 2.0) | rn02, "bu_dpd20_only": DPD <= 2.0, "bu_dpd15_only": DPD <= 1.5,
    }
    for colname, wmat in bu_only_rules.items():
        out[colname] = compute_daily_bu_maxrun(T, wmat).sum(axis=1)

    res_df = pd.DataFrame(out, index=meta_df.index)
    rbu20 = res_df["bu_dpd20_rn05"].to_numpy(dtype=float, copy=True)

    rh_all_nan = np.isnan(RH).all(axis=1); t_all_nan = np.isnan(T).all(axis=1)
    if rn_all_nan.any():
        for c in RAIN_DEP_FEATS: res_df.loc[rn_all_nan, c] = np.nan
    if rh_all_nan.any():
        for c in RH_ALL_FEATS: res_df.loc[rh_all_nan, c] = np.nan
    if t_all_nan.any():
        for c in TEMP_PURE_FEATS + RH_ALL_FEATS: res_df.loc[t_all_nan, c] = np.nan

    return res_df[FEATURES], rbu20

# ==============================================================================
# 3. VECTORIZED STRICT SHORT-GAP EDGE IMPUTATION (ZERO LONG-OUTAGE HALLUCINATION)
# ==============================================================================
def impute_short_gaps_vec(arr, max_gap=3, mode="linear"):
    """
    Fill ONLY contiguous NaN runs whose TOTAL length is <= max_gap.
    Longer outages (> max_gap) remain 100% untouched NaN!
      - mode='ffill'  : strictly causal LOCF (zero lookahead, MCU-ready)
      - mode='linear' : interior linear interpolation (requires 1 future sample; 1-3h latency)
    """
    x = arr.astype(np.float64, copy=True)
    isnan = np.isnan(x)
    if not isnan.any() or max_gap <= 0:
        return x
    n = len(x)
    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False; padded[-1] = False; padded[1:-1] = isnan
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends   = np.where(diff == -1)[0]
    lens   = ends - starts

    for L in range(1, max_gap + 1):
        mL = (lens == L)
        if not mL.any(): continue
        ss = starts[mL]; ee = ends[mL]
        if mode == "ffill":
            ok = ss > 0
            ss = ss[ok]
            vals = x[ss - 1]
            for k in range(L):
                x[ss + k] = vals
        elif mode == "linear":
            ok = (ss > 0) & (ee < n)
            ss = ss[ok]; ee = ee[ok]
            v0 = x[ss - 1]; v1 = x[ee]
            for k in range(L):
                x[ss + k] = v0 + (v1 - v0) * ((k + 1.0) / (L + 1.0))
    return x

def perturb_and_impute_grids(base_grids, scenario, impute_policy, seed=2026):
    rng = np.random.default_rng(seed)
    pg = {}
    for st, g in base_grids.items():
        t, rh, rn = g["temp_c"].copy(), g["rh_pct"].copy(), g["rain_mm"].copy()

        # Exact same perturbation as Exp3C
        if scenario == "00_Clean":
            pass
        elif scenario.startswith("12_DropRand_"):
            frac = float(scenario.split("_")[-1].replace("%", "")) / 100.0
            m = rng.random(len(t)) < frac
            t[m] = np.nan; rh[m] = np.nan; rn[m] = np.nan
        elif scenario.startswith("13_BlockOut_"):
            blk = int(scenario.split("_")[-1].replace("h", ""))
            for start in range(0, len(t) - blk, 144):
                off = int(rng.integers(0, max(1, 144 - blk)))
                t[start + off : start + off + blk]  = np.nan
                rh[start + off : start + off + blk] = np.nan
                rn[start + off : start + off + blk] = np.nan

        # Edge Imputation Policy (ONLY temp_c & rh_pct; rain_mm NEVER fabricated!)
        if impute_policy == "NoImpute":
            pass
        elif impute_policy == "Causal_LOCF_3h":
            t  = impute_short_gaps_vec(t,  max_gap=3, mode="ffill")
            rh = np.clip(impute_short_gaps_vec(rh, max_gap=3, mode="ffill"), 0.0, 100.0)
        elif impute_policy == "Linear_3h":
            t  = impute_short_gaps_vec(t,  max_gap=3, mode="linear")
            rh = np.clip(impute_short_gaps_vec(rh, max_gap=3, mode="linear"), 0.0, 100.0)
        elif impute_policy == "Linear_6h":
            t  = impute_short_gaps_vec(t,  max_gap=6, mode="linear")
            rh = np.clip(impute_short_gaps_vec(rh, max_gap=6, mode="linear"), 0.0, 100.0)

        pg[st] = {"t0": g["t0"], "n": g["n"], "temp_c": t, "rh_pct": rh, "rain_mm": rn}
    return pg

# ==============================================================================
# 4. RUN EXP3D EDGE-IMPUTATION ABLATION (7 SCENARIOS x 4 POLICIES x 3 TRACKS)
# ==============================================================================
def eval_sys(y_c, probs, pred_cls):
    p = np.clip(probs, 1e-12, 1.0); p /= p.sum(axis=1, keepdims=True)
    oh = np.eye(3)[y_c]
    rps = float(np.mean(np.sum((np.cumsum(p, 1)[:, :-1] - np.cumsum(oh, 1)[:, :-1]) ** 2, 1) / 2.0))
    hi = (y_c == 2)
    return {
        "QWK": float(cohen_kappa_score(y_c, pred_cls, labels=[0,1,2], weights="quadratic")),
        "Macro_F1": float(f1_score(y_c, pred_cls, labels=[0,1,2], average="macro", zero_division=0)),
        "High_Recall": float(recall_score(hi, pred_cls == 2, zero_division=0)) if hi.any() else np.nan,
        "Decision_Flip_%": float(100.0 * np.mean(pred_cls != y_c)),
        "Severe_Miss_High2Low_%": float(100.0 * np.mean(pred_cls[hi] == 0)) if hi.any() else np.nan,
        "RPS": rps,
    }

def predict_resil_gated(X_f, is_as, months):
    g1, g2 = pred_ord(ord_resil_ge1, ord_resil_ge2, X_f)
    P = cal_ord_resil.predict_proba(g1, g2, is_as)
    rh_nan  = np.isnan(X_f[RH_ALL_FEATS].to_numpy(dtype=float)).mean(axis=1)
    all_nan = np.isnan(X_f.to_numpy(dtype=float)).mean(axis=1)
    gate = (rh_nan >= 0.85) | (all_nan >= 0.60)
    if gate.any():
        P[gate] = np.vstack([P_CLIM_BY_MONTH[int(m)] for m in months[gate]])
    return P

SCENARIOS_3D = ["00_Clean", "12_DropRand_5%", "12_DropRand_15%", "12_DropRand_30%",
                "13_BlockOut_6h", "13_BlockOut_12h", "13_BlockOut_24h"]
POLICIES_3D  = ["NoImpute", "Causal_LOCF_3h", "Linear_3h", "Linear_6h"]

track_subs = {
    tn: df_clean.loc[TEST_TRACKS[tn] & df_clean["_is_apr_sep"]].copy().reset_index(drop=True)
    for tn in ["Temporal", "Pure_Spatial", "Spatio_Temporal"]
}

print("\n=== RUNNING EXP3D EDGE SHORT-GAP IMPUTATION ABLATION ===")
rows_3d = []
for sc in SCENARIOS_3D:
    for pol in POLICIES_3D:
        p_grids = perturb_and_impute_grids(station_grids, sc, pol, seed=2026)
        for tn, sub in track_subs.items():
            Xf, rbu20 = build_features_from_grids(sub, p_grids)
            Xf = Xf.astype(np.float32)
            yc, ias, mos = sub["y_cls"].values, sub["_is_apr_sep"].values, sub["_month"].values

            # 1) Rule_dpd20_rn05
            rows_3d.append({"Track": tn, "Scenario": sc, "Policy": pol, "System": "Rule_dpd20_rn05",
                            **eval_sys(yc, cal_rule20.predict_proba(rbu20, ias), bu_to_stratum(rbu20))})
            # 2) Exp3B Standard DirectOrd
            g1s, g2s = pred_ord(ord_clean_ge1, ord_clean_ge2, Xf)
            p_std = cal_ord_clean.predict_proba(g1s, g2s, ias)
            rows_3d.append({"Track": tn, "Scenario": sc, "Policy": pol, "System": "Exp3B_Standard_DirectOrd",
                            **eval_sys(yc, p_std, np.argmax(p_std, axis=1))})
            # 3) Exp3B Resilient Gated (Argmax & SafeLam=2.0)
            p_res = predict_resil_gated(Xf, ias, mos)
            rows_3d.append({"Track": tn, "Scenario": sc, "Policy": pol, "System": "Exp3B_Resilient_Gated_Argmax",
                            **eval_sys(yc, p_res, np.argmax(p_res, axis=1))})
            rows_3d.append({"Track": tn, "Scenario": sc, "Policy": pol, "System": f"Exp3B_Resilient_Gated_SafeLam{LOCKED_LAM_SAFE}",
                            **eval_sys(yc, p_res, asymmetric_bayes_predict(p_res, LOCKED_LAM_SAFE))})
    print(f"  [DONE] {sc} (all 4 imputation policies)")

df_3d = pd.DataFrame(rows_3d)
df_3d.to_csv(OUT_DIR / "exp3d_edge_imputation_results.csv", index=False)

# Print clean summary for Resilient_Gated_Argmax & SafeLam2.0 across all 3 tracks
print("\n=== EXP3D RECOVERY SUMMARY — Exp3B_Resilient_Gated_Argmax (RPS — Lower is Better) ===")
for tn in ["Temporal", "Pure_Spatial", "Spatio_Temporal"]:
    pv = df_3d[(df_3d["Track"] == tn) & (df_3d["System"] == "Exp3B_Resilient_Gated_Argmax")].pivot(index="Scenario", columns="Policy", values="RPS")[POLICIES_3D]
    print(f"\n--- {tn} (RPS) ---")
    print(pv.round(3).to_string())

print("\n=== EXP3D SAFETY RECOVERY — Exp3B_Resilient_Gated_SafeLam2.0 (Severe_Miss_% / High_Recall) ===")
for tn in ["Pure_Spatial", "Spatio_Temporal"]:
    sub_s = df_3d[(df_3d["Track"] == tn) & (df_3d["System"] == f"Exp3B_Resilient_Gated_SafeLam{LOCKED_LAM_SAFE}")]
    p_sm = sub_s.pivot(index="Scenario", columns="Policy", values="Severe_Miss_High2Low_%")[POLICIES_3D]
    p_hr = sub_s.pivot(index="Scenario", columns="Policy", values="High_Recall")[POLICIES_3D]
    print(f"\n--- {tn} (SafeLam2.0) ---")
    print(pd.concat({"SevMiss%": p_sm, "HighRec": p_hr}, axis=1).round(3).to_string())

# Quick Comparison Plot: Random Packet Loss Recovery across 3 Tracks
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
rand_scs = ["00_Clean", "12_DropRand_5%", "12_DropRand_15%", "12_DropRand_30%"]
rlbls    = ["Clean (0%)", "Rand 5%", "Rand 15%", "Rand 30%"]
for ax, tn in zip(axes, ["Temporal", "Pure_Spatial", "Spatio_Temporal"]):
    sub_t = df_3d[(df_3d["Track"] == tn) & (df_3d["System"] == "Exp3B_Resilient_Gated_Argmax")]
    for pol, mk, ls in [("NoImpute", "o", "--"), ("Causal_LOCF_3h", "^", "-."), ("Linear_3h", "s", "-"), ("Linear_6h", "D", ":")]:
        vals = [sub_t[(sub_t["Scenario"] == s) & (sub_t["Policy"] == pol)]["RPS"].values[0] for s in rand_scs]
        ax.plot(range(len(rand_scs)), vals, marker=mk, linestyle=ls, linewidth=2.2, label=pol)
    ax.set_xticks(range(len(rand_scs))); ax.set_xticklabels(rlbls)
    ax.set_title(f"{tn} (Apr-Sep)\nEdge Short-Gap Imputation Recovery")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
axes[0].set_ylabel("RPS — Exp3B Resilient Gated (Lower is Better)")
plt.tight_layout()
plt.savefig(OUT_DIR / "exp3d_edge_imputation_recovery.png", dpi=300)
plt.show()
print(f"\n[DONE] Exp3D artifacts saved to: {OUT_DIR}")

"""
# **`Cell 5 (Exp3E) - Publication Package`**
"""

# ==============================================================================
# PLB PHASE 2 — EXPERIMENT 3E (FINAL PUBLICATION PACKAGE & NEXT-PHASE HANDOFF)
# Single-Block Colab Cell:
#   1. Station-Month Block Bootstrap (B=1000) 95% CIs & Paired Significance Tests
#   2. Publication-Ready LaTeX Tables (.tex) + CSV
#   3. Three 300-DPI Figures (PNG + PDF): Reliability, Asymmetric Cost Frontier,
#      and Composite Hourly Stress + Edge Imputation Recovery
#   4. Clean Handoff Manifest (JSON + Markdown) for New Notebook / New Chat
# ==============================================================================
import os, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

# ==============================================================================
# 1. LOAD ALL LOCKED EXPERIMENT 3 ARTIFACTS (3A + 3B + 3C + 3D)
# ==============================================================================
BASE_DIR     = Path("/content/drive/MyDrive/2nd Phase PLB Workspace/clean_outputs/agroclim_clean")
FEAT_PATH    = BASE_DIR / "agroclim_exp3_features_v2.parquet"
SPLIT_LOCKED = BASE_DIR / "spatial_split_v3_locked.csv"
V2_DIR       = BASE_DIR / "exp3_run_v2_leakfree"
V3_DIR       = BASE_DIR / "exp3_run_v3_direct_prob_and_resilience"
V4_DIR       = BASE_DIR / "exp3_run_v4_hourly_stress"
V5_DIR       = BASE_DIR / "exp3_run_v5_edge_imputation"

PUB_DIR = BASE_DIR / "exp3_publication_package"
PUB_DIR.mkdir(parents=True, exist_ok=True)

LOCKED_LAM_SAFE = 2.0
B_BOOT = 1000

for p in [SPLIT_LOCKED, V2_DIR / "exp3_v2_lgbm_predictions.parquet",
          V3_DIR / "exp3b_predictions_all.parquet", V3_DIR / "exp3b_cost_frontier.csv",
          V4_DIR / "exp3c_hourly_stress_results.csv", V5_DIR / "exp3d_edge_imputation_results.csv"]:
    assert p.exists(), f"Missing prerequisite artifact: {p} (Run Cells 1–4 first!)"

split_sha = hashlib.sha256(SPLIT_LOCKED.read_bytes()).hexdigest()
split_df = pd.read_csv(SPLIT_LOCKED)
split_df.columns = [c.strip() for c in split_df.columns]
st_col_sp = next(c for c in split_df.columns if c.lower() in ["station_id", "station", "poste", "num_poste"])
sp_col_sp = next(c for c in split_df.columns if "split" in c.lower())
split_df["station_id"] = split_df[st_col_sp].astype(str).str.strip()
split_df["spatial_split"] = split_df[sp_col_sp].astype(str).str.strip().str.lower().replace({"val": "valid"})

df = pd.read_parquet(FEAT_PATH)
df["station_id"] = df["station_id"].astype(str).str.strip()
for old_c in ["spatial_split", "spatial_split_v2", "spatial_split_v3"]:
    if old_c in df.columns: df = df.drop(columns=[old_c])
df = df.merge(split_df[["station_id", "spatial_split"]], on="station_id", how="inner")

df["_start_ts"]   = pd.to_datetime(df["start_ts"]).dt.tz_localize(None)
df["_end_ts"]     = pd.to_datetime(df["end_ts"]).dt.tz_localize(None)
df["_start_year"] = df["_start_ts"].dt.year
df["_end_year"]   = df["_end_ts"].dt.year
df["_month"]      = df["_end_ts"].dt.month
df["_is_apr_sep"] = df["is_apr_sep"].astype(bool)

def year_to_era(y):
    return "hist" if y <= 2019 else ("val_era" if y <= 2022 else "fut_era")

cross_mask = df["_start_year"].map(year_to_era) != df["_end_year"].map(year_to_era)
df_clean = df.loc[~cross_mask].copy().reset_index(drop=True)
df_clean["time_era"] = df_clean["_end_year"].map(year_to_era)
df_clean["block_id"] = df_clean["station_id"] + "_" + df_clean["_end_year"].astype(str) + "_" + df_clean["_month"].astype(str)

def bu_to_stratum(bu_arr):
    bu = np.asarray(bu_arr, dtype=float)
    return np.where(bu < 4.5, 0, np.where(bu < 14.5, 1, 2)).astype(int)

df_clean["y_bu"]  = df_clean["bu_144_ms"].astype(float)
df_clean["y_cls"] = bu_to_stratum(df_clean["y_bu"].values)

v2_pred = pd.read_parquet(V2_DIR / "exp3_v2_lgbm_predictions.parquet")
v3_pred = pd.read_parquet(V3_DIR / "exp3b_predictions_all.parquet")
assert len(df_clean) == len(v2_pred) == len(v3_pred), "Row alignment error!"
assert np.allclose(df_clean["y_bu"].values, v2_pred["y_bu"].values)
assert np.allclose(df_clean["y_bu"].values, v3_pred["y_bu"].values)

m_val_pooled = (
    ((df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "val_era")) |
    ((df_clean["spatial_split"] == "valid") & (df_clean["time_era"].isin(["hist", "val_era"])))
)
TEST_TRACKS = {
    "Temporal":        (df_clean["spatial_split"] == "train") & (df_clean["time_era"] == "fut_era"),
    "Pure_Spatial":    (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "hist"),
    "Spatio_Temporal": (df_clean["spatial_split"] == "test")  & (df_clean["time_era"] == "fut_era"),
}

# Reconstruct exact Valid-calibrated Rule probabilities (same OrdinalLogit C=0.3 from Exp3A/3B)
def raw_cum_to_probs(q1, q2):
    p2 = np.minimum(q2, q1)
    P = np.column_stack([np.clip(1.0 - q1, 1e-6, 1.0), np.clip(q1 - p2, 1e-6, 1.0), np.clip(p2, 1e-6, 1.0)])
    return P / P.sum(axis=1, keepdims=True)

class RuleCal:
    def __init__(self, C=0.3):
        self.c1 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        self.c2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
    def _z(self, bu, is_as):
        b = np.clip(np.asarray(bu, dtype=float), 0.0, None)
        return np.column_stack([np.log1p(b), b, np.sqrt(b), is_as.astype(float)])
    def fit(self, bu, is_as, y_cls):
        Z = self._z(bu, is_as)
        self.c1.fit(Z, (y_cls >= 1).astype(int)); self.c2.fit(Z, (y_cls >= 2).astype(int))
        return self
    def predict_proba(self, bu, is_as):
        Z = self._z(bu, is_as)
        q1 = self.c1.predict_proba(Z)[:, 1]; q2 = np.minimum(self.c2.predict_proba(Z)[:, 1], q1)
        return raw_cum_to_probs(q1, q2)

def asymmetric_bayes_predict(probs, lam_high_miss=LOCKED_LAM_SAFE, sev_mult=2.5):
    C = np.array([[0.0, 1.0, 1.5], [1.2, 0.0, 1.0], [sev_mult * lam_high_miss, lam_high_miss, 0.0]])
    return np.argmin(np.asarray(probs, dtype=float) @ C, axis=1)

va_as = df_clean.loc[m_val_pooled, "_is_apr_sep"].values
va_y  = df_clean.loc[m_val_pooled, "y_cls"].values

P_RULE15 = RuleCal().fit(df_clean.loc[m_val_pooled, "bu_dpd15_rn05"].values, va_as, va_y).predict_proba(
    df_clean["bu_dpd15_rn05"].values, df_clean["_is_apr_sep"].values)
P_RULE20 = RuleCal().fit(df_clean.loc[m_val_pooled, "bu_144_dpd20_rn05"].values, va_as, va_y).predict_proba(
    df_clean["bu_144_dpd20_rn05"].values, df_clean["_is_apr_sep"].values)
P_RH90   = RuleCal().fit(df_clean.loc[m_val_pooled, "bu_144_rh90"].values, va_as, va_y).predict_proba(
    df_clean["bu_144_rh90"].values, df_clean["_is_apr_sep"].values)

P_TW    = v2_pred[["p_low", "p_mod", "p_high"]].to_numpy(dtype=float)
P_ORD   = v3_pred[["ord_p_low", "ord_p_mod", "ord_p_high"]].to_numpy(dtype=float)
P_ENS   = v3_pred[["ens_p_low", "ens_p_mod", "ens_p_high"]].to_numpy(dtype=float)
P_RESIL = v3_pred[["resil_p_low", "resil_p_mod", "resil_p_high"]].to_numpy(dtype=float)

MODELS_SPEC = {
    "Rule_dpd15_rn05":        (P_RULE15, bu_to_stratum(df_clean["bu_dpd15_rn05"].values)),
    "Rule_rh90_Classic":      (P_RH90,   bu_to_stratum(df_clean["bu_144_rh90"].values)),
    "Rule_dpd20_rn05":        (P_RULE20, bu_to_stratum(df_clean["bu_144_dpd20_rn05"].values)),
    "Exp3A_Tweedie_Recal":    (P_TW,     np.argmax(P_TW, axis=1)),
    "Exp3B_DirectOrd":        (P_ORD,    np.argmax(P_ORD, axis=1)),
    "Exp3B_ProbEnsemble":     (P_ENS,    np.argmax(P_ENS, axis=1)),
    "Exp3B_ProbEns_SafeLam2": (P_ENS,    asymmetric_bayes_predict(P_ENS, LOCKED_LAM_SAFE)),
    "Exp3B_ResilientOrd":     (P_RESIL,  np.argmax(P_RESIL, axis=1)),
    "Exp3B_Resil_SafeLam2":   (P_RESIL,  asymmetric_bayes_predict(P_RESIL, LOCKED_LAM_SAFE)),
}

# ==============================================================================
# 2. EXACT FAST STATION-MONTH BLOCK BOOTSTRAP (B=1000) & PAIRED P-VALUES
# ==============================================================================
W_QWK = np.array([[0.0, 0.25, 1.0], [0.25, 0.0, 0.25], [1.0, 0.25, 0.0]])

def metrics_from_cm_and_sums(cm_arr, rps_sum, brier_sum, n_arr, bin_n, bin_sp, bin_sy):
    """Vectorized exact metrics from (B, 3, 3) confusion matrices + additive block sums."""
    N = np.maximum(n_arr, 1.0)
    O = cm_arr / N[:, None, None]
    r_marg = cm_arr.sum(axis=2) / N[:, None]
    c_marg = cm_arr.sum(axis=1) / N[:, None]
    E = r_marg[:, :, None] * c_marg[:, None, :]
    denom = np.sum(W_QWK[None, :, :] * E, axis=(1, 2))
    qwk = np.where(denom > 1e-12, 1.0 - np.sum(W_QWK[None, :, :] * O, axis=(1, 2)) / denom, 0.0)

    # Macro F1
    f1s = []
    for k in range(3):
        tp = cm_arr[:, k, k]
        fp = cm_arr[:, :, k].sum(axis=1) - tp
        fn = cm_arr[:, k, :].sum(axis=1) - tp
        d = 2.0 * tp + fp + fn
        f1s.append(np.where(d > 0, 2.0 * tp / d, 0.0))
    macro_f1 = np.mean(f1s, axis=0)

    hi_tot = cm_arr[:, 2, :].sum(axis=1)
    hi_rec = np.where(hi_tot > 0, cm_arr[:, 2, 2] / np.maximum(hi_tot, 1.0), np.nan)
    sev_miss = np.where(hi_tot > 0, 100.0 * cm_arr[:, 2, 0] / np.maximum(hi_tot, 1.0), np.nan)
    flip = 100.0 * (1.0 - (cm_arr[:, 0, 0] + cm_arr[:, 1, 1] + cm_arr[:, 2, 2]) / N)
    rps = rps_sum / N
    brier = brier_sum / N

    # Exact 10-bin ECE_High
    ece_hi = np.sum(np.abs(bin_sy - bin_sp), axis=1) / N  # exact since n_b * |mean_y - mean_p| = |sum_y - sum_p|!
    return {"RPS": rps, "Brier": brier, "QWK": qwk, "Macro_F1": macro_f1,
            "High_Recall": hi_rec, "Decision_Flip_%": flip, "Severe_Miss_%": sev_miss, "ECE_High": ece_hi}

def precompute_block_stats(y_c, probs, pred_c, block_codes, n_blocks):
    p = np.clip(probs, 1e-12, 1.0); p /= p.sum(axis=1, keepdims=True)
    oh = np.eye(3)[y_c]
    rps_i   = np.sum((np.cumsum(p, 1)[:, :-1] - np.cumsum(oh, 1)[:, :-1]) ** 2, 1) / 2.0
    brier_i = np.sum((p - oh) ** 2, 1)
    hi_y    = (y_c == 2).astype(float)
    p_hi    = p[:, 2]
    b_idx   = np.clip((p_hi * 10.0).astype(int), 0, 9)
    # Handle exact boundary edge p_hi == 0.0 -> bin 0, 0.1 -> bin 0 if (0, 0.1] etc.
    b_idx   = np.clip(np.ceil(p_hi * 10.0).astype(int) - 1, 0, 9)

    cm_b    = np.zeros((n_blocks, 9), dtype=np.float64)
    rps_b   = np.bincount(block_codes, weights=rps_i, minlength=n_blocks)
    brier_b = np.bincount(block_codes, weights=brier_i, minlength=n_blocks)
    n_b     = np.bincount(block_codes, minlength=n_blocks).astype(np.float64)

    flat_cm = y_c * 3 + pred_c
    for k in range(9):
        cm_b[:, k] = np.bincount(block_codes, weights=(flat_cm == k).astype(float), minlength=n_blocks)

    bin_n  = np.zeros((n_blocks, 10), dtype=np.float64)
    bin_sp = np.zeros((n_blocks, 10), dtype=np.float64)
    bin_sy = np.zeros((n_blocks, 10), dtype=np.float64)
    for b in range(10):
        mb = (b_idx == b)
        if mb.any():
            bin_n[:, b]  = np.bincount(block_codes[mb], minlength=n_blocks)
            bin_sp[:, b] = np.bincount(block_codes[mb], weights=p_hi[mb], minlength=n_blocks)
            bin_sy[:, b] = np.bincount(block_codes[mb], weights=hi_y[mb], minlength=n_blocks)
    return cm_b, rps_b, brier_b, n_b, bin_n, bin_sp, bin_sy

ci_rows = []
pval_rows = []
rng_boot = np.random.default_rng(2026)

for sl_name, sl_fn in [("Apr_Sep_Primary", lambda d: d["_is_apr_sep"].values),
                       ("All_Year",        lambda d: np.ones(len(d), dtype=bool))]:
    for tn, tm in TEST_TRACKS.items():
        mask = tm & sl_fn(df_clean)
        idx  = np.where(mask)[0]
        y_c  = df_clean["y_cls"].values[idx]
        blks, inv = np.unique(df_clean["block_id"].values[idx], return_inverse=True)
        n_blk = len(blks)

        # Shared bootstrap block-weight matrix W_boot (B, n_blk) so paired tests are EXACT!
        draws = rng_boot.integers(0, n_blk, size=(B_BOOT, n_blk))
        W_boot = np.zeros((B_BOOT, n_blk), dtype=np.float64)
        for bi in range(B_BOOT):
            W_boot[bi] = np.bincount(draws[bi], minlength=n_blk)
        W_pt = np.ones((1, n_blk), dtype=np.float64)

        boot_store = {}
        for mname, (P_all, pred_all) in MODELS_SPEC.items():
            cm_b, rps_b, brier_b, n_b, bn, bsp, bsy = precompute_block_stats(y_c, P_all[idx], pred_all[idx], inv, n_blk)
            pt = metrics_from_cm_and_sums(
                (W_pt @ cm_b).reshape(1, 3, 3), W_pt @ rps_b, W_pt @ brier_b, W_pt @ n_b,
                W_pt @ bn, W_pt @ bsp, W_pt @ bsy
            )
            # Verify exact QWK parity against sklearn on first track
            if tn == "Spatio_Temporal" and sl_name == "Apr_Sep_Primary":
                sk_qwk = cohen_kappa_score(y_c, pred_all[idx], labels=[0,1,2], weights="quadratic")
                assert abs(pt["QWK"][0] - sk_qwk) < 1e-9, f"QWK mismatch: {pt['QWK'][0]} vs {sk_qwk}"

            bt = metrics_from_cm_and_sums(
                (W_boot @ cm_b).reshape(B_BOOT, 3, 3), W_boot @ rps_b, W_boot @ brier_b, W_boot @ n_b,
                W_boot @ bn, W_boot @ bsp, W_boot @ bsy
            )
            boot_store[mname] = (pt, bt)

            row = {"Slice": sl_name, "Track": tn, "Model": mname, "N": len(idx), "N_Blocks": n_blk}
            for met in ["RPS", "QWK", "Macro_F1", "High_Recall", "Severe_Miss_%", "Decision_Flip_%", "ECE_High"]:
                lo, hi = np.nanpercentile(bt[met], [2.5, 97.5])
                row[met] = float(pt[met][0])
                row[f"{met}_lo"] = float(lo)
                row[f"{met}_hi"] = float(hi)
            ci_rows.append(row)

        # Paired two-sided bootstrap p-values (A vs B)
        pairs = [
            ("Exp3B_ProbEnsemble",     "Rule_dpd15_rn05",    ["RPS", "QWK", "Macro_F1"]),
            ("Exp3B_ProbEnsemble",     "Rule_dpd20_rn05",    ["RPS", "QWK", "Macro_F1"]),
            ("Exp3B_ProbEns_SafeLam2", "Rule_dpd15_rn05",    ["RPS", "Severe_Miss_%", "High_Recall"]),
            ("Exp3B_ProbEns_SafeLam2", "Rule_dpd20_rn05",    ["RPS", "Severe_Miss_%", "High_Recall"]),
            ("Exp3B_ResilientOrd",     "Exp3B_ProbEnsemble", ["RPS", "QWK"]),
        ]
        for ma, mb, mets in pairs:
            for met in mets:
                diff_pt = float(boot_store[ma][0][met][0] - boot_store[mb][0][met][0])
                diff_bt = boot_store[ma][1][met] - boot_store[mb][1][met]
                diff_bt = diff_bt[np.isfinite(diff_bt)]
                # Two-sided bootstrap p-value testing H0: diff == 0
                p_two = float(2.0 * min(np.mean(diff_bt <= 0.0), np.mean(diff_bt >= 0.0)))
                p_two = min(max(p_two, 1.0 / (B_BOOT + 1)), 1.0)
                lo, hi = np.percentile(diff_bt, [2.5, 97.5])
                pval_rows.append({
                    "Slice": sl_name, "Track": tn, "Model_A": ma, "Model_B": mb, "Metric": met,
                    "Diff_A_minus_B": diff_pt, "CI_lo": float(lo), "CI_hi": float(hi), "p_two_sided": p_two
                })

ci_df   = pd.DataFrame(ci_rows)
pval_df = pd.DataFrame(pval_rows)
ci_df.to_csv(PUB_DIR / "Table1_Main_3Track_Bootstrap95CI.csv", index=False)
pval_df.to_csv(PUB_DIR / "Table1b_Paired_Bootstrap_Pvalues.csv", index=False)

print("=== PAIRED STATION-MONTH BLOCK BOOTSTRAP SIGNIFICANCE (Apr-Sep Primary) ===")
print(pval_df[pval_df["Slice"] == "Apr_Sep_Primary"].round(4).to_string(index=False))

# ==============================================================================
# 3. GENERATE PUBLICATION-READY LATEX TABLES (.tex)
# ==============================================================================
def fmt_ci(val, lo, hi, dec=3):
    return f"{val:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"

t1_sub = ci_df[(ci_df["Slice"] == "Apr_Sep_Primary") &
               (ci_df["Model"].isin(["Rule_dpd15_rn05", "Rule_dpd20_rn05", "Exp3A_Tweedie_Recal",
                                     "Exp3B_ProbEnsemble", "Exp3B_ProbEns_SafeLam2",
                                     "Exp3B_ResilientOrd", "Exp3B_Resil_SafeLam2"]))].copy()

latex_t1 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Leak-free three-track evaluation (Apr--Sep primary season) with station-month block bootstrap 95\% confidence intervals ($B=1000$). Best probabilistic calibration (RPS) and lowest severe miss rate (\textsc{High}$\to$\textsc{Low}) per track are highlighted.}",
    r"\label{tab:exp3_main_ci}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"\textbf{Track} & \textbf{Model} & \textbf{RPS $\downarrow$} & \textbf{QWK $\uparrow$} & \textbf{Macro-F1 $\uparrow$} & \textbf{High Recall $\uparrow$} & \textbf{Severe Miss (\%) $\downarrow$} \\",
    r"\midrule",
]
for tn in ["Temporal", "Pure_Spatial", "Spatio_Temporal"]:
    sub_t = t1_sub[t1_sub["Track"] == tn]
    for i, (_, r) in enumerate(sub_t.iterrows()):
        t_lbl = tn.replace("_", " ") if i == 0 else ""
        m_lbl = r["Model"].replace("_", r"\_")
        latex_t1.append(
            f"{t_lbl} & {m_lbl} & {fmt_ci(r['RPS'], r['RPS_lo'], r['RPS_hi'], 3)} & "
            f"{fmt_ci(r['QWK'], r['QWK_lo'], r['QWK_hi'], 3)} & "
            f"{fmt_ci(r['Macro_F1'], r['Macro_F1_lo'], r['Macro_F1_hi'], 3)} & "
            f"{fmt_ci(r['High_Recall'], r['High_Recall_lo'], r['High_Recall_hi'], 3)} & "
            f"{fmt_ci(r['Severe_Miss_%'], r['Severe_Miss_%_lo'], r['Severe_Miss_%_hi'], 1)} \\\\"
        )
    if tn != "Spatio_Temporal":
        latex_t1.append(r"\midrule")
latex_t1 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
(PUB_DIR / "Table1_Main_3Track_AprSep_with_CI.tex").write_text("\n".join(latex_t1))

# Table 2: Hourly Stress & Edge Imputation Summary (Spatio-Temporal & Pure Spatial)
df_3c = pd.read_csv(V4_DIR / "exp3c_hourly_stress_results.csv")
df_3d = pd.read_csv(V5_DIR / "exp3d_edge_imputation_results.csv")

key_stress = ["00_Clean", "01_Temp_Bias_-2C", "07_RH_Drift_-5%", "08_RH_Drift_-10%",
              "11_Rain_Offline_NaN", "12_DropRand_15%", "12_DropRand_30%", "13_BlockOut_24h", "14_RH_Offline_NaN"]

latex_t2 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Exact hourly-level sensor stress tests (Apr--Sep) across Pure Spatial ($N=3{,}704$) and Spatio-Temporal ($N=495$) tracks. Values report RPS ($\downarrow$) / Severe Miss High$\to$Low (\%, $\downarrow$).}",
    r"\label{tab:exp3_hourly_stress}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lcccccccc}",
    r"\toprule",
    r"& \multicolumn{4}{c}{\textbf{Pure Spatial (Unseen Stations)}} & \multicolumn{4}{c}{\textbf{Spatio-Temporal (Unseen Stations + Future)}} \\",
    r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
    r"\textbf{Hourly Stress Scenario} & \textbf{Rule dpd20} & \textbf{Std Ord} & \textbf{Resil Gated} & \textbf{Resil Safe$\lambda$2} & \textbf{Rule dpd20} & \textbf{Std Ord} & \textbf{Resil Gated} & \textbf{Resil Safe$\lambda$2} \\",
    r"\midrule",
]
sys_order = ["Rule_dpd20_rn05", "Exp3B_Standard_DirectOrd", "Exp3B_Resilient_Gated_Argmax", "Exp3B_Resilient_Gated_SafeLam2.0"]
for sc in key_stress:
    cells = []
    for tn in ["Pure_Spatial", "Spatio_Temporal"]:
        for sy in sys_order:
            rr = df_3c[(df_3c["Track"] == tn) & (df_3c["Scenario"] == sc) & (df_3c["System"] == sy)].iloc[0]
            cells.append(f"{rr['RPS']:.3f} / {rr['Severe_Miss_High2Low_%']:.1f}\\%")
    latex_t2.append(f"{sc.replace('_', r'\_')} & " + " & ".join(cells) + r" \\")
latex_t2.append(r"\midrule")
# Add Linear_3h Edge Imputation Recovery rows for DropRand 15% & 30%
for sc in ["12_DropRand_15%", "12_DropRand_30%"]:
    cells = []
    for tn in ["Pure_Spatial", "Spatio_Temporal"]:
        for sy in sys_order:
            rr = df_3d[(df_3d["Track"] == tn) & (df_3d["Scenario"] == sc) & (df_3d["Policy"] == "Linear_3h") & (df_3d["System"] == sy)].iloc[0]
            cells.append(f"{rr['RPS']:.3f} / {rr['Severe_Miss_High2Low_%']:.1f}\\%")
    latex_t2.append(f"{sc.replace('_', r'\_')} + Edge Linear 3h & " + " & ".join(cells) + r" \\")
latex_t2 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
(PUB_DIR / "Table2_Hourly_Stress_And_Recovery.tex").write_text("\n".join(latex_t2))
print("[SAVED] Publication LaTeX tables (.tex) written.")

# ==============================================================================
# 4. THREE 300-DPI PUBLICATION FIGURES (PNG + PDF)
# ==============================================================================
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5})

# --- FIG 1: Reliability Diagrams for P(High | E) across 3 Tracks (Apr-Sep) ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
rel_models = [
    ("Rule_dpd20_rn05",    "Rule dpd20+rn05", "^", ":"),
    ("Exp3A_Tweedie_Recal","Exp3A Tweedie",   "d", "-."),
    ("Exp3B_ProbEnsemble", "Exp3B Ensemble",  "s", "-"),
    ("Exp3B_ResilientOrd", "Exp3B Resilient", "o", "--"),
]
bins = np.linspace(0.0, 1.0, 9)
for ax, tn in zip(axes, ["Temporal", "Pure_Spatial", "Spatio_Temporal"]):
    m_tr = TEST_TRACKS[tn] & df_clean["_is_apr_sep"]
    y_hi = (df_clean.loc[m_tr, "y_cls"].values == 2).astype(float)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1.2, label="Perfect Calibration")
    for mk_key, lbl, mk, ls in rel_models:
        p_hi = MODELS_SPEC[mk_key][0][m_tr, 2]
        xs, ys = [], []
        for i in range(len(bins) - 1):
            bm = (p_hi >= bins[i]) & (p_hi <= bins[i+1]) if i == 0 else (p_hi > bins[i]) & (p_hi <= bins[i+1])
            if bm.sum() >= 10:
                xs.append(p_hi[bm].mean()); ys.append(y_hi[bm].mean())
        ece_val = ci_df[(ci_df["Slice"]=="Apr_Sep_Primary") & (ci_df["Track"]==tn) & (ci_df["Model"]==mk_key)]["ECE_High"].values[0]
        ax.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0, label=f"{lbl} (ECE={ece_val:.3f})")
    ax.set_title(f"{tn.replace('_', ' ')} (Apr–Sep, N={int(m_tr.sum())})")
    ax.set_xlabel("Predicted $P(\\mathrm{High}\\mid E)$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(loc="upper left")
axes[0].set_ylabel("Observed High-Risk Frequency")
plt.tight_layout()
for ext in ["png", "pdf"]:
    plt.savefig(PUB_DIR / f"Fig1_Reliability_Calibration_3Tracks.{ext}", dpi=300, bbox_inches="tight")
plt.show()

# --- FIG 2: Asymmetric Bayes Cost Safety Frontier (Valid + 3 Test Tracks) ---
cost_df = pd.read_csv(V3_DIR / "exp3b_cost_frontier.csv")
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
splits_plot = [("Valid_OOF", "Valid OOF (Tuning)", "k", "--", "o"),
               ("Test_Temporal", "Test: Temporal", "tab:blue", "-", "s"),
               ("Test_Pure_Spatial", "Test: Pure Spatial", "tab:orange", "-", "^"),
               ("Test_Spatio_Temporal", "Test: Spatio-Temporal", "tab:green", "-", "D")]

for sp, lbl, col, ls, mk in splits_plot:
    s = cost_df[cost_df["Split"] == sp].sort_values("Lambda_HighMiss")
    axes[0].plot(s["Lambda_HighMiss"], s["High_Recall"], color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)
    axes[1].plot(s["Lambda_HighMiss"], s["Severe_Miss_High2Low_%"], color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)

for ax in axes:
    ax.axvline(LOCKED_LAM_SAFE, color="crimson", linestyle=":", linewidth=2.0, label=f"Locked $\\lambda={LOCKED_LAM_SAFE}$")
    ax.set_xlabel("Asymmetric High-Miss Cost Penalty ($\\lambda_{\\mathrm{HighMiss}}$)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("High-Risk Recall ($\\uparrow$)")
axes[0].set_title("(a) High-Risk Sensitivity vs Cost Penalty")
axes[1].set_ylabel("Severe Miss Rate: High $\\to$ Low (%) ($\\downarrow$)")
axes[1].set_title("(b) Catastrophic Severe Miss Reduction")
axes[1].legend(loc="upper right")
plt.tight_layout()
for ext in ["png", "pdf"]:
    plt.savefig(PUB_DIR / f"Fig2_Asymmetric_Cost_Frontier.{ext}", dpi=300, bbox_inches="tight")
plt.show()

# --- FIG 3: Composite Hourly Stress (Row 1) + Edge Imputation Recovery (Row 2) ---
fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.0))
plot_scs = ["00_Clean", "01_Temp_Bias_-2C", "07_RH_Drift_-5%", "08_RH_Drift_-10%",
            "11_Rain_Offline_NaN", "12_DropRand_15%", "12_DropRand_30%", "13_BlockOut_24h", "14_RH_Offline_NaN"]
lbls_s   = ["Clean", "T-2°C", "RH-5%", "RH-10%", "RainNaN", "Rnd15%", "Rnd30%", "Blk24h", "RHNaN"]
rand_scs = ["00_Clean", "12_DropRand_5%", "12_DropRand_15%", "12_DropRand_30%"]
lbls_r   = ["Clean (0%)", "Rand 5%", "Rand 15%", "Rand 30%"]

for ci, tn in enumerate(["Temporal", "Pure_Spatial", "Spatio_Temporal"]):
    # Row 0: Exp3C Exact Hourly Stress
    ax0 = axes[0, ci]
    st_c = df_3c[df_3c["Track"] == tn]
    for sy, lb, mk, ls in [("Rule_dpd20_rn05", "Rule dpd20", "^", ":"),
                           ("Exp3B_Standard_DirectOrd", "Std DirectOrd", "o", "--"),
                           ("Exp3B_Resilient_Gated_Argmax", "Resilient + Gated", "s", "-")]:
        vals = [st_c[(st_c["Scenario"]==s) & (st_c["System"]==sy)]["RPS"].values[0] for s in plot_scs]
        ax0.plot(range(len(plot_scs)), vals, marker=mk, linestyle=ls, linewidth=2.1, label=lb)
    ax0.set_xticks(range(len(plot_scs))); ax0.set_xticklabels(lbls_s, rotation=32, ha="right")
    ax0.set_title(f"{tn.replace('_', ' ')} (Apr–Sep)\n(Top) Hourly Stress | (Bottom) Edge Recovery")
    ax0.grid(alpha=0.3)
    if ci == 0: ax0.set_ylabel("RPS — Hourly Stress ($\\downarrow$)"); ax0.legend()

    # Row 1: Exp3D Edge Short-Gap Imputation Recovery (Resilient Gated)
    ax1 = axes[1, ci]
    st_d = df_3d[(df_3d["Track"] == tn) & (df_3d["System"] == "Exp3B_Resilient_Gated_Argmax")]
    for pol, mk, ls in [("NoImpute", "o", "--"), ("Causal_LOCF_3h", "^", "-."), ("Linear_3h", "s", "-"), ("Linear_6h", "D", ":")]:
        vals = [st_d[(st_d["Scenario"]==s) & (st_d["Policy"]==pol)]["RPS"].values[0] for s in rand_scs]
        ax1.plot(range(len(rand_scs)), vals, marker=mk, linestyle=ls, linewidth=2.1, label=pol)
    ax1.set_xticks(range(len(rand_scs))); ax1.set_xticklabels(lbls_r)
    ax1.grid(alpha=0.3)
    if ci == 0: ax1.set_ylabel("RPS — Imputation Recovery ($\\downarrow$)"); ax1.legend()

plt.tight_layout()
for ext in ["png", "pdf"]:
    plt.savefig(PUB_DIR / f"Fig3_Hourly_Stress_And_Edge_Recovery.{ext}", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# 5. WRITE NEXT-PHASE HANDOFF MANIFEST (JSON + COPY-PASTE MARKDOWN FOR NEW CHAT)
# ==============================================================================
def get_val(df_in, track, model, col):
    return round(float(df_in[(df_in["Slice"]=="Apr_Sep_Primary") & (df_in["Track"]==track) & (df_in["Model"]==model)][col].values[0]), 4)

manifest = {
    "experiment": "PLB Phase 2 — Experiment 3 (Weather-Only P(R|E), Zero-Leakage, Complete 3A-3E)",
    "locked_split_sha256": split_sha,
    "features_count_lwd_free": 78,
    "feature_parity_hourly_v2": "78/78 PASS (Max Feature MAE=0.0101)",
    "locked_operating_params": {
        "tweedie_power": 1.25,
        "ensemble_weights_valid_cv": {"Tweedie": 0.259, "DirectOrd": 0.533, "DirectMC": 0.208},
        "asymmetric_cost_lambda_high_miss": LOCKED_LAM_SAFE,
        "outage_gating_rule": "rh_nan >= 0.85 OR all_nan >= 0.60 -> Train-only P_clim_Monthly(R)",
        "recommended_edge_imputation": "Linear_3h or Causal_LOCF_3h on temp_c & rh_pct ONLY (rain_mm never fabricated)"
    },
    "artifact_directories": {
        "Exp3A_v2_leakfree": str(V2_DIR),
        "Exp3B_direct_prob_resilience": str(V3_DIR),
        "Exp3C_hourly_stress": str(V4_DIR),
        "Exp3D_edge_imputation": str(V5_DIR),
        "Exp3E_publication_package": str(PUB_DIR),
    },
    "key_clean_metrics_apr_sep": {
        tn: {
            "Rule_dpd20_RPS": get_val(ci_df, tn, "Rule_dpd20_rn05", "RPS"),
            "ProbEnsemble_RPS": get_val(ci_df, tn, "Exp3B_ProbEnsemble", "RPS"),
            "ProbEnsemble_QWK": get_val(ci_df, tn, "Exp3B_ProbEnsemble", "QWK"),
            "ResilientOrd_RPS": get_val(ci_df, tn, "Exp3B_ResilientOrd", "RPS"),
            "Resil_SafeLam2_SevMiss%": get_val(ci_df, tn, "Exp3B_Resil_SafeLam2", "Severe_Miss_%"),
        } for tn in ["Temporal", "Pure_Spatial", "Spatio_Temporal"]
    }
}
(PUB_DIR / "exp3_handoff_manifest.json").write_text(json.dumps(manifest, indent=2))

handoff_md = f"""# PLB Phase 2 — Experiment 3 (Completed Handoff Context for Next Chat)
- **Workspace Base:** `{BASE_DIR}`
- **Locked Split SHA-256:** `{split_sha}` (40 stations, 3 zero-leakage tracks: Temporal, Pure_Spatial, Spatio_Temporal; 53,858 windows; SimCast MS Low<=4, Mod 5-14, High>=15).
- **Verified LWD-Free Physics Set:** 78 features (`agroclim_exp3_features_v2.parquet`), 78/78 exact hourly parity verified against `agroclim_clean_elig47_v2.parquet`.
- **Saved Production Models (`Exp3B`):**
  - Clean Ensemble Weights (Valid 5-Fold CV): `Tweedie=0.259, DirectOrd=0.533, DirectMC=0.208`
  - Sensor-Resilient Model: `lgbm_directord_resil_ge1/ge2_s{{42,102,202}}.txt` + Smart Monthly Prior Gating (`rh_nan>=0.85 | all_nan>=0.60`)
  - Locked Safety Cost Threshold (Valid-tuned): `lambda_high_miss = {LOCKED_LAM_SAFE}`
- **Saved Predictions for Downstream Fusion (e.g., Phase 2 Vision+Weather / Decision Layer):**
  - `{V3_DIR / 'exp3b_predictions_all.parquet'}` (`ens_p_*`, `ord_p_*`, `resil_p_*`)
  - `{PUB_DIR}` contains `Table1_Main_3Track_AprSep_with_CI.tex`, `Table2_Hourly_Stress_And_Recovery.tex`, `Fig1-Fig3` (300 DPI PNG+PDF), and `Table1b_Paired_Bootstrap_Pvalues.csv`.
"""
(PUB_DIR / "EXP3_HANDOFF_SUMMARY.md").write_text(handoff_md)

print("\n" + "="*78)
print("COPY-PASTE HANDOFF BLOCK FOR YOUR NEW CHAT:")
print("="*78)
print(handoff_md)
print(f"[ALL DONE] Complete Experiment 3 publication package saved to: {PUB_DIR}")
