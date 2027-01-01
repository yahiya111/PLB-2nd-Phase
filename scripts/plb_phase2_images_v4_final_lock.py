#!/usr/bin/env python
# coding: utf-8

# Exported from: notebooks/plb_phase2_images_v4_final_lock.ipynb
# Format: nbconvert-style Python export; cell order preserved.
# Markdown cells are comments. Notebook outputs are intentionally omitted.

# <a href="https://colab.research.google.com/github/yahiya111/PLB-2nd-Phase/blob/main/plb_phase2_images_v4_final_lock.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# ## **`Cell 01 | Pre-Flight, SHA-256 Audit & 2B: Recompute 09b Triage Under S8_fit (CPU)`**

# In[2]:

# Cell 01 (PATCHED) | Pre-Flight, SHA-256 Audit & 2B: Recompute 09b Triage Under S8_fit (CPU)
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists() or not any(Path("/content/drive/MyDrive").iterdir()):
        drive.mount("/content/drive")
except ImportError:
    pass

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH} (verify yahiya.agent@gmail.com Drive)"

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER = CFG["active_image_version"]
assert IMG_VER == "images_v4", f"Expected active_image_version='images_v4', got '{IMG_VER}'"

RUN_DIR = Path(CFG.get("paths", {}).get("runs_root", str(WS / "runs"))) / IMG_VER
assert RUN_DIR.exists(), f"Missing run directory: {RUN_DIR}"

# Strictly read-only upstream dirs
D_S1 = RUN_DIR / "01_manifest"
D_S2 = RUN_DIR / "02_visual_models"
D_S3 = RUN_DIR / "03_calibration"
D_S4 = RUN_DIR / "04_fusion"
D_S5 = RUN_DIR / "05_final_audit"
D_S6 = RUN_DIR / "06_robustness_stress"
D_S7 = RUN_DIR / "07_backbone_ablation"
D_S8 = RUN_DIR / "08_monthly_fusion_utility"
D_S9 = RUN_DIR / "09_deploy_demo"
D_S9B = RUN_DIR / "09b_alignment_edge_cal"

# New sibling output dir (NEVER overwrite 01..09b, 09c)
OUT_DIR = RUN_DIR / "09d_s8fit_lock"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_DS_SHA = "0ef013a4b62aa80dfbd23d1558530eb736cfb2eba326c5a6eae18b9f222413f5"

def read_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def find_sha(obj, keys=("dataset_sha256", "manifest_sha256", "locked_dataset_sha256")):
    if isinstance(obj, dict):
        for k in keys:
            v = obj.get(k)
            if isinstance(v, str) and len(v) >= 16:
                return v
        for v in obj.values():
            if isinstance(v, dict):
                r = find_sha(v, keys)
                if r:
                    return r
    return None

def pick_file(folder: Path, preferred: str, glob_pat: str) -> Path:
    p = folder / preferred
    if p.exists():
        return p
    hits = sorted(folder.glob(glob_pat))
    assert hits, f"Could not find {preferred} or {glob_pat} in {folder}"
    return hits[0]

print(f"=== START_09D_CELL01 | READ-ONLY UPSTREAM | active={IMG_VER} ===")
print(f"OUT_DIR: {OUT_DIR}\n")

# [1/5] Cross-stage SHA-256 contract verification
s1_rep = read_json(pick_file(D_S1, "audit_report.json", "*audit*.json"))
s2_inf = read_json(D_S2 / "winner_info.json")
s3_par = read_json(D_S3 / "calibration_params.json")
s4_sum = read_json(D_S4 / "fusion_summary.json")
s5_rep = read_json(D_S5 / "final_audit_report.json")
s6_sum = read_json(D_S6 / "stage6_summary.json")
s7_sum = read_json(D_S7 / "stage7_summary.json")
s8_sum = read_json(D_S8 / "stage8_summary.json")
s9_sum = read_json(D_S9 / "stage9_summary.json")
s9b_sum = read_json(D_S9B / "stage9b_summary.json")

# Patch: stage8_summary.json stores upstream pointers under "upstream_hashes"
s8_up = (
    s8_sum.get("upstream_hashes")
    or s8_sum.get("upstream_dataset_sha256")
    or s8_sum.get("upstream_shas")
    or {}
)
sha_map = {
    "S1_manifest": find_sha(s1_rep),
    "S2_visual": find_sha(s2_inf),
    "S3_cal": find_sha(s3_par),
    "S4_fusion": find_sha(s4_sum),
    "S5_audit": find_sha(s5_rep),
    "S6_stress": find_sha(s6_sum),
    "S7_ablation": find_sha(s7_sum),
    "S8_upstream_S3": s8_up.get("S3") if isinstance(s8_up, dict) else None,
    "S8_upstream_S4": s8_up.get("S4") if isinstance(s8_up, dict) else None,
    "S8_upstream_S6": s8_up.get("S6") if isinstance(s8_up, dict) else None,
    "S9_deploy": find_sha(s9_sum),
    "S9b_edge_cal": find_sha(s9b_sum),
}
uniq_shas = sorted({v for v in sha_map.values() if v})
n_ok = sum(1 for v in sha_map.values() if v == EXPECTED_DS_SHA)
print("[1/5] Cross-Stage SHA-256 Check")
for k, v in sha_map.items():
    print(f"  {k:16s}: {(v[:16] + '...') if v else None}")
print(f"  -> Matched {n_ok}/{len(sha_map)} pointers | Unique SHAs: {len(uniq_shas)} | exact={uniq_shas == [EXPECTED_DS_SHA]}")
assert n_ok == len(sha_map) and uniq_shas == [EXPECTED_DS_SHA], f"SHA mismatch or missing pointer! sha_map={sha_map}"

print(f"  Artifact counts | 08={len(list(D_S8.iterdir()))} | 09={len(list(D_S9.iterdir()))} | 09b={len(list(D_S9B.iterdir()))}")
truth_v4_root = WS / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md"
print(f"  Drive root TRUTH_SOURCE_V4 synced: {truth_v4_root.exists()} ({truth_v4_root})")

# [2/5] Load frozen per-image prediction tables (strictly read-only)
p_s3 = pick_file(D_S3, "visual_probs_calibrated.parquet", "*calibrated*.parquet")
s6_name = s8_sum.get("s6_source_file", "stress_per_image_preds.parquet")
p_s6 = pick_file(D_S6, s6_name, "*stress*.parquet")  # Patch: stress_per_image_preds.parquet
p_mbv3 = D_S9B / "MBV3_SegOnly_stress_per_image.parquet"
p_cnx = D_S9B / "ConvNeXt_SegCORAL_stress_per_image.parquet"
p_s8_sweep = D_S8 / "cost_utility_3tier_sweep.csv"
p_s8_triage = D_S8 / "scouting_triage_curves.csv"
p_09b_triage = D_S9B / "triage_fixed_3arch_lam10.csv"

for req in [p_s3, p_s6, p_mbv3, p_cnx, p_s8_sweep, p_s8_triage, p_09b_triage]:
    assert req.exists(), f"Missing required read-only file: {req}"

df_s3 = pd.read_parquet(p_s3)
df_r34 = pd.read_parquet(p_s6)
df_mbv3 = pd.read_parquet(p_mbv3)
df_cnx = pd.read_parquet(p_cnx)
s8_sweep = pd.read_csv(p_s8_sweep)
s8_triage = pd.read_csv(p_s8_triage)
t09b_ref = pd.read_csv(p_09b_triage)

print(f"\n[2/5] Loaded Frozen Tables")
print(f"  s3={df_s3.shape} ({p_s3.name})")
print(f"  s6={df_r34.shape} ({p_s6.name})")
print(f"  mbv3_stress={df_mbv3.shape} | cnx_stress={df_cnx.shape}")
print(f"  s8_sweep={s8_sweep.shape} | s8_triage={s8_triage.shape} | t09b_ref={t09b_ref.shape}")

model_dfs = {
    "R34_V2_SegCORAL": df_r34[df_r34["split"] == "test"].copy() if "split" in df_r34.columns else df_r34.copy(),
    "MBV3_SegOnly": df_mbv3[df_mbv3["split"] == "test"].copy() if "split" in df_mbv3.columns else df_mbv3.copy(),
    "ConvNeXt_SegCORAL": df_cnx[df_cnx["split"] == "test"].copy() if "split" in df_cnx.columns else df_cnx.copy(),
}

PCOLS = ["p_cal_c0", "p_cal_c1", "p_cal_c2", "p_cal_c3", "p_cal_c4"]
for m, d in model_dfs.items():
    for c in ["condition", "level", "severity_idx", "seg_pred_idx", "sigma_pred", *PCOLS]:
        assert c in d.columns, f"Missing column '{c}' in {m}: {list(d.columns)}"

# Loss matrices: t(y) = min(y, 2) over {C0->A0, C1->A1, C2/C3/C4+->A2}
def make_L_s8_fit(lam: float) -> np.ndarray:
    L = np.zeros((3, 5), dtype=float)
    for a in range(3):
        for y in range(5):
            ty = min(y, 2)
            L[a, y] = 0.5 * max(0, a - ty) + 0.5 * lam * max(0, ty - a)
    return L

def make_L_script_lam10(scale: float = 1.0) -> np.ndarray:
    return scale * np.array([
        [0.0, 5.0, 15.0, 25.0, 25.0],
        [1.0, 0.0,  7.5, 12.5, 12.5],
        [2.0, 1.0,  0.0,  0.0,  0.0],
    ], dtype=float)

def get_cohort_df(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    lv = pd.to_numeric(df["level"], errors="coerce")
    if cohort == "Clean":
        sub = df[(df["condition"] == "clean") | (lv == 0)]
        exp_n = 97
    elif cohort == "L2_Mod_All6":
        sub = df[(lv == 2) & (df["condition"] != "clean")]
        exp_n = 582
    elif cohort == "L3_Sev_All6":
        sub = df[(lv == 3) & (df["condition"] != "clean")]
        exp_n = 582
    else:
        sub = df[df["condition"] == cohort]
        exp_n = 97
    assert len(sub) == exp_n, f"Cohort {cohort}: expected {exp_n} rows, got {len(sub)}"
    return sub.reset_index(drop=True)

def per_sample_loss_and_proxies(sub: pd.DataFrame, L: np.ndarray, use_b0_hard: bool = False):
    P = sub[PCOLS].to_numpy(dtype=float)
    y = sub["severity_idx"].to_numpy(dtype=int)
    if use_b0_hard:
        pred_idx = sub["seg_pred_idx"].to_numpy(dtype=int)
        a = np.minimum(pred_idx, 2)
    else:
        exp_loss = P @ L.T
        a = np.argmin(exp_loss, axis=1)
    losses = L[a, y]
    P_clip = np.clip(P, 1e-12, 1.0)
    entropy = -(P_clip * np.log(P_clip)).sum(axis=1)
    one_minus_maxp = 1.0 - P.max(axis=1)
    sigma_pred = sub["sigma_pred"].to_numpy(dtype=float)
    return losses, {"entropy": entropy, "one_minus_maxp": one_minus_maxp, "sigma_pred": sigma_pred}

def eval_triage(losses: np.ndarray, proxies: dict, proxy_name: str, defer_pct: float, mc_seed: int = 42, mc_reps: int = 200):
    n = len(losses)
    k = int(round((defer_pct / 100.0) * n))
    n_ret = n - k
    base_cost = float(losses.sum())
    if k == 0:
        auto_ret = (base_cost / n) * 100.0
        return auto_ret, 0.0, auto_ret, auto_ret

    if proxy_name == "random_MC200":
        rng = np.random.default_rng(mc_seed)
        c_rets = []
        for _ in range(mc_reps):
            perm = rng.permutation(n)
            c_rets.append(float(losses[perm[k:]].sum()))
        cost_ret = float(np.mean(c_rets))
    else:
        vals = proxies[proxy_name]
        order = np.argsort(-vals, kind="mergesort")
        cost_ret = float(losses[order[k:]].sum())

    auto_ret = (cost_ret / n_ret) * 100.0
    cap_pct = ((1.0 - cost_ret / base_cost) * 100.0) if base_cost > 0 else 0.0
    tot_c25 = ((cost_ret + 0.25 * k) / n) * 100.0
    tot_c50 = ((cost_ret + 0.50 * k) / n) * 100.0
    return auto_ret, cap_pct, tot_c25, tot_c50

# [3/5] Parity checks: S8_fit vs Stage 8 (21 rows) & 0.5*L_script vs 09b (108 rows)
print("\n[3/5] Parity Checks (S8_fit vs Stage 8 | 0.5*L_script vs 09b)")
c_b0 = "cost100_B0_Hard"
c_m4 = "cost100_M4_Calibrated"
assert c_b0 in s8_sweep.columns and c_m4 in s8_sweep.columns, f"Unexpected s8_sweep cols: {list(s8_sweep.columns)}"

r34_s8_diffs = []
for _, row in s8_sweep.iterrows():
    cohort = row["cohort"]
    lam = float(row["lambda_FN_FP"])
    L = make_L_s8_fit(lam)
    sub = get_cohort_df(model_dfs["R34_V2_SegCORAL"], cohort)
    los_b0, _ = per_sample_loss_and_proxies(sub, L, use_b0_hard=True)
    los_m4, _ = per_sample_loss_and_proxies(sub, L, use_b0_hard=False)
    r34_s8_diffs.append((abs(los_b0.mean() * 100.0 - float(row[c_b0])), abs(los_m4.mean() * 100.0 - float(row[c_m4]))))
max_db0 = max(x[0] for x in r34_s8_diffs)
max_dm4 = max(x[1] for x in r34_s8_diffs)
print(f"  S8_fit vs Stage 8 ({len(s8_sweep)} rows): max|dB0|={max_db0:.4f} | max|dM4|={max_dm4:.4f}")

# Stage 8 scouting_triage_curves.csv defer_pct=0 sanity check
if {"defer_pct", "lambda_FN_FP", "auto_cost100_retained"}.issubset(s8_triage.columns):
    s8_t0 = s8_triage[(s8_triage["defer_pct"] == 0) & (s8_triage["lambda_FN_FP"] == 10)]
    cols_show = [c for c in ["cohort", "uncertainty_proxy", "auto_cost100_retained", "total_cost100_c25"] if c in s8_t0.columns]
    print("  S8 scouting_triage_curves (defer=0, lam=10):")
    print(s8_t0[cols_show].to_string(index=False))

L_05 = make_L_script_lam10(scale=0.5)
L_10 = make_L_script_lam10(scale=1.0)
L_s8 = make_L_s8_fit(lam=10.0)

parity_rows = []
for (m, c), grp in t09b_ref.groupby(["model", "cohort"], sort=False):
    sub = get_cohort_df(model_dfs[m], c)
    los, prx = per_sample_loss_and_proxies(sub, L_05, use_b0_hard=False)
    for _, r in grp.iterrows():
        auto_r, cap_p, c25, c50 = eval_triage(los, prx, r["proxy"], float(r["defer_pct"]))
        parity_rows.append({
            "model": m, "cohort": c, "proxy": r["proxy"], "defer_pct": r["defer_pct"],
            "d_auto": abs(auto_r - float(r["auto_cost100_retained"])),
            "d_cap": abs(cap_p - float(r["capture_cost_pct"])),
            "d_c25": abs(c25 - float(r["total_cost100_c25"])),
            "d_c50": abs(c50 - float(r["total_cost100_c50"])),
        })
par_df = pd.DataFrame(parity_rows)
print(f"  0.5*L_script vs 09b ({len(par_df)} rows): max|d_auto|={par_df['d_auto'].max():.4f} | "
      f"max|d_cap|={par_df['d_cap'].max():.4f} | max|d_c25|={par_df['d_c25'].max():.4f} | max|d_c50|={par_df['d_c50'].max():.4f}")
bad_par = par_df[(par_df["d_auto"] > 0.05) | (par_df["d_c25"] > 0.05)]
if len(bad_par) > 0:
    print("  NOTE: Rows differing > 0.05 (likely tie-order or MC seed variance):")
    print(bad_par.sort_values("d_auto", ascending=False).head(10).to_string(index=False))

# [4/5] 2B: Recompute 09b matched (exact 108 rows) + full 4-cohort S8_fit triage
print("\n[4/5] Recomputing Triage Under Uniform S8_fit (lam=10)")
s8_matched_rows = []
for _, r in t09b_ref.iterrows():
    m, c, p_name, dp = r["model"], r["cohort"], r["proxy"], float(r["defer_pct"])
    sub = get_cohort_df(model_dfs[m], c)
    los_s8, prx_s8 = per_sample_loss_and_proxies(sub, L_s8, use_b0_hard=False)
    auto_r, cap_p, c25, c50 = eval_triage(los_s8, prx_s8, p_name, dp)
    s8_matched_rows.append({
        "model": m,
        "cohort": c,
        "n_rows": len(sub),
        "lambda_FN_FP": 10,
        "loss_matrix": "S8_fit_uniform_tier_step",
        "proxy": p_name,
        "defer_pct": int(dp) if float(dp).is_integer() else dp,
        "auto_cost100_retained": round(auto_r, 4),
        "capture_cost_pct": round(cap_p, 4),
        "total_cost100_c25": round(c25, 4),
        "total_cost100_c50": round(c50, 4),
    })
df_matched = pd.DataFrame(s8_matched_rows)

COHORTS_4 = ["Clean", "L2_Mod_All6", "L3_Sev_All6", "random_occlusion_L3"]
DEFERS_4 = [0, 10, 20, 30]
PROXIES_4 = ["entropy", "sigma_pred", "one_minus_maxp", "random_MC200"]
MODELS_3 = ["R34_V2_SegCORAL", "ConvNeXt_SegCORAL", "MBV3_SegOnly"]

s8_full_rows = []
recon_rows = []
for m in MODELS_3:
    for c in COHORTS_4:
        sub = get_cohort_df(model_dfs[m], c)
        los_s8, prx_s8 = per_sample_loss_and_proxies(sub, L_s8, use_b0_hard=False)
        los_05, _ = per_sample_loss_and_proxies(sub, L_05, use_b0_hard=False)
        los_10, _ = per_sample_loss_and_proxies(sub, L_10, use_b0_hard=False)
        recon_rows.append({
            "model": m, "cohort": c, "n_rows": len(sub),
            "S8_fit_cost100": round(float(los_s8.mean() * 100.0), 2),
            "half_L_script_cost100": round(float(los_05.mean() * 100.0), 2),
            "L_script_cost100": round(float(los_10.mean() * 100.0), 2),
        })
        for p_name in PROXIES_4:
            for dp in DEFERS_4:
                auto_r, cap_p, c25, c50 = eval_triage(los_s8, prx_s8, p_name, float(dp))
                s8_full_rows.append({
                    "model": m, "cohort": c, "n_rows": len(sub),
                    "lambda_FN_FP": 10, "loss_matrix": "S8_fit_uniform_tier_step",
                    "proxy": p_name, "defer_pct": dp,
                    "auto_cost100_retained": round(auto_r, 4),
                    "capture_cost_pct": round(cap_p, 4),
                    "total_cost100_c25": round(c25, 4),
                    "total_cost100_c50": round(c50, 4),
                })

df_full = pd.DataFrame(s8_full_rows)
df_recon = pd.DataFrame(recon_rows)

# Check ranking invariance across all 3 matrices at defer=0%
rank_inv = {}
for c in COHORTS_4:
    sub_r = df_recon[df_recon["cohort"] == c].copy()
    r_s8 = tuple(sub_r.sort_values(["S8_fit_cost100", "model"])["model"].tolist())
    r_05 = tuple(sub_r.sort_values(["half_L_script_cost100", "model"])["model"].tolist())
    r_10 = tuple(sub_r.sort_values(["L_script_cost100", "model"])["model"].tolist())
    rank_inv[c] = {"order_S8_fit": list(r_s8), "all_3_match": (r_s8 == r_05 == r_10)}

# Clean R34 S6 vs S3 consistency check
s3_test = df_s3[df_s3["split"] == "test"].reset_index(drop=True)
los_s3_s8, _ = per_sample_loss_and_proxies(s3_test, L_s8, use_b0_hard=False)
r34_s6_clean_s8 = float(df_recon[(df_recon["model"] == "R34_V2_SegCORAL") & (df_recon["cohort"] == "Clean")]["S8_fit_cost100"].iloc[0])

# [5/5] Save outputs strictly inside runs/images_v4/09d_s8fit_lock/
f_matched = OUT_DIR / "triage_s8fit_3arch_lam10_matched09b.csv"
f_full = OUT_DIR / "triage_s8fit_3arch_lam10_full4cohort.csv"
f_recon = OUT_DIR / "cost_utility_s8fit_vs_lscript_defer0.csv"
f_audit = OUT_DIR / "cell01_s8fit_audit.json"

df_matched.to_csv(f_matched, index=False)
df_full.to_csv(f_full, index=False)
df_recon.to_csv(f_recon, index=False)

audit_json = {
    "stage": "09d_s8fit_lock_cell01",
    "active_image_version": IMG_VER,
    "dataset_sha256": EXPECTED_DS_SHA,
    "s6_source_file": p_s6.name,
    "decisions_locked": {
        "cloud_tier": "1A_R34_V2_SegCORAL_primary__ConvNeXt_SegCORAL_challenger",
        "loss_matrix": "2B_recompute_09b_triage_under_S8_fit_uniform_tier_step",
    },
    "s8_fit_formula": "L_S8(a,y) = 0.5*max(0, a-t(y)) + 0.5*lam*max(0, t(y)-a), t(y)=min(y,2)",
    "s8_fit_lam10_matrix": L_s8.tolist(),
    "parity": {
        "s8_fit_vs_stage8_21rows_max_dB0": round(max_db0, 6),
        "s8_fit_vs_stage8_21rows_max_dM4": round(max_dm4, 6),
        "half_L_script_vs_09b_max_d_auto": round(float(par_df["d_auto"].max()), 6),
        "half_L_script_vs_09b_max_d_cap": round(float(par_df["d_cap"].max()), 6),
        "half_L_script_vs_09b_max_d_c25": round(float(par_df["d_c25"].max()), 6),
        "half_L_script_vs_09b_max_d_c50": round(float(par_df["d_c50"].max()), 6),
        "r34_clean_s3_s8fit_cost100": round(float(los_s3_s8.mean() * 100.0), 4),
        "r34_clean_s6_s8fit_cost100": r34_s6_clean_s8,
    },
    "ranking_invariance_defer0": rank_inv,
    "truth_source_v4_root_synced": truth_v4_root.exists(),
    "artifacts_written": [f.name for f in [f_matched, f_full, f_recon, f_audit]],
    "row_counts": {"matched09b": len(df_matched), "full4cohort": len(df_full), "recon": len(df_recon)},
    "t09b_cohorts": sorted(t09b_ref["cohort"].unique().tolist()),
}
with open(f_audit, "w", encoding="utf-8") as f:
    json.dump(audit_json, f, indent=2)

print("\n[5/5] Summary Tables & Saved Files")
print("  --- Defer=0% Cost Matrix Reconciliation (lam=10) ---")
print(df_recon.to_string(index=False))
print("\n  --- Ranking Invariance ---")
print(json.dumps(rank_inv, indent=2))
print("\n  --- S8_fit Triage Snapshot (defer=20%, lam=10, all 4 cohorts) ---")
snap20 = df_full[df_full["defer_pct"] == 20]
print(snap20.to_string(index=False))
print("\n  --- S8_fit Triage Snapshot (defer=30%, lam=10, random_occlusion_L3) ---")
snap30 = df_full[(df_full["defer_pct"] == 30) & (df_full["cohort"] == "random_occlusion_L3")]
print(snap30.to_string(index=False))
print(f"\n  Saved in {OUT_DIR}:")
for f in [f_matched, f_full, f_recon, f_audit]:
    print(f"    [OK] {f.name} ({f.stat().st_size} bytes)")
print(f"\n=== END_09D_CELL01 ===")


# # **`Cell 02 | Master Paper Table Lock (1A + 2B), Header Split Audit, Deep Inventory & Backup Readiness (CPU)`**

# In[3]:

# Cell 02 | Master Paper Table Lock (1A + 2B), Header Split Audit, Deep Inventory & Backup Readiness (CPU)
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score

try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists() or not any(Path("/content/drive/MyDrive").iterdir()):
        drive.mount("/content/drive")
except ImportError:
    pass

# Optional single-account light backup (metadata/CSV/JSON/PNG/PY/MD only; excludes *.pt checkpoints)
# Keep False for read-only audit first; set True only after reviewing the reported archive size.
BACKUP_LIGHT_ZIP = False

WS = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
CFG_PATH = WS / "pipeline_config.yaml"
assert CFG_PATH.exists(), f"Missing pipeline_config.yaml at {CFG_PATH}"

with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

IMG_VER = CFG["active_image_version"]
assert IMG_VER == "images_v4", f"Expected active_image_version='images_v4', got '{IMG_VER}'"

RUN_DIR = Path(CFG.get("paths", {}).get("runs_root", str(WS / "runs"))) / IMG_VER
D_S1 = RUN_DIR / "01_manifest"
D_S2 = RUN_DIR / "02_visual_models"
D_S3 = RUN_DIR / "03_calibration"
D_S4 = RUN_DIR / "04_fusion"
D_S5 = RUN_DIR / "05_final_audit"
D_S6 = RUN_DIR / "06_robustness_stress"
D_S7 = RUN_DIR / "07_backbone_ablation"
D_S8 = RUN_DIR / "08_monthly_fusion_utility"
D_S9 = RUN_DIR / "09_deploy_demo"
D_S9B = RUN_DIR / "09b_alignment_edge_cal"
OUT_DIR = RUN_DIR / "09d_s8fit_lock"
assert OUT_DIR.exists(), f"Missing {OUT_DIR} — run Cell 01 first!"

def read_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def safe_qwk(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if len(np.unique(yt)) < 2 or len(np.unique(yp)) < 2:
        return 0.0
    val = float(cohen_kappa_score(yt, yp, weights="quadratic"))
    return 0.0 if np.isnan(val) else val

print(f"=== START_09D_CELL02 | MASTER LOCK (1A + 2B) | active={IMG_VER} ===")
print(f"UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n")

# [1/5] Confirm Cell 01 Drive persistence (stat + UTC mtime)
c01_files = [
    "triage_s8fit_3arch_lam10_matched09b.csv",
    "triage_s8fit_3arch_lam10_full4cohort.csv",
    "cost_utility_s8fit_vs_lscript_defer0.csv",
    "cell01_s8fit_audit.json",
]
print("[1/5] Verifying Cell 01 Files on Drive (09d_s8fit_lock/)")
total_c01_bytes = 0
for name in c01_files:
    p = OUT_DIR / name
    assert p.exists() and p.stat().st_size > 0, f"Missing or empty Cell 01 file: {p}"
    st = p.stat()
    total_c01_bytes += st.st_size
    mt = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"  [OK] {name:42s} | {st.st_size:7d} B | {mt}")
print(f"  -> Total verified Cell 01 output: {total_c01_bytes} bytes ({total_c01_bytes/1024:.1f} KB)")

c01_audit = read_json(OUT_DIR / "cell01_s8fit_audit.json")
df_s8_full = pd.read_csv(OUT_DIR / "triage_s8fit_3arch_lam10_full4cohort.csv")
df_s8_recon = pd.read_csv(OUT_DIR / "cost_utility_s8fit_vs_lscript_defer0.csv")

# Load upstream read-only summaries & tables
s3_par = read_json(D_S3 / "calibration_params.json")
s4_sum = read_json(D_S4 / "fusion_summary.json")
s8_sum = read_json(D_S8 / "stage8_summary.json")
s9_sum = read_json(D_S9 / "stage9_summary.json")
s9b_sum = read_json(D_S9B / "stage9b_summary.json")

edge_cal = pd.read_csv(D_S9B / "edge_calibration_comparison.csv")
qc_audit = pd.read_csv(D_S9 / "qc_prefilter_audit.csv")
ts_bench = pd.read_csv(D_S9 / "torchscript_latency_benchmark.csv")
master_v1v4 = pd.read_csv(D_S9 / "master_v1_vs_v4_table.csv")

# Optional check of 09b stress_3arch_header_locked.csv
p_s9b_hdr = D_S9B / "stress_3arch_header_locked.csv"
s9b_hdr_cols = list(pd.read_csv(p_s9b_hdr, nrows=2).columns) if p_s9b_hdr.exists() else []
print(f"\n  Upstream CSV cols check:")
print(f"    edge_calibration_comparison : {list(edge_cal.columns)}")
print(f"    qc_prefilter_audit          : {list(qc_audit.columns)}")
print(f"    torchscript_latency_bench   : {list(ts_bench.columns)}")
print(f"    stress_3arch_header_locked  : {s9b_hdr_cols}")

# [2/5] Recompute full 19-condition 3-arch table directly from frozen parquets (header-locked)
print("\n[2/5] Computing 19-Condition 3-Arch Header-Locked Table (Locked Test n=97)")
s6_name = s8_sum.get("s6_source_file", "stress_per_image_preds.parquet")
parquets = {
    "R34_V2_SegCORAL": D_S6 / s6_name,
    "ConvNeXt_SegCORAL": D_S9B / "ConvNeXt_SegCORAL_stress_per_image.parquet",
    "MBV3_SegOnly": D_S9B / "MBV3_SegOnly_stress_per_image.parquet",
}
PCOLS = ["p_cal_c0", "p_cal_c1", "p_cal_c2", "p_cal_c3", "p_cal_c4"]

cond_rows = []
for model_name, pq_path in parquets.items():
    df = pd.read_parquet(pq_path)
    if "split" in df.columns:
        df = df[df["split"] == "test"].copy()
    for (cond, lv), g in df.groupby(["condition", "level"], sort=True):
        assert len(g) == 97, f"{model_name} {cond}: expected n=97, got {len(g)}"
        y = g["severity_idx"].to_numpy(dtype=int)
        y_seg = g["seg_pred_idx"].to_numpy(dtype=int)
        P = g[PCOLS].to_numpy(dtype=float)
        y_m4 = np.argmax(P, axis=1)
        p_true = np.clip(P[np.arange(len(y)), y], 1e-12, 1.0)
        nll_m4 = float(-np.log(p_true).mean())
        h_mask = (y == 0)
        hfp_seg = float(100.0 * np.mean(y_seg[h_mask] > 0))
        hfp_m4 = float(100.0 * np.mean(y_m4[h_mask] > 0))
        mae_pp = float(np.mean(np.abs(g["s_pred"].to_numpy(float) - g["s_gt"].to_numpy(float)))) if {"s_pred", "s_gt"}.issubset(g.columns) else np.nan
        dis_dice = float(g.loc[g["gt_diseased"] == 1, "lesion_dice_diseased"].mean()) if {"gt_diseased", "lesion_dice_diseased"}.issubset(g.columns) else np.nan
        cond_rows.append({
            "model": model_name,
            "condition": cond,
            "level": int(lv),
            "n_test": len(g),
            "QWK_seg": round(safe_qwk(y, y_seg), 4),
            "QWK_m4": round(safe_qwk(y, y_m4), 4),
            "NLL_m4": round(nll_m4, 4),
            "HFP_seg_pct": round(hfp_seg, 2),
            "HFP_m4_pct": round(hfp_m4, 2),
            "MAE_pp": round(mae_pp, 3) if not np.isnan(mae_pp) else np.nan,
            "DisDice": round(dis_dice, 4) if not np.isnan(dis_dice) else np.nan,
        })

df_19 = pd.DataFrame(cond_rows).sort_values(["level", "condition", "model"]).reset_index(drop=True)

# Slice means (Clean, Mean L1, Mean L2, Mean L3, All 18 Corr)
slice_rows = []
for m in ["R34_V2_SegCORAL", "ConvNeXt_SegCORAL", "MBV3_SegOnly"]:
    dm = df_19[df_19["model"] == m]
    for sname, sub in [
        ("Clean (1)", dm[dm["level"] == 0]),
        ("Mean L1 (6)", dm[dm["level"] == 1]),
        ("Mean L2 (6)", dm[dm["level"] == 2]),
        ("Mean L3 (6)", dm[dm["level"] == 3]),
        ("All 18 Corr", dm[dm["level"] > 0]),
    ]:
        slice_rows.append({
            "model": m,
            "slice": sname,
            "n_conds": len(sub),
            "QWK_seg": round(float(sub["QWK_seg"].mean()), 4),
            "QWK_m4": round(float(sub["QWK_m4"].mean()), 4),
            "QWK_m4_min": round(float(sub["QWK_m4"].min()), 4),
            "NLL_m4": round(float(sub["NLL_m4"].mean()), 4),
            "HFP_m4_pct": round(float(sub["HFP_m4_pct"].mean()), 2),
            "MAE_pp": round(float(sub["MAE_pp"].mean()), 3),
            "DisDice": round(float(sub["DisDice"].mean()), 4),
        })
df_slices = pd.DataFrame(slice_rows)
print(df_slices.to_string(index=False))

# Head-to-head 1A cloud-tier win counts on 18 corrupted conditions (R34 vs ConvNeXt_SegCORAL)
piv_q = df_19[df_19["level"] > 0].pivot(index="condition", columns="model", values="QWK_m4")
piv_n = df_19[df_19["level"] > 0].pivot(index="condition", columns="model", values="NLL_m4")
piv_h = df_19[df_19["level"] > 0].pivot(index="condition", columns="model", values="HFP_m4_pct")

def wlt(s_a, s_b, higher_better=True, tol=1e-6):
    d = (s_a - s_b) if higher_better else (s_b - s_a)
    return {"R34_win": int((d > tol).sum()), "ConvNeXt_win": int((d < -tol).sum()), "tie": int((d.abs() <= tol).sum())}

h2h_18 = {
    "QWK_m4": wlt(piv_q["R34_V2_SegCORAL"], piv_q["ConvNeXt_SegCORAL"], higher_better=True),
    "NLL_m4": wlt(piv_n["R34_V2_SegCORAL"], piv_n["ConvNeXt_SegCORAL"], higher_better=False),
    "HFP_m4_pct": wlt(piv_h["R34_V2_SegCORAL"], piv_h["ConvNeXt_SegCORAL"], higher_better=False),
}
print("\n  1A Cloud-Tier Head-to-Head on 18 Corrupted Conditions (R34 vs ConvNeXt_SegCORAL):")
print(json.dumps(h2h_18, indent=2))

# [3/5] Build Locked Master Paper Table (1A + 2B, unified S8_fit scale)
print("\n[3/5] Building Locked Master Paper Table (1A + 2B)")

def get_triage_val(model, cohort, proxy, defer_pct, col="capture_cost_pct"):
    sub = df_s8_full[
        (df_s8_full["model"] == model)
        & (df_s8_full["cohort"] == cohort)
        & (df_s8_full["proxy"] == proxy)
        & (df_s8_full["defer_pct"] == defer_pct)
    ]
    assert len(sub) == 1, f"Expected 1 triage row for {(model, cohort, proxy, defer_pct)}, got {len(sub)}"
    return float(sub[col].iloc[0])

def get_cost0(model, cohort):
    sub = df_s8_recon[(df_s8_recon["model"] == model) & (df_s8_recon["cohort"] == cohort)]
    assert len(sub) == 1
    return float(sub["S8_fit_cost100"].iloc[0])

def get_edge_row(model_tag_substr):
    mcol = [c for c in edge_cal.columns if "model" in c.lower() or "arch" in c.lower()][0]
    hits = edge_cal[edge_cal[mcol].astype(str).str.contains(model_tag_substr, case=False, na=False)]
    return hits.iloc[0].to_dict() if len(hits) > 0 else {}

er_r34 = get_edge_row("R34")
er_mbv3 = get_edge_row("MBV3_SegOnly")
er_cnx = get_edge_row("ConvNeXt_SegCORAL")

def pick_key(d: dict, candidates):
    for k in candidates:
        if k in d and pd.notna(d[k]):
            return d[k]
    return np.nan

apr_err = s8_sum.get("apr_sep_mean_abs_ratio_R2_minus_1", {})
conf_cov = s3_par.get("conformal_coverage", {})
r34_hurdle = s3_par.get("hurdle_params", {})

# Build headline triage table (S8_fit, lam=10, defer in {0, 20, 30})
df_triage_head = df_s8_full[df_s8_full["defer_pct"].isin([0, 20, 30])].copy().reset_index(drop=True)

# Master Paper Table rows (images_v4 locked values + verified v1 backfill note where applicable)
master_rows = [
    ("Dataset", "Canonical physical-leaf n (train/valid/test)", "1,108 (895/107/106)", "643 (450/96/97)", "DINOv2+CLAHE-SIFT+RANSAC (inliers>=15); SHA 0ef013a4..."),
    ("Clean Test (1A Primary)", "R34_V2_SegCORAL — M4 NLL / RPS / QWK_m4", "0.09116 / 0.00586 / 0.9912", f"{pick_key(er_r34, ['NLL_m4','nll_m4']):.5f} / {pick_key(er_r34, ['RPS','rps','RPS_m4']):.5f} / {pick_key(er_r34, ['QWK_m4','qwk_m4']):.4f}" if pd.notna(pick_key(er_r34, ['NLL_m4','nll_m4'])) else "see edge_cal", f"C_locked={r34_hurdle.get('C')}, q_hat={s3_par.get('conformal_q_hat'):.4f}"),
    ("Clean Test (1A Primary)", "R34_V2_SegCORAL — Conf90_Cov_Dis / Width_Dis_pp", "n/a / 4.154", f"{conf_cov.get('test_diseased', np.nan):.4f} / {conf_cov.get('test_mean_width_dis_pp', np.nan):.3f}", "Diseased-only 90% split-conformal (target=0.90)"),
    ("Clean Test (1A Challenger)", "ConvNeXt_SegCORAL — M4 NLL / RPS / QWK_m4", "N/A (not cal in S9b v1)", f"{pick_key(er_cnx, ['NLL_m4','nll_m4']):.5f} / {pick_key(er_cnx, ['RPS','rps','RPS_m4']):.5f} / {pick_key(er_cnx, ['QWK_m4','qwk_m4']):.4f}" if pd.notna(pick_key(er_cnx, ['NLL_m4','nll_m4'])) else "see edge_cal", "C_loo=1e6 (quasi-linear separation on valid n=96)"),
    ("Clean Test (Edge Tier)", "MBV3_SegOnly — M4 NLL / RPS / QWK_m4", "0.0806 / n/a / 0.9941", f"{pick_key(er_mbv3, ['NLL_m4','nll_m4']):.5f} / {pick_key(er_mbv3, ['RPS','rps','RPS_m4']):.5f} / {pick_key(er_mbv3, ['QWK_m4','qwk_m4']):.4f}" if pd.notna(pick_key(er_mbv3, ['NLL_m4','nll_m4'])) else "see edge_cal", "C_loo=10000.0 (at_ceiling=False); 4.59M params"),
    ("Stress 18 Corr (1A)", "R34_V2_SegCORAL — mean QWK_m4 / NLL_m4 / HFP_m4%", "0.9019 (QWK_seg) / n/a / n/a", f"{df_slices[(df_slices.model=='R34_V2_SegCORAL')&(df_slices.slice=='All 18 Corr')]['QWK_m4'].iloc[0]:.4f} / {df_slices[(df_slices.model=='R34_V2_SegCORAL')&(df_slices.slice=='All 18 Corr')]['NLL_m4'].iloc[0]:.4f} / {df_slices[(df_slices.model=='R34_V2_SegCORAL')&(df_slices.slice=='All 18 Corr')]['HFP_m4_pct'].iloc[0]:.2f}%", f"18-cond wins vs ConvNeXt: QWK {h2h_18['QWK_m4']['R34_win']}-{h2h_18['QWK_m4']['ConvNeXt_win']}-{h2h_18['QWK_m4']['tie']}"),
    ("Stress 18 Corr (1A)", "ConvNeXt_SegCORAL — mean QWK_m4 / NLL_m4 / HFP_m4%", "N/A", f"{df_slices[(df_slices.model=='ConvNeXt_SegCORAL')&(df_slices.slice=='All 18 Corr')]['QWK_m4'].iloc[0]:.4f} / {df_slices[(df_slices.model=='ConvNeXt_SegCORAL')&(df_slices.slice=='All 18 Corr')]['NLL_m4'].iloc[0]:.4f} / {df_slices[(df_slices.model=='ConvNeXt_SegCORAL')&(df_slices.slice=='All 18 Corr')]['HFP_m4_pct'].iloc[0]:.2f}%", "Best global mean & lighting/color shift (WB_L3, glare_L3)"),
    ("Stress 18 Corr (Edge)", "MBV3_SegOnly — mean QWK_m4 / NLL_m4 / HFP_m4%", "N/A", f"{df_slices[(df_slices.model=='MBV3_SegOnly')&(df_slices.slice=='All 18 Corr')]['QWK_m4'].iloc[0]:.4f} / {df_slices[(df_slices.model=='MBV3_SegOnly')&(df_slices.slice=='All 18 Corr')]['NLL_m4'].iloc[0]:.4f} / {df_slices[(df_slices.model=='MBV3_SegOnly')&(df_slices.slice=='All 18 Corr')]['HFP_m4_pct'].iloc[0]:.2f}%", "Collapses on gaussian_blur_L3 (QWK_m4=0.0000)"),
    ("Fusion (Stage 4)", "P99 action flip rate (all / healthy, gamma=1.5)", "3.77% / n/a", f"{s4_sum.get('p99_flip_all_pct', np.nan):.2f}% / {s4_sum.get('p99_flip_healthy_pct', np.nan):.2f}%", f"matched dNLL={s4_sum.get('test_matched_gamma15_dNLL')}; adv dNLL={s4_sum.get('test_adversarial_gamma15_dNLL')}"),
    ("Monthly Prior (Stage 8)", "Apr-Sep mean |ratio(R2)-1| (Aligned vs Static)", "0.1428 vs 0.5905", f"{apr_err.get('Monthly_Aligned_meanP', np.nan):.6f} vs {apr_err.get('Static_AllYear', np.nan):.6f}", f"Seasonal={apr_err.get('Seasonal_AprSep', np.nan):.6f}; y_cls={apr_err.get('Monthly_y_cls', np.nan):.6f}"),
    ("Cost100 S8_fit (2B, lam=10, d=0%)", "Clean / L2 / L3 / Occ_L3 — R34_V2_SegCORAL", "not directly comparable (v1)", f"{get_cost0('R34_V2_SegCORAL','Clean'):.2f} / {get_cost0('R34_V2_SegCORAL','L2_Mod_All6'):.2f} / {get_cost0('R34_V2_SegCORAL','L3_Sev_All6'):.2f} / {get_cost0('R34_V2_SegCORAL','random_occlusion_L3'):.2f}", "Uniform tier-step S8_fit (single unified scale)"),
    ("Cost100 S8_fit (2B, lam=10, d=0%)", "Clean / L2 / L3 / Occ_L3 — ConvNeXt_SegCORAL", "N/A", f"{get_cost0('ConvNeXt_SegCORAL','Clean'):.2f} / {get_cost0('ConvNeXt_SegCORAL','L2_Mod_All6'):.2f} / {get_cost0('ConvNeXt_SegCORAL','L3_Sev_All6'):.2f} / {get_cost0('ConvNeXt_SegCORAL','random_occlusion_L3'):.2f}", "Uniform tier-step S8_fit (rank #1 across all 4 cohorts)"),
    ("Cost100 S8_fit (2B, lam=10, d=0%)", "Clean / L2 / L3 / Occ_L3 — MBV3_SegOnly", "N/A", f"{get_cost0('MBV3_SegOnly','Clean'):.2f} / {get_cost0('MBV3_SegOnly','L2_Mod_All6'):.2f} / {get_cost0('MBV3_SegOnly','L3_Sev_All6'):.2f} / {get_cost0('MBV3_SegOnly','random_occlusion_L3'):.2f}", "Uniform tier-step S8_fit (ranking 100% invariant)"),
    ("Triage S8_fit (2B, d=20%, Occ_L3)", "Capture% (ent / 1-maxp / sigma / randMC200) — R34", "N/A", f"{get_triage_val('R34_V2_SegCORAL','random_occlusion_L3','entropy',20):.2f}% / {get_triage_val('R34_V2_SegCORAL','random_occlusion_L3','one_minus_maxp',20):.2f}% / {get_triage_val('R34_V2_SegCORAL','random_occlusion_L3','sigma_pred',20):.2f}% / {get_triage_val('R34_V2_SegCORAL','random_occlusion_L3','random_MC200',20):.2f}%", "Overconfident silent failure under severe occlusion"),
    ("Triage S8_fit (2B, d=20%, Occ_L3)", "Capture% (ent / 1-maxp / sigma / randMC200) — ConvNeXt", "N/A", f"{get_triage_val('ConvNeXt_SegCORAL','random_occlusion_L3','entropy',20):.2f}% / {get_triage_val('ConvNeXt_SegCORAL','random_occlusion_L3','one_minus_maxp',20):.2f}% / {get_triage_val('ConvNeXt_SegCORAL','random_occlusion_L3','sigma_pred',20):.2f}% / {get_triage_val('ConvNeXt_SegCORAL','random_occlusion_L3','random_MC200',20):.2f}%", "L2_Mod_All6 1-maxp=33.33% vs rand=18.28%"),
    ("Triage S8_fit (2B, d=20%, Occ_L3)", "Capture% (ent / 1-maxp / sigma / randMC200) — MBV3", "N/A", f"{get_triage_val('MBV3_SegOnly','random_occlusion_L3','entropy',20):.2f}% / {get_triage_val('MBV3_SegOnly','random_occlusion_L3','one_minus_maxp',20):.2f}% / {get_triage_val('MBV3_SegOnly','random_occlusion_L3','sigma_pred',20):.2f}% / {get_triage_val('MBV3_SegOnly','random_occlusion_L3','random_MC200',20):.2f}%", "sigma_pred captures 0.00% under Occ_L3"),
]

df_master = pd.DataFrame(master_rows, columns=["Domain", "Metric", "images_v1_historical", "images_v4_locked", "Notes"])
print(df_master[["Domain", "Metric", "images_v4_locked"]].to_string(index=False))

# [4/5] Deep inventory of model checkpoints, MBV3 stress cache & backup size audit
print("\n[4/5] Deep Inventory & Single-Account Backup Readiness Audit")
def dir_stats(root: Path):
    n_files, total_b, no_pt_b = 0, 0, 0
    for p in root.rglob("*"):
        if p.is_file():
            sz = p.stat().st_size
            n_files += 1
            total_b += sz
            if p.suffix.lower() not in {".pt", ".pth"}:
                no_pt_b += sz
    return n_files, total_b, no_pt_b

inv_dirs = {
    "02_visual_models/models": D_S2 / "models",
    "07_backbone_ablation/models": D_S7 / "models",
    "09b/stress_cache/MBV3_SegOnly": D_S9B / "stress_cache" / "MBV3_SegOnly",
    "09b/stress_cache/ConvNeXt_SegCORAL": D_S9B / "stress_cache" / "ConvNeXt_SegCORAL",
}
inv_report = {}
for label, dp in inv_dirs.items():
    if not dp.exists():
        inv_report[label] = {"exists": False}
        print(f"  [MISSING] {label}")
        continue
    if "models" in label:
        subdirs = sorted([x for x in dp.iterdir() if x.is_dir()])
        ok_runs = 0
        details = {}
        for sd in subdirs:
            has = {fn: (sd / fn).exists() for fn in ["best.pt", "done.json", "history.csv"]}
            if all(has.values()):
                ok_runs += 1
            details[sd.name] = has
        inv_report[label] = {"n_subdirs": len(subdirs), "complete_runs": ok_runs, "details": details}
        print(f"  [OK] {label:36s}: {ok_runs}/{len(subdirs)} runs complete (best.pt + done.json + history.csv)")
    else:
        pqs = sorted(dp.glob("*.parquet"))
        inv_report[label] = {"n_parquet": len(pqs)}
        print(f"  [OK] {label:36s}: {len(pqs)} parquet cache files")

print("\n  Folder sizes under runs/images_v4/ (+ frozen_sensor & data_registry/images_v4):")
grand_all, grand_light = 0, 0
size_table = []
for dp in [WS / "frozen_sensor", WS / "data_registry" / "images_v4", *sorted(RUN_DIR.iterdir())]:
    if dp.is_dir():
        nf, tb, lb = dir_stats(dp)
        if dp.is_relative_to(RUN_DIR):
            grand_all += tb
            grand_light += lb
        size_table.append({"folder": str(dp.relative_to(WS)), "files": nf, "total_MB": round(tb/1e6, 2), "no_pt_MB": round(lb/1e6, 2)})
df_sizes = pd.DataFrame(size_table)
print(df_sizes.to_string(index=False))
disk_local = shutil.disk_usage("/content")
print(f"  runs/images_v4 TOTAL = {grand_all/1e6:.2f} MB ({grand_all/1e9:.2f} GB) | excl *.pt/.pth = {grand_light/1e6:.2f} MB")
print(f"  Colab /content free disk = {disk_local.free/1e9:.2f} GB")

# Optional lightweight zip backup (runs only when BACKUP_LIGHT_ZIP=True)
zip_written = None
if BACKUP_LIGHT_ZIP:
    bdir = WS / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d")
    zpath = bdir / f"images_v4_light_artifacts_{ts}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base in [WS / "pipeline_config.yaml", WS / "frozen_sensor", RUN_DIR]:
            if base.is_file():
                zf.write(base, arcname=str(base.relative_to(WS)))
            else:
                for p in sorted(base.rglob("*")):
                    if p.is_file() and p.suffix.lower() not in {".pt", ".pth"}:
                        zf.write(p, arcname=str(p.relative_to(WS)))
    zip_written = {"path": str(zpath), "size_MB": round(zpath.stat().st_size / 1e6, 2)}
    print(f"  [BACKUP CREATED] {zpath} ({zip_written['size_MB']} MB)")
else:
    print("  [BACKUP SKIPPED] BACKUP_LIGHT_ZIP=False (review sizes above; flip True to create single-account zip)")

# [5/5] Save Cell 02 deliverables strictly inside runs/images_v4/09d_s8fit_lock/
f_master = OUT_DIR / "master_paper_table_1A_2B.csv"
f_19 = OUT_DIR / "table_19cond_3arch_header_locked.csv"
f_slices = OUT_DIR / "table_19cond_slices_3arch.csv"
f_triage = OUT_DIR / "table_triage_s8fit_headline.csv"
f_sizes = OUT_DIR / "workspace_sizes_audit.csv"
f_hdr = OUT_DIR / "header_split_audit_09d.json"

df_master.to_csv(f_master, index=False)
df_19.to_csv(f_19, index=False)
df_slices.to_csv(f_slices, index=False)
df_triage_head.to_csv(f_triage, index=False)
df_sizes.to_csv(f_sizes, index=False)

hdr_audit = {
    "stage": "09d_s8fit_lock_cell02",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "dataset_sha256": c01_audit["dataset_sha256"],
    "decisions_locked": c01_audit["decisions_locked"],
    "header_split_rules": {
        "cost_matrix_unified": "S8_fit uniform tier-step ONLY across primary paper tables (no blending with 0.5*L_script)",
        "qwk_headers": "Report QWK_seg and QWK_m4 in separate columns (never merge)",
        "conformal_width_headers": "Report Conf90_Width_Dis_pp (diseased-only) separately from Conf90_Width_All_pp",
        "hurdle_C_1e6_note": "R34 refit, MBV3_SegCORAL, ConvNeXt_SegOnly/SegCORAL hit C=1e6 due to valid (n=96) quasi-linear separability on logit(lesion_max_prob_in_leaf); locked Stage 3 R34 keeps C=300.0 (max|dP|=2.864e-09).",
    },
    "h2h_18corr_R34_vs_ConvNeXt_SegCORAL": h2h_18,
    "deep_inventory": inv_report,
    "runs_images_v4_total_MB": round(grand_all / 1e6, 2),
    "runs_images_v4_no_pt_MB": round(grand_light / 1e6, 2),
    "light_zip_backup": zip_written,
    "truth_source_v4_root_synced": (WS / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md").exists(),
    "artifacts_written_cell02": [f.name for f in [f_master, f_19, f_slices, f_triage, f_sizes, f_hdr]],
}
with open(f_hdr, "w", encoding="utf-8") as f:
    json.dump(hdr_audit, f, indent=2)

print(f"\n[5/5] Saved in {OUT_DIR}:")
for f in [f_master, f_19, f_slices, f_triage, f_sizes, f_hdr]:
    print(f"  [OK] {f.name:40s} ({f.stat().st_size} bytes)")
print(f"\n=== END_09D_CELL02 ===")


# In[4]:

from pathlib import Path

root = Path("/content/drive/MyDrive/2nd Phase PLB Workspace/runs/images_v4/07_backbone_ablation")
runs = sorted(p for p in (root / "models").iterdir() if p.is_dir())
ok = sum((r / "best.pt").exists() and (r / "done.json").exists() and (r / "preds_4xtta.parquet").exists() for r in runs)
print(f"07_backbone_ablation (best.pt + done.json + preds_4xtta.parquet): {ok}/{len(runs)}")

non_pt = sorted(
    ((p.stat().st_size / 1e6, str(p.relative_to(root))) for p in root.rglob("*") if p.is_file() and p.suffix not in (".pt", ".pth")),
    reverse=True,
)
print(f"Non-.pt/.pth files: {len(non_pt)} | Total: {sum(s for s, _ in non_pt):.2f} MB")
for sz, rel in non_pt[:15]:
    print(f"  {sz:7.2f} MB | {rel}")


# # **`CELL 03 | TRUTH SOURCE SYNC & ORGANIZED FULL SHA-256 LOCK ARCHIVE (CPU)`**

# In[5]:

# === CELL 03 | TRUTH SOURCE SYNC & ORGANIZED FULL SHA-256 LOCK ARCHIVE (CPU) ===
import csv
import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# ---------------- CONFIG ----------------
ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
ACTIVE_VER = "images_v4"
EXPECTED_DS_SHA = "0ef013a4b62aa80dfbd23d1558530eb736cfb2eba326c5a6eae18b9f222413f5"

RUN_FULL_ARCHIVE = True          # Keeps ALL .pt, .ts.pt, .npz, data_registry/images_v4, frozen_sensor, Script
STAMP = datetime.now(timezone.utc).strftime("%Y-%m-%d")
UTC_NOW = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
LOCK_NAME = f"{ACTIVE_VER}_master_lock_{STAMP}"

RUNS_V4 = ROOT / "runs" / ACTIVE_VER
D_01 = RUNS_V4 / "01_manifest"
D_02 = RUNS_V4 / "02_visual_models"
D_03 = RUNS_V4 / "03_calibration"
D_04 = RUNS_V4 / "04_fusion"
D_07 = RUNS_V4 / "07_backbone_ablation"
D_08 = RUNS_V4 / "08_monthly_fusion_utility"
D_09 = RUNS_V4 / "09_deploy_demo"
D_09B = RUNS_V4 / "09b_alignment_edge_cal"
D_09D = RUNS_V4 / "09d_s8fit_lock"
D_REG = ROOT / "data_registry" / ACTIVE_VER
D_SENSOR = ROOT / "frozen_sensor"
D_SCRIPT = ROOT / "Script"

TRUTH_ROOT_PATH = ROOT / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md"
TRUTH_SNAP_PATH = D_09D / "truth_source_snapshot_09d.md"
AUDIT_OUT_PATH = D_09D / "cell03_lock_audit.json"

ARCHIVE_ROOT = ROOT / "archive_locks" / LOCK_NAME
STAGE_DIR = Path("/content/_lock_stage") / LOCK_NAME

assert ROOT.exists(), f"Google Drive workspace not mounted or missing: {ROOT}"
assert D_09D.exists(), f"Missing 09d_s8fit_lock folder (run Cell 01 & Cell 02 first): {D_09D}"

print(f"=== START_09D_CELL03 | ORGANIZED TRUTH LOCK & FULL ARCHIVE | {UTC_NOW} ===")
print(f"Workspace : {ROOT}")
print(f"Lock Dir  : {ARCHIVE_ROOT}")

# ---------------- HELPERS ----------------
def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        vals = [("" if pd.isna(v) else str(v)).replace("|", "\\|").replace("\n", " ") for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)

def atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)

def atomic_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copy2(src, tmp)
    assert tmp.stat().st_size == src.stat().st_size, f"Copy size mismatch: {src} -> {tmp}"
    os.replace(tmp, dest)

def is_skipped_path(p: Path) -> bool:
    if "__pycache__" in p.parts:
        return True
    if p.suffix in (".pyc", ".pyo", ".tmp"):
        return True
    if p.name in (".DS_Store", "Thumbs.db"):
        return True
    return False

STORE_EXTS = {".pt", ".pth", ".npz", ".tar", ".gz", ".zip", ".png", ".jpg", ".jpeg", ".parquet", ".bz2", ".xz", ".7z"}

def compress_mode(p: Path) -> int:
    name_l = p.name.lower()
    if name_l.endswith(".ts.pt") or p.suffix.lower() in STORE_EXTS:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED

# ---------------- [1/5] READ-ONLY INTEGRITY & MODEL CHECK ----------------
print("\n[1/5] Read-only integrity & completion audit ...")

bundle_meta = read_json(D_REG / "bundle_manifest.json") if (D_REG / "bundle_manifest.json").exists() else {}
s1_audit = read_json(D_01 / "audit_report.json") if (D_01 / "audit_report.json").exists() else {}
s2_win = read_json(D_02 / "winner_info.json") if (D_02 / "winner_info.json").exists() else {}
s3_cal = read_json(D_03 / "calibration_params.json") if (D_03 / "calibration_params.json").exists() else {}
s4_fus = read_json(D_04 / "fusion_summary.json") if (D_04 / "fusion_summary.json").exists() else {}
s8_sum = read_json(D_08 / "stage8_summary.json") if (D_08 / "stage8_summary.json").exists() else {}
s9_sum = read_json(D_09 / "stage9_summary.json") if (D_09 / "stage9_summary.json").exists() else {}
s9b_sum = read_json(D_09B / "stage9b_summary.json") if (D_09B / "stage9b_summary.json").exists() else {}
c01_aud = read_json(D_09D / "cell01_s8fit_audit.json")
hdr_aud = read_json(D_09D / "header_split_audit_09d.json")

# Cross-verify dataset_sha256 pointers across primary sealed summaries
sha_checks = {
    "S1_audit": s1_audit.get("dataset_sha256"),
    "S2_winner": s2_win.get("dataset_sha256"),
    "S3_cal": s3_cal.get("dataset_sha256"),
    "S4_fusion": s4_fus.get("dataset_sha256"),
    "S8_upstream_S3": (s8_sum.get("upstream_hashes") or {}).get("S3") or (s8_sum.get("upstream_hashes") or {}).get("s3"),
    "S8_upstream_S4": (s8_sum.get("upstream_hashes") or {}).get("S4") or (s8_sum.get("upstream_hashes") or {}).get("s4"),
    "S8_upstream_S6": (s8_sum.get("upstream_hashes") or {}).get("S6") or (s8_sum.get("upstream_hashes") or {}).get("s6"),
    "S9_deploy": s9_sum.get("dataset_sha256"),
    "S9b_edge_cal": s9b_sum.get("dataset_sha256"),
}
non_null_shas = sorted({v for v in sha_checks.values() if v})
print(f"  Direct SHA pointers checked: {sum(v is not None for v in sha_checks.values())}/{len(sha_checks)} non-null | unique={len(non_null_shas)}")
assert non_null_shas == [EXPECTED_DS_SHA], f"SHA mismatch! Got: {sha_checks}"
if "S8_sensor_sha" not in sha_checks:
    sensor_sha = s8_sum.get("sensor_parquet_sha256", "unknown")

# Corrected completion checks (fixes Cell 02's history.csv false alarm on Stage 7)
s2_runs = sorted(p for p in (D_02 / "models").iterdir() if p.is_dir())
s2_ok = sum((r / "best.pt").exists() and (r / "done.json").exists() and (r / "history.csv").exists() for r in s2_runs)

s7_runs = sorted(p for p in (D_07 / "models").iterdir() if p.is_dir())
s7_ok = sum((r / "best.pt").exists() and (r / "done.json").exists() and (r / "preds_4xtta.parquet").exists() for r in s7_runs)
s7_npz_ok = sum((r / "probs_4xtta_valtest.npz").exists() for r in s7_runs)

ts_files = sorted((D_09 / "models_ts").glob("*.ts.pt")) if (D_09 / "models_ts").exists() else []
mbv3_sc = sorted((D_09B / "stress_cache" / "MBV3_SegOnly").glob("*.parquet"))
cnx_sc = sorted((D_09B / "stress_cache" / "ConvNeXt_SegCORAL").glob("*.parquet"))

print(f"  [OK] 02_visual_models/models (best.pt + done.json + history.csv)            : {s2_ok}/{len(s2_runs)}")
print(f"  [OK] 07_backbone_ablation/models (best.pt + done.json + preds_4xtta.parquet): {s7_ok}/{len(s7_runs)}")
print(f"  [OK] 07_backbone_ablation/models (probs_4xtta_valtest.npz caches)           : {s7_npz_ok}/{len(s7_runs)}")
print(f"  [OK] 09_deploy_demo/models_ts (*.ts.pt)                                     : {len(ts_files)}")
print(f"  [OK] 09b stress_cache (MBV3 / ConvNeXt parquets)                            : {len(mbv3_sc)} / {len(cnx_sc)}")

assert s2_ok == len(s2_runs) == 4, f"Incomplete Stage 2 runs: {s2_ok}/{len(s2_runs)}"
assert s7_ok == len(s7_runs) == 12, f"Incomplete Stage 7 runs: {s7_ok}/{len(s7_runs)}"
assert s7_npz_ok == 12, f"Missing Stage 7 npz caches: {s7_npz_ok}/12"
assert len(ts_files) == 5, f"Expected 5 TorchScript exports, found {len(ts_files)}"
assert len(mbv3_sc) == 19 and len(cnx_sc) == 19, "Expected 19 stress cache parquets per architecture"

# Load locked tables (all strings preserved verbatim to avoid rounding drift)
df_master = pd.read_csv(D_09D / "master_paper_table_1A_2B.csv", dtype=str)
df_slices = pd.read_csv(D_09D / "table_19cond_slices_3arch.csv", dtype=str)
df_cost0 = pd.read_csv(D_09D / "cost_utility_s8fit_vs_lscript_defer0.csv", dtype=str)
df_edge_cal = pd.read_csv(D_09B / "edge_calibration_comparison.csv", dtype=str)
df_qc = pd.read_csv(D_09 / "qc_prefilter_audit.csv", dtype=str)
df_bench = pd.read_csv(D_09 / "torchscript_latency_benchmark.csv", dtype=str)
df_sizes = pd.read_csv(D_09D / "workspace_sizes_audit.csv", dtype=str)

# Keep only Clean + L3 rows for concise QC table inside the Truth Source
df_qc_key = df_qc[df_qc["condition"].astype(str).isin(["clean"]) | df_qc["level"].astype(str).isin(["L3"])].copy()

# Load 2B triage d=20% Occ_L3 subset dynamically if columns match
df_tri_head = pd.read_csv(D_09D / "table_triage_s8fit_headline.csv", dtype=str)
tri_d20_occ = df_tri_head.copy()
if {"defer_pct", "cohort"}.issubset(tri_d20_occ.columns):
    tri_d20_occ = tri_d20_occ[
        tri_d20_occ["defer_pct"].astype(str).str.startswith("20")
        & tri_d20_occ["cohort"].astype(str).str.contains("occlusion_L3", case=False, na=False)
    ].copy()

# ---------------- [2/5] BUILD DYNAMIC TRUTH SOURCE MARKDOWN ----------------
print("\n[2/5] Building TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md from locked files ...")

bundle_sha = bundle_meta.get("bundle_sha256") or bundle_meta.get("dataset_tar_sha256") or bundle_meta.get("sha256") or "see data_registry/images_v4/bundle_manifest.json"
r34_locked = {
    "winner_calibrator": s3_cal.get("winner_calibrator"),
    "hurdle_params": s3_cal.get("hurdle_params"),
    "cond_theta_raw": s3_cal.get("cond_theta_raw"),
    "conformal_q_hat": s3_cal.get("conformal_q_hat"),
    "conformal_coverage": s3_cal.get("conformal_coverage"),
}

md_parts = [
    "# TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md",
    "",
    f"> **Generated Automatically (Zero Manual Transcription):** `{UTC_NOW}` by `09d_s8fit_lock / Cell 03`",
    f"> **Companion Historical Baseline:** `TRUTH_SOURCE_PLB_PHASE2.md` (pre-dedup `images_v1`, `n=1,108`, test `n=106`)",
    f"> **Active Workspace Root:** `{ROOT}` *(primary owner: `yahiya.agent@gmail.com`)*",
    f"> **Active Image Version:** `{ACTIVE_VER}` | **Lock Archive:** `archive_locks/{LOCK_NAME}/`",
    "",
    "---",
    "",
    "## 1. Provenance, Dataset Seal & Completion Audit",
    "",
    f"* **Canonical Dataset (`images_v4`):** `data_registry/images_v4/dataset.tar` (lineage: `images_v1` `1,108` → `images_v2` `742` → `images_v3` `730` → **`images_v4` `643`**).",
    f"* **Dedup Rule:** `v3_hybrid_d4_tex_iou` OR (`DINOv2-ViT-S/14` 8× D4 Top-25 `cos>=0.85` + `CLAHE-SIFT` + Homography RANSAC `inliers>=15`; `104/104` verified same-class edges merged, `CROSS_CLS_FP=0`, `remaining_sift_edges=0`).",
    "* **Canonical Split (seed=42, group-stratified 70/15/15):** `train=450`, `valid=96`, `test=97` (`C0=195`, `C1=160`, `C2=131`, `C3=79`, `C4+=78`).",
    f"* **Bundle Archive SHA-256 (`dataset.tar`):** `{bundle_sha}`",
    f"* **Manifest / Cross-Stage `dataset_sha256` (S1–S9b):** `{EXPECTED_DS_SHA}` *(12/12 verified in Cell 01; {sum(v is not None for v in sha_checks.values())}/{len(sha_checks)} directly re-checked in Cell 03)*",
    f"* **Sensor Parquet SHA-256:** `{sensor_sha}`",
    "* **Artifact Verification (Corrected Stage 7 Contract):**",
    f"  * `02_visual_models/models`: **{s2_ok}/{len(s2_runs)}** complete (`best.pt + done.json + history.csv`)",
    f"  * `07_backbone_ablation/models`: **{s7_ok}/{len(s7_runs)}** complete (`best.pt + done.json + preds_4xtta.parquet`) — *note: Cell 02 printed `0/12` only because it checked for `history.csv` instead of `preds_4xtta.parquet`.*",
    f"  * `07_backbone_ablation/models` cached 4× TTA prob arrays (`probs_4xtta_valtest.npz`): **{s7_npz_ok}/{len(s7_runs)}** (`341.29 MB` total; retained for zero-GPU eval/ensemble rebuild).",
    f"  * `09_deploy_demo/models_ts`: **{len(ts_files)}** TorchScript FP32 `.ts.pt` models (`onnx_exported=false`).",
    f"  * `09b_alignment_edge_cal/stress_cache`: **{len(mbv3_sc)}** `MBV3_SegOnly` + **{len(cnx_sc)}** `ConvNeXt_SegCORAL` parquet files.",
    "",
    "---",
    "",
    "## 2. Locked Master Paper Table (1A + 2B)",
    "",
    df_to_md(df_master),
    "",
    "---",
    "",
    "## 3. Clean Test Calibration Comparison (Locked Test `n=97`, Stage 9b)",
    "",
    df_to_md(df_edge_cal),
    "",
    "### Locked Stage 3 `R34_V2_SegCORAL` Parameters (Primary Calibration Reference)",
    "```json",
    json.dumps(r34_locked, indent=2),
    "```",
    "",
    "---",
    "",
    "## 4. 1A — 19-Condition 3-Architecture Stress Slices & Header-Split Audit",
    "",
    df_to_md(df_slices),
    "",
    "### `header_split_audit_09d.json` (verbatim from Cell 02)",
    "```json",
    json.dumps(hdr_aud, indent=2),
    "```",
    "",
    "---",
    "",
    "## 5. 2B — Uniform `S8_fit` Cost Matrix Reconciliation & Triage (`lam=10`)",
    "",
    "### `cost_utility_s8fit_vs_lscript_defer0.csv`",
    df_to_md(df_cost0),
    "",
    "### `table_triage_s8fit_headline.csv` (Clean/Occ_L3 `defer=20%` slice if present, else full headline)",
    df_to_md(tri_d20_occ if len(tri_d20_occ) else df_tri_head),
    "",
    "### `cell01_s8fit_audit.json` (verbatim from Cell 01)",
    "```json",
    json.dumps(c01_aud, indent=2),
    "```",
    "",
    "---",
    "",
    "## 6. Deployment Benchmarks & Leaf-Masked Shadow QC Audit",
    "",
    "### TorchScript FP32 Latency (`09_deploy_demo/torchscript_latency_benchmark.csv`)",
    df_to_md(df_bench),
    "",
    "### Pre-Filter QC Audit — Clean & L3 (`09_deploy_demo/qc_prefilter_audit.csv`)",
    df_to_md(df_qc_key),
    "",
    "---",
    "",
    "## 7. Workspace Folder Sizes (`workspace_sizes_audit.csv`)",
    "",
    df_to_md(df_sizes),
    "",
    "---",
    "",
    "## 8. Key Interpretation Notes, Caveats & Immutability Rules",
    "",
    "* **Primary References:** Use `03_calibration/` and `09b_alignment_edge_cal/` (NOT `09c_polish_audit/`) as primary M4 calibration/parity references (`r34_m4_parity` `max|dP|=2.86e-09`, `s6_clean_vs_s3` `mean|dP|=3.48e-05`, explaining `0.13901` vs `0.1389`).",
    "* **Header Lock Rule:** Always distinguish `QWK_seg` (Stage 6 raw segmentation severity) vs `QWK_m4` (calibrated M4), and `Conf90_Width_Dis_pp` vs `Conf90_Width_All_pp`.",
    "* **Hurdle `C=1e6` Ceiling:** Expected quasi-linear separability on `valid (n=96)` for `logit(lesion_max_prob_in_leaf)` (`MBV3_SegCORAL`, `ConvNeXt_SegOnly`, `ConvNeXt_SegCORAL`, and Stage 9b `R34` refit). Locked Stage 3 `R34` keeps `C=300.0`; `MBV3_SegOnly` resolves `images_v1`'s `C=100` ceiling (`C_loo=10000.0`, `at_ceiling=False`).",
    "* **Clean-Image Framing & Conformal Coverage:** Report `MBV3_SegOnly` as *matching* larger backbones on clean inputs (all 5 paired bootstrap 95% CIs overlap `0.0`). Flag its diseased test finite-sample under-coverage (`0.8507`, `57/67` vs `90%` nominal).",
    "* **1A Cloud-Tier Trade-off (`R34_V2_SegCORAL` vs `ConvNeXt_SegCORAL`):** Report both mean corruption performance (favors `ConvNeXt_SegCORAL`: `QWK_m4 0.9287 vs 0.9176`, `NLL_m4 0.6637 vs 0.8743`, `DisDice 0.8301 vs 0.7848`) AND per-condition wins / worst-case floor / healthy FP rate (favors `R34_V2_SegCORAL`: `QWK_m4 11–7`, `NLL_m4 10–8`, `HFP_m4 9–4–5`, `min QWK_m4 0.5050 vs 0.4475`, `HFP_m4% 4.26% vs 13.15%`).",
    "* **2B Triage Finding (`S8_fit`, `lam=10`):** Report honestly that under the locked `S8_fit` cost matrix at `d=20%`, `Occ_L3`, uncertainty proxies (`entropy`, `1-maxp`, `sigma_pred`) underperform `random_MC200` across all 3 architectures (no cherry-picking).",
    "* **Immutability:** Never overwrite `frozen_sensor/`, `data_registry/`, `runs/images_v1/`, or sealed `runs/images_v4/01_* .. 09c_*`. All post-lock manuscript scripts/tables belong in a new sibling directory (e.g., `runs/images_v4/10_manuscript_draft/` or `manuscript_working/`).",
    "* **Multi-Account Ownership Hygiene:** Live Drive ownership under `runs/images_v4/` spanned 3 accounts (`yahiya.agent@gmail.com`, `abm.yahiya.68@gmail.com`, `abm.yahiya.67@gmail.com`). Running Cell 03 under `yahiya.agent@gmail.com` consolidates a complete SHA-256-verified copy inside `archive_locks/`.",
    "",
]

truth_md = "\n".join(md_parts)

# Backup existing root Truth Source before updating (never blindly overwrite)
if TRUTH_ROOT_PATH.exists():
    bak_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bak_path = TRUTH_ROOT_PATH.with_name(f"{TRUTH_ROOT_PATH.name}.bak_{bak_ts}")
    atomic_copy(TRUTH_ROOT_PATH, bak_path)
    print(f"  Backed up previous root Truth Source -> {bak_path.name}")

atomic_write_text(TRUTH_SNAP_PATH, truth_md)
atomic_write_text(TRUTH_ROOT_PATH, truth_md)
truth_sha = sha256_file(TRUTH_ROOT_PATH)
assert truth_sha == sha256_file(TRUTH_SNAP_PATH), "Root vs snapshot Truth Source SHA mismatch!"
print(f"  [OK] Synced Truth Source -> {TRUTH_ROOT_PATH} ({len(truth_md.encode('utf-8')):,} B | sha256={truth_sha[:16]}...)")
print(f"  [OK] Saved snapshot      -> {TRUTH_SNAP_PATH}")

# ---------------- [3/5] BUILD ORGANIZED FILE PLAN (NOTHING DROPPED) ----------------
archive_summary = {"skipped": not RUN_FULL_ARCHIVE}

if RUN_FULL_ARCHIVE:
    print("\n[3/5] Indexing complete images_v4 file set for 3 organized bundles ...")
    bundles = {
        "01_contracts_scripts_and_results.zip": [],
        "02_stage7_tta_prob_caches_npz.zip": [],
        "03_checkpoints_and_torchscript.zip": [],
    }

    def add_item(bundle_name: str, category: str, abs_path: Path, arcname: str) -> None:
        bundles[bundle_name].append((category, abs_path, arcname.replace("\\", "/")))

    # Root control docs & configs (explicitly excluding giant legacy root zips/datasets)
    root_control_names = [
        "pipeline_config.yaml",
        "PIPELINE_PLAN.md",
        "TRUTH_SOURCE_PLB_PHASE2.md",
        "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md",
        "V2_HANDOFF_AUDIT_PATCH_AND_REMAINING_CHECKLIST.md",
    ]
    seen_root = set()
    for nm in root_control_names:
        p = ROOT / nm
        if p.exists() and p.is_file():
            add_item("01_contracts_scripts_and_results.zip", "root_control", p, f"root_control/{p.name}")
            seen_root.add(p.name)
    for p in sorted(ROOT.glob("pipeline_config.yaml.bak_*")):
        if p.is_file() and p.name not in seen_root:
            add_item("01_contracts_scripts_and_results.zip", "root_control_bak", p, f"root_control/{p.name}")

    # Script/
    if D_SCRIPT.exists():
        for p in sorted(D_SCRIPT.rglob("*")):
            if p.is_file() and not is_skipped_path(p):
                add_item("01_contracts_scripts_and_results.zip", "scripts", p, f"Script/{p.relative_to(D_SCRIPT)}")

    # frozen_sensor/
    assert D_SENSOR.exists(), f"Missing {D_SENSOR}"
    for p in sorted(D_SENSOR.rglob("*")):
        if p.is_file() and not is_skipped_path(p):
            add_item("01_contracts_scripts_and_results.zip", "frozen_sensor", p, f"frozen_sensor/{p.relative_to(D_SENSOR)}")

    # data_registry/images_v4/
    assert D_REG.exists(), f"Missing {D_REG}"
    for p in sorted(D_REG.rglob("*")):
        if p.is_file() and not is_skipped_path(p):
            add_item("01_contracts_scripts_and_results.zip", "data_registry_v4", p, f"data_registry/{ACTIVE_VER}/{p.relative_to(D_REG)}")

    # runs/images_v4/ — partition cleanly across the 3 bundles (ZERO files dropped)
    for p in sorted(RUNS_V4.rglob("*")):
        if not p.is_file() or is_skipped_path(p):
            continue
        rel = p.relative_to(RUNS_V4)
        arc = f"runs/{ACTIVE_VER}/{rel}"
        suf = p.suffix.lower()
        if suf in (".pt", ".pth"):
            add_item("03_checkpoints_and_torchscript.zip", "weights_or_ts", p, arc)
        elif suf == ".npz":
            add_item("02_stage7_tta_prob_caches_npz.zip", "tta_npz_cache", p, arc)
        else:
            add_item("01_contracts_scripts_and_results.zip", "runs_results", p, arc)

    # Check local Colab disk space headroom
    total_src_bytes = sum(p.stat().st_size for items in bundles.values() for _, p, _ in items)
    free_bytes = shutil.disk_usage("/content").free
    print(f"  Total source bytes indexed: {total_src_bytes:,} B ({total_src_bytes / 1e6:.2f} MB / {total_src_bytes / (1024**3):.2f} GiB)")
    print(f"  Colab /content free space : {free_bytes / (1024**3):.2f} GiB")
    assert free_bytes > total_src_bytes * 1.35, "Insufficient free disk in /content for staging archive!"

    for bname, items in bundles.items():
        b_bytes = sum(p.stat().st_size for _, p, _ in items)
        print(f"    -> {bname:38s} | {len(items):4d} files | {b_bytes / 1e6:8.2f} MB")

    # ---------------- [4/5] PACK, HASH, VERIFY CRC & SYNC ATOMICALLY ----------------
    print("\n[4/5] Creating staged ZIP bundles, computing SHA-256 & verifying CRC ...")
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    bundle_stats = {}

    for bname, items in bundles.items():
        stage_zip = STAGE_DIR / bname
        expected_bytes = 0
        with zipfile.ZipFile(stage_zip, mode="w", allowZip64=True) as zf:
            for cat, abs_p, arc in items:
                st = abs_p.stat()
                fsha = sha256_file(abs_p)
                cmode = compress_mode(abs_p)
                zf.write(abs_p, arcname=arc, compress_type=cmode)
                expected_bytes += st.st_size
                manifest_rows.append({
                    "bundle_zip": bname,
                    "category": cat,
                    "arcname": arc,
                    "size_bytes": st.st_size,
                    "sha256": fsha,
                    "compress_mode": "STORED" if cmode == zipfile.ZIP_STORED else "DEFLATED",
                    "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                })

        # Full CRC + structure read-back check BEFORE copying to Drive
        with zipfile.ZipFile(stage_zip, mode="r") as zf:
            bad_member = zf.testzip()
            assert bad_member is None, f"CRC failure in {bname}: {bad_member}"
            infos = zf.infolist()
            assert len(infos) == len(items), f"Member count mismatch in {bname}: {len(infos)} vs {len(items)}"
            zip_uncomp_bytes = sum(i.file_size for i in infos)
            assert zip_uncomp_bytes == expected_bytes, f"Uncompressed byte mismatch in {bname}: {zip_uncomp_bytes} vs {expected_bytes}"

        zip_sha = sha256_file(stage_zip)
        zip_size = stage_zip.stat().st_size
        dest_zip = ARCHIVE_ROOT / bname
        atomic_copy(stage_zip, dest_zip)
        assert dest_zip.stat().st_size == zip_size, f"Drive copy size mismatch: {dest_zip}"

        bundle_stats[bname] = {
            "files": len(items),
            "uncompressed_bytes": expected_bytes,
            "zip_bytes": zip_size,
            "zip_MB": round(zip_size / 1e6, 2),
            "zip_sha256": zip_sha,
            "crc_testzip": "PASS",
        }
        print(f"  [VERIFIED] {bname:38s} | {len(items):4d} files | {zip_size / 1e6:7.2f} MB | sha256={zip_sha[:16]}... | CRC=PASS")

    # Write ARCHIVE_MANIFEST.csv
    manifest_csv = ARCHIVE_ROOT / "ARCHIVE_MANIFEST.csv"
    fieldnames = ["bundle_zip", "category", "arcname", "size_bytes", "sha256", "compress_mode", "mtime_utc"]
    tmp_csv = manifest_csv.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)
    os.replace(tmp_csv, manifest_csv)

    # Write README_RESTORE.md
    readme_lines = [
        f"# PLB Phase-2 Master Lock Archive — `{LOCK_NAME}`",
        "",
        f"* **Created UTC:** `{UTC_NOW}`",
        f"* **Active Image Version:** `{ACTIVE_VER}` (`n=643`, split `450/96/97`)",
        f"* **Cross-Stage `dataset_sha256`:** `{EXPECTED_DS_SHA}`",
        f"* **Sensor Parquet SHA-256:** `{sensor_sha}`",
        f"* **Truth Source SHA-256:** `{truth_sha}`",
        "",
        "## Bundle Contents (Nothing Omitted)",
        "",
        "| Bundle | Files | Size (MB) | Zip SHA-256 (prefix) | Purpose |",
        "| --- | --- | --- | --- | --- |",
        f"| `01_contracts_scripts_and_results.zip` | {bundle_stats['01_contracts_scripts_and_results.zip']['files']} | {bundle_stats['01_contracts_scripts_and_results.zip']['zip_MB']} | `{bundle_stats['01_contracts_scripts_and_results.zip']['zip_sha256'][:16]}...` | Root configs/docs, `Script/`, `frozen_sensor/`, `data_registry/images_v4/`, all CSV/Parquet/JSON/PNG/PY results & stress caches |",
        f"| `02_stage7_tta_prob_caches_npz.zip` | {bundle_stats['02_stage7_tta_prob_caches_npz.zip']['files']} | {bundle_stats['02_stage7_tta_prob_caches_npz.zip']['zip_MB']} | `{bundle_stats['02_stage7_tta_prob_caches_npz.zip']['zip_sha256'][:16]}...` | 12 Stage 7 `probs_4xtta_valtest.npz` caches (zero-GPU eval/ensemble rebuild) |",
        f"| `03_checkpoints_and_torchscript.zip` | {bundle_stats['03_checkpoints_and_torchscript.zip']['files']} | {bundle_stats['03_checkpoints_and_torchscript.zip']['zip_MB']} | `{bundle_stats['03_checkpoints_and_torchscript.zip']['zip_sha256'][:16]}...` | 16 `best.pt` checkpoints (4 Stage 2 + 12 Stage 7) + 5 TorchScript `.ts.pt` models |",
        "",
        "*(Historical `images_v1` archives/runs are intentionally excluded from this `images_v4` lock to keep provenance unambiguous.)*",
        "",
        "## Restore Order",
        "1. Unzip `01_contracts_scripts_and_results.zip` into an empty workspace root.",
        "2. Unzip `02_stage7_tta_prob_caches_npz.zip` into the same root (restores `runs/images_v4/07_backbone_ablation/models/*/probs_4xtta_valtest.npz`).",
        "3. Unzip `03_checkpoints_and_torchscript.zip` into the same root (restores `best.pt` and `models_ts/*.ts.pt`).",
        "4. Verify restored files against `ARCHIVE_MANIFEST.csv` SHA-256 digests.",
        "",
    ]
    atomic_write_text(ARCHIVE_ROOT / "README_RESTORE.md", "\n".join(readme_lines))

    # Write ARCHIVE_VERIFY.json
    archive_summary = {
        "skipped": False,
        "lock_name": LOCK_NAME,
        "created_utc": UTC_NOW,
        "dataset_sha256": EXPECTED_DS_SHA,
        "sensor_parquet_sha256": sensor_sha,
        "truth_source_sha256": truth_sha,
        "total_files": len(manifest_rows),
        "total_uncompressed_bytes": total_src_bytes,
        "total_uncompressed_MB": round(total_src_bytes / 1e6, 2),
        "total_zip_bytes": sum(v["zip_bytes"] for v in bundle_stats.values()),
        "total_zip_MB": round(sum(v["zip_bytes"] for v in bundle_stats.values()) / 1e6, 2),
        "bundles": bundle_stats,
        "manifest_csv": str(manifest_csv),
        "manifest_sha256": sha256_file(manifest_csv),
    }
    atomic_write_text(ARCHIVE_ROOT / "ARCHIVE_VERIFY.json", json.dumps(archive_summary, indent=2))
    atomic_copy(TRUTH_ROOT_PATH, ARCHIVE_ROOT / TRUTH_ROOT_PATH.name)

    # Clean local staging dir
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    print(f"  [OK] Saved ARCHIVE_MANIFEST.csv ({len(manifest_rows)} rows), ARCHIVE_VERIFY.json, README_RESTORE.md & Truth Source copy")

# ---------------- [5/5] WRITE CELL 03 LOCK AUDIT ----------------
cell03_audit = {
    "generated_utc": UTC_NOW,
    "active_image_version": ACTIVE_VER,
    "dataset_sha256": EXPECTED_DS_SHA,
    "sensor_parquet_sha256": sensor_sha,
    "completion_checks": {
        "s2_visual_models_history": f"{s2_ok}/{len(s2_runs)}",
        "s7_backbone_ablation_preds_4xtta": f"{s7_ok}/{len(s7_runs)}",
        "s7_tta_npz_caches": f"{s7_npz_ok}/{len(s7_runs)}",
        "s9_torchscript_ts_pt": len(ts_files),
        "s9b_stress_cache_mbv3": len(mbv3_sc),
        "s9b_stress_cache_convnext": len(cnx_sc),
    },
    "truth_source_root_path": str(TRUTH_ROOT_PATH),
    "truth_source_snapshot_path": str(TRUTH_SNAP_PATH),
    "truth_source_sha256": truth_sha,
    "archive": archive_summary,
}
atomic_write_text(AUDIT_OUT_PATH, json.dumps(cell03_audit, indent=2))

print("\n[5/5] DONE — Final Lock Outputs:")
print(f"  [OK] {TRUTH_ROOT_PATH} ({TRUTH_ROOT_PATH.stat().st_size:,} B)")
print(f"  [OK] {TRUTH_SNAP_PATH} ({TRUTH_SNAP_PATH.stat().st_size:,} B)")
print(f"  [OK] {AUDIT_OUT_PATH} ({AUDIT_OUT_PATH.stat().st_size:,} B)")
if RUN_FULL_ARCHIVE:
    print(f"  [OK] {ARCHIVE_ROOT} (3 verified ZIPs | total={archive_summary['total_zip_MB']:.2f} MB across {archive_summary['total_files']} files)")
print("=== END_09D_CELL03 ===")


# ## **`=== SAVE MANDAL ET AL. (2021) C3 LOCK & METHODS SNIPPET TO DRIVE ===`**

# In[6]:

# === SAVE MANDAL ET AL. (2021) C3 LOCK & METHODS SNIPPET TO DRIVE ===
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
OUT_DIR = ROOT / "runs" / "images_v4" / "10_manuscript_draft"
MD_PATH = OUT_DIR / "methods_severity_scale_mandal2021_C3.md"
JSON_PATH = OUT_DIR / "claim_c3_lock.json"

UTC_NOW = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
BAK_TS = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

assert ROOT.exists(), f"Google Drive workspace not mounted: {ROOT}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_write_text(dest: Path, text: str) -> None:
    if dest.exists():
        bak = dest.with_name(f"{dest.name}.bak_{BAK_TS}")
        shutil.copy2(dest, bak)
        print(f"  [BACKUP] {bak.name}")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)

methods_sentence = (
    "Operational severity grades (C0: $0\\%$, C1: $0 < S < 10\\%$, "
    "C2: $10\\% \\le S < 20\\%$, C3: $20\\% \\le S < 30\\%$, and C4+: $S \\ge 30\\%$) "
    "were defined at the single-leaflet lesion-coverage level, aligned with the "
    "percentage cutoffs of Grades $\\{0, 1, 3, 5, 7+9\\}$ in Table 1 "
    '("Henfling modified") of Mandal et al. (2021) rather than their shifted '
    "image-based Table 2 cutoffs; half-open boundaries were adopted to disambiguate "
    "the source table's verbal boundary ranges (e.g., \"between 10% and 20%\"), and "
    "these leaflet-level grades should not be conflated with the original "
    "whole-plant/plot-level CIP/Henfling (1987) blight scale."
)

md_content = f"""# Methods Snippet — Operational Severity Scale (Mandal et al., 2021 Verification)

* **Saved UTC:** `{UTC_NOW}`
* **Target Section:** Methods (Operational Severity Scale) & Claim Evidence Map (`C3`)
* **Claim `C3` Status:** `LOCKED (Scale: VERIFIED_TABLE1_WITH_CAVEATS)`
* **Active Dataset:** `images_v4` (`n=643`, `train=450 / valid=96 / test=97`)

---

## Ready-to-Use Manuscript Sentence

> {methods_sentence}

---

## Visual Audit Notes (Mandal et al., 2021, Page 4 Screenshots)

* **Table 1 ("Henfling modified")** aligns with `images_v4` bins (`C0–C4+`, merging Grades 7 and 9 into `C4+: >=30%`).
  * Grade 1 `% Incidence` column prints `10%` with **no `<` symbol**; the description column reads `"less than 10% of the whole leaflet"`.
  * Grade 3 prints `"10and 20%"`; Grade 7 description omits `"of the whole leaflet"`.
  * Verbal ranges (`"between 10% and 20%"`, etc.) do not specify `<` vs `<=`; half-open intervals (`[0, 10)`, `[10, 20)`, `[20, 30)`, `>=30%`) are an operational clarification.
* **Table 2 ("Modified image-based")** uses shifted cutoffs (`1.0 to 12%`, `12.1 to 16%`, `16.1 % and 35%`, `35.1% and 50%` vs description `"between 35.1% and 49%"`, `Over 50%`) — **not matched by `images_v4`**.
"""

claim_payload = {
    "claim_id": "C3",
    "status": "LOCKED (Scale: VERIFIED_TABLE1_WITH_CAVEATS)",
    "saved_utc": UTC_NOW,
    "active_image_version": "images_v4",
    "reference": "Mandal et al. (2021), Page 4, Table 1 (Henfling modified)",
    "bins_pct": {
        "C0": "0%",
        "C1": "0 < S < 10%",
        "C2": "10% <= S < 20%",
        "C3": "20% <= S < 30%",
        "C4+": "S >= 30% (merged Grades 7 and 9)",
    },
    "matched_table": "Table 1",
    "excluded_table": "Table 2 (shifted image-based cutoffs)",
    "methods_sentence": methods_sentence,
}

atomic_write_text(MD_PATH, md_content)
md_sha = sha256_file(MD_PATH)
claim_payload["md_file"] = MD_PATH.name
claim_payload["md_sha256"] = md_sha

atomic_write_text(JSON_PATH, json.dumps(claim_payload, indent=2, ensure_ascii=False))
json_sha = sha256_file(JSON_PATH)

print("=== SAVED C3 LOCK & METHODS SNIPPET ===")
print(f"  [OK] {MD_PATH} ({MD_PATH.stat().st_size:,} B | sha256={md_sha[:16]}...)")
print(f"  [OK] {JSON_PATH} ({JSON_PATH.stat().st_size:,} B | sha256={json_sha[:16]}...)")


# # **`10_manuscript_draft Master Pack Builder (CPU, Read-Only Upstream)`**

# In[7]:

import hashlib, json, os, shutil, zipfile
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

# 1) Safe Drive Mount (stub-clean)
mp = Path("/content/drive")
if not os.path.ismount(mp):
    if mp.exists():
        assert not any(p.is_file() for p in mp.rglob("*")), f"Unexpected files in {mp}"
        shutil.rmtree(mp)
    from google.colab import drive
    drive.mount("/content/drive")

# 2) Resolve TRUE active workspace (avoids duplicate-name folder collision)
MYDRIVE = Path("/content/drive/MyDrive")
MARKER = Path("runs/images_v4/10_manuscript_draft/claim_c3_lock.json")
candidates = [
    p for p in MYDRIVE.iterdir()
    if p.is_dir() and "2nd Phase PLB Workspace" in p.name and (p / MARKER).exists()
]
assert len(candidates) == 1, f"Expected 1 active workspace with {MARKER}, found: {candidates}"
WS = candidates[0]
R4 = WS / "runs/images_v4"
OUT_DIR = R4 / "10_manuscript_draft"
assert OUT_DIR.exists() and (OUT_DIR / "methods_severity_scale_mandal2021_C3.md").exists()

# Safety guard: strictly write only inside OUT_DIR
def _assert_inside_out(target: Path):
    assert OUT_DIR.resolve() in target.resolve().parents, f"Refusing write outside OUT_DIR: {target}"

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def atomic_write_bytes(target: Path, data: bytes):
    _assert_inside_out(target)
    if target.exists():
        if sha256_bytes(target.read_bytes()) == sha256_bytes(data):
            return "UNCHANGED"
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(target, target.with_name(f"{target.name}.bak_{ts}"))
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return "WRITTEN"

EXPECTED_SHA = {
    "01_master_table_1A_2B_locked.csv":               "8d88d9213de603a9ca82e781e1ec5b505ce31057b24ffe2008806f625cf4c2bd",
    "02_stress_19cond_3arch_header_locked.csv":       "a9fc83209ead452238456a0adf7cf6a7cac34d0e0a49cc2d7027e7f85ec38fae",
    "03_cost_s8fit_primary_and_triage_d20_lam10.csv": "9cf2b2bebeeda21da9aba82aed142dae5cf73d2ac91304531d8700b01a582892",
    "04_qc_prefilter_audit_v4_full.csv":              "0302281adc8eeec11de38ac99966818d95a6fd9e877a3893c61174c0217fcaf7",
    "05_supp_cost_scale_reconciliation_defer0.csv":   "81b49ba646571b05aa19aa1c6233fce16cc9353aec2312e49847605bf249b23e",
    "06_edge_paired_bootstrap_clean_test.csv":        "40103b9c5d3eadf100a386a95a1aba71d7733bba9474172a9e69f0e07cad6261",
    "07_claim_evidence_map.csv":                      "bfc56d1b87409e583c209dfcb90816568e07f221120bb9e8a80fcacd1f92d19c",
    "08_methods_reproducibility_gaps.csv":            "6468bd721c75ec13f3dfdcadb10276f8b5043d01d003e13a7e33cafb9404ce2d",
}

print(f"=== START_MD_CELL01 | WS={WS.name} | OUT_DIR={OUT_DIR} ===")

# ------------------------------------------------------------------
# A) Direct byte-copy from sealed read-only Drive artifacts (02, 04)
# ------------------------------------------------------------------
raw_02 = (R4 / "09b_alignment_edge_cal/stress_3arch_header_locked.csv").read_bytes()
raw_04 = (R4 / "09_deploy_demo/qc_prefilter_audit.csv").read_bytes()

# ------------------------------------------------------------------
# B) Rebuilt directly from sealed 09d_s8fit_lock/ Drive tables (03, 05)
# ------------------------------------------------------------------
triage_src = R4 / "09d_s8fit_lock/triage_s8fit_3arch_lam10_full4cohort.csv"
df_t = pd.read_csv(triage_src)
need_t_cols = [
    "model", "cohort", "n_rows", "lambda_FN_FP", "loss_matrix",
    "defer_pct", "proxy", "auto_cost100_retained",
    "capture_cost_pct", "total_cost100_c25", "total_cost100_c50",
]
assert all(c in df_t.columns for c in need_t_cols), f"Missing cols in {triage_src}: {df_t.columns.tolist()}"

d0 = df_t[(df_t["defer_pct"] == 0) & (df_t["lambda_FN_FP"] == 10)].copy()
# Verify all proxies match identically at defer=0 within each (model, cohort)
for (m, ch), g in d0.groupby(["model", "cohort"]):
    assert g["auto_cost100_retained"].nunique() == 1, f"defer=0 mismatch for {(m, ch)}"
d0 = d0.drop_duplicates(subset=["model", "cohort"], keep="first").copy()
d0["proxy"] = "all_baseline"
d0["capture_cost_pct"] = 0.0

d20 = df_t[(df_t["defer_pct"] == 20) & (df_t["lambda_FN_FP"] == 10)].copy()

model_order = {"R34_V2_SegCORAL": 0, "ConvNeXt_SegCORAL": 1, "MBV3_SegOnly": 2}
cohort_order = {"Clean": 0, "L2_Mod_All6": 1, "L3_Sev_All6": 2, "random_occlusion_L3": 3}
proxy_order = {"all_baseline": 0, "entropy": 1, "one_minus_maxp": 2, "sigma_pred": 3, "random_MC200": 4}

df_03 = pd.concat([d0[need_t_cols], d20[need_t_cols]], ignore_index=True)
df_03["_mo"] = df_03["model"].map(model_order).fillna(99)
df_03["_co"] = df_03["cohort"].map(cohort_order).fillna(99)
df_03["_po"] = df_03["proxy"].map(proxy_order).fillna(99)
df_03 = (
    df_03.sort_values(["_co", "_mo", "defer_pct", "_po"])
         .drop(columns=["_mo", "_co", "_po"])
         .reset_index(drop=True)
)
assert len(df_03) == 60, f"Expected 60 rows in 03, got {len(df_03)}"
raw_03 = df_03.to_csv(index=False).encode("utf-8")

recon_src = R4 / "09d_s8fit_lock/cost_utility_s8fit_vs_lscript_defer0.csv"
df_r = pd.read_csv(recon_src).rename(columns={
    "S8_fit_cost100": "S8_fit_cost100_PRIMARY",
    "half_L_script_cost100": "half_L_script_cost100_SUPP",
    "L_script_cost100": "L_script_cost100_SUPP",
})
audit01 = json.loads((R4 / "09d_s8fit_lock/cell01_s8fit_audit.json").read_text(encoding="utf-8"))
rank_map = {k: bool(v["all_3_match"]) for k, v in audit01["ranking_invariance_defer0"].items()}
df_r["ranking_invariant_all_3_scales"] = df_r["cohort"].map(rank_map)
assert len(df_r) == 12 and df_r["ranking_invariant_all_3_scales"].notna().all()
raw_05 = df_r[[
    "model", "cohort", "n_rows",
    "S8_fit_cost100_PRIMARY", "half_L_script_cost100_SUPP",
    "L_script_cost100_SUPP", "ranking_invariant_all_3_scales",
]].to_csv(index=False).encode("utf-8")

# ------------------------------------------------------------------
# C) Curated synthesis tables (01, 07, 08) & locked bootstrap table (06)
# ------------------------------------------------------------------
CSV_01 = r"""Domain_Stage,Model_or_Component,Metric_Header_Locked,images_v1_historical,images_v4_locked,Lock_Status,Primary_Evidence_Artifact,Mandatory_Caveat_or_Header_Rule
Stage 0 (Sensor),INRAE AgroClim Cohort,n_stations (train/valid/test) | n_windows_144h,"47 (33/7/7) | 53,858","47 (33/7/7) | 53,858 (frozen read-only)",LOCKED_WITH_NOTE,frozen_sensor/sensor_fusion_ready.parquet (SHA 2cef017e...),Verify 47 total vs 40 hourly-v2 grid stations in Methods; always use exp3b_predictions_all.parquet spatial_split (64.94% match w/ features_v2)
Stage 0 (Sensor),"Standalone test_all (ens_p, n=9,649)",NLL / Brier / RPS / ECE_10,0.69546 / 0.41916 / 0.11973 / 0.01512,0.69546 / 0.41916 / 0.11973 / 0.01512,LOCKED,frozen_sensor/ | paper_master_metrics.csv,Unchanged frozen sensor cohort
Stage 0 (Sensor),"Standalone test_all (ens_p, n=9,649)",QWK / ord_MAE / Macro-F1 / Acc / AUROC_high,0.6288 / 0.3468 / 0.6542 / 0.6773 / 0.8939,0.6288 / 0.3468 / 0.6542 / 0.6773 / 0.8939,LOCKED,TRUTH_SOURCE_PLB_PHASE2.md §3.1,Environmental conduciveness proxy (not disease diagnosis)
Stage 1 (Dataset),Canonical Physical-Leaf Split,n_total (train/valid/test),"1,108 (895/107/106) [PRE-DEDUP]",643 (450/96/97) [DEDUPED],LOCKED,data_registry/images_v4/dataset.tar (SHA b8a4b920...) | manifest SHA 0ef013a4...,"Lineage: 1,108->742->730->643; DINOv2+CLAHE-SIFT+RANSAC inliers>=15 (104/104 merged, CROSS_CLS_FP=0). Exclude bak_unverified tarball."
Stage 1 (Dataset),Severity Distribution & Scale,C0 / C1 / C2 / C3 / C4+,545 / 220 / 150 / 93 / 100,195 / 160 / 131 / 79 / 78,LOCKED (C3 Caveats),10_manuscript_draft/claim_c3_lock.json | methods_severity_scale_mandal2021_C3.md,"Mandal et al. (2021) Table 1 (Henfling modified), NOT Table 2; half-open intervals operational; not whole-plant CIP/Henfling (1987)"
Stage 1 (Dataset),Train-Only Visual Prior P_img(C),C0..C4+ train proportions,C0=0.4972 (approx pre-dedup),"[0.302222, 0.248889, 0.204444, 0.122222, 0.122222]",LOCKED,runs/images_v4/04_fusion/ | stage8_summary.json,Train-only (n=450) zero-leakage visual prior
Stage 2/3/5 (1A Primary),"R34_V2_SegCORAL (24.61M, 3-seed, 4x TTA)",Clean Valid LOO — QWK_m4 / Macro-F1 / NLL / RPS / ECE_10,0.9874 / 0.9299 / 0.16924 / 0.01135 / 0.02783 (n=107),0.9798 / 0.9087 / 0.13839 / 0.00943 / 0.03679 (n=96),LOCKED,runs/images_v4/05_final_audit/paper_master_metrics.csv,"Valid raw seg_head QWK=0.9767, HFP=3.45% (Stage 7); M4 Valid-LOO shifts QWK to 0.9798"
Stage 2/3/5 (1A Primary),R34_V2_SegCORAL — Clean Locked Test,QWK_seg | QWK_m4 | Macro-F1_m4 | Sev_MAE_pp,0.9912 | 0.9912 | 0.9479 | 0.5185 (n=106),0.9827 | 0.9827 | 0.9235 | 0.7515 (n=97),LOCKED,03_calibration/ | 09b_alignment_edge_cal/edge_calibration_comparison.csv,"Hurdle C_locked=300.0 (logit_maxp), w=17.5092, b=-2.4533, theta=[-1.2276,-0.0767]"
Stage 2/3/5 (1A Primary),R34_V2_SegCORAL — Clean Locked Test,LeafDice / DisDice / HFP_seg_pct | HFP_m4_pct,0.9894 / 0.9105 / 0.0% | 0.0%,0.9895 / 0.9109 / 0.0% | 0.0%,LOCKED,05_final_audit/manuscript_pack.md | edge_calibration_comparison.csv,"Segmentation fidelity unchanged post-dedup (+0.0001 Leaf, +0.0004 Dis)"
Stage 3 (Calibration),R34_V2_SegCORAL M4 vs B0_Hard,NLL / Brier / RPS / ECE_10 / AURC / NB_NLL,0.09116 / 0.04738 / 0.00586 / 0.03108 / 0.00180 / n/a,0.13901 / 0.08529 / 0.01068 / 0.04341 / 0.00482 / 0.45203,LOCKED,runs/images_v4/03_calibration/ | EXP-03 log,"vs B0_Hard (NLL=0.38003, AURC=0.07225, NB_NLL=1.24758): dNLL=-0.24204 [-0.45584,-0.06107]"
Stage 3 (Conformal),R34_V2_SegCORAL 90% Split-Conformal,Conf90_Cov_Dis / Width_Dis_pp | Conf90_Cov_All / Width_All_pp,0.912 / 4.154 | n/a / n/a,0.9104 / 5.048 | 0.9381 / 3.487,LOCKED,09b_alignment_edge_cal/edge_calibration_comparison.csv,q_hat=3.5895; ALWAYS separate Diseased-only vs All headers
Stage 5 (Slices),R34_V2_SegCORAL Test Near-Bound (±3 pp),QWK_m4 (n) | Non-Bound QWK_m4 (n),0.9143 (20) | 1.0000 (86),0.8564 (29) | 1.0000 (68),LOCKED,runs/images_v4/05_final_audit/paper_master_metrics.csv,"Near-bound NLL=0.45203, RPS=0.03556, MAE=1.1789 pp; Non-bound NLL=0.00552, MAE=0.5692 pp"
Stage 7 (Ablation),seg_head vs Direct CORAL Head (Test),dQWK [95% CI] | dF1 (R34 / CNX / MBV3),+0.1119 / +0.0578 / +0.0266 (v1 n=106),"+0.19891 [0.14303,0.27060] dF1=+0.69800 / +0.14533 [0.10049,0.20297] dF1=+0.55041 / +0.13460 [0.09091,0.18870] dF1=+0.56503",LOCKED,runs/images_v4/07_backbone_ablation/,Universal finding strengthened post-dedup across all 3 encoder families
Stage 7 (Ablation),Aux CORAL Loss: SegCORAL - SegOnly (Test),dQWK [95% CI] | Wilcoxon p_SevAE / p_DisDice,"MBV3 harmed (+0.130 pp MAE, p=0.00051)","MBV3: -0.00536 [-0.01761,0.00566] p=0.969/0.915 | CNX: -0.00275 [-0.00882,0.00000] p=0.450/0.689",LOCKED,runs/images_v4/07_backbone_ablation/,NS on clean v4 test n=97; Valid n=96 slightly favors SegCORAL (0.9855 vs 0.9795; 0.9884 vs 0.9855)
Stage 9b (1A Challenger),"ConvNeXt_SegCORAL (32.12M, Clean Test)",QWK_seg | QWK_m4 | NLL_m4 / RPS / ECE_10 / AURC,N/A (not cal in S9b v1),0.9856 | 0.9856 | 0.15377 / 0.01020 / 0.01888 / 0.00667,LOCKED,09b_alignment_edge_cal/edge_calibration_comparison.csv,"C_loo=1e6 (at_ceiling=True, valid n=96 quasi-sep); Conf90 Dis=0.9104 (5.513 pp), All=0.9381 (3.915 pp); HFP 0.0%/0.0%"
Stage 9b (Edge Tier),"MBV3_SegOnly (4.59M, Clean Test)",QWK_seg | QWK_m4 | NLL_m4 / RPS / ECE_10 / AURC,n/a | 0.9941 | 0.0806 / n/a / n/a / n/a,0.9823 | 0.9883 | 0.13709 / 0.00984 / 0.04006 / 0.00392,LOCKED,09b_alignment_edge_cal/edge_calibration_comparison.csv,"C_loo=10000.0 (at_ceiling=False); HFP_seg=6.67% -> HFP_m4=0.0%; Conf90_Cov_Dis=0.8507 (57/67 UNDER-COV, 4.361 pp)"
Stage 9b (Supp Abl.),"MBV3_SegCORAL (4.84M, Clean Test)",QWK_seg | QWK_m4 | NLL_m4 / RPS | HFP_seg | HFP_m4,N/A,0.9769 | 0.9799 | 0.15193 / 0.01184 | 3.33% | 0.0%,LOCKED,09b_alignment_edge_cal/edge_calibration_comparison.csv,"C_loo=1e6 (at_ceiling=True); Conf90 Dis=0.9104 (5.256 pp), All=0.9381 (4.052 pp)"
Stage 9b (Supp Abl.),"ConvNeXt_SegOnly (31.92M, Clean Test)",QWK_seg | QWK_m4 | NLL_m4 / RPS | HFP_seg | HFP_m4,N/A,0.9883 | 0.9883 | 0.16124 / 0.01075 | 0.0% | 0.0%,LOCKED,09b_alignment_edge_cal/edge_calibration_comparison.csv,"C_loo=1e6 (at_ceiling=True); Conf90 Dis=0.9254 (6.031 pp), All=0.9485 (4.279 pp)"
Stage 9b (Stress 1A),R34_V2_SegCORAL — Mean All 18 Corr,QWK_seg | QWK_m4 (min) | NLL_m4 | MAE_pp | DisDice | HFP_m4%,0.9019 (QWK_seg) | n/a,0.9189 | 0.9176 (0.5050) | 0.8743 | 2.521 | 0.7848 | 4.26%,LOCKED,09b_alignment_edge_cal/stress_3arch_header_locked.csv,"18-cond h2h vs CNX: QWK_m4 11-7-0, NLL_m4 10-8-0, HFP_m4 9-4-5; lower HFP & higher floor"
Stage 9b (Stress 1A),ConvNeXt_SegCORAL — Mean All 18 Corr,QWK_seg | QWK_m4 (min) | NLL_m4 | MAE_pp | DisDice | HFP_m4%,N/A,0.9280 | 0.9287 (0.4475) | 0.6637 | 2.526 | 0.8301 | 13.15%,LOCKED,09b_alignment_edge_cal/stress_3arch_header_locked.csv,"Best global mean & lighting/color shifts (WB_L3 0.9495, glare_L3 0.9361); weak JPEG_L3 (0.4475, HFP 93.33%)"
Stage 9b (Stress Edge),MBV3_SegOnly — Mean All 18 Corr,QWK_seg | QWK_m4 (min) | NLL_m4 | MAE_pp | DisDice | HFP_m4%,N/A,0.8342 | 0.8356 (0.0000) | 2.0080 | 3.637 | 0.7178 | 3.52%,LOCKED,09b_alignment_edge_cal/stress_3arch_header_locked.csv,"Collapses under gaussian_blur_L3 (QWK_seg=0.0738, QWK_m4=0.0000, NLL_m4=13.9545, DisDice=0.0072)"
Stage 4 (Fusion),"Exact IPF Bayes (gamma=1.5, n=97)",P99 action flip (all / healthy) | Matched dNLL [95% CI],3.77% / 0.0% | -0.00012,"0.00% / 0.00% | -0.00355 [-0.00797,-0.00054]",LOCKED,runs/images_v4/04_fusion/ | paper_master_metrics.csv,"IPF err=2.51e-14, clim inv err=1.67e-14; Adv dNLL=+0.00283 [-0.00625,0.01320]; Q75 g=2.5 dNLL=-0.01138 [-0.03854,0.01107]"
Stage 8 (Monthly Prior),Apr-Sep Denominator Drift,mean |ratio(R2)-1| (Aligned vs y_cls vs Seasonal vs Static),0.1428 vs 0.2592 vs n/a vs 0.5905,0.142683 vs 0.259133 vs 0.397117 vs 0.478817,LOCKED,runs/images_v4/08_monthly_fusion_utility/stage8_summary.json,Recommend Monthly_Aligned_meanP as primary; check S4 vs S8 train_all_meanP vector note in Methods
Stage 9d (2B Cost),"S8_fit Cost100 (lam=10, d=0%) — R34",Clean / L2_Mod_All6 / L3_Sev_All6 / Occ_L3,not directly comparable (v1),10.82 / 24.83 / 72.68 / 68.56,LOCKED,runs/images_v4/09d_s8fit_lock/cost_utility_s8fit_vs_lscript_defer0.csv,Unified S8_fit uniform tier-step ONLY; lambda illustrative; ranking 100% invariant vs 0.5*L_script
Stage 9d (2B Cost),"S8_fit Cost100 (lam=10, d=0%) — ConvNeXt",Clean / L2_Mod_All6 / L3_Sev_All6 / Occ_L3,N/A,5.67 / 9.79 / 22.08 / 32.47,LOCKED,runs/images_v4/09d_s8fit_lock/cost_utility_s8fit_vs_lscript_defer0.csv,Rank #1 across all 4 cohorts under all 3 cost scales
Stage 9d (2B Cost),"S8_fit Cost100 (lam=10, d=0%) — MBV3",Clean / L2_Mod_All6 / L3_Sev_All6 / Occ_L3,N/A,10.82 / 61.94 / 169.76 / 43.30,LOCKED,runs/images_v4/09d_s8fit_lock/cost_utility_s8fit_vs_lscript_defer0.csv,"Clean ties R34; L2/L3 degrade sharply (blur), Occ_L3 beats R34"
Stage 9d (2B Triage),"Occ_L3 Capture% (S8_fit, lam=10, d=20%)",ent / 1-maxp / sigma / randMC200 — R34 | CNX | MBV3,N/A,R34 16.54/16.54/0.75/18.68 | CNX 14.29/15.87/14.29/20.72 | MBV3 13.10/14.29/0.00/19.93,LOCKED (NEG RESULT),runs/images_v4/09d_s8fit_lock/triage_s8fit_3arch_lam10_full4cohort.csv,HONEST FINDING: All 3 uncertainty proxies underperform random_MC200 under severe occlusion across all 3 backbones
Stage 9 (Deploy),TorchScript FP32 Benchmarks (s42),params_M / size_MB / CPU med (p95) ms / T4 med (p95) ms,MBV3 4.58M/18.5MB/132.6ms; R34 24.61M/98.6MB/262.5ms; CNX 32.16M/128.7MB/253.3ms,MBV3 4.59M/17.52MB/124.02(131.09)/5.66(7.87); R34 24.61M/93.39MB/319.09(549.57)/6.91(7.48); CNX 32.12M/121.83MB/329.71(390.25)/9.64(9.86),LOCKED,runs/images_v4/09_deploy_demo/torchscript_latency_benchmark.csv,ONNX skipped (onnx_exported=false); FP32 only; hardware INT8/RAM/energy deferred to modular section/future work
Stage 9 (QC Filter),Train-Only QC Pre-Filter (n=97 clean),any_flag_leaf% | shadow_leaf% vs shadow_whole% | glare | wb | blur,7.5% any | n/a vs 5.7% | 0.0% | 0.9% | 1.9% (v1 n=106),4.1% any | 1.0% vs 2.1% | 0.0% | 1.0% | 2.1%,LOCKED,runs/images_v4/09_deploy_demo/qc_prefilter_audit.csv,"Key L3 flags: blur_L3 leaf shadow 18.6% (vs 2.1% whole), glare_L3 59.8%, occ_L3 12.4% any (7.2% leaf vs 16.5% whole)"
"""

CSV_06 = r"""A_minus_B,dNLL,dNLL_CI95,dRPS,dRPS_CI95,dQWK,dQWK_CI95
MBV3_SegOnly - R34_V2_SegCORAL,-0.00192,"[-0.02411, 0.01995]",-0.00083,"[-0.00325, 0.00103]",0.00564,"[0.00000, 0.01495]"
ConvNeXt_SegCORAL - R34_V2_SegCORAL,0.01476,"[-0.03199, 0.08418]",-0.00047,"[-0.00375, 0.00246]",0.00289,"[-0.00617, 0.01327]"
ConvNeXt_SegOnly - R34_V2_SegCORAL,0.02223,"[-0.02136, 0.08505]",0.00008,"[-0.00277, 0.00288]",0.00564,"[0.00000, 0.01495]"
MBV3_SegCORAL - MBV3_SegOnly,0.01484,"[-0.01847, 0.05170]",0.00200,"[-0.00065, 0.00554]",-0.00841,"[-0.01992, 0.00000]"
ConvNeXt_SegCORAL - ConvNeXt_SegOnly,-0.00747,"[-0.03872, 0.01327]",-0.00055,"[-0.00294, 0.00119]",-0.00275,"[-0.00882, 0.00000]"
"""

CSV_07 = r"""Claim_ID,Claim_Title,Status,Pipeline_Stage,Verified_Evidence_Summary,Primary_Artifact_Path,Mandatory_Caveat_and_Header_Lock,v1_to_v4_Delta_Note
C1,Weather Risk Proxy (No LWD at Inference),LOCKED_WITH_METHODS_CHECK,Stage 0 (frozen_sensor/),"INRAE AgroClim 47 stations (33/7/7), 53,858 valid 144h windows; standalone test_all (ens_p, n=9,649): NLL=0.69546, Brier=0.41916, RPS=0.11973, ECE_10=0.01512, QWK=0.6288, Macro-F1=0.6542, AUROC_high=0.8939",exp3b_predictions_all.parquet | TRUTH_SOURCE_PLB_PHASE2.md §3.1 | paper_master_metrics.csv,Always frame as environmental conduciveness proxy (not disease diagnosis). Cite locked spatial_split from exp3b_predictions_all.parquet ONLY (64.94% match w/ features_v2 spatial_split_v3). Resolve 47 total vs 40 hourly-v2 grid count wording in Methods.,No change between v1/v4 (frozen read-only)
C2,Physical-Leaf Deduplication & Split-Leakage Removal,LOCKED,Stage 1 (data_registry/images_v4/),"images_v1 (1,108: 895/107/106) had severe D4 overlap (48.6% valid / 51.9% test in train). Deduped to images_v4 n=643 (450/96/97) via DINOv2-ViT-S/14 8x D4 Top-25 cos>=0.85 + CLAHE-SIFT + Homography RANSAC inliers>=15 (104/104 merged, CROSS_CLS_FP=0, remaining_sift_edges=0). SHA=0ef013a4...",data_registry/images_v4/dataset.tar (SHA b8a4b920...) | TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md §1,Disclose full audit trail: legacy 19 cosine>=0.92 pairs -> dHash<=4 (3 cross-split) -> D4 forensic (374 redundant) -> DINOv2+SIFT+RANSAC. Exclude dataset.tar.bak_unverified (25.13 MB).,Core upgrade: images_v1 retained strictly as historical pre-dedup comparison
C3,Operational Single-Leaflet Severity Scale (C0–C4+),LOCKED (Scale: VERIFIED_TABLE1_WITH_CAVEATS),Stage 1 / 10_manuscript_draft/,"C0: 0%, C1: 0<S<10%, C2: 10%<=S<20%, C3: 20%<=S<30%, C4+: S>=30% (merged Grades 7 & 9). Matches Mandal et al. (2021) p.4 Table 1 ('Henfling modified') Grades {0,1,3,5,7+9}, NOT Table 2.",10_manuscript_draft/claim_c3_lock.json | methods_severity_scale_mandal2021_C3.md (sha256 c5574e0c...),Half-open boundaries are operational disambiguations; Grade 1 table cell prints '10%' while text reads 'less than 10%'. Do NOT conflate with whole-plant/plot CIP/Henfling (1987).,Unchanged numeric bins across v1 and v4
C4,Segmentation-Derived Severity Superiority Over Direct Ordinal Head,LOCKED,Stage 2 & Stage 7 (07_backbone_ablation/),"seg_head beats direct CORAL head on all 3 families on clean images_v4 test (n=97): R34 +0.19891 [0.14303,0.27060] (dF1=+0.69800); ConvNeXt-Tiny +0.14533 [0.10049,0.20297] (dF1=+0.55041); MBV3-Large +0.13460 [0.09091,0.18870] (dF1=+0.56503).",runs/images_v4/07_backbone_ablation/ | EXP-07 paired bootstrap output,"Gap widened substantially vs pre-dedup images_v1 (+0.1119/+0.0578/+0.0266), showing pixel-level inductive bias holds up under smaller leak-free train n=450.",Strengthened post-dedup
C5,Zero-Inflated Heteroscedastic Calibration & Conformal Uncertainty,LOCKED,Stage 3 (03_calibration/) & Stage 5,"M4_ZI_HeteroThresh_T4 (logit_maxp hurdle, C=300.0) beats B0_Hard on test n=97: NLL 0.38003->0.13901 (dNLL=-0.24204 [-0.45584,-0.06107]), AURC 0.07225->0.00482, NB_NLL 1.24758->0.45203. Conf90 Dis=0.9104 (5.048 pp), All=0.9381 (3.487 pp). Spearman vs diseased err: sigma/u_thresh=0.6474 (p<0.0001). Near-boundary n=29 QWK=0.8564 vs non-bound n=68 QWK=1.0000.",runs/images_v4/03_calibration/ | 05_final_audit/paper_master_metrics.csv | edge_calibration_comparison.csv,"Use 03_calibration/ & 09b_alignment_edge_cal/ (NOT 09c_polish_audit/) as primary M4 reference. Note M4 vs M1_Gauss dNLL=-0.01404 [-0.08519,+0.04019] (NS). Always separate Conf90_Width_Dis_pp vs All_pp. Note v4 uses logit_maxp hurdle vs v1 linear_centered_0.5.","Honest post-dedup delta: NLL 0.09116->0.13901, QWK 0.9912->0.9827, DisDice 0.9105->0.9109"
C6,Exact Prior-Corrected Bayesian Weather×Visual Fusion (Unlinked Cohorts),LOCKED,Stage 4 (04_fusion/) & Stage 8 (08_monthly_fusion_utility/),"Exact IPF err=2.51e-14, climatology invariance=1.67e-14 (S8: 1.38e-13, dca_err=0.0). Clean test n=97 (g=1.5): P99 flip=0.00% (healthy 0.00%), Matched dNLL=-0.00355 [-0.00797,-0.00054] (QWK 0.9827->0.9844), Adv dNLL=+0.00283 [-0.00625,0.01320]. Monthly_Aligned_meanP cuts Apr-Sep |ratio(R2)-1| from 0.478817 (Static) / 0.397117 (Seasonal) / 0.259133 (y_cls) to 0.142683.",runs/images_v4/04_fusion/ | 08_monthly_fusion_utility/stage8_summary.json,"EXPLICIT DISCLOSURE: Images & weather stations are unlinked cohorts — semi-synthetic benchmarks only, NO 1-to-1 field photo-weather pairing claimed. Verify S4 [0.51543,0.33310,0.15148] vs S8 [0.491432,0.342318,0.166250] static train_all_meanP note in Methods.",Clean P99 flip dropped 3.77% -> 0.00% post-dedup; Monthly alignment invariant (0.1428 vs 0.142683)
C7,Clean Parity of Lightweight Edge Backbone & Aux CORAL Neutrality,LOCKED,Stage 7 & Stage 9b (09b_alignment_edge_cal/),"On clean test n=97, MBV3_SegOnly (4.59M, 17.52 MB TS FP32, C_loo=10000.0 at_ceiling=False) matches R34 (24.61M) and ConvNeXt (32.12M): all 5 paired bootstrap 95% CIs overlap 0.0 (MBV3-R34 dNLL=-0.00192 [-0.02411,0.01995], dQWK=+0.00564 [0.00000,0.01495]). Aux CORAL (SegCORAL-SegOnly) is NS on clean v4 test.",09b_alignment_edge_cal/edge_calibration_comparison.csv | edge_paired_bootstrap.csv,"Frame strictly as 'matches' (NOT 'beats'). Flag finite-sample under-coverage on MBV3_SegOnly diseased test conformal intervals (0.8507, 57/67 vs 90%). Flag raw HFP_seg 6.67% -> HFP_m4 0.0%. Note C=1e6 ceiling on ConvNeXt & MBV3_SegCORAL (valid n=96 quasi-sep).","In v1 aux CORAL hurt MBV3 (+0.130 pp MAE, p=0.00051); in v4 test differences are NS"
C8,1A Cloud-Tier Robustness Trade-Off & Edge Blur Collapse,LOCKED,Stage 6 & Stage 9b (stress_3arch_header_locked.csv),"Across 18 corruptions: ConvNeXt_SegCORAL wins global mean (QWK_m4 0.9287 vs 0.9176; NLL_m4 0.6637 vs 0.8743; DisDice 0.8301 vs 0.7848; WB_L3 0.9495, glare_L3 0.9361). R34_V2_SegCORAL wins per-condition H2H (QWK_m4 11-7-0, NLL_m4 10-8-0, HFP_m4 9-4-5), worst-case floor (0.5050 vs 0.4475), and mean HFP_m4 (4.26% vs 13.15%). MBV3_SegOnly collapses on blur_L3 (QWK_seg=0.0738, QWK_m4=0.0000, NLL_m4=13.9545).",09b_alignment_edge_cal/stress_3arch_header_locked.csv | 09d_s8fit_lock/header_split_audit_09d.json,"Report BOTH mean AND H2H/floor/HFP trade-off for R34 vs CNX (do not cherry-pick one). NEVER merge QWK_seg and QWK_m4 or HFP_seg_pct and HFP_m4_pct columns (e.g., R34 JPEG_L3 QWK 0.7836 vs 0.8081, HFP 33.33% vs 20.0%).",Cleanly resolved for v4 across all 3 backbones (v1 had R34-only stress)
C9,Unified S8_fit Cost-Utility & Honest Triage Limitation Under Occlusion,LOCKED (INC. NEG RESULT),Stage 9d (09d_s8fit_lock/),"Under uniform tier-step S8_fit (lam=10, defer=0%), ConvNeXt ranks #1 on all 4 cohorts (Clean 5.67, L2 9.79, L3 22.08, Occ_L3 32.47) vs R34 (10.82/24.83/72.68/68.56) & MBV3 (10.82/61.94/169.76/43.30); ranking 100% invariant vs 0.5*L_script & 1.0*L_script. Under Occ_L3 at defer=20%, ALL uncertainty proxies underperform random_MC200 across all 3 models (R34: 16.54/16.54/0.75 vs 18.68; CNX: 14.29/15.87/14.29 vs 20.72; MBV3: 13.10/14.29/0.00 vs 19.93).",09d_s8fit_lock/cost_utility_s8fit_vs_lscript_defer0.csv | triage_s8fit_3arch_lam10_full4cohort.csv,PRIMARY tables use S8_fit ONLY (0.5*L_script strictly in Supp). Disclose lambda & c_scout as illustrative scenario weights (not field fungicide prices). Report Occ_L3 negative triage finding honestly alongside L2 positive capture for CNX (33.33% vs 18.28%).,Reconciled 10.82 vs 8.25 discrepancy from Stage 8 vs Stage 9b
C10,Leaf-Masked Pre-Filter QC & FP32 TorchScript Prototyping,LOCKED (MODULAR DEPLOY),Stage 9 (09_deploy_demo/),"Leaf-masked luma QC lowers clean shadow false flags to 1.0% (vs 2.1% whole-image; 4.1% any-flag vs 7.5% in v1). Detects blur_L1-L3 100.0%, WB_L3 99.0%, shadow_L2/L3 99.0%/100.0%, jpeg_L3 91.8%, glare_L3 59.8%, occ_L3 12.4% any. TorchScript FP32 s42: MBV3 17.52 MB (124.02 ms CPU / 5.66 ms T4), R34 93.39 MB (319.09 / 6.91 ms), CNX 121.83 MB (329.71 / 9.64 ms).","09_deploy_demo/qc_prefilter_audit.csv (1,360 B) | torchscript_latency_benchmark.csv",Disclose blur_L3 leaf shadow false-flag artifact (18.6% leaf vs 2.1% whole-image) and weak occ_L3 detection (12.4%). Keep ONNX skipped note (onnx_exported=false). Treat edge INT8/FP16/RAM/energy benchmarking as modular/future work unless target journal requires.,Clean shadow false flag reduced: 7.5% any (v1 whole) -> 4.1% any (v4 leaf-masked)
"""

CSV_08 = r"""Gap_ID,Status,Item,Current_Evidence_or_Conflict,Action_Required
G1,CLOSED,Mandal et al. (2021) PDF Table 1 vs Table 2 verification,Page 4 screenshots verified; claim_c3_lock.json & methods_severity_scale_mandal2021_C3.md saved in 10_manuscript_draft/.,None — ready to paste into Methods
G2,OPEN (Verify),Stage 0 station count wording: 47 vs 40,"TRUTH_SOURCE & Exp3 Cell 1 assert 47 stations (33/7/7), while Exp3C hourly grid log & Exp3 handoff text mention 40 stations.",Confirm exact 7-station exclusion reason in Exp3C hourly stress vs Exp3A/B before writing Methods §Data
G3,OPEN (Verify),Static P_clim(R) vector note: Stage 4 vs Stage 8 summary,"Stage 4 stdout/v1 ref prints [0.51543, 0.33310, 0.15148] (train_all mean_p); Stage 8 v4 summary prints p_static_allyear_meanP=[0.491432, 0.342318, 0.166250] and train_core_apr_sep y_cls=[0.522744, 0.349668, 0.127588].",State exact split/scope used in each fusion equation (Stage 4 vs Stage 8) in Methods
G4,OPEN (Doc),Gate 0 permanent scope decision (unlinked cohorts),Unlinked image vs weather cohorts are permanent for this manuscript; real paired photo+weather is out of scope.,"Write explicitly in Abstract, Methods, and Limitations"
G5,OPEN (Doc),"AgroClim license, LWD sensor type/metadata, kernel citations & unused YAML params",Carried over from TRUTH_SOURCE_PLB_PHASE2.md §4.2–4.3 (incl. unused BLIGHTSIM / Mizubuti & Fry YAML params).,Fill exact citations/metadata from INRAE AgroClim docs & repo YAML before submission
G6,OPEN (Doc),Legacy dedup audit trail reconciliation,"Reconcile legacy 19 cosine>=0.92 pairs, Stage 1 dHash<=4 (3 pairs), v1 D4 forensic (374 redundant rows), and v4 DINOv2+CLAHE-SIFT+RANSAC (104 merged edges -> n=643).",Add compact Supplemental Table S1 showing exact dedup cascade
G7,OPEN (Optional),Multi-account Drive ownership & 10_manuscript_draft/ backup,"runs/images_v4/ spans 3 accounts (yahiya.agent, abm.yahiya.67, abm.yahiya.68); 10_manuscript_draft/ created after archive_locks/images_v4_master_lock_2027-01-01/.",Re-snapshot 10_manuscript_draft/ under primary account once pre-drafting pack is finalized
G8,OPEN (Optional),Plant pathologist inter-rater QWK on ±3 pp near_boundary masks,External human review recommended for Val/Test & near_boundary (n=29 test) masks.,Optional / reviewer-dependent; note as limitation if skipped
G9,OPEN (Modular),"Edge hardware INT8/FP16 quantization, peak RAM, energy & end-to-end latency",Current benchmarks are FP32 TorchScript on Colab CPU / T4 GPU only (ONNX skipped).,Keep in modular Deployment subsection; run only if target journal requires edge hardware claims
"""

# Optional live Drive cross-check on edge_paired_bootstrap.csv (read-only, non-fatal)
boot_src = R4 / "09b_alignment_edge_cal/edge_paired_bootstrap.csv"
if boot_src.exists():
    print(f"[INFO] Live Drive {boot_src.name}: {pd.read_csv(boot_src).shape} cols={list(pd.read_csv(boot_src).columns)}")

PAYLOADS = {
    "01_master_table_1A_2B_locked.csv":               CSV_01.encode("utf-8"),
    "02_stress_19cond_3arch_header_locked.csv":       raw_02,
    "03_cost_s8fit_primary_and_triage_d20_lam10.csv": raw_03,
    "04_qc_prefilter_audit_v4_full.csv":              raw_04,
    "05_supp_cost_scale_reconciliation_defer0.csv":   raw_05,
    "06_edge_paired_bootstrap_clean_test.csv":        CSV_06.encode("utf-8"),
    "07_claim_evidence_map.csv":                      CSV_07.encode("utf-8"),
    "08_methods_reproducibility_gaps.csv":            CSV_08.encode("utf-8"),
}

manifest_rows = []
print("\n[SAVED TO runs/images_v4/10_manuscript_draft/]")
for fname, data in sorted(PAYLOADS.items()):
    status = atomic_write_bytes(OUT_DIR / fname, data)
    h = sha256_bytes(data)
    match_flag = "EXACT" if h == EXPECTED_SHA[fname] else f"DIFF(exp={EXPECTED_SHA[fname][:12]})"
    print(f"  [{status:9s}] {fname:48s} | {len(data):6d} B | sha256={h[:16]}... | {match_flag}")
    manifest_rows.append({"filename": fname, "bytes": len(data), "sha256": h})

manifest_bytes = pd.DataFrame(manifest_rows).to_csv(index=False).encode("utf-8")
m_status = atomic_write_bytes(OUT_DIR / "README_manifest_sha256.csv", manifest_bytes)
print(f"  [{m_status:9s}] {'README_manifest_sha256.csv':48s} | {len(manifest_bytes):6d} B | sha256={sha256_bytes(manifest_bytes)[:16]}...")

# Optional clean zip backup inside OUT_DIR (all 8 CSVs + manifest + existing C3 files)
zip_path = OUT_DIR / "10_manuscript_draft_master_pack_v4.zip"
tmp_zip = OUT_DIR / ".10_manuscript_draft_master_pack_v4.zip.tmp"
with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fname in sorted(PAYLOADS.keys()) + ["README_manifest_sha256.csv"]:
        zf.write(OUT_DIR / fname, arcname=f"10_manuscript_draft/{fname}")
os.replace(tmp_zip, zip_path)
print(f"\n[OK] Zip snapshot saved: {zip_path.name} ({zip_path.stat().st_size} B)")
print(f"[OK] Total files in OUT_DIR: {len([p for p in OUT_DIR.iterdir() if p.is_file()])}")
print("=== DONE_MD_CELL01 ===")


# # **`Cell 04 | MD_CELL02: Read-Only Gap Audit (G2, G3, G5, G6, G7)`**

# In[8]:

# ==============================================================================
# Cell 04 | MD_CELL02: Read-Only Gap Audit (G2, G3, G5, G6, G7)
# Runtime: CPU only | Safe: read-only on all upstream/sealed dirs
# Writes ONLY: runs/images_v4/10_manuscript_draft/md_cell02_gap_audit.json
# ==============================================================================
import os
import json
import hashlib
import tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

WORKSPACE_ROOT = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
FROZEN_DIR = WORKSPACE_ROOT / "frozen_sensor"
AGROCLIM_DIR = WORKSPACE_ROOT / "clean_outputs" / "agroclim_clean"
DATA_REG_DIR = WORKSPACE_ROOT / "data_registry"
RUNS_DIR = WORKSPACE_ROOT / "runs"
V4_DIR = RUNS_DIR / "images_v4"
DRAFT_DIR = V4_DIR / "10_manuscript_draft"
ARCHIVE_LOCK_DIR = WORKSPACE_ROOT / "archive_locks" / "images_v4_master_lock_2027-01-01"
OUT_JSON = DRAFT_DIR / "md_cell02_gap_audit.json"

# Active-workspace safety guard (prevents hitting duplicate Workspace folder)
assert WORKSPACE_ROOT.exists(), f"Workspace missing: {WORKSPACE_ROOT}"
assert (DRAFT_DIR / "claim_c3_lock.json").exists(), (
    "Guard failed: claim_c3_lock.json not found in active 10_manuscript_draft/. "
    "Check that Drive is mounted under the primary workspace (yahiya.agent@gmail.com)."
)
assert (WORKSPACE_ROOT / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md").exists(), (
    "Guard failed: root TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md missing."
)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json_safe(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

def find_first(base: Path, pattern: str):
    if not base.exists():
        return None
    hits = sorted(base.rglob(pattern))
    return hits[0] if hits else None

print("=== START_MD_CELL02 ===")
utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
print(f"UTC: {utc_now} | Workspace: {WORKSPACE_ROOT}")

audit = {
    "stage": "md_cell02_gap_audit",
    "generated_utc": utc_now,
    "workspace_root": str(WORKSPACE_ROOT),
    "G2_station_audit": {},
    "G3_p_clim_audit": {},
    "G5_metadata_yaml_audit": {},
    "G6_dedup_lineage_audit": {},
    "G7_sync_and_backup_audit": {},
}

# ------------------------------------------------------------------------------
# [G2] 47 vs 40 Stations & spatial_split Source Reconciliation
# ------------------------------------------------------------------------------
print("\n[G2] STATION COUNT (47 vs 40) & SPATIAL SPLIT AUDIT")
sm_path = FROZEN_DIR / "sensor_metadata.json"
sm = read_json_safe(sm_path)
if sm is not None:
    hits_40 = {k: v for k, v in sm.items() if "40" in str(v) or "station" in k.lower()}
    audit["G2_station_audit"]["sensor_metadata_station_fields"] = hits_40
    print(" sensor_metadata station/40 fields:", json.dumps(hits_40, ensure_ascii=False)[:1200])

sfr_path = FROZEN_DIR / "sensor_fusion_ready.parquet"
exp3b_path = AGROCLIM_DIR / "exp3_run_v3_direct_prob_and_resilience" / "exp3b_predictions_all.parquet"
if not exp3b_path.exists():
    exp3b_path = find_first(AGROCLIM_DIR, "exp3b_predictions_all.parquet")
feat_path = AGROCLIM_DIR / "agroclim_exp3_features_v2.parquet"
sp_lock_path = AGROCLIM_DIR / "spatial_split_v3_locked.csv"
if not sp_lock_path.exists():
    sp_lock_path = find_first(AGROCLIM_DIR, "spatial_split_v3_locked.csv")

sfr_df = pd.read_parquet(sfr_path) if sfr_path.exists() else None
if sfr_df is not None:
    sfr_df["station_id"] = sfr_df["station_id"].astype(str).str.strip()
    sp_col = "spatial_split" if "spatial_split" in sfr_df.columns else next(
        (c for c in sfr_df.columns if "spatial" in c.lower()), None
    )
    print(f" sensor_fusion_ready rows={len(sfr_df):,}, n_stations={sfr_df['station_id'].nunique()}, cols={list(sfr_df.columns)}")
    audit["G2_station_audit"]["sensor_fusion_ready_rows"] = int(len(sfr_df))
    audit["G2_station_audit"]["sensor_fusion_ready_cols"] = list(sfr_df.columns)
    if sp_col:
        sfr_sp_map = (
            sfr_df.groupby(sp_col)["station_id"]
            .agg(n_rows="count", n_stations="nunique", stations=lambda s: sorted(s.unique().tolist()))
        )
        g2_sfr = {}
        for sp, r in sfr_sp_map.iterrows():
            g2_sfr[str(sp)] = {"n_rows": int(r["n_rows"]), "n_stations": int(r["n_stations"]), "stations": r["stations"]}
            print(f"  split={sp:6s} | rows={int(r['n_rows']):6,d} | n_st={int(r['n_stations']):2d} | {r['stations']}")
        audit["G2_station_audit"]["sensor_fusion_ready_by_split"] = g2_sfr

def load_station_split(df_in, prefer_cols=("spatial_split", "spatial_split_v3")):
    st_c = next((c for c in df_in.columns if c.lower() in ("station_id", "station", "poste", "num_poste")), None)
    sp_c = next((c for c in prefer_cols if c in df_in.columns), None)
    if sp_c is None:
        sp_c = next((c for c in df_in.columns if "split" in c.lower() and "temp" not in c.lower()), None)
    if not st_c or not sp_c:
        return None, st_c, sp_c
    tmp = df_in[[st_c, sp_c]].drop_duplicates().copy()
    tmp[st_c] = tmp[st_c].astype(str).str.strip()
    tmp[sp_c] = tmp[sp_c].astype(str).str.strip().str.lower().replace({"val": "valid"})
    return dict(zip(tmp[st_c], tmp[sp_c])), st_c, sp_c

split_sources = {}
if sp_lock_path and sp_lock_path.exists():
    d, _, _ = load_station_split(pd.read_csv(sp_lock_path))
    if d:
        split_sources["spatial_split_v3_locked.csv"] = d
if exp3b_path and exp3b_path.exists():
    e3b = pd.read_parquet(exp3b_path)
    d, _, _ = load_station_split(e3b)
    if d:
        split_sources["exp3b_predictions_all.parquet"] = d
if feat_path.exists():
    fv2_cols = pd.read_parquet(feat_path, columns=None).columns.tolist()
    keep = [c for c in fv2_cols if c == "station_id" or "spatial_split" in c.lower()]
    if len(keep) > 1:
        fv2 = pd.read_parquet(feat_path, columns=keep)
        for c in keep:
            if c != "station_id":
                d, _, _ = load_station_split(fv2[["station_id", c]], prefer_cols=(c,))
                if d:
                    split_sources[f"features_v2[{c}]"] = d

if "exp3b_predictions_all.parquet" in split_sources:
    ref = split_sources["exp3b_predictions_all.parquet"]
    match_summary = {}
    for name, mp in split_sources.items():
        common = sorted(set(ref) & set(mp))
        n_eq = sum(1 for k in common if ref[k] == mp[k])
        pct = 100.0 * n_eq / len(common) if common else 0.0
        match_summary[name] = {"n_stations": len(mp), "common": len(common), "exact_match": n_eq, "pct": round(pct, 2)}
        print(f"  split_compare vs exp3b: {name:32s} -> {n_eq}/{len(common)} ({pct:.2f}%)")
    audit["G2_station_audit"]["split_source_match_vs_exp3b"] = match_summary
    audit["G2_station_audit"]["locked_exp3b_station_map"] = {
        sp: sorted([k for k, v in ref.items() if v == sp]) for sp in sorted(set(ref.values()))
    }

brk_path = find_first(AGROCLIM_DIR, "*station_breakdown*.csv")
if brk_path and brk_path.exists():
    brk = pd.read_csv(brk_path)
    st_c = next((c for c in brk.columns if "station" in c.lower()), None)
    tr_c = next((c for c in brk.columns if "track" in c.lower() or "split" in c.lower()), None)
    print(f" station_breakdown: {brk_path.relative_to(WORKSPACE_ROOT)} rows={len(brk)}")
    if st_c and tr_c:
        brk[st_c] = brk[st_c].astype(str).str.strip()
        by_tr = brk.groupby(tr_c)[st_c].agg(n_st="nunique", ids=lambda s: sorted(s.unique().tolist()))
        g2_brk = {}
        seen = set()
        for tr, r in by_tr.iterrows():
            ids = r["ids"]
            seen.update(ids)
            g2_brk[str(tr)] = {"n_stations": int(r["n_st"]), "stations": ids}
            print(f"  track={str(tr):20s} | n_st={int(r['n_st']):2d}")
        print(f"  union unique stations in breakdown = {len(seen)}")
        if "exp3b_predictions_all.parquet" in split_sources:
            missing_from_brk = sorted(set(split_sources["exp3b_predictions_all.parquet"]) - seen)
            print(f"  in exp3b but NOT in breakdown ({len(missing_from_brk)}): {missing_from_brk}")
            audit["G2_station_audit"]["missing_from_station_breakdown"] = {
                st: split_sources["exp3b_predictions_all.parquet"][st] for st in missing_from_brk
            }
        audit["G2_station_audit"]["station_breakdown"] = g2_brk

# Check exp3_run_v4_hourly_stress*
hourly_dirs = sorted([p for p in AGROCLIM_DIR.glob("*hourly*") if p.is_dir()]) if AGROCLIM_DIR.exists() else []
h_info = {}
for hd in hourly_dirs:
    files = sorted([f.name for f in hd.iterdir() if f.is_file()])
    h_info[hd.name] = {"files": files[:25]}
    for jf in hd.glob("*.json"):
        jd = read_json_safe(jf)
        if isinstance(jd, dict):
            st_keys = {k: v for k, v in jd.items() if "station" in k.lower() or "40" in str(v) or "47" in str(v)}
            if st_keys:
                h_info[hd.name][jf.name] = st_keys
    for pf in list(hd.glob("*.parquet")) + list(hd.glob("*.csv")):
        if pf.stat().st_size < 50 * 1024 * 1024 and ("pred" in pf.name.lower() or "station" in pf.name.lower()):
            try:
                tmp = pd.read_parquet(pf) if pf.suffix == ".parquet" else pd.read_csv(pf)
                st_c = next((c for c in tmp.columns if "station" in c.lower()), None)
                if st_c:
                    sts = sorted(tmp[st_c].astype(str).str.strip().unique().tolist())
                    h_info[hd.name][f"{pf.name}_n_stations"] = len(sts)
                    print(f"  hourly file {hd.name}/{pf.name}: n_stations={len(sts)}")
            except Exception as e:
                h_info[hd.name][f"{pf.name}_err"] = str(e)
audit["G2_station_audit"]["hourly_stress_dirs"] = h_info
if not hourly_dirs:
    print("  [INFO] No *hourly* directory found under agroclim_clean/")

# ------------------------------------------------------------------------------
# [G3] Exact P_clim(R) Scope Reconciliation (3 Vectors)
# ------------------------------------------------------------------------------
print("\n[G3] STATIC P_clim(R) VECTOR SCOPE RECONCILIATION")
targets = {
    "meta_train_core_apr_sep_ref": np.array([0.522744, 0.349668, 0.127588]),
    "s4_fusion_summary_ref":       np.array([0.515427, 0.333097, 0.151476]),
    "s8_static_allyear_ref":       np.array([0.491432, 0.342318, 0.166250]),
}

s4_sum_path = find_first(V4_DIR / "04_fusion", "*summary*.json")
s8_sum_path = find_first(V4_DIR / "08_monthly_fusion_utility", "*summary*.json")
s8_v1_path = find_first(RUNS_DIR / "images_v1" / "08_monthly_fusion_utility", "*summary*.json")

for label, p in [("s4_v4", s4_sum_path), ("s8_v4", s8_sum_path), ("s8_v1", s8_v1_path)]:
    jd = read_json_safe(p) if p else None
    if isinstance(jd, dict):
        pkeys = {k: v for k, v in jd.items() if any(t in k.lower() for t in ("p_clim", "prior", "static", "seasonal", "p_img", "scope", "match"))}
        audit["G3_p_clim_audit"][f"{label}_summary_keys"] = pkeys
        print(f" {label} ({p.name}): {json.dumps(pkeys, ensure_ascii=False)[:900]}")

if sfr_df is not None:
    p_cols = [c for c in ["ens_p_low", "ens_p_mod", "ens_p_high"] if c in sfr_df.columns]
    if len(p_cols) != 3:
        p_cols = sorted([c for c in sfr_df.columns if c.startswith("ens_p_") or c.startswith("p_")])[:3]
    y_col = "y_cls" if "y_cls" in sfr_df.columns else next((c for c in sfr_df.columns if "y_cls" in c.lower() or c == "risk_cls"), None)
    sp_col = "spatial_split" if "spatial_split" in sfr_df.columns else None
    yr_col = "year" if "year" in sfr_df.columns else None
    mo_col = "month" if "month" in sfr_df.columns else None
    apr_col = "is_apr_sep" if "is_apr_sep" in sfr_df.columns else None
    print(f" detected cols: p_cols={p_cols}, y_col={y_col}, sp_col={sp_col}, yr_col={yr_col}, mo_col={mo_col}, apr_col={apr_col}")

    candidates = []
    splits = [("all_splits", pd.Series(True, index=sfr_df.index))]
    if sp_col:
        splits.append(("train_only", sfr_df[sp_col].astype(str).str.lower() == "train"))
    eras = [("all_years", pd.Series(True, index=sfr_df.index))]
    if yr_col:
        eras.append(("le_2019", sfr_df[yr_col] <= 2019))
        eras.append(("le_2022", sfr_df[yr_col] <= 2022))
    seasons = [("all_months", pd.Series(True, index=sfr_df.index))]
    if apr_col:
        seasons.append(("apr_sep", sfr_df[apr_col].astype(bool)))
    elif mo_col:
        seasons.append(("apr_sep", sfr_df[mo_col].isin([4, 5, 6, 7, 8, 9])))

    for s_nm, s_m in splits:
        for e_nm, e_m in eras:
            for m_nm, m_m in seasons:
                sub = sfr_df[s_m & e_m & m_m]
                if len(sub) == 0:
                    continue
                if len(p_cols) == 3:
                    v = sub[p_cols].mean(axis=0).to_numpy(dtype=float)
                    candidates.append((f"{s_nm}|{e_nm}|{m_nm}|meanP", len(sub), v))
                if y_col:
                    vc = sub[y_col].value_counts(normalize=True)
                    vals = sorted(sub[y_col].dropna().unique().tolist())
                    if len(vals) == 3:
                        v = np.array([vc.get(k, 0.0) for k in vals], dtype=float)
                        candidates.append((f"{s_nm}|{e_nm}|{m_nm}|y_cls", len(sub), v))

    best_matches = {}
    for t_name, t_vec in targets.items():
        scored = sorted(
            [(float(np.max(np.abs(v - t_vec))), nm, n, np.round(v, 6).tolist()) for nm, n, v in candidates],
            key=lambda x: x[0]
        )
        best_matches[t_name] = scored[:3]
        print(f"  TARGET {t_name} = {t_vec.tolist()}")
        for dmax, nm, n, vlist in scored[:3]:
            print(f"    max|d|={dmax:.6f} | n={n:6d} | {nm:40s} | {vlist}")
    audit["G3_p_clim_audit"]["closest_recomputed_matches"] = best_matches

# ------------------------------------------------------------------------------
# [G5] License, LWD Sensor Metadata, Citations & Unused YAML Params
# ------------------------------------------------------------------------------
print("\n[G5] SENSOR METADATA, LICENSE/LWD TODOs & FUSION CONFIG YAML")
if sm is not None:
    raw_sm = json.dumps(sm, indent=2, ensure_ascii=False)
    print(f" sensor_metadata.json ({len(raw_sm)} chars):")
    print(raw_sm if len(raw_sm) <= 6000 else raw_sm[:6000] + "\n ...[TRUNCATED]")
    audit["G5_metadata_yaml_audit"]["sensor_metadata"] = sm if len(raw_sm) <= 20000 else {
        k: v for k, v in sm.items() if any(t in k.lower() or t in str(v).lower() for t in ("todo", "license", "etalab", "lwd", "sensor", "cit", "note", "url"))
    }

fc_path = FROZEN_DIR / "fusion_config.yaml"
if fc_path.exists():
    raw_fc = fc_path.read_text(encoding="utf-8")
    print(f"\n fusion_config.yaml ({len(raw_fc)} chars):")
    print(raw_fc if len(raw_fc) <= 6000 else raw_fc[:6000] + "\n ...[TRUNCATED]")
    audit["G5_metadata_yaml_audit"]["fusion_config_yaml_text"] = raw_fc
    flag_lines = [ln.strip() for ln in raw_fc.splitlines() if any(t in ln.lower() for t in ("pending", "todo", "blightsim", "mizubuti", "lateblight", "lb2004", "alpha", "pairing", "gamma"))]
    audit["G5_metadata_yaml_audit"]["fusion_config_flagged_lines"] = flag_lines
else:
    print(" [MISSING] frozen_sensor/fusion_config.yaml")

pc_path = WORKSPACE_ROOT / "pipeline_config.yaml"
if pc_path.exists():
    raw_pc = pc_path.read_text(encoding="utf-8")
    pc_flags = [ln.strip() for ln in raw_pc.splitlines() if any(t in ln.lower() for t in ("pending", "todo", "active_image_version", "license"))]
    audit["G5_metadata_yaml_audit"]["pipeline_config_flags"] = pc_flags
    print(" pipeline_config.yaml flags:", pc_flags)

# ------------------------------------------------------------------------------
# [G6] images_v1 -> images_v4 Dedup Lineage & Legacy 19 / 3 / 374 Audit
# ------------------------------------------------------------------------------
print("\n[G6] DEDUP LINEAGE (images_v1 -> v4) & LEGACY COUNTS")
lineage = {}
for ver in ["images_v1", "images_v2", "images_v3", "images_v4"]:
    m_dir = RUNS_DIR / ver / "01_manifest"
    entry = {"manifest_dir_exists": m_dir.exists(), "files": []}
    if m_dir.exists():
        for f in sorted(m_dir.iterdir()):
            if f.is_file():
                entry["files"].append({"name": f.name, "bytes": int(f.stat().st_size)})
        man_csv = next((f for f in m_dir.glob("*manifest*.csv")), None)
        if man_csv:
            mdf = pd.read_csv(man_csv)
            sp_c = next((c for c in ("split", "subset", "img_split") if c in mdf.columns), None)
            entry["manifest_rows"] = int(len(mdf))
            if sp_c:
                entry["split_counts"] = {str(k): int(v) for k, v in mdf[sp_c].value_counts().to_dict().items()}
        for jf in sorted(m_dir.glob("*.json")):
            jd = read_json_safe(jf)
            if isinstance(jd, dict):
                entry[jf.name] = {
                    k: v for k, v in jd.items()
                    if any(t in k.lower() for t in ("n_", "count", "dup", "dhash", "cos", "sift", "ransac", "merge", "cross", "sha", "total", "split", "rescue", "drop"))
                }
        for pf in sorted(m_dir.glob("*pair*.csv")) + sorted(m_dir.glob("*dup*.csv")):
            try:
                pdf = pd.read_csv(pf)
                entry[f"{pf.name}_rows"] = int(len(pdf))
            except Exception as e:
                entry[f"{pf.name}_err"] = str(e)
    dr_dir = DATA_REG_DIR / ver
    if dr_dir.exists():
        entry["data_registry_files"] = [
            {"name": f.name, "MB": round(f.stat().st_size / (1024**2), 2), "excluded_bak": "bak" in f.name.lower()}
            for f in sorted(dr_dir.iterdir()) if f.is_file()
        ]
    lineage[ver] = entry
    print(f" {ver}: rows={entry.get('manifest_rows')} | split={entry.get('split_counts')} | files={[x['name'] for x in entry['files']]}")
audit["G6_dedup_lineage_audit"] = lineage

# Scan data_registry/images_v4 & runs/images_v1 for legacy 19/3/374 hints
for cand_name in ["*pair*.csv", "*dedup*.json", "*forensic*.json", "*audit*.json"]:
    for root_lbl, rdir in [("data_registry", DATA_REG_DIR), ("runs_v1", RUNS_DIR / "images_v1" / "01_manifest")]:
        if rdir.exists():
            for fp in sorted(rdir.rglob(cand_name)):
                rel = str(fp.relative_to(WORKSPACE_ROOT))
                if fp.suffix == ".csv":
                    try:
                        n_r = len(pd.read_csv(fp))
                        print(f"  found CSV: {rel} (rows={n_r})")
                    except Exception:
                        pass
                else:
                    print(f"  found JSON: {rel} ({fp.stat().st_size} B)")

# ------------------------------------------------------------------------------
# [G7] Root Sync SHA-256 Check, Manifest Verification & Light Backup Size
# ------------------------------------------------------------------------------
print("\n[G7] ROOT SYNC CHECK & LIGHT BACKUP SIZE")
root_ts = WORKSPACE_ROOT / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md"
arch_ts = ARCHIVE_LOCK_DIR / "TRUTH_SOURCE_PLB_PHASE2_UPDATE_IMAGES_V4.md"
root_sha = sha256_file(root_ts) if root_ts.exists() else None
arch_sha = sha256_file(arch_ts) if arch_ts.exists() else None
ts_match = (root_sha is not None and root_sha == arch_sha)
print(f" root TRUTH_SOURCE: {root_ts.stat().st_size if root_ts.exists() else 'MISSING'} B | sha={str(root_sha)[:16]}...")
print(f" arch TRUTH_SOURCE: {arch_ts.stat().st_size if arch_ts.exists() else 'MISSING'} B | sha={str(arch_sha)[:16]}...")
print(f" root == archive SHA match: {ts_match}")

def dir_sizes(base: Path):
    tot = no_pt = no_pt_npz = cnt = 0
    if not base.exists():
        return {"exists": False}
    for f in base.rglob("*"):
        if f.is_file():
            sz = f.stat().st_size
            ext = f.suffix.lower()
            cnt += 1
            tot += sz
            if ext not in (".pt", ".pth"):
                no_pt += sz
                if ext != ".npz":
                    no_pt_npz += sz
    return {
        "files": cnt,
        "total_MB": round(tot / (1024**2), 2),
        "no_pt_MB": round(no_pt / (1024**2), 2),
        "no_pt_npz_MB": round(no_pt_npz / (1024**2), 2),
    }

sizes = {
    "runs/images_v4": dir_sizes(V4_DIR),
    "runs/images_v4/10_manuscript_draft": dir_sizes(DRAFT_DIR),
    "frozen_sensor": dir_sizes(FROZEN_DIR),
    "data_registry/images_v4": dir_sizes(DATA_REG_DIR / "images_v4"),
}
for k, v in sizes.items():
    print(f"  size {k:36s}: {v}")

# Verify 10_manuscript_draft README manifest SHA-256
man_sha_csv = DRAFT_DIR / "README_manifest_sha256.csv"
man_check = {}
if man_sha_csv.exists():
    mdf = pd.read_csv(man_sha_csv)
    for _, row in mdf.iterrows():
        fp = DRAFT_DIR / str(row["filename"])
        live_sha = sha256_file(fp) if fp.exists() else None
        man_check[str(row["filename"])] = {
            "exists": fp.exists(),
            "match": (live_sha == str(row["sha256"])),
        }
    n_ok = sum(1 for v in man_check.values() if v["match"])
    print(f"  10_manuscript_draft manifest check: {n_ok}/{len(man_check)} EXACT")

audit["G7_sync_and_backup_audit"] = {
    "root_truth_source_bytes": int(root_ts.stat().st_size) if root_ts.exists() else None,
    "root_truth_source_sha256": root_sha,
    "archive_truth_source_sha256": arch_sha,
    "root_equals_archive_sha": ts_match,
    "sizes": sizes,
    "manuscript_manifest_check": man_check,
}

# ------------------------------------------------------------------------------
# Atomic Write (with .bak_<timestamp> if overwriting prior md_cell02_gap_audit.json)
# ------------------------------------------------------------------------------
if OUT_JSON.exists():
    bak_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bak_path = OUT_JSON.with_suffix(f".json.bak_{bak_ts}")
    bak_path.write_bytes(OUT_JSON.read_bytes())
    print(f"\n[BACKUP] Saved prior audit -> {bak_path.name}")

fd, tmp_path = tempfile.mkstemp(prefix=".md_cell02_", suffix=".tmp", dir=str(DRAFT_DIR))
try:
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, OUT_JSON)
finally:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)

out_sha = sha256_file(OUT_JSON)
print(f"\n[OK] Saved: {OUT_JSON} ({OUT_JSON.stat().st_size:,} B | sha256={out_sha[:16]}...)")
print("=== DONE_MD_CELL02 ===")
