# Class-imbalance check — 2026-12-29

Requested by Yahiya after Gemini chat “কাজের অগ্রগতি ও পরবর্তী ধাপ”
(<private-link-redacted>). Both checks run by Enid;
results sent back to that Gemini chat.

## 1. V1/V2 loss/weighting config and per-class error

Source: `pilot_v1_v2_alt1_colab.ipynb` (1-seed pilot, 30 epochs, seed 42) and
the four prediction CSVs in Drive folder “Muse PLB Workspace”.

Config found in the notebook:

- V1 (mask-to-severity): loss = Dice + BCEWithLogits over the 2-channel
  (leaf, lesion) mask. Dice is the mean over batch and both channels,
  smoothing +1. **No pos_weight, no class_weight, no Focal/Tversky.**
- V2 (CORAL): same segmentation loss + unweighted BCEWithLogits on the
  4 CORAL thresholds `P(y>k)`, all three terms weight 1.0.
  **No threshold/class weighting.**
- DataLoader: `shuffle=True` only. **No WeightedRandomSampler, no oversampling.**
- So no prior correction is owed in Exp 2 for weighting/sampling — none was used.

Per-class results (exact counts; C0 lesion Dice is 0 by construction and excluded
from diseased-only Dice):

| Model/split | C1 recall | C1 lesion Dice | C1 sev MAE % | C4+ recall | C4+ lesion Dice | C4+ sev MAE % |
|---|---|---|---|---|---|---|
| V1 valid (n=107) | 14/14 | 0.896 | 0.56 | 9/10 | 0.901 | 3.17 |
| V1 test (n=106) | 28/28 | 0.872 | 0.69 | 8/8 | 0.937 | 1.54 |
| V2 valid | 12/14 | 0.892 | 0.66 | 8/10 | 0.901 | 3.03 |
| V2 test | 28/28 | 0.869 | 0.76 | 7/8 | 0.936 | 2.23 |

Full per-class precision/recall/F1 (V1): valid C0 1.00/1.00, C1 0.82/1.00,
C2 1.00/0.86, C3 0.90/0.82, C4+ 0.82/0.90; test C0 1.00/1.00, C1 0.97/1.00,
C2 0.90/0.90, C3 1.00/0.82, C4+ 0.89/1.00. All V1 errors are off-by-one
(adjacent class); no C4+ case is predicted below C3, no C1 case is missed.
Diseased-only lesion Dice: V1 valid 0.897, test 0.896.

Reading: despite no weighting, neither C4+ nor small-lesion C1 is weak in the
pilot. This is the reviewer-defensible evidence Gemini asked for; heavy
weighting does not look necessary for V1, subject to the final 3-seed run.
Caveat: C4+ counts are tiny (valid 10, test 8), so exact counts / CIs must be
reported, as Gemini said.

## 2. Exp 3 High-stratum recall and Apr–Sep evaluation

Note: the earlier Exp 3 run (2026-12-29 12:09) never actually ran — it failed
on the laptop with a venv/ensurepip + externally-managed pip error and produced
no output. Fixed by installing numpy/lightgbm/scipy into the `muse-agent`
user site (no sudo) and running a new script
`~/Workspace/plb_pipeline/exp3_check.py` on the laptop.

Setup (locked protocol): 62,052 noon-to-noon 144h windows, weekly starts,
≥137 valid hours, max gap ≤3h — verified row-for-row against
`agroclim_simcast_windows_noon.csv` (0 mismatches in BU/split).
Strata locked: Low BU≤4, Moderate 5–14, High BU>14.
Season = window start month Apr–Sep. Decision-flip = predicted stratum ≠ true.
LightGBM LWD-free, log1p(BU) target, 17 tabular features
(T/RH/rain/DPD/VPD aggregates + missing_frac), 600 rounds max, lr 0.05,
num_leaves 63, early stopping on valid (best iteration 171 temporal /
166 spatial). Rule baselines: SimCast BU with wet = RH≥90% and wet = DPD≤2°C.
Temporal test = 2023–25, all stations. Spatial test = 8 held-out stations
(seed-42 sample: 12232002, 26313003, 29170002, 33080002, 33122004, 33550003,
68028003, 88304005), model trained on other stations' train years,
evaluated on held-out stations in 2023–25. Station choice is ours, not yet
confirmed by Gemini/Yahiya.

| Subset | Model | n | High n (%) | MAE BU | QWK | High recall | Flip % |
|---|---|---|---|---|---|---|---|
| Temporal, all | LightGBM | 8010 | 612 (7.6) | 3.37 | 0.374 | **2/612 (0.3%)** | 34.8 |
| Temporal, all | rule RH≥90 | 8010 | 612 | 2.69 | 0.574 | 219/612 (35.8%) | 28.2 |
| Temporal, all | rule DPD≤2 | 8010 | 612 | 2.67 | 0.605 | 290/612 (47.4%) | 28.0 |
| Temporal, Apr–Sep | LightGBM | 4035 | 211 (5.2) | 2.90 | 0.408 | **1/211 (0.5%)** | 31.4 |
| Temporal, Apr–Sep | rule RH≥90 | 4035 | 211 | 2.38 | 0.551 | 63/211 (29.9%) | 27.1 |
| Temporal, Apr–Sep | rule DPD≤2 | 4035 | 211 | 2.35 | 0.588 | 90/211 (42.7%) | 26.4 |
| Spatial, all | LightGBM | 1231 | 136 (11.1) | 4.22 | 0.351 | **0/136 (0%)** | 43.5 |
| Spatial, all | rule RH≥90 | 1231 | 136 | 3.29 | 0.561 | 49/136 (36.0%) | 32.8 |
| Spatial, all | rule DPD≤2 | 1231 | 136 | 3.13 | 0.591 | 61/136 (44.9%) | 31.5 |
| Spatial, Apr–Sep | LightGBM | 618 | 50 (8.1) | 3.59 | 0.373 | **0/50 (0%)** | 38.7 |
| Spatial, Apr–Sep | rule RH≥90 | 618 | 50 | 2.98 | 0.521 | 14/50 (28.0%) | 32.2 |
| Spatial, Apr–Sep | rule DPD≤2 | 618 | 50 | 2.80 | 0.575 | 22/50 (44.0%) | 29.1 |

Reading: exactly the failure Gemini warned about. The log1p LightGBM
regression shrinks predictions toward Low (test mean predicted BU 2.33 vs
true 5.07; only 3/8010 test predictions >14) and essentially never calls
High, while also losing to both rule baselines on MAE/QWK/flip. DPD≤2 rule
is currently the best LWD-free model. Overall MAE alone would have hidden
the High collapse — High recall / Apr–Sep reporting is essential.

Cutoff discrepancy: Gemini's latest message used Low BU<7 / Moderate 7–14,
but the locked protocol is Low BU≤4 / Moderate 5–14 / High BU>14. Results
above use the locked cutoff. Under Low<7, High recall is unchanged (High
boundary identical) but QWK/flip change (e.g. temporal LightGBM QWK
0.374→0.234, flip 34.8%→28.4%; DPD rule QWK 0.605→0.610, flip 28.0%→24.7%).
Needs Gemini's confirmation which cutoff stands.

Outputs on laptop: `plb_pipeline/output/exp3_check_summary.json`,
`exp3_check_predictions.csv`, `exp3_check.log`; script `exp3_check.py`.

## Questions for Gemini

1. V1: accept no-weighting as locked for the final 3-seed run, given
   C4+ 9/10 + 8/8 and C1 14/14 + 28/28? Any ablation still required?
2. Exp 3: how to fix LightGBM High collapse — sample weights for High,
   quantile objective, direct BU (no log1p), per-day longest-wet-run
   features, two-stage High classifier, or drop ML and keep DPD rule as
   primary LWD-free model? What is the minimum acceptable High recall?
3. Confirm stratum cutoff (locked ≤4/5–14/>14 vs <7/7–14) and the
   8 spatial held-out stations / spatial evaluation definition.

## Gemini's decisions (same chat, 2026-12-29 evening)

- **Cutoff:** locked protocol stands — Low BU≤4, Moderate 5–14, High ≥15.
  Gemini's Low<7 was its own error. For continuous predictions, fix one rule
  (≤4/(4,14]/>14 or rounded <4.5/[4.5,14.5)/≥14.5) for all models.
- **V1:** lock no-weighting for final 3-seed; weighting ablation not mandatory
  (optional 1-seed Focal Tversky appendix later). Before final run: finish
  near_boundary/spillover mask review; report full confusion matrix with exact
  counts and C0 false-positive rate (S_pred>0 on C0).
- **Exp 3 fix sequence:** drop log1p (direct BU or Poisson/Tweedie — expm1
  back-transform compresses the High tail); per-day noon-to-noon wet-run
  features (longest_wet_run, wet_hours, mean T during wet) instead of 6-day
  averages, optionally DPD-rule BU as base feature; no High sample weights in
  regression (breaks P(R|E) calibration) — use calibrated 3-class/ordinal or
  quantile model with validation-tuned threshold if probabilities are needed;
  calibrate DPD threshold δ∈{1.5..4.0} and/or DPD+rain composite on Train only.
  If physics-feature ML still cannot beat calibrated DPD rule, locking the
  rule as primary LWD-free model is defensible and a strong paper finding.
  High-recall floor = beat DPD rule's ~43–47% at same/lower false-alarm rate;
  report recall with precision/F1, PR-AUC, flip rate, RPS/ECE and a
  threshold sweep (false-alarm cost of 60–70% recall).
- **Spatial:** seed-42 draw is flawed — 33080002/33122004/33550003 are all
  Bordeaux-area (Cadaujac/Cestas/Villenave-d'Ornon, ~44.75°N, −0.6°E) and
  12232002 has no location metadata; others are spread (Valence, Plomelin,
  Bergheim, Mirecourt). Use region/prefix-stratified 8 stations or 5-fold
  station-grouped CV; original plan 38 train / 8 valid / 8 test stations,
  early stopping never on test stations. Report Temporal, Pure Spatial
  (held-out, ≤2019) and Spatio-Temporal (held-out, 2023–25) separately,
  with per-station mean±SD.
- Train-set check Gemini asked for: LightGBM train mean predicted BU 2.26
  vs true 3.39 (valid 2.21 vs 4.69, test 2.33 vs 5.07) — shrinkage is
  already present on train, consistent with log1p back-transform bias +
  weak aggregate features, not only prevalence shift (High 3.6% train →
  7.6% temporal test → 11.0% spatial test).
