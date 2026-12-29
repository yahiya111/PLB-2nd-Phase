# Station split lock + Revised Exp 3 — 2026-12-29

Yahiya's instruction: Gemini reviews all previous experiments first, then both
pending steps start (station split fix + revised Exp 3). Code may be taken from
Gemini; Enid may fix it herself or via Gemini.

Gemini review chat: "সকল Experiment Review ও পরবর্তী দুই ধাপ"
<private-link-redacted>

## Gemini review disposition (A–I)
- A pairing leakage simulation: Appendix/motivation only.
- B sensor audit + lambda pairing: keep audit table; remove lambda-sweep
  pseudo-pairing from main paper (Appendix stress-test at most).
- C severity C0–C4+: main result (data lock); mask review remains.
- D visual audit/leakage: main result (hygiene); pHash pairs to Appendix.
- E V1/V2 pilot: pilot only; 3-seed rerun, mask review, exact confusion
  matrix, C0 FP rate, Exp 2 temperature calibration remain.
- F AgroClim proxy strata: superseded, not in paper; QC/audit in Data section.
- G SimCast noon-to-noon: main result (target lock); Sparks et al. 2014
  MS-table cross-check remains.
- H Exp 3 log1p rerun: superseded by revised Exp 3 below.
- I imbalance/cutoff: locked; DPD rule ~43–47% High recall = empirical floor.
- Priority: (1) station split + revised Exp 3, (2) mask review + V1 3-seed +
  Exp 2, (3) Exp 4 decision layer + stress tests, (4) literature cross-check.

## 1. Station split (locked, seed 42)
Eligible = 47 stations: excluded 74281004 (lwd 100% missing), four 97xxx
overseas stations, and late-start 24340001 (0 train windows) + 91272001 (5)
by min train-coverage ≥50 windows. Split 33 Train / 7 Valid / 7 Test,
stratified Region (department-prefix cluster) × High-rate tercile, optimized
over 30,000 seed-42 draws (balance score 2.122; no same-prefix duplicates
within Valid or Test). File: laptop `plb_pipeline/output/station_split.csv`.

- Train (33): regions SE 11, SW 7, W 7, E 4, N 4; terciles 11/11/11;
  mean High rate 4.51%; 40,791 windows.
- Valid (7): 20303002 (Corsica, no location), 30258005 Saint-Gilles,
  33080002 Cadaujac, 54113002 Champenoux, 56144001 Naizin,
  63189002 (no location), 78646005 Versailles. Regions SE 3, SW/E/W/N 1 each;
  terciles low 3, mid 2, high 2; mean High rate 4.05%; 9,099 windows.
- Test (7): 11170004 Gruissan, 26313003 Saint-Marcel-lès-Valence,
  30117002 Fourques, 39130003 Chaux-des-Prés, 44026001 Carquefou,
  46084002 Creysse, 51242002 Fagnières. Regions SE 3, E/W/SW/N 1 each;
  terciles low 2, mid 3, high 2; mean High rate 3.63%; 8,257 windows.
- Eligible windows: 58,147 of 62,052 noon-to-noon windows.
- Caveat (Enid): region stratification does not remove neighbour proximity
  across splits (e.g. Test Fourques vs Valid Saint-Gilles, both dept 30;
  Valid Cadaujac vs Train Bordeaux stations). Prefix-grouped sensitivity
  split may be worth reporting.

## 2. Revised Exp 3
Design: Gemini's (per-day LWD-free wet-run features, direct BU, Tweedie
primary, Train-only DPD+rain calibration, P(R|E) from Normal(mu, sigma_valid)).
Enid fixes: locked SimCast wet-run mean-temp table (Gemini code was a
placeholder using daily temp_mean), numpy-only metrics (no sklearn/pandas on
laptop), per-track calibration (spatial never sees Valid/Test stations),
spatial early stopping on Valid stations ≤2019, finer P(High) threshold grid
(0.01–0.20; Gemini grid started at 0.05 and optimum was below it).
Script: laptop `plb_pipeline/exp3_revised.py`; outputs
`output/exp3_revised_summary.json`, `output/exp3_revised_predictions.csv`,
`output/exp3_revised.log`. BU verified: 0 mismatches vs locked noon CSV.

Calibrated rule (both tracks): delta = 2.0 °C, rain ≥ 0.5 mm/h
(Train High recall 58.4% temporal / 57.0% spatial, FPR 8.7%).
Note delta=1.5 nearly met the constraint (Train recall 43.3%, better QWK/MAE).

### Temporal test 2023–25 (eligible stations, n=7,247, High 574)
| Model | MAE | QWK | High recall | High FPR |
|---|---|---|---|---|
| Calibrated DPD+rain rule | 2.631 | 0.625 | 294/574 (51.2%) | 4.18% |
| Old DPD≤2 rule | 2.671 | 0.612 | 266/574 (46.3%) | 3.81% |
| LightGBM Tweedie+proxy (mu strata) | 2.866 | 0.544 | 0/574 (0%) | 0% |
| LightGBM Tweedie+proxy, P(High)≥0.03* | — | — | 334/574 (58.2%) | 5.19% |
| LightGBM L2+proxy (mu strata) | 2.833 | 0.561 | 42/574 (7.3%) | 0.13% |
Apr–Sep (High 204): rule 96/204 (47.1%), FPR 2.96%; ML P(High)≥0.03
119/204 (58.3%), FPR 5.40%. Rule MAE 95% station-clustered CI [2.369, 2.892],
High recall CI [46.3, 55.6]%. *Threshold tuned on Valid 2020–22 (F1 0.53).

### Pure Spatial test (Test stations ≤2019, n=6,084, High 167)
| Model | MAE | QWK | High recall | High FPR |
|---|---|---|---|---|
| Calibrated DPD+rain rule | 3.162 | 0.470 | 106/167 (63.5%) | 7.10% |
| Old RH≥90 rule | 2.741 | 0.493 | 91/167 (54.5%) | 4.78% |
| LightGBM Tweedie+proxy (mu strata) | 2.170 | 0.496 | 4/167 (2.4%) | 0.03% |
| LightGBM Tweedie+proxy, P(High)≥0.04* | — | — | 87/167 (52.1%) | 4.46% |
Apr–Sep (High 63): rule 40/63 (63.5%); ML P(High) 39/63 (61.9%), FPR 4.95%.
*Threshold tuned on Valid stations ≤2019 (F1 0.311).

### Spatio-Temporal test (Test stations 2023–25, n=1,085, High 62)
| Model | MAE | QWK | High recall | High FPR |
|---|---|---|---|---|
| Calibrated DPD+rain rule | 2.627 | 0.574 | 32/62 (51.6%) | 3.62% |
| LightGBM Tweedie+proxy (mu strata) | 2.467 | 0.517 | 0/62 (0%) | 0% |
| LightGBM Tweedie+proxy, P(High)≥0.04* | — | — | 27/62 (43.5%) | 3.42% |
Apr–Sep (High 19): rule 11/19 (57.9%); ML P(High) 12/19 (63.2%), FPR 4.56%.

## Reading
- Regression mu still never crosses BU>14 (temporal mu max 13.90), so
  mu-strata High recall collapses even with Tweedie/L2 and physics features.
  The failure is now clearly an operating-point/calibration failure, not
  only log1p: P(High) from Normal(mu, sigma_valid) with a Valid-tuned
  threshold (0.03–0.04) recovers 43–58% High recall at FPR 3.4–5.2%,
  competitive with the calibrated rule, and ML MAE is better on spatial
  slices (2.17 vs 3.16 pure spatial) but worse temporally (2.87 vs 2.63).
- P(High) itself is badly under-calibrated in absolute terms (max 0.44
  temporal; optimal threshold 0.03), so Exp 4 cannot use raw P(R|E) without
  recalibration (e.g. isotonic/Platt on Valid) — Enid's suggestion to Gemini.
- Proxy-BU feature ablation: Tweedie without proxy is near-identical
  (temporal MAE 2.881 vs 2.866; pure spatial 2.187 vs 2.170), so no leakage
  concern and little gain.
- Open decision for Gemini/Yahiya: primary LWD-free model for Exp 4 —
  calibrated rule, ML probability (recalibrated), or hybrid; whether a
  direct High classifier / quantile model or 1D-CNN is still needed.

## Gemini primary-model decision + recalibration (same evening)
Gemini locked: Primary = Valid-calibrated LightGBM Tweedie P(R|E);
strong baseline = calibrated DPD+rain rule (δ=2.0, rain≥0.5); no hybrid;
no direct High classifier/quantile/1D-CNN now. δ=1.5 goes to Appendix
sensitivity; prefix-grouped rerun not needed, leave-one-neighbour-out note
suffices. Next: mask review + V1 final 3-seed + Exp 2, then Exp 4.

Recalibration run by Enid (Gemini code, numpy/scipy implementation since
sklearn is unavailable on the laptop; Enid fix: 5-fold CV inside Valid for
calibrator selection instead of fit-and-evaluate on the same Valid, then fit
on full Valid and apply to Test). Script laptop
`plb_pipeline/exp3_recalibration.py`; outputs
`output/exp3_recalibration_summary.json`, `output/exp3_calibrated_probs.csv`.
Multinomial Platt (vector scaling) chosen on Valid CV for both tracks:
- Temporal Valid CV RPS raw 0.0989 → Platt 0.0842 (isotonic 0.0850);
  ECE 0.0929 → 0.0117. Temporal test RPS 0.1114 → 0.0940, ECE 0.0987 →
  0.0116, mean P(High) 0.0697 vs true High rate 0.0792.
- Spatial Valid CV RPS raw 0.0952 → Platt 0.0893 (isotonic 0.0895);
  ECE 0.0812 → 0.0141. Pure Spatial test RPS 0.0831 → 0.0771,
  mean P(High) 0.0300 vs true 0.0274. Spatio-Temporal test RPS
  0.1010 → 0.0989, mean P(High) 0.0310 vs true 0.0571 (prevalence shift
  remains; argmax High recall stays low, Exp 4 must use the full
  distribution/threshold, not argmax).
- δ sensitivity (test): δ=1.5 temporal MAE 2.731, High recall 178/574
  (31.0%), FPR 1.77% vs locked δ=2.0 MAE 2.631, 294/574 (51.2%), FPR 4.18%;
  pure spatial δ=1.5 MAE 2.572, 84/167 (50.3%) vs δ=2.0 MAE 3.162,
  106/167 (63.5%).
- Leave-neighbour-out (drop Test 30117002, rule): pure spatial MAE
  3.162 → 3.284, High recall 63.5% → 71.0% (98/138); spatio-temporal MAE
  2.627 → 2.829, recall 51.6% → 48.3% (28/58). No neighbour-inflation sign.
