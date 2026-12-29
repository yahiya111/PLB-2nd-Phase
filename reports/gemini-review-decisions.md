# Gemini review decisions — 2026-12-29 evening

Chat: "সকল Experiment Review ও পরবর্তী দুই ধাপ"
<private-link-redacted>
Sent once by Enid in Yahiya's laptop Chrome; no follow-up sent yet.

## A–I disposition
- A pairing leakage simulation: Appendix/motivation, not main benchmark.
- B sensor audit + lambda pairing: audit table kept; lambda-sweep pseudo-pairing
  removed from main paper, at most Appendix stress-test/failure-mode.
- C severity C0–C4+: Main result (data lock); finish near_boundary/spillover
  valid/test mask review.
- D visual audit/leakage: Main result (hygiene); pHash 1,629 pairs to Appendix
  with visual background-artifact example.
- E V1/V2 pilot: pilot only, 3-seed rerun required; no-weighting lock correct;
  V2 ablation; mask review, exact confusion matrix, C0 FP rate, Exp 2
  shared-temperature calibration remain.
- F AgroClim audit/proxy: audit/QC in Data section; proxy strata superseded,
  not in paper.
- G SimCast noon-to-noon: Main result (target lock); calendar-day dropped;
  Sparks et al. 2014 MS table cross-check remains.
- H Exp 3 rerun: superseded, replaced by revised Exp 3.
- I imbalance/cutoff: locked; DPD rule ~43–47% High recall is empirical floor.

## Station split (Gemini)
- Exclude 74281004 (100% lwd missing) and four 97xxx overseas stations from
  primary analysis (optional OOD appendix).
- Department prefix = INSEE code, valid region proxy without lat/lon.
- Exclude late-start 24340001 (0 train windows) and 91272001 (5) via
  min train-coverage filter (>=50 windows): 47 eligible stations,
  recommended 33 Train / 7 Valid / 7 Test (alternative 35/7/7 on 49 noted).
- Stratify Region (North/West/East/South-West/South-East) x High-rate tercile,
  seed 42, lock station_split.csv.
- Report per-station mean±SD + station-clustered bootstrap CI.
- Rule/DPD/ML parameters fit on Train (≤2019) only; early stopping,
  probability calibration and operating threshold on Valid (2020–22) is
  standard, not test leakage; state prevalence-shift caveat.

## Revised Exp 3 (Gemini design + code)
- Primary: direct BU, LightGBM Tweedie (variance power 1.3–1.5) and/or L2;
  log1p dropped (ablation only to show failure); L1 ablation optional.
- Per-day LWD-free physics features (6 days): wet_run, wet_hours, rh90_run,
  temp mean/min/max, rh_mean, dpd_min, rain_sum + window summary.
  Wet proxy = (DPD ≤ δ) OR (rain ≥ threshold).
- Rule proxy BU as base feature allowed (no LWD, no target leakage);
  ablation with vs without proxy BU.
- Calibration grid Train-only: δ ∈ {1.0,1.5,2.0,2.5,3.0,3.5},
  rain ∈ {0.1,0.2,0.5} mm/h; minimize MAE s.t. High recall ≥0.45.
- P(R|E): Normal(mu, sigma_valid) with 4.5/14.5 cutoffs.
- Evaluation Temporal / Pure Spatial / Spatio-Temporal + Apr–Sep,
  per-station mean±SD, station-clustered CI.
- 1D-CNN not now; only if LightGBM still cannot beat DPD rule ~45%.

## Enid's fixes to Gemini code (per Yahiya's permission)
- sklearn/pandas not available on laptop; implement metrics/features in
  numpy/scipy/lightgbm only.
- Gemini code had placeholder SimCast and used daily temp_mean; fixed to
  locked bu_day table with mean temp during the longest wet run, exactly as
  in exp3_check.py/simcast_windows.py.
- Calibration and feature extraction separated per track (temporal vs spatial)
  so spatial calibration never sees valid/test stations.
- Spatial early stopping on Valid stations ≤2019 (pure spatial), evaluation
  on Test stations ≤2019 (Pure Spatial) and 2023–25 (Spatio-Temporal).

## Priority order (Gemini)
1. Station split lock + revised Exp 3.
2. Mask review + V1 final 3-seed + Exp 2 calibration.
3. Exp 4 decoupled decision layer + stress tests.
4. Sparks et al. 2014 literature cross-check.
