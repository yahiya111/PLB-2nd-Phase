# Gemini review brief — সকল আগের PLB experiment (2026-12-29)

Yahiya-র নির্দেশ: আগের সকল experiment Gemini-কে দিয়ে review করাতে হবে, তারপর
দুটো pending ধাপ শুরু করতে হবে — (১) region-stratified station split ঠিক করে
দেখানো, (২) revised Exp 3 iteration চালানো। Yahiya অনুমতি দিয়েছেন code
Gemini-র কাছ থেকেও নেওয়া যাবে; Enid-র নিজের পরামর্শ থাকলে সেটা Gemini-কে
দিয়ে fix করানো যাবে অথবা Enid নিজে fix করতে পারবে।

## Locked context
- Alternative 1: Framework + Benchmark single paper, decoupled probabilistic
  progression, no pseudo-pairing/FiLM claim; image ও weather আলাদা branch,
  inference/decision level-এ যোগ হয়।
- Image: PlantVillage potato, Late Blight vs Healthy, নিজের leaf+lesion mask,
  deduped 1,108 (train 895 / valid 107 / test 106; Healthy 545 / Late Blight 563)।
- Severity: S_GT = A(lesion ∩ leaf)/A(leaf)×100; 5-class C0–C4+ (C4+ ≥30%) lock।
- Risk strata lock: Low BU≤4, Moderate 5–14, High BU≥15।
- Claims সীমিত: synthetic/decoupled association-এ robustness, real-world
  multimodal accuracy নয়।

## আগের সব experiment / কাজ

### A. Pairing leakage simulation (2026-12-19)
Deterministic Healthy=low / Late Blight=high pairing-এ environment-only
AUC 1.000; overlapping 60/30/10 vs 10/30/60 pairing-এও AUC 0.827।
Probabilities pre-registered ছিল না। শিক্ষা: shuffled-environment control ও
image-only baseline অপরিহার্য।

### B. Sensor audit + trajectory library + lambda-sweep pairing (2026-12-29, Alternative 1-এর আগের track)
- 10 dataset audit: AgroClim + Politecnico measured-LW backbone; AgriDataValue
  Pilot 14/15 usable কিন্তু মাত্র 63 window, সব test; Open-Meteo BD derived LWD;
  Haly.ID unconfirmed; Grape excluded (retracted); Irrigation Control excluded
  (timestamp নেই); Sparks/IPM/FAWN কোনোটাই backbone-এর চেয়ে ভালো নয়।
- 11,942 capped 144h trajectory (AgroClim 9,928 / Open-Meteo 1,668 /
  Politecnico 283 / AgriDataValue 63); pairing file 17,728 row =
  1,108 image × λ{0,0.3,0.6,1.0} × 4 replicate, seed 20261229।
- QA passed: unique ID, 0 split/stratum mismatch, hourly 1,719,648 row।
- Claude critique: per-source eval, AgriDataValue external/OOD, image-clustered
  CI, Bayes env-only ceiling, ≥5 pairing seed, purge gap।
- খোলা প্রশ্ন: Alternative 1 (no pseudo-pairing) নিলে এই pairing track paper-এ
  কোথায় যাবে — বাদ, appendix/robustness, নাকি আলাদা কাজ?

### C. Severity calculation (Colab)
C0=545, C1=216, C2=148, C3=95, C4=89, C5=15; near_boundary 248 (22.4%),
spillover 129; label-mask সম্পূর্ণ consistent (LB-but-C0 = 0, Healthy-but->0 = 0);
আগের severity CSV-র সঙ্গে হুবহু মিল। C4+C5 merge করে C4+ (train 86/valid 10/test 8)।

### D. Visual audit + cross-split leakage (Colab)
Mask/size problem 0; pHash distance≤6 pair 1,629 (background artifact সন্দেহ);
MD5 exact cross-split duplicate 0; leaf-crop embedding cosine ≥0.98: 0,
≥0.95: 1, ≥0.92: 19। Split অপরিবর্তিত রাখা হয়েছে।

### E. V1/V2 1-seed pilot (Colab T4, 30 epoch, seed 42)
- V1 EfficientNet-B0 U-Net mask-to-severity: valid QWK 0.985, ordinal MAE 0.056,
  macro F1 0.908, severity MAE 0.95%; test QWK 0.991, ordinal MAE 0.028,
  macro F1 0.945, severity MAE 0.58%; leaf Dice ~0.988; diseased-only lesion
  Dice valid 0.897 / test 0.896 (overall ~0.47 ছিল C0-averaging artifact)।
- V2 CORAL: valid QWK 0.967, test 0.989 — দুর্বল, ablation হিসেবে থাকবে।
- Imbalance check: কোনো weighting নেই (Dice+BCE, V2-তে unweighted CORAL BCE,
  shuffle only); তবু V1 C4+ recall valid 9/10, test 8/8; C1 14/14, 28/28;
  সব error off-by-one। Gemini lock করেছে: final 3-seed-এ no-weighting,
  weighting ablation বাধ্যতামূলক নয়, Exp 2 prior correction লাগবে না।
  বাকি: near_boundary/spillover mask review lock, full confusion matrix
  exact count, C0 false-positive rate, তারপর temperature calibration।

### F. AgroClim audit + QC windows (laptop)
12,790,920 hourly row, 54 station, 1993–2025; lwd_frac null 16.9% (সাম্প্রতিক
বছরে 2–5%), rain max 822.8 mm/h ও temp extreme QC flag+NaN (rain 13, temp 116)।
Proxy rule (favourable wet hours/Hutton-like) দিয়ে 62,094 window-এ high ~50% —
এই strata পরে SimCast দিয়ে superseded হয়েছে।

### G. SimCast BU windows
Calendar-day block: low 84.9% / moderate 13.8% / high 1.3% (midnight dew ভাঙছিল)।
Noon-to-noon rerun: 62,052 window, low 42,716 (68.8%) / moderate 16,551 (26.7%) /
high 2,785 (4.5%); train P_clim(R) low 72.2 / moderate 24.2 / high 3.6;
Apr–Sep high 2.6%। MS cultivar table, wet = lwd_frac≥0.5, longest wet run/day।
Cross-check বাকি: Sparks et al. 2014 table-এর সঙ্গে হুবহু মিল, cultivar lock-এর ভাষা।

### H. Exp 3 প্রথম চেষ্টা + rerun (laptop)
12:09-এর run আসলে হয়নি (venv/pip error, output নেই) — পরে স্বীকার/ঠিক করা হয়েছে।
Rerun: LWD-free LightGBM log1p(BU), 17 aggregate feature vs RH≥90% ও DPD≤2°C rule।
Temporal test High recall: LightGBM 2/612 (0.3%), Apr–Sep 1/211; DPD rule 47.4%।
Spatial (seed-42, 8 station, 2023–25): LightGBM 0/136, Apr–Sep 0/50; DPD 44.9%।
MAE/QWK/flip-এও LightGBM দুই rule-এর কাছেই হারে। Train mean pred BU 2.26 vs
true 3.39; test 2.33 vs 5.07। Gemini-র diagnosis: log1p back-transform bias +
6-day aggregate feature-এ wet-run physics হারানো + prevalence shift
(High train 3.6% → temporal 7.6% → spatial 11.0%)।

### I. Gemini-র আগের সিদ্ধান্ত (imbalance chat)
Cutoff lock (Low<7 ছিল Gemini-র ভুল); Exp 3 fix: log1p বাদ (direct/Tweedie),
per-day wet-run feature, regression-এ High sample weight নয়, Train-only DPD
δ/DPD+rain calibration; ML rule-কে হারাতে না পারলে calibrated rule primary
defensible; High-recall floor = DPD-র ~43–47% একই/কম false-alarm-এ হারানো;
seed-42 spatial draw ত্রুটিপূর্ণ (3 Bordeaux station, 1 location নেই) —
region-stratified 38/8/8 বা station-grouped CV; Temporal / Pure Spatial /
Spatio-Temporal আলাদা report, per-station mean±SD।

## Enid-র নিজের নতুন পর্যবেক্ষণ (Gemini-কে যাচাই করতে হবে)
1. 54 station-এর মধ্যে মাত্র 53টা noon window-এ আছে; 74281004-এর lwd missing
   100%, তাই কোনো window নেই। তাহলে 38/8/8 (=54) নাকি eligible 53 নিয়ে 37/8/8?
2. 97xxx prefix-এর 4 station (97117/97118/97119/97015) overseas বলে মনে হয়,
   location metadata নেই, lwd missing 39–45%, window-এ High খুব কম (2–133)।
   Primary analysis metropolitan France-এ সীমিত রাখা উচিত, নাকি সব station?
3. আরও কয়েকটা station-এর location নেই (12232002, 17353002, 20303002,
   24340001, 63113002, 63189002, 78615002, 91272001); কয়েকটা দেরিতে শুরু
   (24340001: 2021, train window 0; 91272001: train window মাত্র 5)।
   Region-stratification-এ এদের কী হবে — prefix দিয়ে region ধরা যাবে?
4. Window weekly start, 144h, পরের window-র সঙ্গে overlap নেই বললেই চলে,
   কিন্তু একই station-এর window autocorrelated; per-station mean±SD ছাড়াও
   station-clustered CI লাগবে কিনা?
5. Temporal split-এ valid 2020–22 দিয়ে early stopping, test 2023–25 — কিন্তু
   prevalence shift বড়; threshold/calibration Train-only নাকি Valid-এ করা যাবে,
   কোনটা lock হবে যাতে test leakage না হয়?

## Gemini-র কাছে চাওয়া সিদ্ধান্ত
1. A–I প্রতিটা experiment-এর review: কোনটা paper-এর main result, কোনটা
   appendix/robustness, কোনটা superseded/বাদ, কোনটায় rerun/fix বাকি?
   কোনো methodological ভুল বা reviewer-risk থাকলে স্পষ্ট করে বলো।
2. B pairing track বনাম Alternative 1 decoupled track — চূড়ান্ত অবস্থান কী?
3. Station split-এর exact নিয়ম: eligible station কারা, overseas/no-location/
   late-start station-এর handling, region সংজ্ঞা (prefix? lat/lon cluster?),
   38/8/8 নাকি 37/8/8, seed ও stratification variable (region + High rate +
   coverage?), valid station দিয়ে early stopping/calibration-এর নিয়ম।
4. Revised Exp 3-এর exact design lock করো এবং সম্ভব হলে code দাও
   (Yahiya অনুমতি দিয়েছেন; Enid review করে ছোট fix নিজে করবে, বড়
   methodological অমিল থাকলে আবার Gemini-কে পাঠাবে):
   - target/objective: direct BU vs Tweedie vs Poisson — কোনটা primary,
     কোনটা ablation?
   - per-day feature-এর exact তালিকা (DPD/RH/rain দিয়ে derived wet-run,
     LWD-free; rule BU base feature দেওয়া যাবে কিনা — leakage হবে কিনা?)
   - DPD δ ও DPD+rain calibration: search grid, কোন split-এ, কোন metric-এ?
   - probability P(R|E): quantile নাকি calibrated classifier, threshold
     tuning কোন split-এ?
   - evaluation: Temporal / Pure Spatial / Spatio-Temporal সংজ্ঞা, Apr–Sep,
     per-station mean±SD, threshold sweep, কোন metric primary?
   - 1D-CNN এখনই লাগবে, নাকি LightGBM+rule iteration-এর ফল দেখে সিদ্ধান্ত?
5. এরপরের ধাপের priority order দাও (mask review, final 3-seed, Exp 4
   decision layer, stress test ইত্যাদি)।
