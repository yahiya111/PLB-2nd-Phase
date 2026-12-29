# Final report — PLB pairing pipeline (2026-12-29)

## Done
1. **Trajectory library** — 11,942 capped 144-hour trajectories (25,417 before capping):
   AgroClim 23,403 raw, Politecnico 283, AgriDataValue 63, Open-Meteo Bangladesh 1,668.
   Files: trajectories.csv(.gz), trajectory_hourly.csv.gz (16 MB, laptop only).
2. **Threshold calibration** — AgriDataValue Pilot 14 leaf wetness %: dry median 3.07,
   wet median 8.2 (weak separation — use continuous, sensitivity sweep). Pilot 15:
   dry 0, wet 100 (clean). threshold_calibration.json.
3. **Pairing file** — pairing_lambda_sweep.csv(.gz): 17,728 rows = 1,108 images ×
   λ {0, 0.3, 0.6, 1.0} × 4 replicates, within-split, seed 20261229,
   labelled synthetic_probabilistic. pairing_probabilities.json stores π and matrix.
4. **Combined dataset package** — Potato_PLB_Combined_Dataset_v1.zip (23 MB, laptop
   Workspace): images + leaf/lesion masks + severity CSVs + leaf_annotation_xml/
   (4 CVAT XMLs). Originals untouched.
5. **Pre-registration protocol v1** + **Colab starter notebook** (env-only shortcut
   check included) — uploaded to Drive "Muse PLB Workspace" with audit report,
   trajectories.csv.gz, pairing_lambda_sweep.csv.gz, calibration/probability JSONs.

## Locations
- Laptop: /path/to/Workspace/plb_pipeline/output/ (+ build.py, package_pairing.py)
- Laptop: /path/to/Workspace/Potato_PLB_Combined_Dataset_v1.zip
- Drive: Muse PLB Workspace folder (<email-redacted>)

## Caveats
- AgriDataValue: only 63 valid continuous 144 h windows (hourly gaps), all test split;
  compact-IoT track is thin — Politecnico (283) carries it.
- trajectory_hourly.csv.gz and combined zip not in Drive yet (16/23 MB transfer limit);
  upload manually or ask Enid.
- Strata/matrix/λ are frozen in protocol v1 before training; change = protocol v2.
- Claims restricted to robustness under synthetic association.

## Claude critique (2026-12-29, claude.ai chat "Potato late blight pipeline critique")
Top risks: (1) source/geography confounding — per-source evaluation, AgriDataValue as
external/OOD set not test; (2) pseudo-replication — effective N=1,108 images, image-clustered
CIs, near-duplicate leaf grouping; (3) matrix defines ceiling — report I(tier;stratum) and
Bayes-optimal env-only accuracy per lambda; (4) strata deterministic from trajectory —
env-only success is by construction; (5) pilot14 weak — drop/flag; (6) purge gap at split
boundaries, held-out-station slice; (7) state target/causal direction/lag explicitly;
(8) mask audit Dice/IoU; (9) >=5 pairing seeds. Note: Claude assumed 152 Healthy vs 1,000 LB;
actual deduped set is 545/563, so imbalance point does not apply.
