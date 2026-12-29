# Potato Late Blight — Severity & Synthetic Sensor Pairing

Research snapshot (2026-12-29) for a potato late blight (PLB) study that pairs
PlantVillage potato leaf images (Late Blight vs Healthy only, with hand-made
leaf and lesion segmentation masks) with literature-guided environmental
sensor trajectories.

## Core idea

- **Image side:** lesion severity is derived from the masks,
  `S = A(lesion ∩ leaf) / A(leaf) × 100`, grouped into ordinal classes
  C0–C4+ (C4+C5 merged). A mask-to-severity model (V1, EfficientNet-B0 U-Net)
  is compared against a CORAL ordinal head (V2).
- **Environment side:** 144-hour environmental trajectories are built from
  measured leaf-wetness sources (INRAE AgroClim as the backbone, with
  Politecnico di Torino, AgriDataValue and Open-Meteo Bangladesh tracks),
  stratified into Low / Moderate / High late-blight risk using SimCast-style
  blight units.
- **Pairing:** images and trajectories are associated **probabilistically**
  (`synthetic_probabilistic` pairing), because the images carry no capture
  time or location. Pairing probabilities are severity-dependent and were
  swept over a leakage parameter λ ∈ {0, 0.3, 0.6, 1.0}.
- **Controls:** image-only and shuffled-environment baselines are required
  parts of the evaluation, together with per-source evaluation and
  image-clustered confidence intervals.

> **Claim restriction:** results from this framework support claims about
> robustness under synthetic association only. They are **not** evidence of
> real-world multimodal accuracy, and no image was historically photographed
> under its paired weather.

## Repository structure

| Folder | Contents |
| --- | --- |
| `reports/` | Audit, QA, mask-source, imbalance, station-split/Exp-3 and final reports, pre-registration protocol v1, literature register, integrated research plan |
| `notebooks/` | Colab notebooks: severity computation, visual audit, mask review, V1/V2 pilot, leakage/embedding check, Claude mask check, pairing starter |
| `scripts/` | Pipeline scripts: AgroClim unification/QC, trajectory build, pairing packaging, QA, SimCast windows, Exp-3 environment model (check / revised / recalibration), mask-review preparation |
| `results/` | Small result tables: trajectories, λ-sweep pairing file, pairing probabilities, threshold calibration, station split, Exp-3 summaries, V1/V2 per-class results and predictions, mask-review lists |
| `data/` | `MANIFEST.md` — large/raw data deliberately excluded from this repo |

## Reproducing

1. Obtain the large inputs listed in `data/MANIFEST.md` (image dataset zip,
   AgroClim hourly data) and place them at the paths the scripts expect —
   scripts use a `/path/to/Workspace` placeholder that must be pointed at
   your local workspace.
2. Run the pipeline in order: `scripts/unify_agroclim.py` →
   `scripts/build.py` → `scripts/package_pairing.py` → `scripts/qa.py`.
3. Environment-model experiments: `scripts/simcast_windows.py`,
   `scripts/exp3_check.py`, `scripts/exp3_revised.py`,
   `scripts/exp3_recalibration.py` (station split in
   `results/station_split.csv`).
4. Image-side experiments run from the Colab notebooks in `notebooks/`
   (they expect the dataset zip in Google Drive).

## Data not in this repo

Raw sensor data, the image/mask dataset, model checkpoints and other large
or binary files are **not** stored here; they live on the research laptop
and in cloud Drive storage. See `data/MANIFEST.md` for the excluded items
and their sizes. Personal links, email addresses and absolute local paths
were redacted from this snapshot.
