# Data manifest — excluded large / binary files

The following inputs and outputs are intentionally **not** in this
repository (size, binary format, or raw-data licensing). They are kept on
the research laptop and/or in cloud Drive storage. Sizes are approximate,
as of 2026-12-29.

| Item | Approx. size | Notes |
| --- | --- | --- |
| AgroClim raw station CSVs (54 hourly + 54 daily) | 766 MB | INRAE AgroClim source data |
| `agroclim_hourly.parquet` | 99 MB | Unified hourly table built by `scripts/unify_agroclim.py` |
| `agroclim_hourly_unified.csv.gz` | ~124 MB | CSV form of the unified hourly table |
| `trajectory_hourly.csv.gz` | 16 MB | Hourly rows for the 144 h trajectories |
| `Potato_Severity_Dataset_DEDUPED_FINAL.zip` | ~23 MB | 1,108 images with leaf + lesion masks and severity CSV |
| Combined dataset zip (with leaf-annotation XMLs) | — | Laptop-only package |
| CVAT leaf-annotation zips (`train_400_first.zip`, `train_restAll.zip`, `val_set.zip`, `test_set.zip`) | ~2.2 MB total | Polygon annotations only |
| `potato_leaf_refinement.zip` + `best_unet_resnet34.pth` | ~24 MB + checkpoint | Claude U-Net leaf-refinement masks |
| `agroclim_simcast_windows.csv` / `_noon.csv` | 2.8 MB / 2.9 MB | Derived window tables (regenerable) |
| `agroclim_windows_alt1.csv` | 4.1 MB | Derived window table (regenerable) |
| `exp3_check_predictions.csv` | 3.5 MB | Per-window predictions (regenerable) |
| `exp3_revised_predictions.csv` | 7.7 MB | Per-window predictions (regenerable) |
| `exp3_calibrated_probs.csv` | 5.9 MB | Calibrated probabilities (regenerable) |
| Mask-review contact-sheet JPGs | ~0.2–0.6 MB each | Visual review sheets |
| Research voice-update MP3s | ~1.3–1.9 MB each | Audio summaries |

Small derived tables that *are* included live in `../results/`
(e.g. `trajectories.csv`, `pairing_lambda_sweep.csv`, station split,
Exp-3 summary JSONs).
