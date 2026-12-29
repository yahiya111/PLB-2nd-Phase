# Pre-registration protocol v1 — PLB image–environment synthetic pairing
Date: 2026-12-29. Status: frozen before any model training.

## Data
- Images: Potato_Severity_Dataset_DEDUPED_FINAL (1,108; train 895 / valid 107 / test 106;
  Healthy 545, Late Blight 563), leaf + lesion masks, severity = lesion/leaf area %.
  Combined package: Potato_PLB_Combined_Dataset_v1.zip (adds leaf annotation XMLs).
- Environment tracks (kept separate, never pooled silently):
  1. AgroClim INRAE (measured leaf-wetness duration fraction `h`, 54 stations)
  2. AgriDataValue Pilot 14/15 (measured leaf wetness %, vineyard IoT)
  3. Politecnico di Torino (measured leaf_top/leaf_bot, 7 sites, CC BY-NC)
  4. Open-Meteo ERA5-Land Bangladesh districts (derived LWD, labelled estimated)

## Trajectories
- 144-hour non-overlapping windows, step 168 h, ≥130/144 valid hours (LW, T, RH).
- Split by time before pairing: train ≤2022, valid 2023, test ≥2024.
- Features: wet_hours, favourable wet hours (10–24 °C), RH≥90 h, rain, Hutton pairs,
  qualifying ≥10 h wet/favourable episodes, longest wet run.
- Strata (fixed biological cutoffs, not quantiles): low = favourable wet <6 h and 0 Hutton
  pairs; high = favourable wet ≥18 h or ≥1 Hutton pair; otherwise moderate.
  Qualifying-event counts reported as cross-check. Strata frozen; no retuning after training.

## Pairing
- Severity tiers: healthy 0%; mild ≤7.4%; moderate ≤20%; severe >20%.
- Ordinal matrix M (low/moderate/high): healthy .60/.30/.10; mild .45/.35/.20;
  moderate .30/.40/.30; severe .20/.35/.45. Researcher-defined priors, not biological facts.
- Lambda mixture with trajectory-library marginal π per split: λ ∈ {0, 0.3, 0.6, 1.0};
  λ=0 is the random-pairing control. 4 replicates per image per λ, seed 20261229,
  pairing only within split. Every record labelled synthetic_probabilistic with
  image ID, trajectory ID, source, site, stratum, λ, seed stored.

## Controls (mandatory)
Image-only baseline; environment-only shortcut check; λ=0 random pairing;
shuffled-environment; discordant-pair stress test (Healthy+high, Severe+low) with
sliced metrics. Claims restricted to architectural verification/robustness under designed
synthetic association — never real-world multimodal accuracy, never that an image was
photographed under its paired weather.

## Thresholds
AgroClim/Politecnico LW used as fraction of hour /100. AgriDataValue LW% dry/wet
distributions audited in threshold_calibration.json; continuous LW retained alongside
any binary wet-hour definition; sensitivity sweep τ ∈ {10,25,50,75}% for AgriDataValue.
Open-Meteo derived LWD: RH≥90% OR dewpoint spread ≤2 °C OR rain>0.1 mm/h, labelled estimated.
