# Sensor dataset audit for PLB image pairing — 2026-12-29

Image side (verified in `/path/to/Workspace`): `Potato_Severity_Dataset_DEDUPED_FINAL.zip`
holds 1,108 images (train 895, valid 107, test 106; Healthy 545, Late Blight 563), each with a
leaf mask and a lesion mask, plus `potato_severity_FINAL.csv`. Healthy severity is 0% for all;
Late Blight severity median 13.5%, p25 7.4%, p75 26.3%, max 89.3%. No image has GPS/timestamp
metadata usable for one-to-one weather matching, so pairing must remain synthetic/probabilistic
and labelled as such. QC: 135 rows flagged CHECK (mostly lesion_outside_leaf).

## Candidates from Gemini's last response — what the raw data actually showed

### 1. AgriDataValue Pilot 14 & 15 (Zenodo 10.5281/zenodo.18954708) — DOWNLOADED, USABLE
- pilot_14.0.csv (204.1 MB, 920,301 rows, Saint-Émilion, France, vineyard):
  2024-06-12 to 2026-03-03. Leaf wetness % n=73,282 (median 2.9, max 100), air temperature
  n=51,785, air humidity n=51,784 (median 87.6%), rain, wind speed/direction, solar radiation.
- pilot_15.0.csv (169.2 MB, 752,893 rows, Tebano, Italy, vineyard):
  2022-05-17 to 2025-07-23. Leaf wetness % n=36,796 (median 0, max 100, ends 2025-04-30),
  air temperature/humidity n≈85,400, rain, wind, solar radiation level.
- Long-format CSV (metric_type/metric_value/metric_timestamp_utc), direct parse, CC BY 4.0.
- Caveats: vineyard not potato; sensor model/mounting height not in the CSV; several
  non-core metrics (battery, RSSI) inflate size; timestamps need resampling to hourly.
- Verdict: best compact-IoT source found so far — real measured leaf wetness + T/RH/rain/wind
  over multiple years, enough for many 144-hour trajectories.

### 2. Haly.ID (Zenodo 10.5281/zenodo.20431256) — SAMPLE DOWNLOADED, LEAF WETNESS NOT CONFIRMED
- weather_sample_2023-06-01.csv (50.9 MB, 288,999 records, one day) contains temp, humidity,
  pressure, intensity, anemometer fields — but NO leaf_wetness records at all that day.
- Schema lists leaf_wetness only as "if available" (YL-83/MH-RD). Temp field mixes SHT3x air
  temperature with Raspberry Pi thermal-zone (CPU) temperature up to 68 °C; pressure values are
  ~10,174,102 (unit scaling unclear).
- Full archive is a 1.7 GB InfluxDB backup needing Docker restore; not downloaded yet.
- Verdict: do not rely on Haly.ID for leaf wetness until the full archive is restored and a
  leaf_wetness field is confirmed present with usable coverage. Gemini's "closest compact
  canopy-IoT alternative" claim is not supported by the sample.

### 3. Grape Disease Dataset (Mendeley 10.17632/94j4ws2325.1) — DOWNLOADED, NOT RECOMMENDED
- 10,001 rows, only 25 distinct dates (Mar–Aug 2023), irregular seconds-level timestamps,
  columns Date/Time/Temperature/Humidity/LW only — no disease label column despite the paper's
  claims. LW is 0 in 8,933 rows, max 1024 (outlier), units undocumented.
- The associated Heliyon paper was RETRACTED in 2025 (Heliyon 11(15):e43907).
- Verdict: exclude. Retraction + sparse/undocumented data make it unsafe to cite or pair.

### 4. Agricultural Irrigation Control Dataset (Mendeley 10.17632/3w3pf3vnd4.1) — DOWNLOADED, WEAK
- 2.0 MB zip; raw sheet is 104,052 long-format rows including an LW field, but no clear
  timestamp column structure in the parser sheet; daily-average sheet (54 rows) has no LW.
- Verdict: possible only after heavy reconstruction; not worth it vs AgriDataValue.

### 5. Open-Meteo ERA5-Land archive API — TESTED, WORKS
- Sample pull for Munshiganj (23.56, 90.53), 2025-12-01 to 2025-12-07: 168 hourly records,
  temperature/RH/dewpoint/precipitation/VPD, no missing values, no API key needed.
- No measured leaf wetness — LWD must be derived (e.g. RH/dewpoint-spread rule) and labelled
  estimated. Useful as Bangladesh-context gridded comparison / deployment fallback.

### 6. INRAE AgroClim (DOI 10.57745/BQ0BWB) — COULD NOT DOWNLOAD YET
- Repository (entrepot.recherche.data.gouv.fr) returned HTTP 503 repeatedly on 2026-12-29.
- Literature confirms 54 French stations, hourly T/RH/rain/wind/radiation and measured leaf
  wetness duration, open access. Still the clean research-grade reference once reachable.

## Recommended pairing stack (for Gemini/ChatGPT critique)
1. Reference trajectories: INRAE AgroClim (when repository is back) — measured LWD, hourly.
2. Compact-IoT trajectories: AgriDataValue Pilot 14 + 15 — measured leaf wetness %, resampled
   hourly; tests station-vs-compact-sensor robustness. State clearly: vineyard, not potato.
3. Bangladesh gridded comparison: Open-Meteo ERA5-Land with derived, labelled-estimated LWD.
4. Exclude: Grape Disease Dataset (retracted paper), Haly.ID (LW unconfirmed), Irrigation
   Control (reconstruction cost).
5. Pairing: severity from masks (Healthy=0); overlapping probabilistic pairing to low/medium/
   high PLB-risk 144-hour trajectories, multiple trajectories per image, labelled
   synthetic_probabilistic; split images and trajectories before pairing; report image-only
   and shuffled-environment controls. Never claim an image was photographed under paired weather.

## Open questions
- AgroClim file structure/size per station-year once the repository responds.
- AgriDataValue sensor model, mounting height, leaf-wetness calibration/threshold for "wet".
- Exact risk-strata definition (e.g. Hutton/Smith/DSV-style thresholds adapted to hourly LW%)
  and pairing probabilities — to pre-register before modelling.

## Update after Gemini + ChatGPT critique (2026-12-29)
- AgroClim repository is in year-end maintenance, back 2027-01-04 (per its maintenance page).
- Both Gemini and ChatGPT endorsed the stack with restricted synthetic-pairing claims,
  discordant/shuffled/image-only controls, and measured-vs-derived LWD kept separate.
- ChatGPT suggested Politecnico di Torino Leaf Wetness dataset (10.17632/sd4b8vpvyb.1);
  downloaded and audited: 7 Italian sites, hourly, ~6,874-8,538 rows/site (2022-2024),
  leaf_top/leaf_bot 0-100, temperature, RH, rain, wind, soil temp/VWC, no missing values,
  site lat/lon/elevation in sites.json. Licence CC BY-NC 4.0 (non-commercial).
  Verdict: include as second measured-LW track; cleanest hourly structure found.
- Disagreements to decide: LW% threshold (Gemini tau=20% + sweep vs ChatGPT calibrate first,
  no arbitrary numbers); risk strata (Gemini SimCast BU/Hutton vs ChatGPT 10-consecutive-hour
  qualifying events/Wallin); pairing strength (Gemini Severe-High 0.70 vs ChatGPT 0.45 with
  lambda sweep). Recommendation: calibrate threshold from dry/wet distributions first, use
  BU+Hutton strata cross-checked with qualifying-event counts, and weaker coupling with a
  lambda/alpha sweep including 0 (random) to avoid tautology.

## AgroClim found locally (2026-12-29)
Yahiya placed the full AgroClim dataset in laptop Workspace/Agroclim: 54 hourly + 54 daily
station CSVs (766 MB total) plus AgroClim_Combined_2010_2025.csv.gz and README (DOI
10.57745/BQ0BWB). Hourly columns: station_id, date_j, heure, h (leaf wetness duration,
fraction of hour 0-1), i5, par_h, rg, rr, t, u, u8, u9, vt, vx. Example station 49215002:
289,272 hourly rows, 1993-2025, h missing 15,054. No need to wait for repository maintenance.
Variable dictionary file (variables_brutes_et_elaborees.csv) not in folder; confirm codes
before modelling.

## Extra audit 2026-12-29 (Sparks, IPM Decisions, FAWN)
- Sparks et al. SimCast Figshare 1066070: climate-model grids (A2 scenario) + daily/monthly
  blight units, not measured sensor trajectories. Useful only as BU reference, not pairing source.
- EU IPM Decisions Figshare 19203377: Nordic wheat weather 2012-2016 (file starts 2001),
  daily aggregates (avgT/avgRh/avgLw...) in a compact encoded text format. Leaf wetness present
  as daily avg/min/max, not clean hourly series. Reconstruction cost high; skip.
- FAWN (Florida, 53 stations, 15-min): metadata lists leaf_wetness_60cm_ohms, but the 2022
  QAQC yearly file (78 MB) contains no leaf wetness column at all. Not usable without
  confirming another year/product carries it.
Conclusion: AgroClim + Politecnico remain the measured-LW backbone; no better free source found.
