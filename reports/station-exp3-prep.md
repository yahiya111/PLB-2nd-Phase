# Station split + revised Exp 3 prep (while Gemini review runs)

Verified on laptop 2026-12-29 evening from agroclim_stations.csv +
agroclim_simcast_windows_noon.csv (62,052 windows):

- 54 stations total; 53 have windows; 74281004 has 100% lwd missing, 0 windows.
- Located (lat/lon present) stations: 41, all metropolitan France bounds;
  they hold 51,720 windows, 2,435 High. All 41 have train windows >=100
  (40 have >=300).
- Unlocated: 13 stations (incl. 74281004 with no windows and four 97xxx
  overseas-prefix stations). Train>=100 across all stations: 51 stations,
  61,504 windows, 2,751 High.
- Therefore 38/8/8 is impossible on located-only stations (41 total);
  options: 37/8/8 on 53 window stations using department prefix as region
  proxy, or located-only split such as 25/8/8 / 27/7/7, or grouped CV.
  Awaiting Gemini's decision (asked explicitly in review brief).
- Prefix clusters among located stations: 34 (Montpellier area) x5,
  33 (Bordeaux) x4, 30 x3, 29/49/68 x2 each — split must not put same-prefix
  neighbours all in test (seed-42 flaw).

Laptop environment: Python 3.14.4, lightgbm 4.7.0, numpy 2.6.0, scipy 1.18.1;
sklearn NOT installed — revised Exp 3 script should use numpy/scipy/lightgbm
only (metrics hand-rolled as in exp3_check.py) unless install is justified.

Existing exp3_check.py structure to reuse: parquet load + QC bounds,
bu_day/bu_window SimCast, noon-to-noon weekly 144h windows, >=137 valid,
max gap <=3, assert 62,052 windows. Revised version must add per-day
LWD-free wet-run features (DPD/RH/rain-derived), direct/Tweedie objective,
Train-only DPD calibration, new station split, Temporal/Pure-Spatial/
Spatio-Temporal slices, per-station mean±SD, threshold sweep.
