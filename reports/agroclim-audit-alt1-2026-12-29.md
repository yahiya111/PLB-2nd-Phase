# AgroClim audit — Alternative 1 step 2 (2026-12-29)

Source: laptop `Workspace/plb_pipeline/output/agroclim_hourly.parquet` (99 MB; Drive upload via browser file picker not possible — picker does not appear in device browser, laptop paths cannot be granted; audit run on laptop, summary here).

- Rows: 12,790,920 hourly; stations: 54; range 1993-01-01 to 2025-12-31 (source local time, timezone convention unconfirmed)
- temp_c: null 111,679 (0.9%), min -35.9, max 53.5, mean 13.83 — extremes need QC flagging
- rh_pct: null 156,716 (1.2%), 0–100, mean 77.68
- rain_mm: null 123,591 (1.0%), max 822.8 mm/h — physically implausible, must cap/flag before risk computation
- lwd_frac (measured leaf-wetness duration fraction): null 2,156,818 (16.9%), 0–1, mean 0.279
- Recent coverage stable: ~473k rows/year 2022–2025 (54 stations)

Next: station/year chronological split, 144h SimCast BU / Blitecast risk strata P(R|E), climatological prior P_clim(R); QC flags for rain/temp extremes; confirm i5/u8/u9/vt/vx codes and timestamp timezone.
