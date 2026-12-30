# Log

Major and medium changes, newest at the bottom.

## 2026-12-29
- Started the project. Wrote `HARNESS.md` (rules) and this log.
- Created the private GitHub repo `mikepig/weather_topography`.
- Research: picked existing methods only (see `models.py` for each source). DOIs checked against Crossref.
- Choice: temperature first, not rain. NARR rain was built using PRISM, so scoring it against PRISM would be circular.
- Choice: NARR (NOAA, 32 km) as the coarse data. It did not use land station temperatures, so stations are a fair test.
- Choice: year 2023, monthly means. Utah first, then Arizona and California to see if results hold elsewhere.
- Added `config.py`, `download.py`, `models.py`, `check.py`, `compare.py`.
- Fix: NOAA's terrain file server returned 503. Switched to its subset service and added retries.
