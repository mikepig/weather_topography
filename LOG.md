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
- Fix: the NOAA server answers slowly and one download hung. Wrote a small reader with timeouts and retries.
- Data check: 31 of 437 stations list a height more than 100 m off USGS terrain (up to 887 m). Rule set before scoring: leave them out. Scores with them included are in `scores_stations.csv` (`rmse_all_stations`) and barely change.

### Grill
- Bug fixed: `local_lapse` divided by zero over flat ocean.
- Bug fixed: changing `YEAR` would have silently reused old data. Data now sits in one folder per year.
- Error fixed: one DOI was wrong when checked, and was replaced.
- Tested: shifting the grid or the months on purpose always makes the error worse, so both are in the right place.
- Tested: one station worked out by hand matches the code to 3 decimals for four models.
- Tested: a clean copy of the repo reproduces every score exactly.
- Known weakness: the best model was picked after seeing the scores. It had the lowest station error in all three regions, but is only 0.03 to 0.2 C better than the simple 6.5 C per km rule.

### Result
- Topography lowers station error by 17% (Utah), 25% (Arizona) and 46% (California).
- It fails in winter valleys, because the coarse data does not contain the trapped cold air.
