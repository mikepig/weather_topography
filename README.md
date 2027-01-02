# weather_topography

**Daily temperature for areas of 1 to 2 miles in the western US, from NOAA's coarse weather grid, weather stations and the shape of the land.**

NOAA's NARR weather grid has one value per 32 km. In the mountains that hides almost everything: a summit, a slope and a cold valley can share one grid cell. This project asks how much of the local temperature can be recovered from topography, and tests every answer on real stations that the model has never seen.

![Maps of the western US and the Uinta Basin](results/round_maps.png)

*Two days of 2025 in cells of about 1 mile. Top: the hottest day of the West. Bottom: the strongest cold pool in the Uinta Basin, with the readings of its stations. This model's cold pool is still too warm: the readings in it (dark squares) are colder than the map around them (see [Limits](#limits)). The station field is step 2 of the model alone. PRISM is another model, shown for comparison only.*

## Main result

Error at stations that were hidden from the model, in 2025, a year it was not built on (RMSE in °C, lower is better):

| Method | Daily mean | High | Low |
|---|---|---|---|
| NOAA grid, plain interpolation | 2.90 | 3.87 | 3.94 |
| NOAA grid, corrected for height (v1.0) | 2.33 | | |
| Stations only | 1.53 | 1.58 | 2.52 |
| **This model (v4.9)** | **1.31** | **1.52** | **2.01** |

![Final test on 2025](results/final_scores.png)

**How to read this.** RMSE is the usual score for such models. Large misses count extra, so it is higher than a typical miss: half of this model's daily means are within 0.8 °C of the thermometer, and half of its lows within 1.2 °C. "Stations only" spreads nearby readings by distance and height, without NOAA data or machine learning. The test uses 602,607 station-days at 1,696 stations. 77% of them come from snow and fire-weather stations, because most volunteers do not report a midnight day.

- Topography on its own helps a little. Topography **together with nearby stations** works well.
- 89% of the daily means are within 2 °C of the thermometer, 61% within 1 °C. For the NOAA grid it is 53% and 28%.
- In remote places, about 35 km from the nearest visible station, the error of the daily mean is 1.41 °C (every third day of 2025).
- Averaged over a month, the error is 0.91 °C.
- Read from the 1-mile map instead of at the exact place of the thermometer, the error of the daily mean is 1.36 °C instead of 1.32 (every third day of 2025).
- The NOAA grid is on average 1.3 °C too cold for daily highs and 1.9 °C too warm for daily lows.

## Approach

```mermaid
flowchart LR
    A["Weather stations"] --> D["Step 1: same day<br/>for every station"]
    D --> E["Step 2: station field<br/>spreads the readings"]
    E --> F["Step 3: trees<br/>correct what it gets wrong"]
    B["NOAA grid, 32 km"] --> F
    C["Terrain"] --> E
    C --> F
    H["Land cover"] --> F
    F --> G["Daily high and low<br/>at the place"]
```

1. **Same day for every station.** Many volunteers read their thermometer at 7 am or 5 pm, so their "day" is not the calendar day. Their readings are moved to midnight-to-midnight with the help of hourly stations nearby. Snow stations use Pacific time everywhere, so those in the Mountain zone are moved by one hour. Airports already report the right day.
2. **Station field.** Each day, the readings are spread over the map. A station counts more if it is close, at a similar height, and in a similar spot (valley, slope or summit). The method is [kriging](https://en.wikipedia.org/wiki/Kriging).
3. **Trees.** Boosted decision trees learn what step 2 usually gets wrong. Their inputs are:
   - what the station field says, with and without the valley measure
   - the shape of the land, from 150 m to 60 km around the place, and the distance to the coast
   - what covers the ground: trees, buildings, water and so on
   - how enclosed the place is, because cold air collects where it cannot drain
   - NOAA's temperature at several heights, snow, wind, sunlight, clouds, humidity and depth of the mixed air on that day, and the season

The daily high and the daily low are modelled apart. The daily mean is the average of the two.

**Maps.** A map cell is 1 arc-minute wide, about 1 mile. The model is asked at 16 places in each cell, and the cell gets their average. One place per cell is not enough: for daily lows it is within about 0.3 °C of that average in only half of the cells (RMSE 0.7 to 0.8).

## Model versions

| Version | Predicts | What was new | Tested on | Error of the mean | Code |
|---|---|---|---|---|---|
| v1.0 | months | Published topography formulas, no stations | 2021 (built on 2023 in three regions) | 1.85 | `models.py` |
| v2.0 | months | Station field and trees | 2021 | 1.03 | `learn.py`, `evaluate.py` |
| v3.0 | days | The same idea, day by day | 2020 | 1.59 | `daily.py` |
| v3.1 | days | Volunteers moved to the midnight day | 2019 | 1.36 | `hourly.py` |
| v4.0 | days | Snow and fire-weather stations checked and corrected too | 2025 | 1.36 | `rounds.py` |
| **v4.9** | days | 30 m terrain, land cover, how enclosed a place is | 2025 | **1.31** | `rounds.py` |

The errors of v3.0, v3.1 and v4 should not be compared directly: the years differ, and from v3.1 on only stations with a true midnight day are used as the truth. All 13 versions of v4, kept or rejected, are in [VERSIONS.md](VERSIONS.md):

![Every version tried](results/rounds_versions.png)

*The axis is zoomed in. The three changes that were kept lower the error by 4%.*

## History

| Round | Question | Answer |
|---|---|---|
| 1. Formulas | Can known topography formulas sharpen the NOAA grid? | A little: 17% less error in Utah, 25% in Arizona, 46% in California. They fail in cold winter valleys. |
| 2. Stations | What if nearby stations are used as well? | Error falls from 1.85 to 1.03 °C for monthly means. Most of the gain is from stations and terrain, 0.04 °C from NOAA data. |
| 3. Days | Does it work for single days? | Yes: 1.59 °C against 3.02 for the NOAA grid. Lows are harder than highs. |
| 4. Same day | Do stations disagree because their days differ? | Partly. The gain for the model is small (0.04 °C for lows), but the scores became fairer. |
| 5. Place | What is left, and does it hold in a recent year? | 43% of the squared error of lows was the same every day at the same station. Describing the land around it better is what helped. It holds in 2025. |
| 6. Maps | Is the map as good as the test at single places? | Almost: 1.36 against 1.32 °C at hidden stations. The cold pool in the Uinta Basin is still too warm. |

## Setup

Python 3.10 or later, about 4 GB of memory and 6 GB of disk.

```bash
git clone https://github.com/mikepig/weather_topography.git
cd weather_topography
pip install -r requirements.txt
```

## Usage

The data are not in the repository. The scripts download them. NOAA's server is slow, so the downloads take a few hours in total.

**1. Monthly model** (v1 and v2)

```bash
python download.py          # about 270 MB is kept
python check.py
python evaluate.py test     # scores 2021, about 20 minutes
python maps.py              # maps, about 1 hour
python figures.py
```

**2. Daily model** (v3.0), after step 1

```bash
python daily_download.py    # about 330 MB
python daily.py table       # line everything up by station and day
python check_daily.py
python daily.py test        # scores 2020, about 75 minutes
python daily_maps.py
python daily_figures.py
```

**3. Same day for every station** (v3.1), after step 2

```bash
python hourly_download.py   # 2019 and 2025, and hourly readings: about 330 MB
python hourly.py table
python check_hourly.py
python hourly.py work test  # 2019, about 50 minutes. The same again with "remote"
python hourly.py score test
python hourly_figures.py
```

**4. Best model** (v4), after step 3

```bash
python fine_land.py               # 30 m terrain around each station, 2 minutes
python land_cover.py              # land cover around each station, 3 minutes
python rounds.py table dev        # 2022-2023
python rounds.py table final      # 2025
python check_rounds.py final
python rounds.py work final v4.9  # about 1 hour, can be stopped and started again
python rounds.py work final v4.0
python rounds.py score final v4.0 v4.9
python rounds.py work remote v4.9 # remote places, about 45 minutes
python rounds.py work remote v4.0
python rounds.py score remote v4.0 v4.9
python rounds_figures.py
```

**5. 1-mile maps** (v4.9), after step 4

```bash
python round_maps.py days         # picks the two days and gets PRISM for them
python map_land.py                # land at 20 million places: reads 11 GB, keeps 1.2 GB, about 1.5 hours
python round_maps.py fit          # learns from all stations, 2 minutes
python round_maps.py map          # both days, about 50 minutes. Can be stopped and started again
python round_maps.py score
python round_maps.py basin        # the cold pool next to its readings
python round_maps.py hidden       # reads the map at hidden stations, about 15 minutes
python check_maps.py finished
python rounds_figures.py
python verify.py                  # the numbers of this page, computed again
```

## Data

| Source | Used for | Detail |
|---|---|---|
| [NOAA NARR](https://psl.noaa.gov/data/gridded/data.narr.html) | the coarse grid | 32 km, daily and 3-hourly |
| [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) | daily highs and lows | 3,174 stations: volunteers, airports, snow stations, fire-weather stations |
| NOAA Global Summary of the Month | monthly means | round 1 and 2 |
| NOAA GHCNh and [USDA NRCS](https://www.nrcs.usda.gov/wps/portal/wcc/home/) | hourly readings | about 300 airports and 690 snow stations |
| NOAA ETOPO 2022 | terrain | 450 m |
| [Terrain tiles](https://registry.opendata.aws/terrain-tiles/) | terrain close to a station | about 30 m |
| [ESA WorldCover 2021](https://esa-worldcover.org) | land cover | 10 m |
| [PRISM](https://prism.oregonstate.edu) | comparison of maps only | 800 m |

Time windows: the target is the day from midnight to midnight, local standard time. Station readings are checked and moved to it. NOAA's grid uses UTC days, so two of them are mixed to match. PRISM's day ends at 12 UTC, so it is only used to compare maps. How each window was measured is in the window table in [LOG.md](LOG.md).

## How it is tested

- **Hidden stations.** Stations are hidden in blocks of a quarter degree, one tenth at a time. The model never sees the station it is scored on, nor the others in its block. The nearest visible station is typically 20 km away. One small exception: the filters that remove stations with a doubtful day compare them with neighbours before any station is hidden. Leaving hidden stations out there changed the error of one tested group by 0.001 °C.
- **Hidden years.** Versions are chosen on 2022 and 2023. Each test year (2019, 2020, 2021, 2025) was scored once, after the model was fixed and written down.
- **Remote places.** The same test with blocks of one degree, where the nearest visible station is typically 35 km away.
- **Same rows for all.** All versions of v4 are scored on exactly the same stations and days.
- **Checks.** `check.py`, `check_daily.py`, `check_hourly.py`, `check_rounds.py` and `check_maps.py` test the code on real data, for example that changing a hidden station does not change its prediction. `verify.py` computes the numbers of this page again from the data (`claims.csv`). The findings are also checked by a second AI agent that tries to prove them wrong.

## Limits

- **Uinta Basin floor in winter.** Cold air can be trapped there for weeks. Only one station on the floor reports a true midnight day, which makes it hard to judge. In the winter months of 2025 the model (1.34 °C) is no better there than stations only (1.32). The NOAA grid has 2.27. The map shows the problem: on 30 January 2025 it is on average 1.8 °C too warm at the eight stations on the floor, although the model has seen their readings. Duchesne alone is 4.5 °C too warm. PRISM fits them better (on average 0.1 °C too cold). It is built from station readings too, probably including these.
- **Daily lows are the hard part.** 39% of their squared error is the same every day at the same station, so it comes from the place, not the weather. In a small test, more stations helped and more days did not.
- **The last gains are uneven.** From v4.0 to v4.9, lows get better at 59% of the stations. The gain is largest at volunteers (0.22 °C, only 53 stations) and smallest at snow stations (0.05 °C).
- **A map cell is an average, a thermometer is a point.** Where the station stands more than 100 m above or below the average height of its map cell, the error of the map is 1.49 °C instead of 1.32 for the daily mean.
- **Needs stations.** The model needs readings of the day it maps. It is not a forecast.
- **Snow-station thermometers.** The USDA reports a [known bias](https://www.nrcs.usda.gov/resources/guides-and-instructions/air-temperature-bias-correction) in older sensors and is replacing them. Our data do not show the full error, so nothing was corrected.
- **Fire-weather stations.** No hourly data of our own. Of those that can be compared with neighbours, 1 in 10 clearly fits another day and is not used as truth. With those stations included, the errors are about 0.01 °C higher. A third could not be tested.
- **Small differences between computers.** The trees come out slightly different in another version of scikit-learn: single lows differ by about 0.2 °C, the errors in the tables by less than 0.01.
- **Maps of two days so far.** Once the land is collected, a new day takes about 25 minutes on a laptop with four cores.

## Repository

| File | What it does |
|---|---|
| `config.py` | years, area and folders |
| `download.py`, `daily_download.py`, `hourly_download.py`, `fine_land.py`, `land_cover.py` | get the data |
| `terrain.py` | shape of the land |
| `models.py` | topography formulas from the literature |
| `learn.py` | station field and trees |
| `evaluate.py`, `daily.py`, `hourly.py`, `rounds.py` | the four studies: build, test, score |
| `map_land.py`, `round_maps.py` | 1-mile maps with v4.9 |
| `maps.py`, `daily_maps.py` | maps with v2.0 and v3.0 |
| `check*.py` | checks of data and code |
| `verify.py`, `claims.csv`, `recount.py` | compute the numbers of this page again |
| `*figures.py` | figures |
| `results/` | scores and figures |
| [LOG.md](LOG.md) | every change, test plan, result and mistake, in order |
| [VERSIONS.md](VERSIONS.md) | every model version with its scores |

## References

Methods
- Liston and Elder (2006), MicroMet, [doi:10.1175/JHM486.1](https://doi.org/10.1175/JHM486.1): fixed temperature change with height, by month
- Gao et al. (2012), [doi:10.5194/hess-16-4661-2012](https://doi.org/10.5194/hess-16-4661-2012): height correction from the weather model's own levels
- Fiddes and Gruber (2014), TopoSCALE, [doi:10.5194/gmd-7-387-2014](https://doi.org/10.5194/gmd-7-387-2014)
- Wang et al. (2016), ClimateNA, [doi:10.1371/journal.pone.0156720](https://doi.org/10.1371/journal.pone.0156720)
- Cao et al. (2017), REDCAPP, [doi:10.5194/gmd-10-2905-2017](https://doi.org/10.5194/gmd-10-2905-2017): cold valleys
- Dubrule (1983), [doi:10.1007/BF01033232](https://doi.org/10.1007/BF01033232): fast leave-out test for kriging

Data
- Mesinger et al. (2006), NARR, [doi:10.1175/BAMS-87-3-343](https://doi.org/10.1175/BAMS-87-3-343)
- Menne et al. (2012), GHCN-Daily, [doi:10.1175/JTECH-D-11-00103.1](https://doi.org/10.1175/JTECH-D-11-00103.1)
- NOAA (2022), ETOPO 2022, [doi:10.25921/fd45-gt74](https://doi.org/10.25921/fd45-gt74)
- Zanaga et al. (2022), ESA WorldCover 2021, [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221)
- Daly et al. (2008), PRISM, [doi:10.1002/joc.1688](https://doi.org/10.1002/joc.1688)
