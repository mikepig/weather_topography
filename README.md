# weather_topography

Can local topography turn coarse NOAA weather data (32 km) into useful 1-mile data?
An experiment with monthly and daily temperature over the western US.

**Short answer:** topography alone helps a little. Topography plus nearby stations works well, by month and by day.

## Monthly result

Error (RMSE, °C) at 3,120 real stations that were hidden from the models, in 2021, a year that was not used to build them:

| Method | Error |
|---|---|
| NOAA grid, plain interpolation | 2.41 |
| Best topography formula (round one) | 1.85 |
| REDCAPP, a published method for cold valleys | 1.75 |
| Stations only, no NOAA data | 1.19 |
| New model without NOAA data | 1.07 |
| **New model (blend)** | **1.03** |

![Maps](results/maps_west.png)

![Scores](results/scores_west.png)

![Valleys and months](results/valleys_and_months.png)

- 71% of predictions are within 1 °C. Round one's best reached 41%.
- Deep winter valleys, the weak spot of round one, drop to 1.2 °C (NOAA grid 3.8, round one 2.1).
- Against PRISM, over 1.29 million 1-mile cells: NOAA grid 2.08 °C, round one 2.01, new model 1.01.
- Most of the gain comes from stations and terrain. The NOAA data adds 0.04 °C near stations and 0.07 °C in remote places.
- Neighbouring stations (under 3 km apart, similar height) already differ by about 0.6 °C, so a map cannot do much better. Part of that comes from volunteers who read at other hours (see below).

## Daily result

Error (RMSE, °C) on every day of 2020, a year that was not used to build the model, at 3,061 hidden stations (about 1 million station-days):

| Method | Daily mean | High | Low |
|---|---|---|---|
| NOAA grid, plain interpolation | 3.02 | | |
| Best topography formula (round one) | 2.59 | | |
| Stations only, no NOAA data | 1.76 | 1.86 | 2.85 |
| New model without NOAA data | 1.62 | 1.86 | 2.50 |
| **New model** | **1.59** | **1.83** | **2.45** |

![Daily scores](results/daily_scores.png)

![Daily error by month and the Uinta Basin](results/daily_basin.png)

![Daily maps](results/daily_maps.png)

- 83% of daily means are within 2 °C (NOAA grid 51%), 54% within 1 °C (27%).
- Two stations less than 3 km apart differ by about 1.55 °C on a typical day. Part of that is a different day, see the next section.
- Averaged to months, the error is 1.04 °C. The monthly model had 1.03 °C in 2021.
- In remote places (nearest station about 35 km away) the error is 1.68 °C.
- NOAA's daily grid has no highs and lows, only the mean. Its fields improve the new model by just 0.03 °C.
- Daily maps against PRISM on two days: 2.13 and 1.57 °C (NOAA grid 2.98 and 2.95). PRISM's day ends at 5 am, so its lows can belong to another night.

## Same day for every station (hourly data)

Airports report midnight to midnight. Snow stations do too, but on Pacific time everywhere, so in the Mountain zone their day runs from 1 am to 1 am. For fire-weather stations midnight is likely but checked at 9 stations only. Most volunteers (42% of all stations) read at 7 am, 5 pm and so on, so their low can belong to another night:

![Reading hour](results/reading_hour.png)

Volunteer readings are now moved to the midnight day with hourly readings of nearby stations, and count a little less. Error (RMSE, °C) in 2019, another unused year, at 1,779 hidden stations that report the midnight day:

| Method | Daily mean | High | Low |
|---|---|---|---|
| NOAA grid, plain interpolation | 2.84 | 3.71 | 3.90 |
| Stations only, same day | 1.52 | 1.60 | 2.50 |
| Daily model as before | 1.38 | 1.59 | 2.15 |
| **Daily model, same day** | **1.36** | **1.57** | **2.11** |

![Hourly scores](results/hourly_scores.png)

- The gain is real but small: 0.04 °C for lows (95% interval 0.03 to 0.05), 0.02 °C for highs and the mean. It shows in every station network, but for highs at snow stations it is too small to be sure.
- It helps single days only. The average error of each station did not improve (lows 1.36 before, 1.38 now).
- These errors are lower than in the 2020 table mostly because volunteers with another day are no longer used as the truth.
- Averaged to months there is no gain (0.96 °C, before 0.94).
- Neighbours that share the midnight day differ by only 1.3 °C in the low (32 pairs). If one is a volunteer with another day, by 2.9 °C. So the lows still have room to improve.
- It does not solve the Uinta Basin (below).

## How the new model works

1. **Station field:** spreads nearby station readings to places at a similar height and in a similar spot (valley, slope or summit).
2. **Trees:** learn what step 1 gets wrong, from the shape of the land and NOAA snow, wind, sunlight and temperature layers.

The daily model does this for the high and the low of each day. Its trees see the station field with and without the valley measure. The daily mean is the average of the two.

`hourly.py` is the same daily model with one step before it: every station gets the midnight day.

## Run

```
pip install -r requirements.txt
python download.py        # keeps about 270 MB
python check.py
python evaluate.py test   # about 20 minutes, or dev for 2022-2023
python maps.py            # the slowest step, about 1 hour
python figures.py

# daily, after download.py
python daily_download.py  # about 330 MB. NOAA is slow: 40 minutes or more
python daily.py table
python check_daily.py
python daily.py dev       # 2022-2023, about 30 minutes
python daily.py test      # 2020, about 75 minutes. Needs 4 GB of memory
python daily_maps.py
python daily_figures.py

# same day for every station, after the daily model
python hourly_download.py    # about 180 MB, 40 minutes
python hourly.py table
python check_hourly.py
python hourly.py work dev    # 2022-2023, about 10 minutes
python hourly.py score dev
python hourly.py work test   # 2019, about 50 minutes. The same again for remote
python hourly.py score test
python hourly.py details test
python hourly_figures.py
```

## Data

- Coarse: [NOAA NARR](https://psl.noaa.gov/data/gridded/data.narr.html), 32 km
- Terrain: NOAA ETOPO 2022, 450 m
- Stations: NOAA Global Summary of the Month, and GHCN-Daily for the daily model
- Hourly: NOAA GHCNh (airports) and [USDA NRCS](https://www.nrcs.usda.gov/wps/portal/wcc/home/) (snow stations)
- Fine reference: [PRISM](https://prism.oregonstate.edu), 800 m

## Keep in mind

- One variable (temperature) and three years each: 2021-2023 monthly, 2020, 2022 and 2023 daily, plus every second day of 2019.
- Daily highs from stations read in the morning are moved to the day before. Station-years that still do not line up (5%) are left out.
- Lows are harder than highs, also when every station has the same day.
- The daily maps still use the daily model without the midnight step.
- Reruns on the same machine give the same test scores. On another machine, single predictions can move by about 0.1 °C and the scores by a few thousandths.
- The new model needs station readings for the month being mapped.
- PRISM uses the same stations, so the hidden-station test is the fair one. The PRISM maps are only for comparison.
- Open problem: the Uinta Basin floor in winter. The new model (1.7 °C over three winters) beats the NOAA grid (5.1 °C) but not stations only (1.3 °C). NOAA's snow is missing there in the coldest winter, and the model lets warm mountain stations count too much. The same holds by day: 2.1 °C against 1.9 °C for stations only and 3.6 °C for the NOAA grid. With the same day for every station it stays open: only one station on the floor reports that day, and there the daily mean did not change (1.6 °C). Details in `LOG.md`.
- 225 stations were left out because their listed height is more than 100 m off the terrain.

Changes are in `LOG.md`, sources of the methods in `models.py` and `learn.py`. Round one (three regions, 2023) is in `results/round1` and commit `072daf7`.
