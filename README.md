# weather_topography

Can local topography turn coarse NOAA weather data (32 km) into useful 1-mile data?
An experiment with monthly mean temperature over the western US.

**Short answer:** topography alone helps a little. Topography plus nearby stations works well.

## Result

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
- Neighbouring stations (under 3 km apart, similar height) already differ by about 0.6 °C, so no map can do much better than that.

## How the new model works

1. **Station field:** spreads nearby station readings to places at a similar height and in a similar spot (valley, slope or summit).
2. **Trees:** learn what step 1 gets wrong, from the shape of the land and NOAA snow, wind, sunlight and temperature layers.

## Run

```
pip install -r requirements.txt
python download.py        # keeps about 270 MB
python check.py
python evaluate.py test   # about 20 minutes, or dev for 2022-2023
python maps.py            # the slowest step, about 1 hour
python figures.py
```

## Data

- Coarse: [NOAA NARR](https://psl.noaa.gov/data/gridded/data.narr.html), 32 km
- Terrain: NOAA ETOPO 2022, 450 m
- Stations: NOAA Global Summary of the Month
- Fine reference: [PRISM](https://prism.oregonstate.edu), 800 m

## Keep in mind

- One variable (monthly mean temperature) and three years.
- Reruns on the same machine give the same test scores. On another machine, single predictions can move by about 0.1 °C and the scores by a few thousandths.
- The new model needs station readings for the month being mapped.
- PRISM uses the same stations, so the hidden-station test is the fair one. The PRISM maps are only for comparison.
- Open problem: the Uinta Basin floor in winter. The new model (1.7 °C over three winters) beats the NOAA grid (5.1 °C) but not stations only (1.3 °C). NOAA's snow is missing there in the coldest winter, and the model lets warm mountain stations count too much. Details in `LOG.md`.
- 225 stations were left out because their listed height is more than 100 m off the terrain.

Rules are in `HARNESS.md`, changes in `LOG.md`, sources of the methods in `models.py` and `learn.py`. Round one (three regions, 2023) is in `results/round1` and commit `072daf7`.
