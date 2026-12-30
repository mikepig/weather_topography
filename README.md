# weather_topography

Can local topography turn coarse NOAA weather data (32 km) into useful 1-mile data?
A small experiment with monthly mean temperature for 2023 in Utah, Arizona and California.

**Short answer:** partly. It helps a lot on mountains and fails in cold winter valleys.

## Result

Typical error (RMSE, °C) at real weather stations:

| Region | Plain interpolation | Best topography model | Change |
|---|---|---|---|
| Utah (183 stations) | 3.13 | 2.58 | -17% |
| Arizona (96) | 2.50 | 1.86 | -25% |
| California (115) | 3.04 | 1.65 | -46% |

Against the fine PRISM grid the gain is smaller: Utah 3.06 to 2.98, Arizona 2.10 to 1.84, California 2.78 to 1.61.

![Maps](results/maps_UT.png)

![Station error](results/station_error.png)

![Error by height](results/by_height.png)

- **Works:** stations 500 m or more above the coarse terrain. Utah error drops from 5.2 to 1.4 °C.
- **Fails:** winter valleys. In the Uinta Basin in February, stations read -12 to -14 °C and the model says about 0 °C. The coarse data never saw the trapped cold air.
- **Limit:** the coarse data itself is about 2 °C too warm in Utah. Topography cannot fix that.
- The topography models are close to each other. The simple 6.5 °C per km rule is nearly as good as the best one.

## Run

```
pip install -r requirements.txt
python download.py   # about 1 GB passes through, 30 MB is kept
python check.py
python compare.py
python figures.py
```

## Data

- Coarse: [NOAA NARR](https://psl.noaa.gov/data/gridded/data.narr.html), 32 km
- Terrain: NOAA ETOPO 2022, 1 arc-minute (about 1 mile)
- Fine reference: [PRISM](https://prism.oregonstate.edu), 800 m, averaged to the terrain grid
- Stations: NOAA Global Summary of the Month

## Models

All are existing methods. Sources are in `models.py`.

## Keep in mind

- One year, one variable, three regions.
- PRISM uses these stations and elevation itself, so the station scores are the fairer test.
- The best model was picked after seeing the scores.
- NARR averages the whole day. Stations and PRISM average the daily high and low.
- 31 of 437 stations were left out because their listed height is more than 100 m off USGS terrain. Another 12 had no monthly mean.

Rules are in `HARNESS.md`, changes in `LOG.md`.
