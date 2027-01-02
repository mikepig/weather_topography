# Versions

Newest first. The best version is in bold. Errors are RMSE in °C at hidden stations, lower is better.
"Together" is the error of the daily high and low together. Scores of different baselines cannot be compared.
Rule: a change is kept if it gains at least 0.01 °C and the 95% interval of the gain excludes zero. Stop after three rounds in a row that gain less than 1%.

## Baseline v4: 2022-2023, 145 days, every station on the same midnight day

| Version | Built on | The one change | Together | High | Low | Low, valleys | Gain (95% interval) | Decision |
|---|---|---|---|---|---|---|---|---|
| v4.12 | v4.9 | Volunteers count 0.3 when teaching the trees | 1.833 | 1.584 | 2.051 | 2.270 | 0.007 (0.001 to 0.012) | rejected, too small |
| v4.11 | v4.9 | Extra model for the usual error of each station | 1.840 | 1.587 | 2.062 | 2.289 | 0.000 (-0.005 to 0.006) | rejected |
| v4.10 | v4.7 | Average of four sets of trees | 1.855 | 1.588 | 2.088 | 2.301 | 0.006 (0.003 to 0.009) | rejected, too small |
| **v4.9** | v4.7 | How enclosed a place is: lowest rim in 16 directions | **1.840** | **1.586** | **2.062** | **2.285** | 0.021 (0.013 to 0.029) | **kept, best** |
| v4.8 | v4.7 | More measures from the 450 m terrain | 1.852 | 1.590 | 2.081 | 2.297 | 0.009 (0.004 to 0.014) | rejected, too small |
| v4.7 | v4.3 | Land cover: trees, buildings, water and so on | 1.861 | 1.592 | 2.096 | 2.308 | 0.029 (0.017 to 0.041) | kept |
| v4.6 | v4.3 | Larger leaves and average of four sets of trees | 1.890 | 1.609 | 2.135 | 2.371 | -0.001 (-0.006 to 0.004) | rejected |
| v4.5 | v4.3 | Larger leaves | 1.893 | 1.610 | 2.138 | 2.371 | -0.004 (-0.009 to 0.002) | rejected |
| v4.4 | v4.3 | More measures from the 450 m terrain | 1.882 | 1.600 | 2.127 | 2.371 | 0.008 (0.001 to 0.015) | rejected, too small |
| v4.3 | v4.0 | Land within 2.5 km, from 30 m terrain | 1.889 | 1.601 | 2.139 | 2.376 | 0.026 (0.011 to 0.041) | kept |
| v4.2 | v4.0 | Valley effect found anew each day | 1.911 | 1.603 | 2.175 | 2.416 | 0.005 (0.001 to 0.009) | rejected, too small |
| v4.1 | v4.0 | Daily range as an input | 1.912 | 1.604 | 2.177 | 2.426 | 0.003 (0.001 to 0.006) | rejected, too small |
| v4.0 | v3.1 | The same model on the corrected days | 1.915 | 1.605 | 2.182 | 2.429 | | start of this baseline |

### Basin round (v5.x), same baseline, built on v4.9

Main test: blocks of 1/4 degree are hidden. Hard case: closed basins in winter, high and low together. Rule and second test are in `LOG.md`.

| Version | Built on | The one change | Together | High | Low | Hard case | Gain in the hard case (95% interval) | Main test alone |
|---|---|---|---|---|---|---|---|---|
| v5.2 | v5.1 | Sharing fades with climb | 1.839 | 1.571 | 2.072 | 2.203 | 0.034 (-0.007 to 0.085) | not kept |
| v5.1 | v5.0 | Short-range term in the station field | 1.838 | 1.580 | 2.065 | 2.215 | 0.023 (-0.005 to 0.054) | not kept |
| v5.0 | v4.9 | Station field tuned on 1,200 stations instead of 400 | 1.836 | 1.577 | 2.064 | 2.227 | 0.010 (-0.013 to 0.035) | not kept |
| v4.9 | | reference | 1.840 | 1.586 | 2.062 | 2.237 | | |

### Final test on 2025 (one time)

| Version | Mean | High | Low | Together | Gain (95% interval) |
|---|---|---|---|---|---|
| **v4.9** | **1.31** | **1.52** | **2.01** | **1.78** | 0.064 (0.047 to 0.083) |
| v4.0 | 1.36 | 1.54 | 2.11 | 1.85 | |
| Stations only | 1.53 | 1.58 | 2.52 | 2.11 | |
| NOAA grid | 2.90 | 3.87 | 3.94 | 3.90 | |

## Earlier baselines

| Version | Date | What it is | Tested on | Error | Code |
|---|---|---|---|---|---|
| v3.1 | 2026-12-31 | Daily model, volunteers moved to the midnight day and with their own noise | 2019, every second day, 1,779 stations with a midnight day | mean 1.36, high 1.57, low 2.11 | `hourly.py`, commit `f63d38a` |
| v3.0 | 2026-12-31 | The monthly idea day by day, station field with and without the valley measure | 2020, 3,061 stations, all readings as reported | mean 1.59, high 1.83, low 2.45 | `daily.py`, commit `b6b0e59` |
| v2.0 | 2026-12-30 | Station field and trees for monthly means | 2021, 3,120 stations | 1.03 | `learn.py` and `evaluate.py`, commit `184b555` |
| v1.0 | 2026-12-29 | Best formula from the literature: height correction from NOAA's own levels, no stations | 2023 in Utah, Arizona and California, then 2021 in the whole West | 1.85 (2021) | `models.py`, commit `072daf7` |
