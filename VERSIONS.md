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

## Earlier baselines

| Version | Date | What it is | Baseline | Error | Code |
|---|---|---|---|---|---|
