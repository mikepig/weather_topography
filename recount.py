"""Compute one number of the README again from saved predictions and data, apart from the scoring code.

python recount.py error <final|remote> <model> <mean|high|low> [network letter]
python recount.py gain <final|remote> <mean|high|low>      v4.0 minus the best version
python recount.py within <model> <degrees>                 share of daily means that close, in percent
python recount.py persistent <model> <high|low>            share of squared error that is the same every day, in percent
python recount.py median <model> <mean|high|low>          half of the estimates are closer than this
python recount.py height                                  NOAA grid corrected for height (v1.0), daily mean
python recount.py network <letters>                       share of the station-days from these networks, in percent
python recount.py months <model>                            error of the daily mean averaged to station-months
python recount.py bias <model> <high|low>                  average of predicted minus measured
python recount.py count <stations|rows|days>
python recount.py basin <model> <mean|high|low>            Vernal airport, December to February
python recount.py map <map|exact|noaa> <mean|high|low>     hidden stations on every third day: read from the 1-mile map, or at the exact place
python recount.py pool <v4.9|prism|noaa>                   map minus readings as reported, on the basin floor on 30 January 2025
python recount.py cells                                    cells of the 1-mile map
"""
import sys

import numpy as np
import pandas as pd

what, *a = sys.argv[1:]
run = a[0] if a and a[0] in ("final", "remote") else "final"
p = pd.read_parquet(f"data/rounds/predictions_{run}.parquet")
s = pd.read_csv("data/daily/table_stations.csv")
rms = lambda e: float(np.sqrt((e.astype(float)**2).mean()))
err = lambda m, w: p[f"{m}_{w}"].astype(float) - p[f"obs_{w}"].astype(float)
if what == "error":
    e = err(a[1], a[2])
    print(round(rms(e if len(a) < 4 else e[s.STATION.str[2].values[p.site] == a[3]]), 3))
elif what == "gain":
    print(round(rms(err("v4.0", a[1])) - rms(err("v4.9", a[1])), 3))
elif what == "within":
    print(round(100 * float((err(a[0], "mean").abs() <= float(a[1])).mean()), 1))
elif what == "persistent":
    e = err(a[0], a[1])
    print(round(100 * float((e.groupby(p.site).transform("mean")**2).mean() / (e**2).mean()), 1))
elif what == "median":
    print(round(float(err(a[0], a[1]).abs().median()), 2))
elif what == "height":
    with np.load("data/rounds/table_dev.npz") as f:
        first = len(f["days"])
    with np.load("data/rounds/table_final.npz") as f:
        grid = f["noaa"][:, :, list(f["names"]).index("profile_lapse")]
    print(round(rms(grid[p.day - first, p.site] - p.obs_mean), 3))
elif what == "network":
    print(round(100 * float(s.STATION.str[2].isin(list(a[0])).values[p.site].mean()), 1))
elif what == "months":
    days = pd.DatetimeIndex(np.concatenate([np.load(f"data/rounds/table_{k}.npz")["days"] for k in ("dev", "final")]))
    e = err(a[0], "mean").groupby([p.site, days.month.values[p.day]]).agg(["mean", "size"])
    print(round(rms(e["mean"][e["size"] >= 20]), 3))
elif what == "bias":
    print(round(float(err(a[0], a[1]).mean()), 2))
elif what == "count":
    print(dict(stations=p.site.nunique(), rows=len(p), days=p.day.nunique())[a[0]])
elif what == "basin":
    days = pd.DatetimeIndex(np.concatenate([np.load(f"data/rounds/table_{k}.npz")["days"] for k in ("dev", "final")]))
    k = (s.NAME.values[p.site] == "VERNAL MUNI AP") & np.isin(days.month.values[p.day], (12, 1, 2))
    print(int(k.sum()), "days", round(rms(err(a[0], a[1])[k]), 2))
elif what == "map":
    p = pd.read_parquet("data/rounds/predictions_map.parquet")
    print(len(p), "station-days", round(rms(err(a[0], a[1])), 3))
elif what in ("pool", "cells"):
    import xarray as xr
    m = xr.open_dataset("data/rounds/maps.nc")
    if what == "cells":
        print(int(np.isfinite(m["v4.9_low"][0].values).sum()))
    else:
        with np.load("data/rounds/table_final.npz") as f:
            n = list(pd.DatetimeIndex(f["days"])).index(pd.Timestamp("2025-01-30"))
            read = (f["high"][:, n] + f["low"][:, n]) / 2
        i = np.flatnonzero((s.LATITUDE > 39.9) & (s.LATITUDE < 40.7) & (s.LONGITUDE > -110.7) & (s.LONGITUDE < -109.2) & (s.z < 1700) & np.isfinite(read))
        grid = m[a[0] + "_mean"].sel(day="2025-01-30").values
        row, col = (np.abs(m[k].values[None] - s[c].values[i, None]).argmin(axis=1) for k, c in (("lat", "LATITUDE"), ("lon", "LONGITUDE")))
        print(len(i), "stations", round(float(np.mean(grid[row, col] - read[i])), 2))
