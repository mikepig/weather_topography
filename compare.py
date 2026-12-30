"""Run every model, then score it against the fine grid and the stations.

results/scores_grid.csv      against PRISM averaged to the 1 arc-minute grid
results/scores_stations.csv  against station observations
results/by_height.csv        station error by distance above or below the coarse terrain
"""
import numpy as np
import pandas as pd
import xarray as xr

import models
from config import DATA, MAX_ELEVATION_ERROR, REGIONS, RESULTS

MONTHS = range(1, 13)
# Station height compared with the coarse terrain (m).
HEIGHTS = [-np.inf, -500, -200, 200, 500, np.inf]
HEIGHT_NAMES = ["500+ m below", "200-500 m below", "within 200 m", "200-500 m above", "500+ m above"]


def overlap(src, dst):
    """Weights that average cells centred on src into cells centred on dst."""
    a, b = abs(src[1] - src[0]) / 2, abs(dst[1] - dst[0]) / 2
    lo = np.maximum(src[None] - a, dst[:, None] - b)
    hi = np.minimum(src[None] + a, dst[:, None] + b)
    w = np.clip(hi - lo, 0, None)
    return w / w.sum(axis=1, keepdims=True)


def load_region(name):
    """Fine grid points, station points and what was observed at both."""
    dem = xr.load_dataarray(DATA / f"etopo_{name}.nc")
    pr = xr.load_dataarray(DATA / f"prism_{name}.nc")
    lat, lon = dem.lat.values, dem.lon.values
    wy, wx = overlap(pr.lat.values, lat), overlap(pr.lon.values, lon)
    truth = np.stack([wy @ pr.sel(month=m).values.astype(float) @ wx.T for m in MONTHS])
    glon, glat = np.meshgrid(lon, lat)
    grid = dict(lat=lat, lon=lon, shape=dem.shape, z=dem.values.astype(float), truth=truth)

    st = pd.read_csv(DATA / "stations.csv").merge(
        pd.read_csv(DATA / "station_terrain.csv")[["STATION", "USGS_ELEV"]], on="STATION", validate="m:1")
    st = st[(st.region == name) & st.TAVG.notna()]
    st["good"] = (st.ELEVATION - st.USGS_ELEV).abs() <= MAX_ELEVATION_ERROR
    st = st.assign(month=st.DATE.str[5:7].astype(int)).reset_index(drop=True)
    sites = st.drop_duplicates("STATION")[["STATION", "LONGITUDE", "LATITUDE", "ELEVATION"]].reset_index(drop=True)
    fine = pr.sel(lat=xr.DataArray(sites.LATITUDE), lon=xr.DataArray(sites.LONGITUDE), method="nearest").values

    points = (np.r_[glon.ravel(), sites.LONGITUDE], np.r_[glat.ravel(), sites.LATITUDE],
              np.r_[grid["z"].ravel(), sites.ELEVATION])
    return grid, st, sites, fine, points


def run_region(c, name):
    """Model temperature on the fine grid, and a table of model and observed at stations."""
    grid, st, sites, fine, points = load_region(name)
    n = grid["truth"][0].size
    row = st.STATION.map(dict(zip(sites.STATION, sites.index))).values
    st["dz"] = (points[2] - c.at(c.z, *points[:2]))[n:][row]
    fields = {}
    for model, f in models.MODELS.items():
        t = np.stack([f(c, m, *points) for m in MONTHS])
        fields[model] = t[:, :n].reshape(12, *grid["shape"])
        st[model] = t[:, n:][st.month - 1, row]
    st["prism_800m"] = fine[st.month - 1, row]
    return grid, fields, st


def score(model, obs, month):
    e = np.asarray(model, float) - np.asarray(obs, float)
    e0 = e - pd.Series(e).groupby(np.asarray(month)).transform("mean").values
    return dict(n=len(e), bias=e.mean(), mae=np.abs(e).mean(), rmse=np.sqrt((e**2).mean()),
                rmse_no_bias=np.sqrt((e0**2).mean()))


def bootstrap(st, model, base="bilinear", n=2000, seed=0):
    """95% intervals of the RMSE and of its change against base, resampling whole stations."""
    sq = pd.DataFrame({"m": (st[model] - st.TAVG)**2, "b": (st[base] - st.TAVG)**2, "k": 1.0})
    s = sq.groupby(st.STATION.values).sum().values
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    m, b, k = s[pick].sum(axis=1).T
    rm, rb = np.sqrt(m / k), np.sqrt(b / k)
    return [*np.percentile(rm, [2.5, 97.5]), *np.percentile(rm - rb, [2.5, 97.5])]


def main():
    RESULTS.mkdir(exist_ok=True)
    c = models.Coarse()
    on_grid, at_st, by_height = [], [], []
    for name in REGIONS:
        grid, fields, every = run_region(c, name)
        st = every[every.good]
        month = np.broadcast_to(np.arange(1, 13)[:, None, None], grid["truth"].shape)
        for model, t in fields.items():
            for m in ["all", *MONTHS]:
                k = slice(None) if m == "all" else slice(m - 1, m)
                on_grid.append(dict(region=name, month=m, model=model,
                                    **score(t[k].ravel(), grid["truth"][k].ravel(), month[k].ravel())))
        for model in [*fields, "prism_800m"]:
            for m in ["all", *MONTHS]:
                s = st if m == "all" else st[st.month == m]
                row = dict(region=name, month=m, model=model, stations=s.STATION.nunique(),
                           **score(s[model], s.TAVG, s.month))
                if m == "all":
                    row["rmse_all_stations"] = score(every[model], every.TAVG, every.month)["rmse"]
                    row |= dict(zip(("rmse_low", "rmse_high", "change_low", "change_high"), bootstrap(st, model)))
                at_st.append(row)
            for label, s in st.groupby(pd.cut(st.dz, HEIGHTS, labels=HEIGHT_NAMES), observed=True):
                row = dict(region=name, height=label, model=model, stations=s.STATION.nunique(),
                           **score(s[model], s.TAVG, s.month))
                if row["stations"] >= 10:  # too few stations give a meaningless interval
                    row["rmse_low"], row["rmse_high"] = bootstrap(s, model)[:2]
                by_height.append(row)
        print(name, "done", flush=True)
    for rows, f in ((on_grid, "scores_grid"), (at_st, "scores_stations"), (by_height, "by_height")):
        pd.DataFrame(rows).round(3).to_csv(RESULTS / f"{f}.csv", index=False)


if __name__ == "__main__":
    main()
