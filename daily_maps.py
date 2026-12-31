"""Maps of two days of the test year for the whole western US, next to PRISM.

The days are picked from the station readings by a fixed rule: the strongest cold pool in the
Uinta Basin (December to February), and the hottest day of the West.

Writes data/daily/maps.nc and results/daily_scores_maps.csv
"""
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed, parallel_config

import daily
import maps
from config import DAILY, DAILY_DEV, DAILY_TEST, RESULTS
from evaluate import BLOCKS
from terrain import Terrain

BEST = daily.BEST
PARTS = 48


def pick_days(t):
    """Numbers of the coldest-pool day and the hottest day."""
    s, mean = t.sites, (t.obs["high"] + t.obs["low"]) / 2
    test, b = t.days.year == DAILY_TEST, daily.BASIN
    near = (s.LATITUDE.between(b["south"] - .3, b["north"] + .5) & s.LONGITUDE.between(b["west"] - .5, b["east"] + .2)).values
    floor, slope = near & (s.z < b["top"]).values, near & s.z.between(2000, 2400).values
    pool = np.nanmean(mean[slope], axis=0) - np.nanmean(mean[floor], axis=0)
    cold = np.where(test & (t.season == 0), pool, -np.inf).argmax()
    hot = np.where(test, np.nanmean(t.obs["high"], axis=0), -np.inf).argmax()
    print("cold pool day", t.days[cold].date(), f"slopes {pool[cold]:.1f} C warmer than the floor | hottest day", t.days[hot].date(), flush=True)
    return [int(cold), int(hot)]


def main():
    t = daily.Table()
    days = pick_days(t)
    # A PRISM day ends at 12 UTC, so its high is the one of the day before.
    files = {}
    for d in days:
        for what, kind, stamp in (("low", "tmin", t.days[d]), ("high", "tmax", t.days[d] + pd.Timedelta("1D"))):
            files[d, what] = DAILY / f"prism_{kind}_{stamp:%Y%m%d}.nc"
            if not files[d, what].exists():
                import download
                download.save_prism(kind, f"{stamp:%Y%m%d}", files[d, what])

    land = Terrain()
    lat, lon, z = maps.cells(land)
    truth = {k: maps.prism(p, lat, lon) for k, p in files.items()}
    use = np.isfinite(np.stack(list(truth.values()))).all(axis=0)
    glon, glat = np.meshgrid(lon, lat)
    glon, glat, gz = glon[use], glat[use], z[use]
    print(f"{use.sum()} map cells", flush=True)
    shape = pd.DataFrame(land.features(glon, glat, gz)).assign(z=gz).astype("float32")
    del land
    c = daily.local_days(DAILY_TEST, t.days[np.sort(days)])
    x, y = (a / 1e3 for a in c.to_xy(glon, glat))

    everyone, teach = np.ones(len(t.sites), bool), np.flatnonzero(np.isin(t.days.year, DAILY_DEV))
    with parallel_config("loky", inner_max_num_threads=1):
        recipes = dict(zip(("high", "low"), Parallel(2)(delayed(daily.Recipe)(
            t, w, everyone, teach, BLOCKS["main"], ("valley", BEST)) for w in ("high", "low"))))
        for r in recipes.values():  # lighter to hand over
            r.cached, r.t.noaa = (None, None), None

        def one(d, i):
            noaa = pd.DataFrame(daily.describe(c, t.days[d], glon[i], glat[i], gz[i]))
            inputs = pd.concat([shape.iloc[i].reset_index(drop=True), noaa], axis=1)
            got = {w: r.at_points(d, x[i], y[i], gz[i], inputs) for w, r in recipes.items()}
            return np.stack([noaa.bilinear, *(got[w][m] for m in ("valley", BEST) for w in ("high", "low"))]).astype("float32")
        parts = np.array_split(np.arange(len(gz)), PARTS)
        got = Parallel(3, verbose=5)(delayed(one)(d, i) for d in days for i in parts)

    names, out, rows = ["bilinear_mean", "valley_high", "valley_low", f"{BEST}_high", f"{BEST}_low"], {}, []
    for k, d in enumerate(days):
        a = dict(zip(names, np.concatenate(got[k * PARTS:(k + 1) * PARTS], axis=1)))
        a |= {f"prism_{w}": truth[d, w][use] for w in ("high", "low")}
        for m in ("valley", BEST, "prism"):
            a[f"{m}_mean"] = (a[f"{m}_high"] + a[f"{m}_low"]) / 2
        for key, v in a.items():
            m, what = key.rsplit("_", 1)
            full = out.setdefault(key, np.full((len(days), *use.shape), np.nan, "float32"))
            full[k][use] = v
            if m != "prism":
                e = v - a[f"prism_{what}"]
                rows.append(dict(day=str(t.days[d].date()), what=what, model=m, cells=len(e), bias=e.mean(), rmse=np.sqrt((e**2).mean())))
    xr.Dataset({k: (("day", "lat", "lon"), v) for k, v in out.items()},
               dict(day=t.days[days], lat=lat, lon=lon)).to_netcdf(
        DAILY / "maps.nc", encoding={k: dict(zlib=True, complevel=4) for k in out})
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "daily_scores_maps.csv", index=False)


if __name__ == "__main__":
    main()
