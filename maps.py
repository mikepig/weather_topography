"""Make 1-mile maps of the whole western US for the test year, and compare them with PRISM.

Writes data/west/maps_<year>.nc and results/scores_maps.csv
"""
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

import evaluate
import models
from config import AREA, DATA, DEV_YEARS, RESULTS, TEST_YEAR
from terrain import Terrain

CELLS = 4  # 15 arc-second cells per side of a map cell: 1 arc-minute, about 1 mile
SHOW = ("bilinear", "profile_lapse", evaluate.BEST)


def overlap(src, dst):
    """Weights that average cells centred on src into cells centred on dst."""
    a, b = abs(src[1] - src[0]) / 2, abs(dst[1] - dst[0]) / 2
    lo = np.maximum(src[None] - a, dst[:, None] - b)
    hi = np.minimum(src[None] + a, dst[:, None] + b)
    w = np.clip(hi - lo, 0, None)
    return w / w.sum(axis=1, keepdims=True)


def prism(path, lat, lon):
    """PRISM averaged onto the map cells. Cells that touch the sea or the border stay empty."""
    p = xr.load_dataarray(path)
    a, rows, cols = p.values.astype(float), overlap(p.lat.values, lat), overlap(p.lon.values, lon).T
    known = np.isfinite(a)
    mean, share = rows @ np.where(known, a, 0) @ cols, rows @ known.astype(float) @ cols
    return np.where(share > 0.999, mean, np.nan)


def cells(land):
    """Map cells of 1 arc-minute: latitude, longitude and mean height."""
    south, north, west, east = AREA
    i = np.flatnonzero((land.lat > south) & (land.lat < north))
    j = np.flatnonzero((land.lon > west) & (land.lon < east))

    def block(a):
        return a.reshape(len(a) // CELLS, CELLS, -1, CELLS).mean(axis=(1, 3)) if a.ndim == 2 else a.reshape(-1, CELLS).mean(axis=1)
    return block(land.lat[i]), block(land.lon[j]), block(land.z[np.ix_(i, j)].astype(float))


def main():
    land = Terrain()
    lat, lon, z = cells(land)
    truth = np.stack([prism(DATA / f"prism_{TEST_YEAR}{m:02d}.nc", lat, lon) for m in range(1, 13)])
    use = np.isfinite(truth).all(axis=0)
    glon, glat = np.meshgrid(lon, lat)
    glon, glat, gz = glon[use], glat[use], z[use]
    print(f"{use.sum()} map cells", flush=True)

    c = models.Coarse()
    x, y = c.to_xy(glon, glat)
    shape = pd.DataFrame(land.features(glon, glat, gz)).astype("float32")
    del land
    d = evaluate.station_table()
    recipe = evaluate.Recipe(d[d.year.isin(DEV_YEARS)], d[d.year == TEST_YEAR], evaluate.BLOCKS["main"], [evaluate.BEST])

    def one(month):
        t = int(np.flatnonzero((c.year == TEST_YEAR) & (c.month == month))[0])
        d = pd.DataFrame(evaluate.describe(c, t, glon, glat, gz)).assign(x=x / 1e3, y=y / 1e3, z=gz, year=TEST_YEAR, month=month)
        d = pd.concat([d, shape], axis=1)
        d[evaluate.BEST] = recipe.predict(d)[evaluate.BEST]
        return d[list(SHOW)].values.astype("float32")
    got = Parallel(2, verbose=5)(delayed(one)(m) for m in range(1, 13))

    out, rows = {}, []
    for k, name in enumerate(SHOW):
        full = np.full(truth.shape, np.nan, "float32")
        full[:, use] = np.stack([g[:, k] for g in got])
        out[name] = (("month", "lat", "lon"), full)
        e = full[:, use] - truth[:, use]
        rows.append(dict(model=name, cells=int(use.sum()), bias=e.mean(), mae=np.abs(e).mean(), rmse=np.sqrt((e**2).mean())))
    out["prism"] = (("month", "lat", "lon"), truth.astype("float32"))
    out["z"] = (("lat", "lon"), z.astype("float32"))
    xr.Dataset(out, dict(month=range(1, 13), lat=lat, lon=lon)).to_netcdf(
        DATA / f"maps_{TEST_YEAR}.nc", encoding={k: dict(zlib=True, complevel=4) for k in out})
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "scores_maps.csv", index=False)


if __name__ == "__main__":
    main()
