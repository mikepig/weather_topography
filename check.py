"""Grill the code: checks on the real data. Stops at the first failure."""
import itertools

import numpy as np
import pandas as pd
import xarray as xr

import evaluate
import learn
import models
from config import DATA, DEV_YEARS, TEST_YEAR, YEARS
from terrain import Terrain


def ok(name, passed, detail=""):
    print(("PASS " if passed else "FAIL ") + name, detail, flush=True)
    assert passed, name


# --- NOAA grid -------------------------------------------------------------------
c = models.Coarse()
px, py = c.to_xy(c.ds.lon.values, c.ds.lat.values)
gx, gy = np.meshgrid(c.x, c.y)
err = np.hypot(px - gx, py - gy).max()
ok("projection matches the NARR file", err < 500, f"largest error {err:.0f} m of 32463 m cells")
ok("months are complete and in order", [*zip(c.year, c.month)] == [*itertools.product(sorted(YEARS), range(1, 13))])
ok("coarse grid has no missing values", all(np.isfinite(c.ds[v]).all() for v in ("t2m", "t_lev", "z_lev", "z_sfc", *evaluate.WEATHER)))

st = pd.read_csv(DATA / "stations.csv")
ok("station rows are unique", not st.duplicated(["STATION", "DATE"]).any(), f"{st.STATION.nunique()} stations")

# --- physical models ---------------------------------------------------------------
s = st.drop_duplicates("STATION").sample(300, random_state=0)
lon, lat, z = (s[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "ELEVATION"))
z0 = c.at(c.z, lon, lat)
for name in ("fixed_lapse", "monthly_lapse", "local_lapse", "profile_lapse"):
    d = np.abs(models.MODELS[name](c, 1, lon, lat, z0) - models.bilinear(c, 1, lon, lat, z0)).max()
    ok(f"{name} adds nothing at the coarse elevation", d < 1e-9)
t_l, h_l = (c.at(c.ds[v].values[0].astype(float), lon, lat) for v in ("t_lev", "z_lev"))
inside = z > h_l[0]
ref = np.array([np.interp(z[i], h_l[:, i], t_l[:, i]) for i in range(len(z))])
ok("vertical interpolation matches numpy", np.allclose(ref[inside], c.free_air(0, lon, lat, z)[inside]))

# --- terrain -------------------------------------------------------------------------
land = Terrain()
ok("terrain covers the area", land.z.max() > 4200 and np.isfinite(land.z).all(), f"{land.z.shape}, highest {land.z.max():.0f} m")
f = pd.DataFrame(land.features(lon, lat, z))
ok("terrain features are finite", np.isfinite(f).all().all())


def by_hand(row, col, km):
    """The square window around one cell, cut straight from the terrain."""
    h, w = round(km / land.km / 2), int(np.round(km / land.km_x[row] / 2))
    return land.z[row - h:row + h + 1, col - w:col + w + 1]


def nearest_cells(axis, value):
    """The nearest cell, or both when the point lies on the line between two."""
    d = np.abs(axis - value)
    return np.flatnonzero(d < d.min() + 1e-6)


wrong = 0
for i in range(len(z)):
    match = []
    for row, col in itertools.product(nearest_cells(land.lat, lat[i]), nearest_cells(land.lon, lon[i])):
        w15, w30 = by_hand(row, col, 15), by_hand(row, col, 30)
        match.append(abs(z[i] - w15.mean() - f.above_mean_15km[i]) < 0.1 and abs(w15.max() - z[i] - f.below_top_15km[i]) < 0.1
                     and abs((w30 > z[i]).mean() - f.share_higher_30km[i]) < 1e-6)
    wrong += not any(match)
ok("terrain matches a hand calculation", wrong == 0, f"{len(z)} stations")

# --- learning models --------------------------------------------------------------------
d = evaluate.station_table()
cols = evaluate.features(d)
ok("trees get no coordinates, names or observations", not {"obs", "x", "y", "LONGITUDE", "LATITUDE", "STATION"} & set(cols), f"{len(cols)} features")
ok("no missing features", bool(d[cols].notna().all().all()), f"{len(d)} rows, {d.STATION.nunique()} stations")
ok("mean of listed high and low", bool(((st.TMAX + st.TMIN) / 2 - st.TAVG).abs().max() < 0.11))

one = d[(d.year == DEV_YEARS[0]) & (d.month == 1)].sample(200, random_state=0)
pts, e = one[["x", "y", "z"]].values, (one.obs - one.profile_lapse).values
theta = learn.StationField.START
k = learn.StationField._cov(theta, pts, pts)
noisy = k + np.exp(2 * theta[-1]) * np.eye(200)
line = np.column_stack([np.ones(200), (pts[:, 2] - 1500) / 1000])
inv = np.linalg.inv(noisy)
beta = np.linalg.inv(line.T @ inv @ line) @ line.T @ inv @ e
ok("station field matches the textbook formula",
   np.allclose(line @ beta + k @ inv @ (e - line @ beta), learn.StationField(theta).fit(pts, e).predict(pts)))

# --- leakage: change a hidden station's readings and its prediction must not move ----------
fold = evaluate.groups(d, 0.25)
blocks = d.assign(b=np.floor(d.LATITUDE / .25).astype(str) + np.floor(d.LONGITUDE / .25).astype(str), f=fold)
ok("a block never spans two groups", (blocks.groupby("b").f.nunique() == 1).all())
ok("a station never spans two groups", (blocks.groupby("STATION").f.nunique() == 1).all())
ok("groups are even", np.bincount(fold).min() > 0.08 * len(d), str(np.bincount(fold)))
sample = d[d.STATION.isin(d.STATION.drop_duplicates().sample(500, random_state=1))].copy()
fold = evaluate.groups(sample, 0.25)
teach, now = sample.year.isin(DEV_YEARS), sample.year.eq(TEST_YEAR) & sample.month.isin((1, 2))
hidden = fold == 0
a = evaluate.predict(sample[teach & ~hidden], sample[now & ~hidden], sample[now & hidden], 0.25)
sample.loc[hidden, "obs"] += 50
b = evaluate.predict(sample[teach & ~hidden], sample[now & ~hidden], sample[now & hidden], 0.25)
ok("hidden stations cannot influence their own prediction", np.array_equal(a[evaluate.ALL], b[evaluate.ALL]))
print("All checks passed")
