"""Grill the code: checks on the real data. Stops at the first failure."""
import itertools

import numpy as np
import pandas as pd
import xarray as xr

import compare
import models
from config import DATA, REGIONS, YEAR


def ok(name, passed, detail=""):
    print(("PASS " if passed else "FAIL ") + name, detail)
    assert passed, name


c = models.Coarse()
s, n, w, e = REGIONS["UT"]
lon, lat = np.meshgrid(np.arange(w + .1, e, .25), np.arange(s + .1, n, .25))
lon, lat = lon.ravel(), lat.ravel()
z0 = c.at(c.z, lon, lat)
in_ut = np.argwhere(((c.ds.lat > s) & (c.ds.lat < n) & (c.ds.lon > w) & (c.ds.lon < e)).values)

# The projection must reproduce the coordinates stored in the NOAA file.
px, py = c.to_xy(c.ds.lon.values, c.ds.lat.values)
gx, gy = np.meshgrid(c.x, c.y)
err = np.hypot(px - gx, py - gy).max()
ok("projection matches the NARR file", err < 500, f"largest error {err:.0f} m of 32463 m cells")

ok("12 months of the right year", list(c.ds.month.values) == list(range(1, 13))
   and set(c.ds.time.dt.year.values) == {YEAR})
ok("coarse grid has no missing values", all(np.isfinite(c.ds[v]).all() for v in ("t2m", "t_lev", "z_lev", "z_sfc")))
ok("coarse temperatures are plausible", -30 < c.ds.t2m.min() and c.ds.t2m.max() < 45,
   f"{float(c.ds.t2m.min()):.1f} to {float(c.ds.t2m.max()):.1f} C")

# With no height difference, every lapse model must equal plain interpolation.
for name in ("fixed_lapse", "monthly_lapse", "local_lapse", "profile_lapse"):
    d = np.abs(models.MODELS[name](c, 1, lon, lat, z0) - models.bilinear(c, 1, lon, lat, z0)).max()
    ok(f"{name} adds nothing at the coarse elevation", d < 1e-9)

# Going up 1000 m must cool by the stated lapse rate.
for name, rate in (("fixed_lapse", 6.5), ("monthly_lapse", 8.1)):
    d = models.MODELS[name](c, 7, lon, lat, z0 + 1000) - models.bilinear(c, 7, lon, lat, z0)
    ok(f"{name} cools by {rate} C per km in July", np.allclose(d, -rate))

# ClimateNA uses 36 cell pairs. Same slope as regression on 9 cells?
same = []
for iy, ix in in_ut:
    zb, tb = (a[iy - 1:iy + 2, ix - 1:ix + 2].ravel() for a in (c.z, c.t2m(1)))
    dz, dt = np.array([(zb[i] - zb[j], tb[i] - tb[j]) for i, j in itertools.combinations(range(9), 2)]).T
    same.append(np.isclose((dz @ dt) / (dz @ dz), c.slope[0][iy, ix]))
ok("local lapse equals the 36-pair regression", all(same), f"{len(same)} Utah cells")
ok("local lapse is finite everywhere", np.isfinite(c.slope).all() and np.isfinite(c.r2).all())

# Vertical interpolation against numpy, one point at a time.
z = z0 + 200
t_l, h_l = (c.at(c.ds[v].values[0].astype(float), lon, lat) for v in ("t_lev", "z_lev"))
ref = [np.interp(z[i], h_l[:, i], t_l[:, i]) for i in range(len(z))]
ok("vertical interpolation matches numpy", np.allclose(ref, c.free_air(1, lon, lat, z)))

# Kriging must return the coarse value at a coarse cell.
la, lo, zz, tt = (np.array([a[tuple(i)] for i in in_ut]) for a in (c.ds.lat.values, c.ds.lon.values, c.z, c.t2m(1)))
d = np.abs(models.kriging(c, 1, lo, la, zz) - tt).max()
ok("kriging returns the coarse values at coarse cells", d < 0.05, f"largest difference {d:.3f} C")

# If the grid or the months were misplaced, moving them would lower the error.
grid, *_, pts = compare.load_region("UT")
size = grid["truth"][0].size


def rmse(dlon=0, dlat=0, dmonth=0):
    t = np.array([models.bilinear(c, (m + dmonth) % 12 + 1, pts[0][:size] + dlon, pts[1][:size] + dlat, None)
                  for m in range(12)])
    return np.sqrt(((t - grid["truth"].reshape(12, -1))**2).mean())


moved = [rmse(.36), rmse(-.36), rmse(0, .29), rmse(0, -.29), rmse(dmonth=1), rmse(dmonth=-1)]
ok("grid and months are in the right place", rmse() < min(moved), f"{rmse():.2f} C, moved {min(moved):.2f} or more")

for name, (s, n, w, e) in REGIONS.items():
    dem = xr.load_dataarray(DATA / f"etopo_{name}.nc")
    pr = xr.load_dataarray(DATA / f"prism_{name}.nc")
    ok(f"{name} fine terrain", dem.shape == ((n - s) * 60, (e - w) * 60) and bool(np.isfinite(dem).all()),
       f"{dem.shape}, {float(dem.min()):.0f} to {float(dem.max()):.0f} m")
    ok(f"{name} PRISM covers the box", pr.lat.min() < s and pr.lat.max() > n and pr.lon.min() < w and pr.lon.max() > e
       and pr.sizes["month"] == 12, f"{100 * float(np.isfinite(pr).mean()):.1f}% valid")

st = pd.read_csv(DATA / "stations.csv")
ok("station rows are unique", not st.duplicated(["STATION", "DATE"]).any(), f"{st.STATION.nunique()} stations")
ok("station year is right", st.DATE.str.startswith(str(YEAR)).all())
print("All checks passed")
