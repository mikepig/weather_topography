"""Grill the code of the v4.9 maps: does it give the numbers of the final test again? Stops at the first failure.

python check_maps.py            needs the station pieces of "rounds.py work final v4.9"
python check_maps.py finished   also looks at the finished maps
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr

import basins
import daily
import map_land
import maps
import round_maps
import rounds
from config import FINAL_TEST, ROUNDS
from terrain import Terrain


def ok(name, passed, detail=""):
    print(("PASS " if passed else "FAIL ") + name, detail, flush=True)
    assert passed, name


t, land = rounds.Table(final=True), Terrain()
s, place = t.sites, t.sites[["LONGITUDE", "LATITUDE"]].values.T.astype(float)

# --- the land, by the new code, at the stations ----------------------------------------------
shape = round_maps.station_shape(t)
new = round_maps.wide_shape(land, *place, s.z.values.astype(float))
wide = [c for c in shape if c in new]
# The station table was made from unrounded positions. Files are rounded to a few digits.
off = (new[wide] - shape[wide]).abs().max()
ok("450 m terrain and rim: the same at every station", len(wide) == len(new.columns) and (off < 0.06).all(), f"{len(wide)} measures, largest difference {off.max():.3f}")
square = (place[1] // 1 * 1000 - place[0] // 1).astype(int)
some = pd.Series(square).value_counts().index[::40][:6]  # six squares of one degree, with many and with few stations
old, cover = rounds.fine_land()[map_land.SHAPE].values, rounds.cover()[map_land.COVER].values
a, b, edge = 0, [], []
for q in some:
    i = np.flatnonzero(square == q)
    f = map_land.terrain_at(land, *place[:, i], s.coast_km.values[i])
    a = max(a, np.abs(f[:, :-1] - old[i]).max())
    b.append(np.abs(map_land.cover_at(*place[:, i]) - cover[i]).max(axis=1))
    on = np.abs(np.stack([(map_land.TOP - place[1, i]) * map_land.PX, (place[0, i] - map_land.LEFT) * map_land.PX]) % 1 - .5) > .499
    edge.append(on.any(axis=0))
b, edge = np.concatenate(b), np.concatenate(edge)
ok("30 m terrain: the same at the stations", a < 0.001, f"{len(b)} stations, largest difference {a:.4f}")
ok("land cover: the same at the stations", (b[~edge] < 2e-4).all() and np.median(b) < 2e-4,
   f"{(b < 2e-4).sum()} of {len(b)}. The others stand exactly between two pixels of 10 m, where the two codes may take either one (largest difference {b.max():.2f})")

# --- the model: one hidden group, the same predictions as in the final test --------------------
saved, joined = pd.read_parquet(ROUNDS / "predictions_final.parquet"), basins.stations_joined()
days = np.sort(saved.day.unique())[::45]
for what in round_maps.WHAT:
    m, e = round_maps.Model(t, what, "final", 0), []
    for d in days:
        q = saved[(saved.day == d) & saved.site.isin(np.flatnonzero(~m.use))]
        i = q.site.values
        got = m.predict(m.day(d), s.x.values[i], s.y.values[i], shape.iloc[i], t.noaa[d, i], joined[i])[1]
        e.append(np.abs(got - q[f"{rounds.BEST}_{what}"].values))
    e = np.concatenate(e)
    ok(f"{what}: map code and final test agree", e.max() < 0.02, f"{len(e)} predictions, largest difference {e.max():.4f} C")
    t.obs[what][~m.use] += 50  # a hidden station may say anything
    again = m.predict(m.day(d), s.x.values[i], s.y.values[i], shape.iloc[i], t.noaa[d, i], joined[i])[1]
    t.obs[what][~m.use] -= 50
    ok(f"{what}: hidden readings change nothing", (again == got).all())
d = int(days[0])
c = daily.local_days(FINAL_TEST, t.days[[d]])
f = daily.describe(c, t.days[d], *place, s.z.values.astype(float))
ok("NOAA inputs: the same at the stations", np.abs(np.stack([f[k] for k in t.names], axis=1) - t.noaa[d]).max() < 0.01)
lat, lon, z = maps.cells(land)
i, j = map_land.points(land, np.array([0, 500, 1079]), np.array([0, 700, 1379]), lat, lon)
ok("the 16 places fill their map cell", i.shape == (16, 3) and np.allclose(land.lat[i].mean(axis=0), lat[[0, 500, 1079]]) and np.allclose(land.lon[j].mean(axis=0), lon[[0, 700, 1379]])
   and np.allclose(land.z[i, j].mean(axis=0), z[[0, 500, 1079], [0, 700, 1379]], atol=.01) and len(set(zip(i[:, 1], j[:, 1]))) == 16)

# --- the finished maps ---------------------------------------------------------------------------
if sys.argv[1:] == ["finished"]:
    m = xr.load_dataset(ROUNDS / "maps.nc")
    b = rounds.BEST
    known = np.isfinite(m.prism_low.values)
    ok("every map cell has a value, and no other", all((np.isfinite(m[k].values) == known).all() for k in (f"{b}_high", f"{b}_low", "valley_high", "noaa_mean")), f"{known[0].sum()} cells")
    ok("the high is above the low", (m[f"{b}_high"].values[known] > m[f"{b}_low"].values[known]).mean() > 0.9999, f"{(m[f'{b}_high'].values[known] <= m[f'{b}_low'].values[known]).sum()} cells are not")
    row, col = (np.round((p - m[k].values[0]) / np.diff(m[k].values).mean()).astype(int) for k, p in (("lat", place[1]), ("lon", place[0])))
    inside = (row >= 0) & (row < m.sizes["lat"]) & (col >= 0) & (col < m.sizes["lon"])
    for a, day in enumerate(m.day.values):
        d = int(np.flatnonzero(t.days == day)[0])
        for what in round_maps.WHAT:
            i = np.flatnonzero(inside & np.isfinite(t.obs[what][:, d]) & ~t.volunteer[:, d])
            i = i[known[a][row[i], col[i]] & (np.abs(m.z.values[row[i], col[i]] - s.z.values[i]) < 50)]
            e = m[f"{b}_{what}"].values[a, row[i], col[i]] - t.obs[what][i, d]
            far = np.sqrt(np.mean((m[f"{b}_{what}"].values[a, row[i], np.minimum(col[i] + 30, m.sizes["lon"] - 1)] - t.obs[what][i, d])[known[a][row[i], np.minimum(col[i] + 30, m.sizes["lon"] - 1)]]**2))
            ok(f"{day:.10} {what}: the map fits the stations it has seen, and not when it is moved by 30 cells", np.sqrt((e**2).mean()) < min(2, far / 1.5),
               f"{np.sqrt((e**2).mean()):.2f} C at {len(i)} stations, moved {far:.2f}")
print("all checks passed")
