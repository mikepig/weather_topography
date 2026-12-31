"""Grill the daily code: checks on the real data. Stops at the first failure."""
import copy

import numpy as np
import pandas as pd
import xarray as xr

import daily
import evaluate
import learn
from config import DAILY, DAILY_DEV, DAILY_TEST, DAILY_YEARS, DATA


def ok(name, passed, detail=""):
    print(("PASS " if passed else "FAIL ") + name, detail, flush=True)
    assert passed, name


# --- NOAA fields ----------------------------------------------------------------------
monthly = xr.load_dataset(DATA / "narr.nc")
year = DAILY_DEV[0]
raw = xr.load_dataset(DAILY / f"narr_{year}.nc")
ok("every day of the year is there", len(raw.time) == 365 and (np.diff(raw.time) == np.timedelta64(1, "D")).all())
ok("no gaps in the NOAA fields", all(np.isfinite(raw[k]).all() for k in raw.data_vars))
for k, most in (("t2m", .05), ("t_lev", .05), ("z_lev", .5), ("snowc", .02), ("dswrf", 1), ("rhum", .5)):
    mean = raw[k].groupby("time.month").mean().values
    d = np.abs(mean - monthly[k].sel(time=str(year)).values).max()
    ok(f"daily {k} averages to NOAA's own monthly file", d < most, f"largest difference {d:.3f}")
c = daily.local_days(year)
by_hand = 17 / 24 * float(raw.t2m[10, 40, 40]) + 7 / 24 * float(raw.t2m[11, 40, 40])
ok("local days mix two UTC days", abs(c.t2m(10)[40, 40] - by_hand) < 1e-3)

# --- readings ---------------------------------------------------------------------------
r = xr.load_dataset(DAILY / "readings.nc")
st, days, high, low, snow = daily.readings()
ok("one row per station and day", st.STATION.is_unique and days.is_unique)
ok("highs are never below lows", not (high < low).any())
hour = pd.DataFrame(r.HOUR.sel(station=st.STATION.values, time=str(year)).values).median(axis=1).values
k = days.get_loc(f"{year}-06-10")
for name, pick, shift in (("morning", (hour >= 7) & (hour <= 8), 1), ("evening", (hour >= 16) & (hour <= 18), 0)):
    then = r.TMAX.sel(station=st.STATION.values).values[:, k + shift]
    use = pick & np.isfinite(high[:, k])
    ok(f"highs of {name} stations sit on the right day", use.sum() > 100 and np.allclose(high[use, k], then[use]), f"{use.sum()} stations")

# --- table --------------------------------------------------------------------------------
t = daily.Table()
ok("table has the planned days", all((t.days.year == y).sum() == n for y, n in zip(DAILY_YEARS, (365, 73, 73))), str(len(t.days)))
ok("table matches the readings", np.allclose(t.obs["high"], high[:, days.isin(t.days)], equal_nan=True, atol=1e-4))
s = t.sites
j = int(np.flatnonzero(t.days.year == year)[7])
f = daily.describe(c, t.days[j], *(s[q].values.astype(float) for q in ("LONGITUDE", "LATITUDE", "ELEVATION")))
ok("table matches a fresh calculation", np.allclose(np.stack([f[q] for q in t.names], 1), t.noaa[j], atol=1e-3))

# --- the model ------------------------------------------------------------------------------
i = np.flatnonzero(np.isfinite(t.obs["low"][:, j]))
points, reading, group = s[daily.PLACES["valley"]].values[i], t.obs["low"][i, j].astype(float), evaluate.groups(s.iloc[i], .25, k=5)
field = learn.StationField()
got = learn.leave_out(field.noisy_cov(field.theta, points), field.line(points), reading, group)
again = np.empty(len(i))
for g in range(5):
    again[group == g] = learn.StationField().fit(points[group != g], reading[group != g]).predict(points[group == g])
ok("leaving groups out at once equals fitting again", np.abs(got - again).max() < 1e-8, f"{np.abs(got - again).max():.1e}")

fold = evaluate.groups(s, .25)
teach = np.flatnonzero(t.days.year == DAILY_DEV[0])[::9]
ask, hidden = np.flatnonzero(t.days.year == DAILY_DEV[1])[::30], np.flatnonzero(fold == 0)
before = daily.Recipe(t, "low", fold != 0, teach, .25)
p = before.predict(hidden, ask)
fake = copy.copy(t)
fake.obs, fake.snow = {q: v.copy() for q, v in t.obs.items()}, t.snow.copy()
fake.obs["low"][hidden] += 50
fake.snow[hidden] = 3000
q = daily.Recipe(fake, "low", fold != 0, teach, .25).predict(hidden, ask)
ok("hidden stations cannot influence their own prediction", np.allclose(p.values, q.values, atol=1e-5), f"{len(p)} predictions")
names = set().union(*(before.columns(m) for m in before.trees))
ok("trees get no coordinates, names or readings", not names & {"x", "y", "LATITUDE", "LONGITUDE", "STATION", "high", "low", "plain", "valley", "bilinear"},
   f"{len(names)} different inputs")
one, d = hidden[:1], ask[0]
near = [n for n in before.use if np.isfinite(t.snow[n, d])]
w = np.array([np.exp(-np.hypot(s.x[n] - s.x[one[0]], s.y[n] - s.y[one[0]]) / 40 - abs(s.z[n] - s.z[one[0]]) / 300) for n in near])
ok("snow nearby matches a hand calculation", np.isclose(before.snow_near(d, before.weights(one))[0, 0], (w * (t.snow[near, d] >= 25)).sum() / w.sum()))

grid = before.at_points(d, *(s[q].values[hidden] for q in ("x", "y", "z")), before.inputs_at(hidden, d))
rows = p[p.day == d]
ok("the map route gives the same numbers as the test route",
   np.allclose(pd.Series(grid["blend"], hidden)[rows.site], rows.blend, atol=1e-3), f"{len(rows)} stations")
print("All checks passed")
