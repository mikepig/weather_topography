"""Grill the hourly code: checks on the real data. Stops at the first failure."""
import copy

import numpy as np
import xarray as xr

import daily
import evaluate
import hourly
import learn
from config import DAILY_DEV, HOURLY, HOURLY_TEST


def ok(name, passed, detail=""):
    print(("PASS " if passed else "FAIL ") + name, detail, flush=True)
    assert passed, name


rms = lambda a: float(np.sqrt(np.nanmean(a**2)))
t, before = hourly.Table(), daily.Table()
s = t.sites
year = t.days.year.values

# --- the day ----------------------------------------------------------------------------
h = xr.load_dataset(HOURLY / f"hours_{HOURLY_TEST}.nc")
col = np.flatnonzero(year == HOURLY_TEST)
start = (t.days[col].dayofyear.values - 1) * 24 + hourly.behind_utc(s.LATITUDE.values, s.LONGITUDE.values)[:, None]
i = s.STATION.isin(h.station.values).values
k = h.sel(station=s.STATION[i].values)
for what, best in (("high", np.nanmax), ("low", np.nanmin)):
    for shift, name in ((0, "midnight day"), (-7, "day that ends at 5 pm"), (7, "day that starts at 7 am")):
        e = t.obs[what][i][:, col] - hourly.windows(k[what].values, start[i] + shift, best)
        miss = np.nanmedian(np.abs(e - np.nanmedian(e, axis=1)[:, None]))
        if shift == 0:
            right = miss
            print(f"     reported {what}: typical distance from the hourly {name} {miss:.2f} C")
        else:
            ok(f"reported {what} fits the midnight day better than the {name}", right < miss, f"{right:.2f} against {miss:.2f}")
seven = int(np.flatnonzero(t.hours == 7)[0])
at = 100  # some hourly station, on the day with its largest gap
n, d = int(t.where[at]), col[np.nanargmax(np.abs(t.gap["low"][seven, at][col]))]
first = (t.days[d].dayofyear - 1) * 24 + int(hourly.behind_utc(s.LATITUDE.values[[n]], s.LONGITUDE.values[[n]])[0])
low = h.low.sel(station=s.STATION[n]).values
hand = np.nanmin(low[first:first + 24]) - np.nanmin(low[first - 17:first + 7])
ok("gap of a 7 am reader matches a hand calculation", np.isclose(t.gap["low"][seven, at, d], hand, atol=1e-3) and hand != 0, f"{hand:.1f} C at {s.STATION[n]} on {t.days[d].date()}")

# --- readings ---------------------------------------------------------------------------
d = col[40]
both = np.isin(before.days, t.days), np.isin(t.days, before.days)
for what in ("high", "low"):
    ok(f"{what}s as reported are those of the daily study", np.allclose(before.obs[what][:, both[0]], t.obs[what][:, both[1]], equal_nan=True))
everyone = np.ones(len(s), bool)
a, b = (t.readings(m, "low", d, everyone) for m in ("as_reported", "corrected"))
v = t.volunteer[:, d]
ok("stations with a midnight day are never changed", np.array_equal(a[~v], b[~v], equal_nan=True), f"{(~v).sum()} stations")
moved = np.abs(b - a)[v]
ok("volunteer readings are moved, not replaced", 0 < np.nanmedian(moved) < 4, f"median {np.nanmedian(moved):.2f} C, largest {np.nanmax(moved):.1f}")
ok("no volunteer is used as truth", not (t.volunteer[:, d] & (t.read_at[:, d] == 24)).any())
for r in ("test", "dev22", "dev23"):
    teach, ask = hourly.day_sets(t, r)
    ok(f"{r}: no day is both learned from and scored", not (teach & ask).any() and teach.any() and ask.any(), f"{teach.sum()} and {ask.sum()} days")
ok("the test year is not in the teaching days", not (hourly.day_sets(t, "test")[0] & (year == HOURLY_TEST)).any())
own = t.noaa_own["high"][col] - t.noaa_own["low"][col]
ok("NOAA's own highs are above its lows", np.isfinite(own).all() and (own >= 0).all(), f"typical daily range {np.median(own):.1f} C")

# --- the model ----------------------------------------------------------------------------
i = np.flatnonzero(np.isfinite(b))
p = s[daily.PLACES["valley"]].values[i]
g = evaluate.groups(s.iloc[i], .25, k=5)
f = daily.Field()
y = np.stack([b[i] + 0.1 * q for q in range(5)], axis=1)
got, again = learn.leave_out(f.noisy_cov(f.theta, p), f.line(p), y, g), np.empty(len(i))
for q in range(5):
    again[g == q] = daily.Field().fit(p[g != q], y[g != q, q]).predict(p[g == q])
ok("leaving groups out at once equals fitting again", np.abs(got - again).max() < 1e-8, f"{np.abs(got - again).max():.1e}")

fold = evaluate.groups(s, .25)
fake = copy.copy(t)
fake.obs, fake.gap = ({k: v.copy() for k, v in q.items()} for q in (t.obs, t.gap))
fake.obs["low"][fold == 3] += 50
fake.gap["low"][:, fold[t.where] == 3] += 20
few = np.isin(np.arange(len(t.days)), np.r_[np.flatnonzero(year == DAILY_DEV[0])[::4], col[::20]])
for q in (t, fake):
    q.season = np.where(few, q.season, 9)
piece = ("test", "corrected", .25, 3, "low", "valley", 0)
one, two = hourly.field(t, piece), hourly.field(fake, piece)
ok("hidden stations cannot influence their own prediction", np.allclose(one["ask"], two["ask"], atol=1e-6), f"{len(one['ask'])} predictions")
ok("or what the trees learn", np.allclose(one["teach"], two["teach"], atol=1e-6))
ok("trees get no coordinates, names or readings", not set(hourly.columns(t)) & {"x", "y", "LATITUDE", "LONGITUDE", "STATION", "high", "low", "plain", "valley"})
print("All checks passed")
