"""Grill the code of the third study: checks on the real data. Stops at the first failure.

python check_rounds.py          development years
python check_rounds.py final    also 2025
"""
import copy
import sys

import numpy as np
import xarray as xr

import daily
import evaluate
import hourly
import rounds
from config import DAILY_DEV, FINAL_TEST, HOURLY


def ok(name, passed, detail=""):
    print(("PASS " if passed else "FAIL ") + name, detail, flush=True)
    assert passed, name


final = sys.argv[1:] == ["final"]
t = rounds.Table(final=final)
s, year = t.sites, t.days.year.values
kind, zone = s.STATION.str[2].values, hourly.behind_utc(s.LATITUDE.values, s.LONGITUDE.values)

# --- the same day for every network, measured again after the correction ---------------------
for y in np.unique(year):
    h = xr.load_dataset(HOURLY / f"hours_{y}.nc").low
    at = s.STATION.isin(h.station.values).values
    c = np.flatnonzero(year == y)
    begin = np.broadcast_to((t.days[c].dayofyear.values - 1) * 24, (at.sum(), len(c)))
    v = h.sel(station=s.STATION[at].values).values
    starts = np.arange(4, 13)
    with np.errstate(all="ignore"):
        e = np.stack([np.nanmean((hourly.windows(v, begin + k, np.nanmin) - t.obs["low"][at][:, c])**2, axis=1) for k in starts])
    for name, k, z, want in (("airports", "W", 7, 7), ("airports", "W", 8, 8), ("snow stations", "S", 7, 8), ("snow stations", "S", 8, 9)):
        m = (kind[at] == k) & (zone[at] == z) & np.isfinite(e).all(axis=0)
        best = starts[np.argmin(e[:, m], axis=0)]  # snow stations read on the hour: their midnight day starts one reading later
        ok(f"{y}, {name}, {z} hours behind UTC: day starts at midnight", np.median(best) == want and (best == want).mean() > .6, f"{(best == want).mean():.0%} of {m.sum()}")

read = np.isfinite(t.obs["low"])
ok("volunteers are truth only if they read at midnight", (t.read_at[(kind == "C")[:, None] & ~t.volunteer & read] == 24).all())
ok("every reading has a high and a low", (read == np.isfinite(t.obs["high"])).all())
share = (t.volunteer & read)[kind == "R"].sum() / read[kind == "R"].sum()
ok("some fire-weather stations are not used as truth", 0 < share < .25, f"{share:.0%} of their days")

# --- years ------------------------------------------------------------------------------------
ok("2025 is opened only for the final test", final or set(year) == set(DAILY_DEV))
for run in ("dev22", "dev23", "check", *(("final", "remote") if final else ())):
    teach, ask = rounds.day_sets(t, run)
    ok(f"{run}: no day is both learned from and scored", not (teach & ask).any() and teach.any() and ask.any(), f"{teach.sum()} and {ask.sum()} days")
    ok(f"{run}: 2025 is never learned from", not (teach & (year == FINAL_TEST)).any())

# --- the model --------------------------------------------------------------------------------
land = rounds.pd.concat([rounds.fine_land(), rounds.cover(), rounds.rim()], axis=1)
ok("land measures are there for every station", len(land) == len(s) and land.notna().all().all(), f"{land.shape[1]} measures")
ok("trees get no coordinates, names or readings", not set([*hourly.columns(t), *land]) & {"x", "y", "LATITUDE", "LONGITUDE", "STATION", "high", "low", "plain", "valley"})
fold = evaluate.groups(s, .25)
fake = copy.copy(t)
fake.obs, fake.gap = ({k: v.copy() for k, v in q.items()} for q in (t.obs, t.gap))
fake.obs["low"][fold == 3] += 50
fake.gap["low"][:, fold[t.where] == 3] += 20
few = np.isin(np.arange(len(t.days)), np.r_[np.flatnonzero(year == DAILY_DEV[0])[::4], np.flatnonzero(year == DAILY_DEV[1])[::4]])
for q in (t, fake):
    q.season = np.where(few, q.season, 9)
one, two = (rounds.field(q, ("field", "dev22", "base", 3, "low", "valley", 0)) for q in (t, fake))
ok("hidden stations cannot influence their own prediction", np.allclose(one["ask"], two["ask"], atol=1e-6), f"{len(one['ask'])} predictions")
ok("or what the trees learn", np.allclose(one["teach"], two["teach"], atol=1e-6))
fake.obs["low"][fold != 3] += 5
ok("the test above works: visible stations do move them", np.abs(rounds.field(fake, ("field", "dev22", "base", 3, "low", "valley", 0))["ask"][:, 2] - one["ask"][:, 2]).mean() > 1)
print("All checks passed")
