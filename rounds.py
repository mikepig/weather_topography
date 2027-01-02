"""The daily model, improved version by version. Every station has the same day: midnight to midnight, local standard time.

python rounds.py table dev|final|2026       line everything up. dev: 2022-2023, final: 2025
python rounds.py work <run> <version> [s]   run: dev, near (only single places are hidden), check (another split of the stations),
                                            final or remote (2025), final26 (2026).
                                            Works s seconds, then stops. Start it again to go on
python rounds.py score <run> <version> ...  compare versions. The first one is the reference

Versions are described in VERSIONS.md. Pieces of the work are kept in data/rounds/work.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # one thread per worker: faster, and results repeat exactly
    os.environ.setdefault(k, "1")

import itertools
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import ExtraTreesRegressor

import basins
import daily
import evaluate
import hourly
import learn
from config import DAILY, DAILY_DEV, FINAL_TEST, HOURLY, RESULTS, ROUNDS, SECOND_TEST
from terrain import KM_PER_DEGREE, Terrain

# What each version changes. field: kind of station field. add: extra tree inputs. trees: settings of the trees. seeds: trees to average.
# second: lay the station field once more over what the trees leave.
VERSIONS = {
    "v4.0": dict(),  # the model of hourly.py on the corrected days
    "v4.1": dict(add=["range"]),
    "v4.2": dict(field="slope"),
    "v4.3": dict(add=["fine"]),
    "v4.4": dict(add=["fine", "land"]),
    "v4.5": dict(add=["fine"], trees=dict(min_samples_leaf=2000)),
    "v4.6": dict(add=["fine"], trees=dict(min_samples_leaf=2000, max_features=0.3), seeds=4),
    "v4.7": dict(add=["fine", "cover"]),
    "v4.8": dict(add=["fine", "cover", "land"]),
    "v4.9": dict(add=["fine", "cover", "rim"]),
    "v4.10": dict(add=["fine", "cover"], trees=dict(max_features=0.3), seeds=4),
    "v4.11": dict(add=["fine", "cover", "rim"], usual=True),
    "v4.12": dict(add=["fine", "cover", "rim"], volunteers=0.3),
    "v5.0": dict(add=["fine", "cover", "rim"], field="more"),
    "v5.1": dict(add=["fine", "cover", "rim"], field="near"),
    "v5.2": dict(add=["fine", "cover", "rim"], field="pool"),
    "v5.3": dict(add=["fine", "cover", "rim"], field="daily"),
    "v5.4": dict(add=["fine", "cover", "rim"], field="pool", second=True),
}
BEST = "v4.9"
MODE = hourly.CHOICE
CLEARLY = 0.05  # a fire-weather station is on another day if its lows then follow its neighbours better by this much


# --- one day for all ------------------------------------------------------------------

def snow_to_midnight(sites, days, obs):
    """Snow stations use Pacific standard time everywhere. Move those in the Mountain zone by their own hourly readings.

    Readings are taken on the hour, so a day is the 24 readings from 01:00 to 24:00. Days without hourly readings are left out.
    """
    i = np.flatnonzero(sites.STATION.str.startswith("USS") & (hourly.behind_utc(sites.LATITUDE, sites.LONGITUDE) == 7))
    for what, best in (("high", np.nanmax), ("low", np.nanmin)):
        for year in np.unique(days.year):
            c = np.flatnonzero(days.year == year)
            h = xr.open_dataset(HOURLY / f"hours_{year}.nc")[what].reindex(station=sites.STATION.values[i]).values
            start = np.broadcast_to((days[c].dayofyear.values - 1) * 24, (len(i), len(c)))
            obs[what][np.ix_(i, c)] += hourly.windows(h, start + 8, best) - hourly.windows(h, start + 9, best)
    return i


def other_day(sites, days, low, kind):
    """Which stations of a network follow their hourly neighbours clearly better on a day that does not start at midnight.

    Returns stations x years: 1 yes, 0 no, -1 too few neighbours to tell.
    """
    xyz = sites[["x", "y", "z"]].values.astype(float)
    zone = hourly.behind_utc(sites.LATITUDE.values, sites.LONGITUDE.values)
    smooth = lambda a: a - pd.Series(a).rolling(15, center=True, min_periods=5).mean().values
    years = np.unique(days.year)
    out = np.full((len(sites), len(years)), -1)
    for n, year in enumerate(years):
        c = np.flatnonzero(days.year == year)
        h = xr.open_dataset(HOURLY / f"hours_{year}.nc").low
        at = pd.Index(sites.STATION).get_indexer(h.station.values)
        v, at = h.values[at >= 0], at[at >= 0]
        begin = np.broadcast_to((days[c].dayofyear.values - 1) * 24, (len(at), len(c)))
        day = np.stack([hourly.windows(v, begin + k, np.nanmin) for k in range(24)])
        for i in np.flatnonzero(sites.STATION.str[2] == kind):
            w = np.exp(-np.hypot(*(xyz[at, :2] - xyz[i, :2]).T) / 40 - np.abs(xyz[at, 2] - xyz[i, 2]) / 300) * (at != i)
            near = np.argsort(-w)[:6]
            own = smooth(low[i, c])
            if w[near].sum() < 0.3 or np.isfinite(own).sum() < 150:
                continue
            with np.errstate(all="ignore"):
                r = np.array([daily.match(own, smooth(np.nanmean(day[k][near], axis=0))) for k in range(24)])
            out[i, n] = np.nanmax(r) > r[zone[i]] + CLEARLY
    return out


def table(name):
    """Everything the models need for some years, saved once."""
    years = DAILY_DEV if name == "dev" else (dict(final=FINAL_TEST).get(name) or int(name),)
    r = xr.load_dataset(DAILY / "readings.nc") if name == "dev" else xr.load_dataset(HOURLY / f"readings_{years[0]}.nc")
    r = r.sel(time=np.isin(r.time.dt.year, years))
    st, days, high, low, _, read_at = daily.readings(r, years, hours=True)
    sites = pd.read_csv(DAILY / "table_stations.csv")  # the same stations as in the earlier studies
    i = pd.Index(st.STATION).get_indexer(sites.STATION)
    pick = lambda a: np.where(i[:, None] >= 0, a[i], np.nan)
    obs, read_at = dict(high=pick(high), low=pick(low)), np.where(i[:, None] >= 0, read_at[i], -1)
    coop = np.array(sites.STATION.str.startswith("USC"), bool)
    midnight = np.where(read_at == -1, ~coop[:, None], read_at == 24)

    for kind in ("W", "R"):  # airports show how often the test is wrong
        flag = other_day(sites, days, obs["low"], kind)
        print(f"{dict(W='airports', R='fire weather')[kind]}: tested {(flag >= 0).sum()} station-years, other day {(flag == 1).sum()}", flush=True)
    for n, year in enumerate(np.unique(days.year)):
        midnight[np.ix_(flag[:, n] == 1, days.year == year)] = False
    before = {k: v.copy() for k, v in obs.items()}
    moved = snow_to_midnight(sites, days, obs)
    for k in obs:
        e = obs[k][moved] - before[k][moved]
        print(f"snow stations moved: {len(moved)}, {k}s change by {np.sqrt(np.nanmean(e**2)):.2f} C, "
              f"left out {1 - np.isfinite(e).sum() / np.isfinite(before[k][moved]).sum():.1%} of their days", flush=True)
    gone = ~np.isfinite(obs["high"]) | ~np.isfinite(obs["low"])
    for v in obs.values():
        v[gone] = np.nan

    if name == "dev":  # the same days as in the earlier studies
        use = days.isin(daily.Table().days) & (days != f"{min(DAILY_DEV)}-01-01")
    else:
        use = np.ones(len(days), bool)
        use[[0, -1]] = False  # hours are missing there
        if name != "final":  # a year that NOAA's grid does not cover to its end
            use &= days.isin(xr.open_dataset(DAILY / f"narr_{years[0]}.nc").time.values[:-1])
    days, read_at, midnight, obs = days[use], read_at[:, use], midnight[:, use], {k: v[:, use] for k, v in obs.items()}
    lon, lat, z = (sites[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "ELEVATION"))
    fields, own = [], np.full((2, len(days), len(sites)), np.nan, "float32")
    for year in years:
        c = daily.local_days(year, days[days.year == year])
        for day in days[days.year == year]:
            f = daily.describe(c, day, lon, lat, z)
            fields.append(np.stack([f[k] for k in f], axis=1).astype("float32"))
        if name != "dev":  # NOAA's own highs and lows, from eight 3-hourly values
            three = xr.load_dataset(HOURLY / f"narr_3hourly_{year}.nc").t2m.values
            for n in np.flatnonzero(days.year == year):
                k = (days[n].dayofyear - 1) * 8 + 3
                if len(three[k:k + 8]) == 8:
                    a = c.at(three[k:k + 8].astype(float), lon, lat)
                    own[:, n] = a.max(axis=0), a.min(axis=0)
    where, hours, gap = hourly.day_gaps(sites, days, read_at)
    ROUNDS.mkdir(exist_ok=True)
    np.savez(ROUNDS / f"table_{name}.npz", days=days.values, noaa=np.stack(fields), names=np.array(list(f)), noaa_high=own[0], noaa_low=own[1],
             high=obs["high"].astype("float32"), low=obs["low"].astype("float32"), read_at=read_at.astype("int8"), midnight=midnight,
             where=np.array(sites.STATION.values[where], "U11"), hours=hours, gap_high=gap["high"], gap_low=gap["low"])
    print(f"{name}: {len(days)} days, {np.isfinite(obs['low'][:, :]).sum()} readings, {(np.isfinite(obs['low']) & midnight).sum()} with a midnight day", flush=True)


class Table(hourly.Table):
    """Development years, and a test year only when it is asked for. final: True for 2025, or the year."""

    def __init__(self, final=False):
        self.sites = s = pd.read_csv(DAILY / "table_stations.csv")
        parts = []
        for name in ("dev", *([] if not final else ["final" if final in (True, FINAL_TEST) else final])):
            with np.load(ROUNDS / f"table_{name}.npz") as f:
                parts.append({k: f[k] for k in f.files})
        assert all((p["names"] == parts[0]["names"]).all() for p in parts)
        join = lambda k, axis=1: np.concatenate([p[k] for p in parts], axis=axis)
        self.days, self.noaa, self.names = pd.DatetimeIndex(join("days", 0)), join("noaa", 0), [str(k) for k in parts[0]["names"]]
        self.obs, self.noaa_own = {k: join(k) for k in ("high", "low")}, {k: join("noaa_" + k, 0) for k in ("high", "low")}
        self.read_at, self.volunteer = join("read_at"), ~join("midnight")

        # Hourly stations and reading hours differ a little between the files.
        ids, self.hours = np.unique(join("where", 0)), np.unique(join("hours", 0))
        self.where = pd.Index(s.STATION).get_indexer(ids)
        self.gap = {k: np.full((len(self.hours), len(ids), len(self.days)), np.nan, "float32") for k in ("high", "low")}
        first = 0
        for p in parts:
            n = len(p["days"])
            at = np.ix_(np.searchsorted(self.hours, p["hours"]), np.searchsorted(ids, p["where"]), range(first, first + n))
            for k in self.gap:
                self.gap[k][at] = p["gap_" + k]
            first += n
        self.shape = ["z", *s.columns[s.columns.get_loc("z") + 1:]]
        self.season = self.days.month.values % 12 // 3
        km = np.hypot(s.x.values[:, None] - s.x.values[self.where], s.y.values[:, None] - s.y.values[self.where])
        self.near = np.exp(-km / hourly.NEAR_KM - np.abs(s.z.values[:, None] - s.z.values[self.where]) / hourly.NEAR_M)


# --- the work, in pieces ---------------------------------------------------------------

SIZES = {"dev": .25, "check": .25, "final": .25, "remote": 1.0, "final26": .25, "near": .05}
TEST_YEAR = {"final": FINAL_TEST, "remote": FINAL_TEST, "final26": SECOND_TEST}


def runs(run):
    return (run + "22", run + "23") if run in ("dev", "near") else (run,)


def groups(run):
    """Groups of stations to hide, one after the other. The check uses half of them, to save time."""
    return range(5 if run == "check" else 10)


def test_year(run):
    """The test year that this run opens, or False."""
    return TEST_YEAR.get(run, False)


def day_sets(t, run):
    """Days to learn from and days to score."""
    y = t.days.year.values
    first, second = (y == k for k in DAILY_DEV)
    last = y == FINAL_TEST
    return {"dev22": (first, second), "dev23": (second, first), "check": (first, second),
            "final": (first | second, last), "remote": (first | second, last & (t.days.dayofyear.values % 3 == 0)),
            "near22": (first, second), "near23": (second, first), "final26": (first | second, y == SECOND_TEST)}[run]


def steps(version):
    return ("field", "again") if VERSIONS[version].get("second") else ("field",)


def plan(run, version):
    """Pieces: ('field' or 'again', run, kind of field, group, high or low, place, season) and ('trees', run, version, group, high or low)."""
    return ([(step, r, kind_of(version, p), k, w, p, s) for step in steps(version)
             for r, k, w, p, s in itertools.product(runs(run), groups(run), ("high", "low"), daily.PLACES, range(4))]
            + [("trees", r, version, k, w) for r, k, w in itertools.product(runs(run), groups(run), ("high", "low"))])


def path(piece):
    return ROUNDS / "work" / ("_".join(map(str, piece)) + ".npz")


def size_of(run):
    """Size of the hidden blocks in degrees."""
    return SIZES.get(run) or SIZES[run[:-2]]


def teach_size(run):
    """Blocks that are hidden when the trees are taught. In the near test they are larger than the tested ones, as for the maps."""
    return SIZES["dev"] if run.startswith("near") else size_of(run)


def visible(t, run, k):
    return evaluate.groups(t.sites, size_of(run), seed=int(run == "check")) != k


class ValleySlope(learn.StationField):
    """Station field whose daily mean also changes from valley to summit, by an amount found anew each day."""

    @staticmethod
    def line(p):
        z, share = (p[:, 2] - 1500) / 1000, p[:, 3] - 0.5
        return np.column_stack([np.ones(len(p)), z, share, share * z])


def make_field(t, kind, place):
    """An untuned station field of this kind, and the stations as it wants them."""
    points, least = t.sites[daily.PLACES[place]].values.astype(float), dict(least_noise=daily.Field().least_noise)
    if kind == "base" or place == "plain":
        return daily.Field(), points
    if kind in ("pool", "daily"):
        top = np.load(basins.OUT)["top"]
        low = np.diag(top)
        return dict(pool=learn.PoolField, daily=learn.DailyPool)[kind](top, **least), np.c_[points, low, low, np.arange(len(low))]
    return dict(slope=ValleySlope, more=learn.FastField, near=learn.NearField)[kind](**least), points


def field(t, piece):
    _, run, kind, k, what, place, season = piece
    teach, ask = (np.flatnonzero(d & (t.season == season)) for d in day_sets(t, run))
    f, points = make_field(t, kind, place)
    return hourly.station_field(t, MODE, size_of(run), k, what, points, teach, ask, f, seed=int(run == "check"), teach_size=teach_size(run))


def again(t, piece):
    """What the field says at visible stations on the days to score, while they are hidden in turn. For the second pass."""
    _, run, kind, k, what, place, season = piece
    ask = np.flatnonzero(day_sets(t, run)[1] & (t.season == season))
    f, points = make_field(t, kind, place)
    f.theta = np.load(path(("field", *piece[1:])))["theta"]
    use = visible(t, run, k)
    return dict(ask=hourly.leave_blocks_out(t, MODE, what, points, ask, f, use, hourly.inner_groups(t, use, teach_size(run))))


def kind_of(version, place):
    """The plain field is the same for all kinds, so it is made only once."""
    return VERSIONS[version].get("field", "base") if place == "valley" else "base"


def fields_of(run, kind, k, what, place):
    parts = [np.load(path(("field", run, kind, k, what, place, s))) for s in range(4)]
    return {key: np.concatenate([p[key] for p in parts]) for key in ("teach", "ask")}


def land():
    """More about the shape of the land, at smaller and larger distances. Made once."""
    out = ROUNDS / "land.csv"
    if not out.exists():
        s, t = pd.read_csv(DAILY / "table_stations.csv"), Terrain()
        lon, lat, z = (s[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "z"))
        d = {f"share_higher_{km}km": t.share_higher(lon, lat, z, km) for km in (5, 10, 60)}
        for km in (5, 30, 60):
            d[f"above_floor_{km}km"] = z - t.pick(t.window(t.z, km, "min"), lon, lat)
        pd.DataFrame(d).round(3).to_csv(out, index=False)
    return pd.read_csv(out)


def fine_land():
    """Shape of the land within 2.5 km, from 30 m terrain (fine_land.py)."""
    return pd.read_csv(ROUNDS / "fine_land.csv").drop(columns=["STATION", "tile_z"])


def cover():
    """Share of trees, buildings, water and so on around the station (land_cover.py)."""
    return pd.read_csv(ROUNDS / "land_cover.csv").drop(columns="STATION")


def rim_at(t, lon, lat, z):
    """Height of the land around places in 16 directions, above the place itself: the lowest and the middle rim. t: Terrain."""
    km, turn = np.arange(0.5, 60.1, 0.5), np.radians(np.arange(0, 360, 22.5))
    reach = (5, 15, 30, 60)
    wall = np.empty((len(reach), len(turn), len(z)))
    for n, a in enumerate(turn):
        up = np.stack([t.pick(t.z, lon + d * np.sin(a) / (KM_PER_DEGREE * np.cos(np.radians(lat))), lat + d * np.cos(a) / KM_PER_DEGREE) for d in km]) - z
        wall[:, n] = [up[km <= r].max(axis=0) for r in reach]
    return {k: v for r, w in zip(reach, wall) for k, v in ((f"lowest_rim_{r}km", w.min(axis=0)), (f"middle_rim_{r}km", np.median(w, axis=0)))}


def rim():
    """How enclosed a place is. Cold air drains out over the lowest rim. Made once."""
    out = ROUNDS / "rim.csv"
    if not out.exists():
        s = pd.read_csv(DAILY / "table_stations.csv")
        pd.DataFrame(rim_at(Terrain(), *(s[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "z")))).round(1).to_csv(out, index=False)
    return pd.read_csv(out)


def usual_gap(t, shape, gap, teach, ask):
    """What the station field usually gets wrong at a place, by season, learned from the land alone. Every station counts once.

    Teaching stations get the answer of the trees that did not see them.
    """
    i, season = teach[:, 0].astype(int), t.season[teach[:, 1].astype(int)]
    mean = pd.Series(np.asarray(gap)).groupby([i, season]).mean().unstack()
    mean = mean.apply(lambda row: row.fillna(row.mean()), axis=1)
    forest = ExtraTreesRegressor(400, min_samples_leaf=3, max_features=0.3, bootstrap=True, oob_score=True, random_state=0)
    forest.fit(shape.iloc[mean.index].astype("float32"), mean.values)
    j = ask[:, 0].astype(int)
    places = np.unique(j)
    new = forest.predict(shape.iloc[places].astype("float32"))
    return dict(teach=forest.oob_prediction_[mean.index.get_indexer(i), season],
                ask=new[np.searchsorted(places, j), t.season[ask[:, 1].astype(int)]])


def tree_inputs(t, run, version, k, what, got):
    """Inputs of the trees. got: for the plain and the valley field, rows per station and day under each name."""
    v, other = VERSIONS[version], dict(high="low", low="high")[what]
    add = v.get("add", [])
    beside = fields_of(run, kind_of(version, "valley"), k, other, "valley") if "range" in add else None
    more = [dict(land=land, fine=fine_land, cover=cover, rim=rim)[k]() for k in add if k != "range"]
    shape = pd.concat([t.sites[t.shape], *more], axis=1)
    use, x = [*hourly.columns(t), *(c for m in more for c in m), *(["range"] if "range" in add else [])], {}
    for key in got["plain"]:
        a, b = got["plain"][key], got["valley"][key]
        assert (a[:, :2] == b[:, :2]).all()
        i, d = a[:, 0].astype(int), a[:, 1].astype(int)
        q = pd.concat([shape.iloc[i].reset_index(drop=True).astype("float32"), pd.DataFrame(t.noaa[d, i], columns=t.names)], axis=1)
        x[key] = daily.Recipe.finish(q, dict(plain=a[:, -1], valley=b[:, -1]))
        if "range" in add:  # daily range of the station field: large on clear, calm days, when cold air collects in valleys
            o = pd.Series(beside[key][:, -1], pd.MultiIndex.from_arrays(beside[key][:, :2].T)).reindex(pd.MultiIndex.from_arrays(a[:, :2].T)).values
            x[key]["range"] = np.abs(b[:, -1] - o)
    return x, use, shape


def fit_trees(t, piece):
    """Trees that learn what the station field gets wrong."""
    _, run, version, k, what = piece
    v = VERSIONS[version]
    got = {p: fields_of(run, kind_of(version, p), k, what, p) for p in daily.PLACES}
    x, use, shape = tree_inputs(t, run, version, k, what, got)
    gap = got["valley"]["teach"][:, 2] - x["teach"].valley
    if v.get("usual"):
        for key, u in usual_gap(t, shape, gap, got["valley"]["teach"], got["valley"]["ask"]).items():
            x[key]["usual"] = u
        use.append("usual")
    weight = None
    if "volunteers" in v:
        i, d = got["valley"]["teach"][:, :2].astype(int).T
        weight = np.where(t.volunteer[i, d], v["volunteers"], 1.0)
    add_ = np.mean([learn.trees(**v.get("trees", {}), random_state=n).fit(x["teach"][use], gap, weight).predict(x["ask"][use]) for n in range(v.get("seeds", 1))], axis=0)
    a, out = got["valley"]["ask"], x["ask"].valley + add_
    if v.get("second"):
        out = add_ + second_pass(t, run, version, k, what, got, x["teach"][use], gap)
    return dict(ask=np.c_[a[:, :2], x["ask"].plain, x["ask"].valley, out])


def second_pass(t, run, version, k, what, got, x, gap):
    """The station field of readings minus the part of the trees, at hidden stations.

    The first field already follows a station nearby, and the trees do not know that. So both would correct the same thing twice.
    Each visible station gets its tree part from trees that have not seen it.
    """
    kind = kind_of(version, "valley")
    seen = {p: dict(again=np.concatenate([np.load(path(("again", run, kind_of(version, p), k, what, p, s)))["ask"] for s in range(4)])) for p in daily.PLACES}
    xa, use, _ = tree_inputs(t, run, version, k, what, seen)
    teach, asked, hidden = got["valley"]["teach"], seen["valley"]["again"], got["valley"]["ask"]
    inner = hourly.inner_groups(t, visible(t, run, k), teach_size(run))
    rest = {key: np.full((len(t.days), len(t.sites)), np.nan) for key in ("teach", "ask")}
    for g in range(5):
        model = learn.trees(**VERSIONS[version].get("trees", {})).fit(x[inner[teach[:, 0].astype(int)] != g], gap[inner[teach[:, 0].astype(int)] != g])
        for key, rows, inputs in (("teach", teach, x), ("ask", asked, xa["again"][use])):
            m = inner[rows[:, 0].astype(int)] == g
            rest[key][rows[m, 1].astype(int), rows[m, 0].astype(int)] = rows[m, 2] - model.predict(inputs[m])
    rough, out = hourly.rough_stations(t, MODE), np.full(len(hidden), np.nan)
    for season in range(4):
        days = [np.flatnonzero(d & (t.season == season)) for d in day_sets(t, run)]
        f, points = make_field(t, kind, "valley")
        o = rest["teach"][days[0]]
        hourly.tune(f, points, o, rough, np.flatnonzero(np.isfinite(o).all(axis=0)))
        cov, line = hourly.covariance(f, points, rough), f.line(points)
        for d in days[1]:
            m, y = hidden[:, 1] == d, rest["ask"][d]
            i = np.flatnonzero(np.isfinite(y))
            out[m] = hourly.krige(cov(i, y[i]), line, i, hidden[m, 0].astype(int), y[i])
    assert np.isfinite(out).all()
    return out


def needs(piece):
    """Pieces that must be there first."""
    if piece[0] == "field":
        return []
    if piece[0] == "again":
        return [("field", *piece[1:])]
    _, run, version, k, what = piece
    whats = ("high", "low") if "range" in VERSIONS[version].get("add", []) else (what,)
    return [(step, run, kind_of(version, p), k, w, p, s) for step in steps(version) for w in whats for p in daily.PLACES for s in range(4)]


def work(run, version, seconds, workers=min(4, os.cpu_count())):
    """Do pieces until the time is up."""
    begin, end = time.time(), time.time() + seconds
    (ROUNDS / "work").mkdir(exist_ok=True)
    global T
    T = Table(final=test_year(run))
    for kind in ("field", "again", "trees"):
        todo = [p for p in plan(run, version) if p[0] == kind and not path(p).exists() and all(path(q).exists() for q in needs(p))]
        if todo and time.time() < end:
            with get_context("fork").Pool(min(workers, len(todo))) as pool:
                for _ in pool.imap_unordered(piece_of_work, [(p, end) for p in todo], chunksize=1):
                    pass
    left = sum(not path(p).exists() for p in plan(run, version))
    print(f"{run} {version}: {len(plan(run, version)) - left} of {len(plan(run, version))} pieces done, {time.time() - begin:.0f} s", flush=True)


SLOWEST = 0


def piece_of_work(job):
    """Skip the piece if it would not be finished in time."""
    global SLOWEST
    piece, end = job
    begin = time.time()
    if begin + SLOWEST * 1.15 > end:
        return
    out = dict(field=field, again=again, trees=fit_trees)[piece[0]](T, piece)
    keep = path(piece).with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(keep, **out)
    keep.rename(path(piece))
    SLOWEST = max(SLOWEST, time.time() - begin)


# --- scoring -----------------------------------------------------------------------------

def collect(t, run, versions):
    """One row per hidden station and day, with every prediction for the high, the low and their mean."""
    table_ = None
    for version in versions:
        both = []
        for what in ("high", "low"):
            a = np.concatenate([np.load(path(("trees", r, version, k, what)))["ask"] for r in runs(run) for k in groups(run)])
            keep = {f"{n}_{what}": a[:, 2 + j] for j, n in enumerate(("plain", "valley", version)) if n == version or version == versions[0]}
            both.append(pd.DataFrame(keep, index=pd.MultiIndex.from_arrays([a[:, 0].astype(int), a[:, 1].astype(int)], names=["site", "day"])))
        one = both[0].join(both[1], validate="1:1")
        table_ = one if table_ is None else table_.join(one, validate="1:1")
    p = table_.reset_index()
    s, d = p.site.values, p.day.values
    for what in ("high", "low"):
        p["obs_" + what] = t.obs[what][s, d]
        if test_year(run):
            p["noaa_" + what] = t.noaa_own[what][d, s]
    for m in {c.rsplit("_", 1)[0] for c in p if c.endswith("_high")}:
        p[m + "_mean"] = (p[m + "_high"] + p[m + "_low"]) / 2
    return p[~t.volunteer[s, d]].reset_index(drop=True)


def score(run, versions):
    """Error of each version at hidden stations with a midnight day, and its change against the first version."""
    t = Table(final=test_year(run))
    p = collect(t, run, versions)
    if test_year(run):
        p.astype({k: "float32" for k in p if p[k].dtype == float}).to_parquet(ROUNDS / f"predictions_{run}.parquet", index=False)
    place = t.sites[["LATITUDE", "LONGITUDE"]].iloc[p.site].reset_index(drop=True)
    valley = t.sites.share_higher_30km.values[p.site]
    valley, basin = valley >= np.quantile(valley, .75), daily.basin_winter(t, p)
    rows = []
    for m in [*(["noaa"] if test_year(run) else []), "plain", "valley", *versions]:
        r = dict(run=run, model=m, stations=p.site.nunique(), n=len(p))
        e = {w: (p[f"{m}_{w}"] - p["obs_" + w]).values.astype(float) for w in ("mean", "high", "low")}
        first = {w: (p[f"{versions[0]}_{w}"] - p["obs_" + w]).values.astype(float) for w in e}
        rms = lambda v: np.sqrt(np.mean(v**2))
        both = lambda a: np.sqrt((a["high"]**2 + a["low"]**2) / 2)  # high and low together
        q = place.assign(obs=0.0, m=both(e), b=both(first))
        r |= dict(both=rms(q.m)) | {w: rms(v) for w, v in e.items()} | dict(bias=e["mean"].mean(), within_2=(np.abs(e["mean"]) <= 2).mean(),
                                                                          valley_low=rms(e["low"][valley]), basin_mean=rms(e["mean"][basin]), basin_n=int(basin.sum()))
        for w in e:  # 95% intervals
            r[w + "_from"], r[w + "_to"] = evaluate.bootstrap(place.assign(obs=0.0, m=e[w]), "m")
        low, high = evaluate.bootstrap(q, "m", "b")
        rows.append(r | dict(change=r["both"] - rms(q.b), change_low=low, change_high=high))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / f"rounds_{run}.csv", index=False)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2])
    elif sys.argv[1] == "work":
        work(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1e9)
    else:
        print(score(sys.argv[2], sys.argv[3:]).to_string(index=False))
