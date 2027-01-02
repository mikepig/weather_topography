"""The daily model with the same day for every station: midnight to midnight, local standard time.

Airport, snow and fire-weather stations already report that day. Volunteers read at 7 am, 5 pm and so on.
Their highs and lows are moved to the midnight day with hourly readings of visible stations nearby.

python hourly.py table               line everything up (once)
python hourly.py work <run> [sec]    run: dev, test or remote. Works for sec seconds, then stops.
                                     Start it again to go on
python hourly.py score <run>         write results/hourly_scores_<run>.csv
python hourly.py details <run>       by network, in the Uinta Basin, and between neighbours: hourly_details_<run>.csv

Pieces of the work are kept in data/hourly/work.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker: results repeat exactly

import itertools
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

import daily
import evaluate
import learn
import models
from config import DAILY, DAILY_DEV, HOURLY, HOURLY_TEST, HOURLY_YEARS, RESULTS

MODES = ("as_reported", "no_volunteers", "corrected", "corrected_noise")
CHOICE = "corrected_noise"  # chosen on 2022-2023
NEAR_KM, NEAR_M = 60, 300  # how fast an hourly station counts less with distance and with height difference
MOST_GAP = 2  # hours that may be missing from a day


# --- the day ------------------------------------------------------------------------

def behind_utc(lat, lon):
    """Hours behind UTC, standard time: 8 in the Pacific zone, 7 in the Mountain zone."""
    border = np.select([lat < 35.5, lat < 42, lat < 45.5], [-114.6, -114.04, -117.0], -116.05)
    return np.where(lon < border, 8, 7)


def windows(a, first, best):
    """Highest (or lowest) hourly reading of 24 hours beginning at hour numbers first (stations x days)."""
    pad = np.concatenate([np.full((len(a), 48), np.nan), a, np.full((len(a), 48), np.nan)], axis=1)
    part = np.lib.stride_tricks.sliding_window_view(pad, 24, axis=1)
    out = np.empty(first.shape, "float32")
    for i in range(len(a)):
        p = part[i, first[i] + 48]
        with np.errstate(all="ignore"):
            out[i] = np.where(np.isfinite(p).sum(axis=1) >= 24 - MOST_GAP, best(np.where(np.isfinite(p), p, np.nan), axis=1), np.nan)
    return out


def day_gaps(sites, days, read_at):
    """At hourly stations: midnight day minus the day of someone who reads at hour h.

    Gives the numbers of the hourly stations, the hours h, and gaps for highs and lows (hours x stations x days).
    """
    hours = np.unique(read_at[(read_at >= 0) & (read_at < 24)])
    gap = {k: [] for k in ("high", "low")}
    where = None
    for year in np.unique(days.year):
        h = xr.load_dataset(HOURLY / f"hours_{year}.nc")
        i = pd.Index(sites.STATION).get_indexer(h.station.values)
        h, i = h.isel(station=i >= 0), i[i >= 0]
        full = {k: np.full((len(sites), h.sizes["hour"]), np.nan, "float32") for k in gap}
        for k in gap:
            full[k][i] = h[k].values
        midnight = (days[days.year == year].dayofyear.values - 1) * 24 + behind_utc(sites.LATITUDE.values, sites.LONGITUDE.values)[:, None]
        for k, best in (("high", np.nanmax), ("low", np.nanmin)):
            true = windows(full[k], midnight, best)
            # Read at h on day d: the 24 hours before. Highs read before 11 belong to the day before,
            # so the high kept for day d was read on day d + 1.
            gap[k].append(np.stack([true - windows(full[k], midnight + (h0 if k == "high" and 4 <= h0 < 11 else h0 - 24), best) for h0 in hours]))
    gap = {k: np.concatenate(v, axis=2) for k, v in gap.items()}
    where = np.flatnonzero(np.isfinite(gap["low"]).any(axis=(0, 2)))
    return where, hours, {k: v[:, where] for k, v in gap.items()}


def table():
    """Everything the models need, saved once."""
    r = xr.concat([xr.load_dataset(HOURLY / f"readings_{HOURLY_TEST}.nc"),
                   xr.load_dataset(DAILY / "readings.nc").sel(time=np.isin(xr.open_dataset(DAILY / "readings.nc").time.dt.year, DAILY_DEV))], "time")
    st, days, high, low, snow, read_at = daily.readings(r, HOURLY_YEARS, hours=True)
    sites = pd.read_csv(DAILY / "table_stations.csv")
    i = pd.Index(st.STATION).get_indexer(sites.STATION)  # the same stations as in the daily study
    pick = lambda a: np.where(i[:, None] >= 0, a[i], np.nan)
    high, low, read_at = pick(high), pick(low), np.where(i[:, None] >= 0, read_at[i], -1)

    # The same development days as in the daily study, and every second day of the test year. First and last days lack hours.
    known = daily.Table().days
    test = days[days.year == HOURLY_TEST][1:-1:2]
    use = days.isin(test) | days.isin(known[np.isin(known.year, DAILY_DEV)])
    use &= ~((days.dayofyear == 1) & (days.year == min(DAILY_DEV)))
    days, high, low, read_at = days[use], high[:, use], low[:, use], read_at[:, use]

    lon, lat, z = (sites[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "ELEVATION"))
    out = []
    for year in HOURLY_YEARS:
        c = daily.local_days(year, days[days.year == year])
        for day in days[days.year == year]:
            f = daily.describe(c, day, lon, lat, z)
            out.append(np.stack([f[k] for k in f], axis=1).astype("float32"))
        print("  table", year, len(out), flush=True)

    # NOAA's own highs and lows: eight 3-hourly values, 09 UTC to 06 UTC, inside the local day of both time zones.
    three = xr.load_dataset(HOURLY / f"narr_3hourly_{HOURLY_TEST}.nc").t2m.values
    own = np.full((2, len(days), len(sites)), np.nan, "float32")
    for n in np.flatnonzero(days.year == HOURLY_TEST):
        k = (days[n].dayofyear - 1) * 8 + 3
        a = c.at(three[k:k + 8].astype(float), lon, lat) if len(three[k:k + 8]) == 8 else np.full((8, len(lon)), np.nan)
        own[:, n] = a.max(axis=0), a.min(axis=0)
    where, hours, gap = day_gaps(sites, days, read_at)
    np.savez(HOURLY / "table.npz", days=days.values, noaa=np.stack(out), names=np.array(list(f)), noaa_high=own[0], noaa_low=own[1],
             high=high.astype("float32"), low=low.astype("float32"), read_at=read_at.astype("int8"),
             where=where, hours=hours, gap_high=gap["high"], gap_low=gap["low"])


class Table:
    def __init__(self):
        self.sites = s = pd.read_csv(DAILY / "table_stations.csv")
        with np.load(HOURLY / "table.npz") as f:
            g = {k: f[k] for k in f.files}
        self.days, self.noaa, self.names = pd.DatetimeIndex(g["days"]), g["noaa"], [str(k) for k in g["names"]]
        self.obs, self.gap = {k: g[k] for k in ("high", "low")}, {k: g["gap_" + k] for k in ("high", "low")}
        self.noaa_own = {k: g["noaa_" + k] for k in ("high", "low")}
        self.read_at, self.where, self.hours = g["read_at"], g["where"], g["hours"]
        self.shape = ["z", *s.columns[s.columns.get_loc("z") + 1:]]
        self.season = self.days.month.values % 12 // 3
        coop = s.STATION.str.startswith("USC").values[:, None]
        self.volunteer = np.where(self.read_at == -1, coop, self.read_at != 24)  # anyone without a midnight day
        km = np.hypot(s.x.values[:, None] - s.x.values[self.where], s.y.values[:, None] - s.y.values[self.where])
        self.near = np.exp(-km / NEAR_KM - np.abs(s.z.values[:, None] - s.z.values[self.where]) / NEAR_M)

    def readings(self, mode, what, d, visible):
        """Readings of day d as this mode uses them. visible: stations whose hourly readings may help."""
        out, v = self.obs[what][:, d].astype(float), self.volunteer[:, d]
        if mode == "as_reported":
            return out
        if mode == "no_volunteers":
            return np.where(v, np.nan, out)
        ok = visible[self.where]
        for n, h in enumerate(self.hours):
            i = np.flatnonzero(self.read_at[:, d] == h)
            g = self.gap[what][n, :, d]
            k = ok & np.isfinite(g)
            w = self.near[np.ix_(i, k)]
            with np.errstate(invalid="ignore"):
                out[i] += w @ g[k] / w.sum(axis=1)
        return np.where(v & (self.read_at[:, d] == -1), np.nan, out)  # reading hour not known: cannot be moved


# --- the work, in pieces ---------------------------------------------------------------

def plan(run):
    """All pieces of a run: (run, mode, size, group, high or low, place, season). Place None: fit the trees."""
    sizes = {"dev": .25, "test": .25, "remote": 1.0}
    modes = MODES if run == "dev" else ("as_reported", CHOICE)
    parts = [("dev22", "dev23") if run == "dev" else (run,), modes, [sizes[run]], range(10), ("high", "low")]
    fields = list(itertools.product(*parts, ["valley"] if run == "dev" else list(daily.PLACES), range(4)))
    return fields + ([] if run == "dev" else [(*p, None, None) for p in itertools.product(*parts)])


def path(piece):
    return HOURLY / "work" / ("_".join(map(str, piece)) + ".npz")


def day_sets(t, run):
    """Days to learn from and days to score."""
    y = t.days.year.values
    dev = np.isin(y, DAILY_DEV)
    return {"dev22": (y == DAILY_DEV[0], y == DAILY_DEV[1]), "dev23": (y == DAILY_DEV[1], y == DAILY_DEV[0])}.get(run, (dev, y == HOURLY_TEST))


def field(t, piece):
    """Station field of one season: tuned on the teaching days, used on the days to score."""
    run, mode, size, k, what, place, season = piece
    teach, ask = (np.flatnonzero(d & (t.season == season)) for d in day_sets(t, run))
    return station_field(t, mode, size, k, what, t.sites[daily.PLACES[place]].values, teach, ask, daily.Field(), not run.startswith("dev"))


def covariance(f, points, rough):
    """Function that gives the covariance of one day between all stations and the stations i, which read y. f: tuned field."""
    cov = f.noisy_cov(f.theta, points, rough)
    if not hasattr(f, "strength"):
        return lambda i, y: cov[:, i]
    pool, line = f.pool_part(points), f.line(points)  # a field that changes from day to day

    def of_day(i, y):
        own = np.ix_(i, i)
        return cov[:, i] + (f.strength(cov[own], pool[own], line[i], y)**2 - 1) * pool[:, i]
    return of_day


def krige(k, line, i, j, y):
    """Values at stations j from the readings y of stations i. k: covariance between all stations and i."""
    c = cho_factor(k[i], lower=True, check_finite=False)
    w = cho_solve(c, line[i], check_finite=False)
    beta = np.linalg.solve(line[i].T @ w, w.T @ y)
    return line[j] @ beta + k[j] @ cho_solve(c, y - line[i] @ beta, check_finite=False)


def rough_stations(t, mode):
    """Stations that get extra noise: those without a midnight day."""
    return t.volunteer.any(axis=1).astype(float) if mode == "corrected_noise" else None


def leave_blocks_out(t, mode, what, points, days, f, use, inner):
    """What the tuned field says at visible stations while they are hidden in turn. Rows: station, day, reading, field."""
    cov, line, rows = covariance(f, points, rough_stations(t, mode)), f.line(points), []
    for d in days:
        o = t.readings(mode, what, d, use)
        i = np.flatnonzero(use & np.isfinite(o))
        y = np.stack([t.readings(mode, what, d, use & (inner != g)) for g in range(5)], axis=1)[i]
        y[np.isnan(y)] = np.broadcast_to(o[i][:, None], y.shape)[np.isnan(y)]
        rows.append(np.c_[i, np.full(len(i), d), o[i], learn.leave_out(cov(i, o[i])[i], line[i], y, inner[i])])
    return np.concatenate(rows)


def inner_groups(t, use, size):
    """Five groups of visible stations, to be hidden in turn when the trees are taught."""
    inner = np.full(len(use), -1)
    inner[use] = evaluate.groups(t.sites[use], size, k=5, seed=1)
    return inner


def tune(f, points, readings, rough, full):
    """Tune f on some of the stations that have a reading on all days (readings: days x stations)."""
    pick = np.sort(np.random.default_rng(0).permutation(full)[:f.MOST])
    return f.tune(points[pick], readings[:, pick], None if rough is None else rough[pick])


def station_field(t, mode, size, k, what, points, teach, ask, f, for_trees=True, seed=0, teach_size=None):
    """Tune field f without the stations of group k, then predict that group on the days to score.

    size: blocks of stations that are hidden together, in degrees. teach_size: the same for teaching the trees, if it differs.
    for_trees: also give what the field says at visible stations while they are hidden in turn, to teach the trees.
    """
    use, rough = evaluate.groups(t.sites, size, seed=seed) != k, rough_stations(t, mode)
    o = np.stack([t.readings(mode, what, d, use) for d in teach])
    tune(f, points, o, rough, np.flatnonzero(use & np.isfinite(o).all(axis=0)))
    out = dict(theta=f.theta)
    if for_trees:
        out["teach"] = leave_blocks_out(t, mode, what, points, teach, f, use, inner_groups(t, use, teach_size or size))

    cov, line, rows = covariance(f, points, rough), f.line(points), []
    for d in ask:
        y = t.readings(mode, what, d, use)
        i, j = np.flatnonzero(use & np.isfinite(y)), np.flatnonzero(~use & np.isfinite(t.obs[what][:, d]))
        rows.append(np.c_[j, np.full(len(j), d), krige(cov(i, y[i]), line, i, j, y[i])])
    return out | dict(ask=np.concatenate(rows))


def fit_trees(t, piece):
    """Trees that learn what the station field gets wrong, as in the daily model."""
    got = {}
    for place in daily.PLACES:
        parts = [np.load(path((*piece[:5], place, s))) for s in range(4)]
        got[place] = {k: np.concatenate([p[k] for p in parts]) for k in ("teach", "ask")}
    x = {}
    for k in ("teach", "ask"):
        a, b = got["plain"][k], got["valley"][k]
        assert (a[:, :2] == b[:, :2]).all()
        i, d = a[:, 0].astype(int), a[:, 1].astype(int)
        q = pd.concat([t.sites[t.shape].iloc[i].reset_index(drop=True).astype("float32"), pd.DataFrame(t.noaa[d, i], columns=t.names)], axis=1)
        x[k] = daily.Recipe.finish(q, dict(plain=a[:, -1], valley=b[:, -1]))
    use = columns(t)
    model = learn.trees().fit(x["teach"][use], got["valley"]["teach"][:, 2] - x["teach"].valley)
    a = got["valley"]["ask"]
    return dict(ask=np.c_[a[:, :2], x["ask"].plain, x["ask"].valley, x["ask"].valley + model.predict(x["ask"][use])])


def columns(t):
    return [*t.shape, "season_sin", "season_cos", *evaluate.NOAA, "noaa_minus_field", "plain_minus_field"]


def ready(piece):
    return piece[5] is not None or all(path((*piece[:5], p, s)).exists() for p in daily.PLACES for s in range(4))


def work(run, seconds, workers=4):
    """Do pieces until the time is up."""
    begin = time.time()
    (HOURLY / "work").mkdir(exist_ok=True)
    left = [p for p in plan(run) if not path(p).exists()]
    todo = [p for p in left if ready(p)]
    global T
    T = Table()
    if todo:
        with get_context("fork").Pool(min(workers, len(todo))) as pool:
            for _ in pool.imap_unordered(piece_of_work, [(p, begin + seconds) for p in todo], chunksize=1):
                pass
    left = sum(not path(p).exists() for p in plan(run))
    print(f"{run}: {len(plan(run)) - left} of {len(plan(run))} pieces done, {time.time() - begin:.0f} s", flush=True)


SLOWEST = 0


def piece_of_work(job):
    """Skip the piece if it would not be finished in time."""
    global SLOWEST
    piece, end = job
    begin = time.time()
    if begin + SLOWEST * 1.15 > end:
        return
    out = (fit_trees if piece[5] is None else field)(T, piece)
    keep = path(piece).with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(keep, **out)
    keep.rename(path(piece))
    SLOWEST = max(SLOWEST, time.time() - begin)


# --- scoring -----------------------------------------------------------------------------

def collect(t, run):
    """One row per hidden station and day, with every prediction for the high, the low and their mean."""
    names = {None: ("plain", "valley", "model"), "valley": ("valley",)}
    runs, modes = (("dev22", "dev23"), MODES) if run == "dev" else ((run,), ("as_reported", CHOICE))
    last, all_ = ("valley", None)[run != "dev"], []
    for mode in modes:
        both = []
        for what in ("high", "low"):
            parts = [np.load(path(p))["ask"] for p in plan(run) if p[1] == mode and p[4] == what and p[5] == last]
            a = np.concatenate(parts)
            both.append(pd.DataFrame(a[:, 2:], columns=[f"{mode}.{n}_{what}" for n in names[last]],
                                     index=pd.MultiIndex.from_arrays([a[:, 0].astype(int), a[:, 1].astype(int)], names=["site", "day"])))
        all_.append(both[0].join(both[1], validate="1:1"))
    p = all_[0].join(all_[1:], validate="1:1").reset_index()
    s, d = p.site.values, p.day.values
    for what in ("high", "low"):
        p["obs_" + what] = t.obs[what][s, d]
        if run != "dev":
            p[f"noaa.grid_{what}"] = t.noaa_own[what][d, s]
    for m in {c.rsplit("_", 1)[0] for c in p if c.endswith("_high")}:
        p[m + "_mean"] = (p[m + "_high"] + p[m + "_low"]) / 2
    p["volunteer"] = t.volunteer[s, d]
    return p


def score(run):
    t = Table()
    p = collect(t, run)
    p.astype({k: "float32" for k in p if p[k].dtype == float}).to_parquet(HOURLY / f"predictions_{run}.parquet", index=False)
    rows, floor = [], daily.basin_winter(t, p)
    true = ~p.volunteer.values
    place = t.sites[["LATITUDE", "LONGITUDE"]].iloc[p.site].reset_index(drop=True)
    for what in ("mean", "high", "low"):
        for m in sorted(c[:-len(what) - 1] for c in p if c.endswith("_" + what) and not c.startswith("obs")):
            q = place.assign(obs=p["obs_" + what].astype(float), m=p[f"{m}_{what}"].astype(float))[true]
            e = q.m - q.obs
            low, high = evaluate.bootstrap(q, "m")
            b = floor[true]
            rows.append(dict(run=run, what=what, model=m, stations=p.site[true].nunique(), n=len(q), bias=e.mean(), mae=e.abs().mean(),
                             rmse=np.sqrt((e**2).mean()), rmse_low=low, rmse_high=high, within_2=(e.abs() <= 2).mean(),
                             basin_n=int(b.sum()), basin_rmse=np.sqrt((e[b]**2).mean()) if b.any() else np.nan))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / f"hourly_scores_{run}.csv", index=False)
    return out


def details(run):
    """Error by network and in the Uinta Basin, and how much neighbouring stations differ."""
    t, whats = Table(), ("mean", "high", "low")
    ways = ["noaa.grid", "as_reported.model", f"{CHOICE}.model"]
    p = pd.read_parquet(HOURLY / f"predictions_{run}.parquet",
                        columns=["site", "day", "volunteer", *(f"{m}_{w}" for m in ["obs", *ways] for w in whats)])
    s, vol, rows = t.sites, p.volunteer.values, []
    kind = s.STATION.str[2].map({"C": "volunteers", "R": "fire weather", "S": "snow", "W": "airports"}).values[p.site]
    winter = daily.basin_winter(t, p)
    groups = {f"{k}, midnight day": (kind == k) & ~vol for k in np.unique(kind)}
    groups |= {"volunteers, other day (own reading as truth)": (kind == "volunteers") & vol,
               "basin floor in winter, midnight day": winter & ~vol, "basin floor in winter, other day (own reading as truth)": winter & vol}
    share = s.share_higher_30km.values[p.site]  # share of the land within 30 km that is higher
    quarter = np.searchsorted(np.quantile(share[~vol], [.25, .5, .75]), share)
    groups |= {f"quarter {k + 1} from summit to valley, midnight day": (quarter == k) & ~vol for k in range(4)}
    for name, m in groups.items():
        for w in whats:
            e = p.loc[m, [f"{k}_{w}" for k in ways]].sub(p.loc[m, f"obs_{w}"], axis=0)
            rows.append(dict(group=name, what=w, stations=p.site[m].nunique(), n=int(m.sum()), **dict(zip(ways, np.sqrt((e**2).mean())))))

    # Neighbours: under 3 km and 50 m of height apart.
    pair = cKDTree(s[["x", "y"]].values).query_pairs(3, output_type="ndarray")
    a, b = pair[np.abs(s.z.values[pair[:, 0]] - s.z.values[pair[:, 1]]) <= 50].T

    def full(v):
        g = np.full((len(s), len(t.days)), np.nan, "float32")
        g[p.site, p.day] = v
        return g

    other = full(vol)
    for name, count in (("pairs of neighbours, both with a midnight day", 0), ("pairs of neighbours, one with another day", 1)):
        for w in whats:
            obs = full(p[f"obs_{w}"])
            d = np.where(other[a] + other[b] == count, obs[a] - obs[b], np.nan)
            rows.append(dict(group=name, what=w, stations=int(np.isfinite(d).any(axis=1).sum()), n=int(np.isfinite(d).sum()), difference=np.sqrt(np.nanmean(d**2))))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / f"hourly_details_{run}.csv", index=False)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    elif sys.argv[1] == "work":
        work(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
    else:
        print(dict(score=score, details=details)[sys.argv[1]](sys.argv[2]).to_string(index=False))
