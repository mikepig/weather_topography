"""1-mile maps of the western US with the best version of rounds.py, for two days of 2025, next to PRISM.

The days follow a fixed rule: the strongest cold pool in the Uinta Basin (December to February), and the hottest day of the West.
A map cell is the average of the model at 16 places in it. The land at these places comes from map_land.py.

python round_maps.py days              pick the days and get PRISM for them
python round_maps.py fit [seconds]     learn from all stations of 2022-2023. Start it again to go on
python round_maps.py map [seconds]     the maps, in pieces. Start it again to go on
python round_maps.py score             join the pieces and compare with PRISM
python round_maps.py basin             the cold pool: every reading on the floor of the Uinta Basin, next to the maps
python round_maps.py hidden            read the map at hidden stations, every third day of 2025
python round_maps.py spots             would fewer places per map cell be enough?
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # one thread per worker
    os.environ.setdefault(k, "1")

import itertools
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr
from scipy.linalg import cho_factor, cho_solve

import basins
import daily
import evaluate
import hourly
import learn
import map_land
import maps
import rounds
from config import DAILY, DAILY_DEV, FINAL_TEST, RESULTS, ROUNDS
from terrain import Terrain

BEST = rounds.BEST
assert set(rounds.VERSIONS[BEST]) <= {"add", "field", "second"} and rounds.VERSIONS[BEST]["add"] == ["fine", "cover", "rim"]  # what the model below can do
KIND = rounds.kind_of(BEST, "valley")
WHAT = ("high", "low")
NAMES = ["noaa_mean", *(f"{m}_{w}" for m in ("valley", BEST) for w in WHAT)]
WORKERS = int(os.environ.get("WORKERS", min(4, os.cpu_count())))  # fewer if memory is short


# --- the model, as in rounds.py ---------------------------------------------------------

def fields(what, run, k):
    """Files with the settings of the station field and what it says at hidden stations. Group k is not seen. k = all: none is hidden."""
    return {(p, s): rounds.path(("field", run, rounds.kind_of(BEST, p), k, what, p, s)) for p in daily.PLACES for s in range(4)}


def fit_field(job):
    """One station field, learned from all stations."""
    (what, place, season), path, end = job
    if path.exists() or time.time() > end:
        return
    teach = np.flatnonzero(np.isin(T.days.year, DAILY_DEV) & (T.season == season))
    f, points = rounds.make_field(T, rounds.kind_of(BEST, place), place)
    out = hourly.station_field(T, rounds.MODE, rounds.SIZES["final"], -1, what, points, teach, teach[:1], f)
    keep = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(keep, **out)
    keep.rename(path)


def solve(f, points, y, rough):
    """Fit a tuned station field to the readings y of one day."""
    f.points, line, cov = points, f.line(points), f.noisy_cov(f.theta, points, rough)
    if hasattr(f, "strength"):  # a field that changes from day to day
        f.theta = f.theta.copy()
        f.theta[f.NAMES.index("pool_sd")] += np.log(f.strength(cov, f.pool_part(points), line, y))
        cov = f.noisy_cov(f.theta, points, rough)
    c = cho_factor(cov, lower=True, check_finite=False)
    w = cho_solve(c, line, check_finite=False)
    f.beta = np.linalg.solve(line.T @ w, w.T @ y)
    f.weight = cho_solve(c, y - line @ f.beta, check_finite=False)
    return f


class Model:
    """The best version for the daily high or low, learned on 2022-2023 from the stations that are not in group k."""

    def __init__(self, t, what, run="maps", k="all"):
        self.t, self.what, self.second = t, what, rounds.VERSIONS[BEST].get("second", False)
        self.use = np.ones(len(t.sites), bool) if k == "all" else rounds.visible(t, run, k)
        self.rough = hourly.rough_stations(t, rounds.MODE)
        parts = {key: np.load(path) for key, path in fields(what, run, k).items()}
        self.theta = {key: f["theta"] for key, f in parts.items()}
        plain, valley = (np.concatenate([parts[p, s]["teach"] for s in range(4)]) for p in daily.PLACES)
        assert (plain[:, :2] == valley[:, :2]).all()
        i, d = plain[:, :2].astype(int).T
        x, gap = self.inputs(station_shape(t).iloc[i], t.noaa[d, i], plain[:, 3], valley[:, 3]), valley[:, 2] - valley[:, 3]
        self.trees = learn.trees(random_state=0).fit(x, gap)
        if self.second:  # as in rounds.second_pass: every station gets its tree part from trees that have not seen it
            self.inner = hourly.inner_groups(t, self.use, rounds.teach_size(run))
            self.blind = [learn.trees().fit(x[self.inner[i] != g], gap[self.inner[i] != g]) for g in range(5)]
            rest = np.full((len(t.days), len(t.sites)), np.nan)
            rest[d, i] = valley[:, 2] - self.part(i, x)
            for s in range(4):
                f, points = rounds.make_field(t, KIND, "valley")
                o = rest[np.unique(d[t.season[d] == s])]
                self.theta["second", s] = hourly.tune(f, points, o, self.rough, np.flatnonzero(np.isfinite(o).all(axis=0))).theta

    def part(self, i, x):
        """What the trees add at visible stations i, from trees that have not seen them."""
        out = np.empty(len(i))
        for g, trees in enumerate(self.blind):
            m = self.inner[i] == g
            out[m] = trees.predict(x[m])
        return out

    def inputs(self, shape, noaa, plain, valley):
        """What the trees see. shape: one row per place, columns as in station_shape."""
        q = pd.concat([shape.reset_index(drop=True).astype("float32"), pd.DataFrame(noaa, columns=self.t.names)], axis=1)
        known = len(self.t.shape)
        return daily.Recipe.finish(q, dict(plain=plain, valley=valley))[[*hourly.columns(self.t), *shape.columns[known:]]]

    def field(self, name, d):
        """A field with the settings of day d, and the stations as it wants them. name: plain, valley or second."""
        f, points = rounds.make_field(self.t, rounds.kind_of(BEST, "plain" if name == "plain" else "valley"), "plain" if name == "plain" else "valley")
        f.theta = self.theta[name, self.t.season[d]]
        return f, points

    def day(self, d):
        """The station fields of day d, ready to be asked anywhere."""
        y, out, own = self.t.readings(rounds.MODE, self.what, d, self.use), {}, {}
        i = np.flatnonzero(self.use & np.isfinite(y))
        for p in daily.PLACES:
            f, points = self.field(p, d)
            if self.second:
                own[p] = hourly.leave_blocks_out(self.t, rounds.MODE, self.what, points, [d], f, self.use, self.inner)
            out[p] = solve(f, points[i], y[i], self.rough[i])
        if self.second:
            assert (own["valley"][:, 0] == i).all()
            x = self.inputs(station_shape(self.t).iloc[i], self.t.noaa[d, i], own["plain"][:, 3], own["valley"][:, 3])
            f, points = self.field("second", d)
            out["second"] = solve(f, points[i], y[i] - self.part(i, x), self.rough[i])
        return out

    def predict(self, field, x, y, shape, noaa, joined):
        """Station field and best version at places. x, y in km. joined: where each place meets its station (basins.joined)."""
        at = dict(x=x, y=y, z=shape.z.values.astype(float), share_higher_30km=shape.share_higher_30km.values.astype(float))
        points = {p: np.column_stack([at[c] for c in columns]) for p, columns in daily.PLACES.items()}
        points["valley"] = points["second"] = np.c_[points["valley"], joined]
        got = {p: f.predict(points[p]) for p, f in field.items()}
        return got["valley"], got["second" if self.second else "valley"] + self.trees.predict(self.inputs(shape, noaa, got["plain"], got["valley"]))


def station_shape(t):
    return pd.concat([t.sites[t.shape], rounds.fine_land(), rounds.cover(), rounds.rim()], axis=1)


# --- the land at the places of the map ----------------------------------------------------

def wide_shape(land, lon, lat, z, grids=None):
    """Everything from the 450 m terrain, with the columns of station_shape: the shape of the land, and the rim."""
    out = pd.DataFrame(dict(z=z.astype("float32")) | {k: v.astype("float32") for k, v in land.features(lon, lat, z, grids).items()})
    return out.assign(**{k: v.astype("float32") for k, v in rounds.rim_at(land, lon, lat, z).items()})


def land_files():
    return sorted((map_land.OUT).glob("land_*_*.npz"), key=lambda p: [int(k) for k in p.stem.split("_")[1:]])


def places(land, lat, lon, rows, cols):
    """Longitude and latitude of the places in map cells: first all cells at the first spot, then at the second, and so on."""
    i, j = map_land.points(land, rows, cols, lat, lon)
    return land.lon[j].ravel(), land.lat[i].ravel()


def full_shape(t, wide_, fine):
    """Columns in the order of station_shape. fine: the content of a land file."""
    return pd.concat([wide_[t.shape], pd.DataFrame({k: fine[k] for k in (*map_land.SHAPE, *map_land.COVER)}), wide_[[c for c in wide_ if c not in t.shape]]], axis=1)


# --- the days -------------------------------------------------------------------------------

def pick_days(t):
    """Numbers of the coldest-pool day and the hottest day of 2025. Only stations with a midnight day count."""
    s, b = t.sites, daily.BASIN
    high, low = (np.where(t.volunteer, np.nan, t.obs[w]) for w in WHAT)
    year, mean = t.days.year == FINAL_TEST, (high + low) / 2
    near = (s.LATITUDE.between(b["south"] - .3, b["north"] + .5) & s.LONGITUDE.between(b["west"] - .5, b["east"] + .2)).values
    floor, slope = near & (s.z < b["top"]).values, near & s.z.between(2000, 2400).values
    with np.errstate(all="ignore"):
        both = (np.isfinite(mean[slope]).sum(axis=0) >= 3) & np.isfinite(mean[floor]).any(axis=0)
        pool = np.where(both, np.nansum(mean[slope], axis=0) / np.isfinite(mean[slope]).sum(axis=0) - np.nansum(mean[floor], axis=0) / np.isfinite(mean[floor]).sum(axis=0), -np.inf)
    cold = np.where(year & (t.season == 0), pool, -np.inf).argmax()
    hot = np.where(year, np.nanmean(high, axis=0), -np.inf).argmax()
    print(f"cold pool: {t.days[cold].date()}, {np.isfinite(mean[slope][:, cold]).sum()} slope stations {pool[cold]:.1f} C warmer than {np.isfinite(mean[floor][:, cold]).sum()} on the floor"
          f" | hottest day: {t.days[hot].date()}, mean high {np.nanmean(high[:, hot]):.1f} C", flush=True)
    return [int(cold), int(hot)]


def prism_files(t, days):
    """PRISM for the days. Its day ends at 12 UTC, so its high is the one of the day before."""
    import download
    out = {}
    for d in days:
        for what, kind, stamp in (("low", "tmin", t.days[d]), ("high", "tmax", t.days[d] + pd.Timedelta("1D"))):
            out[d, what] = DAILY / f"prism_{kind}_{stamp:%Y%m%d}.nc"
            download.save_prism(kind, f"{stamp:%Y%m%d}", out[d, what])
    return out


# --- steps ------------------------------------------------------------------------------------

def fit(seconds=1e9):
    global T
    T, end = rounds.Table(final=True), time.time() + seconds
    jobs = [((w, *key), path, end) for w in WHAT for key, path in fields(w, "maps", "all").items()]
    jobs[0][1].parent.mkdir(exist_ok=True)
    with get_context("fork").Pool(WORKERS) as pool:
        pool.map(fit_field, jobs, chunksize=1)
    print(sum(path.exists() for _, path, _ in jobs), "of", len(jobs), "fields", flush=True)


def piece_of(path):
    """File with the finished map of one land file."""
    return path.with_name(path.name.replace("land", f"map-{BEST}"))


def map_piece(job):
    """All days for the map cells of one land file."""
    path, end = job
    out = piece_of(path)
    if out.exists() or time.time() > end:
        return
    f = np.load(path)
    rows, cols, fine = f["rows"].astype(int), f["cols"].astype(int), map_land.unpack(f)
    lon, lat = places(LAND, LAT, LON, rows, cols)
    shape, joined = full_shape(T, wide_shape(LAND, lon, lat, fine["tile_z"], GRIDS), fine), JOIN(lon, lat)
    x, y = (a / 1e3 for a in NARR.to_xy(lon, lat))
    got = np.empty((len(DAYS), len(NAMES), len(rows)), "float32")
    for a, d in enumerate(DAYS):
        noaa = daily.describe(NARR, T.days[d], lon, lat, shape.z.values.astype(float))
        values = [noaa["bilinear"]]
        values += [v for m in zip(*(MODELS[w].predict(FIELDS[w, d], x, y, shape, np.stack([noaa[k] for k in T.names], axis=1).astype("float32"), joined) for w in WHAT)) for v in m]
        got[a] = np.stack(values).reshape(len(NAMES), -1, len(rows)).mean(axis=1)  # average of the places in a cell
    keep = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(keep, got=got)
    keep.rename(out)


def make(seconds=1e9):
    global T, LAND, GRIDS, LAT, LON, NARR, MODELS, FIELDS, DAYS, JOIN
    end, files = time.time() + seconds, land_files()
    T, LAND = rounds.Table(final=True), Terrain()
    LAT, LON, _ = maps.cells(LAND)
    GRIDS = LAND.grids()
    DAYS, JOIN = pick_days(T), basins.Joined(LAND, T.sites)
    NARR = daily.local_days(FINAL_TEST, T.days[np.sort(DAYS)])
    MODELS = {w: Model(T, w) for w in WHAT}
    FIELDS = {(w, d): MODELS[w].day(d) for w in WHAT for d in DAYS}
    T.noaa = T.gap = T.near = None  # not needed any more, and the workers need the memory
    print("model ready", flush=True)
    with get_context("fork").Pool(WORKERS) as pool:
        for _ in pool.imap_unordered(map_piece, [(p, end) for p in files], chunksize=1):
            pass
    print(sum(piece_of(p).exists() for p in files), "of", len(files), "squares", flush=True)


def score():
    """Join the pieces. Differences from PRISM are not errors: PRISM is a model too, and it has seen most of these stations."""
    t, land = rounds.Table(final=True), Terrain()
    days = pick_days(t)
    lat, lon, z = maps.cells(land)
    use, full = map_land.map_cells(land)[0], np.full((len(days), len(NAMES), len(lat), len(lon)), np.nan, "float32")
    for p in land_files():
        f = np.load(p)
        full[:, :, f["rows"].astype(int), f["cols"].astype(int)] = np.load(piece_of(p))["got"]
    assert (np.isfinite(full) == use).all()  # no square is missing
    out = {k: full[:, n] for n, k in enumerate(NAMES)}
    for (d, w), p in prism_files(t, days).items():
        out.setdefault(f"prism_{w}", np.full((len(days), len(lat), len(lon)), np.nan, "float32"))[days.index(d)] = maps.prism(p, lat, lon)
    for m in ("valley", BEST, "prism"):
        out[f"{m}_mean"] = (out[f"{m}_high"] + out[f"{m}_low"]) / 2
    rows = []
    for (a, d), m, w in itertools.product(enumerate(days), ("noaa", "valley", BEST), ("mean", *WHAT)):
        if f"{m}_{w}" in out:
            e = (out[f"{m}_{w}"][a] - out[f"prism_{w}"][a]).astype(float)
            assert (np.isfinite(e) == np.isfinite(out["prism_low"][a])).all()
            e = e[np.isfinite(e)]
            rows.append(dict(day=str(t.days[d].date()), what=w, model=m, cells=len(e), difference=e.mean(), typical=np.sqrt((e**2).mean())))
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "round_maps.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    xr.Dataset({k: (("day", "lat", "lon"), v) for k, v in out.items()} | dict(z=(("lat", "lon"), z.astype("float32"))),
               dict(day=t.days[days], lat=lat, lon=lon)).to_netcdf(ROUNDS / "maps.nc", encoding={k: dict(zlib=True, complevel=4) for k in out})


def basin():
    """The cold pool in the Uinta Basin: every reading on its floor, next to the maps. The maps of the model have seen these readings."""
    t, m, b = rounds.Table(final=True), xr.load_dataset(ROUNDS / "maps.nc"), daily.BASIN
    d, s = pick_days(t)[0], t.sites
    read = {w: t.readings(rounds.MODE, w, d, np.ones(len(s), bool)) for w in WHAT}
    i = np.flatnonzero(s.LATITUDE.between(b["south"], b["north"]) & s.LONGITUDE.between(b["west"], b["east"]) & (s.z < b["top"]) & np.isfinite(read["low"]))
    at = m.sel(day=t.days[d]).sel(lat=xr.DataArray(s.LATITUDE.values[i], dims="k"), lon=xr.DataArray(s.LONGITUDE.values[i], dims="k"), method="nearest")
    out = pd.DataFrame(dict(station=s.NAME.values[i], height=s.z.values[i].round(), midnight_day=~t.volunteer[i, d]) | {f"read_{w}": read[w][i] for w in WHAT})
    out["read_mean"] = (out.read_high + out.read_low) / 2
    for k in ("noaa", "valley", BEST, "prism"):
        out[f"{k}_mean"] = at[f"{k}_mean"].values
    for k in (f"{BEST}_high", f"{BEST}_low", "prism_high", "prism_low"):
        out[k] = at[k].values
    out.round(1).to_csv(RESULTS / "round_maps_basin.csv", index=False)
    print(out.round(1).to_string(index=False))
    print("warmer than the readings on average:", {k: round(float((out[f"{k}_mean"] - out.read_mean).mean()), 1) for k in ("noaa", "valley", BEST, "prism")}, len(out), "stations")


# --- is the map right? ------------------------------------------------------------------------

def hidden_group(job):
    """The high or low of the map cells of one hidden group of stations."""
    k, what = job
    keep = rounds.path(("maphidden", BEST, k, what))
    if keep.exists():
        return pd.DataFrame(dict(np.load(keep)))
    model, out = Model(T, what, "final", k), []
    at = np.flatnonzero(GROUP[STATIONS] == k)  # stations with a map cell
    i = (at[:, None] * len(map_land.SPOTS) + np.arange(len(map_land.SPOTS))).ravel()
    s, j, land, own = T.sites, STATIONS[at], station_shape(T), basins.stations_joined()
    for n, d in enumerate(DAYS):
        fields = model.day(d)
        v = model.predict(fields, *XY[:, i], SHAPE.iloc[i], NOAA_AT[n][i], JOINED[i])[1].reshape(len(at), -1).mean(axis=1)
        exact = model.predict(fields, s.x.values[j], s.y.values[j], land.iloc[j], T.noaa[d, j], own[j])[1]
        out.append(pd.DataFrame(dict(site=j, day=d, map=v, exact=exact)))
    out = pd.concat(out)
    np.savez_compressed(keep.with_suffix(".tmp.npz"), **{c: out[c].values for c in out})
    keep.with_suffix(".tmp.npz").rename(keep)
    return out


def hidden():
    """Read the map at hidden stations, on every third day of 2025, next to the prediction of the same model for the exact place."""
    global T, DAYS, STATIONS, XY, SHAPE, NOAA_AT, GROUP, JOINED
    T, land = rounds.Table(final=True), Terrain()
    s, (lat, lon, z) = T.sites, maps.cells(land)
    GROUP = evaluate.groups(s, rounds.size_of("final"), seed=0)
    p = pd.read_parquet(ROUNDS / "predictions_final.parquet")
    p = p[T.days.dayofyear.values[p.day] % 3 == 0]
    DAYS = np.unique(p.day)

    row, col = (np.round((s[k].values - v[0]) / (v[1] - v[0])).astype(int) for k, v in (("LATITUDE", lat), ("LONGITUDE", lon)))
    found = {}
    for path in land_files():
        f = np.load(path)
        cell = pd.Index(f["rows"].astype(int) * 10000 + f["cols"]).get_indexer(row * 10000 + col)
        mine = np.isin(np.arange(len(s)), p.site) & (cell >= 0)
        if mine.any():
            fine, count = map_land.unpack(f), len(f["rows"])
            for i in np.flatnonzero(mine):
                found[i] = pd.DataFrame({key: v[cell[i]::count] for key, v in fine.items()})
    STATIONS = np.array(sorted(found))
    print(f"{len(STATIONS)} of {p.site.nunique()} stations lie in a map cell", flush=True)
    fine = pd.concat([found[i] for i in STATIONS], ignore_index=True)
    x, y = (v.reshape(len(map_land.SPOTS), -1).T.ravel() for v in places(land, lat, lon, row[STATIONS], col[STATIONS]))
    SHAPE = full_shape(T, wide_shape(land, x, y, fine.tile_z.values), fine)
    c = daily.local_days(FINAL_TEST, T.days[DAYS])
    XY, JOINED = np.stack(c.to_xy(x, y)) / 1e3, basins.Joined(land, s)(x, y)
    NOAA_AT = []
    for d in DAYS:
        f = daily.describe(c, T.days[d], x, y, SHAPE.z.values.astype(float))
        NOAA_AT.append(np.stack([f[k] for k in T.names], axis=1).astype("float32"))
    with get_context("fork").Pool(WORKERS) as pool:
        jobs = list(itertools.product(range(10), WHAT))
        got = pd.concat([part.assign(what=what) for (_, what), part in zip(jobs, pool.map(hidden_group, jobs, chunksize=1))])
    got = got.pivot(index=["site", "day"], columns="what", values=["map", "exact"])
    got.columns = [f"{m}_{w}" for m, w in got.columns]
    got = got.reset_index()
    p = p.merge(got, on=["site", "day"], validate="1:1")  # without the station that lies outside the map
    for m in ("map", "exact"):
        p[f"{m}_mean"] = (p[f"{m}_high"] + p[f"{m}_low"]) / 2
    p.to_parquet(ROUNDS / "predictions_map.parquet", index=False)
    off = np.abs(z[row[p.site], col[p.site]] - s.z.values[p.site])
    rows = []
    for name, use in (("all", off >= 0), ("cell within 100 m of the station's height", off <= 100), ("more than 100 m", off > 100)):
        for m, label in (("noaa", "NOAA grid"), ("exact", f"{BEST} at the exact place"), ("map", f"{BEST} as read from the map")):
            e = {w: p.loc[use, f"{m}_{w}"] - p.loc[use, f"obs_{w}"] for w in ("mean", *WHAT)}
            rows.append(dict(stations=name, model=label, n=int(use.sum()), places=p.site[use].nunique()) | {w: np.sqrt((v.astype(float)**2).mean()) for w, v in e.items()})
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "round_maps_hidden.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def spots(cells=1500):
    """Random map cells: the average of four places (every row and column once), and one place, against the average of all 16."""
    t, land, files = rounds.Table(final=True), Terrain(), land_files()
    lat, lon, _ = maps.cells(land)
    count, per = len(map_land.SPOTS), [len(np.load(p)["rows"]) for p in files]
    pick, got, x, y = np.sort(np.random.default_rng(0).choice(sum(per), int(cells), replace=False)), [], [], []
    for p, first, n in zip(files, np.cumsum([0, *per]), per):
        k = pick[(pick >= first) & (pick < first + n)] - first
        if len(k):
            f = np.load(p)
            at = (k[:, None] + n * np.arange(count)).ravel()
            got.append(pd.DataFrame({key: v[at] for key, v in map_land.unpack(f).items()}))
            for out, v in zip((x, y), places(land, lat, lon, f["rows"][k].astype(int), f["cols"][k].astype(int))):
                out.append(v.reshape(count, -1).T.ravel())
    fine, x, y = pd.concat(got, ignore_index=True), np.concatenate(x), np.concatenate(y)
    shape, days, joined = full_shape(t, wide_shape(land, x, y, fine.tile_z.values), fine), pick_days(t), basins.Joined(land, t.sites)(x, y)
    c = daily.local_days(FINAL_TEST, t.days[np.sort(days)])
    four = [map_land.SPOTS.index(k) for k in ((0, 1), (1, 3), (2, 0), (3, 2))]
    for w in WHAT:
        m = Model(t, w)
        for d in days:
            f = daily.describe(c, t.days[d], x, y, shape.z.values.astype(float))
            v = m.predict(m.day(d), *(np.stack(c.to_xy(x, y)) / 1e3), shape, np.stack([f[k] for k in t.names], axis=1).astype("float32"), joined)[1].reshape(-1, count)
            say = lambda e: f"RMSE {np.sqrt((e**2).mean()):.2f}, half within {np.median(np.abs(e)):.2f}, largest {np.abs(e).max():.2f} C"
            print(f"{t.days[d].date()} {w}: four places: {say(v[:, four].mean(axis=1) - v.mean(axis=1))} | one place: {say(v[:, map_land.SPOTS.index((1, 1))] - v.mean(axis=1))}", flush=True)


if __name__ == "__main__":
    step, *seconds = sys.argv[1:]
    seconds = [float(k) for k in seconds]
    if step == "days":
        t = rounds.Table(final=True)
        prism_files(t, pick_days(t))
    else:
        dict(fit=fit, map=make, score=score, basin=basin, hidden=hidden, spots=spots)[step](*seconds)
