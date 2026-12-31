"""Daily highs and lows on a fine scale: the monthly model, run day by day.

python daily.py table   line everything up by station and day (once)
python daily.py dev     learn from 2022, score 2023, and swap. Every fifth day
python daily.py test    learn from 2022-2023, score every day of 2020. Looked at once

Writes data/daily/predictions_<run>_<block>.nc and results/daily_scores_<run>.csv
"""
import sys
from functools import partial

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed, parallel_config
from scipy.linalg import cho_factor, cho_solve

import evaluate
import learn
import models
from config import DAILY, DAILY_DEV, DAILY_TEST, DAILY_YEARS, MAX_ELEVATION_ERROR, RESULTS
from terrain import Terrain

EVERY = 5  # development uses every fifth day
PLACES = {"plain": evaluate.PLACE[:3], "valley": evaluate.PLACE}
SNOW = ["snow_share", "snow_depth"]  # measured at nearby stations
MODELS = ("plain", "valley", "blend_no_noaa", "blend", "blend_snow", "blend_both", "blend_snow_both")
BEST = "blend_both"  # chosen on 2022-2023
Field = partial(learn.StationField, least_noise=0.16)  # many stations round to whole deg F: 0.56 C / sqrt(12)
BASIN = dict(south=39.9, north=40.7, west=-110.7, east=-109.2, top=1700)  # Uinta Basin floor


# --- readings -----------------------------------------------------------------------

def match(a, b):
    """Correlation of two daily series, skipping gaps."""
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 60 else np.nan


def readings(r=None, years=DAILY_YEARS, hours=False):
    """Stations, days, and highs, lows and snow depth on local days (stations x days).

    hours: also give the hour of the day at which each station is read (24: midnight, -1: not known).
    """
    r = xr.load_dataset(DAILY / "readings.nc") if r is None else r
    st = pd.read_csv(DAILY / "stations.csv").merge(
        pd.read_csv(DAILY / "station_terrain.csv")[["STATION", "TERRAIN"]], on="STATION", validate="1:1")
    assert (st.STATION.values == r.station.values).all()
    days = pd.DatetimeIndex(r.time.values)
    high, low, snow = (r[k].values.astype(float) for k in ("TMAX", "TMIN", "SNWD"))
    has_next = np.r_[np.diff(days) == pd.Timedelta("1D"), False]

    moved = np.full_like(high, np.nan)
    moved[:, has_next] = high[:, np.flatnonzero(has_next) + 1]
    departure = lambda a: a - pd.DataFrame(a.T).rolling(31, center=True, min_periods=10).mean().values.T
    wrong, read_at = 0, np.empty(high.shape, "int8")
    for year in years:
        c = np.flatnonzero(days.year == year)
        hour = np.nanmedian(np.where(np.isfinite(r.HOUR.values[:, c]).any(axis=1)[:, None], r.HOUR.values[:, c], -1), axis=1)
        read_at[:, c] = hour[:, None]
        early = (hour >= 4) & (hour < 11)  # read in the morning: the high is yesterday's
        high[np.ix_(early, c)] = moved[np.ix_(early, c)]

        # Leave out station-years whose highs clearly fit the airport stations better on another day.
        airport = np.flatnonzero(st.STATION.str.startswith("USW") & (hour == 24) & (np.isfinite(high[:, c]).sum(axis=1) > 330))
        d, xy = departure(high[:, c]), np.c_[st.LATITUDE, st.LONGITUDE * 0.77]
        for i in range(len(st)):
            near = [j for j in airport[np.argsort(((xy[airport] - xy[i])**2).sum(axis=1))[:4]] if j != i][:3]
            ref = np.nanmean(d[near], axis=0)
            if max(match(d[i, 1:], ref[:-1]), match(d[i, :-1], ref[1:])) > match(d[i], ref) + 0.1:
                high[i, c], wrong = np.nan, wrong + 1
    print(f"{wrong} station-years left out: their days do not line up", flush=True)

    # The last day of a run has no next day, which NARR needs too. Keep days with both a high and a low.
    gone = ~np.isfinite(high) | ~np.isfinite(low) | ~has_next | (high < low)
    high[gone], low[gone] = np.nan, np.nan
    good = ((st.ELEVATION - st.TERRAIN).abs() <= MAX_ELEVATION_ERROR).values & np.isfinite(high).any(axis=1)
    print(f"{good.sum()} of {len(st)} stations usable", flush=True)
    out = st[good].reset_index(drop=True), days, high[good], low[good], snow[good]
    return (*out, read_at[good]) if hours else out


# --- NOAA fields --------------------------------------------------------------------

def local_days(year, days=None):
    """NARR for local days. A NARR day ends at 00 UTC, about 17:00 in the West, so 7 of 24 hours come from the next.

    days: keep only these, to save memory.
    """
    ds = xr.load_dataset(DAILY / f"narr_{year}.nc")
    after = DAILY / f"narr_{year + 1}.nc"
    if after.exists():
        ds = xr.concat([ds, xr.open_dataset(after).isel(time=[0]).load()], "time", data_vars="minimal", coords="minimal", compat="override")
    for k in ds.data_vars:
        if "time" in ds[k].dims:
            v = ds[k].values
            v[:-1] = v[:-1] * np.float32(17 / 24) + v[1:] * np.float32(7 / 24)
    ds["wspd"] = np.hypot(ds.u, ds.v)
    ds = ds.isel(time=slice(0, -1))
    return models.Coarse(ds if days is None else ds.sel(time=days))


def describe(c, day, lon, lat, z):
    """As evaluate.describe, with the season by day of the year."""
    t = int(np.flatnonzero(c.ds.time.values == day.to_datetime64())[0])
    angle = 2 * np.pi * day.dayofyear / 365.25
    return evaluate.describe(c, t, lon, lat, z) | dict(
        season_sin=np.full(len(lon), np.sin(angle)), season_cos=np.full(len(lon), np.cos(angle)))


def table():
    """Everything the models need, saved once."""
    st, days, high, low, snow = readings()
    lon, lat, z = (st[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "ELEVATION"))
    shape = Terrain().features(lon, lat, z)
    dev = days.year.isin(DAILY_DEV)
    use = np.isfinite(high).any(axis=0) & ((days.year == DAILY_TEST) | (dev & (np.cumsum(dev) % EVERY == 1)))
    out = []
    for year in DAILY_YEARS:
        c = local_days(year)
        x, y = c.to_xy(lon, lat)
        for day in days[use & (days.year == year)]:
            f = describe(c, day, lon, lat, z)
            out.append(np.stack([f[k] for k in f], axis=1).astype("float32"))
        print("  table", year, len(out), flush=True)
    st = st.assign(x=x / 1e3, y=y / 1e3, z=z, **shape)
    st.to_csv(DAILY / "table_stations.csv", index=False)
    np.savez(DAILY / "table.npz", days=days[use].values, noaa=np.stack(out), names=np.array(list(f)),
             **{k: v[:, use].astype("float32") for k, v in dict(high=high, low=low, snow=snow).items()})


class Table:
    def __init__(self):
        self.sites = pd.read_csv(DAILY / "table_stations.csv")
        with np.load(DAILY / "table.npz") as f:
            self.days, self.noaa, self.names = pd.DatetimeIndex(f["days"]), f["noaa"], [str(k) for k in f["names"]]
            self.obs, self.snow = dict(high=f["high"], low=f["low"]), f["snow"]
        self.shape = ["z", *self.sites.columns[self.sites.columns.get_loc("z") + 1:]]
        self.season = self.days.month.values % 12 // 3


# --- the model ------------------------------------------------------------------------

class Recipe:
    """Everything learned about the daily high or low. Never give it a station it will be tested on.

    use: which stations may be seen. teach: numbers of the days to learn from.
    """

    def __init__(self, table, what, use, teach, size, want=MODELS):
        self.t, self.obs, self.use, self.want = table, table.obs[what].astype(float), np.flatnonzero(use), want
        s = self.sites = table.sites
        self.places = {k: s[v].values for k, v in PLACES.items()}
        self.theta, self.cached = {}, (None, None)
        for name, points in self.places.items():
            for season in range(4):
                o = self.obs[np.ix_(self.use, teach[table.season[teach] == season])]
                full = np.flatnonzero(np.isfinite(o).all(axis=1))
                pick = np.sort(np.random.default_rng(0).permutation(full)[:400])
                self.theta[name, season] = Field().tune(points[self.use[pick]], o[pick].T).theta

        inner = np.full(len(s), -1)  # to see what the field says where it has no station: hide one fifth at a time
        inner[self.use] = evaluate.groups(s.iloc[self.use], size, k=5, seed=1)
        rows, got = [], {k: [] for k in (*self.places, *SNOW)}
        for d in teach[np.argsort(table.season[teach], kind="stable")]:
            i = self.seen(d)
            rows.append(np.c_[i, np.full(len(i), d)])
        for name in self.places:
            for r in rows:
                i, d = r[:, 0], r[0, 1]
                line = learn.StationField.line(self.places[name][i])
                got[name].append(learn.leave_out(self.cov(name, d)[np.ix_(i, i)], line, self.obs[i, d], inner[i]))
        for r in rows:
            i, d = r[:, 0], r[0, 1]
            a = np.empty((len(i), 2))
            for g in range(5):
                a[inner[i] == g] = self.snow_near(d, self.weights(i[inner[i] == g]), inner != g)
            for k, name in enumerate(SNOW):
                got[name].append(a[:, k])
        rows = np.concatenate(rows)
        x = self.inputs(rows[:, 0], rows[:, 1], {k: np.concatenate(v) for k, v in got.items()})
        gap = self.obs[rows[:, 0], rows[:, 1]] - x["valley"].values
        self.trees = {m: learn.trees().fit(x[self.columns(m)], gap) for m in want if m.startswith("blend")}

    def seen(self, d):
        """Visible stations with a reading on day d."""
        return self.use[np.isfinite(self.obs[self.use, d])]

    def cov(self, name, d):
        """Covariance between all stations for the season of day d. Only the last one is kept."""
        key = name, self.t.season[d]
        if self.cached[0] != key:
            self.cached = key, Field().noisy_cov(self.theta[key], self.places[name])
        return self.cached[1]

    def weights(self, i=None, points=None):
        """How much each station's snow counts at other stations i, or at new points: near and at a similar height."""
        s, p = self.places["plain"], self.places["plain"][i] if points is None else points
        km = np.hypot(p[:, None, 0] - s[None, :, 0], p[:, None, 1] - s[None, :, 1])
        return np.exp(-km / 40 - np.abs(p[:, None, 2] - s[None, :, 2]) / 300)

    def snow_near(self, d, w, allowed=True):
        """Share of nearby stations with snow, and its depth (log), from visible stations only."""
        seen = np.isin(np.arange(len(self.sites)), self.use) & np.isfinite(self.t.snow[:, d]) & allowed
        w, depth = w[:, seen], self.t.snow[seen, d].astype(float)
        total = w.sum(axis=1) + 1e-300
        return np.c_[w @ (depth >= 25) / total, w @ np.log1p(depth / 10) / total]

    def inputs(self, i, d, got):
        """Tree inputs for stations i on days d."""
        return self.finish(self.inputs_at(i, d), got)

    @staticmethod
    def finish(x, got):
        return x.assign(**got, noaa_minus_field=x.profile_lapse - got["valley"], plain_minus_field=got["plain"] - got["valley"])

    def columns(self, model):
        noaa = [*evaluate.NOAA, "noaa_minus_field"]
        if "snow" in model:
            noaa = [k for k in noaa if k not in ("snowc", "snod")] + SNOW
        both = ["plain_minus_field"] if "both" in model else []
        return [*self.t.shape, "season_sin", "season_cos", *([] if model == "blend_no_noaa" else noaa), *both]

    def field(self, name, d, target):
        """What the station field says at stations it may not see."""
        i = self.seen(d)
        cov, x = self.cov(name, d), learn.StationField.line(self.places[name])
        c = cho_factor(cov[np.ix_(i, i)], lower=True, check_finite=False)
        w = cho_solve(c, x[i], check_finite=False)
        beta = np.linalg.solve(x[i].T @ w, w.T @ self.obs[i, d])
        return x[target] @ beta + cov[np.ix_(target, i)] @ cho_solve(c, self.obs[i, d] - x[i] @ beta, check_finite=False)

    def predict(self, target, days):
        """Predictions at stations on days, where the station has a reading to compare with."""
        assert not set(target) & set(self.use)
        rows, got = [], {k: [] for k in (*self.places, *SNOW)}
        for d in days[np.argsort(self.t.season[days], kind="stable")]:
            i = target[np.isfinite(self.obs[target, d])]
            rows.append(np.c_[i, np.full(len(i), d)])
        for name in self.places:
            got[name] = [self.field(name, r[0, 1], r[:, 0]) for r in rows if len(r)]
        w = self.weights(target)
        for r in rows:
            if len(r):
                a = self.snow_near(r[0, 1], w[np.searchsorted(target, r[:, 0])])
                for k, name in enumerate(SNOW):
                    got[name].append(a[:, k])
        rows = np.concatenate(rows)
        x = self.inputs(rows[:, 0], rows[:, 1], {k: np.concatenate(v) for k, v in got.items()})
        out = {m: x[m].values if m in self.places else x["valley"].values + self.trees[m].predict(x[self.columns(m)]) for m in self.want}
        return pd.DataFrame(out).astype("float32").assign(site=rows[:, 0], day=rows[:, 1])

    def inputs_at(self, i, d):
        """Terrain and NOAA inputs of stations i on day d, in the form at_points needs."""
        return pd.concat([self.sites[self.t.shape].iloc[i].reset_index(drop=True).astype("float32"),
                          pd.DataFrame(self.t.noaa[d, i], columns=self.t.names)], axis=1)

    def at_points(self, d, x, y, z, inputs):
        """Predictions on day d at any points. Used for maps."""
        points = np.c_[x, y, z, inputs.share_higher_30km]
        i, got = self.seen(d), {}
        for name, columns in PLACES.items():
            fit = Field(self.theta[name, self.t.season[d]]).fit(self.places[name][i], self.obs[i, d])
            got[name] = fit.predict(points[:, :len(columns)])
        snow = np.concatenate([self.snow_near(d, self.weights(points=q)) for q in np.array_split(points[:, :3], len(points) // 2000 + 1)])
        full = self.finish(inputs.reset_index(drop=True), got | dict(zip(SNOW, snow.T)))
        return {m: got[m] if m in got else got["valley"] + self.trees[m].predict(full[self.columns(m)]) for m in self.want}


# --- scoring ----------------------------------------------------------------------------

def run(table, runs, size, want=MODELS, jobs=3, folds=range(10)):
    """Predict every station from models that never saw its block. runs: pairs of days to learn from and to score."""
    fold = evaluate.groups(table.sites, size)

    def one(k, what, teach, days):
        return what, Recipe(table, what, fold != k, teach, size, want).predict(np.flatnonzero(fold == k), days)
    with parallel_config("loky", inner_max_num_threads=1):
        got = Parallel(jobs, verbose=5)(delayed(one)(k, w, a, b) for a, b in runs for k in folds for w in ("high", "low"))
    both = [pd.concat([p for w, p in got if w == what]).set_index(["site", "day"]).sort_index().add_suffix("_" + what)
            for what in ("high", "low")]
    p = both[0].join(both[1], validate="1:1", how="outer").reset_index()
    s, d = p.site.values, p.day.values
    for what in ("high", "low"):
        p["obs_" + what] = table.obs[what][s, d]
    for m in ("obs", *want):
        p[m + "_mean"] = (p[m + "_high"] + p[m + "_low"]) / 2
    for m in ("bilinear", "fixed_lapse", "profile_lapse"):
        p[m + "_mean"] = table.noaa[d, s, table.names.index(m)]
    assert np.isfinite(p.values.astype(float)).all()
    return p


def basin_winter(table, p):
    """Rows on the Uinta Basin floor in December to February."""
    s = table.sites
    floor = (s.LATITUDE.between(BASIN["south"], BASIN["north"]) & s.LONGITUDE.between(BASIN["west"], BASIN["east"])
             & (s.z < BASIN["top"])).values
    return floor[p.site] & (table.season[p.day] == 0)


def scores(table, p, test):
    """Error of every model, for the high, the low and their mean."""
    rows, basin = [], basin_winter(table, p)
    place = table.sites[["LATITUDE", "LONGITUDE"]].iloc[p.site].reset_index(drop=True)
    for what in ("mean", "high", "low"):
        for m in [c[:-len(what) - 1] for c in p if c.endswith("_" + what) and not c.startswith("obs")]:
            q = place.assign(obs=p["obs_" + what].astype(float), m=p[f"{m}_{what}"].astype(float))
            e = q.m - q.obs
            low, high = evaluate.bootstrap(q, "m")
            rows.append(dict(test=test, what=what, model=m, stations=p.site.nunique(), n=len(p), bias=e.mean(), mae=e.abs().mean(),
                             rmse=np.sqrt((e**2).mean()), rmse_low=low, rmse_high=high, within_2=(e.abs() <= 2).mean(),
                             basin_n=int(basin.sum()), basin_rmse=np.sqrt((e[basin]**2).mean()), basin_bias=e[basin].mean()))
    return pd.DataFrame(rows).round(3)


def save(p, path):
    xr.Dataset({k: ("row", v.values) for k, v in p.items()}).to_netcdf(
        path, encoding={k: dict(zlib=True, complevel=4) for k in p})


def main(name):
    if name == "table":
        return table()
    t, out = Table(), []
    year = t.days.year.values
    if name == "dev":
        a, b = (np.flatnonzero(year == y) for y in DAILY_DEV)
        runs, blocks, want = [(a, b), (b, a)], {"main": evaluate.BLOCKS["main"]}, MODELS
    else:
        runs, blocks = [(np.flatnonzero(np.isin(year, DAILY_DEV)), np.flatnonzero(year == DAILY_TEST))], evaluate.BLOCKS
        want = MODELS
    for test, size in blocks.items():
        p = run(t, runs, size, want)
        save(p, DAILY / f"predictions_{name}_{test}.nc")
        out.append(scores(t, p, test))
    pd.concat(out).to_csv(RESULTS / f"daily_scores_{name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
