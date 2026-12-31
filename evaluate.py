"""Score every model on stations it has not seen.

python evaluate.py dev    2022-2023, used to choose the model
python evaluate.py test   2021, looked at once

Each run writes data/west/predictions_<run>_<block>.csv and results/scores_<run>.csv
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

import learn
import models
from config import DATA, DEV_YEARS, MAX_ELEVATION_ERROR, RESULTS, TEST_YEAR
from terrain import Terrain

BLOCKS = {"main": 0.25, "remote": 1.0}  # degrees
WEATHER = ("snowc", "snod", "wspd", "dswrf", "dlwrf", "tcdc", "hpbl", "rhum")
PHYSICAL = ("bilinear", "fixed_lapse", "monthly_lapse", "local_lapse", "profile_lapse", "toposcale")
LEARNED = ("redcapp", "trees", "stations_only", "stations_valley", "blend_no_noaa", "blend")
BEST = "blend"  # chosen on 2022-2023
NOAA = ("above_coarse", "surface_effect", "inversion", "free_lapse", *WEATHER)
REDCAPP = ["share_higher_30km", "relief_30km", "toposcale", "surface_effect"]
PLACE = ["x", "y", "z", "share_higher_30km"]
SEASONS = ((12, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))


def describe(c, t, lon, lat, z):
    """Physical model results and coarse weather at points, for month number t."""
    out = {m: models.MODELS[m](c, t, lon, lat, z) for m in PHYSICAL}
    z0 = c.at(c.z, lon, lat)
    ground, aloft = c.free_air(t, lon, lat, z0), c.free_air(t, lon, lat, z0 + 1500)
    out["above_coarse"] = z - z0
    out["surface_effect"] = out["bilinear"] - ground   # coarse air near the ground against free air
    out["inversion"] = aloft - out["bilinear"]         # warm air above cold air gives high values
    out["free_lapse"] = aloft - ground
    for w in WEATHER:
        out[w] = c.at(c.ds[w].values[t].astype(float), lon, lat)
    out["season_sin"], out["season_cos"] = (np.full(len(lon), f(2 * np.pi * c.month[t] / 12)) for f in (np.sin, np.cos))
    return out


def station_table():
    """One row per station and month, with everything the models need."""
    st = pd.read_csv(DATA / "stations.csv").merge(
        pd.read_csv(DATA / "station_terrain.csv")[["STATION", "TERRAIN"]], on="STATION", validate="m:1")
    st = st[st.TAVG.notna() & ((st.ELEVATION - st.TERRAIN).abs() <= MAX_ELEVATION_ERROR)]
    sites = st.drop_duplicates("STATION")[["STATION", "LONGITUDE", "LATITUDE", "ELEVATION"]].reset_index(drop=True)
    lon, lat, z = (sites[k].values.astype(float) for k in ("LONGITUDE", "LATITUDE", "ELEVATION"))
    c = models.Coarse()
    x, y = c.to_xy(lon, lat)
    sites = sites.assign(x=x / 1e3, y=y / 1e3, z=z, **Terrain().features(lon, lat, z))
    months = [pd.DataFrame(describe(c, t, lon, lat, z)).assign(STATION=sites.STATION, year=c.year[t], month=c.month[t])
              for t in range(len(c.month))]
    d = pd.concat(months).merge(sites, on="STATION")
    obs = st.assign(year=st.DATE.str[:4].astype(int), month=st.DATE.str[5:7].astype(int))
    return d.merge(obs[["STATION", "year", "month", "TAVG"]], on=["STATION", "year", "month"]).rename(columns={"TAVG": "obs"})


def features(d):
    """Columns the trees may use. No coordinates and no station names."""
    skip = {"STATION", "year", "month", "obs", "LONGITUDE", "LATITUDE", "ELEVATION", "x", "y", *PHYSICAL}
    return [k for k in d.columns if k not in skip]


def groups(d, size, k=10, seed=0):
    """Put stations into k groups, keeping each block of size degrees together."""
    block = np.floor(d.LATITUDE / size).astype(int).astype(str) + "_" + np.floor(d.LONGITUDE / size).astype(int).astype(str)
    names = np.sort(block.unique())
    return block.map(dict(zip(names, np.random.default_rng(seed).permutation(len(names)) % k))).values


class Recipe:
    """Everything learned from one set of stations. Never give it a station it will be tested on.

    learn_rows teach the models. now_rows are the readings of the months to be mapped.
    """

    def __init__(self, learn_rows, now_rows, size, want=LEARNED):
        self.want, self.now, rows = want, now_rows, learn_rows.reset_index(drop=True)
        self.cols = features(rows)
        self.land = [k for k in self.cols if k not in NOAA]
        gap = rows.obs - rows.profile_lapse
        if "redcapp" in want:
            self.redcapp = learn.fit_redcapp(rows.obs.values, *rows[REDCAPP].values.T)
        if "trees" in want:
            self.trees = learn.trees().fit(rows[self.cols], gap)
        if "stations_only" in want:
            self.plain = self.tune(rows, PLACE[:3])
        self.valley = self.tune(rows, PLACE)
        if {"blend", "blend_no_noaa"} & set(want):
            # What the station field says at places it has no station: hide one fifth at a time.
            inner, field = groups(rows, size, k=5, seed=1), np.empty(len(rows))
            for g in range(5):
                field[inner == g] = self.field(rows[inner != g], rows[inner == g], PLACE, self.valley)
            self.blend = learn.trees().fit(self.inputs(rows, field), rows.obs - field)
            if "blend_no_noaa" in want:
                self.no_noaa = learn.trees().fit(rows[self.land], rows.obs - field)

    @staticmethod
    def tune(rows, place, n=400):
        """Covariance settings for each month, fitted by season on stations with no missing month."""
        out = {}
        for season in SEASONS:
            wide = rows[rows.month.isin(season)].pivot(index="STATION", columns=["year", "month"], values="obs").dropna()
            wide = wide.sample(min(n, len(wide)), random_state=0)
            points = rows.drop_duplicates("STATION").set_index("STATION").loc[wide.index, place].values
            out |= dict.fromkeys(season, learn.StationField().tune(points, wide.values.T).theta)
        return out

    @staticmethod
    def field(stations, target, place, theta):
        out = np.empty(len(target))
        for (year, month), at in target.groupby(["year", "month"]).indices.items():
            now = stations[(stations.year == year) & (stations.month == month)]
            fit = learn.StationField(theta[month]).fit(now[place].values, now.obs.values)
            out[at] = fit.predict(target[place].values[at])
        return out

    def inputs(self, rows, field):
        return rows[self.cols].assign(noaa_minus_field=rows.profile_lapse - field)

    def predict(self, target):
        out = pd.DataFrame(index=target.index)
        if "redcapp" in self.want:
            out["redcapp"] = learn.redcapp(self.redcapp, *target[REDCAPP].values.T)
        if "trees" in self.want:
            out["trees"] = target.profile_lapse + self.trees.predict(target[self.cols])
        if "stations_only" in self.want:
            out["stations_only"] = self.field(self.now, target, PLACE[:3], self.plain)
        out["stations_valley"] = field = self.field(self.now, target, PLACE, self.valley)
        if "blend_no_noaa" in self.want:
            out["blend_no_noaa"] = field + self.no_noaa.predict(target[self.land])
        if "blend" in self.want:
            out["blend"] = field + self.blend.predict(self.inputs(target, field))
        return out


def predict(learn_rows, now_rows, target, size):
    """Predict stations that none of the models has seen."""
    assert not set(target.STATION) & (set(learn_rows.STATION) | set(now_rows.STATION))
    keep = ["STATION", "year", "month", "obs", "LONGITUDE", "LATITUDE", "z", "above_coarse", *PHYSICAL]
    return pd.concat([target[keep], Recipe(learn_rows, now_rows, size).predict(target)], axis=1)


def run(d, target_years, size, jobs=2):
    """Predict every station from models that never saw its block."""
    fold = groups(d, size)
    teach, now = d.year.isin(DEV_YEARS), d.year.isin(target_years)
    # One thread each: with more, rounding can tip a tree decision and results stop repeating exactly.
    with parallel_config("loky", inner_max_num_threads=1):
        parts = Parallel(jobs, verbose=5)(delayed(predict)(
            d[teach & (fold != k)], d[now & (fold != k)], d[now & (fold == k)], size) for k in range(10))
    return pd.concat(parts).sort_index()


def score(p, model):
    e = p[model] - p.obs
    e0 = e - e.groupby([p.year, p.month]).transform("mean")
    return dict(stations=p.STATION.nunique(), n=len(e), bias=e.mean(), mae=e.abs().mean(),
                rmse=np.sqrt((e**2).mean()), rmse_no_bias=np.sqrt((e0**2).mean()))


def bootstrap(p, model, base=None, n=2000, seed=0):
    """95% interval of the RMSE, or of its change against base, resampling 1 degree blocks."""
    block = np.floor(p.LATITUDE).astype(int) * 1000 + np.floor(p.LONGITUDE).astype(int)
    cols = {"m": (p[model] - p.obs)**2, "k": 1.0}
    if base:
        cols["b"] = (p[base] - p.obs)**2
    s = pd.DataFrame(cols).groupby(block.values).sum()
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    total = {k: s[k].values[pick].sum(axis=1) for k in s}
    r = np.sqrt(total["m"] / total["k"]) - (np.sqrt(total["b"] / total["k"]) if base else 0)
    return np.percentile(r, [2.5, 97.5])


ALL = [*PHYSICAL, *LEARNED]


def main(name):
    years = dict(dev=DEV_YEARS, test=(TEST_YEAR,))[name]
    d, rows = station_table(), []
    for test, size in BLOCKS.items():
        p = run(d, years, size)
        p.round(4).to_csv(DATA / f"predictions_{name}_{test}.csv", index=False)
        for model in ALL:
            low, high = bootstrap(p, model)
            rows.append(dict(test=test, model=model, **score(p, model), rmse_low=low, rmse_high=high))
    pd.DataFrame(rows).round(3).to_csv(RESULTS / f"scores_{name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
