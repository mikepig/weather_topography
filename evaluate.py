"""Score every model on stations it has not seen.

python evaluate.py dev    2022-2023, used to choose the model
python evaluate.py test   2021, looked at once

Each run writes data/west/predictions_<run>_<block>.csv and results/scores_<run>.csv
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import learn
import models
from config import DATA, DEV_YEARS, MAX_ELEVATION_ERROR, RESULTS, TEST_YEAR
from terrain import Terrain

BLOCKS = {"main": 0.25, "remote": 1.0}  # degrees
WEATHER = ("snowc", "snod", "wspd", "dswrf", "dlwrf", "tcdc", "hpbl", "rhum")
PHYSICAL = ("bilinear", "fixed_lapse", "monthly_lapse", "local_lapse", "profile_lapse", "toposcale")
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
        pd.read_csv(DATA / "station_terrain.csv")[["STATION", "USGS_ELEV"]], on="STATION", validate="m:1")
    st = st[st.TAVG.notna() & ((st.ELEVATION - st.USGS_ELEV).abs() <= MAX_ELEVATION_ERROR)]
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


def tune(train, error, months, seed=0, n=400):
    """Covariance settings for one season, from stations with no missing month."""
    s = train[train.month.isin(months)]
    wide = s.assign(e=error[s.index]).pivot(index="STATION", columns=["year", "month"], values="e").dropna()
    wide = wide.sample(min(n, len(wide)), random_state=seed)
    pts = train.drop_duplicates("STATION").set_index("STATION").loc[wide.index, ["x", "y", "z"]].values
    e = wide.values.T
    line = learn.StationField._line(pts)
    e = e - (line @ np.linalg.lstsq(line, e.T, rcond=None)[0]).T
    return learn.StationField().tune(pts, e).theta


def predict(learn_rows, now_rows, target, size):
    """Predict target rows. learn_rows teach the models, now_rows are same-month stations.

    Neither holds any station that appears in target.
    """
    assert not set(target.STATION) & (set(learn_rows.STATION) | set(now_rows.STATION))
    out = target[["STATION", "year", "month", "obs", "LONGITUDE", "LATITUDE", "z", "above_coarse", *PHYSICAL]].copy()

    inputs = ["share_higher_30km", "relief_30km", "toposcale", "surface_effect"]
    p = learn.fit_redcapp(learn_rows.obs.values, *learn_rows[inputs].values.T)
    out["redcapp"] = learn.redcapp(p, *target[inputs].values.T)

    # Trees learn the error of the profile lapse rate model.
    cols = features(target)
    gap = learn_rows.obs - learn_rows.profile_lapse
    fit = learn.trees().fit(learn_rows[cols], gap)
    out["trees"] = target.profile_lapse + fit.predict(target[cols])

    # Trees' error at the stations in use, judged by trees that did not see those stations.
    both = pd.concat([learn_rows, now_rows]).drop_duplicates(["STATION", "year", "month"]).reset_index(drop=True)
    inner, honest = groups(both, size, k=5, seed=1), np.empty(len(both))
    for g in range(5):
        a = both[(inner != g) & both.set_index(["STATION", "year", "month"]).index.isin(
            learn_rows.set_index(["STATION", "year", "month"]).index)]
        f = learn.trees().fit(a[cols], a.obs - a.profile_lapse)
        honest[inner == g] = both.profile_lapse[inner == g] + f.predict(both.loc[inner == g, cols])
    errors = {"stations_only": both.obs, "profile_stations": both.obs - both.profile_lapse,
              "trees_stations": both.obs - honest}
    start = {"stations_only": 0, "profile_stations": out.profile_lapse, "trees_stations": out.trees}

    learned = both.year.isin(learn_rows.year.unique())
    for name, e in errors.items():
        out[name] = np.nan
        for season in SEASONS:
            theta = tune(both[learned], e, season)
            for (year, month), rows in out[out.month.isin(season)].groupby(["year", "month"]):
                now = both[(both.year == year) & (both.month == month)]
                field = learn.StationField(theta).fit(now[["x", "y", "z"]].values, e[now.index].values)
                out.loc[rows.index, name] = field.predict(target.loc[rows.index, ["x", "y", "z"]].values)
        out[name] += start[name]
    return out


def run(d, target_years, size, jobs=2):
    """Predict every station from models that never saw its block."""
    fold = groups(d, size)
    teach, now = d.year.isin(DEV_YEARS), d.year.isin(target_years)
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


ALL = [*PHYSICAL, "redcapp", "trees", "stations_only", "profile_stations", "trees_stations"]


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
