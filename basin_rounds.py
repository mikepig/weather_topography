"""Scores of the basin round: all stations, and closed basins in winter (the hard case). Plan and rule are in LOG.md.

python basin_rounds.py <run> <version> ...   the first one is the reference. run: dev, check or final26.
                                             A kind of station field (base, more, near, pool) can stand for a version: the field without trees
"""
import sys

import numpy as np
import pandas as pd

import basins
import daily
import evaluate
import rounds
from config import RESULTS


def together(run, versions, t):
    """Predictions at every hidden station and day. Truth: the reading, for volunteers moved to the midnight day."""
    out = None
    for what in ("high", "low"):
        for v in versions:
            tree = v in rounds.VERSIONS
            load = (lambda r, k: np.load(rounds.path(("trees", r, v, k, what)))["ask"]) if tree else (lambda r, k: rounds.fields_of(r, v, k, what, "valley")["ask"])
            a = np.concatenate([load(r, k) for r in rounds.runs(run) for k in rounds.groups(run)])
            one = pd.Series(a[:, -1], pd.MultiIndex.from_arrays(a[:, :2].astype(int).T, names=["site", "day"]), name=f"{v}_{what}")
            out = one.to_frame() if out is None else out.join(one, validate="1:1", how="outer")
    assert not out.isna().any().any()
    out = out.reset_index()
    everyone = np.ones(len(t.sites), bool)
    for what in ("high", "low"):
        moved = np.stack([t.readings(rounds.MODE, what, d, everyone) for d in range(len(t.days))], axis=1)
        out["obs_" + what] = moved[out.site, out.day]
    out["volunteer"] = t.volunteer[out.site, out.day]
    return out.dropna().reset_index(drop=True)


def score(run, versions):
    t = rounds.Table(final=rounds.test_year(run))
    p = together(run, versions, t)
    winter, deep = t.season[p.day] == 0, np.load(basins.OUT)["depth"][p.site] >= basins.CLOSED_M
    truth = ~p.volunteer.values
    groups = {"all": truth, "basins in winter": truth & winter & deep, "other winter": truth & winter & ~deep,
              "basins, rest of the year": truth & ~winter & deep, "Uinta floor in winter": daily.basin_winter(t, p)}
    rows = []
    for g, use in groups.items():
        q = p[use]
        e = {(v, w): (q[f"{v}_{w}"] - q["obs_" + w]).values for v in versions for w in ("high", "low")}
        place = t.sites[["LATITUDE", "LONGITUDE"]].iloc[q.site].reset_index(drop=True)
        for v in versions:
            r = dict(run=run, where=g, version=v, stations=q.site.nunique(), n=len(q))
            for name, part in (("both", ("high", "low")), ("high", ("high",)), ("low", ("low",))):
                size = lambda m: np.sqrt(np.mean([e[m, w]**2 for w in part], axis=0))
                new, old = size(v), size(versions[0])
                r |= {name: np.sqrt(np.mean(new**2)), name + "_gain": np.sqrt(np.mean(old**2)) - np.sqrt(np.mean(new**2))}
                if v != versions[0]:
                    low, high = evaluate.bootstrap(place.assign(obs=0.0, m=new, b=old), "m", "b")
                    r |= {name + "_from": -high, name + "_to": -low}
            rows.append(r | dict(bias_high=e[v, "high"].mean(), bias_low=e[v, "low"].mean()))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / f"basin_rounds_{run}.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(score(sys.argv[1], sys.argv[2:]).to_string(index=False))
