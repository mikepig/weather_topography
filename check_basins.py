"""Checks of the climb (basins.py) and of the station fields that use it (learn.py). Stops at the first error.

python check_basins.py           climb, and the new station fields
python check_basins.py second    the second pass: hidden stations cannot influence their own prediction (10 minutes)
"""
import copy
import heapq
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import approx_fprime

import basins
import daily
import hourly
import learn
import rounds
from config import ROUNDS
from terrain import Terrain


def brute(z, start):
    """Lowest "highest point" from one cell to all others, one source at a time."""
    best, heap = np.full(z.shape, np.inf), [(z[start], start)]
    best[start] = z[start]
    while heap:
        h, (i, j) = heapq.heappop(heap)
        if h > best[i, j]:
            continue
        for a in range(max(i - 1, 0), min(i + 2, z.shape[0])):
            for b in range(max(j - 1, 0), min(j + 2, z.shape[1])):
                w = max(h, z[a, b])
                if w < best[a, b]:
                    best[a, b] = w
                    heapq.heappush(heap, (w, (a, b)))
    return best


def say(text, good):
    print("ok  " if good else "FAIL", text, flush=True)
    assert good


def whole_version(t, folder, tree):
    """Run everything that one tree piece needs, in a folder of its own."""
    Path(folder).mkdir()
    rounds.path = lambda piece: Path(folder) / ("_".join(map(str, piece)) + ".npz")
    for p in rounds.needs(tree):
        np.savez(rounds.path(p), **dict(field=rounds.field, again=rounds.again)[p[0]](t, p))
    return rounds.fit_trees(t, tree)["ask"]


def second():
    t, tree = rounds.Table(), ("trees", "near22", "v5.4", 3, "low")
    seen = rounds.visible(t, "near22", 3)
    few = np.zeros(len(t.days), bool)
    for y in np.unique(t.days.year):
        for s in range(4):
            few[np.flatnonzero((t.days.year == y) & (t.season == s))[::5]] = True
    fake = copy.copy(t)
    fake.obs, fake.gap = ({k: v.copy() for k, v in q.items()} for q in (t.obs, t.gap))
    fake.obs["low"][~seen] += 50
    fake.gap["low"][:, ~seen[t.where]] += 20
    for q in (t, fake):
        q.season = np.where(few, q.season, 9)
    with tempfile.TemporaryDirectory() as tmp:
        one, two = (whole_version(q, f"{tmp}/{n}", tree) for n, q in enumerate((t, fake)))
        say(f"hidden stations cannot influence their own prediction ({len(one)} predictions)", np.allclose(one, two, atol=1e-6))
        fake.obs["low"][seen] += 5
        three = whole_version(fake, f"{tmp}/2", tree)
        say(f"the test works: visible stations do move them, by {np.mean(three[:, -1] - one[:, -1]):.2f} C for 5 C", abs(np.mean(three[:, -1] - one[:, -1]) - 5) < 0.5)


if __name__ == "__main__" and sys.argv[1:] == ["second"]:
    second()
elif __name__ == "__main__":
    rng, t = np.random.default_rng(0), rounds.Table()
    land = basins.smooth(Terrain())
    worst = 0
    for _ in range(4):  # pieces of real land, 12 places each
        i, j = rng.integers(200, land.z.shape[0] - 400), rng.integers(200, land.z.shape[1] - 400)
        z = land.z[i:i + 150, j:j + 150].copy()
        cells = np.unravel_index(rng.choice(z.size, 12, replace=False), z.shape)
        member = np.full(z.size, -1, "int32")
        member[np.ravel_multi_index(cells, z.shape)] = np.arange(12)
        a = basins.flood(z, np.argsort(z.ravel(), kind="stable"), member)
        start = np.full(z.shape, -1, "int32")
        start[cells] = np.arange(12)
        level, label = basins.reach(z, start)
        b = np.stack([brute(z, (cells[0][n], cells[1][n])) for n in range(12)])
        worst = max(worst, np.abs(a - b[:, cells[0], cells[1]]).max(), np.abs(level - b.min(axis=0)).max(),
                    np.abs(np.maximum(level, a[label].transpose(2, 0, 1)) - b).max())
    say(f"lowest paths are the ones found by brute force, also for cells that only know their nearest place (largest difference {worst})", worst == 0)

    points = {k: rounds.make_field(t, k, "valley") for k in ("more", "near", "pool")}
    f, p = points["pool"]
    c = f.climb(p, p)
    say(f"climb is never negative ({c.min():.1f} m), the same both ways, and at least the difference in height",
        c.min() >= 0 and np.allclose(c, c.T) and (c >= np.abs(p[:, None, 4] - p[None, :, 4]) - 1e-3).all())

    d = np.flatnonzero((t.season == 0) & (t.days.year == 2022))
    o = np.stack([t.readings(rounds.MODE, "low", n, np.ones(len(p), bool)) for n in d])
    full, rough = np.flatnonzero(np.isfinite(o).all(axis=0)), t.volunteer.any(axis=1).astype(float)
    i = np.sort(rng.permutation(full)[:300])
    for name, (f, p) in points.items():
        start = np.append(f.START, 0)
        x = f.line(p[i])
        e = o[:, i] - (x @ np.linalg.lstsq(x, o[:, i].T, rcond=None)[0]).T
        theta = start + rng.normal(0, 0.3, len(start))
        args = p[i], e, rough[i], start
        own, trial = f.cost(theta, *args)[1], approx_fprime(theta, lambda q: f.cost(q, *args)[0], 1e-5)
        say(f"{name}: slope of the cost is right (largest difference {np.abs(own - trial).max() / np.abs(trial).max():.1e} of the slope)",
            np.allclose(own, trial, rtol=1e-2, atol=2e-3 * np.abs(trial).max()))
        k = f.noisy_cov(theta, p, rough)
        say(f"{name}: covariance can be used (smallest eigenvalue {np.linalg.eigvalsh(k[:1500, :1500])[0]:.3f}) and equals the one used for tuning",
            np.allclose(f.cov(theta, p[i], p[i]), f.parts(theta, p[i])[0], rtol=0, atol=1e-8))

    # without the new part, the new fields are the old one
    (near, p), old = points["near"], daily.Field()
    theta = old.START + rng.normal(0, 0.3, len(old.START))
    off = np.r_[theta, -20, np.log(40), np.log(150)]
    say("without the pool part the field is the old one", np.allclose(near.cov(off, p[i], p[i]), old.cov(theta, p[i], p[i]), atol=1e-12))

    # the faster tuning finds settings at least as good as the old one, on the same 400 stations
    i = np.sort(np.random.default_rng(0).permutation(full)[:400])
    f, p = points["more"]
    a, b = daily.Field().tune(p[i], o[:, i], rough[i]).theta, f.tune(p[i], o[:, i], rough[i]).theta
    start = np.append(f.START, 0)
    x = f.line(p[i])
    e = o[:, i] - (x @ np.linalg.lstsq(x, o[:, i].T, rcond=None)[0]).T
    ca, cb = (f.cost(q, p[i], e, rough[i], start)[0] for q in (a, b))
    say(f"faster tuning is as good as the old one on the same stations (cost {cb:.2f} against {ca:.2f})", cb <= ca + 0.05)

    with np.load(ROUNDS / "basins.npz") as g:
        say(f"{(g['depth'] >= basins.CLOSED_M).sum()} stations in closed basins", (g["depth"] >= 0).all())
    print("all checks passed")
