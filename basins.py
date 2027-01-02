"""Which places share their cold air? Two places do if no high ground lies between them.

The land is smoothed over 10 km first. Without that, the lowest path slips out of a basin through a narrow river canyon,
which cold air from a basin of 100 km cannot do: Roosevelt (Uinta Basin) and Grand Junction would be only 59 m of climb apart.

Climb between two places: take the path that stays lowest. Climb = metres up from the first place to the highest point of that path,
plus metres up from the second place to the same point. Two places on one basin floor: almost 0. One on each side of a ridge: large.
On a slope without a dip it is simply the difference in height.
Others have used distances that grow with terrain in between: Frei 2014 (doi:10.1002/joc.3786), Hiebl and Frei 2016 (doi:10.1007/s00704-015-1411-4).

python basins.py     for all stations: highest point of the lowest path between every two, and how deep each lies in a closed basin. Made once
"""
import heapq

import numba
import numpy as np
import pandas as pd

from config import DAILY, ROUNDS
from terrain import Terrain

OUT = ROUNDS / "basins.npz"
SMOOTH_KM = 10
CLOSED_M = 100  # a place is in a closed basin if it lies this far below the lowest way out


@numba.njit
def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@numba.njit
def flood(z, order, member):
    """Fill the land with water from the lowest cell up. Two places are joined when the water reaches their lowest pass.

    z: heights, one long row per map row. order: cells from low to high. member: number of the place in a cell, or -1 (at most one per cell).
    Returns the height at which every two places are joined.
    """
    rows, cols = z.shape
    flat, n = z.ravel(), member.max() + 1
    parent, wet = np.arange(flat.size), np.zeros(flat.size, np.bool_)
    first, last, after = np.full(flat.size, -1), np.full(flat.size, -1), np.full(n, -1)  # places in each pool, as linked lists
    out = np.full((n, n), np.nan, np.float32)
    for c in order:
        wet[c] = True
        m = member[c]
        if m >= 0:
            first[c] = last[c] = m
            out[m, m] = flat[c]
        i, j = c // cols, c % cols
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if (di or dj) and 0 <= i + di < rows and 0 <= j + dj < cols:
                    b = (i + di) * cols + j + dj
                    if not wet[b]:
                        continue
                    p, q = find(parent, c), find(parent, b)
                    if p == q:
                        continue
                    s = first[p]
                    while s >= 0:  # every place of one pool meets every place of the other
                        t = first[q]
                        while t >= 0:
                            out[s, t] = out[t, s] = flat[c]
                            t = after[t]
                        s = after[s]
                    parent[q] = p
                    if first[q] >= 0:
                        if first[p] < 0:
                            first[p] = first[q]
                        else:
                            after[last[p]] = first[q]
                        last[p] = last[q]
    return out


def passes(land, lon, lat):
    """Highest point (m) of the lowest path between every two places. On the diagonal: the height of the place's own cell."""
    cell = np.ravel_multi_index(land.cell(lon, lat), land.z.shape)
    own, place = np.unique(cell, return_inverse=True)  # places in the same cell of 450 m count as one
    member = np.full(land.z.size, -1, "int32")
    member[own] = np.arange(len(own))
    a = flood(land.z.astype("float32"), np.argsort(land.z.ravel(), kind="stable"), member)
    assert np.isfinite(a).all()
    return a[np.ix_(place, place)]


@numba.njit
def reach(z, start):
    """Flood from many cells at once. start: number of the source in a cell, or -1.

    Returns for every cell the lowest "highest point" on the way to any source, and the number of that source.
    """
    rows, cols = z.shape
    level, label = np.full(z.shape, np.inf, np.float32), np.full(z.shape, -1, np.int32)
    heap = [(np.float32(0), 0, 0)][:0]
    for i in range(rows):
        for j in range(cols):
            if start[i, j] >= 0:
                level[i, j], label[i, j] = z[i, j], start[i, j]
                heap.append((z[i, j], i, j))
    heapq.heapify(heap)
    while heap:
        h, i, j = heapq.heappop(heap)
        if h > level[i, j]:
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if 0 <= a < rows and 0 <= b < cols:
                    w = max(h, z[a, b])
                    if w < level[a, b]:
                        level[a, b], label[a, b] = w, label[i, j]
                        heapq.heappush(heap, (w, a, b))
    return level, label


def smooth(land):
    """The same land, averaged over 10 km."""
    out = Terrain()
    out.z = np.asarray(land.window(land.z, SMOOTH_KM), "float32")
    return out


def depth(land):
    """How far each cell lies below the lowest way out to the sea or to the edge of the map. Zero on open land. land: smoothed."""
    out = np.full(land.z.shape, -1, "int32")
    out[[0, -1]], out[:, [0, -1]], out[land.ocean] = 0, 0, 0
    return reach(land.z, out)[0] - land.z


def climb(top, low_a, low_b):
    """Metres up from both places to the highest point between them."""
    return 2 * top - low_a[:, None] - low_b[None, :]


def stations_joined():
    """The three columns that learn.PoolField wants for the stations: smoothed height, the same again, own number."""
    low = np.diag(np.load(OUT)["top"]).astype(float)
    return np.c_[low, low, np.arange(len(low))]


class Joined:
    """The same three columns for any place: smoothed height, height at which it meets the first station, number of that station."""

    def __init__(self, land, sites):
        self.land = smooth(land)
        start = np.full(land.z.shape, -1, "int32")
        start[land.cell(sites.LONGITUDE.values, sites.LATITUDE.values)] = np.arange(len(sites))
        self.level, self.label = reach(self.land.z, start)

    def __call__(self, lon, lat):
        return np.column_stack([self.land.pick(a, lon, lat) for a in (self.land.z, self.level, self.label)])


def main():
    s, land = pd.read_csv(DAILY / "table_stations.csv"), smooth(Terrain())
    lon, lat = s.LONGITUDE.values, s.LATITUDE.values
    top, deep = passes(land, lon, lat), land.pick(depth(land), lon, lat)
    np.savez_compressed(OUT, top=top, depth=deep.astype("float32"))
    print(len(s), "stations,", (deep >= CLOSED_M).sum(), f"in closed basins at least {CLOSED_M} m deep", flush=True)


if __name__ == "__main__":
    main()
