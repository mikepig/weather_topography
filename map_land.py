"""Shape of the land and land cover for the 1-mile map: the same numbers as fine_land.py and land_cover.py, at millions of points.

A map cell (1 arc-minute, about 1 mile) holds 16 cells of the 450 m terrain. The model looks at the centre of each and takes the average.
Terrain tiles and land cover are streamed, about 11 GB. Only the results are kept, in data/rounds/map, one file per square degree.

python map_land.py [seconds] [workers]   start it again to go on
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numba
import numpy as np
import rasterio
import requests
from rasterio.windows import Window
from scipy import ndimage

import fine_land
import land_cover
import maps
from config import DAILY, ROUNDS
from download import RemoteFile
from terrain import Terrain

OUT = ROUNDS / "map"
SPOTS = tuple((i, j) for i in range(maps.CELLS) for j in range(maps.CELLS))  # row and column inside a map cell
SIZE = 2**fine_land.ZOOM * 256            # pixels of the terrain tiles around the world
PX, TOP, LEFT = 12000, 51, -126           # land cover: pixels per degree, and a corner north-west of the map
SHAPE = ([f"{k}_{r}m" for r in (150, 300, 600, 1200, 2500) for k in ("above_mean", "share_higher")]
         + [f"{k}_{r}m" for r in (600, 2500) for k in ("above_floor", "below_top")]
         + ["flat_1200m", "slope_150m", "down_north_150m", "down_east_150m"])
COVER = [f"{name}_{m}m" for m in land_cover.NEAR for name in land_cover.KINDS.values()]


@numba.njit
def reach(far, rest, step):
    """How many pixels of this size to go sideways, to stay within a distance. rest: distance already used the other way."""
    return int(np.sqrt(far**2 - rest**2) / step + 1e-9)


@numba.njit
def shape(z, row, col, m, clamp, out):
    """As fine_land.shape, for many points of one picture. m: pixel size at each point. clamp: no heights below the sea."""
    radii = np.array([150., 300., 600., 1200., 2500.])
    for p in range(len(row)):
        n, r0, c0 = int(radii[-1] / m[p]) + 1, row[p], col[p]
        sea = 0. if clamp[p] else -1e9
        here = max(z[r0, c0], sea)
        total, higher, count = np.zeros(5), np.zeros(5), np.zeros(5)
        floor, top = np.full(5, 1e9), np.full(5, -1e9)
        flat = d2 = ez = nz = 0.
        for i in range(-n, n + 1):
            done = -1  # each ring goes on where the smaller one ended
            for k in range(5):
                if abs(i * m[p]) > radii[k]:
                    continue
                w = reach(radii[k], i * m[p], m[p])
                for j in range(done + 1, w + 1):
                    for side in (j, -j):
                        h = z[r0 + i, c0 + side]
                        if np.isnan(h):  # hole in the terrain tiles
                            continue
                        h = max(h, sea) - here
                        count[k] += 1
                        total[k] += h
                        higher[k] += h > 1
                        floor[k], top[k] = min(floor[k], h), max(top[k], h)
                        flat += k <= 3 and abs(h) < 10
                        if k == 0:
                            d2, ez, nz = d2 + side**2, ez + side * h, nz - i * h
                        if j == 0:
                            break
                done = w
        for k in range(1, 5):  # rings to discs
            count[k] += count[k - 1]
            total[k] += total[k - 1]
            higher[k] += higher[k - 1]
            floor[k], top[k] = min(floor[k], floor[k - 1]), max(top[k], top[k - 1])
        for k in range(5):
            out[p, 2 * k], out[p, 2 * k + 1] = -total[k] / count[k], higher[k] / count[k]
        out[p, 10], out[p, 11], out[p, 12], out[p, 13] = -floor[2], top[2], -floor[4], top[4]
        east, north = ez / d2 / m[p], nz / d2 / m[p]  # plane through the closest pixels
        out[p, 14], out[p, 15], out[p, 16], out[p, 17], out[p, 18] = flat / count[3], np.hypot(east, north), -north, -east, here


@numba.njit
def cover(a, row, col, mx, my, kind, near, out):
    """As land_cover.one_tile: share of each kind within each distance. Pixels without data do not count.

    kind: number of the kind for each map code, -1 for the others. Running totals along each row make it fast.
    """
    kinds = kind.max() + 1
    sums = np.zeros((a.shape[0], a.shape[1] + 1, kinds + 1), np.uint16)  # the last one counts all pixels with data
    for r in range(a.shape[0]):
        for c in range(a.shape[1]):
            for n in range(kinds + 1):
                sums[r, c + 1, n] = sums[r, c, n]
            if a[r, c]:
                sums[r, c + 1, kinds] += 1
                if kind[a[r, c]] >= 0:
                    sums[r, c + 1, kind[a[r, c]]] += 1
    for p in range(len(row)):
        for k in range(len(near)):
            count = np.zeros(kinds + 1)
            h = int(near[k] / my)
            for i in range(-h, h + 1):
                w = reach(near[k], i * my, mx[p])
                for n in range(kinds + 1):
                    count[n] += sums[row[p] + i, col[p] + w + 1, n] - sums[row[p] + i, col[p] - w, n]
            for n in range(kinds):
                out[p, k * kinds + n] = count[n] / count[kinds] if count[kinds] else np.nan


def limits(land):
    """Lowest and highest 450 m terrain within about 3 km, and whether the sea is that close. Made once for each Terrain."""
    if not hasattr(land, "limits"):
        land.limits = (ndimage.minimum_filter(land.z, 15, mode="nearest"), ndimage.maximum_filter(land.z, 15, mode="nearest"),
                       ndimage.maximum_filter(land.ocean, 15, mode="nearest"))
    return land.limits


def wrong(land, z, x0, y0):
    """Pixels of a picture whose height cannot be true: far outside the 450 m terrain around them. x0, y0: first pixel of the picture."""
    lon = (np.arange(z.shape[1]) + x0 + .5) / SIZE * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (np.arange(z.shape[0]) + y0 + .5) / SIZE))))
    at = np.ix_(land.cell(np.full(len(lat), lon[0]), lat)[0], land.cell(lon, np.full(len(lon), lat[0]))[1])
    low, high, sea = (a[at] for a in limits(land))
    bad = np.isfinite(z) & ((z < -12000) | (z > high + 300) | (~sea & ((z < low - 300) | (z < -90))))  # the sea floor is allowed near the sea
    # Lone spikes and pits: shorter than 7 pixels (about 200 m) in every direction, more than 100 m high, and twice as high
    # as the land around them varies. Ridges and canyons are long, and most rock towers stand on slopes, so they stay.
    flat = np.clip(z, np.where(sea, 0, low - 300), high + 300)
    lines = [np.ones((1, 7), bool), np.ones((7, 1), bool), np.eye(7, dtype=bool), np.eye(7, dtype=bool)[::-1]]
    for sign in (1, -1):
        base = np.max([ndimage.grey_opening(sign * flat, footprint=f, mode="nearest") for f in lines], axis=0)
        relief = ndimage.maximum_filter(base, 9, mode="nearest") - ndimage.minimum_filter(base, 9, mode="nearest")
        bad |= np.isfinite(z) & (sign * flat - base > np.maximum(100, 2 * relief))
    return bad


def terrain_at(land, lon, lat, coast_km):
    """SHAPE and the height at each point. The points must be close together. land: the 450 m terrain."""
    m = 40075016.7 * np.cos(np.radians(lat)) / SIZE
    x = ((lon + 180) / 360 * SIZE).astype(int)
    y = ((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * SIZE).astype(int)
    n = int(np.ceil(fine_land.REACH / m.min()))
    x0, x1, y0, y1 = (x.min() - n) // 256, (x.max() + n) // 256, (y.min() - n) // 256, (y.max() + n) // 256
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))
    z = np.full(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.inf, "float32")  # a tile that was not read would stop the run
    need = {t for dx in (-n, 0, n) for dy in (-n, 0, n) for t in zip(((x + dx) // 256).tolist(), ((y + dy) // 256).tolist())}

    def put(t):
        i, j = t[1] - y0, t[0] - x0
        z[i * 256:(i + 1) * 256, j * 256:(j + 1) * 256] = fine_land.heights(session, *t)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(put, need))
    row, col = y - y0 * 256, x - x0 * 256
    hole = wrong(land, z, x0 * 256, y0 * 256)
    if hole.any():
        z[ndimage.binary_dilation(hole, iterations=3)] = np.nan  # the pixels beside a hole are wrong too
        near = ndimage.distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
        inside = np.isnan(z[row, col]).sum()
        row, col = near[:, row, col]  # a place in a hole moves to the closest pixel that has a height
        print(f"hole in the terrain: {hole.sum()} pixels near {lat.mean():.1f}, {lon.mean():.1f}, {inside} places moved", flush=True)
    out = np.empty((len(lon), len(SHAPE) + 1))
    shape(z, row, col, m, coast_km < 10, out)
    assert (out[:, 18] - out[:, 12]).min() > -100 and (out[:, 18] + out[:, 13]).max() < 4500  # as in fine_land.py
    return out


class LargeReads(RemoteFile):
    BLOCK = 2**22


def cover_at(lon, lat, reader=LargeReads):
    """COVER at each point. The points must be close together."""
    my = 111200 / PX
    mx = my * np.cos(np.radians(lat))
    row, col = (np.floor(v * PX + 1e-4).astype(int) for v in (TOP - lat, lon - LEFT))  # the small step settles ties
    h, w = int(np.ceil(land_cover.NEAR[-1] / my)) + 1, int(np.ceil(land_cover.NEAR[-1] / mx.min())) + 1
    r0, r1, c0, c1 = row.min() - h, row.max() + h + 1, col.min() - w, col.max() + w + 1
    a, side = np.zeros((r1 - r0, c1 - c0), "uint8"), 3 * PX
    for i in range(r0 // side, (r1 - 1) // side + 1):
        for j in range(c0 // side, (c1 - 1) // side + 1):
            url = land_cover.MAP.format("N", TOP - 3 * (i + 1), -(LEFT + 3 * j))
            if requests.head(url, timeout=60).status_code == 404:  # open sea
                continue
            top, low, left, right = max(r0, i * side), min(r1, (i + 1) * side), max(c0, j * side), min(c1, (j + 1) * side)
            with rasterio.open(url, opener=lambda u, mode="rb": land_cover.read_remote(u, mode, reader)) as f:
                a[top - r0:low - r0, left - c0:right - c0] = f.read(1, window=Window(left - j * side, top - i * side, right - left, low - top))
    out, kind = np.empty((len(lon), len(COVER))), np.full(256, -1)
    kind[list(land_cover.KINDS)] = range(len(land_cover.KINDS))
    for p in np.array_split(np.argsort(row), 1 + (r1 - r0) // 4000):  # in strips, to save memory
        top, part = row[p].min() - h, np.empty((len(p), len(COVER)))
        cover(a[top - r0:row[p].max() + h + 1 - r0], row[p] - top, col[p] - c0, mx[p], my, kind, np.array(land_cover.NEAR, float), part)
        out[p] = part
    return out


def map_cells(land):
    """Which map cells lie in the US, and their latitudes and longitudes. The borders come from a PRISM grid."""
    lat, lon, _ = maps.cells(land)
    return np.isfinite(maps.prism(min(DAILY.glob("prism_*.nc")), lat, lon)), lat, lon


def points(land, rows, cols, lat, lon, spots=SPOTS):
    """Places inside map cells where the model looks: centres of 450 m cells. One row per spot, one column per map cell."""
    i = np.searchsorted(land.lat, lat[0]) - maps.CELLS // 2 + maps.CELLS * rows
    j = np.searchsorted(land.lon, lon[0]) - maps.CELLS // 2 + maps.CELLS * cols
    a, b = (np.array(v)[:, None] for v in zip(*spots))
    return i + a, j + b


def pack(fine, kinds):
    """As whole numbers, to save space: heights to 0.1 m, shares and slopes to 0.0001."""
    a = fine * np.array([10 if "above" in k or "below" in k else 1e4 for k in SHAPE] + [10])
    a[:, 15:18] = np.clip(a[:, 15:18], -32000, 32000)  # cliffs: steeper than any station, so the trees see no difference
    a[:, -1] += 2000  # room for places below the sea
    assert np.abs(a[:, :-1]).max() < 32767 and 0 <= a[:, -1].min() and a[:, -1].max() < 65535
    return dict(shape=np.round(a[:, :-1]).astype("int16"), z=np.round(a[:, -1]).astype("uint16"),
                cover=np.round(np.where(np.isnan(kinds), -1, kinds) * 1e4).astype("int16"))


def unpack(f):
    """The columns of a land file, one value per place."""
    shape, kinds = f["shape"].astype("float32"), np.where(f["cover"] < 0, np.nan, f["cover"]).astype("float32")
    out = {k: shape[:, n] / (10 if "above" in k or "below" in k else 1e4) for n, k in enumerate(SHAPE)}
    return out | {k: kinds[:, n] / 1e4 for n, k in enumerate(COVER)} | dict(tile_z=f["z"].astype(float) / 10 - 200)


def one(job):
    (a, b), rows, cols, end = job
    if time.time() > end:
        return
    i, j = points(LAND, rows, cols, LAT, LON)
    lon, lat = LAND.lon[j].ravel(), LAND.lat[i].ravel()
    try:
        out = pack(terrain_at(LAND, lon, lat, LAND.coast_km[i, j].ravel()), cover_at(lon, lat))
    except AssertionError:  # the other squares go on. This one is missing at the end, which stops round_maps.py
        return print(f"IMPOSSIBLE VALUES in square {a}_{b}", flush=True)
    keep = OUT / f"land_{a}_{b}.tmp.npz"
    np.savez_compressed(keep, rows=rows.astype("int16"), cols=cols.astype("int16"), **out)
    keep.rename(OUT / f"land_{a}_{b}.npz")


def main(seconds=1e9, workers=2):
    global LAND, LAT, LON
    begin = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    LAND = Terrain()
    use, LAT, LON = map_cells(LAND)
    LAND.coast_km = LAND.coast()
    limits(LAND)
    rows, cols = np.nonzero(use)
    degree = rows // 60 * 1000 + cols // 60
    jobs = []
    for d in np.unique(degree):
        name = (int(d // 1000), int(d % 1000))
        if not (OUT / f"land_{name[0]}_{name[1]}.npz").exists():
            jobs.append((name, rows[degree == d], cols[degree == d], begin + seconds))
    with Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(one, jobs, chunksize=1), 1):
            if n % 10 == 0:
                print(f"{n} of {len(jobs)}, {time.time() - begin:.0f} s", flush=True)
    print(f"{len(list(OUT.glob('land_*_*.npz')))} of {len(np.unique(degree))} files, {use.sum()} map cells", flush=True)


if __name__ == "__main__":
    main(*map(float, sys.argv[1:2]), *map(int, sys.argv[2:3]))
