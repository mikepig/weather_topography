"""Shape of the land within 2.5 km of each station, from 30 m elevation tiles. The 450 m terrain is too coarse for this.

Writes data/rounds/fine_land.csv. About 7,000 small tiles are read and not kept.
"""
import io
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from PIL import Image

from config import DAILY, ROUNDS
from download import TILES, patient

ZOOM, REACH = 12, 2500  # m


def heights(session, x, y):
    def get():
        r = session.get(f"{TILES}{ZOOM}/{x}/{y}.png", timeout=60)
        r.raise_for_status()
        return r.content
    a = np.asarray(Image.open(io.BytesIO(patient(get))).convert("RGB")).astype("float32")
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def shape(z, m):
    """z: heights around the station, which is in the middle. m: size of a cell in metres."""
    n = len(z) // 2
    here = z[n, n]
    assert z.min() > -100 and z.max() < 4500  # Death Valley and the highest peak of the West
    north, east = np.mgrid[n:-n - 1:-1, -n:n + 1] * m
    far = np.hypot(north, east)
    out = {}
    for r in (150, 300, 600, 1200, 2500):
        a = z[far <= r]
        out |= {f"above_mean_{r}m": here - a.mean(), f"share_higher_{r}m": (a > here + 1).mean()}
    for r in (600, 2500):
        a = z[far <= r]
        out |= {f"above_floor_{r}m": here - a.min(), f"below_top_{r}m": a.max() - here}
    a = z[far <= 1200]
    out["flat_1200m"] = (np.abs(a - here) < 10).mean()
    near = far <= 150  # slope of the plane through the closest cells
    g = np.linalg.lstsq(np.c_[np.ones(near.sum()), east[near], north[near]], z[near], rcond=None)[0]
    steep = np.hypot(g[1], g[2])
    return out | dict(slope_150m=steep, down_north_150m=-g[2], down_east_150m=-g[1])


if __name__ == "__main__":
    ROUNDS.mkdir(exist_ok=True)
    s = pd.read_csv(DAILY / "table_stations.csv")
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=12))
    tile = lru_cache(400)(lambda x, y: heights(session, x, y))

    def one(r):
        size = 2**ZOOM * 256
        m = 40075016.7 * np.cos(np.radians(r.LATITUDE)) / size
        x = int((r.LONGITUDE + 180) / 360 * size)
        y = int((1 - np.arcsinh(np.tan(np.radians(r.LATITUDE))) / np.pi) / 2 * size)
        n = int(np.ceil(REACH / m))
        x0, y0, x1, y1 = (x - n) // 256, (y - n) // 256, (x + n) // 256, (y + n) // 256
        z = np.block([[tile(i, j) for i in range(x0, x1 + 1)] for j in range(y0, y1 + 1)])
        if r.coast_km < 10:
            z = np.maximum(z, 0)  # sea level, not the sea floor
        a, b = y - y0 * 256, x - x0 * 256
        return dict(STATION=r.STATION, tile_z=z[a, b]) | shape(z[a - n:a + n + 1, b - n:b + n + 1], m)

    with ThreadPoolExecutor(12) as pool:
        d = pd.DataFrame(pool.map(one, s.sort_values("LATITUDE").itertuples()))
    d = s[["STATION"]].merge(d, validate="1:1")
    d.round(4).to_csv(ROUNDS / "fine_land.csv", index=False)
    print(len(d), "stations")
