"""What covers the ground around each station: share of trees, buildings, water and so on.

Map: ESA WorldCover 2021, 10 m (doi:10.5281/zenodo.7254221). Only small windows are read.
Writes data/rounds/land_cover.csv
"""
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from config import DAILY, ROUNDS
from download import RemoteFile

MAP = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}{:02d}W{:03d}_Map.tif"
KINDS = {10: "trees", 20: "shrubs", 30: "grass", 40: "crops", 50: "buildings", 60: "bare", 80: "water"}
NEAR = (100, 300, 1000, 3000)  # m


class SmallReads(RemoteFile):
    BLOCK = 2**18


def read_remote(url, mode="rb", reader=SmallReads):
    if not url.startswith("https"):  # rasterio first tries a name that does not exist
        raise FileNotFoundError(url)
    return io.BufferedReader(reader(url), 2**16)


def one_tile(tile):
    """All stations in one 3 x 3 degree file."""
    (south, west), stations = tile
    out = []
    with rasterio.open(MAP.format("N", south, -west), opener=read_remote) as f:
        for r in stations.itertuples():
            row, col = f.index(r.LONGITUDE, r.LATITUDE)
            my = f.res[1] * 111200
            mx = my * np.cos(np.radians(r.LATITUDE))
            h, w = int(np.ceil(NEAR[-1] / my)), int(np.ceil(NEAR[-1] / mx))
            # A station near the edge of a file gets only the part inside it.
            top, left = max(row - h, 0), max(col - w, 0)
            a = f.read(1, window=Window(left, top, min(col + w + 1, f.width) - left, min(row + h + 1, f.height) - top))
            y, x = np.mgrid[:a.shape[0], :a.shape[1]]
            far = np.hypot((y + top - row) * my, (x + left - col) * mx)
            d = dict(STATION=r.STATION)
            for m in NEAR:
                k = a[(far <= m) & (a > 0)]
                d |= {f"{name}_{m}m": (k == code).mean() if len(k) else np.nan for code, name in KINDS.items()}
            out.append(d)
    return out


if __name__ == "__main__":
    ROUNDS.mkdir(exist_ok=True)
    s = pd.read_csv(DAILY / "table_stations.csv")
    tiles = list(s.groupby([(s.LATITUDE // 3 * 3).astype(int), (s.LONGITUDE // 3 * 3).astype(int)]))
    with ThreadPoolExecutor(8) as pool:
        d = pd.DataFrame([r for part in pool.map(one_tile, tiles) for r in part])
    s[["STATION"]].merge(d, validate="1:1").round(4).to_csv(ROUNDS / "land_cover.csv", index=False)
    print(len(d), "stations", len(tiles), "files")
