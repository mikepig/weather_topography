"""Download the real input data for the western US.

NARR      coarse NOAA grid, 32 km, monthly means: temperature, snow, wind, sunlight and more
ETOPO     NOAA terrain, 15 arc-seconds (about 450 m)
STATIONS  NOAA Global Summary of the Month, monthly mean temperature
TILES     30 m terrain height at each station, to check the station records
PRISM     fine reference grid, 800 m, for the test year only
"""
import io
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
from PIL import Image

from config import AREA, DATA, TEST_YEAR, YEARS

NARR = "https://downloads.psl.noaa.gov/Datasets/NARR/"
ETOPO = ("https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/15s/"
         "15s_surface_elev_netcdf/ETOPO_2022_v1_15s_{}_surface.nc")
PRISM = "https://services.nacse.org/prism/data/get/us/800m/tmean/"
GHCN = "https://noaa-ghcn-pds.s3.amazonaws.com/"
GSOM = "https://www.ncei.noaa.gov/access/services/data/v1"
TILES = "https://elevation-tiles-prod.s3.amazonaws.com/terrarium/"

SOUTH, NORTH, WEST, EAST = AREA
# Extra NARR fields that may explain trapped cold air.
EXTRA = ("snowc", "snod", "wspd.10m", "dswrf", "dlwrf", "tcdc", "hpbl", "rhum.2m")


class RemoteFile(io.RawIOBase):
    """Read parts of a file on the web, in large blocks, with timeouts and retries."""

    BLOCK = 2**24

    def __init__(self, url):
        self.url, self.pos, self.blocks = url, 0, {}
        r = requests.head(url, timeout=180)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])

    def _block(self, i):
        if i not in self.blocks:
            first, last = i * self.BLOCK, min((i + 1) * self.BLOCK, self.size) - 1
            for attempt in range(5):
                try:
                    r = requests.get(self.url, headers={"Range": f"bytes={first}-{last}"}, timeout=180)
                    r.raise_for_status()
                    if len(r.content) == last - first + 1:
                        break
                except requests.RequestException:
                    pass
                time.sleep(5)
            else:
                raise OSError(f"could not read {self.url}")
            self.blocks[i] = r.content
        return self.blocks[i]

    def readinto(self, buffer):
        i, start = divmod(self.pos, self.BLOCK)
        data = self._block(i)[start:start + len(buffer)] if self.pos < self.size else b""
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True


def patient(f, tries=10, wait=20):
    """Call f, and try again when a public server is down for a moment."""
    for attempt in range(tries):
        try:
            return f()
        except (OSError, RuntimeError) as err:  # RuntimeError: broken netCDF transfer
            print("  waiting:", str(err)[:150], flush=True)
            if attempt == tries - 1:
                raise
            time.sleep(wait)


def open_remote(url):
    """Open a remote netCDF file and read only the parts that are used."""
    return xr.open_dataset(io.BufferedReader(RemoteFile(url), 2**20), engine="h5netcdf")


def narr():
    period = slice(str(min(YEARS)), str(max(YEARS)))
    hgt = open_remote(NARR + "time_invariant/hgt.sfc.nc")
    lat, lon = hgt.lat.load(), hgt.lon.load()
    lon = lon.where(lon < 0, lon - 360)  # to degrees east, -180..180
    near = ((lat > SOUTH - 1.5) & (lat < NORTH + 1.5) & (lon > WEST - 1.5) & (lon < EAST + 1.5)).values
    iy, ix = np.where(near)
    box = dict(y=slice(iy.min(), iy.max() + 1), x=slice(ix.min(), ix.max() + 1))

    def field(job):
        name, path, var, sel = job
        ds = open_remote(NARR + path)
        a = ds[var].sel(time=period, **sel).isel(box).load()
        print("  NARR", name, a.shape, flush=True)
        return name, a.drop_vars(["lat", "lon"], errors="ignore"), ds.Lambert_Conformal.attrs

    jobs = [("t2m", "Monthlies/monolevel/air.2m.mon.mean.nc", "air", {}),
            ("t_lev", "Monthlies/pressure/air.mon.mean.nc", "air", dict(level=slice(1000, 500))),
            ("z_lev", "Monthlies/pressure/hgt.mon.mean.nc", "hgt", dict(level=slice(1000, 500)))]
    jobs += [(v.split(".")[0], f"Monthlies/monolevel/{v}.mon.mean.nc", v.split(".")[0], {}) for v in EXTRA]
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(field, jobs))
    out = xr.Dataset({name: a for name, a, _ in got})
    out["t2m"], out["t_lev"] = out.t2m - 273.15, out.t_lev - 273.15
    out["z_sfc"] = hgt.hgt.squeeze(drop=True).isel(box).drop_vars(["lat", "lon"], errors="ignore").load()
    out["lat"], out["lon"] = lat.isel(box), lon.isel(box)
    crs = got[0][2]
    out.attrs = {k: float(np.ravel(crs[k])[0]) for k in (
        "latitude_of_projection_origin", "longitude_of_central_meridian",
        "false_easting", "false_northing")}
    for v in out.variables.values():
        v.encoding, v.attrs = {}, {}
    out.to_netcdf(DATA / "narr.nc")


def etopo():
    """Terrain with a half-degree margin, so windows near the edge are complete."""
    rows = []
    for top in (45, 60):
        row = []
        for left in (135, 120, 105):
            def piece(i=None):
                with xr.open_dataset(ETOPO.format(f"N{top}W{left}")) as ds:
                    z = ds.z.sel(lat=slice(SOUTH - .5, NORTH + .5), lon=slice(WEST - .5, EAST + .5))
                    return z.sizes["lat"] if i is None else z.isel(lat=slice(i, i + 600)).load()
            parts = [patient(lambda: piece(i)) for i in range(0, patient(piece), 600)]
            row.append(xr.concat(parts, "lat"))
            print("  ETOPO", top, left, row[-1].shape, flush=True)
        rows.append(xr.concat(row, "lon"))
    z = xr.concat(rows, "lat").astype("float32").rename("z")
    z.encoding = {}
    z.to_netcdf(DATA / "etopo.nc", encoding={"z": dict(zlib=True, complevel=4)})


def stations():
    inv = pd.read_fwf(io.StringIO(requests.get(GHCN + "ghcnd-inventory.txt", timeout=600).text),
                      colspecs=[(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)],
                      names=["id", "lat", "lon", "element", "first", "last"])
    inv = inv[inv.id.str.startswith("US") & inv.element.isin(["TMAX", "TMIN"])
              & inv.lat.between(SOUTH, NORTH) & inv.lon.between(WEST, EAST)
              & (inv["first"] <= max(YEARS)) & (inv["last"] >= min(YEARS))]
    ids = sorted(inv[inv.groupby("id").element.transform("nunique") == 2].id.unique())

    def batch(i):
        for attempt in range(5):
            try:
                r = requests.get(GSOM, timeout=300, params=dict(
                    dataset="global-summary-of-the-month", stations=",".join(ids[i:i + 40]),
                    startDate=f"{min(YEARS)}-01-01", endDate=f"{max(YEARS)}-12-31", dataTypes="TMAX,TMIN,TAVG",
                    includeStationLocation=1, units="metric", format="csv"))
                r.raise_for_status()
                return pd.read_csv(io.StringIO(r.text)) if r.text.strip() else None
            except requests.RequestException:
                time.sleep(10)
        raise OSError("station service kept failing")

    with ThreadPoolExecutor(4) as pool:
        st = pd.concat([p for p in pool.map(batch, range(0, len(ids), 40)) if p is not None])
    st.to_csv(DATA / "stations.csv", index=False)


def terrain_height(places, zoom=12):
    """Height at each place from public 30 m tiles."""
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))

    def height(row):
        n = 2**zoom * 256  # pixels around the world
        x = (row.LONGITUDE + 180) / 360 * n
        y = (1 - np.arcsinh(np.tan(np.radians(row.LATITUDE))) / np.pi) / 2 * n

        def get():
            r = session.get(f"{TILES}{zoom}/{int(x // 256)}/{int(y // 256)}.png", timeout=60)
            r.raise_for_status()
            return r.content
        red, green, blue = Image.open(io.BytesIO(patient(get))).convert("RGB").getpixel((int(x % 256), int(y % 256)))
        return red * 256 + green + blue / 256 - 32768

    with ThreadPoolExecutor(12) as pool:
        return list(pool.map(height, places.itertuples()))


def station_terrain():
    """Terrain height at each station, to catch wrong station records."""
    st = pd.read_csv(DATA / "stations.csv").drop_duplicates("STATION")
    st["TERRAIN"] = terrain_height(st)
    st[["STATION", "ELEVATION", "TERRAIN"]].round(1).to_csv(DATA / "station_terrain.csv", index=False)


def prism():
    """Each month is a 50 MB file for the whole US. Crop it, then delete it.

    PRISM allows two downloads of the same file per day.
    """
    for month in range(1, 13):
        done = DATA / f"prism_{TEST_YEAR}{month:02d}.nc"
        if not done.exists():
            r = requests.get(f"{PRISM}{TEST_YEAR}{month:02d}", timeout=600)
            r.raise_for_status()
            stem = f"prism_tmean_us_30s_{TEST_YEAR}{month:02d}"
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "p.zip")
                with open(path, "wb") as f:
                    f.write(r.content)
                with rasterio.open(f"zip://{path}!{stem}.tif") as src:
                    win = src.window(WEST - .05, SOUTH - .05, EAST + .05, NORTH + .05).round_offsets().round_lengths()
                    a = src.read(1, window=win, masked=True).filled(np.nan).astype("float32")
                    t = src.window_transform(win)
                    lon = t.c + t.a * (np.arange(a.shape[1]) + 0.5)
                    lat = t.f + t.e * (np.arange(a.shape[0]) + 0.5)
            da = xr.DataArray(a, dict(lat=lat, lon=lon), ("lat", "lon"), name="tmean").sortby("lat")
            da.to_netcdf(done, encoding={"tmean": dict(zlib=True, complevel=4)})
            print("  PRISM", month, a.shape, flush=True)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    for step, done in [(stations, "stations.csv"), (station_terrain, "station_terrain.csv"), (etopo, "etopo.nc"),
                       (narr, "narr.nc"), (prism, f"prism_{TEST_YEAR}12.nc")]:
        if (DATA / done).exists():
            print(step.__name__, "already there")
            continue
        print(step.__name__, "...", flush=True)
        patient(step, tries=3, wait=30)
