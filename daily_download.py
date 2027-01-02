"""Download daily station readings and daily NARR fields. Run download.py first.

Writes data/daily/stations.csv, station_terrain.csv, readings.nc and narr_<year>.nc
"""
import gzip
import io
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

import download
from config import AREA, DAILY, DAILY_YEARS, DATA

GHCN = "https://noaa-ghcn-pds.s3.amazonaws.com/"
NARR = download.NARR + "Dailies/"
SOUTH, NORTH, WEST, EAST = AREA
ELEMENTS = {"TMAX": 0.1, "TMIN": 0.1, "SNWD": 1.0}  # to deg C and mm
MONO = {"t2m": "air.2m", "snowc": "snowc", "snod": "snod", "u": "uwnd.10m", "v": "vwnd.10m", "dswrf": "dswrf",
        "dlwrf": "dlwrf", "tcdc": "tcdc", "hpbl": "hpbl", "rhum": "rhum.2m"}
LEVELS = {"t_lev": "air", "z_lev": "hgt"}
STEP = {"t2m": .01, "t_lev": .01, "z_lev": .25, "snowc": .001, "snod": .001, "u": .01, "v": .01, "dswrf": .1,
        "dlwrf": .1, "tcdc": .01, "hpbl": 1, "rhum": .01}  # values are stored rounded to this


def fetch(url, folder, tries=12):
    """Save a whole file. The NARR server is slow to answer and sometimes gives up, so be patient."""
    path = Path(folder) / url.replace("/", "_")[-80:]
    for attempt in range(tries):
        try:
            with requests.get(url, stream=True, timeout=(60, 300)) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for part in r.iter_content(2**22):
                        f.write(part)
                if path.stat().st_size == int(r.headers["Content-Length"]):
                    return path
        except requests.RequestException as err:
            print("  waiting:", str(err)[:110], flush=True)
        time.sleep(15)
    raise OSError(f"could not get {url}")


# --- stations -----------------------------------------------------------------------

def stations():
    """Every US station in the area that reports highs and lows, with its place and height."""
    get = lambda name: io.StringIO(requests.get(GHCN + name, timeout=600).text)
    inv = pd.read_fwf(get("ghcnd-inventory.txt"), colspecs=[(0, 11), (31, 35), (36, 40), (41, 45)],
                      names=["STATION", "element", "first", "last"])
    inv = inv[inv.element.isin(["TMAX", "TMIN"]) & (inv["first"] <= max(DAILY_YEARS)) & (inv["last"] >= min(DAILY_YEARS))]
    both = inv.groupby("STATION").element.nunique() == 2
    st = pd.read_fwf(get("ghcnd-stations.txt"), colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (41, 71)],
                     names=["STATION", "LATITUDE", "LONGITUDE", "ELEVATION", "NAME"])
    st = st[st.STATION.isin(both.index[both]) & st.STATION.str.startswith("US") & (st.ELEVATION > -999)
            & st.LATITUDE.between(SOUTH, NORTH) & st.LONGITUDE.between(WEST, EAST)]
    st.sort_values("STATION").to_csv(DAILY / "stations.csv", index=False)


def readings(wanted=DAILY_YEARS, path=DAILY / "readings.nc"):
    """Highs, lows, snow depth and reading hour, as reported. Values NOAA flagged as wrong are left out."""
    ids = pd.read_csv(DAILY / "stations.csv").STATION
    years = []
    for year in wanted:
        with tempfile.TemporaryDirectory() as tmp:
            parts = []
            with gzip.open(fetch(f"{GHCN}csv.gz/by_year/{year}.csv.gz", tmp)) as f:
                for c in pd.read_csv(f, header=0, names=["STATION", "date", "element", "value", "m", "flag", "s", "hour"],
                                     dtype=dict(STATION=str, date=str, element=str, m=str, flag=str, s=str, hour=str),
                                     chunksize=4_000_000):
                    parts.append(c[c.element.isin(ELEMENTS) & c.STATION.isin(ids) & c.flag.isna()])
        d = pd.concat(parts)
        assert not d.duplicated(["STATION", "date", "element"]).any()
        d["date"], d["value"] = pd.to_datetime(d.date), pd.to_numeric(d.value)
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        out = {}
        for name, scale in ELEMENTS.items():
            e = d[d.element == name]
            out[name] = e.pivot(index="STATION", columns="date", values="value").reindex(index=ids, columns=days) * scale
        out["HOUR"] = d[d.element == "TMAX"].assign(h=lambda q: pd.to_numeric(q.hour) // 100).pivot(
            index="STATION", columns="date", values="h").reindex(index=ids, columns=days)
        years.append(xr.Dataset({k: (("station", "time"), v.values.astype("float32")) for k, v in out.items()},
                                dict(station=ids.values.astype(str), time=days)))
        print("  readings", year, int(np.isfinite(years[-1].TMAX).sum()), flush=True)
    pack = {k: dict(zlib=True, dtype="int16", scale_factor=np.float32(ELEMENTS.get(k, 1)), _FillValue=-32768) for k in (*ELEMENTS, "HOUR")}
    xr.concat(years, "time").to_netcdf(path, encoding=pack)


def station_terrain():
    """30 m terrain height at each station. Heights already looked up by download.py are reused."""
    st = pd.read_csv(DAILY / "stations.csv")
    known = pd.read_csv(DATA / "station_terrain.csv").set_index("STATION").TERRAIN
    st["TERRAIN"] = st.STATION.map(known)
    new = st.TERRAIN.isna()
    st.loc[new, "TERRAIN"] = download.terrain_height(st[new])
    st[["STATION", "ELEVATION", "TERRAIN"]].round(1).to_csv(DAILY / "station_terrain.csv", index=False)


# --- NARR ---------------------------------------------------------------------------

def crop(url, var, tmp):
    """One field, cut to the same cells as the monthly file."""
    box = xr.open_dataset(DATA / "narr.nc")
    path = fetch(url, tmp)
    with xr.open_dataset(path) as ds:
        a = ds[var]
        if "level" in a.dims:
            a = a.sel(level=box.level)
        a = a.sel(x=box.x, y=box.y).load().drop_vars(["lat", "lon"], errors="ignore")
    path.unlink()
    return a


def narr(year, months=12):
    """All fields of one year. Days are UTC days, as NOAA made them. months: how many the grid covers so far."""
    jobs = [(k, f"{NARR}monolevel/{v}.{year}.nc", v.split(".")[0]) for k, v in MONO.items()]
    jobs += [(k, f"{NARR}pressure/{v}.{year}{m:02d}.nc", v) for k, v in LEVELS.items() for m in range(1, months + 1)]
    with tempfile.TemporaryDirectory() as tmp:
        def field(job):
            name, url, var = job
            keep = DAILY / "parts" / f"{name}_{url.split('.')[-2]}.nc"
            if not keep.exists():
                a = crop(url, var, tmp).rename(name)
                a.attrs, a.encoding = {}, {}
                a.to_netcdf(keep.with_suffix(".tmp"), engine="netcdf4")
                keep.with_suffix(".tmp").rename(keep)
                print("  NARR", name, keep.name, a.shape, flush=True)
            return name, keep
        with ThreadPoolExecutor(3) as pool:
            got = list(pool.map(field, jobs))
    out = xr.Dataset({k: xr.concat([xr.load_dataarray(p) for n, p in got if n == k], "time") for k in (*MONO, *LEVELS)})
    assert (out.time.values == pd.date_range(f"{year}-01-01", pd.Timestamp(year, months, 1) + pd.offsets.MonthEnd(0)).values).all()
    out["t2m"], out["t_lev"] = out.t2m - 273.15, out.t_lev - 273.15
    fixed = xr.load_dataset(DATA / "narr.nc")
    out["z_sfc"], out["lat"], out["lon"], out.attrs = fixed.z_sfc, fixed.lat, fixed.lon, fixed.attrs
    for v in out.variables.values():
        v.encoding, v.attrs = {}, {}
    pack = {k: dict(zlib=True, complevel=4, dtype="int16", scale_factor=np.float32(s), _FillValue=-32768) for k, s in STEP.items()}
    out.to_netcdf(DAILY / f"narr_{year}.nc", encoding=pack)
    for _, path in got:
        path.unlink()


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*multiple fill values.*")  # both mean missing
    (DAILY / "parts").mkdir(parents=True, exist_ok=True)
    for step, done in [(stations, "stations.csv"), (readings, "readings.nc"), (station_terrain, "station_terrain.csv")]:
        if not (DAILY / done).exists():
            print(step.__name__, "...", flush=True)
            download.patient(step, tries=3, wait=30)
    for year in DAILY_YEARS:
        if not (DAILY / f"narr_{year}.nc").exists():
            narr(year)
