"""Download the real input data and keep only the study regions.

NARR      coarse NOAA grid, 32 km, monthly mean 2 m and pressure-level temperature
ETOPO     NOAA terrain, 1 arc-minute (about 1 mile). This is the target grid.
PRISM     fine reference grid, 800 m, monthly mean temperature
STATIONS  NOAA Global Summary of the Month, monthly mean temperature
"""
import io
import os
import tempfile
import time

import fsspec
import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr

from config import DATA, REGIONS, YEAR

NARR = "https://downloads.psl.noaa.gov/Datasets/NARR/"
ETOPO = ("https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/60s/"
         "60s_surface_elev_netcdf/ETOPO_2022_v1_60s_N90W180_surface.nc")
PRISM = "https://services.nacse.org/prism/data/get/us/800m/tmean/"
GHCN = "https://noaa-ghcn-pds.s3.amazonaws.com/"
GSOM = "https://www.ncei.noaa.gov/access/services/data/v1"


def open_remote(url):
    """Open a remote netCDF file and read only the parts that are used."""
    fs = fsspec.filesystem("https", client_kwargs={"trust_env": True})
    return xr.open_dataset(fs.open(url, block_size=2**20), engine="h5netcdf")


def narr():
    year = str(YEAR)
    hgt = open_remote(NARR + "time_invariant/hgt.sfc.nc")
    lat, lon = hgt.lat.load(), hgt.lon.load()
    lon = lon.where(lon < 0, lon - 360)  # to degrees east, -180..180
    s, n, w, e = (f(r[i] for r in REGIONS.values()) for i, f in enumerate((min, max, min, max)))
    near = ((lat > s - 1.5) & (lat < n + 1.5) & (lon > w - 1.5) & (lon < e + 1.5)).values
    iy, ix = np.where(near)
    box = dict(y=slice(iy.min(), iy.max() + 1), x=slice(ix.min(), ix.max() + 1))

    t2m = open_remote(NARR + "Monthlies/monolevel/air.2m.mon.mean.nc")
    tp = open_remote(NARR + "Monthlies/pressure/air.mon.mean.nc")
    zp = open_remote(NARR + "Monthlies/pressure/hgt.mon.mean.nc")
    out = xr.Dataset({
        "t2m": t2m.air.sel(time=year).isel(box) - 273.15,
        "t_lev": tp.air.sel(time=year, level=slice(1000, 500)).isel(box) - 273.15,
        "z_lev": zp.hgt.sel(time=year, level=slice(1000, 500)).isel(box),
        "z_sfc": hgt.hgt.squeeze(drop=True).isel(box),
    }).load()
    out = out.drop_vars(["lat", "lon"], errors="ignore")
    out["lat"], out["lon"] = lat.isel(box), lon.isel(box)
    out["month"] = ("time", out.time.dt.month.values)
    crs = t2m.Lambert_Conformal.attrs
    out.attrs = {k: float(np.ravel(crs[k])[0]) for k in (
        "latitude_of_projection_origin", "longitude_of_central_meridian",
        "false_easting", "false_northing")}
    for v in out.variables.values():
        v.encoding, v.attrs = {}, {}
    out.to_netcdf(DATA / "narr.nc")


def etopo():
    z = xr.open_dataset(ETOPO).z
    for name, (s, n, w, e) in REGIONS.items():
        z.sel(lat=slice(s, n), lon=slice(w, e)).load().to_netcdf(DATA / f"etopo_{name}.nc")


def prism():
    """Each month is a 50 MB file for the whole US. Crop it, then delete it."""
    crops = {name: [] for name in REGIONS}
    for month in range(1, 13):
        r = requests.get(f"{PRISM}{YEAR}{month:02d}", timeout=600)
        r.raise_for_status()
        stem = f"prism_tmean_us_30s_{YEAR}{month:02d}"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.zip")
            with open(path, "wb") as f:
                f.write(r.content)
            with rasterio.open(f"zip://{path}!{stem}.tif") as src:
                for name, (s, n, w, e) in REGIONS.items():
                    win = src.window(w - 0.05, s - 0.05, e + 0.05, n + 0.05).round_offsets().round_lengths()
                    a = src.read(1, window=win, masked=True).filled(np.nan)
                    t = src.window_transform(win)
                    lon = t.c + t.a * (np.arange(a.shape[1]) + 0.5)
                    lat = t.f + t.e * (np.arange(a.shape[0]) + 0.5)
                    crops[name].append(xr.DataArray(a, dict(lat=lat, lon=lon), ("lat", "lon")))
        print("PRISM", month, flush=True)
    for name, months in crops.items():
        da = xr.concat(months, pd.Index(range(1, 13), name="month")).sortby("lat")
        da.rename("tmean").to_netcdf(DATA / f"prism_{name}.nc")


def stations():
    inv = pd.read_fwf(io.StringIO(requests.get(GHCN + "ghcnd-inventory.txt", timeout=600).text),
                      colspecs=[(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)],
                      names=["id", "lat", "lon", "element", "first", "last"])
    inv = inv[inv.element.isin(["TMAX", "TMIN"]) & (inv["first"] <= YEAR) & (inv["last"] >= YEAR)]
    inv = inv[inv.groupby("id").element.transform("nunique") == 2].drop_duplicates("id")
    parts = []
    for name, (s, n, w, e) in REGIONS.items():
        ids = inv[inv.lat.between(s, n) & inv.lon.between(w, e)].id.tolist()
        for i in range(0, len(ids), 40):
            r = requests.get(GSOM, timeout=600, params=dict(
                dataset="global-summary-of-the-month", stations=",".join(ids[i:i + 40]),
                startDate=f"{YEAR}-01-01", endDate=f"{YEAR}-12-31", dataTypes="TMAX,TMIN,TAVG",
                includeStationLocation=1, includeAttributes=1, units="metric", format="csv"))
            r.raise_for_status()
            parts.append(pd.read_csv(io.StringIO(r.text)).assign(region=name))
    pd.concat(parts).to_csv(DATA / "stations.csv", index=False)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for step, done in [(stations, "stations.csv"), (etopo, f"etopo_{list(REGIONS)[-1]}.nc"),
                       (narr, "narr.nc"), (prism, f"prism_{list(REGIONS)[-1]}.nc")]:
        if (DATA / done).exists():
            print(step.__name__, "already there")
            continue
        for attempt in range(3):  # the public servers sometimes fail for a moment
            print(step.__name__, "...", flush=True)
            try:
                step()
                break
            except OSError as err:
                print(" failed:", str(err)[:200], flush=True)
                if attempt == 2:
                    raise
                time.sleep(30)
