"""Download hourly temperature, and the daily data of the later test years. Run daily_download.py first.

python hourly_download.py         all years but the last test year
python hourly_download.py 2026    the last test year, only after the model is chosen

Airports: NOAA GHCNh. Snow stations: USDA NRCS (AWDB).
Writes data/hourly/hours_<year>.nc, readings_<year>.nc, narr_3hourly_<year>.nc and data/daily/narr_<year>.nc
"""
import io
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import xarray as xr

import daily_download
import download
from config import DAILY, FINAL_TEST, HOURLY, HOURLY_TEST, HOURLY_YEARS, SECOND_TEST

GHCNH = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/"
USDA = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/"
MONTHS = {SECOND_TEST: 11}  # months of a year that NOAA's grid covers so far


def hourly(time, value, hours):
    """Highest and lowest reading in each UTC hour. Hour h holds readings from h:00 up to h+1:00."""
    i = np.floor((time - hours[0]) / pd.Timedelta("1h")).astype(int)
    ok = (i >= 0) & (i < len(hours)) & np.isfinite(value) & (np.abs(value) < 60)
    g = pd.Series(value[ok]).groupby(i[ok])
    return [q.reindex(range(len(hours))).values.astype("float32") for q in (g.max(), g.min())]


def airport(station, year, hours):
    """One airport. Readings NOAA flagged as wrong are left out."""
    def get(y):
        r = requests.get(f"{GHCNH}access/by-year/{y}/parquet/GHCNh_{station}_{y}.parquet", timeout=120)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return pd.read_parquet(io.BytesIO(r.content))
    k = download.patient(lambda: get(year))
    if k is None:
        return None
    ok = k.temperature_Quality_Code.astype(str).str.strip().isin(GOOD)
    k = k[ok]
    t = pd.DatetimeIndex(pd.to_datetime({q.lower(): k[q].astype(int) for q in ("Year", "Month", "Day", "Hour", "Minute")}))
    return hourly(t, pd.to_numeric(k.temperature, errors="coerce").values, hours)


# GHCNh quality codes for temperature that passed all checks (documentation, table 3), or no flag at all
GOOD = {"", "nan", "None", "0", "1", "4", "5", "9", "A", "I", "M", "P", "R", "U"}


def snow(triplets, zone, hours):
    """Snow stations. The time stamp is the local standard time of the network."""
    begin, end = hours[0] + pd.Timedelta(hours=min(zone)), hours[-1] + pd.Timedelta(hours=max(zone))

    def get():
        r = requests.get(USDA + "data", timeout=300, params=dict(
            stationTriplets=",".join(triplets), elements="TOBS", duration="HOURLY",
            beginDate=f"{begin:%Y-%m-%d %H:%M}", endDate=f"{end:%Y-%m-%d %H:%M}"))
        r.raise_for_status()
        return r.json()
    out = {}
    for one in download.patient(get):
        k = pd.DataFrame(one["data"][0]["values"])
        if len(k) and "value" in k:
            t = pd.DatetimeIndex(k.date) - pd.Timedelta(hours=zone[triplets.index(one["stationTriplet"])])
            out[one["stationTriplet"]] = hourly(t, (pd.to_numeric(k.value, errors="coerce").values - 32) / 1.8, hours)
    return out


def places():
    """Which of our stations have hourly readings, and their id at the source."""
    st = pd.read_csv(DAILY / "table_stations.csv")
    usda = pd.DataFrame(download.patient(lambda: requests.get(
        USDA + "stations", params=dict(stationTriplets="*:*:SNTL", activeOnly="false"), timeout=300).json()))
    rows = [(s, s, 0.0) for s in st.STATION if s.startswith("USW")]
    for s in st[st.STATION.str.startswith("USS")].itertuples():
        km = np.hypot((usda.latitude - s.LATITUDE) * 111.2, (usda.longitude - s.LONGITUDE) * 111.2 * np.cos(np.radians(s.LATITUDE)))
        i = km.idxmin()
        if km[i] < 1.5 and abs(usda.elevation[i] * 0.3048 - s.ELEVATION) < 60:
            rows.append((s.STATION, usda.stationTriplet[i], usda.dataTimeZone[i]))
    d = pd.DataFrame(rows, columns=["STATION", "id", "zone"])
    return d[~d.duplicated("id", keep=False)]


def hours_of(year, where):
    """Hourly highs and lows of one year, with a day to spare on both sides where the year before or after is there."""
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    got = {}
    air = where[where.STATION.str.startswith("USW")]
    with ThreadPoolExecutor(6) as pool:
        for s, v in zip(air.STATION, pool.map(lambda s: airport(s, year, hours), air.STATION)):
            if v is not None:
                got[s] = v
    print("  airports", year, len(got), flush=True)
    sn = where[where.STATION.str.startswith("USS")]
    for part in (sn.iloc[i:i + 5] for i in range(0, len(sn), 5)):
        back = dict(zip(part.id, part.STATION))
        got |= {back[k]: v for k, v in snow(part.id.tolist(), part.zone.tolist(), hours).items()}
        time.sleep(0.5)
    print("  with snow stations", year, len(got), flush=True)
    ids = sorted(got)
    ds = xr.Dataset({k: (("station", "hour"), np.stack([got[s][n] for s in ids])) for n, k in enumerate(("high", "low"))},
                    dict(station=ids, hour=hours))
    ds.to_netcdf(HOURLY / f"hours_{year}.nc", encoding={k: dict(
        zlib=True, complevel=4, dtype="int16", scale_factor=np.float32(0.1), _FillValue=-32768) for k in ds})


def narr_3hourly(year):
    """NARR 2 m temperature every 3 hours, for the grid's own highs and lows."""
    with tempfile.TemporaryDirectory() as tmp:
        a = daily_download.crop(f"{download.NARR}monolevel/air.2m.{year}.nc", "air", tmp).rename("t2m") - 273.15
    a.attrs, a.encoding = {}, {}
    a.to_netcdf(HOURLY / f"narr_3hourly_{year}.nc", encoding=dict(t2m=dict(
        zlib=True, complevel=4, dtype="int16", scale_factor=np.float32(0.01), _FillValue=-32768)))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*multiple fill values.*")
    HOURLY.mkdir(parents=True, exist_ok=True)
    (DAILY / "parts").mkdir(exist_ok=True)
    where = None
    last = sys.argv[1:] == [str(SECOND_TEST)]
    for year in (SECOND_TEST,) if last else (HOURLY_TEST, FINAL_TEST):
        if not (HOURLY / f"readings_{year}.nc").exists():
            daily_download.readings([year], HOURLY / f"readings_{year}.nc")
        if not (DAILY / f"narr_{year}.nc").exists():
            daily_download.narr(year, MONTHS.get(year, 12))
        if not (HOURLY / f"narr_3hourly_{year}.nc").exists():
            narr_3hourly(year)
    for year in (SECOND_TEST,) if last else (*HOURLY_YEARS, FINAL_TEST):
        if not (HOURLY / f"hours_{year}.nc").exists():
            where = places() if where is None else where
            hours_of(year, where)
