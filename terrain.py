"""Describe the shape of the land around a point: valley, slope or summit."""
import numpy as np
import xarray as xr
from scipy import ndimage

from config import DATA

KM_PER_DEGREE = 111.2


class Terrain:
    def __init__(self, path=DATA / "etopo.nc"):
        dem = xr.load_dataarray(path)
        self.z = dem.values.astype("float32")
        self.lat, self.lon = dem.lat.values, dem.lon.values
        self.km = abs(self.lat[1] - self.lat[0]) * KM_PER_DEGREE  # north-south cell size
        self.km_x = self.km * np.cos(np.radians(self.lat))        # east-west cell size, by row
        water, _ = ndimage.label(self.z <= 0)
        self.ocean = water == np.bincount(water[:, 0][water[:, 0] > 0]).argmax()  # touches the west edge
        self.z[self.ocean] = 0  # sea level, not sea floor

    def window(self, a, km, how="mean"):
        """Mean, max or min over a square window. East-west cell counts change with latitude."""
        f = {"mean": ndimage.uniform_filter1d, "max": ndimage.maximum_filter1d, "min": ndimage.minimum_filter1d}[how]
        a = f(a, 2 * round(km / self.km / 2) + 1, axis=0, mode="nearest")
        width = 2 * np.round(km / self.km_x / 2).astype(int) + 1
        out = np.empty_like(a)
        for n in np.unique(width):
            out[width == n] = f(a[width == n], n, axis=1, mode="nearest")
        return out

    def cell(self, lon, lat):
        """Row and column of the cell that holds each point."""
        return (np.clip(np.round((lat - self.lat[0]) / (self.lat[1] - self.lat[0])).astype(int), 0, len(self.lat) - 1),
                np.clip(np.round((lon - self.lon[0]) / (self.lon[1] - self.lon[0])).astype(int), 0, len(self.lon) - 1))

    def pick(self, a, lon, lat):
        """Value of the cell that holds each point."""
        return a[self.cell(lon, lat)].astype(float)

    def share_higher(self, lon, lat, z, km=30, chunk=1000):
        """Share of the surrounding land that is higher than the point: 1 in a pit, 0 on a peak."""
        i, j = self.cell(lon, lat)
        h, half = round(km / self.km / 2), np.round(km / self.km_x / 2).astype(int)[i]
        out = np.empty(len(z))
        for w in np.unique(half):
            di, dj = (g.ravel() for g in np.mgrid[-h:h + 1, -w:w + 1])
            for n in np.array_split(np.flatnonzero(half == w), max(1, (half == w).sum() // chunk)):
                rows = np.clip(i[n, None] + di, 0, self.z.shape[0] - 1)
                cols = np.clip(j[n, None] + dj, 0, self.z.shape[1] - 1)
                out[n] = (self.z[rows, cols] > z[n, None]).mean(axis=1)
        return out

    def grids(self):
        """What the features need from the whole grid: made once, then asked at any number of points."""
        out = {f"mean_{km}km": self.window(self.z, km) for km in (5, 15, 30, 60)}
        out |= dict(top_15km=self.window(self.z, 15, "max"), floor_15km=self.window(self.z, 15, "min"),
                    relief_30km=self.window(self.z, 30, "max") - self.window(self.z, 30, "min"))
        var = self.window((self.z - self.z.mean())**2, 5) - (out["mean_5km"] - self.z.mean())**2
        out["roughness_5km"] = np.sqrt(np.clip(var, 0, None))
        out["faces_north"] = -np.gradient(self.window(self.z, 2), axis=0) / (self.km * 1000)  # slope towards the north, m per m
        return out | dict(coast_km=self.coast())

    def features(self, lon, lat, z, grids=None):
        """One column per terrain feature, in m unless noted."""
        at = {k: self.pick(v, lon, lat) for k, v in (grids or self.grids()).items()}
        out = {f"above_mean_{km}km": z - at[f"mean_{km}km"] for km in (5, 15, 30, 60)}
        out |= dict(below_top_15km=at["top_15km"] - z, above_floor_15km=z - at["floor_15km"], relief_30km=at["relief_30km"],
                    roughness_5km=at["roughness_5km"], share_higher_30km=self.share_higher(lon, lat, z))
        return out | {k: at[k] for k in ("faces_north", "coast_km")}

    def coast(self):
        """Distance to the ocean in km, at most 300."""
        small = self.ocean[::4, ::4]
        d = ndimage.distance_transform_edt(~small, sampling=(4 * self.km, 4 * self.km_x.mean()))
        return np.clip(np.kron(d, np.ones((4, 4)))[:self.z.shape[0], :self.z.shape[1]], 0, 300)
