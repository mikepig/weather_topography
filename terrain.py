"""Describe the shape of the land around a point: valley, slope or summit."""
import numpy as np
import xarray as xr
from scipy import ndimage

from config import DATA

KM_PER_DEGREE = 111.2
STEP = 50  # m between height levels when ranking a point against its surroundings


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

    def pick(self, a, lon, lat):
        """Value of the cell that holds each point."""
        i = np.clip(np.round((lat - self.lat[0]) / (self.lat[1] - self.lat[0])).astype(int), 0, len(self.lat) - 1)
        j = np.clip(np.round((lon - self.lon[0]) / (self.lon[1] - self.lon[0])).astype(int), 0, len(self.lon) - 1)
        return a[i, j].astype(float)

    def share_higher(self, lon, lat, z, km=30):
        """Share of the surrounding land that is higher than the point: 1 in a pit, 0 on a peak."""
        levels = np.arange(np.floor(z.min() / STEP) * STEP, z.max() + 2 * STEP, STEP)
        k = np.floor((z - levels[0]) / STEP).astype(int)
        out, below = np.empty(len(z)), None
        for n, level in enumerate(levels):
            here = self.pick(self.window((self.z > level).astype("float32"), km), lon, lat)
            m = k == n - 1
            if m.any():
                w = (z[m] - levels[n - 1]) / STEP
                out[m] = (1 - w) * below[m] + w * here[m]
            below = here
        return out

    def features(self, lon, lat, z):
        """One column per terrain feature, in m unless noted."""
        out = {}
        for km in (5, 15, 30, 60):
            out[f"above_mean_{km}km"] = z - self.pick(self.window(self.z, km), lon, lat)
        high, low = self.window(self.z, 15, "max"), self.window(self.z, 15, "min")
        out["below_top_15km"] = self.pick(high, lon, lat) - z
        out["above_floor_15km"] = z - self.pick(low, lon, lat)
        out["relief_30km"] = self.pick(self.window(self.z, 30, "max") - self.window(self.z, 30, "min"), lon, lat)
        mean = self.window(self.z, 5)
        var = self.window((self.z - self.z.mean())**2, 5) - (mean - self.z.mean())**2
        out["roughness_5km"] = self.pick(np.sqrt(np.clip(var, 0, None)), lon, lat)
        out["share_higher_30km"] = self.share_higher(lon, lat, z)
        north = -np.gradient(self.window(self.z, 2), axis=0) / (self.km * 1000)
        out["faces_north"] = self.pick(north, lon, lat)  # slope towards the north, m per m
        out["coast_km"] = self.pick(self.coast(), lon, lat)
        return out

    def coast(self):
        """Distance to the ocean in km, at most 300."""
        small = self.ocean[::4, ::4]
        d = ndimage.distance_transform_edt(~small, sampling=(4 * self.km, 4 * self.km_x.mean()))
        return np.clip(np.kron(d, np.ones((4, 4)))[:self.z.shape[0], :self.z.shape[1]], 0, 300)
