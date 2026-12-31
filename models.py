"""Existing methods for moving coarse temperature onto fine terrain.

Every model takes a month number t (0 is the first month in the file), points (lon, lat)
and their elevation z in metres, and returns temperature in deg C.
None of them sees the fine data or the stations. learn.py has the ones that do.
"""
import numpy as np
import xarray as xr
from pyproj import CRS, Transformer
from scipy.interpolate import RegularGridInterpolator

from config import DATA

# Monthly lapse rates in deg C per km, Jan..Dec.
# Kunkel (1989) and MicroMet (Liston and Elder 2006, doi:10.1175/JHM486.1),
# values as printed in Table 2 of Gao et al. (2012, doi:10.5194/hess-16-4661-2012).
MONTHLY_LAPSE = [4.4, 5.9, 7.1, 7.8, 8.1, 8.2, 8.1, 8.1, 7.7, 6.8, 5.5, 4.7]
FIXED_LAPSE = 6.5


class Coarse:
    """The NARR grid, with interpolation in its own map projection."""

    def __init__(self, ds=None):
        self.ds = ds = xr.load_dataset(DATA / "narr.nc") if ds is None else ds
        a = ds.attrs
        self.crs = CRS.from_dict(dict(
            proj="lcc", lat_1=50, lat_2=50, lat_0=a["latitude_of_projection_origin"],
            lon_0=a["longitude_of_central_meridian"], x_0=a["false_easting"],
            y_0=a["false_northing"], R=6371200))
        self.to_xy = Transformer.from_crs(self.crs.geodetic_crs, self.crs, always_xy=True).transform
        self.x, self.y = ds.x.values.astype(float), ds.y.values.astype(float)
        self.z = ds.z_sfc.values.astype(float)
        self.month = ds.time.dt.month.values
        self.year = ds.time.dt.year.values
        self.slope, self.r2 = zip(*(self._local_fit(self.t2m(t)) for t in range(len(self.month))))

    def t2m(self, t):
        return self.ds.t2m.values[t].astype(float)

    def at(self, field, lon, lat, method="linear"):
        """Interpolate a coarse field, shape (..., y, x), to points."""
        px, py = self.to_xy(lon, lat)
        f = RegularGridInterpolator((self.y, self.x), np.moveaxis(field, (-2, -1), (0, 1)), method=method)
        return np.moveaxis(f(np.column_stack([py, px])), 0, -1)

    def _local_fit(self, t):
        """Slope and R2 of temperature on elevation over each 3 x 3 block of cells."""
        def blocks(a):
            return np.lib.stride_tricks.sliding_window_view(np.pad(a, 1, constant_values=np.nan), (3, 3))
        zb, tb = blocks(self.z), blocks(t)
        dz = zb - np.nanmean(zb, axis=(-2, -1), keepdims=True)
        dt = tb - np.nanmean(tb, axis=(-2, -1), keepdims=True)
        szz, stt, szt = (np.nansum(a, axis=(-2, -1)) for a in (dz * dz, dt * dt, dz * dt))
        with np.errstate(divide="ignore", invalid="ignore"):
            slope, r2 = szt / szz, szt**2 / (szz * stt)
        flat = (szz == 0) | (stt == 0)  # such as open ocean: no height signal, no correction
        return np.where(flat, 0, slope), np.where(flat, 0, r2)

    def free_air(self, t, lon, lat, z):
        """Pressure-level temperature at height z, linear between levels and past the lowest one."""
        temp = self.at(self.ds.t_lev.values[t].astype(float), lon, lat)
        h = self.at(self.ds.z_lev.values[t].astype(float), lon, lat)
        k = np.clip((h < z).sum(axis=0), 1, len(h) - 1)  # first level above z
        j = np.arange(h.shape[1])
        w = (z - h[k - 1, j]) / (h[k, j] - h[k - 1, j])
        return temp[k - 1, j] + w * (temp[k, j] - temp[k - 1, j])


# --- no topography -----------------------------------------------------------

def nearest(c, t, lon, lat, z):
    """The raw coarse cell."""
    return c.at(c.t2m(t), lon, lat, "nearest")


def bilinear(c, t, lon, lat, z):
    return c.at(c.t2m(t), lon, lat)


# --- topography --------------------------------------------------------------

def fixed_lapse(c, t, lon, lat, z):
    """Bilinear, then 6.5 deg C per km for the height difference."""
    return bilinear(c, t, lon, lat, z) - FIXED_LAPSE / 1000 * (z - c.at(c.z, lon, lat))


def monthly_lapse(c, t, lon, lat, z):
    """As fixed_lapse, with a published lapse rate for each month (MicroMet)."""
    return bilinear(c, t, lon, lat, z) - MONTHLY_LAPSE[c.month[t] - 1] / 1000 * (z - c.at(c.z, lon, lat))


def local_lapse(c, t, lon, lat, z):
    """Lapse rate from the 3 x 3 coarse cells around the point, weighted by R2.

    After ClimateNA (Wang et al. 2016, doi:10.1371/journal.pone.0156720). Its 36
    cell pairs give the same slope as ordinary regression on the 9 cells.
    """
    slope = c.at(c.slope[t] * c.r2[t], lon, lat, "nearest")
    return bilinear(c, t, lon, lat, z) + slope * (z - c.at(c.z, lon, lat))


def profile_lapse(c, t, lon, lat, z):
    """Coarse 2 m temperature moved along the coarse vertical profile.

    Adapted from Gao et al. (2012, doi:10.5194/hess-16-4661-2012), using the levels
    around each point instead of fixed ones, since 925 hPa is below ground here.
    """
    z0 = c.at(c.z, lon, lat)
    return (bilinear(c, t, lon, lat, z)
            + c.free_air(t, lon, lat, z) - c.free_air(t, lon, lat, z0))


def toposcale(c, t, lon, lat, z):
    """Pressure-level temperature at the fine elevation.

    Temperature step of TopoSCALE (Fiddes and Gruber 2014, doi:10.5194/gmd-7-387-2014).
    """
    return c.free_air(t, lon, lat, z)


NO_TOPOGRAPHY = [nearest, bilinear]
TOPOGRAPHY = [fixed_lapse, monthly_lapse, local_lapse, profile_lapse, toposcale]
MODELS = {f.__name__: f for f in NO_TOPOGRAPHY + TOPOGRAPHY}
