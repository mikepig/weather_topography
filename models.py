"""Existing methods for moving coarse temperature onto fine terrain.

Every model takes a month, points (lon, lat) and their elevation z in metres,
and returns temperature in deg C. None of them sees the fine data or the stations.
"""
import numpy as np
import xarray as xr
from pykrige.uk import UniversalKriging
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

    def __init__(self, path=DATA / "narr.nc"):
        self.ds = ds = xr.load_dataset(path)
        a = ds.attrs
        self.crs = CRS.from_dict(dict(
            proj="lcc", lat_1=50, lat_2=50, lat_0=a["latitude_of_projection_origin"],
            lon_0=a["longitude_of_central_meridian"], x_0=a["false_easting"],
            y_0=a["false_northing"], R=6371200))
        self.to_xy = Transformer.from_crs(self.crs.geodetic_crs, self.crs, always_xy=True).transform
        self.x, self.y = ds.x.values.astype(float), ds.y.values.astype(float)
        self.z = ds.z_sfc.values.astype(float)
        self.slope, self.r2 = zip(*(self._local_fit(self.t2m(m)) for m in range(1, 13)))

    def t2m(self, month):
        return self.ds.t2m.values[month - 1].astype(float)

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

    def free_air(self, month, lon, lat, z):
        """Pressure-level temperature at height z, linear between levels and past the lowest one."""
        t = self.at(self.ds.t_lev.values[month - 1].astype(float), lon, lat)
        h = self.at(self.ds.z_lev.values[month - 1].astype(float), lon, lat)
        k = np.clip((h < z).sum(axis=0), 1, len(h) - 1)  # first level above z
        j = np.arange(h.shape[1])
        w = (z - h[k - 1, j]) / (h[k, j] - h[k - 1, j])
        return t[k - 1, j] + w * (t[k, j] - t[k - 1, j])


# --- no topography -----------------------------------------------------------

def nearest(c, month, lon, lat, z):
    """The raw coarse cell."""
    return c.at(c.t2m(month), lon, lat, "nearest")


def bilinear(c, month, lon, lat, z):
    return c.at(c.t2m(month), lon, lat)


# --- topography --------------------------------------------------------------

def fixed_lapse(c, month, lon, lat, z):
    """Bilinear, then 6.5 deg C per km for the height difference."""
    return bilinear(c, month, lon, lat, z) - FIXED_LAPSE / 1000 * (z - c.at(c.z, lon, lat))


def monthly_lapse(c, month, lon, lat, z):
    """As fixed_lapse, with a published lapse rate for each month (MicroMet)."""
    return bilinear(c, month, lon, lat, z) - MONTHLY_LAPSE[month - 1] / 1000 * (z - c.at(c.z, lon, lat))


def local_lapse(c, month, lon, lat, z):
    """Lapse rate from the 3 x 3 coarse cells around the point, weighted by R2.

    After ClimateNA (Wang et al. 2016, doi:10.1371/journal.pone.0156720). Its 36
    cell pairs give the same slope as ordinary regression on the 9 cells.
    """
    slope = c.at(c.slope[month - 1] * c.r2[month - 1], lon, lat, "nearest")
    return bilinear(c, month, lon, lat, z) + slope * (z - c.at(c.z, lon, lat))


def profile_lapse(c, month, lon, lat, z):
    """Coarse 2 m temperature moved along the coarse vertical profile.

    Adapted from Gao et al. (2012, doi:10.5194/hess-16-4661-2012), using the levels
    around each point instead of fixed ones, since 925 hPa is below ground here.
    """
    z0 = c.at(c.z, lon, lat)
    return (bilinear(c, month, lon, lat, z)
            + c.free_air(month, lon, lat, z) - c.free_air(month, lon, lat, z0))


def toposcale(c, month, lon, lat, z):
    """Pressure-level temperature at the fine elevation.

    Temperature step of TopoSCALE (Fiddes and Gruber 2014, doi:10.5194/gmd-7-387-2014).
    """
    return c.free_air(month, lon, lat, z)


def kriging(c, month, lon, lat, z):
    """Kriging with elevation as drift, using the PyKrige package.

    Fitted on the coarse cells within about 100 km of the requested points.
    """
    px, py = c.to_xy(lon, lat)
    gx, gy = np.meshgrid(c.x, c.y)
    near = ((gx > px.min() - 1e5) & (gx < px.max() + 1e5) & (gy > py.min() - 1e5) & (gy < py.max() + 1e5))
    uk = UniversalKriging(gx[near] / 1e3, gy[near] / 1e3, c.t2m(month)[near], variogram_model="exponential",
                          drift_terms=["specified"], specified_drift=[c.z[near] / 1e3])
    t, _ = uk.execute("points", px / 1e3, py / 1e3, specified_drift_arrays=[z / 1e3])
    return np.asarray(t)


NO_TOPOGRAPHY = [nearest, bilinear]
TOPOGRAPHY = [fixed_lapse, monthly_lapse, local_lapse, profile_lapse, toposcale, kriging]
MODELS = {f.__name__: f for f in NO_TOPOGRAPHY + TOPOGRAPHY}
