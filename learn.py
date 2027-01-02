"""Models that learn from weather stations.

redcapp        existing method for valley cold air (Cao et al. 2017, doi:10.5194/gmd-10-2905-2017)
StationField   kriging that spreads station readings to places nearby, at a similar height,
               and in a similar spot (valley, slope or summit)
trees          boosted trees that learn what the station field gets wrong
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, lapack
from scipy.optimize import least_squares, minimize
from sklearn.ensemble import HistGradientBoostingRegressor


def redcapp(p, share_higher, relief, free_air, surface_effect):
    """Pressure-level temperature plus part of the coarse surface effect, more of it in valleys.

    Left out: the valley-flatness term (MRVBF), which needs 90 m terrain.
    """
    alpha, gamma = p
    s = np.exp(-relief / gamma)
    return free_air + alpha * (share_higher * (1 - s) + s) * surface_effect


def fit_redcapp(observed, *inputs):
    return least_squares(lambda p: redcapp(p, *inputs) - observed, (0.8, 400), bounds=((0, 1), (5, 1e4))).x


def trees(**other):
    """Other settings were tried on the development years. None was clearly better."""
    return HistGradientBoostingRegressor(**dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                                                min_samples_leaf=200, l2_regularization=10, random_state=0) | other)


class StationField:
    """Kriging of one month of station readings. The mean is a straight line in height.

    Points have columns x km, y km, z m and, optionally, the share of nearby land that is higher.
    Covariance = wide part + local part + place-to-place change of the height effect + noise.
    """

    NAMES = ("wide_sd", "wide_km", "local_sd", "local_km", "local_m", "slope_sd", "slope_km", "noise_sd", "local_share")
    START = np.log([1.0, 400, 1.0, 60, 400, 0.5, 300, 0.7, 1.0])
    MOST = 400  # stations used for tuning

    def __init__(self, theta=None, least_noise=0):
        self.theta, self.least_noise = self.START if theta is None else theta, least_noise

    @staticmethod
    def cov(theta, a, b):
        p = dict(zip(StationField.NAMES, np.exp(theta)))
        km = np.sqrt((a[:, None, 0] - b[None, :, 0])**2 + (a[:, None, 1] - b[None, :, 1])**2)
        local = km / p["local_km"] + np.abs(a[:, None, 2] - b[None, :, 2]) / p["local_m"]
        if a.shape[1] > 3:
            local += np.abs(a[:, None, 3] - b[None, :, 3]) / p["local_share"]
        height = (a[:, None, 2] - 1500) / 1000 * (b[None, :, 2] - 1500) / 1000
        return (p["wide_sd"]**2 * np.exp(-km / p["wide_km"]) + p["local_sd"]**2 * np.exp(-local)
                + p["slope_sd"]**2 * height * np.exp(-km / p["slope_km"]))

    def noisy_cov(self, theta, a, rough=None):
        """rough: True for stations that get extra noise, the tenth number in theta."""
        noise = max(np.exp(theta[self.NAMES.index("noise_sd")]), self.least_noise)
        extra = 0 if rough is None else np.exp(2 * theta[len(self.NAMES)]) * rough
        return self.cov(theta, a, a) + np.diag(noise**2 * np.ones(len(a)) + extra)

    @staticmethod
    def line(p):
        return np.column_stack([np.ones(len(p)), (p[:, 2] - 1500) / 1000])

    def tune(self, points, readings, rough=None):
        """Fit the covariance by maximum likelihood. readings: one row per month, no gaps."""
        start = self.START if rough is None else np.append(self.START, 0)
        x = self.line(points)
        e = readings - (x @ np.linalg.lstsq(x, readings.T, rcond=None)[0]).T

        def cost(theta):
            try:
                with np.errstate(all="ignore"):
                    c = cho_factor(self.noisy_cov(theta, points, rough), lower=True)
            except (np.linalg.LinAlgError, ValueError):  # impossible or endless settings
                return 1e10
            misfit = (e * cho_solve(c, e.T).T).sum() / 2 + len(e) * np.log(np.diag(c[0])).sum()
            return misfit + ((theta - start)**2).sum() / 8  # keeps poorly known values sensible
        best = minimize(cost, start, method="L-BFGS-B", options=dict(maxiter=60))
        assert best.fun <= cost(start) and np.isfinite(best.x).all()
        self.theta = best.x
        return self

    def fit(self, points, reading):
        self.points = points
        c = cho_factor(self.noisy_cov(self.theta, points), lower=True)
        x = self.line(points)
        w = cho_solve(c, x)
        self.beta = np.linalg.solve(x.T @ w, w.T @ reading)
        self.weight = cho_solve(c, reading - x @ self.beta)
        return self

    def predict(self, points, chunk=2000):
        return np.concatenate([self.line(p) @ self.beta + self.cov(self.theta, p, self.points) @ self.weight
                               for p in np.array_split(points, max(1, len(points) // chunk))])


class FastField(StationField):
    """The same field, tuned on more stations. The slope of the cost is worked out by formula instead of by trial steps."""

    MOST = 1200

    def parts(self, theta, a):
        """Covariance without noise, and its change with the logarithm of each setting."""
        p = dict(zip(self.NAMES, np.exp(theta)))
        km = np.hypot(a[:, None, 0] - a[None, :, 0], a[:, None, 1] - a[None, :, 1])
        dz = np.abs(a[:, None, 2] - a[None, :, 2])
        share = np.abs(a[:, None, 3] - a[None, :, 3]) if a.shape[1] > 3 else 0 * km
        wide = p["wide_sd"]**2 * np.exp(-km / p["wide_km"])
        local = p["local_sd"]**2 * np.exp(-km / p["local_km"] - dz / p["local_m"] - share / p["local_share"])
        slope = p["slope_sd"]**2 * np.outer(a[:, 2] - 1500, a[:, 2] - 1500) / 1e6 * np.exp(-km / p["slope_km"])
        return wide + local + slope, dict(
            wide_sd=2 * wide, wide_km=wide * km / p["wide_km"], local_sd=2 * local, local_km=local * km / p["local_km"],
            local_m=local * dz / p["local_m"], local_share=local * share / p["local_share"],
            slope_sd=2 * slope, slope_km=slope * km / p["slope_km"])

    def cost(self, theta, points, e, rough, start):
        """The same cost as in StationField.tune, and its slope."""
        try:
            with np.errstate(all="ignore"):
                k, change = self.parts(theta, points)
                noise, extra = np.exp(theta[self.NAMES.index("noise_sd")]), 0 if rough is None else np.exp(2 * theta[-1]) * rough
                k[np.diag_indices_from(k)] += max(noise, self.least_noise)**2 + extra
                c = cho_factor(k, lower=True, overwrite_a=True)
        except (np.linalg.LinAlgError, ValueError):  # impossible or endless settings
            return 1e10, np.zeros(len(theta))
        w = cho_solve(c, e.T)
        cost = (e.T * w).sum() / 2 + len(e) * np.log(np.diag(c[0])).sum() + ((theta - start)**2).sum() / 8
        inv, bad = lapack.dpotri(c[0], lower=1)
        assert not bad
        inv = np.tril(inv) + np.tril(inv, -1).T
        inv = len(e) * inv - w @ w.T
        slope = (theta - start) / 4
        for n, name in enumerate(self.NAMES):
            if name == "noise_sd":
                slope[n] += np.trace(inv) * noise**2 if noise > self.least_noise else 0
            else:
                slope[n] += (inv * change[name]).sum() / 2
        if rough is not None:
            slope[-1] += (np.diag(inv) * extra).sum()
        return cost, slope

    def tune(self, points, readings, rough=None):
        start = self.START if rough is None else np.append(self.START, 0)
        x = self.line(points)
        e = readings - (x @ np.linalg.lstsq(x, readings.T, rcond=None)[0]).T
        best = minimize(self.cost, start, (points, e, rough, start), jac=True, method="L-BFGS-B", options=dict(maxiter=200))
        assert best.fun <= self.cost(start, points, e, rough, start)[0] and np.isfinite(best.x).all()
        self.theta = best.x
        return self


class NearField(FastField):
    """One part more: places close together and at the same height share something of their own, such as a pool of cold air.

    The plane drawn through all stations and the wide parts cannot see it, and without this part it would count as noise.
    """

    NAMES = (*StationField.NAMES, "pool_sd", "pool_km", "pool_m")
    START = np.append(StationField.START, np.log([1.0, 40, 150]))

    def pool(self, p, a, b):
        km = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]) / p["pool_km"]
        dz = np.abs(a[:, None, 2] - b[None, :, 2]) / p["pool_m"]
        return p["pool_sd"]**2 * np.exp(-km - dz), dict(pool_km=km, pool_m=dz)

    def cov(self, theta, a, b):
        return StationField.cov(theta, a, b) + self.pool(dict(zip(self.NAMES, np.exp(theta))), a, b)[0]

    def parts(self, theta, a):
        k, change = super().parts(theta, a)
        pool, far = self.pool(dict(zip(self.NAMES, np.exp(theta))), a, a)
        return k + pool, change | dict(pool_sd=2 * pool) | {name: pool * d for name, d in far.items()}


class PoolField(NearField):
    """The sharing also fades with climb, the metres up from both places to the highest point between them (basins.py).

    Points have three more columns: height of the smoothed land, height at which the place is joined to its station, number of that
    station. For a station: its own smoothed height, twice, and its own number. top: highest point between every two stations.
    """

    NAMES = (*NearField.NAMES, "pool_climb")
    START = np.append(NearField.START, np.log(150))

    def __init__(self, top, **other):
        super().__init__(**other)
        self.top = top

    def climb(self, a, b):
        """b: stations."""
        join = np.maximum(a[:, None, 5], self.top[np.ix_(a[:, 6].astype(int), b[:, 6].astype(int))])
        return 2 * join - a[:, None, 4] - b[None, :, 4]

    def pool(self, p, a, b):
        k, far = super().pool(p, a, b)
        up = self.climb(a, b) / p["pool_climb"]
        return k * np.exp(-up), far | dict(pool_climb=up)


class DailyPool(PoolField):
    """The strength of the pools is found anew each day, from the readings of that day."""

    STRENGTH = (0.25, 0.5, 1, 1.5, 2, 3)

    def pool_part(self, a):
        return self.pool(dict(zip(self.NAMES, np.exp(self.theta))), a, a)[0]

    def strength(self, cov, pool, line, reading):
        """Factor on pool_sd with the highest likelihood. Before seeing the day, half and double are less likely than 1."""
        costs = []
        for s in self.STRENGTH:
            c = cho_factor(cov + (s**2 - 1) * pool, lower=True, overwrite_a=True, check_finite=False)
            w = cho_solve(c, np.c_[line, reading], check_finite=False)
            a = line.T @ w
            misfit = reading @ w[:, -1] - a[:, -1] @ np.linalg.solve(a[:, :-1], a[:, -1])
            costs.append(misfit / 2 + np.log(np.diag(c[0])).sum() + np.log2(s)**2 / 2)
        return self.STRENGTH[int(np.argmin(costs))]


def leave_out(cov, line, reading, group):
    """Kriging prediction of each station from all stations outside its group, using one inverse.

    reading: one column, or one column per group with the readings that count when that group is hidden.
    Same numbers as fitting again without each group (Dubrule 1983, doi:10.1007/BF01033232).
    """
    inv, bad = lapack.dpotri(cho_factor(cov, lower=True, check_finite=False)[0], lower=1)
    assert not bad
    inv = np.tril(inv) + np.tril(inv, -1).T
    w = inv @ line
    inv -= w @ np.linalg.solve(line.T @ w, w.T)
    reading = np.broadcast_to(reading.reshape(len(line), -1), (len(line), group.max() + 1))
    left, out = inv @ reading, np.empty(len(line))
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        out[i] = reading[i, g] - np.linalg.solve(inv[np.ix_(i, i)], left[i, g])
    return out
