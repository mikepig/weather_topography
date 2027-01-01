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
