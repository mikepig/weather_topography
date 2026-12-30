"""Models that learn from weather stations.

redcapp        existing method for valley cold air (Cao et al. 2017, doi:10.5194/gmd-10-2905-2017)
Trees          our terrain correction: learns the error of a physical model from land shape and weather
StationField   Gaussian process (kriging) that spreads station errors to nearby places of similar height
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from sklearn.ensemble import HistGradientBoostingRegressor


# --- REDCAPP -------------------------------------------------------------------

def redcapp(p, share_higher, relief, free_air, surface_effect):
    """Pressure-level temperature plus part of the coarse surface effect, more of it in valleys.

    Left out: the valley-flatness term (MRVBF), which needs 90 m terrain.
    """
    alpha, gamma = p
    s = np.exp(-relief / gamma)
    return free_air + alpha * (share_higher * (1 - s) + s) * surface_effect


def fit_redcapp(observed, *inputs):
    return least_squares(lambda p: redcapp(p, *inputs) - observed, (0.8, 400), bounds=((0, 1), (5, 1e4))).x


# --- terrain correction ----------------------------------------------------------

def trees(**settings):
    """Boosted trees. The defaults were chosen on the development years."""
    return HistGradientBoostingRegressor(**{**dict(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=200,
        l2_regularization=10, random_state=0), **settings})


# --- station field ---------------------------------------------------------------

class StationField:
    """Gaussian process on station errors for one month.

    Covariance: a wide part, a local part that fades with distance and height difference,
    a part that lets the error change with height differently from place to place, and noise.
    """

    START = np.log([1.0, 400, 1.0, 60, 400, 0.5, 300, 0.7])
    # sd wide, km wide, sd local, km local, m local, sd per km of height, km for that, noise sd

    def __init__(self, theta=None):
        self.theta = self.START if theta is None else theta

    @staticmethod
    def _cov(theta, a, b):
        s1, l1, s2, l2, h2, s3, l3, _ = np.exp(theta)
        d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        dz = np.abs(a[:, None, 2] - b[None, :, 2])
        zz = (a[:, None, 2] - 1500) / 1000 * (b[None, :, 2] - 1500) / 1000
        return s1**2 * np.exp(-d / l1) + s2**2 * np.exp(-d / l2 - dz / h2) + s3**2 * zz * np.exp(-d / l3)

    def tune(self, points, errors):
        """Fit the covariance by maximum likelihood. errors: one row per month, no gaps."""
        def cost(theta):
            k = self._cov(theta, points, points) + np.exp(2 * theta[-1]) * np.eye(len(points))
            try:
                c = cho_factor(k, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            fit = (errors * cho_solve(c, errors.T).T).sum()
            prior = ((theta - self.START)**2).sum() / 4  # keeps weakly known values sensible
            return 0.5 * fit + len(errors) * np.log(np.diag(c[0])).sum() + 0.5 * prior
        self.theta = minimize(cost, self.START, method="L-BFGS-B", options=dict(maxiter=60)).x
        return self

    def fit(self, points, error):
        """points: x km, y km, z m. The mean is a line in height, fitted by least squares."""
        self.points = points
        self.factor = cho_factor(self._cov(self.theta, points, points)
                                 + np.exp(2 * self.theta[-1]) * np.eye(len(points)), lower=True)
        x = self._line(points)
        w = cho_solve(self.factor, x)
        self.beta = np.linalg.solve(x.T @ w, w.T @ error)
        self.weight = cho_solve(self.factor, error - x @ self.beta)
        return self

    @staticmethod
    def _line(p):
        return np.column_stack([np.ones(len(p)), (p[:, 2] - 1500) / 1000])

    def predict(self, points, chunk=4000):
        return np.concatenate([
            self._line(p) @ self.beta + self._cov(self.theta, p, self.points) @ self.weight
            for p in np.array_split(points, max(1, len(points) // chunk))])
