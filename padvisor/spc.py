"""Classical multivariate statistical process control: the baseline every learned detector must beat.

PCA on normal data; Hotelling T^2 (variation inside the model plane) and Q / SPE (distance from the plane) with the
standard analytic 99% limits (F-distribution and Jackson-Mudholkar). No tuning on faulty data.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


class PCAMonitor:
    def __init__(self, variance: float = 0.90, alpha: float = 0.01):
        self.variance, self.alpha = variance, alpha

    def fit(self, X: np.ndarray) -> "PCAMonitor":
        n = len(X)
        self.mu, self.sd = X.mean(0), X.std(0, ddof=1)
        Z = (X - self.mu) / self.sd
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = s ** 2 / (n - 1)
        a = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.variance) + 1)
        self.a, self.P, self.lam_a = a, Vt[:a].T, lam[:a]
        self.t2_limit = a * (n - 1) * (n + 1) / (n * (n - a)) * stats.f.ppf(1 - self.alpha, a, n - a)
        res = lam[a:]
        t1, t2, t3 = res.sum(), (res ** 2).sum(), (res ** 3).sum()
        h0 = 1 - 2 * t1 * t3 / (3 * t2 ** 2)
        ca = stats.norm.ppf(1 - self.alpha)
        self.q_limit = t1 * (ca * np.sqrt(2 * t2 * h0 ** 2) / t1 + 1 + t2 * h0 * (h0 - 1) / t1 ** 2) ** (1 / h0)
        return self

    def scores(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = (X - self.mu) / self.sd
        T = Z @ self.P
        t2 = ((T ** 2) / self.lam_a).sum(1)
        q = ((Z - T @ self.P.T) ** 2).sum(1)
        return t2, q

    def combined(self, X: np.ndarray) -> np.ndarray:
        """max(T2/limit, Q/limit): > 1 means either statistic is out of limits."""
        t2, q = self.scores(X)
        return np.maximum(t2 / self.t2_limit, q / self.q_limit)


def oof_threshold(X: np.ndarray, folds: int = 5, gap: int = 10, far: float = 0.01, **kw) -> float:
    """Alarm level of the combined statistic from held-out normal data, the same protocol as the learned detector.

    Analytic limits assume independent Gaussian samples; process data is autocorrelated and the limits are fitted on the
    very rows they judge, so they under-estimate the false-alarm rate. Contiguous blocks with a purge gap are held out and
    the (1 - far) quantile of their combined statistic is taken, which makes the comparison with the framework fair.
    """
    n = len(X)
    block = np.arange(n) * folds // n
    held_vals = []
    for j in range(folds):
        held = np.flatnonzero(block == j)
        lo, hi = held.min() - gap, held.max() + gap
        train = np.flatnonzero((np.arange(n) < lo) | (np.arange(n) > hi))
        held_vals.append(PCAMonitor(**kw).fit(X[train]).combined(X[held]))
    return float(np.quantile(np.concatenate(held_vals), 1 - far))
