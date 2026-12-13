"""Calibration, conformal prediction sets and out-of-distribution detection.

These are the pieces that let the system say "I am not sure" or "I have not seen this":
  * RiskCalibrator   : makes predicted risk match observed frequency on THIS plant;
  * ConformalSets    : prediction sets with a coverage target;
  * OODDetector      : Mahalanobis distance on relative features, plus an unknown-recipe rule.
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .features import BASE_COLS, ENGINEERED, FEATURES

EPS = 1e-6


def ece_score(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of a binary probability."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


class RiskCalibrator:
    """Maps raw risk (1 - P(ok), or a horizon model's probability) to calibrated risk."""

    def __init__(self):
        self.method = "identity"
        self.model = None
        self.n_fit = 0

    def fit(self, risk: np.ndarray, y: np.ndarray) -> "RiskCalibrator":
        risk, y = np.asarray(risk, float), np.asarray(y, int)
        self.n_fit = len(y)
        pos = int(y.sum())
        if pos < 15 or (len(y) - pos) < 15:
            self.method, self.model = "identity", None
        elif len(y) >= 2500 and pos >= 120:
            self.method = "isotonic"
            self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(risk, y)
        else:
            self.method = "platt"
            z = self._logit(risk).reshape(-1, 1)
            self.model = LogisticRegression(C=100.0, max_iter=500).fit(z, y)
        return self

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, EPS, 1 - EPS)
        return np.log(p / (1 - p))

    def transform(self, risk: np.ndarray) -> np.ndarray:
        risk = np.asarray(risk, float)
        if self.method == "identity":
            return risk
        if self.method == "isotonic":
            return np.clip(self.model.predict(risk), 0.0, 1.0)
        return self.model.predict_proba(self._logit(risk).reshape(-1, 1))[:, 1]


def calibrated_probs(P: np.ndarray, ok_idx: int, cal: RiskCalibrator) -> np.ndarray:
    """Replace P(ok) by the calibrated value and rescale the deviation classes proportionally."""
    P = np.asarray(P, float)
    risk_raw = 1.0 - P[:, ok_idx]
    risk_cal = cal.transform(risk_raw)
    out = P.copy()
    scale = np.where(risk_raw > EPS, risk_cal / np.maximum(risk_raw, EPS), 0.0)
    for k in range(P.shape[1]):
        if k != ok_idx:
            out[:, k] = P[:, k] * scale
    out[:, ok_idx] = 1.0 - risk_cal
    return out


class ConformalSets:
    """Split-conformal prediction sets (score = 1 - probability of the true class)."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q = 1.0
        self.n_fit = 0

    def fit(self, P: np.ndarray, y_idx: np.ndarray) -> "ConformalSets":
        s = 1.0 - P[np.arange(len(y_idx)), y_idx]
        n = len(s)
        self.n_fit = n
        level = min(np.ceil((n + 1) * (1 - self.alpha)) / n, 1.0) if n else 1.0
        self.q = float(np.quantile(s, level)) if n else 1.0
        return self

    def sets(self, P: np.ndarray) -> np.ndarray:
        return (1.0 - P) <= self.q

    def coverage(self, P: np.ndarray, y_idx: np.ndarray) -> dict:
        S = self.sets(P)
        return {"coverage": float(S[np.arange(len(y_idx)), y_idx].mean()), "avg_set_size": float(S.sum(1).mean())}


OOD_COLS = BASE_COLS + ENGINEERED + [f for f in FEATURES if f.startswith("sd6_")]


class OODDetector:
    """Mahalanobis distance of the relative feature vector from the plant's normal operating cloud."""

    def __init__(self, quantile: float = 0.999, cols: list[str] | None = None):
        self.quantile = quantile
        self.cols = list(cols) if cols else OOD_COLS            # other families pass their own feature columns
        self.mu = self.prec = None
        self.threshold = np.inf

    def _z(self, F) -> np.ndarray:
        return np.asarray(F[self.cols], float)

    def fit(self, F) -> "OODDetector":
        Z = self._z(F)
        Z = Z[~np.isnan(Z).any(axis=1)]
        self.mu = np.median(Z, axis=0)
        lw = LedoitWolf().fit(Z)
        self.prec = lw.precision_
        self.threshold = float(np.quantile(self.score(F), self.quantile))
        return self

    def score(self, F) -> np.ndarray:
        Z = self._z(F)
        D = Z - self.mu
        d2 = np.einsum("ij,jk,ik->i", D, self.prec, D)
        return np.where(np.isnan(Z).any(axis=1), np.inf, d2)

    def is_ood(self, F) -> np.ndarray:
        return self.score(F) > self.threshold
