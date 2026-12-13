"""Features for the generic process family: relative to a reference level learned from NORMAL data, plus trends.

Same recipe as the thermal family (value vs reference in scale units, 15/30-minute changes, 30-minute volatility), but
the reference is data-derived: a continuous process has no recipe setpoints, so "normal operation" is the reference.
The numpy kernel (`trend_block`) is shared with the thermal features, so both families are computed identically.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import signals_of
from .features import WIN, trend_block


@dataclass
class Reference:
    """Per-signal reference level and scale (mean and standard deviation of normal operation)."""
    signals: list[str]
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, normal: pd.DataFrame, cfg: dict) -> "Reference":
        sigs = signals_of(cfg)
        X = normal[sigs].to_numpy(float)
        mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0, ddof=1)
        floor = 1e-6 * np.maximum(np.abs(mean), 1.0)          # a (nearly) constant signal must not blow up the z-scores
        return cls(sigs, mean, np.maximum(sd, floor))

    def normalize(self, df: pd.DataFrame) -> np.ndarray:
        return (df[self.signals].to_numpy(float) - self.mean) / self.scale

    def to_dict(self) -> dict:
        return {"signals": self.signals, "mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Reference":
        return cls(list(d["signals"]), np.asarray(d["mean"], float), np.asarray(d["scale"], float))


def feature_names(signals: list[str]) -> list[str]:
    return ([f"d_{s}" for s in signals] + [f"s3_{s}" for s in signals]
            + [f"s6_{s}" for s in signals] + [f"sd6_{s}" for s in signals])


def ood_columns(signals: list[str]) -> list[str]:
    """Columns used by the out-of-distribution detector (levels and volatility, as in the thermal family)."""
    return [f"d_{s}" for s in signals] + [f"sd6_{s}" for s in signals]


def describe_feature(name: str, cfg: dict) -> str:
    kind, sig = name.split("_", 1)
    label = cfg["signals"][sig].get("label", sig)
    return {"d": f"{label}: level vs normal", "s3": f"{label}: change over 9 min",
            "s6": f"{label}: change over 18 min", "sd6": f"{label}: volatility over 18 min"}[kind]


def features_from_windows(W: np.ndarray) -> np.ndarray:
    """W: (B, WIN, S) normalised windows -> (B, 4 * S)."""
    last, s3, s6, sd6 = trend_block(W)
    return np.hstack([last, s3, s6, sd6])


def build_features(df: pd.DataFrame, ref: Reference) -> pd.DataFrame:
    """Features for one contiguous run (the first WIN-1 rows are NaN). Never call this across run boundaries."""
    X = ref.normalize(df)
    out = np.full((len(df), 4 * X.shape[1]), np.nan)
    if len(df) >= WIN:
        out[WIN - 1:] = features_from_windows(sliding_window_view(X, (WIN, X.shape[1]))[:, 0])
    return pd.DataFrame(out, index=df.index, columns=feature_names(ref.signals))


def window_features(window: pd.DataFrame, ref: Reference, n_last: int = 1) -> np.ndarray:
    """Features of the last `n_last` rows of an online window (needs WIN + n_last - 1 rows)."""
    need = WIN + n_last - 1
    if len(window) < need:
        raise ValueError(f"need at least {need} rows of history, got {len(window)}")
    X = ref.normalize(window.iloc[-need:])
    return features_from_windows(sliding_window_view(X, (WIN, X.shape[1]))[:, 0])
