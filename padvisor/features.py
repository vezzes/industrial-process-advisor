"""Relative and trend features.

Why relative: "zone 1 at 193 °C" means different things in different plants and recipes, while
"13 °C above the recipe setpoint, i.e. 2.2 tolerances, and rising 1.5 tolerances in 30 min"
transfers. Every raw signal is therefore expressed against the recipe (controlled signals),
a reference level (context) or the alarm level (condition), then trend features are added.

One numpy implementation serves both offline training (sliding windows over a whole history)
and online advice (a few windows at once, e.g. one per what-if option), so the numbers match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import CONTROLLED, SIGNALS

WIN = 7  # rows needed for the longest feature (6-step slope, 6-step volatility)
BASE_COLS = [f"d_{s}" for s in SIGNALS]
ENGINEERED = ["heat_idx", "grad", "moist_idx", "abs_pressure"]
FEATURES = (BASE_COLS + ENGINEERED + [f"s3_{s}" for s in SIGNALS]
            + [f"s6_{s}" for s in SIGNALS] + [f"sd6_{s}" for s in SIGNALS])
IDX = {s: i for i, s in enumerate(SIGNALS)}

FEATURE_LABELS = {
    **{f"d_{s}": f"{s} vs recipe/reference" for s in SIGNALS},
    "heat_idx": "Heat load index", "grad": "Zone 2 minus zone 1", "moist_idx": "Moisture index",
    "abs_pressure": "Steam pressure deviation",
    **{f"s3_{s}": f"{s} change, 15 min" for s in SIGNALS},
    **{f"s6_{s}": f"{s} change, 30 min" for s in SIGNALS},
    **{f"sd6_{s}": f"{s} volatility, 30 min" for s in SIGNALS},
}
FEATURE_LABELS["d_vibration"] = "Vibration vs alarm level"
FEATURE_LABELS["d_humidity"] = "Hall humidity vs reference"
FEATURE_LABELS["d_load"] = "Line load vs reference"


def recipe_matrix(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """(N, 5) setpoints of the active recipe; NaN rows for unknown recipes."""
    table = {r: [sp[s] for s in CONTROLLED] for r, sp in cfg["recipes"].items()}
    nan_row = [np.nan] * len(CONTROLLED)
    return np.array([table.get(r, nan_row) for r in df["recipe"]], dtype=float)


def normalize(df: pd.DataFrame, cfg: dict, mode: str = "relative") -> np.ndarray:
    """(N, 8) matrix in SIGNALS order. mode='absolute' keeps raw canonical values (ablation)."""
    X = df[SIGNALS].to_numpy(dtype=float).copy()
    if mode == "absolute":
        return X
    sp = recipe_matrix(df, cfg)
    for j, s in enumerate(CONTROLLED):
        X[:, IDX[s]] = (X[:, IDX[s]] - sp[:, j]) / cfg["tolerances"][s]
    for s in ("humidity", "load"):
        r = cfg["context_refs"][s]
        X[:, IDX[s]] = (X[:, IDX[s]] - r["ref"]) / r["scale"]
    X[:, IDX["vibration"]] = X[:, IDX["vibration"]] / cfg["vibration"]["alarm"]
    return X


def trend_block(W: np.ndarray):
    """Family-independent part of the feature recipe: last value, 15/30-min changes (3/6 steps), 30-min volatility."""
    last = W[:, -1, :]
    s3 = last - W[:, -4, :]
    s6 = last - W[:, 0, :]
    sd6 = W[:, 1:, :].std(axis=1, ddof=1)
    return last, s3, s6, sd6


def features_from_windows(W: np.ndarray) -> np.ndarray:
    """W: (B, WIN, 8) normalised windows -> (B, len(FEATURES))."""
    last, s3, s6, sd6 = trend_block(W)
    h1, h2, sp_, mo, pr, hu = (last[:, IDX[k]] for k in ("heat_1", "heat_2", "speed", "moisture", "pressure", "humidity"))
    eng = np.column_stack([0.5 * (h1 + h2) - sp_, h2 - h1, mo + 0.3 * hu, np.abs(pr)])
    return np.hstack([last, eng, s3, s6, sd6])


def build_features(df: pd.DataFrame, cfg: dict, mode: str = "relative") -> pd.DataFrame:
    """Features for a whole contiguous single-plant history (first WIN-1 rows are NaN)."""
    X = normalize(df, cfg, mode)
    out = np.full((len(df), len(FEATURES)), np.nan)
    if len(df) >= WIN:
        W = sliding_window_view(X, (WIN, X.shape[1]))[:, 0]
        out[WIN - 1:] = features_from_windows(W)
    return pd.DataFrame(out, index=df.index, columns=FEATURES)


def window_matrix(window: pd.DataFrame, cfg: dict, mode: str = "relative") -> np.ndarray:
    """Last WIN rows of an online window -> (WIN, 8) normalised matrix."""
    if len(window) < WIN:
        raise ValueError(f"need at least {WIN} rows of history, got {len(window)}")
    return normalize(window.iloc[-WIN:], cfg, mode)
