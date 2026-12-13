"""Adapters: raw plant historian data -> canonical frame (fixed signal names, fixed units).

Every plant stores data its own way (column names, units, gaps). Nothing downstream may
depend on that, so this is the only place that knows about raw formats.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import canonical_unit, signals_of

# canonical unit -> {source unit: (to_canonical, from_canonical)}
SUPPORTED_UNITS: dict[str, dict] = {
    "degC":  {"degC": (lambda x: x, lambda x: x),
              "degF": (lambda x: (x - 32.0) * 5.0 / 9.0, lambda x: x * 9.0 / 5.0 + 32.0),
              "K":    (lambda x: x - 273.15, lambda x: x + 273.15)},
    "m/min": {"m/min": (lambda x: x, lambda x: x),
              "ft/min": (lambda x: x * 0.3048, lambda x: x / 0.3048),
              "m/s": (lambda x: x * 60.0, lambda x: x / 60.0)},
    "bar":   {"bar": (lambda x: x, lambda x: x),
              "psi": (lambda x: x * 0.0689476, lambda x: x / 0.0689476),
              "kPa": (lambda x: x * 0.01, lambda x: x / 0.01),
              "MPa": (lambda x: x * 10.0, lambda x: x / 10.0)},
    "mm/s":  {"mm/s": (lambda x: x, lambda x: x),
              "in/s": (lambda x: x * 25.4, lambda x: x / 25.4)},
    "pct":   {"pct": (lambda x: x, lambda x: x),
              "frac": (lambda x: x * 100.0, lambda x: x / 100.0)},
}

PASSTHROUGH = ["action", "intended_action", "rct_arm"]   # optional operator-log columns


def to_canonical_value(x, unit: str, canonical: str):
    table = SUPPORTED_UNITS.get(canonical)
    if table is None:                       # a unit without conversions (e.g. kscmh): the plant must already use it
        if unit != canonical:
            raise ValueError(f"cannot convert '{unit}' to '{canonical}'")
        return x
    return table[unit][0](x)


def from_canonical_value(x, unit: str, canonical: str):
    table = SUPPORTED_UNITS.get(canonical)
    if table is None:
        if unit != canonical:
            raise ValueError(f"cannot convert '{canonical}' to '{unit}'")
        return x
    return table[unit][1](x)


def to_canonical_frame(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rename columns, convert units, attach recipe and optional operator-log columns."""
    out = pd.DataFrame(index=raw.index)
    out["timestamp"] = pd.to_datetime(raw[cfg["timestamp_column"]])
    out["recipe"] = raw[cfg["recipe_column"]].astype(object)
    for col, spec in cfg["columns"].items():
        if col not in raw.columns:
            raise KeyError(f"raw data lacks column '{col}' required by the plant config")
        sig = spec["signal"]
        out[sig] = to_canonical_value(pd.to_numeric(raw[col], errors="coerce"), spec["unit"], canonical_unit(cfg, sig))
    for col in PASSTHROUGH:
        if col in raw.columns:
            out[col] = raw[col].values
    label_col = cfg.get("label_column", "outcome")
    if label_col in raw.columns:
        out["label"] = raw[label_col].values
    extra = [c for c in PASSTHROUGH + ["label"] if c in out.columns]
    return out[["timestamp", "recipe", *signals_of(cfg), *extra]]


def to_raw_frame(canon: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Inverse of the adapter: used to write synthetic data in each plant's native format."""
    out = pd.DataFrame(index=canon.index)
    out[cfg["timestamp_column"]] = canon["timestamp"]
    out[cfg["recipe_column"]] = canon["recipe"]
    for col, spec in cfg["columns"].items():
        sig = spec["signal"]
        out[col] = from_canonical_value(canon[sig], spec["unit"], canonical_unit(cfg, sig))
    for col in PASSTHROUGH:
        if col in canon.columns:
            out[col] = canon[col].values
    if "label" in canon.columns:
        out[cfg.get("label_column", "outcome")] = canon["label"].values
    return out


def regularize(df: pd.DataFrame, resolution_min: int) -> tuple[pd.DataFrame, dict]:
    """Sort, drop duplicate timestamps and put the frame on a regular grid (gaps become NaN)."""
    report = {"rows_in": int(len(df))}
    df = df.sort_values("timestamp")
    dup = int(df["timestamp"].duplicated().sum())
    df = df.drop_duplicates("timestamp", keep="last").set_index("timestamp")
    full = pd.date_range(df.index.min(), df.index.max(), freq=f"{resolution_min}min")
    gaps = int(len(full) - len(df))
    df = df.reindex(full)
    df["recipe"] = df["recipe"].ffill()
    for c in PASSTHROUGH:
        if c in df.columns:
            df[c] = df[c].where(df[c].notna(), "none" if c == "action" else "")
    df.index.name = "timestamp"
    report.update(duplicates_dropped=dup, gap_rows_filled=gaps, rows_out=int(len(df)))
    return df.reset_index(), report


def load_raw_csv(path: str | Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """CSV in the plant's native format -> regular canonical frame plus a small import report."""
    raw = pd.read_csv(path)
    canon = to_canonical_frame(raw, cfg)
    canon, report = regularize(canon, cfg["resolution_min"])
    report["missing_share"] = {s: float(canon[s].isna().mean()) for s in signals_of(cfg)}
    report["unknown_recipes"] = sorted(set(canon["recipe"].dropna().unique()) - set(cfg.get("recipes", {})))
    return canon, report
