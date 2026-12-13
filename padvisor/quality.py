"""Sensor quality checks. A recommendation built on a broken sensor is worse than none."""
from __future__ import annotations

import pandas as pd

from .config import signals_of

STATUSES = ("missing", "out_of_range", "stuck", "spike")


def stuck_windows(cfg: dict) -> dict[str, int]:
    """Per-signal 'stuck' window: sampled analysers repeat values by design, so they need a longer one."""
    q = cfg["quality"]
    by = q.get("stuck_window_by_signal") or {}
    return {s: int(by.get(s, q["stuck_window"])) for s in signals_of(cfg)}


def flag_frame(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-row, per-signal status ('' when healthy) for a contiguous single-plant history."""
    q = cfg["quality"]
    signals = signals_of(cfg)
    out = pd.DataFrame("", index=df.index, columns=signals, dtype=object)
    windows = stuck_windows(cfg)
    for s in signals:
        w = windows[s]
        x = df[s].astype(float)
        lo, hi = cfg["valid_range"][s]
        stuck = (x.rolling(w, min_periods=w).max() == x.rolling(w, min_periods=w).min()) & x.notna()
        med = x.shift(1).rolling(5, min_periods=3).median()
        spike = (x - med).abs() > q["max_step"][s]
        status = pd.Series("", index=df.index, dtype=object)
        status[spike.fillna(False)] = "spike"
        status[stuck] = "stuck"
        status[(x < lo) | (x > hi)] = "out_of_range"
        status[x.isna()] = "missing"
        out[s] = status
    return out


def check_window(window: pd.DataFrame, cfg: dict) -> dict:
    """Status of the latest row of an online window."""
    need = max(max(stuck_windows(cfg).values()), 6)
    tail = window.iloc[-max(need + 6, 12):]
    last = flag_frame(tail, cfg).iloc[-1]
    signals = signals_of(cfg)
    status = {s: (last[s] or "ok") for s in signals}
    faulty = [s for s in signals if status[s] != "ok"]
    critical = [s for s in faulty if s in cfg["quality"]["critical"]]
    return {"status": status, "faulty": faulty, "critical_faulty": critical, "trusted": not critical}


def impute_noncritical(window: pd.DataFrame, report: dict, cfg: dict) -> pd.DataFrame:
    """Replace a faulty NON-critical signal in the last row by its last healthy value."""
    w = window.copy()
    for s in report["faulty"]:
        if s in cfg["quality"]["critical"]:
            continue
        prev = w[s].iloc[:-1].dropna()
        ref = cfg.get("context_refs", {}).get(s, {}).get("ref")
        w.iloc[-1, w.columns.get_loc(s)] = prev.iloc[-1] if len(prev) else ref
    return w


def evaluate_detector(df: pd.DataFrame, cfg: dict) -> dict:
    """Recall/precision against the simulator's fault ground truth (columns fault_<signal>)."""
    flags = flag_frame(df, cfg)
    res: dict = {"by_kind": {}, "critical": {}}
    crit = cfg["quality"]["critical"]
    tp = fn = fp = 0
    for kind_code, kind in ((1, "stuck"), (2, "dropout"), (3, "spike")):
        k_tp = k_n = 0
        for s in crit:
            truth = df[f"fault_{s}"].to_numpy() == kind_code
            hit = (flags[s].to_numpy() != "")
            k_tp += int((truth & hit).sum())
            k_n += int(truth.sum())
        res["by_kind"][kind] = {"recall": k_tp / k_n if k_n else None, "n": k_n}
    for s in crit:
        truth = df[f"fault_{s}"].to_numpy() > 0
        hit = (flags[s].to_numpy() != "")
        tp += int((truth & hit).sum())
        fn += int((truth & ~hit).sum())
        fp += int((~truth & hit).sum())
    res["critical"] = {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                       "n_fault_rows": tp + fn, "false_flags": fp}
    return res


def calibrate_quality(normal: pd.DataFrame, cfg: dict, step_sigmas: float = 10.0) -> dict:
    """Propose per-plant quality thresholds from a stretch of NORMAL history (never from faulty data).

    stuck window: longer than the longest run of identical consecutive values seen in healthy operation
    (sampled analysers and coarse sensors repeat values legitimately).
    max step: the larger of step_sigmas robust standard deviations and 1.25x the largest deviation from the recent median
    seen in healthy operation. Step-like signals (a sampled analyser holds a value, then jumps) have a tiny robust
    spread but legitimate large jumps, so a spread-only rule flags them; the historical-maximum term covers that case.
    """
    import numpy as np

    base = cfg["quality"]["stuck_window"]
    by_signal: dict[str, int] = {}
    max_step: dict[str, float] = {}
    for s in signals_of(cfg):
        x = normal[s].astype(float).to_numpy()
        change = np.flatnonzero(np.r_[True, np.diff(x) != 0, True])
        longest = int(np.diff(change).max()) if len(change) > 1 else len(x)
        if longest + 2 > base:
            by_signal[s] = longest + 2
        med = pd.Series(x).shift(1).rolling(5, min_periods=3).median().to_numpy()
        dev = (x - med)[~np.isnan(med)]
        mad = float(np.median(np.abs(dev - np.median(dev))))
        max_step[s] = max(step_sigmas * 1.4826 * mad, 1.25 * float(np.abs(dev).max()), 1e-9)
    return {"stuck_window_by_signal": by_signal, "max_step": max_step}
