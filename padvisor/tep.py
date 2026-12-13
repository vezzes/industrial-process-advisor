"""Tennessee Eastman Process benchmark: loading, labelling and conversion through the framework's adapter.

Data (not stored in the repository): python scripts/fetch_tep.py. Per fault k there is one training run (480 samples,
fault active from the start) and one testing run (960 samples, fault introduced at sample 160); 3-minute sampling,
52 variables = XMEAS(1..41) + XMV(1..11). Normal: d00 (500 training samples, stored transposed) and d00_te (960).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .adapters import to_canonical_frame
from .config import ROOT, signals_of
from .diagnosis import Run

TEP_DIR = ROOT / "data" / "tep"
FAULTS = list(range(1, 22))
ONSET_TEST = 160
NATIVE = [f"XMEAS({i})" for i in range(1, 42)] + [f"XMV({i})" for i in range(1, 12)]


def class_id(k: int) -> str:
    return f"idv_{k:02d}"


def load_matrices(directory: Path = TEP_DIR) -> dict:
    d = Path(directory)
    if not (d / "d00.dat").exists():
        raise FileNotFoundError(f"TEP data not found in {d}; run: python scripts/fetch_tep.py")
    out = {"normal_train": np.loadtxt(d / "d00.dat").T, "normal_test": np.loadtxt(d / "d00_te.dat"),
           "train": {k: np.loadtxt(d / f"d{k:02d}.dat") for k in FAULTS},
           "test": {k: np.loadtxt(d / f"d{k:02d}_te.dat") for k in FAULTS}}
    assert out["normal_train"].shape == (500, 52) and out["normal_test"].shape == (960, 52)
    assert all(v.shape == (480, 52) for v in out["train"].values()) and all(v.shape == (960, 52) for v in out["test"].values())
    return out


def raw_frame(X: np.ndarray, labels: list[str], run_index: int) -> pd.DataFrame:
    """A run as a plant historian would export it: native column names, timestamps, outcome labels."""
    raw = pd.DataFrame(X, columns=NATIVE)
    raw.insert(0, "timestamp", pd.Timestamp("2026-01-01") + pd.Timedelta(days=3 * run_index) + pd.to_timedelta(np.arange(len(X)) * 3, unit="min"))
    raw.insert(1, "recipe", "base_case")
    raw["outcome"] = labels
    return raw


def make_runs(cfg: dict, directory: Path = TEP_DIR) -> tuple[list[Run], list[Run]]:
    """Training and testing runs, each passed through the framework's adapter (native columns -> canonical frame)."""
    m = load_matrices(directory)
    train: list[Run] = []
    test: list[Run] = []
    i = 0

    def add(bucket, name, X, labels, onset, fault):
        nonlocal i
        df = to_canonical_frame(raw_frame(X, labels, i), cfg)
        assert list(df.columns[2:2 + 52]) == signals_of(cfg)
        bucket.append(Run(name, df, onset, fault))
        i += 1

    add(train, "normal_train", m["normal_train"], ["ok"] * 500, None, "ok")
    for k in FAULTS:
        add(train, f"fault{k:02d}_train", m["train"][k], [class_id(k)] * 480, 0, class_id(k))
    add(test, "normal_test", m["normal_test"], ["ok"] * 960, None, "ok")
    for k in FAULTS:
        add(test, f"fault{k:02d}_test", m["test"][k], ["ok"] * ONSET_TEST + [class_id(k)] * (960 - ONSET_TEST), ONSET_TEST, class_id(k))
    return train, test


def trip_row(df: pd.DataFrame, cfg: dict, min_tail: int = 10) -> int | None:
    """First row from which every XMEAS(1..22) column is constant until the end of the file (the plant has shut down).

    Faults 6 and 18 push the simulated plant to a safety limit; the files keep going with frozen values. Those rows carry
    no information about a running process, so they are reported separately.
    """
    cols = [c for c in signals_of(cfg) if c.startswith("xmeas_") and int(c.split("_")[1]) <= 22]
    X = df[cols].to_numpy(float)
    changed = np.abs(np.diff(X, axis=0)) > 0
    last = [np.flatnonzero(changed[:, j]).max() + 1 if changed[:, j].any() else 0 for j in range(X.shape[1])]
    row = int(max(last))
    return row if len(df) - row >= min_tail else None
