"""State and horizon models (CatBoost), training helpers, fine-tuning and persistence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .features import FEATURES, build_features
from .quality import flag_frame

CLASSES = ["ok", "overheat", "undercooked", "moisture", "mechanical"]
DEFAULT_PARAMS = dict(depth=6, learning_rate=0.1, l2_leaf_reg=3.0, iterations=300)
_BASE = dict(verbose=False, allow_writing_files=False, thread_count=2, random_seed=42)


def prepare(df: pd.DataFrame, cfg: dict, mode: str = "relative") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features + clean mask for a contiguous single-plant history.

    Rows are dropped when features are undefined or a critical sensor was flagged in the window,
    mirroring production, where no advice is produced on a faulty window.
    """
    F = build_features(df, cfg, mode)
    flags = flag_frame(df, cfg)
    bad = (flags[cfg["quality"]["critical"]] != "").any(axis=1).astype(float).rolling(7, min_periods=1).max() > 0
    ok = F.notna().all(axis=1) & ~bad
    return F, ok.to_frame("clean")


def horizon_target(label: pd.Series, h: int) -> pd.Series:
    """1 if the plant is in any deviation class h steps from now."""
    dev = (label != "ok").astype(float)
    dev[label.isna()] = np.nan
    return dev.shift(-h)


def make_state_model(params: dict | None = None, classes: list[str] | None = None, **over) -> CatBoostClassifier:
    classes = list(classes or CLASSES)
    p = {**DEFAULT_PARAMS, **(params or {}), **over}
    return CatBoostClassifier(loss_function="MultiClass", classes_count=len(classes),
                              class_names=classes, early_stopping_rounds=40, **_BASE, **p)


def make_binary_model(params: dict | None = None, **over) -> CatBoostClassifier:
    p = {**DEFAULT_PARAMS, **(params or {}), **over}
    p["iterations"] = min(p["iterations"], 250)
    return CatBoostClassifier(loss_function="Logloss", early_stopping_rounds=30, **_BASE, **p)


def fit_state(X: pd.DataFrame, y: np.ndarray, params: dict | None = None, eval_set=None,
              init_model: CatBoostClassifier | None = None, weight: np.ndarray | None = None,
              features: list[str] | None = None, classes: list[str] | None = None, **over) -> CatBoostClassifier:
    m = make_state_model(params, classes, **over)
    kw = dict(eval_set=eval_set) if eval_set is not None else {}
    if eval_set is None:
        m.set_params(early_stopping_rounds=None)
    m.fit(X[features or FEATURES], y, sample_weight=weight, init_model=init_model, **kw)
    return m


def fit_binary(X: pd.DataFrame, y: np.ndarray, params: dict | None = None, eval_set=None,
               init_model: CatBoostClassifier | None = None, **over) -> CatBoostClassifier:
    m = make_binary_model(params, **over)
    kw = dict(eval_set=eval_set) if eval_set is not None else {}
    if eval_set is None:
        m.set_params(early_stopping_rounds=None)
    m.fit(X[FEATURES], y, init_model=init_model, **kw)
    return m


class ModelBundle:
    """A state model plus one binary model per forecast horizon."""

    def __init__(self, state: CatBoostClassifier, horizons: dict[int, CatBoostClassifier], params: dict | None = None,
                 features: list[str] | None = None):
        self.state, self.horizons, self.params = state, horizons, params or {}
        self.features = list(features) if features else FEATURES      # other families bring their own feature list
        self.classes = [str(c) for c in state.classes_]
        self.ok_idx = self.classes.index("ok")

    def proba_state(self, F: pd.DataFrame) -> np.ndarray:
        return self.state.predict_proba(F[self.features])

    def proba_horizon(self, F: pd.DataFrame) -> dict[int, np.ndarray]:
        return {h: m.predict_proba(F[self.features])[:, 1] for h, m in self.horizons.items()}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.state.save_model(str(directory / "state.cbm"))
        for h, m in self.horizons.items():
            m.save_model(str(directory / f"horizon_{h}.cbm"))
        meta = {"horizons": sorted(self.horizons), "params": self.params}
        if self.features != FEATURES:
            meta["features"] = self.features
        (directory / "bundle.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: Path) -> "ModelBundle":
        meta = json.loads((directory / "bundle.json").read_text())
        st = CatBoostClassifier()
        st.load_model(str(directory / "state.cbm"))
        hz = {}
        for h in meta["horizons"]:
            m = CatBoostClassifier()
            m.load_model(str(directory / f"horizon_{h}.cbm"))
            hz[int(h)] = m
        return cls(st, hz, meta.get("params"), meta.get("features"))


def train_bundle(frames: list[tuple[pd.DataFrame, dict]], horizons: list[int], params: dict | None = None,
                 stride: int = 2, val_frac: float = 0.2, mode: str = "relative",
                 init: ModelBundle | None = None, finetune: bool = False) -> tuple[ModelBundle, dict]:
    """Train (or fine-tune) a bundle on one or several plants.

    frames: list of (labelled canonical frame, plant config). The LAST val_frac of each plant's
    timeline is held out for early stopping, never a random split (time series).
    """
    parts_tr, parts_va = [], []
    for df, cfg in frames:
        F, ok = prepare(df, cfg, mode)
        lab = df["label"].reset_index(drop=True)
        F = F.reset_index(drop=True)
        ok = (ok["clean"] & df["label"].notna().to_numpy()).reset_index(drop=True)
        hz = {h: horizon_target(lab, h) for h in horizons}
        cut = int(len(df) * (1 - val_frac))
        for rng_, bucket in ((range(0, cut), parts_tr), (range(cut, len(df)), parts_va)):
            idx = np.array(list(rng_))
            keep = idx[ok.to_numpy()[idx]]
            if bucket is parts_tr:
                keep = keep[::stride]
            part = F.iloc[keep].copy()
            part["_y"] = lab.iloc[keep].to_numpy()
            for h in horizons:
                part[f"_h{h}"] = hz[h].iloc[keep].to_numpy()
            bucket.append(part)
    tr, va = pd.concat(parts_tr), pd.concat(parts_va)
    init_state = init.state if (init is not None and finetune) else None

    kw = {}
    if finetune:
        kw = dict(iterations=120, learning_rate=0.05)
    state = fit_state(tr, tr["_y"].to_numpy(), params, eval_set=(va[FEATURES], va["_y"].to_numpy()),
                      init_model=init_state, **kw)
    hz_models = {}
    for h in horizons:
        trh, vah = tr[tr[f"_h{h}"].notna()], va[va[f"_h{h}"].notna()]
        init_h = init.horizons[h] if (init is not None and finetune) else None
        hz_models[h] = fit_binary(trh, trh[f"_h{h}"].astype(int).to_numpy(), params,
                                  eval_set=(vah[FEATURES], vah[f"_h{h}"].astype(int).to_numpy()),
                                  init_model=init_h, **kw)
    info = {"n_train": int(len(tr)), "n_val": int(len(va)), "finetuned": bool(finetune and init is not None)}
    return ModelBundle(state, hz_models, params), info
