"""Detection and diagnosis for the generic process family (no operator actions).

What is reused from the thermal family, unchanged: the sensor quality gate, the trend kernel, CatBoost multiclass training,
risk calibration, split-conformal sets, the Mahalanobis out-of-distribution detector, the versioned registry with
acceptance gates, the hash-chained audit log. What is new here: a reference learned from normal data instead of recipes,
an alarm rule defined by a false-alarm budget, block cross-validation for a plant with one run per fault, and a
diagnosis report instead of a recommendation list.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from . import registry
from .config import CHEM_DIR, load_plant, signals_of
from .features import WIN
from .models import fit_state
from .process_features import Reference, build_features, describe_feature, feature_names, ood_columns, window_features
from .quality import check_window
from .uncertainty import ConformalSets, OODDetector, RiskCalibrator, calibrated_probs


@dataclass
class Run:
    """One contiguous recording. onset = first faulty row (0: faulty from the start); None for normal runs."""
    name: str
    df: pd.DataFrame
    onset: int | None
    fault: str


@dataclass
class Table:
    """Feature rows of many runs stacked together, with bookkeeping for leak-free splitting."""
    F: np.ndarray
    y: np.ndarray
    run: np.ndarray
    pos: np.ndarray
    valid: np.ndarray       # features defined (enough history)
    steady: np.ndarray      # normal row, or a fault row past the guard period after onset
    names: list[str]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.F, columns=self.names)


def make_table(runs: list[Run], ref: Reference, guard: int) -> Table:
    Fs, ys, rr, pp, vs, ss = [], [], [], [], [], []
    for i, r in enumerate(runs):
        F = build_features(r.df, ref).to_numpy()
        lab = r.df["label"].to_numpy().astype(object)
        pos = np.arange(len(r.df))
        Fs.append(F)
        ys.append(lab)
        rr.append(np.full(len(pos), i))
        pp.append(pos)
        valid = ~np.isnan(F).any(axis=1)
        vs.append(valid)
        ss.append(valid & ((lab == "ok") | (pos >= (r.onset or 0) + guard)))
    return Table(np.vstack(Fs), np.concatenate(ys), np.concatenate(rr), np.concatenate(pp),
                 np.concatenate(vs), np.concatenate(ss), feature_names(ref.signals))


def proba_in_order(model, X: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """predict_proba with columns in a fixed, named class order."""
    P = model.predict_proba(X)
    order = [str(c) for c in model.classes_]
    return P if order == classes else P[:, [order.index(c) for c in classes]]


# --------------------------------------------------------------------------------------------- block cross-validation
def block_folds(t: Table, folds: int) -> np.ndarray:
    """Contiguous time blocks inside every run (a plant with one run per fault cannot be split by run)."""
    fold = np.zeros(len(t.pos), int)
    for i in np.unique(t.run):
        idx = t.run == i
        fold[idx] = t.pos[idx] * folds // idx.sum()
    return fold


def oof_proba(t: Table, classes: list[str], params: dict, folds: int = 5, gap: int = 10, log=None) -> np.ndarray:
    """Out-of-fold class probabilities. A purge gap around each held-out block keeps overlapping windows apart."""
    X, mask, fold = t.frame(), t.valid & t.steady, block_folds(t, folds)
    P = np.full((len(t.pos), len(classes)), np.nan)
    for j in range(folds):
        held = fold == j
        near = np.zeros(len(held), bool)
        for i in np.unique(t.run):
            idx = t.run == i
            hp = t.pos[idx & held]
            if len(hp):
                near[idx & (t.pos >= hp.min() - gap) & (t.pos <= hp.max() + gap)] = True
        tr, te = mask & ~near, mask & held
        t0 = time.time()
        m = fit_state(X[tr], t.y[tr], params, features=t.names, classes=classes)
        P[te] = proba_in_order(m, X[te][t.names], classes)
        if log:
            log(f"    fold {j + 1}/{folds}: trained on {int(tr.sum())} rows in {time.time() - t0:.0f}s")
    return P


# --------------------------------------------------------------------------------------------- the trained system
@dataclass
class Pack:
    classes: list[str]
    names: list[str]
    ref: Reference
    model: object
    calibrator: RiskCalibrator
    conformal: ConformalSets
    ood: OODDetector
    tau_raw: float          # alarm threshold on the raw risk score (1 - P(normal)): a false-alarm-rate quantile
    consecutive: int
    params: dict
    oof: dict

    @property
    def ok_idx(self) -> int:
        return self.classes.index("ok")


def fit_pack(train_runs: list[Run], cfg: dict, ref: Reference, params: dict, folds: int = 5, gap: int = 10,
             log=print) -> Pack:
    det, sigs = cfg["detection"], signals_of(cfg)
    classes = sorted(cfg["classes"], key=lambda c: (c != "ok", c))
    t = make_table(train_runs, ref, det["guard_rows"])
    X, mask = t.frame(), t.valid & t.steady
    log(f"  training table: {int(mask.sum())} usable rows, {len(t.names)} features, {len(classes)} classes")
    P = oof_proba(t, classes, params, folds, gap, log)
    t0 = time.time()
    model = fit_state(X[mask], t.y[mask], params, features=t.names, classes=classes)
    log(f"  final model trained in {time.time() - t0:.0f}s")
    ok = classes.index("ok")
    y_idx = np.array([classes.index(c) for c in t.y])
    fault = (t.y != "ok").astype(int)
    risk_raw = 1.0 - P[:, ok]
    cal = RiskCalibrator().fit(risk_raw[mask], fault[mask])
    tau = float(np.quantile(risk_raw[mask & (fault == 0)], 1.0 - det["target_false_alarm"]))
    Pc = calibrated_probs(P[mask], ok, cal)
    conformal = ConformalSets(cfg["uncertainty"]["conformal_alpha"]).fit(Pc, y_idx[mask])
    ood = OODDetector(cfg["uncertainty"]["ood_quantile"], cols=ood_columns(sigs)).fit(X[mask])
    oof = {"auc_deviation": float(roc_auc_score(fault[mask], risk_raw[mask])), "n_rows": int(mask.sum()),
           "calibration": cal.method, "n_normal_rows": int((mask & (fault == 0)).sum())}
    return Pack(classes, t.names, ref, model, cal, conformal, ood, tau, det["consecutive"], params, oof)


# --------------------------------------------------------------------------------------------- scoring
def score_run(pack: Pack, run: Run) -> dict:
    """All per-row outputs of the system for one run (NaN / False where features are undefined)."""
    n = len(run.df)
    F = build_features(run.df, pack.ref)
    valid = ~F.isna().any(axis=1).to_numpy()
    out = {"valid": valid, "P": np.full((n, len(pack.classes)), np.nan), "risk_raw": np.full(n, np.nan),
           "risk": np.full(n, np.nan), "ood": np.zeros(n, bool), "ood_score": np.full(n, np.nan)}
    if valid.any():
        Fv = F[valid]
        P = proba_in_order(pack.model, Fv, pack.classes)
        out["P"][valid] = calibrated_probs(P, pack.ok_idx, pack.calibrator)
        out["P_raw"] = np.full((n, len(pack.classes)), np.nan)
        out["P_raw"][valid] = P
        out["risk_raw"][valid] = 1.0 - P[:, pack.ok_idx]
        out["risk"][valid] = pack.calibrator.transform(out["risk_raw"][valid])
        out["ood"][valid] = pack.ood.is_ood(Fv)
        out["ood_score"][valid] = pack.ood.score(Fv)
    return out


def confirmed(flags: np.ndarray, consecutive: int) -> np.ndarray:
    """True where this sample and the previous consecutive-1 samples were all alarms."""
    f = np.asarray(flags, int)
    return np.convolve(f, np.ones(consecutive, int), "full")[:len(f)] >= consecutive


def first_alarm_delay(flags: np.ndarray, onset: int, consecutive: int) -> int | None:
    """Samples from fault onset to the first confirmed alarm (None if never)."""
    c = confirmed(flags, consecutive)[onset:]
    idx = np.flatnonzero(c)
    return int(idx[0]) if len(idx) else None


# --------------------------------------------------------------------------------------------- explanation
class ClassConditionalOOD:
    """Extension (not in the thermal family): distance to the NEAREST known class, with a pooled covariance.

    The thermal detector measures distance from one cloud; with several known fault classes that cloud is multi-modal and
    a single Mahalanobis distance is blunt. This variant asks "is this close to ANY class I have seen?".
    """

    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, F: pd.DataFrame, y: np.ndarray) -> "ClassConditionalOOD":
        Z = np.asarray(F[self.cols], float)
        self.classes = sorted(set(y))
        self.mu = np.vstack([Z[y == c].mean(0) for c in self.classes])
        centred = np.vstack([Z[y == c] - self.mu[i] for i, c in enumerate(self.classes)])
        self.prec = LedoitWolf().fit(centred).precision_
        return self

    def score(self, F: pd.DataFrame) -> np.ndarray:
        Z = np.asarray(F[self.cols], float)
        d = [np.einsum("ij,jk,ik->i", Z - m, self.prec, Z - m) for m in self.mu]
        return np.min(d, axis=0)


class Diagnoser:
    """Online diagnosis from a short window of canonical rows, using the registry's LATEST (or a given) version."""

    def __init__(self, plant: str = "tep", version: str | None = None, root=registry.ARTIFACTS, cfg: dict | None = None):
        self.art = registry.load_plant_version(plant, version, root)
        meta = self.art.metadata
        self.cfg = cfg or load_plant(plant, config_dir=CHEM_DIR)
        self.cfg["quality"] = {**self.cfg["quality"], **meta["quality"]}          # thresholds calibrated on normal data
        self.ref = Reference.from_dict(meta["reference"])
        self.names = self.art.bundle.features
        self.classes = self.art.bundle.classes
        self.ok = self.art.bundle.ok_idx
        self.tau = float(self.art.policy["tau_raw"])
        self.consecutive = int(self.art.policy["consecutive"])
        self.signals = signals_of(self.cfg)

    def diagnose(self, window: pd.DataFrame) -> dict:
        t0 = time.time()
        k = self.consecutive
        need = WIN + k - 1
        out: dict = {"plant_id": self.cfg["plant_id"], "model_version": self.art.version,
                     "time": str(window["timestamp"].iloc[-1]) if "timestamp" in window else None}
        q = check_window(window, self.cfg)
        out["quality"] = {"faulty": q["faulty"], "status": {s: q["status"][s] for s in q["faulty"]}}
        if len(window) < max(need, 12):
            return {**out, "status": "insufficient_history", "message": f"need at least {max(need, 12)} rows"}
        F = window_features(window, self.ref, n_last=k)
        Fdf = pd.DataFrame(F, columns=self.names)
        P = proba_in_order(self.art.bundle.state, Fdf, self.classes)
        risk_raw = 1.0 - P[:, self.ok]
        Pc = calibrated_probs(P, self.ok, self.art.calibrators["state"])
        last = Pc[-1]
        top = np.argsort(-last)[:3]
        flags = risk_raw > self.tau
        status = "alarm" if flags.all() else "watch" if flags[-1] else "normal"
        cset = [self.classes[i] for i in np.flatnonzero(self.art.conformal.sets(last[None, :])[0])]
        out.update(status=status, risk=float(self.art.calibrators["state"].transform(risk_raw[-1:])[0]),
                   risk_raw=float(risk_raw[-1]), alarm_threshold_raw=self.tau,
                   top=[{"class": self.classes[i], "label": self.cfg["classes"][self.classes[i]], "p": float(last[i])} for i in top],
                   conformal_set=cset, flags={"novel": bool(self.art.ood.is_ood(Fdf.iloc[[-1]])[0]), "ambiguous": len(cset) >= 3})
        if status != "normal":
            top_class = int(top[0]) if top[0] != self.ok else int(top[1])
            sv = np.asarray(self.art.bundle.state.get_feature_importance(Pool(Fdf.iloc[[-1]][self.names]), type="ShapValues"))
            order = [str(c) for c in self.art.bundle.state.classes_]
            contrib = sv[0, order.index(self.classes[top_class]), :-1]
            idx = np.argsort(-np.abs(contrib))[:5]
            out["drivers"] = [{"feature": self.names[i], "label": describe_feature(self.names[i], self.cfg),
                               "value": float(F[-1, i]), "shap": float(contrib[i])} for i in idx]
            out["explained_class"] = self.classes[top_class]
        out["latency_ms"] = round((time.time() - t0) * 1000, 1)
        return out
