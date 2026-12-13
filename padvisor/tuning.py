"""Optuna: base-model hyperparameters (single objective) and the alerting policy (multi-objective).

The policy question is a real trade-off. A low alert threshold catches more deviations and fixes
more of them, but floods operators with false alerts (alert fatigue). NSGA-II returns the whole
Pareto front of (share of deviations fixed, false-alert rate); a plant picks its point on it.
"""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss

from .features import FEATURES
from .models import fit_state, prepare
from .simulator import counterfactual_values, truth_label

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ----------------------------------------------------------------------------- base model
def tune_base_params(frames: list[tuple[pd.DataFrame, dict]], n_trials: int = 8, seed: int = 42) -> dict:
    """Time-ordered split: train on the first 75% of each plant, validate on the rest."""
    tr, va = [], []
    for df, cfg in frames:
        F, ok = prepare(df.reset_index(drop=True), cfg)
        m = ok["clean"].to_numpy() & df["label"].notna().to_numpy()
        cut = int(len(df) * 0.75)
        lab = df["label"].to_numpy()
        idx = np.flatnonzero(m)
        for part, bucket, stride in ((idx[idx < cut], tr, 3), (idx[idx >= cut], va, 3)):
            part = part[::stride]
            x = F.iloc[part].copy()
            x["_y"] = lab[part]
            bucket.append(x)
    T, V = pd.concat(tr), pd.concat(va)

    def objective(trial: optuna.Trial) -> float:
        p = dict(depth=trial.suggest_int("depth", 4, 8),
                 learning_rate=trial.suggest_float("learning_rate", 0.05, 0.25, log=True),
                 l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True), iterations=250)
        m_ = fit_state(T, T["_y"].to_numpy(), p, eval_set=(V[FEATURES], V["_y"].to_numpy()))
        classes = [str(c) for c in m_.classes_]
        y_idx = np.array([classes.index(c) for c in V["_y"]])      # integer labels: column order = model class order
        return float(log_loss(y_idx, m_.predict_proba(V[FEATURES]), labels=list(range(len(classes)))))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return {**study.best_params, "iterations": 300, "_logloss": float(study.best_value)}


# ----------------------------------------------------------------------------- policy
def build_option_table(advisor, cfg: dict, test_df: pd.DataFrame, n_each: int = 200, seed: int = 3,
                       lo: int = 0, hi: int | None = None) -> list[dict]:
    """Per-row cache: risk, and for every action its predicted gain/benefit/blocked flag and TRUE outcome."""
    rng = np.random.default_rng(seed)
    hi = hi or len(test_df)
    F, ok = prepare(test_df, cfg)
    clean = ok["clean"].to_numpy()
    lab = test_df["label"].to_numpy()
    pos = np.arange(len(test_df))
    base = clean & (pos >= max(lo, 12)) & (pos < hi)
    sig = list(cfg["signals"])
    table = []
    for is_dev, mask in ((True, base & (lab != "ok")), (False, base & (lab == "ok"))):
        idx = np.flatnonzero(mask)
        for i in rng.choice(idx, size=min(n_each, len(idx)), replace=False):
            a = advisor.advise(test_df.iloc[i - 11:i + 1])
            if a["status"] in ("sensor_fault", "novel") or a["flags"]["forced"]:
                continue
            row = test_df.iloc[i]
            v = {s: float(row[s]) for s in sig}
            sp = cfg["recipes"][row["recipe"]]
            opts = []
            for o in a["options"]:
                if o["id"] == "none":
                    continue
                resolved = truth_label(cfg, counterfactual_values(cfg, v, o["id"]), sp) == "ok"
                opts.append((o["gain"], o["benefit"], bool(o["blocked"]), bool(resolved)))
            table.append({"dev": is_dev, "risk": a["risk"], "opts": opts})
    return table


def evaluate_policy(table: list[dict], warn: float, min_gain: float) -> dict:
    fixed = n_dev = false_alert = n_ok = 0
    for r in table:
        if r["dev"]:
            n_dev += 1
            if r["risk"] >= warn:
                el = [o for o in r["opts"] if not o[2] and o[0] >= min_gain and o[1] > 0]
                if el and max(el, key=lambda o: o[1])[3]:
                    fixed += 1
        else:
            n_ok += 1
            false_alert += r["risk"] >= warn
    return {"fixed_share": fixed / max(n_dev, 1), "false_alert_rate": false_alert / max(n_ok, 1)}


def tune_policy(table: list[dict], n_trials: int = 60, seed: int = 0, max_false_alert: float = 0.08,
                start_points: list[dict] | None = None) -> dict:
    """NSGA-II over (warn_risk, min_gain). `start_points` (e.g. the plant's current policy) are always evaluated,
    so the chosen point can never be worse than the incumbent on the tuning data."""
    def objective(trial: optuna.Trial):
        r = evaluate_policy(table, trial.suggest_float("warn_risk", 0.05, 0.70), trial.suggest_float("min_gain", 0.0, 0.40))
        return r["fixed_share"], r["false_alert_rate"]

    study = optuna.create_study(directions=["maximize", "minimize"], sampler=optuna.samplers.NSGAIISampler(seed=seed))
    for sp in start_points or []:
        study.enqueue_trial({"warn_risk": float(sp["warn_risk"]), "min_gain": float(sp["min_gain"])})
    study.optimize(objective, n_trials=n_trials)
    front = sorted(({"warn_risk": t.params["warn_risk"], "min_gain": t.params["min_gain"],
                     "fixed_share": t.values[0], "false_alert_rate": t.values[1]} for t in study.best_trials),
                   key=lambda d: d["false_alert_rate"])
    ok = [d for d in front if d["false_alert_rate"] <= max_false_alert]
    chosen = max(ok, key=lambda d: (d["fixed_share"], -d["false_alert_rate"])) if ok else front[0]
    return {"front": front, "chosen": chosen, "max_false_alert": max_false_alert}
