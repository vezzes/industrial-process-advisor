"""Shadow-mode evaluation: how the advisor would have done on a held-out period.

Classification, calibration, conformal coverage and the sensor-fault detector are measured on
real model outputs. Recommendation quality is measured in the synthetic plant: the top action is
applied under the TRUE physics and we check whether the deviation disappears. That last part can
only be done in a simulator; on a real line it needs the pilot protocol in impact.py.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from .features import FEATURES
from .models import prepare
from .quality import evaluate_detector
from .simulator import counterfactual_values, truth_label
from .uncertainty import calibrated_probs, ece_score


def classification_metrics(art, cfg: dict, test_df: pd.DataFrame) -> dict:
    F, ok = prepare(test_df, cfg)
    m = ok["clean"].to_numpy()
    y = test_df["label"].to_numpy()[m]
    Fm = F[m]
    b = art.bundle
    P = calibrated_probs(b.proba_state(Fm), b.ok_idx, art.calibrators["state"])
    Praw = b.proba_state(Fm)
    yd = (y != "ok").astype(int)
    risk, risk_raw = 1 - P[:, b.ok_idx], 1 - Praw[:, b.ok_idx]
    y_idx = np.array([b.classes.index(c) for c in y])
    cov = art.conformal.coverage(P, y_idx)
    pred = np.array(b.classes)[P.argmax(1)]
    per_class = {c: float(((pred == c) & (y == c)).sum() / max((y == c).sum(), 1)) for c in b.classes}
    horizon = {}
    for h, mdl in b.horizons.items():
        tgt = (pd.Series(test_df["label"].to_numpy()) != "ok").astype(float).shift(-h).to_numpy()[m]
        valid = ~np.isnan(tgt)
        rh = art.calibrators["horizon"][h].transform(mdl.predict_proba(Fm[valid][FEATURES])[:, 1])
        horizon[h * cfg["resolution_min"]] = {"auc": float(roc_auc_score(tgt[valid], rh)), "ece": ece_score(rh, tgt[valid])}
    ood_flag = float(art.ood.is_ood(Fm).mean())
    return {
        "n_rows": int(m.sum()), "deviation_share": float(yd.mean()),
        "auc_deviation": float(roc_auc_score(yd, risk)),
        "ece": ece_score(risk, yd), "ece_uncalibrated": ece_score(risk_raw, yd),
        "logloss": float(log_loss(y_idx, P, labels=range(len(b.classes)))),
        "conformal_coverage": cov["coverage"], "conformal_set_size": cov["avg_set_size"],
        "recall_by_class": per_class, "horizon": horizon, "ood_false_alarm_rate": ood_flag,
    }


def _with_gains(advisor, gains: dict):
    clone = copy.copy(advisor)
    clone.art = copy.copy(advisor.art)
    clone.art.gains = gains
    return clone


def recommendation_eval(advisor, cfg: dict, test_df: pd.DataFrame, n_cases: int = 200, seed: int = 5) -> dict:
    """Resolution rate of top-1 advice versus doing nothing / a random action, plus the false-alert rate."""
    rng = np.random.default_rng(seed)
    F, ok = prepare(test_df, cfg)
    clean = ok["clean"].to_numpy()
    lab = test_df["label"].to_numpy()
    idx_dev = np.flatnonzero(clean & (lab != "ok") & (np.arange(len(test_df)) >= 12))
    idx_ok = np.flatnonzero(clean & (lab == "ok") & (np.arange(len(test_df)) >= 12))
    idx_dev = rng.choice(idx_dev, size=min(n_cases, len(idx_dev)), replace=False)
    idx_ok = rng.choice(idx_ok, size=min(n_cases, len(idx_ok)), replace=False)
    nominal = _with_gains(advisor, {s: {**g, "gain": 1.0} for s, g in advisor.art.gains.items()})
    acting = [a["id"] for a in cfg["actions"] if a["id"] != "none"]
    sig = list(cfg["signals"])

    def resolves(row, action_id: str | None) -> bool:
        v = {s: float(row[s]) for s in sig}
        if action_id and action_id != "none":
            v = counterfactual_values(cfg, v, action_id)
        return truth_label(cfg, v, cfg["recipes"][row["recipe"]]) == "ok"

    res = {"none": [], "random": [], "advisor": [], "advisor_nominal": []}
    esc = 0
    for i in idx_dev:
        w = test_df.iloc[i - 11:i + 1]
        row = test_df.iloc[i]
        res["none"].append(resolves(row, None))
        res["random"].append(resolves(row, acting[int(rng.integers(len(acting)))]))
        for key, adv in (("advisor", advisor), ("advisor_nominal", nominal)):
            a = adv.advise(w)
            top = a["recs"][0]["id"] if a["recs"] else None
            if key == "advisor" and top is None:
                esc += 1
            res[key].append(resolves(row, top))
    fa = [advisor.advise(test_df.iloc[i - 11:i + 1])["status"] in ("warn", "alert") for i in idx_ok]
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out.update(n_cases=int(len(idx_dev)), escalated_share=esc / max(len(idx_dev), 1),
               false_alert_rate=float(np.mean(fa)), resolution_gain=out["advisor"] - out["none"])
    return out


def shadow_metrics(advisor, cfg: dict, test_df: pd.DataFrame, n_cases: int = 200) -> dict:
    cls = classification_metrics(advisor.art, cfg, test_df)
    faults = evaluate_detector(test_df, cfg) if "fault_heat_1" in test_df.columns else {"critical": {"recall": None}}
    # Whether advice fixes deviations can be tested only where the physics is known (the simulator).
    # On a real plant it stays unmeasured until a randomised pilot provides the evidence.
    rec = recommendation_eval(advisor, cfg, test_df, n_cases) if "simulator" in cfg else None
    gate_inputs = {"auc_deviation": cls["auc_deviation"], "ece": cls["ece"],
                   "conformal_coverage": cls["conformal_coverage"],
                   "fault_recall": faults["critical"]["recall"],
                   "resolution_gain": rec["resolution_gain"] if rec else None}
    return {"classification": cls, "faults": faults, "recommendation": rec, "gate_inputs": gate_inputs}


# ----------------------------------------------------------------------------- out-of-distribution
def ood_study(art, cfg: dict, normal_df: pd.DataFrame, stress_df: pd.DataFrame) -> dict:
    """Does the OOD detector stay quiet on normal data and speak up in a regime it has never seen?"""
    Fn, okn = prepare(normal_df, cfg)
    Fs, oks = prepare(stress_df, cfg)
    sn, ss = art.ood.score(Fn[okn["clean"].to_numpy()]), art.ood.score(Fs[oks["clean"].to_numpy()])
    big = 1e9
    y = np.r_[np.zeros(len(sn)), np.ones(len(ss))]
    s = np.r_[np.minimum(sn, big), np.minimum(ss, big)]
    return {"auc_normal_vs_novel": float(roc_auc_score(y, s)),
            "flag_rate_normal": float((sn > art.ood.threshold).mean()),
            "flag_rate_novel": float((ss > art.ood.threshold).mean()),
            "novel_regime": "3x process and sensor noise plus a drifting zone imbalance"}


# ----------------------------------------------------------------------------- response study
def response_study(cfgs: dict, seeds=(0, 1, 2), days: int = 42) -> dict:
    """Naive vs observational-adjusted vs randomised gains, and the final shrunk gain, against simulator truth."""
    from .response import (RESP_SIGNALS, choose_gains, default_prior, estimate_adjusted, estimate_naive,
                           estimate_rct)
    from .simulator import simulate, true_gain_30min

    S = ["heat_1", "heat_2", "speed", "moisture", "pressure"]
    err: dict[str, list] = {k: [] for k in ("flat_prior", "naive", "adjusted", "rct_raw", "final")}
    by_signal: dict[str, dict] = {s: {k: [] for k in err} for s in S}
    n_events: dict[str, list] = {"rct": [], "logs": []}
    plants = list(cfgs)
    for seed in seeds:
        est = {}
        for p in plants:
            df = simulate(cfgs[p], days, seed=3000 + seed)
            est[p] = (estimate_naive(df, cfgs[p]), estimate_adjusted(df, cfgs[p]), estimate_rct(df, cfgs[p]))
        first = {p: choose_gains(est[p][2], est[p][1], default_prior(cfgs[p]), cfgs[p]) for p in plants}
        for p in plants:
            pooled = {s: float(np.mean([first[q][s]["gain"] for q in plants if q != p])) for s in RESP_SIGNALS}
            fin = choose_gains(est[p][2], est[p][1], default_prior(cfgs[p], pooled), cfgs[p])
            for s in S:
                truth = true_gain_30min(cfgs[p], s)
                vals = {"flat_prior": 0.75, "naive": est[p][0][s]["gain"], "adjusted": est[p][1][s]["gain"],
                        "rct_raw": est[p][2][s]["gain"], "final": fin[s]["gain"]}
                for k, v in vals.items():
                    if v is not None:
                        err[k].append(v - truth)
                        by_signal[s][k].append(v - truth)
                n_events["rct"].append(est[p][2][s]["n"])
                n_events["logs"].append(est[p][1][s]["n"])

    def stats(v):
        v = np.asarray(v, float)
        return {"bias": float(v.mean()), "mae": float(np.abs(v).mean()), "rmse": float(np.sqrt((v ** 2).mean())), "n": int(len(v))}

    return {"overall": {k: stats(v) for k, v in err.items()},
            "by_signal_bias": {s: {k: float(np.mean(v)) if v else None for k, v in d.items()} for s, d in by_signal.items()},
            "median_events_per_signal": {k: float(np.median(v)) for k, v in n_events.items()},
            "runs": f"{len(plants)} plants x {len(seeds)} seeds x {days} days",
            "note": "gain = share of the commanded change realised after 30 minutes; truth known only in the simulator"}
