"""Transfer study: how much is lost when a model built elsewhere is used on a new plant, and how
quickly a little local data repairs it.

Leave-one-plant-out. For each target plant T:
  * base      : pooled model trained on the OTHER plants only
  * zero_shot : base used as is (uncalibrated)
  * calib_only: base + calibrators fitted on k weeks of T (no tree updates)
  * finetune  : base continued on k weeks of T, then calibrated
  * scratch   : model trained only on the same k weeks of T, then calibrated
  * in_plant  : scratch on all of T's training period (the usual upper bound)
  * zero_shot_absolute : the same zero-shot test with raw absolute features instead of relative ones
All are evaluated on T's later test period, never on data they have seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from .models import prepare, train_bundle
from .onboard import fit_calibration
from .uncertainty import calibrated_probs, ece_score

STEPS_PER_WEEK = 7 * 288


def _score(bundle, cals, conf, test_df, cfg, mode="relative") -> dict:
    F, ok = prepare(test_df, cfg, mode)
    m = ok["clean"].to_numpy() & test_df["label"].notna().to_numpy()
    y = test_df["label"].to_numpy()[m]
    P = bundle.proba_state(F[m])
    if cals is not None:
        P = calibrated_probs(P, bundle.ok_idx, cals["state"])
    yd = (y != "ok").astype(int)
    risk = 1 - P[:, bundle.ok_idx]
    y_idx = np.array([bundle.classes.index(c) for c in y])
    out = {"auc": float(roc_auc_score(yd, risk)), "ece": ece_score(risk, yd),
           "logloss": float(log_loss(y_idx, np.clip(P, 1e-6, 1), labels=range(len(bundle.classes))))}
    if conf is not None:
        c = conf.coverage(P, y_idx)
        out.update(coverage=c["coverage"], set_size=c["avg_set_size"])
    return out


def run_transfer_study(cfgs: dict, train: dict, test: dict, params: dict | None, weeks=(1, 2, 4),
                       log=print) -> dict:
    horizons = next(iter(cfgs.values()))["policy"]["horizons_steps"]
    rows: list[dict] = []
    for target, cfg_t in cfgs.items():
        others = [p for p in cfgs if p != target]
        te, tr_t = test[target], train[target]
        log(f"  target {target}: base from {others}")
        base, _ = train_bundle([(train[p], cfgs[p]) for p in others], horizons, params)
        rows.append({"target": target, "strategy": "zero_shot", "weeks": 0, **_score(base, None, None, te, cfg_t)})

        base_abs, _ = train_bundle([(train[p], cfgs[p]) for p in others], horizons, params, mode="absolute")
        rows.append({"target": target, "strategy": "zero_shot_absolute", "weeks": 0,
                     **_score(base_abs, None, None, te, cfg_t, "absolute")})

        for k in weeks:
            d = tr_t.iloc[: k * STEPS_PER_WEEK].reset_index(drop=True)
            cut = int(len(d) * 0.75)
            cal_df = d.iloc[cut:].reset_index(drop=True)
            cals, conf, _ = fit_calibration(base, d, cfg_t)
            rows.append({"target": target, "strategy": "calib_only", "weeks": k, **_score(base, cals, conf, te, cfg_t)})

            ft, _ = train_bundle([(d.iloc[:cut].reset_index(drop=True), cfg_t)], horizons, params, init=base, finetune=True)
            cals, conf, _ = fit_calibration(ft, cal_df, cfg_t)
            rows.append({"target": target, "strategy": "finetune", "weeks": k, **_score(ft, cals, conf, te, cfg_t)})

            sc, _ = train_bundle([(d.iloc[:cut].reset_index(drop=True), cfg_t)], horizons, params)
            cals, conf, _ = fit_calibration(sc, cal_df, cfg_t)
            rows.append({"target": target, "strategy": "scratch", "weeks": k, **_score(sc, cals, conf, te, cfg_t)})

        cut = int(len(tr_t) * 0.75)
        up, _ = train_bundle([(tr_t.iloc[:cut].reset_index(drop=True), cfg_t)], horizons, params)
        cals, conf, _ = fit_calibration(up, tr_t.iloc[cut:].reset_index(drop=True), cfg_t)
        rows.append({"target": target, "strategy": "in_plant", "weeks": round(len(tr_t) / STEPS_PER_WEEK, 1),
                     **_score(up, cals, conf, te, cfg_t)})
    return {"rows": rows, "summary": summarize_transfer(rows)}


def summarize_transfer(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out: dict = {"per_target": {}}
    for t, g in df.groupby("target"):
        up = float(g[g.strategy == "in_plant"]["auc"].iloc[0])
        zs = float(g[g.strategy == "zero_shot"]["auc"].iloc[0])
        za = float(g[g.strategy == "zero_shot_absolute"]["auc"].iloc[0])
        ft = g[g.strategy == "finetune"].sort_values("weeks")
        rec = next((int(r.weeks) for r in ft.itertuples() if r.auc >= up - 0.005), None)
        out["per_target"][t] = {"auc_in_plant": up, "auc_zero_shot": zs, "auc_zero_shot_absolute": za,
                                "transfer_loss_relative": up - zs, "transfer_loss_absolute_features": up - za,
                                "weeks_to_within_0.005_auc": rec,
                                "ece_zero_shot": float(g[g.strategy == "zero_shot"]["ece"].iloc[0])}
    pt = out["per_target"].values()
    out["mean"] = {k: float(np.mean([v[k] for v in pt])) for k in
                   ("auc_in_plant", "auc_zero_shot", "auc_zero_shot_absolute", "transfer_loss_relative",
                    "transfer_loss_absolute_features")}
    return out
