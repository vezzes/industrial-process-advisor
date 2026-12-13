"""Onboarding a plant: from labelled history to a versioned, gated advisor.

Steps: fine-tune (or train) -> calibrate on the plant's own recent data -> conformal sets ->
OOD detector -> response gains from operator logs and step tests -> save a version ->
measure shadow-mode metrics on held-out data -> mark the version approved or shadow-only.

Needs from a new plant: a config YAML, a raw CSV in the plant's native format, outcome labels
aligned to time (inspection or lab results), and, if available, an operator log of actions.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import config_hash, validate_config
from .evaluation import shadow_metrics
from .models import ModelBundle, horizon_target, prepare, train_bundle
from .registry import (ARTIFACTS, data_snapshot_hash, evaluate_gates, next_version, save_plant_version)
from .response import (choose_gains, default_prior, estimate_adjusted, estimate_naive, estimate_rct)
from .uncertainty import ConformalSets, OODDetector, RiskCalibrator, calibrated_probs


def fit_calibration(bundle: ModelBundle, cal_df: pd.DataFrame, cfg: dict) -> tuple[dict, ConformalSets, dict]:
    """Calibrators for state risk and each horizon, plus conformal sets, from the plant's own data."""
    F, ok = prepare(cal_df, cfg)
    m = ok["clean"].to_numpy()
    lab = cal_df["label"].reset_index(drop=True)
    y = lab.to_numpy()[m]
    P = bundle.proba_state(F[m])
    state_cal = RiskCalibrator().fit(1.0 - P[:, bundle.ok_idx], (y != "ok").astype(int))
    horizon_cal = {}
    for h in bundle.horizons:
        tgt = horizon_target(lab, h).to_numpy()[m]
        valid = ~np.isnan(tgt)
        raw = bundle.proba_horizon(F[m])[h][valid]
        horizon_cal[h] = RiskCalibrator().fit(raw, tgt[valid].astype(int))
    Pc = calibrated_probs(P, bundle.ok_idx, state_cal)
    y_idx = np.array([bundle.classes.index(c) for c in y])
    conf = ConformalSets(cfg["uncertainty"]["conformal_alpha"]).fit(Pc, y_idx)
    info = {"n_cal": int(m.sum()), "state_method": state_cal.method,
            "horizon_methods": {h: c.method for h, c in horizon_cal.items()}, "conformal_q": conf.q}
    return {"state": state_cal, "horizon": horizon_cal}, conf, info


def estimate_plant_gains(df: pd.DataFrame, cfg: dict, pooled: dict | None = None) -> tuple[dict, dict]:
    est = {"naive": estimate_naive(df, cfg), "adjusted": estimate_adjusted(df, cfg), "rct": estimate_rct(df, cfg)}
    gains = choose_gains(est["rct"], est["adjusted"], default_prior(cfg, pooled), cfg)
    return gains, est


def onboard_plant(cfg: dict, df: pd.DataFrame, *, base: ModelBundle | None, params: dict | None,
                  test_df: pd.DataFrame, pooled_gains: dict | None = None, version: str | None = None,
                  base_name: str = "", notes: str = "", forecast_validated: bool = False,
                  root=ARTIFACTS, n_eval: int = 200) -> dict:
    errors, _ = validate_config(cfg)
    if errors:
        raise ValueError("config invalid: " + "; ".join(errors))
    from .advisor import Advisor

    df = df.reset_index(drop=True)
    cut = int(len(df) * 0.75)
    fit_df, cal_df = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
    horizons = cfg["policy"]["horizons_steps"]

    bundle, train_info = train_bundle([(fit_df, cfg)], horizons, params, init=base, finetune=base is not None)
    calibrators, conformal, cal_info = fit_calibration(bundle, cal_df, cfg)
    F_all, ok_all = prepare(df, cfg)
    ood = OODDetector(cfg["uncertainty"]["ood_quantile"]).fit(F_all[ok_all["clean"].to_numpy()])
    gains, est = estimate_plant_gains(df, cfg, pooled_gains)

    version = version or next_version(cfg["plant_id"], root)
    meta = {
        "status": "pending", "notes": notes, "config_hash": config_hash(cfg), "base_model": base_name or "none",
        "trained_on": {"rows": int(len(df)), "days": round(len(df) * cfg["resolution_min"] / 1440, 1),
                       "start": str(df["timestamp"].iloc[0]), "end": str(df["timestamp"].iloc[-1]),
                       "snapshot": data_snapshot_hash(df[["timestamp", "recipe", "label"]])},
        "training": train_info, "calibration": cal_info, "forecast_validated": forecast_validated,
        "response_sources": {s: g["source"] for s, g in gains.items()},
    }
    policy = {"warn_risk": cfg["policy"]["warn_risk"], "alert_risk": cfg["policy"]["alert_risk"],
              "min_gain": cfg["policy"]["min_gain"]}
    save_plant_version(cfg["plant_id"], version, bundle=bundle, calibrators=calibrators, conformal=conformal,
                       ood=ood, gains=gains, policy=policy, metadata=meta, make_latest=False, root=root)

    advisor = Advisor(cfg["plant_id"], version, root=root, cfg=cfg)
    sm = shadow_metrics(advisor, cfg, test_df, n_eval)
    gates = evaluate_gates(sm["gate_inputs"], cfg["gates"])
    meta.update(status="approved" if gates["_all_passed"] else "shadow_only", gates=gates,
                shadow={k: v for k, v in sm.items() if k != "gate_inputs"})
    d = root / cfg["plant_id"] / version
    (d / "metadata.json").write_text(json.dumps({"plant_id": cfg["plant_id"], "version": version,
                                                  "created": json.loads((d / "metadata.json").read_text())["created"],
                                                  **meta}, indent=2, default=float))
    # the newest version becomes live; the gates decide whether it is advisory or shadow-only
    from .registry import set_latest
    set_latest(cfg["plant_id"], version, root)
    return {"version": version, "gains": gains, "response_estimates": est, "metrics": sm, "gates": gates,
            "status": meta["status"], "train_info": train_info, "cal_info": cal_info}
