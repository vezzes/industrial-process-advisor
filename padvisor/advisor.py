"""The advisor: one call from a window of readings to a decision-ready advisory.

Pipeline for each call
  1. sensor quality check          -> no advice on a faulty critical sensor
  2. relative/trend features       -> calibrated class probabilities and 15/30/60 min risks
  3. conformal set + OOD check     -> "unsure" and "never seen this" are explicit outcomes
  4. what-if over the action catalog using the plant's learned response gains
  5. guardrails (limits, interlocks) -> blocked options keep their reasons
  6. economics + mode               -> net benefit versus doing nothing, Pareto flags
  7. explanation (SHAP), outlook, matching instructions, audit record
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool

from .config import CONTROLLED, SIGNALS, config_hash, load_plant
from .economics import option_cost, pareto_flags
from .features import FEATURE_LABELS, FEATURES, IDX, WIN, features_from_windows, window_matrix
from .forecast48 import humidity_indicator, wear_indicator
from .knowledge import build_query
from .quality import check_window, impute_noncritical
from .registry import ARTIFACTS, load_plant_version
from .response import expected_change
from .safety import block_reasons, triggered_interlocks
from .uncertainty import calibrated_probs

NONCRITICAL = ["humidity", "load"]


class Advisor:
    def __init__(self, plant_id: str, version: str | None = None, root: Path | None = None,
                 forecast=None, kb=None, audit=None, cfg: dict | None = None):
        self.cfg = cfg or load_plant(plant_id)
        self.art = load_plant_version(plant_id, version, root or ARTIFACTS)
        self.cfg_hash = config_hash(self.cfg)
        self.forecast, self.kb, self.audit = forecast, kb, audit
        self.classes = self.art.bundle.classes
        self.ok_idx = self.art.bundle.ok_idx
        self.horizons = sorted(self.art.bundle.horizons)
        self.actions = self.cfg["actions"]
        self.scale = {s: self.cfg["tolerances"][s] for s in CONTROLLED}
        self.scale["vibration"] = self.cfg["vibration"]["alarm"]
        self.policy = {**self.cfg["policy"], **self.art.policy}

    # ------------------------------------------------------------------ helpers
    def _probs(self, F: np.ndarray) -> np.ndarray:
        Fdf = pd.DataFrame(F, columns=FEATURES)
        P = self.art.bundle.proba_state(Fdf)
        return calibrated_probs(P, self.ok_idx, self.art.calibrators["state"])

    def _prepare_window(self, window: pd.DataFrame) -> pd.DataFrame:
        w = window.copy()
        for s in NONCRITICAL:
            w[s] = w[s].ffill()
        return w

    def quick_risk(self, window: pd.DataFrame) -> float | None:
        """Calibrated risk of any deviation now, one model call (used to decide when to run a full advisory)."""
        try:
            w = self._prepare_window(window)
            F = features_from_windows(window_matrix(w, self.cfg)[None])
        except ValueError:
            return None
        if np.isnan(F).any():
            return None
        return float(1.0 - self._probs(F)[0, self.ok_idx])

    # ------------------------------------------------------------------ main entry
    def _advice_id(self, window: pd.DataFrame, mode: str) -> str:
        """Deterministic id: the same window, mode and model give the same id.
        UI widgets keyed by it survive reruns, and a decision always points to the advice it was made on."""
        h = hashlib.sha1()
        h.update(window[SIGNALS].to_numpy(float).tobytes())
        h.update("|".join([self.cfg["plant_id"], str(window["timestamp"].iloc[-1]), str(window["recipe"].iloc[-1]), mode,
                           self.art.version, self.cfg_hash]).encode())
        return h.hexdigest()[:12]

    def advise(self, window: pd.DataFrame, mode: str | None = None, top_k: int = 3,
               history: pd.DataFrame | None = None) -> dict:
        t0 = time.perf_counter()
        cfg, art = self.cfg, self.art
        mode = mode or self.policy["default_mode"]
        out: dict = {
            "advice_id": self._advice_id(window, mode), "plant_id": cfg["plant_id"], "model_version": art.version,
            "model_status": art.status, "config_hash": self.cfg_hash, "mode": mode,
            "time": str(window["timestamp"].iloc[-1]), "recipe": str(window["recipe"].iloc[-1]),
            "status": "ok", "message": "", "recs": [], "options": [], "shap": [], "knowledge": [],
            "flags": {"uncertain": False, "novel": False, "verify_first": False, "escalate": False,
                      "interlocks": [], "forced": False},
        }
        if len(window) < WIN:
            return self._finish(out, t0, window, status="sensor_fault",
                                message=f"Only {len(window)} readings available; at least {WIN} are needed.")

        rep = check_window(window, cfg)
        out["quality"] = rep
        if not rep["trusted"]:
            bad = ", ".join(f"{cfg['signals'][s]['label']} ({rep['status'][s]})" for s in rep["critical_faulty"])
            return self._finish(out, t0, window, status="sensor_fault",
                                message=f"Advice withheld: faulty critical sensor(s): {bad}. Check them before acting.")

        if out["recipe"] not in cfg["recipes"]:
            # Everything the model sees is relative to the recipe: without a known recipe there is nothing to compare to.
            out["flags"].update(novel=True, escalate=True)
            out["readings"] = {s: float(window[s].iloc[-1]) for s in SIGNALS if pd.notna(window[s].iloc[-1])}
            return self._finish(out, t0, window, status="novel",
                                message=f"Unknown recipe '{out['recipe']}': advice withheld, involve the technologist.")

        w = impute_noncritical(self._prepare_window(window), rep, cfg)
        state = {s: float(w[s].iloc[-1]) for s in SIGNALS}
        Wn = window_matrix(w, cfg)
        F0 = features_from_windows(Wn[None])
        if np.isnan(F0).any():
            return self._finish(out, t0, window, status="sensor_fault",
                                message="Advice withheld: gaps in the last 30 minutes of critical readings.")

        # ---- current state
        P0 = self._probs(F0)
        probs = dict(zip(self.classes, map(float, P0[0])))
        risk0 = float(1.0 - P0[0, self.ok_idx])
        non_ok = {c: p for c, p in probs.items() if c != "ok"}
        top_class = max(non_ok, key=non_ok.get)
        F0df = pd.DataFrame(F0, columns=FEATURES)
        raw_h = self.art.bundle.proba_horizon(F0df)
        out["horizon_risk"] = {h * cfg["resolution_min"]: float(art.calibrators["horizon"][h].transform(raw_h[h])[0])
                               for h in self.horizons}
        out.update(risk=risk0, probs=probs, top_class=top_class, readings=state)

        pred_set = [self.classes[k] for k in range(len(self.classes)) if art.conformal.sets(P0)[0, k]]
        out["conformal_set"] = pred_set
        ambiguous = ("ok" in pred_set and len(pred_set) > 1) or len(pred_set) >= 3
        unknown_recipe = out["recipe"] not in cfg["recipes"]
        ood_score = float(art.ood.score(F0df)[0])
        novel = unknown_recipe or bool(art.ood.is_ood(F0df)[0])
        out["ood"] = {"score": ood_score, "threshold": float(art.ood.threshold), "unknown_recipe": unknown_recipe}
        interlocks = triggered_interlocks(cfg, state)

        # ---- what-if over the catalog
        A = len(self.actions)
        shifts = np.zeros((A, WIN, len(SIGNALS)))
        after_states, changes = [], []
        for i, a in enumerate(self.actions):
            ch = expected_change(art.gains, a, state, cfg)
            for s, dv in ch.items():
                shifts[i, :, IDX[s]] = dv / self.scale[s]
            after_states.append({**state, **{s: state[s] + dv for s, dv in ch.items()}})
            changes.append(ch)
        Pb = self._probs(features_from_windows(Wn[None] + shifts))
        options = []
        for i, a in enumerate(self.actions):
            pa = dict(zip(self.classes, map(float, Pb[i])))
            risk_a = float(1.0 - Pb[i, self.ok_idx])
            cost = option_cost(cfg, mode, a, state, after_states[i], pa, out["recipe"])
            blocked = block_reasons(cfg, a, state, out["recipe"], interlocks) if not unknown_recipe else []
            options.append({
                "id": a["id"], "name": a["label"], "eta_min": a.get("eta_min", 0), "downtime_min": a.get("downtime_min", 0),
                "risk_after": risk_a, "gain": risk0 - risk_a, "probs_after": pa, "cost": cost, "blocked": blocked,
                "changes": [{"signal": s, "label": cfg["signals"][s]["label"], "unit": cfg["signals"][s]["unit"],
                             "now": state[s], "expected": state[s] + dv, "gain_source": art.gains[s]["source"]}
                            for s, dv in changes[i].items()],
            })
        none_cost = next(o for o in options if o["id"] == "none")["cost"]["weighted"]
        for o, pf in zip(options, pareto_flags([o["cost"] for o in options])):
            o["benefit"] = float(none_cost - o["cost"]["weighted"])
            o["pareto"] = bool(pf)
        out["options"] = options

        # ---- status and decision logic
        status = "ok" if risk0 < self.policy["warn_risk"] else ("warn" if risk0 < self.policy["alert_risk"] else "alert")
        flags = out["flags"]
        flags.update(uncertain=ambiguous, novel=novel, interlocks=[il["message"] for il in interlocks])
        allowed = [o for o in options if o["id"] != "none" and not o["blocked"]]

        if interlocks:
            forced = [o for o in allowed if any(o["id"] in il["allow_only"] for il in interlocks)]
            out["recs"] = sorted(forced, key=lambda o: -o["benefit"])[:top_k]
            flags["forced"] = True
            status = "alert"
            out["message"] = " ".join(il["message"] for il in interlocks)
        elif novel:
            status = "novel"
            out["message"] = ("Unknown recipe: advice withheld, involve the technologist." if unknown_recipe else
                              "Situation unlike anything this model has seen: advice withheld, verify manually and call the technologist.")
            flags["escalate"] = True
        elif status != "ok":
            if ambiguous and status == "warn":
                flags["verify_first"] = True
                out["message"] = "Model is not sure whether this is a deviation: verify with a manual measurement before changing anything."
            else:
                recs = [o for o in allowed if o["gain"] >= self.policy["min_gain"] and o["benefit"] > 0]
                out["recs"] = sorted(recs, key=lambda o: -o["benefit"])[:top_k]
                if not out["recs"]:
                    flags["escalate"] = True
                    out["message"] = "No standard action reduces the risk enough: call the technologist."
                elif ambiguous:
                    out["message"] = "Confidence is limited: confirm the reading before applying."
        out["status"] = status

        # ---- explanation, outlook, instructions
        if status in ("warn", "alert", "novel"):
            sv = np.asarray(art.bundle.state.get_feature_importance(Pool(F0df[FEATURES]), type="ShapValues"))
            contrib = sv[0, self.classes.index(top_class), :-1]
            order = np.argsort(-np.abs(contrib))[:6]
            out["shap"] = [{"feature": FEATURES[i], "label": FEATURE_LABELS[FEATURES[i]],
                            "value": float(F0[0, i]), "shap": float(contrib[i])} for i in order]
        if history is not None:
            out["outlook"] = {
                "indicators": {"wear": wear_indicator(history, cfg), "humidity": humidity_indicator(history, cfg)},
                "model": self.forecast.predict(history, cfg) if self.forecast is not None else None,
                "model_validated": bool(art.metadata.get("forecast_validated", False)),
            }
        return self._finish(out, t0, window)

    def _finish(self, out: dict, t0: float, window: pd.DataFrame, status: str | None = None, message: str | None = None) -> dict:
        if status:
            out["status"] = status
        if message:
            out["message"] = message
        if self.kb is not None:
            out["knowledge"] = self.kb.search(build_query(out), k=2)
        out["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        if self.audit is not None:
            self.audit.log_advice(out, window)
        return out
