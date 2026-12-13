"""48-hour outlook: expected share of off-spec production in the next two days.

Why a separate model: things that are predictable days ahead (drive wear creeping up,
a humid weather front, a run of stressful recipes) do not show in the last 30 minutes.
Features are aggregates over 6 h / 24 h / 72 h of the relative signals, so they transfer too.
XGBoost regressor, split-conformal interval, per-prediction drivers from tree contributions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import IDX, normalize

WINDOWS = {"6h": 72, "24h": 288, "72h": 864}      # in 5-minute steps
HORIZON = 576                                      # 48 h
MIN_HISTORY = 864
HIGH_RISK_SHARE = 0.20

LONG_FEATURES = ([f"{n}_{w}" for n in ("heat_idx", "moist_idx", "press", "vib", "hum", "load") for w in WINDOWS]
                 + ["vib_trend", "hum_trend", "vib_max_24h", "stress_share_24h"])


def long_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rolling aggregates for every row of a contiguous single-plant history."""
    N = normalize(df, cfg)
    heat_idx = 0.5 * (N[:, IDX["heat_1"]] + N[:, IDX["heat_2"]]) - N[:, IDX["speed"]]
    moist_idx = N[:, IDX["moisture"]] + 0.3 * N[:, IDX["humidity"]]
    series = {
        "heat_idx": pd.Series(np.abs(heat_idx)), "moist_idx": pd.Series(np.abs(moist_idx)),
        "press": pd.Series(np.abs(N[:, IDX["pressure"]])), "vib": pd.Series(N[:, IDX["vibration"]]),
        "hum": pd.Series(N[:, IDX["humidity"]]), "load": pd.Series(N[:, IDX["load"]]),
    }
    out = {}
    for name, s in series.items():
        for w, n in WINDOWS.items():
            out[f"{name}_{w}"] = s.rolling(n, min_periods=int(n * 0.8)).mean()
    out["vib_trend"] = out["vib_24h"] - out["vib_72h"]
    out["hum_trend"] = out["hum_24h"] - out["hum_72h"]
    out["vib_max_24h"] = series["vib"].rolling(288, min_periods=230).max()
    stress = ((np.abs(heat_idx) > 0.8) | (np.abs(moist_idx) > 1.2)).astype(float)
    out["stress_share_24h"] = pd.Series(stress).rolling(288, min_periods=230).mean()
    res = pd.DataFrame(out)[LONG_FEATURES]
    res.index = df.index
    return res


def build_dataset(df: pd.DataFrame, cfg: dict, step: int = 12) -> pd.DataFrame:
    """Hourly samples with target = share of non-ok steps in the next 48 h."""
    L = long_features(df, cfg).reset_index(drop=True)
    dev = (df["label"].reset_index(drop=True) != "ok").astype(float)
    fut = dev[::-1].rolling(HORIZON, min_periods=HORIZON).mean()[::-1].shift(-1)
    past = dev.rolling(HORIZON, min_periods=HORIZON).mean()
    L["y"], L["persist"] = fut, past
    L["row"] = np.arange(len(L))
    L["plant_id"] = cfg["plant_id"]
    ok = L[LONG_FEATURES].notna().all(axis=1) & L["y"].notna() & (L["row"] >= MIN_HISTORY) & (L["row"] % step == 0)
    return L[ok].reset_index(drop=True)


def _model() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
                            n_jobs=2, random_state=7, verbosity=0)


class Forecast48:
    def __init__(self, model: xgb.XGBRegressor, q80: dict[str, float], train_mean: float):
        self.model, self.q80, self.train_mean = model, q80, train_mean

    @classmethod
    def fit(cls, datasets: dict[str, pd.DataFrame], cal_frac: float = 0.2) -> "Forecast48":
        """datasets: plant_id -> hourly dataset. The last cal_frac of each plant calibrates the interval."""
        tr, cal = [], {}
        for pid, d in datasets.items():
            cut = int(len(d) * (1 - cal_frac))
            tr.append(d.iloc[:cut])
            cal[pid] = d.iloc[cut:]
        T = pd.concat(tr)
        m = _model().fit(T[LONG_FEATURES], T["y"])
        q = {}
        for pid, c in cal.items():
            if len(c) >= 20:
                r = np.abs(c["y"].to_numpy() - m.predict(c[LONG_FEATURES]))
                q[pid] = float(np.quantile(r, min(np.ceil((len(r) + 1) * 0.8) / len(r), 1.0)))
        q["_pooled"] = float(np.mean(list(q.values()))) if q else 0.1
        return cls(m, q, float(T["y"].mean()))

    def predict_frame(self, d: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(d[LONG_FEATURES]), 0.0, 1.0)

    def predict(self, history: pd.DataFrame, cfg: dict) -> dict | None:
        """Outlook from the latest row of a history (needs at least 72 h of rows)."""
        if len(history) < MIN_HISTORY:
            return None
        L = long_features(history.iloc[-(MIN_HISTORY + 20):], cfg).iloc[[-1]]
        if L.isna().any(axis=None):
            return None
        p = float(self.predict_frame(L)[0])
        q = self.q80.get(cfg["plant_id"], self.q80["_pooled"])
        contrib = self.model.get_booster().predict(xgb.DMatrix(L[LONG_FEATURES]), pred_contribs=True)[0][:-1]
        order = np.argsort(-np.abs(contrib))[:3]
        drivers = [{"feature": LONG_FEATURES[i], "effect": float(contrib[i]), "value": float(L.iloc[0, i])} for i in order]
        return {"share": p, "lo": max(p - q, 0.0), "hi": min(p + q, 1.0), "drivers": drivers,
                "level": "high" if p >= HIGH_RISK_SHARE else ("elevated" if p >= 0.6 * HIGH_RISK_SHARE else "normal")}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(directory / "forecast48.json"))
        (directory / "forecast48_meta.json").write_text(json.dumps({"q80": self.q80, "train_mean": self.train_mean}))

    @classmethod
    def load(cls, directory: Path) -> "Forecast48":
        m = xgb.XGBRegressor()
        m.load_model(str(directory / "forecast48.json"))
        meta = json.loads((directory / "forecast48_meta.json").read_text())
        return cls(m, meta["q80"], meta["train_mean"])


# ----------------------------------------------------------------------------- physical indicators
def wear_indicator(history: pd.DataFrame, cfg: dict) -> dict | None:
    """Drive-wear trajectory: robust slope of hourly vibration over 72 h, extrapolated to the alarm level.

    Needs no training, so it works on day one of a new plant. It says nothing about random bumps.
    """
    from scipy.stats import theilslopes

    if len(history) < MIN_HISTORY:
        return None
    alarm = cfg["vibration"]["alarm"]
    v = history["vibration"].iloc[-MIN_HISTORY:].astype(float).to_numpy() / alarm
    n = len(v) // 12
    hourly = np.nanmedian(v[len(v) - n * 12:].reshape(n, 12), axis=1)
    hourly = hourly[~np.isnan(hourly)]
    if len(hourly) < 24:
        return None
    slope_h = float(theilslopes(hourly, np.arange(len(hourly)))[0])
    slope_day = slope_h * 24
    level = float(np.median(hourly[-6:]))
    days = (1.0 - level) / slope_day if (slope_day > 0.02 and level < 1.0) else None
    if level >= 1.0:
        state = "above_alarm"
    elif days is not None and days <= 2.0:
        state = "alarm_within_48h"
    elif slope_day > 0.05:
        state = "rising"
    else:
        state = "stable"
    return {"level_vs_alarm": level, "slope_per_day": slope_day, "days_to_alarm": days, "state": state}


def humidity_indicator(history: pd.DataFrame, cfg: dict) -> dict | None:
    """Persistent humid or dry spell, which shifts moisture risk for days."""
    if len(history) < 288:
        return None
    ref = cfg["context_refs"]["humidity"]
    h24 = float(history["humidity"].iloc[-288:].mean())
    z = (h24 - ref["ref"]) / ref["scale"]
    state = "humid_spell" if z > 0.6 else ("dry_spell" if z < -0.6 else "typical")
    return {"mean_24h": h24, "z": float(z), "state": state}


def evaluate_forecast(model: "Forecast48", test: dict[str, pd.DataFrame], thresholds=(0.10, 0.65)) -> dict:
    """Skill versus a constant and a persistence baseline; 'validated' only if it clears both bars."""
    from sklearn.metrics import roc_auc_score

    out = {}
    for pid, te in test.items():
        pred, y = model.predict_frame(te), te["y"].to_numpy()
        mae_m = float(np.abs(pred - y).mean())
        mae_c = float(np.abs(model.train_mean - y).mean())
        mae_p = float(np.abs(te["persist"].to_numpy() - y).mean())
        hi = (y >= HIGH_RISK_SHARE).astype(int)
        auc = float(roc_auc_score(hi, pred)) if 0 < hi.sum() < len(hi) else None
        q = model.q80.get(pid, model.q80["_pooled"])
        skill = 1.0 - mae_m / mae_c
        out[pid] = {"mae_model": mae_m, "mae_constant": mae_c, "mae_persistence": mae_p, "skill_vs_constant": float(skill),
                    "auc_high": auc, "interval_coverage": float(np.mean(np.abs(pred - y) <= q)), "n": int(len(y)),
                    "validated": bool(skill >= thresholds[0] and auc is not None and auc >= thresholds[1])}
    return out
