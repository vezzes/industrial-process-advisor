"""Action-response model: how much of a commanded change actually shows up after ~30 minutes.

The advisor needs this to turn "lower both zones by 5 degC" into an expected state. The hard part
is that operator logs are confounded: operators act when things are bad, and bad things drift
back by themselves. Three estimators of the per-signal gain are therefore compared:

  naive     : change after an action / commanded change (counts regression to the mean as effect)
  adjusted  : subtract what a model of untreated rows predicts for the same state (g-computation)
  rct       : randomised hold blocks. At an eligible moment a coin decides "act" or "hold for
              30 min". Randomisation removes confounding by design (the authoritative estimate).

Gains are expressed per SIGNAL, pooled over all actions that touch the signal, because the
physics (actuator gain and lag) is a property of the signal's loop, not of the step size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import CONTROLLED, action_by_id
from .features import build_features
from .quality import flag_frame

RESP_SIGNALS = CONTROLLED + ["vibration"]


def _deltas(df: pd.DataFrame, cfg: dict, k: int) -> dict[str, np.ndarray]:
    flags = flag_frame(df, cfg)
    out = {}
    for s in RESP_SIGNALS:
        x = df[s].to_numpy(float)
        fut = np.full_like(x, np.nan)
        fut[:-k] = x[k:]
        d = fut - x
        f = (flags[s].to_numpy() != "")
        bad = f.copy()
        bad[:-k] |= f[k:]
        d[bad] = np.nan
        out[s] = d
    return out


def _commands(df: pd.DataFrame, cfg: dict, col: str) -> dict[str, np.ndarray]:
    cmd = {s: np.zeros(len(df)) for s in RESP_SIGNALS}
    for aid, a in action_by_id(cfg).items():
        if aid == "none":
            continue
        m = (df[col] == aid).to_numpy()
        if not m.any():
            continue
        for s, ch in a["changes"].items():
            x = df[s].to_numpy(float)
            cmd[s][m] = ch["add"] if "add" in ch else ch["rel"] * x[m]
    return cmd


def _through_origin(y: np.ndarray, c: np.ndarray) -> dict:
    ok = ~np.isnan(y) & ~np.isnan(c) & (c != 0)
    y, c = y[ok], c[ok]
    n = len(y)
    if n < 3:
        return {"gain": None, "se": None, "n": int(n)}
    g = float((y * c).sum() / (c * c).sum())
    se = float(np.sqrt((((y - g * c) ** 2) * c * c).sum()) / (c * c).sum())
    return {"gain": g, "se": se, "n": int(n)}


def estimate_naive(df: pd.DataFrame, cfg: dict, k: int = 6) -> dict:
    d, cmd = _deltas(df, cfg, k), _commands(df, cfg, "action")
    return {s: _through_origin(d[s], cmd[s]) for s in RESP_SIGNALS}


def estimate_adjusted(df: pd.DataFrame, cfg: dict, k: int = 6, seed: int = 0) -> dict:
    d, cmd = _deltas(df, cfg, k), _commands(df, cfg, "action")
    F = build_features(df.reset_index(drop=True), cfg)
    acted = (df["action"] != "none").to_numpy()
    near = np.convolve(acted.astype(float), np.ones(2 * k + 1), mode="same") > 0
    ctrl = ~near
    out = {}
    for s in RESP_SIGNALS:
        y = d[s]
        tr = ctrl & ~np.isnan(y) & F.notna().all(axis=1).to_numpy()
        tr_idx = np.flatnonzero(tr)
        treated = acted & (cmd[s] != 0) & ~np.isnan(y) & F.notna().all(axis=1).to_numpy()
        if len(tr_idx) < 200 or treated.sum() < 3:
            out[s] = {"gain": None, "se": None, "n": int(treated.sum())}
            continue
        f = HistGradientBoostingRegressor(max_depth=4, max_iter=120, learning_rate=0.08, random_state=seed)
        f.fit(F.iloc[tr_idx], y[tr_idx])
        res = np.full(len(df), np.nan)
        ti = np.flatnonzero(treated)
        res[ti] = y[ti] - f.predict(F.iloc[ti])
        c = np.where(treated, cmd[s], np.nan)
        out[s] = _through_origin(res, c)
    return out


def estimate_rct(df: pd.DataFrame, cfg: dict, k: int = 6) -> dict:
    """y = a + b*c + beta*T*c over randomised eligible moments; beta is the gain."""
    if "rct_arm" not in df.columns:
        return {s: {"gain": None, "se": None, "n": 0} for s in RESP_SIGNALS}
    d, cmd = _deltas(df, cfg, k), _commands(df, cfg, "intended_action")
    arm = df["rct_arm"].to_numpy()
    F = build_features(df.reset_index(drop=True), cfg)
    dev_now = {s: F[f"d_{s}"].to_numpy() * (cfg["tolerances"][s] if s in cfg["tolerances"] else 1.0)
               for s in RESP_SIGNALS}          # current deviation in canonical units (predicts mean reversion)
    out = {}
    for s in RESP_SIGNALS:
        m = np.isin(arm, ["treat", "control"]) & (cmd[s] != 0) & ~np.isnan(d[s])
        n = int(m.sum())
        if n < 6 or len({*arm[m]}) < 2:
            out[s] = {"gain": None, "se": None, "n": n}
            continue
        y, c, T = d[s][m], cmd[s][m], (arm[m] == "treat").astype(float)
        dev = dev_now[s][m] if s in dev_now else np.zeros(n)
        X = np.column_stack([np.ones(n), c, T * c, np.nan_to_num(dev)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ beta
        try:
            bread = np.linalg.inv(X.T @ X)
            cov = bread @ (X.T * (r ** 2)) @ X @ bread
            se = float(np.sqrt(cov[2, 2]))
        except np.linalg.LinAlgError:
            se = None
        out[s] = {"gain": float(beta[2]), "se": se, "n": n}
    return out


def shrink(est: dict, prior: dict, n0: float) -> dict:
    """Pseudo-count shrinkage toward a prior (pooled gain from other plants, or a default)."""
    out = {}
    for s in RESP_SIGNALS:
        e = est.get(s, {})
        n = e.get("n", 0) if e.get("gain") is not None else 0
        g = e.get("gain")
        p = prior[s]
        val = p if g is None else (n * g + n0 * p) / (n + n0)
        out[s] = {"gain": float(val), "n": int(n), "raw": g, "se": e.get("se"),
                  "source": "prior" if g is None else "data"}
    return out


def choose_gains(est_rct: dict, est_adj: dict, prior: dict, cfg: dict) -> dict:
    """Final gains used by the advisor (Bayesian shrinkage toward a prior, weighted by precision).

    Randomised evidence is used when there is enough of it. Observational evidence is used
    otherwise but its standard error is doubled because it can be biased. With nothing at all
    the prior stands in and is labelled as such.
    """
    r = cfg["response"]
    sd_prior = r.get("prior_sd", 0.25)
    out = {}
    for s in RESP_SIGNALS:
        er, ea = est_rct.get(s, {}), est_adj.get(s, {})
        if er.get("gain") is not None and er.get("se") and er["n"] >= r["min_rct_n"]:
            g, se, n, src = er["gain"], er["se"], er["n"], "rct"
        elif ea.get("gain") is not None and ea.get("se") and ea["n"] >= 15:
            g, se, n, src = ea["gain"], 2.0 * ea["se"], ea["n"], "logs"
        else:
            out[s] = {"gain": float(prior[s]), "sd": sd_prior, "n": 0, "raw": None, "se": None, "source": "prior"}
            continue
        se = max(se, 0.02)
        w_d, w_p = 1.0 / se ** 2, 1.0 / sd_prior ** 2
        post = (w_d * g + w_p * prior[s]) / (w_d + w_p)
        out[s] = {"gain": float(np.clip(post, 0.05, 1.3)), "sd": float((w_d + w_p) ** -0.5), "n": int(n),
                  "raw": g, "se": e_se(er, ea, src), "source": src}
    return out


def e_se(er: dict, ea: dict, src: str):
    return (er if src == "rct" else ea).get("se")


def default_prior(cfg: dict, pooled: dict | None = None) -> dict:
    base = cfg["response"]["prior_gain"]
    return {s: float((pooled or {}).get(s, base)) for s in RESP_SIGNALS}


def expected_change(gains: dict, action: dict, state: dict, cfg: dict | None = None) -> dict[str, float]:
    """Expected change of each signal ~30 min after the action, in canonical units.

    An inspection can remove wear above the healthy baseline, but it cannot make a drive
    better than new: the vibration drop is capped by the same floor the simulator uses
    in `counterfactual_values`. Without a config the raw linear estimate is returned.
    """
    out = {}
    for s, ch in action["changes"].items():
        cmd = ch["add"] if "add" in ch else ch["rel"] * state[s]
        dv = gains[s]["gain"] * cmd
        if s == "vibration" and cfg is not None:
            floor = min(state[s], float(cfg["vibration"]["baseline"]))
            dv = max(dv, floor - state[s])
        out[s] = dv
    return out
