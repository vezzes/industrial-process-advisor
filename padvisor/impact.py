"""Proving the effect: a pilot randomised by shift, and the sample-size maths for a real one.

Protocol (the same one a real pilot should follow)
  * The advisor is ON or OFF for whole shifts, assigned at random within each day (balanced).
  * Primary endpoint: share of off-spec production per shift. Secondary: modelled cost per shift.
  * Analysis: difference of shift means, bootstrap interval, permutation test.

The run below is a SIMULATED pilot in the synthetic plant (new random realisation, models
trained earlier). It demonstrates the protocol and the analysis. It is not evidence about a
real plant, where adherence, data quality and operator behaviour decide the outcome.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import SIGNALS
from .simulator import OperatorPolicy, PlantSim

SHIFT_STEPS = 96          # 8 hours at 5-minute resolution
SHIFTS_PER_DAY = 3


def assign_shifts(n_days: int, rng) -> np.ndarray:
    """Balanced randomisation within each day: at least one ON and one OFF shift per day."""
    arms = []
    for _ in range(n_days):
        day = ["on", "off", str(rng.choice(["on", "off"]))]
        arms += list(rng.permutation(day))
    return np.array(arms)


def run_pilot(cfg: dict, advisor, days: int = 28, seed: int = 9001, adherence: float = 0.8,
              mode: str | None = None) -> dict:
    n = days * 288
    sim = PlantSim(cfg, n, seed)
    op = OperatorPolicy(cfg, np.random.default_rng(seed + 1), n, rct_share=0.0)
    rng = np.random.default_rng(seed + 2)
    arms = assign_shifts(days, rng)
    cooldown = cfg["simulator"]["operator"]["cooldown"]
    eco = cfg["economics"]
    res = cfg["resolution_min"] / 60.0
    warn = advisor.policy["warn_risk"]
    hist: list[dict] = []
    hold = -1
    rows = []
    n_advice = n_follow = 0
    for t in range(n):
        o = sim.observe()
        hist.append(o)
        on = arms[t // SHIFT_STEPS] == "on"
        act = "none"
        if on:
            if len(hist) >= 12 and t >= hold:
                window = pd.DataFrame(hist[-12:])[["timestamp", "recipe", *SIGNALS]]
                r = advisor.quick_risk(window)
                if r is not None and r >= warn:
                    adv = advisor.advise(window, mode=mode)
                    if adv["recs"]:
                        n_advice += 1
                        if rng.random() < adherence:
                            act = adv["recs"][0]["id"]
                            n_follow += 1
                            hold = t + cooldown
        else:
            act, _, _ = op.decide(t, sim.normalized(o))
        sim.apply(act, o)
        sp = sim.sp
        lab, produced = o["label"], o["produced"]
        cost = produced * eco["defect_cost_per_hour"].get(lab, 0.0) * res
        cost += (1 - produced) * eco["downtime_cost_per_hour"] * res
        cost += eco["energy_cost_per_degC_hour"] * ((o["heat_1"] - sp["heat_1"]) + (o["heat_2"] - sp["heat_2"])) * res
        cost += eco["intervention_cost"] if act != "none" else 0.0
        rows.append({"shift": t // SHIFT_STEPS, "arm": "on" if on else "off", "produced": produced,
                     "defect": int(produced and lab != "ok"), "cost": cost})
        sim.advance()

    d = pd.DataFrame(rows)
    sh = d.groupby(["shift", "arm"]).agg(produced=("produced", "sum"), defect=("defect", "sum"), cost=("cost", "sum")).reset_index()
    sh["defect_share"] = sh["defect"] / sh["produced"].clip(lower=1)
    out = analyse_pilot(sh)
    out.update(days=days, adherence=adherence, advisories_with_rec=n_advice, followed=n_follow,
               currency=eco["currency"], shifts=sh[["shift", "arm", "defect_share", "cost"]].to_dict("records"))
    return out


def _boot_ci(a: np.ndarray, b: np.ndarray, rng, n_boot: int = 4000) -> tuple[float, float]:
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def analyse_pilot(sh: pd.DataFrame, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    off, on = sh[sh.arm == "off"], sh[sh.arm == "on"]
    out: dict = {"n_on": int(len(on)), "n_off": int(len(off))}
    for key in ("defect_share", "cost"):
        a, b = off[key].to_numpy(), on[key].to_numpy()          # difference = off - on (positive = advisor better)
        diff = float(a.mean() - b.mean())
        lo, hi = _boot_ci(a, b, rng)
        pool, k = np.concatenate([a, b]), len(a)
        perm = []
        for _ in range(4000):
            rng.shuffle(pool)
            perm.append(pool[:k].mean() - pool[k:].mean())
        p = float((np.abs(perm) >= abs(diff)).mean())
        out[key] = {"off_mean": float(a.mean()), "on_mean": float(b.mean()), "diff": diff, "ci95": [lo, hi],
                    "p_value": p, "relative_reduction": float(diff / a.mean()) if a.mean() else None,
                    "sd_shift_off": float(a.std(ddof=1))}
    out["saving_per_month"] = {"estimate": out["cost"]["diff"] * 90, "ci95": [out["cost"]["ci95"][0] * 90, out["cost"]["ci95"][1] * 90],
                               "note": "if the advisor ran on every shift of a 30-day month (90 shifts)"}
    return out


# ----------------------------------------------------------------------------- planning a real pilot
def shifts_needed(baseline_share: float, sd_shift: float, relative_reduction: float,
                  alpha: float = 0.05, power: float = 0.80) -> int:
    """Shifts per arm to detect a given relative reduction of the off-spec share (two-sided z-test)."""
    delta = baseline_share * relative_reduction
    n = 2 * ((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd_shift / delta) ** 2
    return int(np.ceil(n))


def power_table(baseline_share: float, sd_shift: float, reductions=(0.1, 0.2, 0.3, 0.4, 0.5)) -> list[dict]:
    rows = []
    for r in reductions:
        n = shifts_needed(baseline_share, sd_shift, r)
        rows.append({"relative_reduction": r, "shifts_per_arm": n, "calendar_days": int(np.ceil(2 * n / SHIFTS_PER_DAY))})
    return rows


def minimum_detectable_reduction(baseline_share: float, sd_shift: float, n_per_arm: int,
                                 alpha: float = 0.05, power: float = 0.80) -> float:
    delta = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd_shift * np.sqrt(2.0 / n_per_arm)
    return float(delta / baseline_share)
