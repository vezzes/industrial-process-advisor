"""Economics and operating modes.

An option is scored by the expected money it costs over the next hour, split into four parts so a
mode (quality-first, throughput-first, eco, balanced) can weight them differently:

  quality     expected defect cost = sum over classes of P(class) * cost of an hour in that class
  throughput  lost production from slowing the belt, plus downtime for stoppages
  energy      extra heating (or saving) relative to now
  effort      operator time for a change

The ranking uses net benefit versus "do nothing". The same components feed a Pareto flag so
the operator can see trade-offs rather than one opaque score.
"""
from __future__ import annotations

import numpy as np


def mode_weights(cfg: dict, mode: str | None) -> dict:
    mode = mode or cfg["policy"]["default_mode"]
    return cfg["modes"][mode]


def option_cost(cfg: dict, mode: str | None, action: dict, now: dict, after: dict, probs_after: dict,
                recipe: str) -> dict:
    eco = cfg["economics"]
    w = mode_weights(cfg, mode)
    hours = eco["horizon_min"] / 60.0
    quality = hours * sum(p * eco["defect_cost_per_hour"][c] for c, p in probs_after.items() if c != "ok")
    sp_speed = cfg["recipes"].get(recipe, {}).get("speed", now["speed"])
    thr = hours * eco["throughput_value_per_hour"] * (now["speed"] - after["speed"]) / sp_speed
    thr += action.get("downtime_min", 0) / 60.0 * eco["downtime_cost_per_hour"]
    d_heat = (after["heat_1"] - now["heat_1"]) + (after["heat_2"] - now["heat_2"])
    energy = hours * eco["energy_cost_per_degC_hour"] * d_heat
    effort = eco["intervention_cost"] if action["changes"] else 0.0
    weighted = w["quality"] * quality + w["throughput"] * thr + w["energy"] * energy + w["effort"] * effort
    return {"quality": float(quality), "throughput": float(thr), "energy": float(energy),
            "effort": float(effort), "weighted": float(weighted)}


def pareto_flags(costs: list[dict], keys=("quality", "throughput", "energy")) -> list[bool]:
    """True for options no other option beats on every component (all minimised)."""
    M = np.array([[c[k] for k in keys] for c in costs])
    flags = []
    for i in range(len(M)):
        dominated = np.any(np.all(M <= M[i], axis=1) & np.any(M < M[i], axis=1))
        flags.append(not dominated)
    return flags
