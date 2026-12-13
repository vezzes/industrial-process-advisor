"""Hard guardrails that sit ABOVE the model. The model can rank actions; it cannot override these.

  * absolute operating limits per controlled signal;
  * maximum distance from the recipe (in tolerances), unless the move reduces the deviation;
  * interlocks: when a condition holds, only the listed actions are allowed (e.g. vibration at stop level).

Every blocked option is returned with its reason, shown to the operator and written to the audit log.
"""
from __future__ import annotations

import operator

from .config import CONTROLLED

_OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt}


def triggered_interlocks(cfg: dict, state: dict) -> list[dict]:
    out = []
    for il in cfg.get("safety", {}).get("interlocks", []):
        v = state.get(il["signal"])
        if v is not None and v == v and _OPS[il["op"]](v, il["value"]):
            out.append(il)
    return out


def block_reasons(cfg: dict, action: dict, state: dict, recipe: str, interlocks: list[dict]) -> list[str]:
    """Reasons an action may not be offered (empty list = allowed)."""
    if action["id"] == "none":
        return []
    reasons: list[str] = []
    for il in interlocks:
        if action["id"] not in il["allow_only"]:
            reasons.append(il["message"])
    sp = cfg["recipes"].get(recipe, {})
    for s, ch in action["changes"].items():
        if s not in CONTROLLED or s not in sp:
            continue
        cur = state[s]
        new = cur + (ch["add"] if "add" in ch else ch["rel"] * cur)
        lo, hi = cfg["limits"]["abs"][s]
        label = cfg["signals"][s]["label"]
        if not (lo <= new <= hi):
            reasons.append(f"{label}: result {new:.2f} would leave the operating limits [{lo}, {hi}].")
            continue
        tol = cfg["tolerances"][s]
        dev_new, dev_cur = abs(new - sp[s]) / tol, abs(cur - sp[s]) / tol
        cap = cfg["safety"]["max_dev_tol"][s]
        if dev_new > cap and dev_new > dev_cur:
            reasons.append(f"{label}: result would be {dev_new:.1f} tolerances from the recipe (cap {cap}).")
    return list(dict.fromkeys(reasons))
