"""Plant configuration: loading, merging with the family base, validation, hashing.

A new plant is a YAML file. Production code reads everything except the `simulator`
section, which exists only to generate synthetic ground truth for the demo.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
CHEM_DIR = CONFIG_DIR / "chemical"          # second family: continuous chemical process (see README, "Second family")

CONTROLLED = ["heat_1", "heat_2", "speed", "moisture", "pressure"]
CONTEXT = ["humidity", "load"]
CONDITION = ["vibration"]
SIGNALS = CONTROLLED + CONTEXT + CONDITION          # fixed order used by every feature matrix
CANONICAL_UNITS = {"heat_1": "degC", "heat_2": "degC", "speed": "m/min", "moisture": "pct",
                   "pressure": "bar", "humidity": "pct", "load": "pct", "vibration": "mm/s"}


def signals_of(cfg: dict) -> list[str]:
    """Signals of a plant, in the order the family defines. Generic code must use this, not the thermal constants."""
    return list(cfg["signals"])


def canonical_unit(cfg: dict, signal: str) -> str:
    return cfg["signals"][signal].get("unit") or CANONICAL_UNITS[signal]


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def available_plants(config_dir: Path | None = None) -> list[str]:
    d = Path(config_dir) if config_dir else CONFIG_DIR
    return sorted(p.stem for p in d.glob("*.yaml") if not p.stem.startswith("_"))


def load_plant(plant: str | Path | dict, config_dir: Path | None = None) -> dict:
    """Load a plant config (id, path or already-parsed dict) merged over the family base."""
    d = Path(config_dir) if config_dir else CONFIG_DIR
    base = yaml.safe_load((d / "_base.yaml").read_text(encoding="utf-8"))
    if isinstance(plant, dict):
        own = plant
    else:
        path = Path(plant)
        if not path.suffix:
            path = d / f"{plant}.yaml"
        own = yaml.safe_load(path.read_text(encoding="utf-8"))

    actions = {a["id"]: copy.deepcopy(a) for a in base.get("actions", [])}
    for aid, override in (own.get("action_overrides") or {}).items():
        if aid in actions:
            actions[aid] = _deep_merge(actions[aid], override)
    for aid in own.get("disabled_actions") or []:
        actions.pop(aid, None)

    base_wo = {k: v for k, v in base.items() if k != "actions"}
    own_wo = {k: v for k, v in own.items() if k not in ("actions", "action_overrides", "disabled_actions")}
    cfg = _deep_merge(base_wo, own_wo)
    cfg["actions"] = list(actions.values())
    return cfg


def production_view(cfg: dict) -> dict:
    """Config without the simulator ground truth (what production code is allowed to see)."""
    return {k: v for k, v in cfg.items() if k != "simulator"}


def config_hash(cfg: dict) -> str:
    blob = json.dumps(production_view(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def action_by_id(cfg: dict) -> dict[str, dict]:
    return {a["id"]: a for a in cfg["actions"]}


def recipe_setpoints(cfg: dict, recipe: str) -> dict | None:
    return cfg["recipes"].get(recipe)


def validate_config(cfg: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block onboarding; warnings are worth a human look."""
    if cfg.get("family", "thermal_line") != "thermal_line":
        return validate_process_config(cfg)
    from .adapters import SUPPORTED_UNITS

    errors: list[str] = []
    warns: list[str] = []

    def need(key: str) -> bool:
        if key not in cfg:
            errors.append(f"missing required key '{key}'")
            return False
        return True

    for key in ("plant_id", "columns", "recipes", "tolerances", "limits", "vibration"):
        need(key)
    if errors:
        return errors, warns

    # signals and columns
    if list(cfg.get("signals", {})) != SIGNALS:
        errors.append(f"signals must be exactly {SIGNALS} (the family defines them)")
    mapped: dict[str, list[str]] = {}
    for col, spec in cfg["columns"].items():
        sig, unit = spec.get("signal"), spec.get("unit")
        mapped.setdefault(sig, []).append(col)
        if sig not in SIGNALS:
            errors.append(f"column '{col}' maps to unknown signal '{sig}'")
            continue
        canon = CANONICAL_UNITS[sig]
        if unit not in SUPPORTED_UNITS.get(canon, {}):
            errors.append(f"column '{col}': unit '{unit}' cannot be converted to {canon} "
                          f"(supported: {sorted(SUPPORTED_UNITS[canon])})")
    for sig in SIGNALS:
        n = len(mapped.get(sig, []))
        if n == 0:
            errors.append(f"signal '{sig}' has no source column")
        elif n > 1:
            errors.append(f"signal '{sig}' is mapped from several columns: {mapped[sig]}")

    # recipes, tolerances, limits
    if not cfg["recipes"]:
        errors.append("at least one recipe is required")
    for rid, sp in cfg["recipes"].items():
        for s in CONTROLLED:
            if s not in sp:
                errors.append(f"recipe '{rid}' lacks a setpoint for '{s}'")
    for s in CONTROLLED:
        t = cfg["tolerances"].get(s)
        if not isinstance(t, (int, float)) or t <= 0:
            errors.append(f"tolerance for '{s}' must be a positive number")
        lim = cfg["limits"].get("abs", {}).get(s)
        if not lim or len(lim) != 2 or lim[0] >= lim[1]:
            errors.append(f"limits.abs['{s}'] must be [min, max]")
            continue
        for rid, sp in cfg["recipes"].items():
            if s in sp and not (lim[0] <= sp[s] <= lim[1]):
                errors.append(f"recipe '{rid}': setpoint {s}={sp[s]} lies outside limits {lim}")
    v = cfg["vibration"]
    if not all(k in v for k in ("baseline", "alarm", "stop")):
        errors.append("vibration needs baseline, alarm and stop")
    elif not (v["baseline"] < v["alarm"] < v["stop"]):
        errors.append("vibration must satisfy baseline < alarm < stop")

    # actions and interlocks
    ids = [a["id"] for a in cfg["actions"]]
    if len(ids) != len(set(ids)):
        errors.append("duplicate action ids")
    if "none" not in ids:
        errors.append("the action catalog must contain 'none'")
    for a in cfg["actions"]:
        for s in a.get("changes", {}):
            if s not in CONTROLLED + ["vibration"]:
                errors.append(f"action '{a['id']}' changes unknown signal '{s}'")
    for il in cfg.get("safety", {}).get("interlocks", []):
        for aid in il.get("allow_only", []):
            if aid not in ids:
                errors.append(f"interlock refers to unknown action '{aid}'")

    # economics
    eco = cfg.get("economics", {})
    for k in ("throughput_value_per_hour", "downtime_cost_per_hour", "energy_cost_per_degC_hour"):
        if not isinstance(eco.get(k), (int, float)) or eco[k] < 0:
            errors.append(f"economics.{k} must be a non-negative number")
    for c in cfg.get("classes", {}):
        if c != "ok" and c not in eco.get("defect_cost_per_hour", {}):
            errors.append(f"economics.defect_cost_per_hour lacks class '{c}'")

    # soft checks
    if cfg.get("tolerances", {}).get("heat_1", 0) > 15:
        warns.append("heat tolerance above 15 degC is unusually loose")
    if len(cfg["recipes"]) < 2:
        warns.append("only one recipe: recipe-related behaviour cannot be validated")
    if "simulator" in cfg:
        warns.append("config contains a 'simulator' section: synthetic plant, not for production use")
    return errors, warns


def validate_process_config(cfg: dict) -> tuple[list[str], list[str]]:
    """Validator for the generic process family (no recipes or actions: detection and diagnosis only)."""
    from .adapters import SUPPORTED_UNITS

    errors: list[str] = []
    warns: list[str] = []
    for key in ("plant_id", "family", "signals", "columns", "classes", "valid_range", "quality"):
        if key not in cfg:
            errors.append(f"missing required key '{key}'")
    if errors:
        return errors, warns
    sigs = list(cfg["signals"])
    if "ok" not in cfg["classes"]:
        errors.append("classes must contain 'ok' (normal operation)")
    if len(cfg["classes"]) < 2:
        errors.append("at least one fault class besides 'ok' is required")
    mapped: dict[str, list[str]] = {}
    for col, spec in cfg["columns"].items():
        sig, unit = spec.get("signal"), spec.get("unit")
        mapped.setdefault(sig, []).append(col)
        if sig not in cfg["signals"]:
            errors.append(f"column '{col}' maps to unknown signal '{sig}'")
            continue
        canon = canonical_unit(cfg, sig)
        convertible = SUPPORTED_UNITS.get(canon, {canon: None})
        if unit not in convertible:
            errors.append(f"column '{col}': unit '{unit}' cannot be converted to {canon}")
    for sig in sigs:
        n = len(mapped.get(sig, []))
        if n == 0:
            errors.append(f"signal '{sig}' has no source column")
        elif n > 1:
            errors.append(f"signal '{sig}' is mapped from several columns: {mapped[sig]}")
        rng = cfg["valid_range"].get(sig)
        if not rng or len(rng) != 2 or rng[0] >= rng[1]:
            errors.append(f"valid_range['{sig}'] must be [min, max]")
    q = cfg["quality"]
    if not isinstance(q.get("stuck_window"), int) or q["stuck_window"] < 2:
        errors.append("quality.stuck_window must be an integer >= 2")
    for s_, v in (q.get("max_step") or {}).items():
        if s_ not in cfg["signals"] or not isinstance(v, (int, float)) or v <= 0:
            errors.append(f"quality.max_step['{s_}'] must be a positive number for a known signal")
    for s_ in q.get("critical", []):
        if s_ not in cfg["signals"]:
            errors.append(f"quality.critical lists unknown signal '{s_}'")
    for s_ in q.get("stuck_window_by_signal", {}):
        if s_ not in cfg["signals"]:
            errors.append(f"quality.stuck_window_by_signal lists unknown signal '{s_}'")
    if not q.get("critical"):
        warns.append("no critical sensors: a faulty sensor will never block diagnosis (it is only reported)")
    if len(cfg["classes"]) > 40:
        warns.append("many classes: expect confusions between look-alike faults")
    return errors, warns
