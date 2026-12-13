"""Synthetic multi-plant simulator (ground truth for the demo).

What it models, so that every framework feature has something real to work on:
  * recipes with different setpoints and a changeover every few hours;
  * first-order process lag and plant-specific actuator gain;
  * exogenous disturbance episodes (burner drift, wet dough, steam trouble, ...);
  * slowly growing drive wear (predictable days ahead) and multi-day humidity regimes;
  * sensor faults: stuck, dropout, spike;
  * operators who react late, sometimes wrongly, and act mostly when things are bad
    (confounded logs), plus randomised "hold" blocks that act as step tests.

Production code never imports this module's ground truth. Only the training scripts do.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .config import CONTROLLED, SIGNALS, action_by_id

FAULT_CODES = {1: "stuck", 2: "dropout", 3: "spike"}


# ----------------------------------------------------------------------------- label physics
def truth_label(cfg: dict, v: dict, sp: dict, noise_draws: tuple | None = None) -> str:
    """Ground-truth deviation class from (true) values. Used for labels and counterfactual checks."""
    L = cfg["simulator"]["label"]
    tol = cfg["tolerances"]
    ref = cfg["context_refs"]
    d = {s: (v[s] - sp[s]) / tol[s] for s in CONTROLLED}
    dh = (v["humidity"] - ref["humidity"]["ref"]) / ref["humidity"]["scale"]
    dl = (v["load"] - ref["load"]["ref"]) / ref["load"]["scale"]
    n = noise_draws or (0.0, 0.0, 0.0, 0.0)
    zh = L["c_h1"] * d["heat_1"] + L["c_h2"] * d["heat_2"] - L["c_speed"] * d["speed"] + L["c_load"] * dl + n[0] * L["noise"]
    zm = d["moisture"] + L["hum_k"] * dh + n[1] * 1.5 * L["noise"]
    vib_rel = v["vibration"] / cfg["vibration"]["alarm"]
    mech = (vib_rel > L["vib_thr_rel"] + 0.05 * n[2]) or (abs(d["pressure"]) > L["press_thr"] + 0.3 * n[3])
    label = "ok"
    if abs(zm) > L["moist_thr"]:
        label = "moisture"
    if zh > L["over_thr"]:
        label = "overheat"
    elif zh < -L["under_thr"]:
        label = "undercooked"
    if mech:
        label = "mechanical"
    return label


def command_delta(change: dict, current_value: float) -> float:
    return change["add"] if "add" in change else change["rel"] * current_value


def counterfactual_values(cfg: dict, v: dict, action_id: str, horizon_steps: int = 6) -> dict:
    """Values ~30 min after an action under the TRUE plant physics (evaluation only)."""
    out = dict(v)
    a = action_by_id(cfg)[action_id]
    sim = cfg["simulator"]
    for s, ch in a["changes"].items():
        if s == "vibration":
            red = -ch["rel"] * v[s] * sim["gain"][s]
            wear = max(v[s] - cfg["vibration"]["baseline"], 0.0)
            out[s] = v[s] - min(wear, red)
        else:
            realised = sim["gain"][s] * (1.0 - (1.0 - sim["lag"][s]) ** horizon_steps)
            out[s] = v[s] + realised * command_delta(ch, v[s])
    return out


def true_gain_30min(cfg: dict, signal: str, horizon_steps: int = 6) -> float | None:
    """Ground-truth 'share of commanded change realised after k steps' (None for vibration)."""
    if signal == "vibration":
        return None
    s = cfg["simulator"]
    return s["gain"][signal] * (1.0 - (1.0 - s["lag"][signal]) ** horizon_steps)


# ----------------------------------------------------------------------------- helpers
def _profile(D: int) -> np.ndarray:
    i = np.arange(D)
    return np.clip(np.minimum((i + 1) / 3.0, (D - i) / 3.0), 0.0, 1.0)


def _episodes(rng, n: int, rate: float, lo: int = 8, hi: int = 48):
    starts = np.flatnonzero(rng.random(n) < rate)
    return [(int(s), _profile(int(rng.integers(lo, hi + 1)))) for s in starts]


def _add(arr: np.ndarray, start: int, prof: np.ndarray, amp: float) -> None:
    end = min(len(arr), start + len(prof))
    arr[start:end] += amp * prof[: end - start]


def _ar1(rng, n: int, phi: float, sd: float) -> np.ndarray:
    return lfilter([sd * math.sqrt(1 - phi ** 2)], [1.0, -phi], rng.standard_normal(n))


# ----------------------------------------------------------------------------- plant
class PlantSim:
    """Steppable plant. Loop: observe() -> (someone decides) -> apply(action) -> advance()."""

    def __init__(self, cfg: dict, n_steps: int, seed: int | None = None,
                 start: str = "2026-01-01", stress: bool = False):
        self.cfg = cfg
        sim = cfg["simulator"]
        self.sim = sim
        self.n = n_steps
        self.res = cfg["resolution_min"]
        self.spd = int(1440 / self.res)
        self.tol = cfg["tolerances"]
        self.lim = cfg["limits"]["abs"]
        self.actions = action_by_id(cfg)
        rng = np.random.default_rng(sim["seed"] if seed is None else seed)
        self.rng = rng
        nm = 3.0 if stress else 1.0
        self.times = pd.date_range(start, periods=n_steps, freq=f"{self.res}min")

        # --- recipe timeline
        names = list(cfg["recipes"])
        self.recipe_at = np.empty(n_steps, dtype=object)
        self.change_at: set[int] = set()
        t, cur = 0, int(rng.integers(len(names)))
        while t < n_steps:
            span = int(rng.integers(80, 220))
            self.recipe_at[t:t + span] = names[cur]
            self.change_at.add(t)
            t += span
            if len(names) > 1:
                cur = (cur + 1 + int(rng.integers(len(names) - 1))) % len(names)

        # --- exogenous disturbances (canonical units)
        scale_d = sim.get("disturb_scale", 1.7)
        D = {k: v * scale_d for k, v in sim["disturb"].items()}
        amp = sim["disturb_amp"]
        self.dist = {s: np.zeros(n_steps) for s in CONTROLLED + ["vibration"]}
        t1, t2 = self.tol["heat_1"], self.tol["heat_2"]
        for s0, prof in _episodes(rng, n_steps, D["heat"]):
            z1 = rng.normal(0, amp["heat"])
            z2 = 0.6 * z1 + 0.8 * rng.normal(0, amp["heat"])
            _add(self.dist["heat_1"], s0, prof, z1 * t1)
            _add(self.dist["heat_2"], s0, prof, z2 * t2)
        for sig, key in (("speed", "speed"), ("moisture", "moisture"), ("pressure", "pressure")):
            for s0, prof in _episodes(rng, n_steps, D[key]):
                _add(self.dist[sig], s0, prof, rng.normal(0, amp[key]) * self.tol[sig])
        margin = cfg["vibration"]["alarm"] - cfg["vibration"]["baseline"]
        for s0, prof in _episodes(rng, n_steps, D["vib"], 6, 30):
            _add(self.dist["vibration"], s0, prof, amp["vib"] * margin * rng.uniform(0.5, 1.5))
        self.imbalance = np.zeros(n_steps)
        if stress:   # novel regime used only to test the out-of-distribution detector
            self.imbalance = _ar1(rng, n_steps, 0.995, 2.5 * t1)

        # --- context signals
        h = sim["humidity"]
        tt = np.arange(n_steps)
        regime = _ar1(rng, n_steps, 0.9993, h["regime_sd"])
        self.humidity = np.clip(50 + h["diurnal"] * np.sin(2 * np.pi * tt / self.spd + 0.7) + regime, 5, 98)
        self.load = np.clip(75 + 8 * np.sin(2 * np.pi * tt / self.spd - 1.0) + _ar1(rng, n_steps, 0.97, 4.0), 20, 105)
        self.vib_ar = _ar1(rng, n_steps, 0.9, 0.25)

        # --- noise streams
        self.eps_proc = rng.standard_normal((n_steps, len(CONTROLLED))) * nm
        self.eps_sensor = rng.standard_normal((n_steps, len(SIGNALS))) * nm
        self.eps_label = rng.standard_normal((n_steps, 4))
        self.pn = sim["proc_noise"]
        self.sn = sim["sensor_noise"]

        # --- sensor faults (exogenous plan)
        self.fault = {s: np.zeros(n_steps, dtype=np.int8) for s in SIGNALS}
        self.spike_amp = {s: np.zeros(n_steps) for s in SIGNALS}
        scale = {s: self.tol[s] for s in CONTROLLED}
        scale.update(humidity=15.0, load=15.0, vibration=cfg["vibration"]["alarm"])
        for s in SIGNALS:
            for s0, _ in _episodes(rng, n_steps, 0.00010):
                self.fault[s][s0:s0 + int(rng.integers(15, 61))] = 1
            for s0, _ in _episodes(rng, n_steps, 0.00015):
                self.fault[s][s0:s0 + int(rng.integers(3, 13))] = 2
            for s0 in np.flatnonzero(rng.random(n_steps) < 0.00015):
                self.fault[s][s0] = 3
                mult = rng.uniform(12, 20) if s in CONTROLLED else (rng.uniform(2.0, 3.0) if s == "vibration" else rng.uniform(1.8, 2.6))
                self.spike_amp[s][s0] = rng.choice([-1, 1]) * mult * scale[s]
        self.stuck_val: dict[str, float | None] = {s: None for s in SIGNALS}

        # --- dynamic state
        self.t = 0
        self.sp = dict(cfg["recipes"][self.recipe_at[0]])
        self.x_dyn = dict(self.sp)
        self.adj = {s: 0.0 for s in CONTROLLED}
        w = sim["wear"]
        self.cycle = w["cycle_days"] * self.spd
        self.w_end = margin * w["frac_at_end"] * w.get("severity", 1.5)
        self.age = float(rng.uniform(0, 0.7) * self.cycle)
        self.next_maint = int(self.cycle * rng.uniform(0.3, 1.2))
        self.downtime_left = 0
        self._true: dict = {}

    # ---------------------------------------------------------------- physics
    @property
    def wear(self) -> float:
        return self.w_end * min((self.age / self.cycle) ** 2, 2.5)

    def _true_values(self) -> dict:
        t = self.t
        v = {s: self.x_dyn[s] + self.dist[s][t] for s in CONTROLLED}
        v["heat_1"] -= self.imbalance[t]
        v["heat_2"] += self.imbalance[t]
        v["humidity"] = float(self.humidity[t])
        v["load"] = float(self.load[t])
        v["vibration"] = max(self.cfg["vibration"]["baseline"] + self.wear + self.vib_ar[t] + self.dist["vibration"][t], 0.2)
        return v

    def observe(self) -> dict:
        t = self.t
        v = self._true_values()
        self._true = v
        label = truth_label(self.cfg, v, self.sp, tuple(self.eps_label[t]))
        produced = 0 if self.downtime_left > 0 else 1
        if not produced:
            label = "ok"
        row = {"timestamp": self.times[t], "recipe": self.recipe_at[t], "label": label, "produced": produced}
        for j, s in enumerate(SIGNALS):
            val = v[s] + self.sn[s] * self.eps_sensor[t, j]
            kind = int(self.fault[s][t])
            if kind == 1:
                if self.stuck_val[s] is None:
                    self.stuck_val[s] = val
                val = self.stuck_val[s]
            else:
                self.stuck_val[s] = None
            if kind == 2:
                val = float("nan")
            elif kind == 3:
                val += self.spike_amp[s][t]
            row[s] = val
            row[f"fault_{s}"] = kind
        return row

    def normalized(self, obs: dict) -> dict:
        """What an operator 'sees': observed values relative to the recipe, in tolerance units."""
        ref = self.cfg["context_refs"]
        out = {}
        for s in CONTROLLED:
            x = obs[s]
            out[s] = 0.0 if x != x else (x - self.sp[s]) / self.tol[s]
        for s in ("humidity", "load"):
            x = obs[s]
            out[s] = 0.0 if x != x else (x - ref[s]["ref"]) / ref[s]["scale"]
        x = obs["vibration"]
        out["vibration"] = 0.0 if x != x else x / self.cfg["vibration"]["alarm"]
        return out

    # ---------------------------------------------------------------- control
    def apply(self, action_id: str | None, obs: dict) -> None:
        if not action_id or action_id == "none":
            return
        a = self.actions[action_id]
        for s, ch in a["changes"].items():
            seen = obs[s] if obs[s] == obs[s] else self._true[s]
            if s == "vibration":
                red = max(-ch["rel"] * seen * self.sim["gain"]["vibration"], 0.0)
                dv = self.dist["vibration"]
                d_now = float(dv[min(self.t, self.n - 1)])
                if d_now > 0.02:                       # an inspection removes the fault behind a bump
                    end = self.t + 1
                    while end < self.n and dv[end] > 0.02:
                        end += 1
                    dv[self.t + 1:end] *= max(0.0, 1.0 - red / d_now)
                red_wear = min(self.wear, max(red - max(d_now, 0.0), 0.0))
                new_wear = self.wear - red_wear
                self.age = self.cycle * math.sqrt(max(new_wear, 0.0) / self.w_end)
            else:
                cmd = command_delta(ch, seen)
                lo, hi = self.lim[s]
                self.adj[s] = float(np.clip(self.adj[s] + cmd, lo - self.sp[s], hi - self.sp[s]))
        if a.get("downtime_min", 0) > 0:
            self.downtime_left = int(math.ceil(a["downtime_min"] / self.res))

    def advance(self) -> None:
        t = self.t
        for j, s in enumerate(CONTROLLED):
            target = self.sp[s] + self.sim["gain"][s] * self.adj[s]
            self.x_dyn[s] += self.sim["lag"][s] * (target - self.x_dyn[s]) + self.pn[s] * self.eps_proc[t, j]
        self.age += 1.0
        if t + 1 >= self.next_maint:
            self.age = 0.0
            self.next_maint = t + 1 + int(self.cycle * self.rng.uniform(1.0, 1.5))   # maintenance is often late
        if self.downtime_left > 0:
            self.downtime_left -= 1
        self.t += 1
        if self.t < self.n and self.t in self.change_at:
            self.sp = dict(self.cfg["recipes"][self.recipe_at[self.t]])
            self.x_dyn = dict(self.sp)
            self.adj = {s: 0.0 for s in CONTROLLED}


# ----------------------------------------------------------------------------- operators
class OperatorPolicy:
    """Late, imperfect, confounded operator + optional randomised hold blocks (step tests)."""

    def __init__(self, cfg: dict, rng, n_steps: int, rct_share: float = 0.0, block: int = 36):
        self.cfg, self.rng = cfg, rng
        self.o = cfg["simulator"]["operator"]
        self.L = cfg["simulator"]["label"]
        self.ids = [a["id"] for a in cfg["actions"] if a["id"] != "none"]
        self.hold_until = -1
        self.last_assign = -10 ** 9
        self.rct = np.zeros(n_steps, dtype=bool)
        for s in rng.integers(0, max(n_steps - block, 1), int(n_steps * rct_share / block)):
            self.rct[s:s + block] = True

    def diagnose(self, o: dict) -> tuple[str, str]:
        L, pn = self.L, self.o["proxy_noise"]
        zh = (L["c_h1"] * o["heat_1"] + L["c_h2"] * o["heat_2"] - L["c_speed"] * o["speed"]
              + L["c_load"] * o["load"] + self.rng.normal(0, pn))
        zm = o["moisture"] + L["hum_k"] * o["humidity"] + self.rng.normal(0, 1.5 * pn)
        mech_v = o["vibration"] > L["vib_thr_rel"] * (1 + self.rng.normal(0, 0.03))
        mech_p = abs(o["pressure"]) > L["press_thr"] + self.rng.normal(0, 0.2)
        if mech_v:
            return "mechanical", "inspect_drive"
        if mech_p:
            return "mechanical", "steam_down" if o["pressure"] > 0 else "steam_up"
        if zh > L["over_thr"]:
            if self.rng.random() < 0.25:
                return "overheat", "speed_up_10"
            return "overheat", "heat_down_10" if zh > L["over_thr"] + 0.9 else "heat_down_5"
        if zh < -L["under_thr"]:
            if self.rng.random() < 0.25:
                return "undercooked", "speed_down_10"
            return "undercooked", "heat_up_10" if zh < -(L["under_thr"] + 0.9) else "heat_up_5"
        if abs(zm) > L["moist_thr"]:
            return "moisture", "water_down" if zm > 0 else "water_up"
        return "ok", "none"

    def decide(self, t: int, o: dict) -> tuple[str, str, str]:
        cls, intended = self.diagnose(o)
        if cls == "ok":
            return "none", "none", ""
        if t < self.hold_until:
            return "none", intended, ""
        if self.rct[t]:
            if t - self.last_assign < 12:
                return "none", intended, ""
            self.last_assign = t
            self.hold_until = t + self.o["cooldown"]
            if self.rng.random() < 0.5:
                return intended, intended, "treat"
            return "none", intended, "control"
        p = self.o["notice_prob"] * (0.5 if intended == "inspect_drive" else 1.0)
        if self.rng.random() < p:
            act = intended
            if self.rng.random() < self.o["wrong_prob"]:
                act = self.ids[int(self.rng.integers(len(self.ids)))]
            self.hold_until = t + self.o["cooldown"]
            return act, intended, ""
        return "none", intended, ""


# ----------------------------------------------------------------------------- batch generation
def simulate(cfg: dict, days: float, seed: int | None = None, rct_share: float = 0.45,
             stress: bool = False, start: str = "2026-01-01") -> pd.DataFrame:
    """Generate a canonical-unit frame with operator logs and hidden ground-truth columns."""
    n = int(days * 1440 / cfg["resolution_min"])
    base_seed = cfg["simulator"]["seed"] if seed is None else seed
    sim = PlantSim(cfg, n, base_seed, start, stress)
    op = OperatorPolicy(cfg, np.random.default_rng(base_seed + 1), n, rct_share)
    rows = []
    for t in range(n):
        o = sim.observe()
        act, intended, arm = op.decide(t, sim.normalized(o))
        sim.apply(act, o)
        o.update(action=act, intended_action=intended, rct_arm=arm)
        rows.append(o)
        sim.advance()
    df = pd.DataFrame(rows)
    df["plant_id"] = cfg["plant_id"]
    return df
