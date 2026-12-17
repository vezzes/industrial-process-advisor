import numpy as np
import pandas as pd
import pytest

from padvisor.forecast48 import humidity_indicator, wear_indicator
from padvisor.impact import analyse_pilot, assign_shifts, minimum_detectable_reduction, power_table, shifts_needed
from padvisor.response import RESP_SIGNALS, choose_gains, default_prior, estimate_rct, expected_change
from padvisor.simulator import true_gain_30min


def test_choose_gains_prior_then_data(cfg):
    prior = default_prior(cfg)
    empty = {s: {"gain": None, "se": None, "n": 0} for s in RESP_SIGNALS}
    g = choose_gains(empty, empty, prior, cfg)
    assert all(v["source"] == "prior" and v["gain"] == prior[s] for s, v in g.items())
    rct = {**empty, "heat_1": {"gain": 0.4, "se": 0.05, "n": 60}}
    g = choose_gains(rct, empty, prior, cfg)
    assert g["heat_1"]["source"] == "rct" and abs(g["heat_1"]["gain"] - 0.4) < 0.05      # precise data dominates the prior
    noisy = {**empty, "heat_1": {"gain": 0.4, "se": 0.6, "n": 60}}
    assert choose_gains(noisy, empty, prior, cfg)["heat_1"]["gain"] > 0.65               # noisy data barely moves it


def test_randomised_estimate_recovers_truth(cfg):
    from padvisor.simulator import simulate
    est = [estimate_rct(simulate(cfg, 60, seed=s), cfg)["heat_1"]["gain"] for s in (21, 22)]
    assert abs(np.mean(est) - true_gain_30min(cfg, "heat_1")) < 0.3


def test_expected_change_uses_gain_and_relative_steps(cfg):
    from padvisor.config import action_by_id
    gains = {s: {"gain": 0.5} for s in RESP_SIGNALS}
    state = {"heat_1": 180.0, "heat_2": 200.0, "speed": 2.0, "moisture": 38.0, "pressure": 3.2, "vibration": 4.0}
    assert expected_change(gains, action_by_id(cfg)["heat_down_5"], state) == {"heat_1": -2.5, "heat_2": -2.5}
    assert expected_change(gains, action_by_id(cfg)["speed_up_10"], state)["speed"] == pytest.approx(0.1)


def test_expected_change_caps_vibration_at_healthy_baseline(cfg):
    from padvisor.config import action_by_id
    from padvisor.simulator import counterfactual_values

    action = action_by_id(cfg)["inspect_drive"]
    state = {"vibration": cfg["vibration"]["alarm"]}
    gains = {"vibration": {"gain": 1.0}}                  # a large learned gain must not break the physical floor
    dv = expected_change(gains, action, state, cfg)["vibration"]
    truth = counterfactual_values(cfg, state, "inspect_drive")["vibration"]
    after = state["vibration"] + dv
    assert after == pytest.approx(truth)
    assert after == pytest.approx(cfg["vibration"]["baseline"])
    assert expected_change(gains, action, state)["vibration"] < dv   # uncapped call stays linear (legacy API)


def _hist(vib_rel, hum, n=900):
    t = pd.date_range("2026-01-01", periods=n, freq="5min")
    return pd.DataFrame({"timestamp": t, "vibration": vib_rel, "humidity": hum})


def test_wear_indicator_states(cfg):
    n = 900
    rising = np.linspace(0.45, 0.80, n) * cfg["vibration"]["alarm"]
    w = wear_indicator(_hist(rising, 50.0), cfg)
    assert w["state"] in ("rising", "alarm_within_48h") and w["slope_per_day"] > 0.05
    flat = np.full(n, 0.5) * cfg["vibration"]["alarm"] + np.random.default_rng(0).normal(0, 0.01, n)
    assert wear_indicator(_hist(flat, 50.0), cfg)["state"] == "stable"
    assert wear_indicator(_hist(np.full(n, 1.2) * cfg["vibration"]["alarm"], 50.0), cfg)["state"] == "above_alarm"
    assert wear_indicator(_hist(0.5, 50.0, n=100), cfg) is None


def test_humidity_indicator(cfg):
    assert humidity_indicator(_hist(2.0, 70.0), cfg)["state"] == "humid_spell"
    assert humidity_indicator(_hist(2.0, 30.0), cfg)["state"] == "dry_spell"
    assert humidity_indicator(_hist(2.0, 50.0), cfg)["state"] == "typical"


def test_power_calculation_behaves():
    assert shifts_needed(0.15, 0.05, 0.2) > shifts_needed(0.15, 0.05, 0.4)
    assert shifts_needed(0.15, 0.08, 0.3) > shifts_needed(0.15, 0.04, 0.3)
    n = shifts_needed(0.15, 0.05, 0.3)
    assert minimum_detectable_reduction(0.15, 0.05, n) == pytest.approx(0.3, abs=0.02)
    assert [r["relative_reduction"] for r in power_table(0.15, 0.05)] == sorted(r["relative_reduction"] for r in power_table(0.15, 0.05))


def test_shift_assignment_is_balanced_within_each_day():
    arms = assign_shifts(200, np.random.default_rng(0)).reshape(-1, 3)
    assert all(("on" in d) and ("off" in d) for d in arms)
    assert 0.4 < (arms == "on").mean() < 0.6


def test_pilot_analysis_detects_a_real_difference_and_not_a_null():
    rng = np.random.default_rng(0)
    def frame(mu_on, mu_off):
        rows = [{"shift": i, "arm": "off", "defect_share": rng.normal(mu_off, 0.03), "cost": rng.normal(100, 10)} for i in range(40)]
        rows += [{"shift": 40 + i, "arm": "on", "defect_share": rng.normal(mu_on, 0.03), "cost": rng.normal(80, 10)} for i in range(40)]
        return pd.DataFrame(rows)
    real = analyse_pilot(frame(0.10, 0.16))
    assert real["defect_share"]["p_value"] < 0.01 and real["defect_share"]["ci95"][0] > 0
    null = analyse_pilot(frame(0.15, 0.15))
    assert null["defect_share"]["ci95"][0] < 0 < null["defect_share"]["ci95"][1]


def test_policy_tuning_never_loses_to_the_incumbent_on_tuning_data():
    from padvisor.tuning import evaluate_policy, tune_policy
    rng = np.random.default_rng(0)
    table = []
    for _ in range(300):
        dev = bool(rng.random() < 0.5)
        risk = float(np.clip(rng.normal(0.6 if dev else 0.15, 0.2), 0, 1))
        opts = [(float(rng.uniform(0, 0.6)), float(rng.normal(5, 5)), False, bool(rng.random() < 0.6)) for _ in range(4)]
        table.append({"dev": dev, "risk": risk, "opts": opts})
    inc = {"warn_risk": 0.2, "min_gain": 0.1}
    res = tune_policy(table, n_trials=25, seed=1, max_false_alert=0.5, start_points=[inc])
    base = evaluate_policy(table, inc["warn_risk"], inc["min_gain"])
    assert base["false_alert_rate"] <= 0.5
    assert res["chosen"]["fixed_share"] >= base["fixed_share"] - 1e-9
