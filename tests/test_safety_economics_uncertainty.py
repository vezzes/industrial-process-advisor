import numpy as np
import pytest

from padvisor.config import action_by_id
from padvisor.economics import option_cost, pareto_flags
from padvisor.safety import block_reasons, triggered_interlocks
from padvisor.uncertainty import ConformalSets, OODDetector, RiskCalibrator, calibrated_probs, ece_score

NOW = {"heat_1": 180.0, "heat_2": 200.0, "speed": 2.0, "moisture": 38.0, "pressure": 3.2, "humidity": 50.0, "load": 75.0, "vibration": 2.5}


def test_limits_and_recipe_distance_block_actions(cfg):
    acts = action_by_id(cfg)
    hot = {**NOW, "heat_1": 223.0, "heat_2": 243.0}
    assert block_reasons(cfg, acts["heat_up_10"], hot, "white_bread", []) != []
    assert block_reasons(cfg, acts["heat_down_5"], hot, "white_bread", []) == []       # corrective moves stay allowed
    assert block_reasons(cfg, acts["none"], hot, "white_bread", []) == []


def test_interlock_allows_only_listed_actions(cfg):
    acts = action_by_id(cfg)
    state = {**NOW, "vibration": 7.5}
    il = triggered_interlocks(cfg, state)
    assert il and block_reasons(cfg, acts["heat_down_5"], state, "white_bread", il)
    assert block_reasons(cfg, acts["inspect_drive"], state, "white_bread", il) == []
    assert triggered_interlocks(cfg, NOW) == []


def test_economics_signs_and_modes(cfg):
    acts = action_by_id(cfg)
    probs_bad = {"ok": 0.2, "overheat": 0.8, "undercooked": 0, "moisture": 0, "mechanical": 0}
    probs_ok = {"ok": 0.99, "overheat": 0.01, "undercooked": 0, "moisture": 0, "mechanical": 0}
    slow = {**NOW, "speed": 1.8}
    c_none = option_cost(cfg, "balanced", acts["none"], NOW, NOW, probs_bad, "white_bread")
    c_fix = option_cost(cfg, "balanced", acts["heat_down_5"], NOW, {**NOW, "heat_1": 175, "heat_2": 195}, probs_ok, "white_bread")
    assert c_fix["weighted"] < c_none["weighted"] and c_fix["energy"] < 0
    assert option_cost(cfg, "balanced", acts["speed_down_10"], NOW, slow, probs_ok, "white_bread")["throughput"] > 0
    stop = option_cost(cfg, "balanced", acts["inspect_drive"], NOW, NOW, probs_ok, "white_bread")
    assert stop["throughput"] == pytest.approx(10 / 60 * cfg["economics"]["downtime_cost_per_hour"])
    q = option_cost(cfg, "quality_first", acts["heat_down_5"], NOW, NOW, probs_bad, "white_bread")["weighted"]
    t = option_cost(cfg, "throughput_first", acts["heat_down_5"], NOW, NOW, probs_bad, "white_bread")["weighted"]
    assert q > t                                                  # quality-first weighs the defect cost more


def test_pareto_flags():
    costs = [{"quality": 1, "throughput": 5, "energy": 1}, {"quality": 2, "throughput": 6, "energy": 2},
             {"quality": 5, "throughput": 1, "energy": 1}]
    assert pareto_flags(costs) == [True, False, True]


def test_ece_and_calibrator():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert ece_score(p, y) < 0.02
    over = np.clip(p * 1.0 + 0.25, 0, 1)                           # overconfident risk
    cal = RiskCalibrator().fit(over, y)
    assert ece_score(cal.transform(over), y) < ece_score(over, y) * 0.5
    tiny = RiskCalibrator().fit(over[:30], y[:30])
    assert tiny.method in ("identity", "platt")


def test_calibrated_probs_sum_to_one():
    P = np.array([[0.6, 0.2, 0.1, 0.05, 0.05], [0.1, 0.5, 0.2, 0.1, 0.1]])
    rng = np.random.default_rng(1)
    cal = RiskCalibrator().fit(1 - P[rng.integers(0, 2, 500), 0], rng.integers(0, 2, 500))
    out = calibrated_probs(P, 0, cal)
    assert np.allclose(out.sum(1), 1.0)


def test_conformal_coverage_close_to_target():
    rng = np.random.default_rng(2)
    n, k = 6000, 4
    logits = rng.normal(size=(n, k)) * 2
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in P])
    cf = ConformalSets(0.1).fit(P[:3000], y[:3000])
    cov = cf.coverage(P[3000:], y[3000:])["coverage"]
    assert 0.86 < cov < 0.94


def test_ood_flags_far_points(cfg, sim_df):
    from padvisor.features import build_features
    F = build_features(sim_df, cfg).dropna()
    det = OODDetector(0.999).fit(F)
    far = F.iloc[:50].copy()
    far["d_heat_1"] += 15
    far["d_heat_2"] -= 15
    assert det.is_ood(far).mean() > 0.9 and det.is_ood(F.iloc[:2000]).mean() < 0.05
