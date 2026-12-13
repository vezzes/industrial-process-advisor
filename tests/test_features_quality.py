import numpy as np
import pandas as pd

from padvisor.config import SIGNALS
from padvisor.features import FEATURES, WIN, build_features, features_from_windows, window_matrix
from padvisor.quality import check_window, evaluate_detector, impute_noncritical


def test_online_features_equal_offline(cfg, sim_df):
    F = build_features(sim_df, cfg)
    for i in (50, 777, 1500):
        on = features_from_windows(window_matrix(sim_df.iloc[: i + 1], cfg)[None])[0]
        assert np.allclose(on, F.iloc[i].to_numpy(), equal_nan=True)
    assert F.iloc[: WIN - 1].isna().all().all() and list(F.columns) == FEATURES


def test_features_are_relative_to_the_recipe(cfg, sim_df):
    """Shifting the recipe setpoints and the readings together must not change the features."""
    import copy
    d = sim_df.iloc[:200].copy()
    cfg2 = copy.deepcopy(cfg)
    for r in cfg2["recipes"].values():
        r["heat_1"] += 30
    d2 = d.copy()
    d2["heat_1"] += 30
    a, b = build_features(d, cfg), build_features(d2, cfg2)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_unknown_recipe_gives_undefined_features(cfg, sim_df):
    d = sim_df.iloc[:40].copy()
    d["recipe"] = "mystery"
    last = build_features(d, cfg).iloc[-1]
    ctrl = set(next(iter(cfg["recipes"].values())))              # signals that have a recipe setpoint
    rel = [f"d_{k}" for k in ctrl if f"d_{k}" in FEATURES]
    assert rel and last[rel].isna().all()                      # nothing is guessed relative to an unknown recipe


def _quiet_window(cfg, n=30, seed=0):
    """A healthy, slightly noisy window around plausible values (controlled, no simulator faults)."""
    rng = np.random.default_rng(seed)
    mid = {s: float(np.mean(cfg["valid_range"][s])) for s in SIGNALS}
    d = pd.DataFrame({s: mid[s] + rng.normal(0, 0.01 * (cfg["valid_range"][s][1] - cfg["valid_range"][s][0]), n) for s in SIGNALS})
    d.insert(0, "timestamp", pd.date_range("2026-01-01", periods=n, freq="5min"))
    d["recipe"] = next(iter(cfg["recipes"]))
    return d


def test_quality_detects_each_fault_type(cfg):
    base = _quiet_window(cfg)
    assert check_window(base, cfg)["trusted"]
    stuck = base.copy(); stuck.loc[20:29, "heat_2"] = stuck.loc[20, "heat_2"]
    assert check_window(stuck, cfg)["status"]["heat_2"] == "stuck"
    miss = base.copy(); miss.loc[29, "pressure"] = np.nan
    assert check_window(miss, cfg)["status"]["pressure"] == "missing"
    oor = base.copy(); oor.loc[29, "moisture"] = cfg["valid_range"]["moisture"][1] + 20
    assert check_window(oor, cfg)["status"]["moisture"] == "out_of_range"
    spike = base.copy(); spike.loc[29, "heat_1"] += 2 * cfg["quality"]["max_step"]["heat_1"]
    assert check_window(spike, cfg)["status"]["heat_1"] in ("spike", "out_of_range")
    assert not check_window(miss, cfg)["trusted"] or "pressure" not in cfg["quality"]["critical"]


def test_noncritical_fault_is_imputed_not_blocking(cfg):
    noncrit = [s for s in SIGNALS if s not in cfg["quality"]["critical"]]
    assert noncrit, "family config should have at least one non-critical signal"
    s = noncrit[0]
    w = _quiet_window(cfg, seed=1)
    w.loc[29, s] = np.nan
    rep = check_window(w, cfg)
    assert rep["trusted"] and s in rep["faulty"]
    assert not np.isnan(impute_noncritical(w, rep, cfg)[s].iloc[-1])


def test_detector_recall_on_simulated_faults(cfg, sim_df):
    res = evaluate_detector(sim_df, cfg)["critical"]
    assert res["recall"] > 0.7 and res["precision"] > 0.9
