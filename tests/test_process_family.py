"""Tests of the chemical-process family (Tennessee Eastman adapter, diagnosis kernel, PCA baseline).

No network and no benchmark data are needed: the kernel is exercised on small synthetic plants built from the real
`tep.yaml` structure. Only the loader test uses the real files, and it is skipped when `data/tep/` is absent.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from padvisor import registry
from padvisor.config import CHEM_DIR, load_plant, signals_of, validate_config
from padvisor.diagnosis import (ClassConditionalOOD, Diagnoser, Run, block_folds, confirmed, first_alarm_delay,
                                fit_pack, make_table, score_run)
from padvisor.features import WIN, features_from_windows as thermal_features, trend_block
from padvisor.process_features import Reference, build_features, feature_names, window_features
from padvisor.quality import calibrate_quality, check_window, flag_frame
from padvisor.spc import PCAMonitor, oof_threshold

ROOT = Path(__file__).resolve().parent.parent
FAST = dict(depth=4, learning_rate=0.2, iterations=40, l2_leaf_reg=3.0)


# ----------------------------------------------------------------------------------------- a small synthetic plant
def mini_cfg(n_sig: int = 6, faults: tuple[str, ...] = ("idv_01", "idv_02")) -> dict:
    """The real TEP config cut down to a few signals and fault classes."""
    cfg = copy.deepcopy(load_plant("tep", config_dir=CHEM_DIR))
    keep = signals_of(cfg)[:n_sig]
    cfg["signals"] = {s: cfg["signals"][s] for s in keep}
    cfg["valid_range"] = {s: [-1e6, 1e6] for s in keep}
    cfg["classes"] = {c: cfg["classes"][c] for c in ("ok", *faults)}
    cfg["quality"] = {**cfg["quality"], "max_step": {s: 8.0 for s in keep}}
    return cfg


def ar1(rng, n: int, k: int, phi: float = 0.7) -> np.ndarray:
    x = np.zeros((n, k))
    e = rng.normal(size=(n, k))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def make_run(cfg, rng, fault: str | None, n: int = 300, onset: int = 0, shift_sig: int = 0, shift: float = 4.0) -> Run:
    sigs = signals_of(cfg)
    X = ar1(rng, n, len(sigs))
    label = np.array(["ok"] * n, dtype=object)
    if fault:
        X[onset:, shift_sig] += shift
        label[onset:] = fault
    df = pd.DataFrame(X, columns=sigs)
    df.insert(0, "timestamp", pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n) * 3, unit="min"))
    df.insert(1, "recipe", "base_case")
    df["label"] = label
    return Run(f"{fault or 'ok'}_{shift_sig}", df, onset if fault else None, fault or "ok")


@pytest.fixture(scope="module")
def plant():
    cfg = mini_cfg()
    rng = np.random.default_rng(3)
    train = [make_run(cfg, rng, None, 500), make_run(cfg, rng, "idv_01", 300, shift_sig=0), make_run(cfg, rng, "idv_02", 300, shift_sig=2)]
    test = [make_run(cfg, rng, None, 400), make_run(cfg, rng, "idv_01", 400, onset=150, shift_sig=0),
            make_run(cfg, rng, "idv_02", 400, onset=150, shift_sig=2)]
    ref = Reference.fit(train[0].df, cfg)
    return cfg, train, test, ref


# ----------------------------------------------------------------------------------------- configuration
def test_tep_config_is_valid():
    cfg = load_plant("tep", config_dir=CHEM_DIR)
    errors, _ = validate_config(cfg)
    assert errors == []
    assert len(signals_of(cfg)) == 52
    assert len(cfg["classes"]) == 22 and "ok" in cfg["classes"]
    assert cfg["family"] == "process_generic"
    assert len(cfg["columns"]) == 52 and all(v["signal"] in cfg["signals"] for v in cfg["columns"].values())


def test_process_validator_catches_problems():
    cfg = mini_cfg()
    bad = copy.deepcopy(cfg)
    del bad["classes"]["ok"]
    bad["valid_range"][signals_of(bad)[0]] = [5, 1]
    errors, _ = validate_config(bad)
    assert any("ok" in e for e in errors) and any("valid_range" in e for e in errors)
    bad2 = copy.deepcopy(cfg)
    bad2["columns"]["extra"] = {"signal": "no_such_signal", "unit": "pct"}
    assert any("unknown signal" in e for e in validate_config(bad2)[0])


def test_thermal_family_still_validates():
    errors, _ = validate_config(load_plant("bakery_a"))
    assert errors == []


# ----------------------------------------------------------------------------------------- features
def test_trend_block_definition_and_thermal_parity():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(5, WIN, 8))
    last, s3, s6, sd6 = trend_block(W)
    assert np.allclose(last, W[:, -1]) and np.allclose(s3, W[:, -1] - W[:, -4])
    assert np.allclose(s6, W[:, -1] - W[:, 0]) and np.allclose(sd6, W[:, 1:].std(axis=1, ddof=1))
    F = thermal_features(W)
    assert np.allclose(F[:, :8], last)          # the thermal recipe still starts with the shared block


def test_process_features_shape_and_online_equals_offline(plant):
    cfg, train, _, ref = plant
    df = train[1].df
    F = build_features(df, ref)
    assert F.shape == (len(df), 4 * len(signals_of(cfg))) and list(F.columns) == feature_names(ref.signals)
    assert F.iloc[:WIN - 1].isna().all().all() and not F.iloc[WIN - 1:].isna().any().any()
    # a streaming window gives exactly the feature row the offline build gives
    t = 123
    online = window_features(df.iloc[t - WIN - 1:t + 1], ref, n_last=3)
    assert np.allclose(online, F.iloc[t - 2:t + 1].to_numpy())


def test_reference_roundtrip_and_constant_signal(plant):
    cfg, train, _, ref = plant
    back = Reference.from_dict(ref.to_dict())
    assert np.allclose(back.mean, ref.mean) and np.allclose(back.scale, ref.scale)
    flat = train[0].df.copy()
    flat[signals_of(cfg)[0]] = 5.0
    r = Reference.fit(flat, cfg)
    assert np.isfinite(r.normalize(flat)).all()      # a constant signal must not produce inf / NaN


# ----------------------------------------------------------------------------------------- quality gate
def test_calibrate_quality_handles_sampled_analyser():
    cfg = mini_cfg()
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame(rng.normal(size=(n, 6)), columns=signals_of(cfg))
    s = signals_of(cfg)[3]
    df[s] = np.repeat(rng.normal(size=n // 5), 5)             # analyser: a new value every 5th sample
    q = calibrate_quality(df, cfg)
    assert q["stuck_window_by_signal"][s] == 7 and signals_of(cfg)[0] not in q["stuck_window_by_signal"]
    assert all(v > 0 for v in q["max_step"].values())
    cq = copy.deepcopy(cfg)
    cq["quality"] = {**cfg["quality"], **q}
    flags = flag_frame(df, cq)
    assert (flags[s] == "").all()                              # healthy repetition is not a fault...
    broken = df.copy()
    broken.loc[200:215, s] = 3.3
    assert (flag_frame(broken, cq)[s].iloc[210:216] == "stuck").all()   # ...but a long freeze is


def test_calibrated_step_limit_covers_step_like_signals():
    cfg = mini_cfg()
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(500, 6)), columns=signals_of(cfg))
    s = signals_of(cfg)[1]
    df[s] = np.repeat(rng.normal(size=100) * 3, 5)            # held values with big legitimate jumps
    q = calibrate_quality(df, cfg)
    cq = copy.deepcopy(cfg)
    cq["quality"] = {**cfg["quality"], **q}
    assert (flag_frame(df, cq)[s] == "spike").sum() == 0


def test_quality_report_marks_missing_signal():
    cfg = mini_cfg()
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.normal(size=(30, 6)), columns=signals_of(cfg))
    df.iloc[-1, 2] = np.nan
    rep = check_window(df, cfg)
    assert rep["status"][signals_of(cfg)[2]] == "missing" and rep["trusted"]    # critical list is empty: report only


# ----------------------------------------------------------------------------------------- PCA baseline
def test_pca_limits_on_gaussian_data():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(8, 8))
    X = rng.normal(size=(4000, 8)) @ A
    m = PCAMonitor(variance=0.9, alpha=0.01).fit(X)
    t2, q = m.scores(rng.normal(size=(20000, 8)) @ A)
    assert 0.003 < (t2 > m.t2_limit).mean() < 0.02          # independent Gaussian: the analytic limit is about right
    assert 0.003 < (q > m.q_limit).mean() < 0.03
    shifted = rng.normal(size=(500, 8)) @ A + 6 * A[0]
    assert (m.combined(shifted) > 1).mean() > 0.9


def test_oof_threshold_is_higher_than_in_sample_limit_for_autocorrelated_data():
    rng = np.random.default_rng(6)
    X = ar1(rng, 500, 12, phi=0.9)
    thr = oof_threshold(X, folds=5, gap=10, far=0.01)
    m = PCAMonitor().fit(X)
    in_sample_far = (m.combined(X) > 1).mean()
    held_far = (m.combined(ar1(rng, 2000, 12, phi=0.9)) > 1).mean()
    assert thr > 1.0 and held_far > in_sample_far        # the analytic limit under-states false alarms on process data


def test_trip_row_finds_frozen_tail_and_ignores_healthy_runs():
    from padvisor.tep import trip_row

    cfg = load_plant("tep", config_dir=CHEM_DIR)
    rng = np.random.default_rng(8)
    df = pd.DataFrame(rng.normal(size=(300, 52)), columns=signals_of(cfg))
    assert trip_row(df, cfg) is None
    cols = [c for c in signals_of(cfg) if c.startswith("xmeas_") and int(c.split("_")[1]) <= 22]
    df.loc[200:, cols] = df.loc[199, cols].to_numpy()            # the XMEAS(1..22) columns freeze from row 199; others keep moving
    assert trip_row(df, cfg) == 199
    short = pd.DataFrame(rng.normal(size=(300, 52)), columns=signals_of(cfg))
    short.loc[295:, cols] = short.loc[295, cols].to_numpy()
    assert trip_row(short, cfg) is None                          # a frozen tail shorter than 10 rows is not a trip


# ----------------------------------------------------------------------------------------- alarm logic
def test_confirmed_and_delay():
    f = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 1], bool)
    assert confirmed(f, 3).tolist() == [False, False, False, False, False, False, True, False, False, False]
    assert confirmed(f, 1).tolist() == f.tolist()
    g = np.r_[np.zeros(20, bool), np.ones(10, bool)]
    assert first_alarm_delay(g, 18, 3) == 4              # flags start at 20, third consecutive at 22 -> 22 - 18
    assert first_alarm_delay(np.zeros(30, bool), 5, 3) is None


def test_block_folds_are_contiguous_and_balanced(plant):
    _, train, _, ref = plant
    t = make_table(train, ref, guard=10)
    fold = block_folds(t, 5)
    for i in np.unique(t.run):
        f = fold[t.run == i]
        assert (np.diff(f) >= 0).all() and set(f) == set(range(5))     # time blocks, never interleaved
        assert max(np.bincount(f)) - min(np.bincount(f)) <= 1


def test_table_marks_steady_rows(plant):
    _, train, _, ref = plant
    t = make_table(train, ref, guard=10)
    fault_rows = t.y != "ok"
    assert not (t.steady & ~t.valid).any()
    rows = np.flatnonzero(t.run == t.run[np.flatnonzero(fault_rows)[0]])      # a run that is faulty from sample 0
    assert t.pos[rows][t.steady[rows]].min() >= 10               # nothing inside the guard period is trained on


# ----------------------------------------------------------------------------------------- diagnosis end to end
@pytest.fixture(scope="module")
def pack(plant):
    cfg, train, _, ref = plant
    return fit_pack(train, cfg, ref, FAST, folds=3, gap=10, log=lambda *_: None)


def test_pack_detects_and_diagnoses_synthetic_faults(plant, pack):
    cfg, _, test, _ = plant
    assert 0.0 < pack.tau_raw < 1.0 and pack.consecutive == cfg["detection"]["consecutive"]
    sc_norm, sc1, sc2 = (score_run(pack, r) for r in test)
    far = (sc_norm["risk_raw"][sc_norm["valid"]] > pack.tau_raw).mean()
    assert far < 0.05
    for run, sc, cls in ((test[1], sc1, "idv_01"), (test[2], sc2, "idv_02")):
        flags = np.where(sc["valid"], sc["risk_raw"] > pack.tau_raw, False)
        delay = first_alarm_delay(flags, run.onset, pack.consecutive)
        assert delay is not None and delay <= 20      # tiny model, mild shift: a loose behavioural bound, not a benchmark
        steady = sc["valid"] & (np.arange(len(sc["valid"])) >= run.onset + 10)
        pred = np.array(pack.classes)[sc["P"][steady].argmax(1)]
        assert (pred == cls).mean() > 0.8


def test_class_conditional_ood_separates_unseen_data(plant, pack):
    cfg, train, _, ref = plant
    t = make_table(train, ref, guard=10)
    cols = [n for n in t.names if n.startswith("d_")]
    m = t.valid & t.steady
    F = t.frame()[m]
    ood = ClassConditionalOOD(cols).fit(F, t.y[m])
    rng = np.random.default_rng(9)
    alien = make_run(cfg, rng, "idv_01", 200, shift_sig=4, shift=6.0)       # a pattern no training class has
    known = make_run(cfg, rng, "idv_01", 200, shift_sig=0)
    s_alien = ood.score(build_features(alien.df, ref).dropna())
    s_known = ood.score(build_features(known.df, ref).dropna())
    assert np.median(s_alien) > 2 * np.median(s_known)


def test_diagnoser_replays_a_fault_through_registry(tmp_path, plant, pack):
    from padvisor.models import ModelBundle

    cfg, _, test, ref = plant
    meta = {"family": cfg["family"], "status": "shadow_only", "gates": {}, "reference": ref.to_dict(),
            "quality": {"stuck_window_by_signal": {}, "max_step": {s: 8.0 for s in signals_of(cfg)}}}
    registry.save_plant_version("tep", "v1", bundle=ModelBundle(pack.model, {}, FAST, features=pack.names),
                                calibrators={"state": pack.calibrator}, conformal=pack.conformal, ood=pack.ood, gains={},
                                policy={"tau_raw": pack.tau_raw, "consecutive": pack.consecutive}, metadata=meta, root=tmp_path)
    dg = Diagnoser("tep", None, tmp_path, cfg=copy.deepcopy(cfg))
    run = test[1]                                          # fault idv_01 from sample 150
    quiet = dg.diagnose(run.df.iloc[100:130])
    assert quiet["status"] in ("normal", "watch") and "drivers" not in quiet
    outs = [dg.diagnose(run.df.iloc[end - 40:end]) for end in range(170, 230, 3)]     # windows ending inside the fault
    alarms = [o for o in outs if o["status"] == "alarm"]
    assert len(alarms) >= len(outs) // 2                       # a mild synthetic shift: most, not necessarily all, windows
    assert all(o["top"][0]["class"] == "idv_01" and o["drivers"] for o in alarms)
    assert sum("xmeas_01" in d["feature"] for o in alarms for d in o["drivers"]) >= len(alarms)   # the shifted signal drives it
    assert dg.diagnose(run.df.iloc[:5])["status"] == "insufficient_history"


# ----------------------------------------------------------------------------------------- the real benchmark files
@pytest.mark.skipif(not (ROOT / "data" / "tep" / "d00.dat").exists(), reason="run scripts/fetch_tep.py to download the benchmark")
def test_tep_loader_layout_and_labels():
    from padvisor.tep import ONSET_TEST, make_runs

    cfg = load_plant("tep", config_dir=CHEM_DIR)
    train, test = make_runs(cfg)
    assert len(train) == len(test) == 22
    assert train[0].fault == "ok" and train[0].df.shape[0] == 500 and test[0].df.shape[0] == 960
    assert all(r.df.shape[0] == 480 and r.onset == 0 for r in train[1:])
    for r in test[1:]:
        lab = r.df["label"].to_numpy()
        assert r.df.shape[0] == 960 and r.onset == ONSET_TEST
        assert (lab[:ONSET_TEST] == "ok").all() and (lab[ONSET_TEST:] == r.fault).all()
    assert list(train[0].df.columns[2:54]) == signals_of(cfg) and not train[0].df[signals_of(cfg)].isna().any().any()
