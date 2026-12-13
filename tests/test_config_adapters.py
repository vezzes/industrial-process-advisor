import copy

import numpy as np
import pandas as pd
import pytest

from padvisor.adapters import (from_canonical_value, regularize, to_canonical_frame, to_canonical_value, to_raw_frame)
from padvisor.config import SIGNALS, available_plants, config_hash, load_plant, validate_config


@pytest.mark.parametrize("plant", available_plants())
def test_every_plant_config_is_valid(plant):
    errors, _ = validate_config(load_plant(plant))
    assert errors == []


def test_validator_catches_problems():
    cfg = load_plant("bakery_a")
    bad = copy.deepcopy(cfg)
    bad["columns"]["zone1_temp"]["unit"] = "furlong"
    del bad["columns"]["line_load"]
    bad["recipes"]["white_bread"]["heat_1"] = 400
    bad["tolerances"]["speed"] = 0
    bad["vibration"] = {"baseline": 5, "alarm": 4, "stop": 7}
    errors = " | ".join(validate_config(bad)[0])
    for needle in ("furlong", "signal 'load' has no source column", "outside limits", "tolerance for 'speed'", "baseline < alarm < stop"):
        assert needle in errors


def test_config_hash_ignores_simulator_section():
    cfg = load_plant("bakery_a")
    other = copy.deepcopy(cfg)
    other["simulator"]["seed"] = 999
    assert config_hash(cfg) == config_hash(other)
    other["tolerances"]["heat_1"] = 7.0
    assert config_hash(cfg) != config_hash(other)


@pytest.mark.parametrize("unit,canon,value", [("degF", "degC", 350.0), ("ft/min", "m/min", 6.0), ("psi", "bar", 45.0),
                                              ("in/s", "mm/s", 0.1), ("kPa", "bar", 300.0), ("m/s", "m/min", 0.03)])
def test_unit_round_trip(unit, canon, value):
    x = to_canonical_value(value, unit, canon)
    assert from_canonical_value(x, unit, canon) == pytest.approx(value)


def test_known_conversions():
    assert to_canonical_value(212.0, "degF", "degC") == pytest.approx(100.0)
    assert to_canonical_value(100.0, "kPa", "bar") == pytest.approx(1.0)


def test_adapter_round_trip_in_native_units(sim_df):
    cfg = load_plant("bakery_b")
    from padvisor.simulator import simulate
    df = simulate(cfg, 2, seed=3)
    raw = to_raw_frame(df, cfg)
    assert "oven_front_F" in raw and raw["oven_front_F"].mean() > 300     # degF
    back = to_canonical_frame(raw, cfg)
    assert np.allclose(back[SIGNALS].to_numpy(float), df[SIGNALS].to_numpy(float), equal_nan=True)
    assert (back["label"].values == df["label"].values).all()


def test_regularize_fills_gaps_and_drops_duplicates():
    t = pd.date_range("2026-01-01", periods=10, freq="5min")
    df = pd.DataFrame({"timestamp": t, "recipe": "r", **{s: 1.0 for s in SIGNALS}})
    df = pd.concat([df.drop(index=[3, 4]), df.iloc[[0]]]).reset_index(drop=True)
    out, rep = regularize(df, 5)
    assert len(out) == 10 and rep["gap_rows_filled"] == 2 and rep["duplicates_dropped"] == 1
    assert out.loc[3, "heat_1"] != out.loc[3, "heat_1"]            # NaN in the gap
