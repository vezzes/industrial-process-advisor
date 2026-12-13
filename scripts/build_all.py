#!/usr/bin/env python
"""Build everything: synthetic plants, base model, four onboarded plants, studies, tuned policy, pilot.

    python scripts/build_all.py                 # all stages (about 20 minutes on 2 cores)
    python scripts/build_all.py --stages forecast,base,onboard
    python scripts/build_all.py --force         # recompute even if results exist

Stages (in order): data forecast base onboard transfer response ood policy pilot summary
Each stage writes results/<name>.json so a stopped run can be resumed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from padvisor.adapters import to_raw_frame  # noqa: E402
from padvisor.advisor import Advisor  # noqa: E402
from padvisor.config import load_plant  # noqa: E402
from padvisor.evaluation import ood_study, response_study  # noqa: E402
from padvisor.forecast48 import Forecast48, build_dataset, evaluate_forecast  # noqa: E402
from padvisor.impact import power_table, run_pilot  # noqa: E402
from padvisor.models import ModelBundle, train_bundle  # noqa: E402
from padvisor.onboard import onboard_plant  # noqa: E402
from padvisor.registry import ARTIFACTS, get_latest, list_versions  # noqa: E402
from padvisor.simulator import simulate  # noqa: E402
from padvisor.transfer import run_transfer_study  # noqa: E402
from padvisor.tuning import build_option_table, evaluate_policy, tune_base_params, tune_policy  # noqa: E402

PLANTS = ["bakery_a", "bakery_b", "biscuit_c", "pastry_d"]
MATURE = ["bakery_a", "bakery_b", "biscuit_c"]
NEW_PLANT = "pastry_d"
DAYS, TRAIN_DAYS, SPD = 60, 42, 288
RESULTS, DATA, SHARED = ROOT / "results", ROOT / "data", ARTIFACTS / "_shared"
STAGES = ["data", "forecast", "base", "onboard", "transfer", "response", "ood", "policy", "pilot", "summary"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(name: str, obj) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=float))


def load(name: str):
    return json.loads((RESULTS / name).read_text())


_world: dict = {}


def world() -> dict:
    """Four synthetic plants, 60 days each; the last 18 days of every plant are held-out test data."""
    if not _world:
        cfgs = {p: load_plant(p) for p in PLANTS}
        full = {p: simulate(c, DAYS) for p, c in cfgs.items()}
        cut = TRAIN_DAYS * SPD
        _world.update(cfgs=cfgs, full=full,
                      train={p: d.iloc[:cut].reset_index(drop=True) for p, d in full.items()},
                      test={p: d.iloc[cut:].reset_index(drop=True) for p, d in full.items()})
    return _world


# ----------------------------------------------------------------------------- stages
def stage_data(force: bool) -> None:
    w = world()
    DATA.mkdir(exist_ok=True)
    cut = TRAIN_DAYS * SPD
    for p in PLANTS:
        cfg, df = w["cfgs"][p], w["full"][p]
        replay = df.iloc[cut - 3 * SPD:].reset_index(drop=True)        # 3 days of history + 18 days of test
        raw = to_raw_frame(replay, cfg)
        raw["fault_truth"] = (replay[[c for c in replay if c.startswith("fault_")]] > 0).any(axis=1).astype(int).values
        raw.drop(columns=["action", "intended_action", "rct_arm"]).to_csv(DATA / f"replay_{p}.csv", index=False)
        log(f"replay_{p}.csv: {len(raw)} rows, native columns {list(cfg['columns'])[:3]}...")
    d = w["train"][NEW_PLANT].iloc[: 14 * SPD]
    to_raw_frame(d, w["cfgs"][NEW_PLANT]).to_csv(DATA / "onboarding_example_pastry_d.csv", index=False)
    log("onboarding_example_pastry_d.csv written (14 days, native units, with operator log)")


def stage_forecast(force: bool) -> None:
    if have("forecast.json") and not force:
        return
    w = world()
    cut = TRAIN_DAYS * SPD
    tr, te = {}, {}
    for p in PLANTS:
        d = build_dataset(w["full"][p], w["cfgs"][p])
        tr[p], te[p] = d[d["row"] + 576 <= cut], d[d["row"] >= cut]
    tr[NEW_PLANT] = tr[NEW_PLANT][tr[NEW_PLANT]["row"] + 576 <= 14 * SPD]
    fc = Forecast48.fit(tr)
    fc.save(SHARED / "forecast48")
    ev = evaluate_forecast(fc, te)
    save("forecast.json", {"evaluation": ev, "q80": fc.q80,
                           "note": "Skill is measured against a constant and a persistence baseline; 'validated' needs "
                                   "10% lower MAE than the constant and AUC >= 0.65. Unvalidated plants show only the "
                                   "physical indicators (drive wear trend, humidity spell) in the app."})
    for p, r in ev.items():
        log(f"forecast48 {p}: skill {r['skill_vs_constant']:+.2f} AUC {r['auc_high']} validated={r['validated']}")


def have(name: str) -> bool:
    return (RESULTS / name).exists()


def stage_base(force: bool) -> None:
    if have("base_params.json") and (SHARED / "base_ABC" / "bundle.json").exists() and not force:
        return
    w = world()
    frames = [(w["train"][p], w["cfgs"][p]) for p in MATURE]
    log("Optuna: tuning base-model hyperparameters (8 trials)")
    params = tune_base_params(frames, n_trials=8)
    log(f"best params {params}")
    base, info = train_bundle(frames, w["cfgs"]["bakery_a"]["policy"]["horizons_steps"], {k: v for k, v in params.items() if not k.startswith("_")})
    base.save(SHARED / "base_ABC")
    save("base_params.json", {"params": params, "trained_on": MATURE, "info": info})
    log(f"base model trained on {MATURE}: {info}")


def _params() -> dict:
    return {k: v for k, v in load("base_params.json")["params"].items() if not k.startswith("_")}


def stage_onboard(force: bool) -> None:
    if have("onboarding.json") and not force:
        return
    w = world()
    base = ModelBundle.load(SHARED / "base_ABC")
    fv = {p: r["validated"] for p, r in load("forecast.json")["evaluation"].items()}
    params = _params()
    out, gains_by_plant = {}, {}
    for p in MATURE:
        log(f"onboarding {p} (42 days, fine-tuned from base_ABC)")
        r = onboard_plant(w["cfgs"][p], w["train"][p], base=base, params=params, test_df=w["test"][p],
                          base_name="base_ABC", notes="mature plant: 6 weeks of history", forecast_validated=fv[p],
                          n_eval=150)
        out[p] = {"v1": r}
        gains_by_plant[p] = r["gains"]
        log(f"  {p} v1 status={r['status']} AUC={r['metrics']['classification']['auc_deviation']:.3f}")
    pooled = {s: float(np.mean([g[s]["gain"] for g in gains_by_plant.values()])) for s in next(iter(gains_by_plant.values()))}
    cfgD = w["cfgs"][NEW_PLANT]
    for days, label in ((14, "v1"), (28, "v2")):
        log(f"onboarding {NEW_PLANT} with {days} days of its own data ({label})")
        r = onboard_plant(cfgD, w["train"][NEW_PLANT].iloc[: days * SPD], base=base, params=params,
                          test_df=w["test"][NEW_PLANT], pooled_gains=pooled, base_name="base_ABC",
                          notes=f"new plant onboarded with {days} days of data", forecast_validated=fv[NEW_PLANT], n_eval=150)
        out.setdefault(NEW_PLANT, {})[label] = r
        log(f"  {NEW_PLANT} {label} status={r['status']} AUC={r['metrics']['classification']['auc_deviation']:.3f}")
    save("onboarding.json", out)


def stage_transfer(force: bool) -> None:
    if have("transfer.json") and not force:
        return
    w = world()
    log("transfer study: leave-one-plant-out, learning curves, absolute-feature ablation")
    res = run_transfer_study(w["cfgs"], w["train"], w["test"], _params(), weeks=(1, 2, 4), log=log)
    save("transfer.json", res)
    log(f"transfer summary: {json.dumps(res['summary']['mean'])}")


def stage_response(force: bool) -> None:
    if have("response_study.json") and not force:
        return
    w = world()
    log("response study: naive vs adjusted vs randomised vs final")
    res = response_study(w["cfgs"], seeds=(0, 1, 2), days=42)
    save("response_study.json", res)
    log(json.dumps({k: round(v["rmse"], 3) for k, v in res["overall"].items()}))


def stage_ood(force: bool) -> None:
    if have("ood.json") and not force:
        return
    w = world()
    out = {}
    for p in PLANTS:
        art = Advisor(p, cfg=w["cfgs"][p]).art
        stress = simulate(w["cfgs"][p], 14, seed=777, stress=True)
        out[p] = ood_study(art, w["cfgs"][p], w["test"][p], stress)
        log(f"ood {p}: AUC {out[p]['auc_normal_vs_novel']:.3f}, flags normal {out[p]['flag_rate_normal']:.3f} novel {out[p]['flag_rate_novel']:.3f}")
    save("ood.json", out)


def stage_policy(force: bool) -> None:
    if have("policy.json") and not force:
        return
    w = world()
    out = {}
    for p in PLANTS:
        cfg, te = w["cfgs"][p], w["test"][p]
        adv = Advisor(p, cfg=cfg)
        log(f"policy tuning {p}: building option tables")
        split = 9 * SPD
        tune_tab = build_option_table(adv, cfg, te, n_each=150, seed=3, lo=0, hi=split)
        val_tab = build_option_table(adv, cfg, te, n_each=150, seed=4, lo=split)
        default = {"warn_risk": cfg["policy"]["warn_risk"], "min_gain": cfg["policy"]["min_gain"]}
        tuned = tune_policy(tune_tab, n_trials=60, seed=0, start_points=[default])
        ch = tuned["chosen"]
        v_def = evaluate_policy(val_tab, default["warn_risk"], default["min_gain"])
        v_new = evaluate_policy(val_tab, ch["warn_risk"], ch["min_gain"])
        # Tuned thresholds are adopted only when they clearly help on the held-out split (>= 1.5 pp more deviations fixed).
        # Selecting on this split makes the reported validation numbers optimistic: they are not an independent test.
        adopted = v_new["fixed_share"] - v_def["fixed_share"] >= 0.015
        out[p] = {"default": {**default, "validation": v_def},
                  "tuned": {"warn_risk": ch["warn_risk"], "min_gain": ch["min_gain"], "validation": v_new},
                  "adopted": bool(adopted),
                  "front": tuned["front"], "max_false_alert": tuned["max_false_alert"],
                  "n_tune": len(tune_tab), "n_validation": len(val_tab)}
        use = ch if adopted else default
        pol = {"warn_risk": round(use["warn_risk"], 3), "alert_risk": round(max(cfg["policy"]["alert_risk"], use["warn_risk"] + 0.1), 3),
               "min_gain": round(use["min_gain"], 3), "tuned": bool(adopted)}
        (ARTIFACTS / p / get_latest(p) / "policy.json").write_text(json.dumps(pol, indent=2))
        log(f"  {p}: default {out[p]['default']['validation']} -> tuned {out[p]['tuned']['validation']} adopted={adopted} (warn={pol['warn_risk']}, min_gain={pol['min_gain']})")
    save("policy.json", out)


def stage_pilot(force: bool) -> None:
    if have("pilot.json") and not force:
        return
    w = world()
    out = {}
    for i, p in enumerate(PLANTS):
        adv = Advisor(p, cfg=w["cfgs"][p])
        t0 = time.time()
        r = run_pilot(w["cfgs"][p], adv, days=28, seed=9001 + i, adherence=0.8)
        out[p] = r
        d = r["defect_share"]
        log(f"pilot {p} ({time.time() - t0:.0f}s): off-spec off={d['off_mean']:.3f} on={d['on_mean']:.3f} "
            f"rel.reduction={d['relative_reduction']:.0%} CI={[round(x, 3) for x in d['ci95']]} p={d['p_value']:.3f}")
    base = float(np.mean([r["defect_share"]["off_mean"] for r in out.values()]))
    sd = float(np.mean([r["defect_share"]["sd_shift_off"] for r in out.values()]))
    save("pilot.json", {"plants": out, "planning": {"baseline_share": base, "sd_per_shift": sd, "table": power_table(base, sd)}})


def stage_summary(force: bool) -> None:
    summary = {"versions": {p: [{k: m.get(k) for k in ("version", "status", "is_latest", "notes")} for m in list_versions(p)] for p in PLANTS}}
    for name in ("onboarding", "transfer", "response_study", "ood", "policy", "pilot", "forecast"):
        summary[name + "_present"] = have(name + ".json")
    save("summary.json", summary)
    log("summary written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for name in a.stages.split(","):
        t0 = time.time()
        log(f"=== stage: {name}")
        try:
            globals()[f"stage_{name}"](a.force)
        except Exception:
            log(f"stage {name} FAILED")
            traceback.print_exc()
            sys.exit(1)
        log(f"=== {name} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
