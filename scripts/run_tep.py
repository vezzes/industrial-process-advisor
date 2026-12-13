"""Run the Tennessee Eastman study end to end and register the model.

    python scripts/fetch_tep.py          # once: download the benchmark files into data/tep/
    python scripts/run_tep.py            # about 20 minutes on 2 cores; heavy steps are cached in artifacts/_cache/tep/
    python scripts/run_tep.py --force    # ignore the cache

Writes results/tep.json and artifacts/tep/v1 (registry version with acceptance gates; status stays shadow_only because
two gates cannot be measured on this benchmark: sensor-fault recall and action resolution).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from padvisor import registry  # noqa: E402
from padvisor.audit import AuditLog  # noqa: E402
from padvisor.config import CHEM_DIR, config_hash, load_plant, signals_of, validate_config  # noqa: E402
from padvisor.diagnosis import Diagnoser, fit_pack, make_table, score_run  # noqa: E402
from padvisor.models import DEFAULT_PARAMS, ModelBundle, fit_state  # noqa: E402
from padvisor.process_features import Reference  # noqa: E402
from padvisor.quality import calibrate_quality  # noqa: E402
from padvisor.spc import PCAMonitor, oof_threshold  # noqa: E402
from padvisor.tep import make_runs  # noqa: E402
from padvisor.tep_study import (ablation_study, detection_study, diagnosis_study, novelty_study,  # noqa: E402
                                pre_trip_study, quality_study)

CACHE_DIR = ROOT / "artifacts" / "_cache" / "tep"
RESULTS = ROOT / "results"


class Cache:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def get(self, key: str):
        f = CACHE_DIR / f"{key}.joblib"
        return joblib.load(f) if self.enabled and f.exists() else None

    def put(self, key: str, obj) -> None:
        joblib.dump(obj, CACHE_DIR / f"{key}.joblib")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def replay_demo(plant: str, root: Path, test_runs, k: int = 6) -> dict:
    """Stream one faulty test run through the online Diagnoser; log alarm transitions to the hash-chained audit log."""
    dg = Diagnoser(plant, root=root)
    run = next(r for r in test_runs if r.fault == f"idv_{k:02d}")
    path = ROOT / "logs" / "tep_audit_demo.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    audit = AuditLog(path)
    last, first_alarm, lat, first = None, None, [], None
    for t in range(120, 260):
        out = dg.diagnose(run.df.iloc[t - 29:t + 1].reset_index(drop=True))
        lat.append(out["latency_ms"])
        if out["status"] != last:
            audit.log_event(plant, "status_change", {"t": t, "status": out["status"], "risk": round(out["risk"], 3),
                                                     "top": out["top"][0]["class"], "ts": out["time"]})
            last = out["status"]
        if out["status"] == "alarm" and first_alarm is None:
            first_alarm, first = t, out
    return {"fault": k, "onset": int(run.onset), "first_alarm_row": first_alarm,
            "delay_samples": None if first_alarm is None else first_alarm - run.onset,
            "diagnosis_at_first_alarm": None if first is None else {"top": first["top"], "conformal_set": first["conformal_set"],
                                                                    "drivers": [d["label"] for d in first.get("drivers", [])]},
            "median_latency_ms": float(np.median(lat)), "audit_chain": audit.verify()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="ignore cached models")
    ap.add_argument("--version", default=None, help="registry version to write (default: next)")
    ap.add_argument("--root", default=str(registry.ARTIFACTS))
    ap.add_argument("--smoke", help="tiny models, 2 folds, everything written under this directory (pipeline check only)")
    a = ap.parse_args()
    global CACHE_DIR, RESULTS
    if a.smoke:
        CACHE_DIR, RESULTS, a.root = Path(a.smoke) / "cache", Path(a.smoke) / "results", str(Path(a.smoke) / "artifacts")
    root, cache, t_start = Path(a.root), Cache(not a.force and not a.smoke), time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)

    cfg = load_plant("tep", config_dir=CHEM_DIR)
    errors, warns = validate_config(cfg)
    assert not errors, errors
    log(f"config valid ({len(signals_of(cfg))} signals, {len(cfg['classes'])} classes); warnings: {warns}")
    train, test = make_runs(cfg)
    normal_train = train[0].df
    ref = Reference.fit(normal_train, cfg)
    quality = calibrate_quality(normal_train, cfg)
    log(f"quality thresholds calibrated on normal data: stuck-window overrides {quality['stuck_window_by_signal']}")
    cfg_q = copy.deepcopy(cfg)
    cfg_q["quality"] = {**cfg["quality"], **quality}
    params = {**DEFAULT_PARAMS, **({"iterations": 15, "depth": 4} if a.smoke else {})}
    folds = 2 if a.smoke else 5
    guard = cfg["detection"]["guard_rows"]

    pca = PCAMonitor().fit(normal_train[signals_of(cfg)].to_numpy(float))
    pca_thr = oof_threshold(normal_train[signals_of(cfg)].to_numpy(float), folds=folds, gap=10,
                            far=cfg["detection"]["target_false_alarm"])
    log(f"PCA baseline: {pca.a} components, T2 limit {pca.t2_limit:.1f}, Q limit {pca.q_limit:.1f}; "
        f"held-out-calibrated threshold on max(T2/lim, Q/lim): {pca_thr:.3f}")

    pack = cache.get("pack")
    if pack is None:
        log("fitting the framework model (5-fold block CV + final fit)")
        pack = fit_pack(train, cfg, ref, params, folds=folds, gap=10, log=log)
        cache.put("pack", pack)
    else:
        log("loaded cached model")
    log(f"alarm threshold on raw risk: {pack.tau_raw:.4f}; OOF AUC (any fault vs normal) {pack.oof['auc_deviation']:.4f}")

    scores = [score_run(pack, r) for r in test]
    detection = detection_study(pack, pca, test, scores, guard, pca_thr, cfg["detection"]["target_false_alarm"])
    diagnosis = diagnosis_study(pack, test, scores, guard)
    quality_res = quality_study(cfg, quality, normal_train, test)
    pre_trip = pre_trip_study(pack, pca, cfg, test, scores, guard, pca_thr, cfg["detection"]["target_false_alarm"])
    log(f"plant trips: {pre_trip['trips']}")
    s = detection["summary_all"]
    log(f"detection: framework mean FDR {s['mean_fdr_framework']:.3f}, PCA analytic {s['mean_fdr_pca_either']:.3f}, "
        f"PCA held-out threshold {s['mean_fdr_pca_oof']:.3f}, PCA oracle-FAR {s['mean_fdr_pca_oracle_far']:.3f}; FAR framework {detection['far']['framework']['sample']:.3f}, "
        f"PCA analytic {detection['far']['pca_either']['sample']:.3f}, PCA held-out {detection['far']['pca_oof']['sample']:.3f}")
    log(f"diagnosis: fault-row accuracy {diagnosis['accuracy_fault_rows']:.3f}, macro-F1 (faults) {diagnosis['macro_f1_faults_only']:.3f}")

    t = make_table(train, ref, guard)
    mask = t.valid & t.steady
    last_names = [n for n in t.names if n.startswith("d_")]
    lo = cache.get("level_only")
    if lo is None:
        log("fitting the level-only ablation model")
        lo = fit_state(t.frame()[mask], t.y[mask], params, features=last_names, classes=pack.classes)
        cache.put("level_only", lo)
    ablation = ablation_study(pack, lo, test, scores, guard)
    log(f"ablation: {ablation}")

    novelty = novelty_study(train, test, cfg, ref, params, guard, log=log, cache=cache)
    log(f"novelty (mean over folds): {novelty['mean']}")

    # ---- registry: version, gates, status
    gate_inputs = {"auc_deviation": diagnosis["calibration"]["auc_any_fault"], "ece": diagnosis["calibration"]["ece_calibrated"],
                   "conformal_coverage": diagnosis["conformal"]["coverage"], "fault_recall": None, "resolution_gain": None}
    gates = registry.evaluate_gates(gate_inputs, cfg["gates"])
    version = a.version or registry.next_version("tep", root)
    snapshot = registry.data_snapshot_hash(pd.concat([r.df[signals_of(cfg)] for r in train], ignore_index=True))
    meta = {"family": cfg["family"], "status": "approved" if gates["_all_passed"] else "shadow_only", "gates": gates,
            "config_hash": config_hash(cfg), "reference": ref.to_dict(), "quality": quality,
            "trained_on": {"snapshot": snapshot, "runs": len(train), "rows": int(mask.sum()), "source": "Tennessee Eastman (Braatz files), training set"},
            "metrics": {"detection": detection["summary_all"], "far": detection["far"],
                        "diagnosis": {k: diagnosis[k] for k in ("accuracy_fault_rows", "macro_f1_faults_only", "top3_accuracy_fault_rows")},
                        "conformal": diagnosis["conformal"], "calibration": diagnosis["calibration"]},
            "notes": "Benchmark model: detection and diagnosis only. Gates for sensor-fault recall and action resolution are not measurable here."}
    registry.save_plant_version("tep", version, bundle=ModelBundle(pack.model, {}, params, features=pack.names),
                                calibrators={"state": pack.calibrator}, conformal=pack.conformal, ood=pack.ood, gains={},
                                policy={"tau_raw": pack.tau_raw, "consecutive": pack.consecutive,
                                        "target_false_alarm": cfg["detection"]["target_false_alarm"]},
                                metadata=meta, root=root)
    log(f"registered tep/{version}: status {meta['status']}, gates { {k: (v['passed'], v['measured']) for k, v in gates.items() if k != '_all_passed'} }")

    demo = replay_demo("tep", root, test)
    log(f"online replay of fault 6: first alarm {demo['delay_samples']} samples after onset, latency {demo['median_latency_ms']} ms, audit chain {demo['audit_chain']}")

    out = {"meta": {"benchmark": "Tennessee Eastman Process, Braatz group files (Downs & Vogel 1993; Chiang, Russell, Braatz 2001)",
                    "protocol": "trained on training files only; defaults, no tuning; threshold from out-of-fold normal rows; test files used once",
                    "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "runtime_min": round((time.time() - t_start) / 60, 1),
                    "n_train_rows": int(mask.sum()), "n_features": len(pack.names), "n_classes": len(pack.classes),
                    "catboost_params": {k: v for k, v in params.items()}, "registry_version": version,
                    "one_run_per_fault": "one training and one testing run per fault: differences of a few points are within run-to-run noise"},
           "detection": detection, "diagnosis": diagnosis, "quality_gate": quality_res, "pre_trip": pre_trip, "ablation": ablation, "novelty": novelty,
           "registry": {"version": version, "status": meta["status"], "gates": gates}, "replay_demo": demo}
    (RESULTS / "tep.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"wrote results/tep.json in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
