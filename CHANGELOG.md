# Changelog

## 0.2.0 - second family: chemical process (Tennessee Eastman benchmark)

Detection and diagnosis only (no action recommendations) on a public benchmark from another industry, to test how much of the framework is plant-agnostic.

- New family `process_generic`: `configs/chemical/_base.yaml` + `tep.yaml` (52 signals, 22 classes), `padvisor/process_features.py`, `padvisor/diagnosis.py` (out-of-fold training, alarm threshold, conformal sets, online `Diagnoser`), `padvisor/spc.py` (PCA T2/Q baseline), `padvisor/tep.py`, `padvisor/tep_study.py`.
- Benchmark data is downloaded, not stored: `python scripts/fetch_tep.py` (checksums pinned in `scripts/tep_sha256.txt`). Study: `python scripts/run_tep.py` writes `results/tep.json`.
- Existing modules generalised without changing thermal behaviour (feature, flag and adapter checksums identical before and after): config validation per family, shared `trend_block`, per-signal stuck windows, `calibrate_quality`, feature subsets in model bundles, column subsets in the OOD detector.
- Quality gate: `max_step` calibration now also respects the largest deviation seen in healthy history (step-like analysers).
- 19 new tests (no network; the loader test skips without the data).

## 0.1.0 - first public release

Research prototype of a portable recommender for thermal production lines, evaluated on four synthetic plants.

- Plant-as-config design (`configs/_base.yaml` plus one YAML per plant), unit adapters, recipe-relative trend features.
- CatBoost state and 15/30/60 min horizon models; pooled base model with per-plant fine-tuning.
- Sensor quality gate, calibration, split-conformal sets, out-of-distribution and unknown-recipe handling.
- What-if recommendations over 13 standard actions with learned response gains, hard guardrails, interlocks, economics modes and Pareto flags.
- SHAP explanations, 48 h outlook (physical indicators; model hidden unless validated), SOP/incident retrieval, shift summaries.
- Versioned registry with gates, rollback and manual approval; hash-chained audit log.
- Evaluation: leave-one-plant-out transfer study, response-estimator study, policy tuning (Optuna NSGA-II), simulated shift-randomised pilot, power calculator.
- Streamlit app with Operator, Outlook, Transfer, Evidence, Audit and knowledge, and Onboard-a-plant tabs.

Known limitations are listed in the README (synthetic data only; 48 h model not validated; learned response gains not shown to beat nominal gains).
