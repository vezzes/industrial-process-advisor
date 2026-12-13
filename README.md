# Industrial Process Advisor

Config-driven decision support for industrial processes: fault detection and diagnosis, calibrated risk, and guarded action
recommendations. Two process families are implemented: **thermal production lines** (full pipeline, synthetic plants) and a
**chemical process** (detection and diagnosis on the public Tennessee Eastman benchmark, see below). Research prototype.

## Thermal lines: the operator advisor

A decision-support system for operators of continuous baking/drying lines. Every 5 minutes it looks at the last
hour of sensor readings and answers three questions:

1. **Is the process drifting towards a deviation** (overheat, undercooked, moisture, mechanical), now and in 15 / 30 / 60 minutes?
2. **What should the operator do about it?** A ranked list of standard actions with the expected effect, the cost and the reason.
3. **Should the operator trust this advice at all?** It says so when a sensor is broken, the recipe is unknown, or the situation is unlike anything it has seen.

> **Read this first.** All data in this repository is **synthetic**. The simulator generates four fictional plants with
> known physics, so that transfer between plants and the quality of recommendations can be *measured*. Nothing here
> shows how the system performs on a real line. The simulated pilot demonstrates the evaluation protocol; its numbers
> are not a forecast of real savings. See [Limitations](#limitations).

![Operator view](docs/operator.png)

*The operator tab on a replayed moment of the synthetic Bakery A plant: risk now and in 15/30/60 minutes, ranked actions with expected effect, outcome probabilities, and Applied / Declined buttons that write to the audit log.*

## Quick start

```bash
git clone https://github.com/vezzes/industrial-process-advisor.git && cd industrial-process-advisor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact tested versions (Python 3.13); requirements.txt gives lower bounds
pip install pytest ruff                    # only for development

pytest                                     # about half a minute; tests simulate their own data
python scripts/build_all.py                # simulate, train, evaluate: about 20 minutes on 2 cores
streamlit run app.py                       # operator UI + evidence + audit + onboarding
```

The app needs the outputs of `build_all.py` (`artifacts/`, `results/`, `data/`). They are not stored in git. To skip the
build, download `industrial-process-advisor-prebuilt.zip` from the latest GitHub release and unzip it into the repository root
(read the pickle warning in [SECURITY.md](SECURITY.md) first).

`build_all.py --stages transfer,pilot --force` reruns selected stages. Stages: `data, forecast, base, onboard, transfer,
response, ood, policy, pilot, summary`.

## How it is made portable

The design rule: **a plant is a YAML file, never code.**

| Layer | What changes between plants | Where |
|---|---|---|
| Family config | nothing: signals, outcome classes, action catalog, gate definitions | `configs/_base.yaml` |
| Plant config | column names and units, recipes (setpoints), tolerances, hard limits, vibration baseline/alarm/stop, economics, interlocks, action overrides | `configs/<plant>.yaml` |
| Adapter | native units (degF, ft/min, psi, kPa, in/s, ...) are converted to canonical units; data is put on a 5-minute grid | `padvisor/adapters.py` |
| Features | everything is expressed **relative to the recipe setpoint and the tolerance** (and as short-term trends), not as absolute temperatures | `padvisor/features.py` |
| Models | one pooled base model (trained on several plants) plus a per-plant fine-tune | `padvisor/models.py`, `padvisor/transfer.py` |

Relative features are what makes transfer work. In the leave-one-plant-out study the same model with absolute
features collapses (table below).

## What is inside

| Capability | Module | Notes |
|---|---|---|
| State model + 15/30/60 min horizon models | `models.py` | CatBoost; fine-tuning continues from the pooled base model |
| Sensor quality gate | `quality.py` | missing / out of range / stuck / spike. Faulty critical sensor: advice is withheld. Faulty non-critical sensor: imputed |
| Calibration, uncertainty | `uncertainty.py` | Platt/isotonic risk calibration, split-conformal prediction sets, Mahalanobis out-of-distribution detector, unknown-recipe rule |
| What-if over 13 standard actions | `advisor.py`, `response.py` | features are recomputed for each action using that plant's *learned response gain* |
| Response learning | `response.py` | naive, state-adjusted (g-computation) and randomised hold-block estimators, combined with precision-weighted shrinkage towards a prior / the pooled gain |
| Hard guardrails | `safety.py` | absolute limits, maximum deviation from recipe, interlocks (e.g. vibration at the stop limit allows only "inspect drive"). The model cannot override them |
| Economics | `economics.py` | quality, throughput, energy and effort costs; four modes (balanced, quality-first, throughput-first, eco); Pareto flags |
| Explanations | `advisor.py` | SHAP contributions in recipe-relative units |
| 48 h outlook | `forecast48.py` | physical indicators (drive-wear trend, humidity spell) plus an XGBoost defect-share model with a conformal interval, **shown only if it passes its validation gate** |
| Versioned registry | `registry.py` | `artifacts/<plant>/vN`, `LATEST` pointer, rollback, manual approval, acceptance gates |
| Audit | `audit.py` | hash-chained log of advice and operator decisions (applied / declined + reason); tampering is detected |
| Knowledge | `knowledge.py`, `knowledge/*.md` | TF-IDF retrieval over SOPs and past incidents; shift summaries; optional local LLM hook via `LOCAL_LLM_URL` (falls back to plain text) |
| Evaluation | `evaluation.py`, `transfer.py`, `impact.py` | shadow metrics, leave-one-plant-out study, simulated pilot randomised by shift, power calculator |
| Policy tuning | `tuning.py` | Optuna NSGA-II over (alert threshold, minimum gain): share of deviations fixed vs false-alert rate |

## Onboarding a new plant

1. Copy a plant file in `configs/`, change column names, units, recipes, tolerances, limits and economics. The validator in the
   **Onboard a plant** tab (or `scripts/onboard_plant.py`) reports mistakes in plain language.
2. Export 2-4 weeks of history as CSV, in native units. Optionally include an `outcome` column with the quality label.
3. Run

   ```bash
   python scripts/onboard_plant.py --config configs/my_plant.yaml --data my_history.csv --notes "first onboarding"
   ```

   It imports the data, fine-tunes from the pooled base model (if present), calibrates, fits the uncertainty layer, evaluates on
   a held-out tail and writes `artifacts/my_plant/v1`.
4. A real plant ends in `shadow_only`. The offline gate on *"does the advice actually fix deviations"* **cannot be measured
   from logs** (it needs the counterfactual), so it is reported as "not measured". The advisor runs in shadow mode, and a person
   signs the version off with `registry.approve(...)` after a randomised pilot.

## Results (synthetic data)

### Transfer between plants (leave-one-plant-out, AUC for "any deviation")

Base model trained on three plants, evaluated on the fourth with no data from it.

| Target plant | In-plant | Zero-shot, relative features | Zero-shot, absolute features |
|---|---|---|---|
| bakery_a | 0.986 | 0.988 | 0.638 |
| bakery_b | 0.977 | 0.965 | 0.707 |
| biscuit_c | 0.985 | 0.981 | 0.450 |
| pastry_d | 0.970 | 0.976 | 0.616 |
| **mean** | **0.979** | **0.978** | **0.603** |

A week of target-plant data is enough to bring AUC within 0.005 of the in-plant model for all four plants. Calibration
(ECE) is a little worse zero-shot (0.007-0.037). Plants in this simulator share the same physics family, which is the
reason this works so well; a genuinely different line may not.

### Shadow metrics per plant (held-out 8 days)

| Plant (version) | AUC | ECE | Conformal coverage (target 0.90) | Fault recall | Top-1 advice resolves deviation | Do nothing | False-alert rate | No standard action |
|---|---|---|---|---|---|---|---|---|
| bakery_a v1 | 0.987 | 0.008 | 0.920 | 0.91 | 0.47 | 0.13 | 5.3% | 36% |
| bakery_b v1 | 0.977 | 0.018 | 0.857 | 0.89 | 0.54 | 0.17 | 8.0% | 29% |
| biscuit_c v1 | 0.985 | 0.008 | 0.885 | 0.91 | 0.55 | 0.16 | 6.7% | 37% |
| pastry_d v1 (14 days) | 0.976 | 0.010 | 0.892 | 0.92 | 0.63 | 0.22 | 9.3% | 24% |
| pastry_d v2 (28 days) | 0.977 | 0.016 | 0.895 | 0.92 | 0.63 | 0.22 | 9.3% | 25% |

"Resolves" means: apply the top advice under the *true* simulator physics and the deviation disappears. This can only be
computed in a simulator.

### Learned response gains

Estimating how much of a commanded change is actually realised after 30 minutes (RMSE against simulator truth, 4 plants x 3 seeds):
flat prior 0.202, naive from logs 0.238, state-adjusted 0.348, raw randomised 0.509, **final shrunk estimate 0.169**.
Raw estimators are poor at these sample sizes (median 40 randomised events per signal); the shrinkage is what makes the
learned gain usable. In the advice-quality test the learned gains did **not** measurably beat a nominal gain of 1.0
(top-1 resolution 0.63 vs 0.62 for pastry_d), so the response model is not yet proven to add value.

### Alert policy (Optuna NSGA-II)

Share of deviations fixed by the advice / false-alert rate on a held-out split of simulated cases.

| Plant | Default policy | Best tuned point | Adopted? |
|---|---|---|---|
| bakery_a | 60.7% / 2.0% | 62.7% / 8.0% | yes |
| bakery_b | 55.2% / 4.0% | 40.0% / 1.3% | no, default stays |
| biscuit_c | 36.2% / 4.7% | 40.3% / 10.0% | yes |
| pastry_d | 64.1% / 9.3% | 64.8% / 10.0% | no, default stays |

Tuning on about 300 cases per plant is noisy. Tuned thresholds are adopted only when they gain at least 1.5 pp on the
held-out split; that split also informed the decision, so these numbers are optimistic, and for biscuit_c the false-alert
rate ended above the 8% cap used during tuning.

### Simulated pilot randomised by shift (28 days, advisor ON vs OFF per shift)

Off-spec share of product, 80% adherence to the advice, bootstrap 95% CI for the difference, permutation test.

| Plant | OFF | ON | Relative reduction | 95% CI of the difference | p |
|---|---|---|---|---|---|
| bakery_a | 16.3% | 8.3% | 49% | [0.8, 15.4] pp | 0.032 |
| bakery_b | 14.4% | 11.3% | 21% | [-4.1, 10.3] pp | 0.42 |
| biscuit_c | 9.5% | 8.9% | 7% | [-3.6, 5.2] pp | 0.77 |
| pastry_d | 14.1% | 10.6% | 25% | [-3.1, 10.9] pp | 0.31 |

Only one of four plants reaches significance in 28 days. All point estimates favour the advisor, but the shift-to-shift
variation is large and four weeks is too short to be conclusive. Use the power calculator in the **Evidence** tab: it tells
you how many shifts a real pilot needs for a given effect size and variance.

### Out-of-distribution detector

On a never-seen regime (3x noise plus drifting zone imbalance) AUC is 0.93-0.96, but at the 99.9% threshold it flags only
0.2-2.5% of novel rows, against 0-0.3% of normal rows. It separates the regimes but is **not sensitive enough** at this
threshold to rely on as the only novelty guard; the unknown-recipe rule and the sensor gate carry most of the weight.

### 48 h outlook

The defect-share model did **not** beat a constant baseline on any plant (MAE 10-37% worse than a constant baseline on all four plants), so
`validated=False` everywhere and the model forecast is hidden in the UI. The physical indicators (drive-wear trend, humidity
spell) are shown because they follow directly from the data and make no forecasting claim.

## Second family: chemical process (Tennessee Eastman benchmark)

The thermal results above are on synthetic plants from one simulator, so they cannot say whether the framework is
specific to ovens. To test that, the **detection and diagnosis** part was run on a public benchmark from another industry:
the Tennessee Eastman Process (TEP), a simulated chemical plant with 52 variables, 21 fault types and 3-minute sampling.
Action recommendations, economics, response gains and the 48 h outlook are **not** part of this test (TEP has no actions or
outcomes to learn them from).

```bash
python scripts/fetch_tep.py      # downloads 44 data files (26 MB), verifies pinned SHA-256 checksums
python scripts/run_tep.py        # about 15 minutes on 2 CPU cores; writes results/tep.json and registers tep/v1
```

Data: Braatz group files (copy on GitHub, `camaramm/tennessee-eastman-profBraatz`, university license that allows redistribution with notice;
the files are downloaded, not stored here). Please cite Downs & Vogel (1993), *A plant-wide industrial process control problem*,
Computers & Chemical Engineering 17(3); and Chiang, Russell & Braatz (2001), *Fault Detection and Diagnosis in Industrial Systems*, Springer.

### What was reused

Measured against the 0.1.0 source: of the library modules on the TEP code path, `registry` and `audit` run unchanged;
`adapters`, `config`, `features`, `models`, `quality` and `uncertainty` needed parametrisation (194 changed diff lines in 858,
thermal outputs verified identical by checksums before and after); 786 lines are new (`diagnosis`, `process_features`, `spc`,
`tep`, `tep_study`). Twelve modules do not apply to TEP (`advisor`, `economics`, `evaluation`, `forecast48`, `impact`,
`knowledge`, `onboard`, `response`, `safety`, `simulator`, `transfer`, `tuning`). So the plant-as-config idea, adapters, quality gate,
calibration/conformal/OOD layer, registry with gates and the audit log carry over; the thermal feature recipe, the advice engine and the
pooled/fine-tuned transfer machinery do not.

### Protocol (fixed before the test files were scored)

Everything is learned from the training files only; CatBoost with the framework defaults (no tuning); the alarm threshold is the
99% quantile of the raw risk `1 - P(ok)` on **out-of-fold** normal training rows (5 contiguous blocks, 10-row purge gap); an alarm is
3 consecutive samples above it. Test files are used once. "Normal" test rows are `d00_te` plus the first 160 rows of each faulty test
run; faults start at sample 160. Faults 3, 9 and 15 are reported separately because the literature considers them unobservable from these
measurements (chosen from the literature, not from these results). The baseline is a standard PCA monitor (T2 and Q, 90% variance).

### Results (one run per fault; differences of a few points are noise)

Detection, mean over the 21 faults of the share of post-onset samples flagged:

| Detector | False-alarm rate on normal test rows | Mean detection rate | Median delay (samples) |
|---|---|---|---|
| Framework (classifier risk, held-out threshold) | 0.4% | 0.650 | 24 |
| PCA, analytic limits | 15.4% | 0.772 | 4 |
| PCA, threshold from held-out normal training data (same protocol) | 0.5% | 0.632 | 23 |
| PCA, threshold set on the test normal rows to 1% (oracle, best case for PCA) | 1.0% | 0.645 | 25 |

* **At a comparable false-alarm rate the framework is not better than PCA at detection** (0.650 vs 0.632 / 0.645, within noise). The PCA
  with analytic limits looks better only because it raises a false alarm on 15% of normal samples. Threshold-free ranking (mean AUC of
  fault vs normal rows) favours the framework, 0.920 vs 0.881, which is what supervised fault labels should buy.
* They fail differently: the framework is far better on fault 19 (0.87 vs 0.07-0.09) and somewhat on 5 and 16; PCA is better on faults 4, 7, 17 and 21.
* Faults 3, 9 and 15 are not detected by either method (framework 0.03, 0.01, 0.05). Without them the mean rates are 0.754 (framework) vs 0.735 / 0.749 (PCA).
* The framework alarms later than PCA on abrupt faults (fault 6: 20 samples vs 2). The cause is visible in the scores: the model never gives a
  normal sample a high P(ok), so the useful alarm threshold sits at 0.981 in a compressed range and the risk flickers around it.

Diagnosis (22 classes, rows at least 10 samples after onset):

* Accuracy on fault rows 0.751 (top-3 0.876), macro-F1 over faults 0.731; **0.836 without faults 3, 9, 15**, whose recall is 0.19-0.28.
  Fault 13 (slow drift) is also weak (0.18), fault 10 is 0.58.
* **Only 7% of normal rows get "ok" as the top class.** 86% are labelled 3, 9 or 15: the training rows of those unobservable faults look like normal operation,
  so they take the probability mass of "ok". The score `1 - P(ok)` is therefore a mediocre deviation score here. Merging classes that cannot be told apart
  in training would be the obvious remedy; it was not tried.
* Calibration fails its gate: ECE 0.127 raw and 0.140 after isotonic calibration (gate 0.05). Part of this is probably prior shift (normal rows are 5% of
  training rows and 20% of test rows); that explanation was not tested.
* Conformal sets are over-conservative: coverage 0.954 at a 0.90 target, mean set size 3.4, singleton share 34%.
* Ablation: 208 features (level plus 3 / 6-sample change and 6-sample spread) vs 52 level-only features: accuracy 0.746 vs 0.674, detection AUC 0.920 vs 0.902.
  (The thermal "relative vs absolute" ablation is meaningless for trees on a single plant and was not repeated.)

Unknown faults (leave-fault-groups-out, 3 folds, 7 faults unseen in each):

* The learned model's own uncertainty (`1 - max class probability`) separates unseen from seen faults with AUC 0.80. The framework's Mahalanobis
  OOD detector, which was designed for the thermal family, gets 0.62 (a class-conditional variant: 0.66), close to chance; in one fold its
  flag was inverted (9.4% of seen rows flagged vs 0.3% of unseen). The OOD layer does not transfer well.
* 20% of unseen-fault rows are called "normal" by the top class.

Quality gate on TEP:

* False flags on normal test rows: 0.3% (5-sigma step limit) and 0.7% (limits calibrated on normal data). Sampled analysers repeat values by design,
  so the stuck-window had to be calibrated per signal; the step limit was revised after seeing false flags on normal test rows (see below).
* The gate reacts to real events but names them all sensor faults: fault 21 (a valve fixed in position) is flagged on `xmv_04` as stuck, fault 14 (sticking cooling water valve) as spikes, and faults 6 and 18
  as stuck on 25+ signals because the plant shuts down and the files continue with frozen values.

**Plant trips.** Faults 6 and 18 shut the simulated plant down (after 118 and 229 samples); 85% and 71% of their faulty rows are frozen constants.
That was noticed after the main run. The same trained model evaluated on pre-trip rows only (`results/tep.json`, key `pre_trip`) gives mean detection 0.631 (framework) vs 0.620 / 0.633 (PCA),
diagnosis accuracy 0.731: the conclusions do not change. Both versions are reported; the as-run numbers above are the primary ones.

### Deviations from the protocol, and what the answer is

* Added after a smoke run on the test files with tiny models (before the full run): the held-out-threshold and oracle PCA baselines, because the analytic-limit PCA had a 15% false-alarm rate. This makes the baseline fairer, not the framework look better.
* The quality gate's step-limit rule was revised after seeing false flags on normal test rows, so the gate's false-flag numbers are not fully out of sample.
* The pre-trip evaluation was added after the main run (above).
* No hyper-parameters, features or thresholds of the framework were changed after seeing test results.

**Is the framework universal for chemistry? Partly.** The infrastructure (configuration, adapters, quality gate, calibration, registry, audit) transferred with
small changes, and the system reaches the level of a standard statistical monitor on detection and 75-84% diagnosis accuracy on a 21-fault benchmark.
It does not beat the standard monitor at a matched false-alarm rate, its probability calibration and OOD detector are weaker than on synthetic thermal data,
and this is one run per fault of one simulated plant. The honest claim is "reusable scaffolding for detection and diagnosis in a second domain", not
"universal". The registry marks `tep/v1` as `shadow_only` because the fault-recall and resolution gates were not measured and the calibration gate failed.

## Limitations

- **Synthetic data only.** Real data will have unlogged interventions, drift, mislabelled outcomes and different physics.
  Expect lower numbers everywhere; the benchmark exists to compare design choices, not to promise performance.
- **No claim about real savings.** Do not quote the simulated pilot as an expected business result.
- **Confounding.** Operators act when the process looks bad, so naive response estimates from logs are biased. Randomised hold
  blocks (or an equivalent natural experiment) are needed on a real line; the system tolerates their absence by falling back to
  the prior, which is safe but not optimal.
- **24-37% of deviation cases end in "no standard action recommended, call the technologist".** That is by design (guardrails
  and the minimum-gain rule), but it limits usefulness.
- **False-alert rates are 5-9%** at the default policy. Whether operators tolerate that is an empirical question.
- **Transfer is shown within one process family.** Lines with a different physical layout need a new family config. A second family (chemical, detection and diagnosis only) was run on a public benchmark; see the section above for what carried over and what did not.
- **Not a safety system.** Hard limits and interlocks in the advisor do not replace the plant's own safety instrumentation.

## Reproducibility

`build_all.py` is seeded. Before the 0.1.0 release a from-scratch run on a clean checkout was compared with the numbers in this
README, and every reported figure (onboarding metrics, transfer study, response study, policy, pilot, OOD, 48 h forecast)
matched exactly. Expect the same on the same library versions; across CPU types or other versions the last digits may move,
because gradient boosting is not bit-exact everywhere.

## Contributing, security, license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Released under the [MIT License](LICENSE).

## Repository map

```
.github/      CI (lint + tests)
docs/         screenshot
configs/      _base.yaml (family) and one file per plant; chemical/ holds the process family and the TEP config
padvisor/     the library (see table above)
knowledge/    example SOPs, markdown, one topic per file
scripts/      build_all.py (full pipeline), onboard_plant.py (CLI for a new plant), fetch_tep.py and run_tep.py (TEP benchmark)
data/         replay CSVs (native units, with outcome), an onboarding example (created by build_all.py) and data/tep (downloaded by fetch_tep.py); not in git
artifacts/    versioned models (created by build_all.py, not in git)
results/      evaluation JSON read by the UI (created by build_all.py, not in git)
tests/        pytest suite
app.py        Streamlit UI
```
