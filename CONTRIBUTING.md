# Contributing

Thanks for looking at this project. It is a research prototype on synthetic data, so the most valuable contributions are
the ones that make its claims harder to fake or easier to check.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # or requirements-lock.txt + pytest + ruff for the exact tested versions
pytest                                      # about half a minute; tests simulate their own data
ruff check .
```

The full evaluation (`python scripts/build_all.py`) takes about 20 minutes on 2 cores and writes `artifacts/`, `results/`
and `data/`. These are not committed; a release asset carries a prebuilt copy.

## Ground rules

- **Plants are config, not code.** A new plant should need a YAML file in `configs/` and nothing else. If you find yourself
  adding `if plant == ...` to the library, the family config is missing something: extend `configs/_base.yaml` instead.
- **Features stay relative to the recipe.** Anything new that is expressed in absolute units will break transfer
  (the leave-one-plant-out study shows by how much).
- **Report what did not work.** The README's tables include negative results (48 h forecast, response gains vs nominal,
  OOD sensitivity). Keep it that way; do not tune only until a number looks good.
- **Synthetic is not real.** Numbers from the simulator must keep the "synthetic" label wherever they appear. Do not add
  savings or accuracy claims for real plants unless they come from a real pilot.
- **Safety limits live above the model.** `padvisor/safety.py` must not be bypassable by model output.
- Add or update a test with every behavioural change. Tests must not depend on generated files (`artifacts/`, `data/`).

## Pull requests

Keep them small and describe the measurable effect (before/after on the study you touched). CI runs lint and tests.
