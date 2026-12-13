#!/usr/bin/env python
"""Onboard a new plant from its config and a raw CSV.

    python scripts/onboard_plant.py --config configs/new_plant.yaml --data history.csv

The CSV is in the plant's native format (column names and units as described in the config) and
contains an outcome column (inspection or lab result per timestamp; name set by `label_column`).
An operator action log (`action`, `intended_action`, `rct_arm`) is optional and sharpens the
estimate of what each action does.

The last 25% of the data is held out for shadow-mode metrics. Because the physics of a real plant
is unknown, whether advice fixes deviations cannot be measured offline: that gate stays
"not measured" and the version stays shadow-only until a pilot supports a manual approval
(see padvisor.registry.approve).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from padvisor.adapters import load_raw_csv  # noqa: E402
from padvisor.config import load_plant, validate_config  # noqa: E402
from padvisor.models import ModelBundle  # noqa: E402
from padvisor.onboard import onboard_plant  # noqa: E402
from padvisor.registry import ARTIFACTS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="plant YAML (path or id in configs/)")
    ap.add_argument("--data", required=True, help="raw CSV in the plant's native format")
    ap.add_argument("--root", default=str(ARTIFACTS), help="artifacts directory")
    ap.add_argument("--base", default=str(ARTIFACTS / "_shared" / "base_ABC"), help="pooled base model directory (optional)")
    ap.add_argument("--test-fraction", type=float, default=0.25)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    cfg = load_plant(a.config)
    errors, warns = validate_config(cfg)
    for w in warns:
        print(f"warning: {w}")
    if errors:
        print("Config is invalid:")
        for e in errors:
            print(f"  - {e}")
        return 2

    df, rep = load_raw_csv(a.data, cfg)
    print(f"Imported {rep['rows_in']} rows -> {rep['rows_out']} on a regular grid "
          f"({rep['duplicates_dropped']} duplicates dropped, {rep['gap_rows_filled']} gap rows).")
    if rep["unknown_recipes"]:
        print(f"warning: recipes in the data but not in the config: {rep['unknown_recipes']}")
    if "label" not in df.columns or df["label"].notna().sum() == 0:
        print(f"The data has no outcome column '{cfg.get('label_column', 'outcome')}'. Outcomes (inspection or lab results) are required for training.")
        return 2

    cut = int(len(df) * (1 - a.test_fraction))
    train, test = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
    base_dir = Path(a.base)
    base = ModelBundle.load(base_dir) if (base_dir / "bundle.json").exists() else None
    pj = ROOT / "results" / "base_params.json"
    params = {k: v for k, v in json.loads(pj.read_text())["params"].items() if not k.startswith("_")} if pj.exists() else None
    print(f"Training on {len(train)} rows, holding out {len(test)}. Base model: {'yes' if base else 'none, training from scratch'}")

    r = onboard_plant(cfg, train, base=base, params=params, test_df=test, root=Path(a.root),
                      base_name=base_dir.name if base else "none", notes=a.notes or "onboarded from CSV", n_eval=a.n_eval)
    print(f"\nVersion {r['version']} saved: status = {r['status'].upper()}")
    for name, g in r["gates"].items():
        if name == "_all_passed":
            continue
        val = "not measured" if g["value"] is None else f"{g['value']:.3f}"
        print(f"  {name:20s} {val:>13s}  needs {'>=' if g['rule'] == 'min' else '<='} {g['threshold']}   {'PASS' if g['passed'] else 'open'}")
    print("Response gains:", {s: (round(g['gain'], 2), g['source']) for s, g in r["gains"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
