import subprocess
import sys
from pathlib import Path

import yaml

from padvisor.adapters import to_raw_frame
from padvisor.config import load_plant, production_view
from padvisor.simulator import simulate

ROOT = Path(__file__).resolve().parent.parent


def _native_csv(tmp_path, days: int = 14) -> Path:
    """A raw export in the plant's native names and units, like a real plant would hand over (no generated files needed)."""
    full = load_plant("pastry_d")
    path = tmp_path / "history.csv"
    to_raw_frame(simulate(full, days, seed=31), full).to_csv(path, index=False)
    return path


def test_cli_onboards_a_plant_from_native_csv_without_simulator_truth(tmp_path):
    """The path a real plant would take: YAML + native CSV; no ground-truth physics available."""
    cfg = production_view(load_plant("pastry_d"))
    own = {k: cfg[k] for k in ("plant_id", "name", "columns", "recipes", "tolerances", "limits", "vibration", "safety", "economics")}
    own["plant_id"] = "new_plant"
    (tmp_path / "new.yaml").write_text(yaml.safe_dump(own))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "onboard_plant.py"), "--config", str(tmp_path / "new.yaml"),
                          "--data", str(_native_csv(tmp_path)), "--root", str(tmp_path / "art"),
                          "--base", str(tmp_path / "nonexistent")], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-1500:]
    assert "SHADOW_ONLY" in out.stdout                      # real plants cannot pass the offline resolution gate
    assert "not measured" in out.stdout
    assert (tmp_path / "art" / "new_plant" / "v1" / "metadata.json").exists()


def test_cli_rejects_invalid_config(tmp_path):
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump({"plant_id": "bad", "columns": {}, "recipes": {}, "tolerances": {}, "limits": {}, "vibration": {}}))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "onboard_plant.py"), "--config", str(tmp_path / "bad.yaml"),
                          "--data", str(_native_csv(tmp_path, days=2))], capture_output=True, text=True)
    assert out.returncode == 2 and "invalid" in out.stdout.lower()
