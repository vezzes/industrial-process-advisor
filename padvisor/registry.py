"""Versioned model artifacts: what was trained on what, with which config, and whether it passed its gates.

artifacts/<plant>/<version>/   bundle/, calibrators, conformal, ood, response gains, policy, metadata
artifacts/<plant>/LATEST       the version the advisor loads (rollback = point it at an older one)
artifacts/_shared/<name>/      pooled base models and the 48 h outlook model
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from .config import ROOT
from .models import ModelBundle

ARTIFACTS = ROOT / "artifacts"


def data_snapshot_hash(df: pd.DataFrame) -> str:
    """Fingerprint of the exact rows used for training (values and timestamps)."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values.tobytes())
    return h.hexdigest()[:16]


@dataclass
class PlantArtifacts:
    plant_id: str
    version: str
    path: Path
    bundle: ModelBundle
    calibrators: dict
    conformal: object
    ood: object
    gains: dict
    policy: dict
    metadata: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return self.metadata.get("status", "shadow_only")


def evaluate_gates(metrics: dict, gates_cfg: dict) -> dict:
    """Compare measured shadow-mode metrics with the plant's acceptance gates."""
    spec = {
        "auc_deviation": ("min", metrics.get("auc_deviation")),
        "ece": ("max", metrics.get("ece")),
        "conformal_coverage": ("min", metrics.get("conformal_coverage")),
        "fault_recall": ("min", metrics.get("fault_recall")),
        "resolution_gain": ("min", metrics.get("resolution_gain")),
    }
    out = {}
    for name, (kind, value) in spec.items():
        thr = gates_cfg[name]
        passed = value is not None and (value >= thr if kind == "min" else value <= thr)
        out[name] = {"value": value, "threshold": thr, "rule": kind, "passed": bool(passed), "measured": value is not None}
    out["_all_passed"] = all(v["passed"] for v in out.values())
    return out


def next_version(plant_id: str, root: Path = ARTIFACTS) -> str:
    d = root / plant_id
    n = len([p for p in d.glob("v*") if p.is_dir()]) if d.exists() else 0
    return f"v{n + 1}"


def save_plant_version(plant_id: str, version: str, *, bundle: ModelBundle, calibrators: dict, conformal, ood,
                       gains: dict, policy: dict, metadata: dict, make_latest: bool = True,
                       root: Path = ARTIFACTS) -> Path:
    d = root / plant_id / version
    d.mkdir(parents=True, exist_ok=True)
    bundle.save(d / "bundle")
    joblib.dump(calibrators, d / "calibrators.joblib")
    joblib.dump(conformal, d / "conformal.joblib")
    joblib.dump(ood, d / "ood.joblib")
    (d / "response.json").write_text(json.dumps(gains, indent=2, default=float))
    (d / "policy.json").write_text(json.dumps(policy, indent=2))
    meta = {"plant_id": plant_id, "version": version,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **metadata}
    (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    if make_latest:
        set_latest(plant_id, version, root)
    return d


def load_plant_version(plant_id: str, version: str | None = None, root: Path = ARTIFACTS) -> PlantArtifacts:
    version = version or get_latest(plant_id, root)
    if version is None:
        raise FileNotFoundError(f"no artifacts for plant '{plant_id}'; run scripts/build_all.py first")
    d = root / plant_id / version
    return PlantArtifacts(
        plant_id=plant_id, version=version, path=d,
        bundle=ModelBundle.load(d / "bundle"),
        calibrators=joblib.load(d / "calibrators.joblib"),
        conformal=joblib.load(d / "conformal.joblib"),
        ood=joblib.load(d / "ood.joblib"),
        gains=json.loads((d / "response.json").read_text()),
        policy=json.loads((d / "policy.json").read_text()),
        metadata=json.loads((d / "metadata.json").read_text()),
    )


def list_versions(plant_id: str, root: Path = ARTIFACTS) -> list[dict]:
    d = root / plant_id
    if not d.exists():
        return []
    metas = [json.loads((p / "metadata.json").read_text()) for p in sorted(d.glob("v*")) if (p / "metadata.json").exists()]
    latest = get_latest(plant_id, root)
    for m in metas:
        m["is_latest"] = m["version"] == latest
    return metas


def get_latest(plant_id: str, root: Path = ARTIFACTS) -> str | None:
    f = root / plant_id / "LATEST"
    return f.read_text().strip() if f.exists() else None


def set_latest(plant_id: str, version: str, root: Path = ARTIFACTS) -> None:
    if not (root / plant_id / version).exists():
        raise FileNotFoundError(f"{plant_id}/{version} does not exist")
    (root / plant_id / "LATEST").write_text(version)


def rollback(plant_id: str, root: Path = ARTIFACTS) -> str:
    """Point LATEST at the version before the current one."""
    versions = [m["version"] for m in list_versions(plant_id, root)]
    cur = get_latest(plant_id, root)
    if cur not in versions or versions.index(cur) == 0:
        raise ValueError("no earlier version to roll back to")
    prev = versions[versions.index(cur) - 1]
    set_latest(plant_id, prev, root)
    return prev


def approve(plant_id: str, version: str, by: str, note: str, root: Path = ARTIFACTS) -> dict:
    """Manual sign-off, e.g. after a randomised pilot proved what the shadow metrics could not measure."""
    f = root / plant_id / version / "metadata.json"
    meta = json.loads(f.read_text())
    meta.update(status="approved", approved_by=by, approval_note=note,
                approved_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    f.write_text(json.dumps(meta, indent=2, default=float))
    return meta
