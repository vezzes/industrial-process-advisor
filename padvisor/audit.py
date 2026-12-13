"""Tamper-evident audit log (JSON lines with a hash chain) and shift summaries.

Every recommendation is logged with the model version, config hash, a fingerprint of the input
window, the options considered, those blocked by guardrails, and what the operator decided and
why. Each record carries the hash of the previous one, so edits or deletions are detectable.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import uuid
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import ROOT, SIGNALS

DEFAULT_PATH = Path(os.environ.get("PADVISOR_AUDIT", ROOT / "logs" / "audit.jsonl"))
GENESIS = "0" * 64


def window_fingerprint(window: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(window[["timestamp", "recipe", *SIGNALS]].reset_index(drop=True), index=False).values.tobytes())
    return h.hexdigest()[:16]


class AuditLog:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ chain
    def _last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return GENESIS
        with self.path.open("rb") as f:
            last = f.read().splitlines()[-1]
        return json.loads(last)["hash"]

    @staticmethod
    def _digest(prev: str, rec: dict) -> str:
        body = json.dumps({k: rec[k] for k in ("id", "ts", "kind", "payload")}, sort_keys=True, default=str)
        return hashlib.sha256((prev + body).encode()).hexdigest()

    def append(self, kind: str, payload: dict, ts: str | None = None) -> dict:
        rec = {"id": uuid.uuid4().hex[:12], "ts": ts or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "kind": kind, "payload": payload}
        rec["prev"] = self._last_hash()
        rec["hash"] = self._digest(rec["prev"], rec)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def verify(self) -> dict:
        prev = GENESIS
        recs = self.read()
        for i, r in enumerate(recs):
            if r["prev"] != prev or r["hash"] != self._digest(prev, r):
                return {"ok": False, "n": len(recs), "first_bad": i}
            prev = r["hash"]
        return {"ok": True, "n": len(recs), "first_bad": None}

    # ------------------------------------------------------------------ typed events
    def log_advice(self, advice: dict, window: pd.DataFrame) -> str:
        last = window.iloc[-1]
        payload = {
            "advice_id": advice["advice_id"], "plant_id": advice["plant_id"],
            "model_version": advice["model_version"], "model_status": advice["model_status"],
            "config_hash": advice["config_hash"], "mode": advice["mode"],
            "window_fingerprint": window_fingerprint(window), "window_end": str(last["timestamp"]),
            "recipe": str(last["recipe"]), "status": advice["status"],
            "risk": advice.get("risk"), "top_class": advice.get("top_class"),
            "flags": advice.get("flags", {}),
            "recs": [{"id": r["id"], "risk_after": r["risk_after"], "benefit": r["benefit"]} for r in advice.get("recs", [])],
            "blocked": [{"id": o["id"], "reasons": o["blocked"]} for o in advice.get("options", []) if o.get("blocked")],
            "readings": {s: (None if pd.isna(last[s]) else float(last[s])) for s in SIGNALS},
            "latency_ms": advice.get("latency_ms"),
        }
        self.append("advice", payload, ts=str(last["timestamp"]))
        return advice["advice_id"]

    def log_decision(self, advice_id: str, plant_id: str, decision: str, action_id: str | None,
                     reason: str = "", note: str = "", operator: str = "operator", ts: str | None = None) -> dict:
        return self.append("decision", {"advice_id": advice_id, "plant_id": plant_id, "decision": decision,
                                        "action_id": action_id, "reason": reason, "note": note, "operator": operator}, ts=ts)

    def log_event(self, plant_id: str, event: str, detail: dict) -> dict:
        return self.append("event", {"plant_id": plant_id, "event": event, **detail})


def shift_summary(records: list[dict], plant_id: str, start: str | None = None, end: str | None = None) -> dict:
    """Counts and a plain-language summary of one shift (or any period) from the audit log."""
    def inside(ts: str) -> bool:
        return (start is None or ts >= start) and (end is None or ts <= end)

    adv = {r["payload"]["advice_id"]: r for r in records
           if r["kind"] == "advice" and r["payload"]["plant_id"] == plant_id and inside(r["ts"])}
    dec = [r for r in records if r["kind"] == "decision" and r["payload"]["plant_id"] == plant_id
           and r["payload"]["advice_id"] in adv]
    alerts = [a for a in adv.values() if a["payload"]["status"] in ("warn", "alert")]
    decided = {d["payload"]["advice_id"] for d in dec}
    applied = [d for d in dec if d["payload"]["decision"] == "applied"]
    rejected = [d for d in dec if d["payload"]["decision"] == "rejected"]
    benefit = 0.0
    for d in applied:
        rec = next((x for x in adv[d["payload"]["advice_id"]]["payload"]["recs"] if x["id"] == d["payload"]["action_id"]), None)
        benefit += rec["benefit"] if rec else 0.0
    classes = Counter(a["payload"]["top_class"] for a in alerts if a["payload"].get("top_class"))
    reasons = Counter(d["payload"]["reason"] or "no reason given" for d in rejected)
    blocked = Counter(b["id"] for a in adv.values() for b in a["payload"]["blocked"])
    stat = Counter(a["payload"]["status"] for a in adv.values())
    open_items = [a for aid, a in adv.items() if a["payload"]["status"] in ("alert", "sensor_fault", "novel") and aid not in decided]
    lines = [f"{len(adv)} advisories for {plant_id}: {stat.get('alert', 0)} alerts, {stat.get('warn', 0)} watch, "
             f"{stat.get('sensor_fault', 0)} sensor-fault stops, {stat.get('novel', 0)} unfamiliar situations."]
    if applied or rejected:
        lines.append(f"Operators applied {len(applied)} and declined {len(rejected)} recommendations; "
                     f"modelled benefit of applied actions about {benefit:,.0f}.")
    if classes:
        lines.append("Main deviation types: " + ", ".join(f"{c} ({n})" for c, n in classes.most_common(3)) + ".")
    if reasons:
        lines.append("Reasons for declining: " + ", ".join(f"{r} ({n})" for r, n in reasons.most_common(3)) + ".")
    if blocked:
        lines.append("Options blocked by guardrails: " + ", ".join(f"{a} ({n})" for a, n in blocked.most_common(3)) + ".")
    if open_items:
        lines.append(f"{len(open_items)} alert-level advisories have no recorded decision.")
    return {"n_advice": len(adv), "alerts": len(alerts), "applied": len(applied), "rejected": len(rejected),
            "modelled_benefit": benefit, "open_items": len(open_items), "text": " ".join(lines)}
