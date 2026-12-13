import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from padvisor import registry
from padvisor.advisor import Advisor
from padvisor.audit import AuditLog, shift_summary
from padvisor.knowledge import KnowledgeBase, build_query, local_llm_polish, polished_summary


@pytest.fixture(scope="module")
def adv(small_root, cfg):
    return Advisor("bakery_a", "v1", root=small_root, kb=KnowledgeBase(), cfg=cfg)


def _clean_rows(test_frame):
    """Rows whose last 12 steps contain no injected sensor fault (so the advice path, not the fault path, is exercised)."""
    fc = [c for c in test_frame.columns if c.startswith("fault_")]
    bad = (test_frame[fc].to_numpy() > 0).any(axis=1).astype(int)
    recent_bad = pd.Series(bad).rolling(12, min_periods=12).sum().to_numpy()
    return recent_bad == 0


def _window(test_frame, label_kind="dev", pick=5):
    lab = test_frame["label"].to_numpy()
    want = (lab != "ok") if label_kind == "dev" else (lab == "ok")
    idx = np.flatnonzero(want & _clean_rows(test_frame) & (np.arange(len(test_frame)) > 40))
    return test_frame.iloc[idx[pick] - 11:idx[pick] + 1].copy().reset_index(drop=True)


def test_version_is_gated_and_documented(small_root):
    meta = registry.load_plant_version("bakery_a", "v1", small_root).metadata
    assert meta["status"] in ("approved", "shadow_only") and meta["trained_on"]["snapshot"] and meta["config_hash"]
    assert set(meta["gates"]) >= {"auc_deviation", "ece", "conformal_coverage", "fault_recall", "resolution_gain"}


def test_advice_has_all_parts_and_is_json_safe(adv, test_frame):
    a = adv.advise(_window(test_frame), mode="balanced")
    assert a["status"] in ("ok", "warn", "alert", "novel")
    assert abs(sum(a["probs"].values()) - 1) < 1e-6 and set(a["horizon_risk"]) == {15, 30, 60}
    assert any(o["id"] == "none" for o in a["options"]) and a["latency_ms"] < 15000
    json.dumps(a, default=float)


def test_recommendations_respect_guardrails(adv, test_frame):
    a = adv.advise(_window(test_frame))
    for r in a["recs"]:
        assert not r["blocked"] and r["id"] != "none"
    assert all(a["recs"][i]["benefit"] >= a["recs"][i + 1]["benefit"] for i in range(len(a["recs"]) - 1))


def test_sensor_fault_withholds_advice(adv, test_frame):
    w = _window(test_frame, "ok")
    w.loc[w.index[-1], "heat_1"] = np.nan
    a = adv.advise(w)
    assert a["status"] == "sensor_fault" and a["recs"] == [] and "zone 1" in a["message"].lower() and "missing" in a["message"]


def test_unknown_recipe_is_not_guessed(adv, test_frame):
    w = _window(test_frame, "ok")
    w["recipe"] = "never_seen"
    a = adv.advise(w)
    assert a["status"] == "novel" and a["recs"] == [] and a["flags"]["escalate"]


def test_vibration_interlock_forces_inspection_only(adv, test_frame, cfg):
    w = _window(test_frame, "ok")
    w.loc[w.index[-3:], "vibration"] = cfg["vibration"]["stop"] + 0.6
    a = adv.advise(w)
    assert a["flags"]["forced"] and a["status"] == "alert"
    assert [r["id"] for r in a["recs"]] == ["inspect_drive"]
    assert any(o["blocked"] for o in a["options"] if o["id"] == "heat_down_5")


def test_modes_change_the_ranking_inputs(adv, test_frame):
    w = _window(test_frame)
    q, t = adv.advise(w, mode="quality_first"), adv.advise(w, mode="throughput_first")
    cq = {o["id"]: o["cost"]["weighted"] for o in q["options"]}
    ct = {o["id"]: o["cost"]["weighted"] for o in t["options"]}
    assert cq != ct


def test_knowledge_retrieval_and_incidents(adv):
    kb = adv.kb
    top = kb.search("crust burnt too dark zone temperature too high", k=2)
    assert top and "verheat" in top[0]["title"]
    assert kb.search("sensor reading frozen for half an hour", k=1)[0]["source"].startswith("06")
    kb.add_incidents([{"ts": "2026-01-01T10:00", "payload": {"decision": "rejected", "action_id": "heat_down_5", "reason": "Equipment issue", "note": "burner valve sticking"}}])
    assert any(r["kind"] == "incident" for r in kb.search("burner valve sticking", k=1))
    assert "overheat" in build_query({"top_class": "overheat", "shap": []})


def test_local_llm_hook_is_optional_and_safe(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_URL", raising=False)
    assert local_llm_polish("x") is None and polished_summary("plain text") == "plain text"

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"response": "polished by fake llm"}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{srv.server_port}")
    assert polished_summary("plain text") == "polished by fake llm"
    srv.shutdown()
    monkeypatch.setenv("LOCAL_LLM_URL", "http://127.0.0.1:9")                      # nothing listens: must fall back
    assert polished_summary("plain text") == "plain text"


def test_audit_chain_detects_tampering(tmp_path, adv, test_frame):
    log = AuditLog(tmp_path / "audit.jsonl")
    w = _window(test_frame)
    a = adv.advise(w)
    log.log_advice(a, w)
    if a["recs"]:
        log.log_decision(a["advice_id"], "bakery_a", "rejected", a["recs"][0]["id"], reason="Equipment issue", ts=a["time"])
    log.log_event("bakery_a", "note", {"text": "hello"})
    assert log.verify()["ok"] and log.verify()["n"] >= 2
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    tampered = json.loads(lines[0]); tampered["payload"]["risk"] = 0.0
    lines[0] = json.dumps(tampered)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    assert not log.verify()["ok"] and log.verify()["first_bad"] == 0


def test_shift_summary_counts(tmp_path, adv, test_frame):
    log = AuditLog(tmp_path / "a.jsonl")
    dev = [i for i in np.flatnonzero((test_frame["label"].to_numpy() != "ok") & _clean_rows(test_frame)) if i > 40][:30:6]
    for i in dev:
        w = test_frame.iloc[i - 11:i + 1].reset_index(drop=True)
        a = adv.advise(w)
        log.log_advice(a, w)
        if a["recs"]:
            log.log_decision(a["advice_id"], "bakery_a", "applied", a["recs"][0]["id"], ts=a["time"])
    s = shift_summary(log.read(), "bakery_a")
    assert s["n_advice"] == len(dev) and "advisories" in s["text"]


def test_registry_rollback_and_approval(small_root):
    assert registry.get_latest("bakery_a", small_root) == "v2"
    assert registry.rollback("bakery_a", small_root) == "v1"
    with pytest.raises(ValueError):
        registry.rollback("bakery_a", small_root)
    registry.set_latest("bakery_a", "v2", small_root)
    meta = registry.approve("bakery_a", "v2", "j.doe", "pilot passed", small_root)
    assert meta["status"] == "approved" and meta["approved_by"] == "j.doe"
    assert [v["version"] for v in registry.list_versions("bakery_a", small_root)] == ["v1", "v2"]


def test_gate_logic_marks_unmeasured_metrics():
    g = registry.evaluate_gates({"auc_deviation": 0.95, "ece": 0.02, "conformal_coverage": 0.9, "fault_recall": 0.9, "resolution_gain": None},
                                {"auc_deviation": 0.9, "ece": 0.05, "conformal_coverage": 0.85, "fault_recall": 0.7, "resolution_gain": 0.25})
    assert g["resolution_gain"]["measured"] is False and not g["_all_passed"] and g["auc_deviation"]["passed"]


def test_advice_id_is_stable_across_reruns_but_tracks_the_inputs(adv, test_frame):
    """UI buttons are keyed by the id: it must survive a Streamlit rerun and must change when anything relevant changes."""
    w = _window(test_frame)
    a1, a2 = adv.advise(w), adv.advise(w.copy())
    assert a1["advice_id"] == a2["advice_id"]
    assert adv.advise(w, mode="eco")["advice_id"] != a1["advice_id"]
    w2 = w.copy()
    w2.loc[w2.index[-1], "heat_1"] += 3.0
    assert adv.advise(w2)["advice_id"] != a1["advice_id"]
