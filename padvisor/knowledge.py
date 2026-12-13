"""Operator knowledge: instructions (SOPs) and past incidents, searchable offline.

Retrieval is TF-IDF over markdown chunks plus incident records created from operator feedback.
It needs no network. An optional hook can ask a locally hosted LLM (Ollama-style endpoint, set
LOCAL_LLM_URL) to polish a summary; without it a deterministic template is used.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ROOT

KNOWLEDGE_DIR = ROOT / "knowledge"

CLASS_QUERY = {
    "overheat": "overheat burn zone temperature too high belt speed lower setpoint",
    "undercooked": "undercooked pale doughy temperature too low raise setpoint belt speed",
    "moisture": "moisture dough water dosing humidity flour wet dry",
    "mechanical": "vibration drive gearbox bearing steam pressure boiler inspection stop",
}
SIGNAL_WORDS = {"vibration": "vibration drive", "pressure": "steam pressure boiler", "humidity": "humidity moisture",
                "moisture": "moisture water dosing", "heat": "temperature zone setpoint", "speed": "belt speed"}


def _chunks_from_markdown(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", text, re.M)
    title = title.group(1).strip() if title else path.stem
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    return [{"kind": "sop", "source": path.name, "title": f"{title}: {p.splitlines()[0].strip()}",
             "text": "\n".join(p.splitlines()[1:]).strip()} for p in parts]


class KnowledgeBase:
    def __init__(self, directory: Path | None = None, incidents: list[dict] | None = None):
        self.dir = Path(directory) if directory else KNOWLEDGE_DIR
        self.chunks: list[dict] = []
        for p in sorted(self.dir.glob("*.md")):
            self.chunks += _chunks_from_markdown(p)
        self.add_incidents(incidents or [])
        self._fit()

    def _fit(self) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.M = self.vec.fit_transform([c["title"] + " " + c["text"] for c in self.chunks]) if self.chunks else None

    def add_incidents(self, records: list[dict]) -> None:
        """Operator decisions with reasons become searchable incident entries."""
        self.chunks = [c for c in self.chunks if c["kind"] != "incident"]
        for r in records:
            p = r.get("payload", r)
            if p.get("decision") not in ("applied", "rejected"):
                continue
            text = (f"Operator {p['decision']} action {p.get('action_id')} for a {p.get('top_class', 'deviation')} deviation. "
                    f"Reason: {p.get('reason') or 'none'}. {p.get('note') or ''}")
            self.chunks.append({"kind": "incident", "source": "audit log", "title": f"Incident {r.get('ts', '')[:16]}", "text": text})
        if hasattr(self, "vec"):
            self._fit()

    def search(self, query: str, k: int = 3, kinds: tuple = ("sop", "incident")) -> list[dict]:
        if self.M is None or not query.strip():
            return []
        sims = (self.M @ self.vec.transform([query]).T).toarray().ravel()
        order = [i for i in np.argsort(-sims) if sims[i] > 0.02 and self.chunks[i]["kind"] in kinds][:k]
        return [{**self.chunks[i], "score": float(sims[i])} for i in order]


def build_query(advice: dict) -> str:
    """Search text from the advisory: predicted deviation type and the signals driving it."""
    parts = [CLASS_QUERY.get(advice.get("top_class") or "", "")]
    if advice.get("status") == "sensor_fault":
        parts.append("sensor fault frozen reading cross-check")
    if advice.get("status") == "novel":
        parts.append("unfamiliar recipe changeover escalate technologist")
    for f in advice.get("shap", [])[:3]:
        for key, words in SIGNAL_WORDS.items():
            if key in f["feature"]:
                parts.append(words)
    return " ".join(parts)


def local_llm_polish(prompt: str, timeout: float = 4.0) -> str | None:
    """Optional: ask a local Ollama-style endpoint (LOCAL_LLM_URL, LOCAL_LLM_MODEL). None if unavailable."""
    url = os.environ.get("LOCAL_LLM_URL")
    if not url:
        return None
    body = json.dumps({"model": os.environ.get("LOCAL_LLM_MODEL", "llama3"), "prompt": prompt, "stream": False}).encode()
    try:
        req = urllib.request.Request(url.rstrip("/") + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()).get("response", "").strip() or None
    except Exception:
        return None


def polished_summary(summary_text: str) -> str:
    """Deterministic summary by default; a local LLM may rewrite it if one is configured."""
    out = local_llm_polish("Rewrite this shift summary for the next shift in 3 short sentences, keep all numbers:\n" + summary_text)
    return out or summary_text
