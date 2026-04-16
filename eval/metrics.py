"""
eval/metrics.py — Metrics for the eval harness.

Deterministic:
  latency_stats(results)           → p50/p95/mean latency dict

Semantic (sentence-transformer, reuses rerank model):
  signal_coverage(explanation, expected_signals)   → float 0–1
  main_signal_correct(explanation, expected_main)  → int 0 or 1

Thresholds:
  SIGNAL_MATCH_THRESHOLD = 0.42   cosine-sim to count a signal as captured
  MAIN_SIGNAL_THRESHOLD  = 0.48   cosine-sim to call main signal correct
"""

from __future__ import annotations

import os
import statistics
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

# Reuse the model already loaded at import time by rerank.py
from pipeline.rerank import _model as _sentence_model  # noqa: E402

SIGNAL_MATCH_THRESHOLD = 0.42
MAIN_SIGNAL_THRESHOLD = 0.48
CORE_IMPORTANCE_THRESHOLD = 0.8   # signals with importance >= this are "core"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def signal_coverage(explanation: str, expected_signals: list[dict[str, Any]]) -> float:
    """
    Weighted fraction of expected signals whose concept appears in the explanation.

    Each signal: {"text": str, "importance": float}
    A signal is captured if cosine_sim(signal_emb, explanation_emb) >= SIGNAL_MATCH_THRESHOLD.
    Returns sum(importance of captured) / sum(all importance).
    """
    if not expected_signals or not explanation.strip():
        return 0.0

    signal_texts = [s["text"] for s in expected_signals]
    importances = [float(s.get("importance", 1.0)) for s in expected_signals]

    explanation_emb = _sentence_model.encode(explanation, convert_to_numpy=True)
    signal_embs = _sentence_model.encode(signal_texts, convert_to_numpy=True)

    total_importance = sum(importances)
    captured_importance = 0.0

    for emb, importance in zip(signal_embs, importances):
        sim = _cosine(emb, explanation_emb)
        if sim >= SIGNAL_MATCH_THRESHOLD:
            captured_importance += importance

    return round(captured_importance / total_importance, 4) if total_importance > 0 else 0.0


def core_signal_coverage(explanation: str, expected_signals: list[dict[str, Any]]) -> float:
    """
    Like signal_coverage but restricted to core signals (importance >= CORE_IMPORTANCE_THRESHOLD).
    Returns 1.0 if there are no core signals (nothing to enforce).
    """
    core = [s for s in expected_signals if float(s.get("importance", 0)) >= CORE_IMPORTANCE_THRESHOLD]
    if not core:
        return 1.0
    return signal_coverage(explanation, core)


def main_signal_correct(explanation: str, expected_main_signal: str) -> int:
    """
    1 if the explanation semantically matches the expected main signal, else 0.
    """
    if not explanation.strip() or not expected_main_signal.strip():
        return 0

    embs = _sentence_model.encode([explanation, expected_main_signal], convert_to_numpy=True)
    sim = _cosine(embs[0], embs[1])
    return 1 if sim >= MAIN_SIGNAL_THRESHOLD else 0


def latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """p50, p95, mean, min, max from a list of latency values in ms."""
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}

    s = sorted(latencies_ms)
    n = len(s)

    def pct(p: float) -> float:
        return s[min(int(n * p / 100), n - 1)]

    return {
        "p50": pct(50),
        "p95": pct(95),
        "mean": round(statistics.mean(s), 1),
        "min": min(s),
        "max": max(s),
    }


if __name__ == "__main__":
    # Quick smoke test
    explanation = "This post is about a protest supporting trans rights, shown in an image of a crowd holding signs."
    signals = [
        {"text": "trans rights", "importance": 1.0},
        {"text": "protest", "importance": 0.9},
        {"text": "social activism", "importance": 0.7},
    ]
    cov = signal_coverage(explanation, signals)
    correct = main_signal_correct(explanation, "trans rights protest")
    print(f"signal_coverage: {cov}")
    print(f"main_signal_correct: {correct}")
    assert cov > 0.5, f"Expected > 0.5, got {cov}"
    assert correct == 1, f"Expected 1, got {correct}"
    print("metrics smoke test passed.")
