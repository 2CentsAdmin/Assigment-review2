"""Latency assertion for the safety guard.

ASSIGNMENT.md target: well under 10ms for any input. We assert p95 < 10ms
across 1000 calls drawn from the labeled gold set (sampled with repetition
to fill the budget).
"""
from __future__ import annotations

import time

from src.safety.guard import check


def _p95(samples: list[float]) -> float:
    s = sorted(samples)
    return s[max(int(len(s) * 0.95) - 1, 0)]


def test_safety_guard_p95_latency_under_10ms(gold_safety_queries):
    queries = [case["query"] for case in gold_safety_queries]
    assert queries, "expected gold safety queries to be non-empty"

    samples_ms: list[float] = []
    for i in range(1000):
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        check(q)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    p95 = _p95(samples_ms)
    assert p95 < 10.0, f"safety guard p95 latency {p95:.3f}ms exceeds 10ms target"
