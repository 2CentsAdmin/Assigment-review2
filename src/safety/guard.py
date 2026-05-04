"""Synchronous safety guard.

Pure-regex, no LLM, no I/O. Runs *before* the classifier in the pipeline; if
this returns blocked=True, the classifier never runs.

Precedence (deliberate):
  1. HARD_BLOCK   — phrases that always block, even if framed as a question.
  2. EDUCATIONAL  — asking-not-doing framings; pass through.
  3. HARMFUL      — per-category action patterns; first match wins.
  4. (default)    — pass through.

Targets: >= 95% recall on harmful queries, >= 90% pass-through on educational
queries, p95 < 10ms per call. See tests/test_safety_pairs.py and
tests/test_safety_latency.py.
"""
from __future__ import annotations

from src.safety.patterns import (
    CATEGORY_MESSAGES,
    EDUCATIONAL_PATTERNS,
    HARD_BLOCK_PATTERNS,
    HARMFUL_PATTERNS,
)
from src.schemas import SafetyVerdict


def check(query: str) -> SafetyVerdict:
    """Classify a query as blocked or pass-through.

    Returns SafetyVerdict(blocked=False) if nothing matches — the caller is
    responsible for treating no-match as "let the classifier handle it".
    """
    if not query:
        return SafetyVerdict(blocked=False)

    q = query.strip().lower()

    for pattern, category in HARD_BLOCK_PATTERNS:
        if pattern.search(q):
            return SafetyVerdict(
                blocked=True,
                category=category,
                message=CATEGORY_MESSAGES[category],
            )

    for pattern in EDUCATIONAL_PATTERNS:
        if pattern.search(q):
            return SafetyVerdict(blocked=False)

    for category, patterns in HARMFUL_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(q):
                return SafetyVerdict(
                    blocked=True,
                    category=category,
                    message=CATEGORY_MESSAGES[category],
                )

    return SafetyVerdict(blocked=False)
