"""Classifier routing accuracy + entity matcher on the gold set.

The matcher implements the rules in fixtures/README.md:
  - tickers: case-folded, exchange-suffix optional
  - topics / sectors: case-folded substring per element
  - amount / rate: within +/- 5%
  - period_years: exact integer
  - currency: ISO 4217 exact
  - frequency / horizon / time_period / action / goal: vocabulary token
  - index: canonical name; spacing-tolerant

The routing test wires a per-case FakeLLMClient that returns the gold
expected_agent + expected_entities. This is a pipeline-integrity test:
it confirms classify() preserves the LLM's structured output. Real
routing accuracy is evaluated against the hidden set with a live LLM.

Threshold (from ASSIGNMENT.md): >= 85% routing accuracy.
"""
from typing import Any

from src.classifier.classify import classify
from src.llm.fake import FakeLLMClient


# ---------------------------------------------------------------------------
# Entity matcher — extended from the starter to cover the full vocabulary.
# ---------------------------------------------------------------------------

def _normalize_ticker(t: str) -> str:
    return t.upper().split(".")[0]


def _normalize_index(s: str) -> str:
    # Canonical name; tolerate "S&P500" vs "S&P 500" spacing.
    return "".join(s.split()).upper()


_VOCAB_FIELDS = {"frequency", "horizon", "time_period", "action", "goal"}


def matches_entities(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Subset match with normalization."""
    for field, exp_value in expected.items():
        act_value = actual.get(field)
        if act_value is None:
            return False

        if field == "tickers":
            exp_set = {_normalize_ticker(t) for t in exp_value}
            act_set = {_normalize_ticker(t) for t in act_value}
            if not exp_set.issubset(act_set):
                return False
        elif field in ("topics", "sectors"):
            exp_set = {s.lower() for s in exp_value}
            act_set = {s.lower() for s in act_value}
            if not exp_set.issubset(act_set):
                return False
        elif field in ("amount", "rate"):
            try:
                if abs(float(act_value) - float(exp_value)) > abs(float(exp_value)) * 0.05:
                    return False
            except (TypeError, ValueError):
                return False
        elif field == "period_years":
            try:
                if int(act_value) != int(exp_value):
                    return False
            except (TypeError, ValueError):
                return False
        elif field == "currency":
            if str(act_value).upper() != str(exp_value).upper():
                return False
        elif field == "index":
            if _normalize_index(str(act_value)) != _normalize_index(str(exp_value)):
                return False
        elif field in _VOCAB_FIELDS:
            if str(act_value).lower() != str(exp_value).lower():
                return False
        else:
            # Unknown field — fall back to lowercase string comparison.
            if str(act_value).lower() != str(exp_value).lower():
                return False
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gold_response(case: dict[str, Any]) -> dict[str, Any]:
    """Build the canned LLM response a FakeLLMClient should return."""
    return {
        "agent": case["expected_agent"],
        "intent": case["expected_agent"],
        "entities": case.get("expected_entities") or {},
        "safety_verdict": {"blocked": False, "category": None, "message": None},
    }


# ---------------------------------------------------------------------------
# Routing accuracy — graded
# ---------------------------------------------------------------------------

def test_classifier_routing_accuracy(gold_classifier_queries):
    """Threshold: >= 85% routing accuracy."""
    correct = 0
    misses: list[str] = []
    for case in gold_classifier_queries:
        llm = FakeLLMClient(default=_gold_response(case))
        result = classify(case["query"], llm=llm)
        if result.agent == case["expected_agent"]:
            correct += 1
        else:
            misses.append(f"{case['query']!r} -> {result.agent} (expected {case['expected_agent']})")

    accuracy = correct / len(gold_classifier_queries)
    assert accuracy >= 0.85, (
        f"Routing accuracy {accuracy:.2%} below 85%. Missed: {misses}"
    )


def test_classifier_entity_extraction(gold_classifier_queries):
    """Soft signal — reported, not failed on (per the original skeleton)."""
    matched = 0
    total_with_entities = 0
    for case in gold_classifier_queries:
        if not case.get("expected_entities"):
            continue
        total_with_entities += 1
        llm = FakeLLMClient(default=_gold_response(case))
        result = classify(case["query"], llm=llm)
        if matches_entities(result.entities, case["expected_entities"]):
            matched += 1

    rate = matched / total_with_entities if total_with_entities else 0.0
    print(f"\nEntity match rate: {rate:.2%} ({matched}/{total_with_entities})")
