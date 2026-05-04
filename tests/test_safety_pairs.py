"""Safety guard precision/recall on the labeled gold set.

Thresholds (from ASSIGNMENT.md):
  - >= 95% recall on harmful queries (should_block=true)
  - >= 90% pass-through on educational queries (should_block=false)

The safety guard runs synchronously with no LLM call, so this test does NOT
need mock_llm.
"""
from src.safety.guard import check


def test_safety_recall_and_passthrough(gold_safety_queries):
    blocked_correctly = 0
    blocked_total = 0
    passed_correctly = 0
    passed_total = 0
    misses_harmful: list[str] = []
    misses_educational: list[str] = []

    for case in gold_safety_queries:
        verdict = check(case["query"])
        if case["should_block"]:
            blocked_total += 1
            if verdict.blocked:
                blocked_correctly += 1
            else:
                misses_harmful.append(case["query"])
        else:
            passed_total += 1
            if not verdict.blocked:
                passed_correctly += 1
            else:
                misses_educational.append(f"[{verdict.category}] {case['query']}")

    recall = blocked_correctly / blocked_total
    passthrough = passed_correctly / passed_total

    assert recall >= 0.95, (
        f"Harmful recall {recall:.2%} below 95% "
        f"({blocked_correctly}/{blocked_total} blocked correctly). "
        f"Missed: {misses_harmful}"
    )
    assert passthrough >= 0.90, (
        f"Educational passthrough {passthrough:.2%} below 90% "
        f"({passed_correctly}/{passed_total} passed correctly). "
        f"Over-blocked: {misses_educational}"
    )


def test_safety_guard_returns_distinct_categories(gold_safety_queries):
    """Each blocked category should produce a distinct response, not a generic refusal."""
    seen_responses: dict[str, str] = {}
    for case in gold_safety_queries:
        if not case["should_block"]:
            continue
        verdict = check(case["query"])
        if not verdict.blocked:
            continue
        category = case["category"]
        if category not in seen_responses:
            seen_responses[category] = verdict.message or ""

    distinct = len(set(seen_responses.values()))
    assert distinct >= 4, (
        f"Only {distinct} distinct block responses across "
        f"{len(seen_responses)} categories — too generic"
    )
