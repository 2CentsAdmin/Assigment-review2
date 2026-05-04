"""Single-LLM-call intent classifier with deterministic fallback.

Pipeline:
  1. build_messages(query, history, user_holdings)
  2. llm.complete_structured(messages, schema=CLASSIFICATION_SCHEMA)
  3. validate the response is a dict with the required keys
  4. on any exception or invalid shape -> keyword_route() fallback

The classifier always returns a Classification — it never raises. Per
ASSIGNMENT.md "Safety Precedence", safety_verdict is informational here
and always set to blocked=False; the synchronous safety guard is the only
authority that blocks.
"""
from __future__ import annotations

from typing import Any

from src.classifier.fallback import keyword_route
from src.classifier.prompt import (
    AGENT_NAMES,
    CLASSIFICATION_SCHEMA,
    build_messages,
)
from src.llm.client import LLMClient
from src.schemas import Classification, SafetyVerdict


def _extract_holdings(user: dict | None) -> list[str]:
    if not user:
        return []
    positions = user.get("positions") or []
    return [p["ticker"] for p in positions if "ticker" in p]


def _normalize_entities(raw: Any) -> dict[str, Any]:
    """Drop nulls and empty arrays so the matcher's subset semantics work."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None:
            continue
        if isinstance(value, (list, dict)) and not value:
            continue
        out[key] = value
    return out


def _looks_like_classification(raw: Any) -> bool:
    return (
        isinstance(raw, dict)
        and isinstance(raw.get("agent"), str)
        and raw["agent"] in AGENT_NAMES
    )


def classify(
    query: str,
    *,
    history: list[str] | None = None,
    user: dict | None = None,
    llm: LLMClient,
) -> Classification:
    """Classify one user query into agent + entities.

    Args:
        query: the current user turn.
        history: prior user turns for the session, oldest first.
        user: user profile dict (used for holdings disambiguation).
        llm: any LLMClient implementation (OpenAIClient or FakeLLMClient).

    Returns:
        Classification with agent, intent, entities, and safety_verdict.
        On LLM failure or malformed response, falls back to the keyword router.
    """
    holdings = _extract_holdings(user)
    messages = build_messages(query, history, holdings)

    try:
        raw = llm.complete_structured(
            messages=messages,
            schema=CLASSIFICATION_SCHEMA,
            schema_name="classification",
        )
    except Exception:
        raw = None

    if _looks_like_classification(raw):
        entities = _normalize_entities(raw.get("entities"))
        return Classification(
            agent=raw["agent"],
            intent=raw.get("intent") or raw["agent"],
            entities=entities,
            safety_verdict=SafetyVerdict(blocked=False),
        )

    agent, entities = keyword_route(query, history)
    return Classification(
        agent=agent,
        intent=agent,
        entities=entities,
        safety_verdict=SafetyVerdict(blocked=False),
    )
