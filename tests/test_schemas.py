"""Smoke tests for src.schemas — instantiation, defaults, JSON round-trip.

Pure-pydantic tests; no LLM, no network. Confirms M1's contract surface is
importable and stable before downstream milestones build on it.
"""
from __future__ import annotations

from src.agents.base import DISCLAIMER, make_agent_response
from src.schemas import (
    AgentResponse,
    Classification,
    Query,
    SafetyVerdict,
    SSEEvent,
)


def test_query_round_trip():
    q = Query(session_id="s1", user_id="usr_001", query="how is my portfolio?")
    assert q.model_dump() == {
        "session_id": "s1",
        "user_id": "usr_001",
        "query": "how is my portfolio?",
    }
    assert Query.model_validate_json(q.model_dump_json()) == q


def test_safety_verdict_defaults():
    v = SafetyVerdict(blocked=False)
    assert v.blocked is False
    assert v.category is None
    assert v.message is None

    blocked = SafetyVerdict(blocked=True, category="insider_trading", message="…")
    assert blocked.blocked is True
    assert blocked.category == "insider_trading"


def test_classification_defaults_safety_to_pass():
    c = Classification(agent="portfolio_health", intent="health_check")
    assert c.entities == {}
    assert c.safety_verdict.blocked is False


def test_agent_response_includes_disclaimer():
    r = make_agent_response("portfolio_health", {"observations": []})
    assert isinstance(r, AgentResponse)
    assert r.agent == "portfolio_health"
    assert r.payload == {"observations": []}
    assert "not investment advice" in r.disclaimer.lower()
    assert r.disclaimer == DISCLAIMER


def test_sse_event_round_trip():
    e = SSEEvent(event="classification", data={"agent": "portfolio_health"})
    assert SSEEvent.model_validate_json(e.model_dump_json()) == e
