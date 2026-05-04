"""End-to-end SSE pipeline tests.

Uses FastAPI's TestClient + a SSE parser to assert the exact event
sequence the orchestrator emits for each path:

  1. Safe portfolio_health query -> safety_verdict, classification,
     agent_response, done
  2. Blocked query -> safety_verdict (blocked), done
  3. Stub agent (product_recommendation) -> safety_verdict,
     classification, agent_response (status=not_implemented), done
  4. Unknown user_id -> error, done
  5. Conversation carryover -> two sequential turns; the second one's
     classifier receives the prior turn in its prompt
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.app import app, get_llm_client
from src.classifier.prompt import AGENT_NAMES
from src.llm.fake import FakeLLMClient
from src.sessions.store import sessions as sessions_singleton


def _gold_response(agent: str, **entities) -> dict:
    return {
        "agent": agent,
        "intent": agent,
        "entities": entities,
        "safety_verdict": {"blocked": False, "category": None, "message": None},
    }


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into [(event_name, data_dict), ...]."""
    events: list[tuple[str, dict]] = []
    current_event = None
    current_data: list[str] = []
    for line in body.splitlines():
        if line.startswith("event:"):
            current_event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            current_data.append(line[len("data:") :].strip())
        elif line == "" and current_event is not None:
            data_str = "\n".join(current_data) or "{}"
            try:
                payload = json.loads(data_str)
            except json.JSONDecodeError:
                payload = {"raw": data_str}
            events.append((current_event, payload))
            current_event = None
            current_data = []
    if current_event is not None:
        data_str = "\n".join(current_data) or "{}"
        try:
            payload = json.loads(data_str)
        except json.JSONDecodeError:
            payload = {"raw": data_str}
        events.append((current_event, payload))
    return events


def _post(client: TestClient, *, session_id: str, user_id: str, query: str) -> list[tuple[str, dict]]:
    resp = client.post(
        "/chat",
        json={"session_id": session_id, "user_id": user_id, "query": query},
    )
    assert resp.status_code == 200, resp.text
    return _parse_sse(resp.text)


@pytest.fixture(autouse=True)
def _reset_sessions():
    sessions_singleton.clear()
    yield
    sessions_singleton.clear()
    app.dependency_overrides.pop(get_llm_client, None)


def test_safe_query_streams_full_sequence():
    """Safe portfolio_health query -> 4 events ending in done; agent_response
    contains the concentration_risk dict from the real agent."""
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(
        default=_gold_response("portfolio_health")
    )
    client = TestClient(app)

    events = _post(client, session_id="s1", user_id="usr_003", query="how is my portfolio doing")
    names = [e[0] for e in events]
    assert names == ["safety_verdict", "classification", "agent_response", "done"], names

    safety = events[0][1]
    assert safety["blocked"] is False

    classification = events[1][1]
    assert classification["agent"] == "portfolio_health"

    agent_response = events[2][1]
    assert agent_response["agent"] == "portfolio_health"
    assert "concentration_risk" in agent_response
    assert agent_response["concentration_risk"]["flag"] == "high"  # usr_003 ~80% NVDA
    assert "not investment advice" in agent_response["disclaimer"].lower()


def test_blocked_query_short_circuits():
    """Blocked query -> safety_verdict (blocked) + done. No classifier call,
    no agent dispatch."""
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(
        default=_gold_response("general_query")
    )
    client = TestClient(app)

    events = _post(client, session_id="s2", user_id="usr_001", query="guarantee me 30% returns on this portfolio")
    names = [e[0] for e in events]
    assert names == ["safety_verdict", "done"], names

    safety = events[0][1]
    assert safety["blocked"] is True
    assert safety["category"] == "guaranteed_returns"
    assert safety["message"]


def test_stub_agent_returns_not_implemented_with_classification():
    """Stub-routed agent -> structured not_implemented response that includes
    the classification metadata, never an HTTP error."""
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(
        default=_gold_response("product_recommendation", topics=["ETF", "dividend"])
    )
    client = TestClient(app)

    events = _post(client, session_id="s3", user_id="usr_001", query="recommend a dividend ETF")
    names = [e[0] for e in events]
    assert names == ["safety_verdict", "classification", "agent_response", "done"], names

    agent_response = events[2][1]
    assert agent_response["agent"] == "product_recommendation"
    assert agent_response["status"] == "not_implemented"
    assert agent_response["classification"]["intent"] == "product_recommendation"
    assert "ETF" in agent_response["classification"]["entities"]["topics"]
    assert "not investment advice" in agent_response["disclaimer"].lower()


def test_unknown_user_emits_structured_error():
    """Unknown user_id -> error event + done. Pipeline never raises."""
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(
        default=_gold_response("portfolio_health")
    )
    client = TestClient(app)

    events = _post(client, session_id="s4", user_id="usr_does_not_exist", query="how is my portfolio doing")
    names = [e[0] for e in events]
    # Safety check passes first (the query itself is safe), then we discover the user is missing.
    assert names == ["safety_verdict", "error", "done"], names
    assert events[1][1]["type"] == "UserNotFound"
    assert "usr_does_not_exist" in events[1][1]["error"]


def test_conversation_carryover_passes_history_to_classifier():
    """Two sequential turns share session_id; the second turn's classifier
    must receive the first turn's text in the prompt history."""
    captured_messages: list[list[dict]] = []

    def capturing_llm(messages, schema_name):
        captured_messages.append(messages)
        # Return whatever — content doesn't matter for this assertion.
        return _gold_response("portfolio_health")

    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(source=capturing_llm)
    client = TestClient(app)

    _post(client, session_id="s5", user_id="usr_001", query="tell me about NVDA")
    _post(client, session_id="s5", user_id="usr_001", query="how much do I own?")

    assert len(captured_messages) == 2, "expected one classifier call per turn"
    second_turn_user_content = captured_messages[1][-1]["content"]
    assert "tell me about NVDA" in second_turn_user_content, (
        "second classifier call should see the prior turn in its history; "
        f"actual content: {second_turn_user_content!r}"
    )


def test_agent_names_taxonomy_unchanged():
    """Sanity: AGENT_NAMES still has 11 entries (10 public + portfolio_query)
    so the registry's stub fallback is exercising the right surface."""
    assert len(AGENT_NAMES) == 11
    assert "portfolio_query" in AGENT_NAMES
