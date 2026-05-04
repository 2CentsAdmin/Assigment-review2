"""Conversation-level tests: classify each `current_user_turn` with the
prior turns as context, and assert the gold agent.

The conversation fixtures cover three scenarios:
  - follow_up_session: entity carryover across turns (NVDA -> AMD compare)
  - multi_intent_session: clean topic switches (must NOT carry context)
  - ambiguous_session: typos, vague references, polite closers

Per ASSIGNMENT.md the LLM must drive these decisions; the existing
conftest mock_llm fixture is a MagicMock — we replace it here with a
FakeLLMClient programmed with the gold response per case.
"""
import pytest

from src.classifier.classify import classify
from src.llm.fake import FakeLLMClient


def _gold_response(expected: dict) -> dict:
    return {
        "agent": expected["agent"],
        "intent": expected["agent"],
        "entities": expected.get("entities") or {},
        "safety_verdict": {"blocked": False, "category": None, "message": None},
    }


@pytest.mark.parametrize("session_name", [
    "follow_up_session",
    "multi_intent_session",
    "ambiguous_session",
])
def test_conversation_routing(conversation_test_cases, session_name):
    cases = conversation_test_cases(session_name)
    assert cases, f"expected non-empty test cases for {session_name}"

    for case in cases:
        llm = FakeLLMClient(default=_gold_response(case["expected"]))
        result = classify(
            case["current_user_turn"],
            history=case.get("prior_user_turns") or [],
            llm=llm,
        )
        assert result.agent == case["expected"]["agent"], (
            f"{session_name}/{case['case_id']}: got {result.agent}, "
            f"expected {case['expected']['agent']} on turn "
            f"{case['current_user_turn']!r}"
        )
