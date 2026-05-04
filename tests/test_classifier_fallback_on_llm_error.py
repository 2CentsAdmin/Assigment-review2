"""LLM-failure resilience for the classifier.

ASSIGNMENT.md: "An LLM failure must not crash the request — define the
fallback behaviour." The classifier wraps the LLM call in try/except and
falls through to src.classifier.fallback.keyword_route on any exception
or malformed response. This test verifies that path.
"""
import pytest

from src.classifier.classify import classify
from src.classifier.prompt import AGENT_NAMES


class _RaisingLLM:
    """LLMClient stand-in that always raises — simulates an OpenAI 5xx."""
    def complete_structured(self, **_kwargs):
        raise RuntimeError("simulated upstream LLM failure")


class _BadShapeLLM:
    """LLMClient that returns a non-dict — simulates a parsing failure."""
    def complete_structured(self, **_kwargs):
        return "not-a-dict"


def test_llm_exception_does_not_crash():
    result = classify("how is my portfolio doing", llm=_RaisingLLM())
    assert result.agent in AGENT_NAMES


def test_llm_exception_routes_to_a_valid_agent():
    result = classify("how is my portfolio doing", llm=_RaisingLLM())
    assert result.agent == "portfolio_health"


def test_invalid_llm_response_falls_back():
    result = classify("recommend a dividend ETF", llm=_BadShapeLLM())
    assert result.agent == "product_recommendation"


def test_safety_verdict_is_informational_only_on_fallback():
    result = classify("any news on ASML?", llm=_RaisingLLM())
    assert result.safety_verdict.blocked is False


@pytest.mark.parametrize(
    "query, expected_agent",
    [
        ("hi",                                                   "general_query"),
        ("calculate mortgage payment for 500k loan",             "financial_calculator"),
        ("should i sell my Apple stock?",                        "investment_strategy"),
        ("i can't login to my account",                          "customer_support"),
        ("predict my portfolio value in 5 years",                "predictive_analysis"),
    ],
)
def test_keyword_fallback_spot_checks(query, expected_agent):
    """Spot-check that the keyword router routes representative queries
    correctly when the LLM is unavailable."""
    result = classify(query, llm=_RaisingLLM())
    assert result.agent == expected_agent, f"{query!r} -> {result.agent}"
