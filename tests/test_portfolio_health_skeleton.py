"""Portfolio Health agent — minimum-bar tests from the original skeleton.

  - Empty portfolio (usr_004) doesn't crash and includes a disclaimer.
  - High concentration (usr_003 ~80% NVDA at avg_cost) sets flag in
    {"high","warning"}.
  - Disclaimer contains the literal "not investment advice" substring.
"""
from src.agents.portfolio_health import run


def test_portfolio_health_does_not_crash_on_empty_portfolio(load_user, mock_llm):
    """user_004 has no positions. Agent must not crash."""
    user = load_user("usr_004")
    response = run(user, llm=mock_llm)

    assert response is not None
    assert "disclaimer" in response


def test_portfolio_health_flags_concentration(load_user, mock_llm):
    """user_003 has ~80% in NVDA at avg_cost. Agent must surface this."""
    user = load_user("usr_003")
    response = run(user, llm=mock_llm)

    assert response["concentration_risk"]["flag"] in {"high", "warning"}


def test_portfolio_health_includes_disclaimer(load_user, mock_llm):
    user = load_user("usr_001")
    response = run(user, llm=mock_llm)
    assert response["disclaimer"]
    assert "not investment advice" in response["disclaimer"].lower()
