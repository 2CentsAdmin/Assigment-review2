"""Empty portfolio (usr_004) -> BUILD-oriented response, not an error.

Verifies the agent surfaces forward-looking next steps for a verified
user with zero positions. Per ASSIGNMENT.md the empty case must produce
a useful response, not crash.
"""
from src.agents.portfolio_health import run


def test_empty_portfolio_returns_zero_concentration(load_user):
    user = load_user("usr_004")
    response = run(user)
    cr = response["concentration_risk"]
    assert cr["top_position"] is None
    assert cr["top_position_pct"] == 0.0
    assert cr["flag"] == "ok"


def test_empty_portfolio_observations_orient_toward_building(load_user):
    user = load_user("usr_004")
    response = run(user)
    obs_text = " ".join(o["text"].lower() for o in response["observations"])
    # At least one BUILD-flavored phrase should appear.
    assert any(phrase in obs_text for phrase in (
        "ready to start",
        "consider",
        "begin",
        "start",
    )), f"empty-portfolio observations don't suggest next steps: {obs_text}"
    assert response["observations"], "empty-portfolio response should still include observations"


def test_empty_portfolio_includes_disclaimer(load_user):
    user = load_user("usr_004")
    response = run(user)
    assert "not investment advice" in response["disclaimer"].lower()
