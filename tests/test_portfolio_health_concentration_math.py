"""Numeric checks on the concentration math.

In offline mode (CI / app_env=test) prices fall back to avg_cost, so
position values reduce to quantity * avg_cost (in base currency). The
gold portfolios were chosen so concentration is unambiguous either way.
"""
from src.agents.portfolio_health import run


def test_usr_003_top_position_is_nvda_with_high_flag(load_user):
    """usr_003 holds ~180 NVDA @ 218.40 vs a few small positions ->
    NVDA should be ~80% of the portfolio at avg_cost."""
    user = load_user("usr_003")
    response = run(user)

    cr = response["concentration_risk"]
    assert cr["top_position"] == "NVDA"
    assert 60.0 <= cr["top_position_pct"] <= 90.0, cr
    assert cr["flag"] == "high"
    assert cr["top_3_positions_pct"] >= 90.0


def test_usr_001_diversified_has_no_high_concentration(load_user):
    """usr_001 holds 9 roughly-balanced US tech names. Top single
    position should be well under 25%."""
    user = load_user("usr_001")
    response = run(user)

    cr = response["concentration_risk"]
    assert cr["top_position_pct"] < 30.0
    assert cr["flag"] in {"ok", "warning"}


def test_response_has_required_top_level_fields(load_user):
    user = load_user("usr_001")
    response = run(user)
    for key in ("concentration_risk", "performance", "benchmark_comparison", "observations", "disclaimer"):
        assert key in response, f"missing {key} from response"
