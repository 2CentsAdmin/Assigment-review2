"""Multi-currency portfolio (usr_006) — values must be normalized to
base_currency BEFORE the concentration calculation.

usr_006 is a Singapore-based investor with positions denominated in USD
(AAPL, VOO), EUR (ASML.AS), GBP (HSBA.L), and JPY (7203.T). Without FX
normalization, the JPY position (200 shares * 2480 JPY = 496,000 JPY)
would dominate the unnormalized sum and break the concentration math.
"""
from src.agents.portfolio_health import run


def test_multicurrency_does_not_crash(load_user):
    user = load_user("usr_006")
    response = run(user)
    assert response["disclaimer"]
    assert response["concentration_risk"]["top_position"] in {
        p["ticker"] for p in user["positions"]
    }


def test_multicurrency_top_position_is_reasonable(load_user):
    """After USD normalization, the largest-USD-value position wins.
    With offline static FX (EUR=1.08, GBP=1.27, JPY~1/150) the top
    position should be one of the larger USD-denominated holdings, not
    the inflated raw-JPY 7203.T."""
    user = load_user("usr_006")
    response = run(user)
    cr = response["concentration_risk"]
    # Top single position should sit in a sane band — neither all of the
    # portfolio nor a rounding error.
    assert 10.0 < cr["top_position_pct"] < 70.0, cr
    # Whichever ticker wins, the JPY 7203.T position should NOT exceed
    # 50% (which it would if FX wasn't applied).
    if cr["top_position"] == "7203.T":
        assert cr["top_position_pct"] < 50.0


def test_multicurrency_observation_mentions_currency_exposure(load_user):
    user = load_user("usr_006")
    response = run(user)
    obs_text = " ".join(o["text"].lower() for o in response["observations"])
    assert "currenc" in obs_text or "fx" in obs_text, (
        f"expected a multi-currency observation, got: {obs_text}"
    )
