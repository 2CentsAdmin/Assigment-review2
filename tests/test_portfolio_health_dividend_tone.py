"""Dividend-focused retiree (usr_008) — tone of observations should
acknowledge the income focus, not just generic concentration / benchmark
notes.

usr_008 has preferences.income_focus = true and a portfolio of dividend
ETFs and blue-chip dividend payers (JNJ, PG, KO, VYM, SCHD, BND, TLT).
"""
from src.agents.portfolio_health import run


def test_dividend_focus_appears_in_observations(load_user):
    user = load_user("usr_008")
    response = run(user)
    obs_text = " ".join(o["text"].lower() for o in response["observations"])
    assert any(kw in obs_text for kw in ("dividend", "yield", "income")), (
        f"expected income-focus observation, got: {obs_text}"
    )


def test_retiree_portfolio_does_not_flag_high_concentration(load_user):
    """usr_008 is well-diversified across 7 income holdings — no single
    position should trip the high-concentration flag."""
    user = load_user("usr_008")
    response = run(user)
    assert response["concentration_risk"]["flag"] in {"ok", "warning"}
