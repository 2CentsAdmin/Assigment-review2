"""Unit tests for the matches_entities() normalization rules.

The matcher lives in tests/test_classifier_routing.py because the
ASSIGNMENT.md / fixtures/README.md instructions ask us to implement it
in tests/. These tests pin its behaviour against the documented rules
in fixtures/README.md so future regex / vocabulary changes don't break
the classifier scoring path silently.
"""
from __future__ import annotations

from tests.test_classifier_routing import matches_entities


# ---------------------------------------------------------------------------
# tickers — case-folded; exchange-suffix optional
# ---------------------------------------------------------------------------

def test_tickers_case_insensitive_match():
    assert matches_entities({"tickers": ["aapl"]}, {"tickers": ["AAPL"]})


def test_tickers_exchange_suffix_treated_as_optional():
    assert matches_entities({"tickers": ["AAPL.US"]}, {"tickers": ["AAPL"]})
    assert matches_entities({"tickers": ["ASML.AS"]}, {"tickers": ["ASML"]})


def test_tickers_subset_semantics_extra_allowed():
    assert matches_entities({"tickers": ["AAPL", "MSFT"]}, {"tickers": ["AAPL"]})


def test_tickers_missing_ticker_fails():
    assert not matches_entities({"tickers": ["AAPL"]}, {"tickers": ["NVDA"]})


# ---------------------------------------------------------------------------
# topics / sectors — case-folded substring per element
# ---------------------------------------------------------------------------

def test_topics_case_insensitive_match():
    assert matches_entities({"topics": ["etf"]}, {"topics": ["ETF"]})


def test_sectors_subset_semantics():
    assert matches_entities(
        {"sectors": ["technology", "healthcare"]},
        {"sectors": ["Technology"]},
    )


# ---------------------------------------------------------------------------
# amount / rate — within +/- 5%
# ---------------------------------------------------------------------------

def test_amount_within_5_percent_passes():
    assert matches_entities({"amount": 1050}, {"amount": 1000})  # +5%
    assert matches_entities({"amount": 950},  {"amount": 1000})  # -5%


def test_amount_outside_5_percent_fails():
    assert not matches_entities({"amount": 1100}, {"amount": 1000})  # +10%


def test_rate_within_5_percent_passes():
    # Use 0.083 (~3.75% above) instead of exactly +5% to avoid float-edge
    # arithmetic — the 5% boundary is exclusive (`> tolerance` returns
    # False) and 0.084 lands fractionally over due to FP representation.
    assert matches_entities({"rate": 0.083}, {"rate": 0.08})


# ---------------------------------------------------------------------------
# period_years — exact integer
# ---------------------------------------------------------------------------

def test_period_years_exact_match():
    assert matches_entities({"period_years": 20}, {"period_years": 20})


def test_period_years_off_by_one_fails():
    assert not matches_entities({"period_years": 19}, {"period_years": 20})


# ---------------------------------------------------------------------------
# currency — ISO 4217, case-insensitive
# ---------------------------------------------------------------------------

def test_currency_case_insensitive_match():
    assert matches_entities({"currency": "usd"}, {"currency": "USD"})


def test_currency_mismatch_fails():
    assert not matches_entities({"currency": "EUR"}, {"currency": "USD"})


# ---------------------------------------------------------------------------
# index — canonical name, spacing-tolerant
# ---------------------------------------------------------------------------

def test_index_spacing_tolerant():
    assert matches_entities({"index": "S&P500"}, {"index": "S&P 500"})
    assert matches_entities({"index": "S&P 500"}, {"index": "S&P500"})


def test_index_mismatch_fails():
    assert not matches_entities({"index": "FTSE 100"}, {"index": "S&P 500"})


# ---------------------------------------------------------------------------
# vocabulary tokens — case-insensitive
# ---------------------------------------------------------------------------

def test_action_token_case_insensitive():
    assert matches_entities({"action": "BUY"}, {"action": "buy"})


def test_goal_token_case_insensitive():
    assert matches_entities({"goal": "Retirement"}, {"goal": "retirement"})


def test_frequency_token_case_insensitive():
    assert matches_entities({"frequency": "MONTHLY"}, {"frequency": "monthly"})


def test_horizon_token_case_insensitive():
    assert matches_entities({"horizon": "5_YEARS"}, {"horizon": "5_years"})


def test_time_period_token_case_insensitive():
    assert matches_entities({"time_period": "TODAY"}, {"time_period": "today"})


# ---------------------------------------------------------------------------
# subset semantics + missing-required-field returns False
# ---------------------------------------------------------------------------

def test_extra_actual_fields_are_allowed():
    assert matches_entities(
        {"tickers": ["AAPL"], "amount": 1000, "currency": "USD"},
        {"tickers": ["AAPL"]},
    )


def test_missing_expected_field_fails():
    assert not matches_entities({"tickers": ["AAPL"]}, {"action": "buy"})


def test_empty_expected_passes_anything():
    assert matches_entities({"tickers": ["AAPL"]}, {})
    assert matches_entities({}, {})
