"""FX conversion with offline fallback.

Live mode (yfinance): pull the {from}{to}=X pair, e.g. EURUSD=X.
Offline mode (CI / app_env=test / yfinance failure): use the static
fallback table below.

The fallback rates are NOT market data — they are deterministic
placeholders to keep CI tests reproducible. Production runs use yfinance.
README will document this tradeoff.
"""
from __future__ import annotations

import time

from src.config import settings

# Static rates: how many TARGET currency you get per 1 BASE currency.
# Keyed by (from_ccy, to_ccy). Populated only for the pairs used by
# fixtures/users/*.json — extend if a new currency appears.
#
# These approximate spring-2024 levels (EUR ~1.08, GBP ~1.27, JPY ~150,
# SGD ~1.35). They are intentionally rough — exact value doesn't matter
# for tests, consistency does.
_OFFLINE_RATES: dict[tuple[str, str], float] = {
    ("USD", "USD"): 1.0,
    ("EUR", "USD"): 1.08,
    ("GBP", "USD"): 1.27,
    ("JPY", "USD"): 1.0 / 150.0,
    ("SGD", "USD"): 1.0 / 1.35,
    ("USD", "EUR"): 1.0 / 1.08,
    ("USD", "GBP"): 1.0 / 1.27,
    ("USD", "JPY"): 150.0,
    ("USD", "SGD"): 1.35,
}

_FX_CACHE: dict[tuple[str, str], tuple[float, float]] = {}  # (from,to) -> (rate, ts)
_TTL_SECONDS = 600.0


def _live_mode_enabled() -> bool:
    """Belt-and-braces: detect pytest runs via PYTEST_CURRENT_TEST so
    tests stay offline even if yfinance later gets installed."""
    import os
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return settings.app_env != "test"


def _yf_rate(from_ccy: str, to_ccy: str) -> float | None:
    try:
        import yfinance as yf
        symbol = f"{from_ccy}{to_ccy}=X"
        hist = yf.Ticker(symbol).history(period="1d", auto_adjust=False)
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception:
        return None


def get_rate(from_ccy: str, to_ccy: str) -> float:
    """Return the multiplicative rate to convert FROM into TO.

    Falls back to the static table if live fetch fails. Same-currency is
    always 1.0 without a lookup.
    """
    from_ccy = from_ccy.upper()
    to_ccy = to_ccy.upper()
    if from_ccy == to_ccy:
        return 1.0

    now = time.time()
    if _live_mode_enabled():
        cached = _FX_CACHE.get((from_ccy, to_ccy))
        if cached and now - cached[1] < _TTL_SECONDS:
            return cached[0]
        rate = _yf_rate(from_ccy, to_ccy)
        if rate is not None:
            _FX_CACHE[(from_ccy, to_ccy)] = (rate, now)
            return rate

    fallback = _OFFLINE_RATES.get((from_ccy, to_ccy))
    if fallback is not None:
        return fallback
    # Last resort: try cross-rate via USD.
    via_usd = _OFFLINE_RATES.get((from_ccy, "USD"))
    from_usd = _OFFLINE_RATES.get(("USD", to_ccy))
    if via_usd is not None and from_usd is not None:
        return via_usd * from_usd
    # Unknown pair — return 1.0 rather than raise; callers can detect
    # zero-effect conversions if they care.
    return 1.0


def convert_to_base(amount: float, from_ccy: str, to_ccy: str) -> float:
    return amount * get_rate(from_ccy, to_ccy)
