"""Price + benchmark data fetcher with offline fallback.

Live mode: yfinance. Offline mode (CI / `app_env=test` / yfinance failure):
returns the price proxy passed by the caller (typically the position's
avg_cost). Performance numbers in offline mode therefore degrade to 0%
returns, which is correct semantics ("we don't know the current price")
rather than a fake value.

The caller is responsible for supplying the offline fallback price — the
agent already has avg_cost; threading it down keeps `prices.py` from
needing to know anything about portfolios.
"""
from __future__ import annotations

import time
from typing import Iterable

from src.config import settings

_PRICE_CACHE: dict[str, tuple[float, float]] = {}  # ticker -> (price, fetched_at_ts)
_BENCHMARK_CACHE: dict[str, tuple[float, float]] = {}  # symbol -> (return_pct, fetched_at_ts)
_TTL_SECONDS = 600.0  # 10-minute cache


def _live_mode_enabled() -> bool:
    """Live yfinance calls are enabled outside the test environment.

    Belt-and-braces: also detect a pytest run via PYTEST_CURRENT_TEST so
    tests stay offline even if someone later installs yfinance and
    forgets to set APP_ENV=test.
    """
    import os
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return settings.app_env != "test"


def _yf_price(ticker: str) -> float | None:
    """Try fetching one price via yfinance. Returns None on any failure."""
    try:
        import yfinance as yf  # local import: optional dep
        info = yf.Ticker(ticker).history(period="1d", auto_adjust=False)
        if info.empty:
            return None
        return float(info["Close"].iloc[-1])
    except Exception:
        return None


def get_prices(
    tickers: Iterable[str],
    *,
    fallbacks: dict[str, float] | None = None,
) -> dict[str, float]:
    """Return current price per ticker.

    For each ticker:
      - Live mode + cache hit within TTL -> cached price
      - Live mode + cache miss -> attempt yfinance, cache result
      - Live mode + yfinance failure -> fallback (or skip if no fallback)
      - Offline mode -> fallback (or skip if no fallback)
    """
    fallbacks = fallbacks or {}
    now = time.time()
    out: dict[str, float] = {}

    for ticker in tickers:
        if _live_mode_enabled():
            cached = _PRICE_CACHE.get(ticker)
            if cached and now - cached[1] < _TTL_SECONDS:
                out[ticker] = cached[0]
                continue
            price = _yf_price(ticker)
            if price is not None:
                _PRICE_CACHE[ticker] = (price, now)
                out[ticker] = price
                continue
        if ticker in fallbacks:
            out[ticker] = fallbacks[ticker]

    return out


# Map preferred-benchmark labels to yfinance symbols.
BENCHMARK_SYMBOLS: dict[str, str] = {
    "S&P 500":    "^GSPC",
    "NASDAQ":     "^IXIC",
    "FTSE 100":   "^FTSE",
    "NIKKEI 225": "^N225",
    "MSCI World": "URTH",
    "QQQ":        "QQQ",
    "VTI":        "VTI",
}


def get_benchmark_return_pct(benchmark_label: str, period_days: int = 365) -> float | None:
    """Return the benchmark's percentage return over the period.

    Returns None when offline or yfinance fails — caller should mark the
    benchmark_comparison as unavailable rather than fabricate a number.
    """
    if not _live_mode_enabled():
        return None
    symbol = BENCHMARK_SYMBOLS.get(benchmark_label, benchmark_label)
    now = time.time()
    cached = _BENCHMARK_CACHE.get(symbol)
    if cached and now - cached[1] < _TTL_SECONDS:
        return cached[0]
    try:
        import yfinance as yf
        period = "1y" if period_days >= 300 else "6mo" if period_days >= 150 else "3mo"
        hist = yf.Ticker(symbol).history(period=period, auto_adjust=False)
        if hist.empty or len(hist) < 2:
            return None
        ret_pct = float((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1.0) * 100.0)
        _BENCHMARK_CACHE[symbol] = (ret_pct, now)
        return ret_pct
    except Exception:
        return None
