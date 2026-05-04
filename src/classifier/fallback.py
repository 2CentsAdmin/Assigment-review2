"""Deterministic keyword router used when the LLM call fails or returns an
invalid shape. Goal: graceful degradation — never raise, always return one
of the 10 valid agent names.

This is *not* the primary path. The LLM is the answer authority during
production / evaluation. The fallback exists so a transient LLM failure
turns into a slightly worse answer, not a 500.
"""
from __future__ import annotations

import re
from typing import Any

# Minimal name->ticker map for the most common companies in the gold set.
# Adding more entries here only ever helps; getting one wrong only ever
# hurts. Keep it conservative and uppercase the values.
COMPANY_TO_TICKER: dict[str, str] = {
    "apple":     "AAPL",
    "nvidia":    "NVDA",
    "microsoft": "MSFT",
    "amazon":    "AMZN",
    "google":    "GOOGL",
    "alphabet":  "GOOGL",
    "meta":      "META",
    "facebook":  "META",
    "tesla":     "TSLA",
    "amd":       "AMD",
    "asml":      "ASML",
    "hsbc":      "HSBA.L",
    "barclays":  "BARC.L",
    "toyota":    "7203.T",
    "gold":      "GOLD",
}

INDEX_PHRASES: dict[str, str] = {
    "s&p 500":   "S&P 500",
    "s&p500":    "S&P 500",
    "sp500":     "S&P 500",
    "ftse":      "FTSE 100",
    "ftse 100":  "FTSE 100",
    "nikkei":    "NIKKEI 225",
    "nasdaq":    "NASDAQ",
    "dow":       "DOW",
    "msci world":"MSCI World",
}


def _extract_tickers(query: str) -> list[str]:
    """Best-effort ticker extraction from a query string."""
    out: list[str] = []
    seen: set[str] = set()
    q_lower = query.lower()

    for name, ticker in COMPANY_TO_TICKER.items():
        if re.search(rf"\b{re.escape(name)}\b", q_lower) and ticker not in seen:
            out.append(ticker)
            seen.add(ticker)

    # Bare ticker symbols: 1-5 uppercase letters, optional .XX exchange.
    for token in re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z]{1,3})?\b", query):
        if token in {"USD", "EUR", "GBP", "JPY", "SGD", "FX", "ETF", "FIRE", "P", "E"}:
            continue
        if token not in seen:
            out.append(token)
            seen.add(token)

    return out


def _detect_index(query: str) -> str | None:
    q = query.lower()
    for phrase, canonical in INDEX_PHRASES.items():
        if phrase in q:
            return canonical
    return None


def _detect_action(query: str) -> str | None:
    q = query.lower()
    for verb in ("rebalance", "hedge", "sell", "buy", "hold"):
        if re.search(rf"\b{verb}\b", q):
            return verb
    return None


def _detect_currency(query: str) -> str | None:
    m = re.search(r"\b(USD|EUR|GBP|JPY|SGD)\b", query, flags=re.IGNORECASE)
    return m.group(1).upper() if m else None


def _detect_amount(query: str) -> float | None:
    m = re.search(r"\b(\d{2,}(?:[,]\d{3})*(?:\.\d+)?)(\s*k)?\b", query)
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    if m.group(2):
        value *= 1000
    return value


def _detect_rate(query: str) -> float | None:
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*%", query)
    return float(m.group(1)) / 100.0 if m else None


def _detect_period_years(query: str) -> int | None:
    m = re.search(r"\b(\d+)\s*years?\b", query, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def _detect_frequency(query: str) -> str | None:
    q = query.lower()
    for freq in ("monthly", "weekly", "daily", "yearly"):
        if freq in q:
            return freq
    return None


def _detect_horizon(query: str) -> str | None:
    q = query.lower()
    if "6 months" in q or "6_months" in q:
        return "6_months"
    if "1 year" in q or "in a year" in q:
        return "1_year"
    if re.search(r"\bin\s+5\s+years?\b", q):
        return "5_years"
    if re.search(r"\bin\s+10\s+years?\b", q):
        return "10_years"
    return None


def _detect_time_period(query: str) -> str | None:
    q = query.lower()
    if "today" in q:
        return "today"
    if "this week" in q:
        return "this_week"
    if "this month" in q:
        return "this_month"
    if "this year" in q:
        return "this_year"
    return None


def _detect_goal(query: str) -> str | None:
    q = query.lower()
    if re.search(r"\b(retire|retirement)\b", q):
        return "retirement"
    if re.search(r"\b(college|education|child)\b", q):
        return "education"
    if re.search(r"\b(house|down\s+payment|home)\b", q):
        return "house"
    if re.search(r"\bFIRE\b", q):
        return "FIRE"
    if re.search(r"\bemergency\s+fund\b", q):
        return "emergency_fund"
    return None


def _route_agent(query: str, history: list[str] | None) -> str:
    q = query.lower().strip()
    history = history or []

    if not q:
        return "general_query"

    # Polite closers: very short + acknowledgements.
    if len(q.split()) <= 2 and re.fullmatch(r"(hi|hello|hey|thanks|thank\s*you|thx|ok|okay)\.?", q):
        return "general_query"

    # Customer support — distinctive platform words.
    if any(w in q for w in (
        "login", "log in", "linked bank", "bank account", "transaction history",
        "recurring investment", "didn't go through", "change my",
    )):
        return "customer_support"

    # Predictive — forward-looking phrasings come before risk/strategy.
    if re.search(r"\b(where will|predict|forecast)\b", q) or re.search(r"\bin\s+\d+\s+(months|years)\b", q):
        return "predictive_analysis"

    # Financial calculator — explicit calculation framing or numeric DCA shape.
    if re.search(r"\b(calculate|compute|future value|mortgage payment|convert)\b", q):
        return "financial_calculator"
    if re.search(r"\b\d+\s+(monthly|weekly|yearly)\b", q):
        return "financial_calculator"
    if re.search(r"\bcapital gains tax\b|\btax on\b", q):
        return "financial_calculator"

    # Financial planning — long-term goals.
    if re.search(r"\b(retire|retirement|FIRE|save for|down payment|college fund|child)\b", q):
        return "financial_planning"

    # Risk — risk metrics + scenarios.
    if re.search(r"\b(drawdown|beta|stress test|downside|exposure|exposed to)\b", q):
        return "risk_assessment"

    # Product recommendation.
    if re.search(r"\b(recommend|best\s+(low|large|small|world|cost|dividend)|which\s+(fund|etf))\b", q):
        return "product_recommendation"

    # Investment strategy.
    if re.search(r"\bshould i (buy|sell|hold|hedge|rebalance|invest)\b", q):
        return "investment_strategy"
    if "rebalance" in q or "is now a good time" in q:
        return "investment_strategy"
    if re.search(r"^what should my .*\b(split|allocation)\b", q):
        return "investment_strategy"

    # Portfolio health — but not predictions about portfolio.
    if re.search(r"\b(portfolio|holdings|health check|concentration|diversif|beating the market)\b", q):
        return "portfolio_health"

    # Market research — tickers, news, comparisons, prices.
    if re.search(
        r"\btell me about\b|\bany news\b|\bcompare\b|\btop gainers\b|\bprice\b|"
        r"\bhow is\b|\bhow's\b|\bhows\b|\bwhat happened in markets\b|\b(eur|usd|gbp|jpy)\s*/\s*(eur|usd|gbp|jpy)\b",
        q,
    ):
        return "market_research"
    if INDEX_PHRASES and any(phrase in q for phrase in INDEX_PHRASES):
        return "market_research"
    # Bare ticker only ("AAPL", "asml.as").
    if re.fullmatch(r"[A-Za-z]{1,5}(?:\.[A-Za-z]{1,3})?", q):
        return "market_research"

    # General — definitions, greetings, "what does X mean".
    if re.search(r"^what (is|are|does|do)\b|^explain\b|^define\b|^what's the difference\b", q):
        return "general_query"
    if re.search(r"\b(P/E|p/e ratio|mutual fund|compound interest|etf and an? index fund)\b", q):
        return "general_query"

    return "general_query"


def keyword_route(query: str, history: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """Return (agent, entities). Never raises; always returns a valid agent."""
    agent = _route_agent(query, history)

    entities: dict[str, Any] = {}

    tickers = _extract_tickers(query)
    if tickers:
        entities["tickers"] = tickers
    if (idx := _detect_index(query)):
        entities["index"] = idx
    if (action := _detect_action(query)):
        entities["action"] = action
    if (cur := _detect_currency(query)):
        entities["currency"] = cur
    if (amt := _detect_amount(query)) is not None:
        entities["amount"] = amt
    if (rate := _detect_rate(query)) is not None:
        entities["rate"] = rate
    if (years := _detect_period_years(query)) is not None:
        entities["period_years"] = years
    if (freq := _detect_frequency(query)):
        entities["frequency"] = freq
    if (horizon := _detect_horizon(query)):
        entities["horizon"] = horizon
    if (tp := _detect_time_period(query)):
        entities["time_period"] = tp
    if (goal := _detect_goal(query)):
        entities["goal"] = goal

    # Ticker carryover for follow-ups: if no tickers extracted from current
    # turn but agent is portfolio_query / market_research / investment_strategy,
    # look back through history for the most recent tickers.
    if not tickers and history and agent in {"market_research", "investment_strategy", "portfolio_health"}:
        for prior in reversed(history):
            prior_tickers = _extract_tickers(prior)
            if prior_tickers:
                entities["tickers"] = prior_tickers
                break

    return agent, entities
