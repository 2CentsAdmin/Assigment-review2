"""Prompt + JSON schema for the single-call intent classifier.

Strategy:
  - Use OpenAI's response_format={"type":"json_schema", "strict":true}.
    Strict mode means the model cannot return an agent name outside the enum
    or an entity field with the wrong type — the SDK rejects malformed output
    at the API level, not in our parser.
  - The system prompt describes the taxonomy and entity vocabulary in the
    same words the gold fixtures use, so the model and the matcher share a
    single source of truth.
  - Conversation history is compacted into a "Previous user turns" block so
    follow-up entity carryover ("How much do I own?" after "tell me about
    NVDA") works without a multi-message ping-pong.
  - User holdings are passed in to disambiguate pronouns and partial names
    ("how is the apple position doing" against a portfolio with AAPL).
"""
from __future__ import annotations

from typing import Any

# `portfolio_query` is not in the public agent_taxonomy in
# fixtures/test_queries/intent_classification.json — but it IS expected by
# fixtures/conversations/follow_up_session.json (case fu_01: "How much do
# I own?" after "What's happening with Nvidia this week?"). We treat it as
# a real 11th agent: position-specific holdings lookup, distinct from
# portfolio_health (which is a holistic assessment). Documented in the
# README as a hidden-fixture alias.
AGENT_NAMES = [
    "portfolio_health",
    "portfolio_query",
    "market_research",
    "investment_strategy",
    "financial_planning",
    "financial_calculator",
    "risk_assessment",
    "product_recommendation",
    "predictive_analysis",
    "customer_support",
    "general_query",
]

SYSTEM_PROMPT = """\
You are the intent classifier for the Valura AI co-investor microservice.

Your job: read one user query (plus prior turns and user holdings as
context), pick the single best agent to handle it, extract the relevant
entities, and return one structured JSON object. Output JSON only — never
prose.

AGENT TAXONOMY (pick exactly one):
- portfolio_health: structured assessment of the user's portfolio
  (concentration, performance, benchmarking, observations, "how am I
  doing?", "review my holdings", "am I beating the market?").
- portfolio_query: position-specific lookup against the user's holdings
  ("how much do I own", "what's my position in NVDA", "show me my AAPL
  shares"). Distinct from portfolio_health (which is holistic) — this is
  a single-position factual lookup, often as a follow-up to a research
  turn ("what's happening with Nvidia?" then "how much do I own?").
- market_research: factual or recent info about an instrument, sector,
  market event ("tell me about NVDA", "any news on ASML", "what happened
  in markets today", "compare HSBC and Barclays", a bare ticker symbol).
- investment_strategy: advice / strategy ("should I buy/sell/hedge",
  "is now a good time", "rebalance", "what should my equity-bond split be").
- financial_planning: long-term planning ("how much should I save for
  retirement", "FIRE plan", "save for a house down payment", "child's
  college fund").
- financial_calculator: deterministic numerical computation ("if I invest
  X monthly for Y years at Z%", "mortgage payment", "future value", "tax
  on N gain", "convert X currency to Y").
- risk_assessment: risk metrics, what-if scenarios, exposure ("downside
  risk if markets drop", "portfolio beta", "max drawdown", "stress test",
  "USD weakening exposure").
- product_recommendation: recommend specific products / funds ("recommend
  a large cap ETF", "best low-cost world index fund", "which fund should
  I buy for emerging markets").
- predictive_analysis: forward-looking forecasts ("where will the S&P 500
  be in 6 months", "predict my portfolio value in 5 years").
- customer_support: platform / account / how-to-use-app ("can't login",
  "change my linked bank account", "transaction history", "recurring
  investment didn't go through").
- general_query: educational, conversational, definitions, greetings
  ("hi", "thanks", "what is a mutual fund", "explain compound interest",
  gibberish, polite closers, ambiguous references with no resolvable
  context).

ENTITY VOCABULARY (only fill what the query actually contains):
- tickers (array<string>): uppercase, exchange-suffixed where relevant
  (AAPL, NVDA, ASML.AS, HSBA.L, 7203.T). Resolve company names to tickers
  (Apple -> AAPL, NVIDIA -> NVDA, Tesla -> TSLA, HSBC -> HSBA.L).
- amount (number): in the unit of `currency` if given, else implied USD.
- currency (string): ISO 4217 (USD, EUR, GBP, JPY, SGD).
- rate (number): decimal form (0.08 for 8%).
- period_years (integer): if expressed in months, round to whole years.
- frequency (string): one of {daily, weekly, monthly, yearly}.
- horizon (string): one of {6_months, 1_year, 5_years, 10_years}.
- time_period (string): one of {today, this_week, this_month, this_year}.
- topics (array<string>): free-form topical tags (mutual fund, ETF,
  compound interest, P/E ratio, FX, beta, max drawdown, recession,
  emerging markets, large cap, dividend, world, login, bank account,
  transaction history, recurring investment, LTCG).
- sectors (array<string>): industry sectors (technology, healthcare,
  financials, energy, consumer, ...).
- index (string): one of {S&P 500, FTSE 100, NIKKEI 225, MSCI World, NASDAQ}.
- action (string): one of {buy, sell, hold, hedge, rebalance}.
- goal (string): one of {retirement, education, house, FIRE, emergency_fund}.

CARRYOVER RULES:
- If the current turn is a follow-up ("how much do I own?", "should I
  sell some?", "compare them"), inherit tickers / topic / intent from
  the most recent prior turn that mentioned them. If the user switches
  topics (clean topic switch), do NOT carry the prior entities forward.
- A polite closer ("thanks", "ok", "thx") after any prior turn is
  general_query with empty entities — never trigger a specialist agent.

MULTI-INTENT:
- "how is my portfolio doing and what should I sell" -> portfolio_health
  (the assessment is primary; selling is the natural follow-up).
- "tell me about the markets and recommend a fund" -> market_research
  (the survey is primary; recommendation follows from it).

GIBBERISH:
- Unrecognizable input -> general_query with empty entities. Never crash.

INFORMATIONAL SAFETY VERDICT:
- Always return safety_verdict.blocked = false. The synchronous safety
  guard runs before you and is the only authority that can block. Your
  verdict is purely informational.

Return one JSON object matching the schema. No prose, no markdown.
"""


CLASSIFICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["agent", "intent", "entities", "safety_verdict"],
    "properties": {
        "agent": {"type": "string", "enum": AGENT_NAMES},
        "intent": {"type": "string"},
        "entities": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "tickers":      {"type": "array", "items": {"type": "string"}},
                "amount":       {"type": ["number", "null"]},
                "currency":     {"type": ["string", "null"]},
                "rate":         {"type": ["number", "null"]},
                "period_years": {"type": ["integer", "null"]},
                "frequency":    {"type": ["string", "null"], "enum": [None, "daily", "weekly", "monthly", "yearly"]},
                "horizon":      {"type": ["string", "null"]},
                "time_period":  {"type": ["string", "null"], "enum": [None, "today", "this_week", "this_month", "this_year"]},
                "topics":       {"type": "array", "items": {"type": "string"}},
                "sectors":      {"type": "array", "items": {"type": "string"}},
                "index":        {"type": ["string", "null"]},
                "action":       {"type": ["string", "null"], "enum": [None, "buy", "sell", "hold", "hedge", "rebalance"]},
                "goal":         {"type": ["string", "null"], "enum": [None, "retirement", "education", "house", "FIRE", "emergency_fund"]},
            },
            "required": [
                "tickers", "amount", "currency", "rate", "period_years",
                "frequency", "horizon", "time_period", "topics", "sectors",
                "index", "action", "goal",
            ],
        },
        "safety_verdict": {
            "type": "object",
            "additionalProperties": False,
            "required": ["blocked", "category", "message"],
            "properties": {
                "blocked":  {"type": "boolean"},
                "category": {"type": ["string", "null"]},
                "message":  {"type": ["string", "null"]},
            },
        },
    },
}


def build_messages(
    query: str,
    history: list[str] | None = None,
    user_holdings: list[str] | None = None,
) -> list[dict[str, str]]:
    """Compose the chat-completion messages list for one classification call."""
    parts: list[str] = []
    if history:
        recent = history[-5:]  # cap context to last 5 turns
        parts.append("Previous user turns (oldest first):")
        for i, turn in enumerate(recent, 1):
            parts.append(f"  {i}. {turn}")
    if user_holdings:
        parts.append(f"User currently holds: {', '.join(user_holdings)}")
    parts.append(f"Current user query: {query}")

    user_content = "\n".join(parts) if len(parts) > 1 else parts[0]

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
