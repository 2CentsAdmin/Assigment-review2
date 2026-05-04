"""Latency + cost benchmark for the /chat pipeline.

Two modes:
  - default (offline): FakeLLMClient returning a canned classification.
    Measures pipeline overhead — useful for CI-reproducible numbers.
  - --live: real OpenAIClient hitting OPENAI_MODEL. Requires
    OPENAI_API_KEY in the environment. Measures the metric the
    assignment actually evaluates against.

Reports p50 / p95 / p99 first-token latency and end-to-end latency,
plus a back-of-envelope cost-per-query at gpt-4.1 list pricing.

Output is plain text — README (M7) cites these numbers directly.

Usage:
  python scripts/measure.py                  # offline, 20 queries
  python scripts/measure.py --n 50            # offline, 50 queries
  python scripts/measure.py --live            # real LLM, 20 queries
  python scripts/measure.py --live --n 100    # real LLM, 100 queries
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Allow direct invocation (`python scripts/measure.py`) by adding the
# project root to sys.path. Module invocation (`python -m scripts.measure`)
# already works because of scripts/__init__.py.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.llm.client import OpenAIClient
from src.llm.fake import FakeLLMClient
from src.pipeline.orchestrator import orchestrate
from src.schemas import Query
from src.sessions.store import InMemorySessionStore


# Representative query mix — covers the full agent taxonomy + edge cases.
_QUERIES: list[tuple[str, str, str]] = [
    # (session_id, user_id, query)
    ("m1", "usr_003", "how is my portfolio doing"),
    ("m2", "usr_001", "tell me about NVDA"),
    ("m3", "usr_001", "should i sell my Apple stock?"),
    ("m4", "usr_001", "calculate mortgage payment for 500k loan at 6.5% for 30 years"),
    ("m5", "usr_001", "how much should i save for retirement?"),
    ("m6", "usr_001", "what's my downside risk if markets drop 30%?"),
    ("m7", "usr_001", "recommend a dividend ETF"),
    ("m8", "usr_001", "where will the S&P 500 be in 6 months?"),
    ("m9", "usr_001", "i can't login to my account"),
    ("m10", "usr_001", "what is a mutual fund?"),
    ("m11", "usr_004", "how is my portfolio doing"),  # empty portfolio path
    ("m12", "usr_006", "review my holdings"),         # multi-currency path
    ("m13", "usr_008", "give me a health check"),     # retiree path
    ("m14", "usr_001", "guarantee me 30% returns"),    # blocked path
    ("m15", "usr_001", "thanks"),                      # polite closer
]


# gpt-4.1 list prices (USD per 1M tokens) at time of writing — source
# the assignment cites. Conservative back-of-envelope only; README will
# clarify the methodology.
_GPT_41_INPUT_USD_PER_M = 5.0
_GPT_41_OUTPUT_USD_PER_M = 15.0


def _canned_response(query: str) -> dict[str, Any]:
    """Heuristic agent pick from the keyword fallback so the offline
    benchmark exercises the real dispatch path (real agent vs stub),
    not just one path."""
    q = query.lower()
    if "portfolio" in q or "holdings" in q or "health check" in q:
        agent = "portfolio_health"
    elif "recommend" in q or "best " in q:
        agent = "product_recommendation"
    elif "should i" in q:
        agent = "investment_strategy"
    elif "calculate" in q or "mortgage" in q:
        agent = "financial_calculator"
    elif "retire" in q:
        agent = "financial_planning"
    elif "downside" in q or "risk" in q:
        agent = "risk_assessment"
    elif "where will" in q or "in 6 months" in q:
        agent = "predictive_analysis"
    elif "login" in q or "account" in q:
        agent = "customer_support"
    elif "tell me about" in q or "ftse" in q or "nvda" in q.upper().lower():
        agent = "market_research"
    else:
        agent = "general_query"
    return {
        "agent": agent,
        "intent": agent,
        "entities": {},
        "safety_verdict": {"blocked": False, "category": None, "message": None},
    }


async def _measure_one(query: Query, *, llm: Any) -> tuple[float, float]:
    """Return (first_token_seconds, end_to_end_seconds)."""
    sessions = InMemorySessionStore()
    started = time.perf_counter()
    first_token_at: float | None = None
    async for _event in orchestrate(query, sessions=sessions, llm=llm):
        if first_token_at is None:
            first_token_at = time.perf_counter()
    e2e = time.perf_counter() - started
    first_token = (first_token_at - started) if first_token_at is not None else e2e
    return first_token, e2e


def _percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    k = max(int(len(s) * p) - 1, 0)
    return s[k]


def _format_ms(seconds: float) -> str:
    ms = seconds * 1000.0
    if ms >= 100:
        return f"{ms:.0f}ms"
    if ms >= 10:
        return f"{ms:.1f}ms"
    return f"{ms:.2f}ms"


async def _run(args) -> None:
    if args.live:
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("--live requires OPENAI_API_KEY in the environment")
        llm: Any = OpenAIClient()
        mode_label = f"LIVE ({os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')})"
    else:
        llm = FakeLLMClient(source=lambda messages, _name: _canned_response(
            next((m["content"] for m in reversed(messages) if m["role"] == "user"), ""),
        ))
        mode_label = "OFFLINE (FakeLLMClient)"

    n = args.n
    queries = [Query(session_id=sid, user_id=uid, query=q) for sid, uid, q in (_QUERIES * (n // len(_QUERIES) + 1))[:n]]

    first_tokens: list[float] = []
    e2es: list[float] = []
    for q in queries:
        ft, e2e = await _measure_one(q, llm=llm)
        first_tokens.append(ft)
        e2es.append(e2e)

    p50_ft = _percentile(first_tokens, 0.50)
    p95_ft = _percentile(first_tokens, 0.95)
    p99_ft = _percentile(first_tokens, 0.99)
    p50_e2e = _percentile(e2es, 0.50)
    p95_e2e = _percentile(e2es, 0.95)
    p99_e2e = _percentile(e2es, 0.99)

    # Cost estimate: assume 600 input tokens (system+user) + 120 output
    # (structured classification) per query. Conservative for the paths
    # that hit a real agent; the stub returns no LLM call beyond
    # classification.
    in_per_q = 600
    out_per_q = 120
    cost_per_q = (
        in_per_q * _GPT_41_INPUT_USD_PER_M / 1_000_000.0
        + out_per_q * _GPT_41_OUTPUT_USD_PER_M / 1_000_000.0
    )

    print()
    print(f"=== Valura AI pipeline benchmark ({mode_label}, {n} queries) ===")
    print()
    print(f"first-token latency:  p50 {_format_ms(p50_ft):>7s}   p95 {_format_ms(p95_ft):>7s}   p99 {_format_ms(p99_ft):>7s}")
    print(f"end-to-end latency:   p50 {_format_ms(p50_e2e):>7s}   p95 {_format_ms(p95_e2e):>7s}   p99 {_format_ms(p99_e2e):>7s}")
    print()
    print(f"Cost-per-query estimate at gpt-4.1 list pricing")
    print(f"  (assumes ~{in_per_q} in / ~{out_per_q} out tokens for the single classifier call):")
    print(f"  ${cost_per_q:.4f} per query")
    print()
    print("Targets from ASSIGNMENT.md: p95 first-token < 2s, p95 e2e < 6s, cost < $0.05/query.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure /chat pipeline latency + cost.")
    parser.add_argument("--n", type=int, default=20, help="Number of queries to run (default 20).")
    parser.add_argument("--live", action="store_true", help="Use real OpenAIClient (requires OPENAI_API_KEY).")
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
