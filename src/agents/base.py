"""Shared agent contract.

`DISCLAIMER` is the regulatory boilerplate every agent response must include.
It must contain the literal lowercase substring "not investment advice" — the
portfolio_health test asserts on it directly.
"""
from __future__ import annotations

from typing import Any

from src.schemas import AgentResponse

DISCLAIMER = (
    "This is not investment advice. Information provided is for educational "
    "purposes only and is not a recommendation to buy, sell, or hold any "
    "security. Consult a licensed financial advisor before making investment "
    "decisions."
)


def make_agent_response(agent: str, payload: dict[str, Any]) -> AgentResponse:
    """Wrap an agent's payload with the standard disclaimer."""
    return AgentResponse(agent=agent, payload=payload, disclaimer=DISCLAIMER)
