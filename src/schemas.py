"""Pipeline-wide Pydantic models.

These are the contracts every component (safety, classifier, agents, HTTP
layer) speaks. Keep this file dependency-free — it must be importable in any
context, including tests with no LLM and no network.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Query(BaseModel):
    """A single inbound user query plus the session it belongs to."""

    session_id: str
    user_id: str
    query: str


class SafetyVerdict(BaseModel):
    """Output of the synchronous safety guard.

    `category` and `message` are populated only when `blocked` is True.
    """

    blocked: bool
    category: Optional[str] = None
    message: Optional[str] = None


class Classification(BaseModel):
    """Single LLM call's structured output: where to route + what we extracted."""

    agent: str
    intent: str
    entities: dict[str, Any] = Field(default_factory=dict)
    safety_verdict: SafetyVerdict = Field(
        default_factory=lambda: SafetyVerdict(blocked=False)
    )


class AgentResponse(BaseModel):
    """Response from any specialist agent (or stub).

    `payload` is agent-shaped (e.g. portfolio_health returns concentration_risk
    + observations + benchmark_comparison). `disclaimer` is always present.
    """

    agent: str
    payload: dict[str, Any]
    disclaimer: str


class SSEEvent(BaseModel):
    """Wire shape for a single Server-Sent Event the orchestrator yields."""

    event: str
    data: dict[str, Any]
