"""Stub-agent response.

Per ASSIGNMENT.md "Stub Contract for Unimplemented Agents":
the router must work even when the destination agent isn't built. The
stub returns a structured response that includes the classified intent,
extracted entities, the agent that would have handled it, and a short
"not implemented" message — never an HTTP error.

One function for all 9 (currently 10, including portfolio_query)
unimplemented agents — same shape, agent name parameterized.
"""
from __future__ import annotations

from typing import Any

from src.agents.base import DISCLAIMER
from src.schemas import Classification


def stub_agent_response(agent_name: str, classification: Classification) -> dict[str, Any]:
    return {
        "agent": agent_name,
        "status": "not_implemented",
        "classification": {
            "intent": classification.intent,
            "entities": classification.entities,
        },
        "message": (
            f"The {agent_name} agent is part of the planned ecosystem but isn't "
            "implemented in this build. Your query was classified correctly and "
            "would be routed here once the agent ships. The Portfolio Health "
            "agent is the one fully-implemented specialist in this submission."
        ),
        "disclaimer": DISCLAIMER,
    }
