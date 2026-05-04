"""Agent registry + dispatch.

Maps an agent name (from the classifier output) to a callable that
produces the response dict. The one fully-implemented agent is
`portfolio_health`; everything else routes to `stub_agent_response`.

`portfolio_query` (the 11th name, surfaced by the follow_up_session
fixture) routes to the stub like the other unimplemented agents — it's
a position-specific lookup distinct from a holistic health check, so
mapping it to portfolio_health would be a partial fit. Documented in
README.

Adding a new specialist agent later is one entry in `_REAL_AGENTS`.
"""
from __future__ import annotations

from typing import Any, Callable

from src.agents.portfolio_health import run as portfolio_health_run
from src.agents.stubs import stub_agent_response
from src.classifier.prompt import AGENT_NAMES
from src.schemas import Classification

# Real handlers — call signature: (user: dict, *, llm) -> dict
_REAL_AGENTS: dict[str, Callable[..., dict[str, Any]]] = {
    "portfolio_health": portfolio_health_run,
}


def dispatch(
    classification: Classification,
    user: dict | None,
    *,
    llm: Any = None,
) -> dict[str, Any]:
    """Route a classification to the right agent and return its response.

    Real agents receive the user dict and the LLM client. Stubs only
    need the classification (they don't act on user data).
    """
    agent_name = classification.agent
    if agent_name not in AGENT_NAMES:
        # Defensive: classifier should never produce an unknown agent
        # because the LLM schema enums it, but if a fallback path returns
        # something unexpected, surface it as a stub rather than crashing.
        return stub_agent_response(agent_name, classification)

    handler = _REAL_AGENTS.get(agent_name)
    if handler is None:
        return stub_agent_response(agent_name, classification)

    response = handler(user or {}, llm=llm)
    # Inject `agent` for symmetry with the stub response shape — the
    # reference shape in ASSIGNMENT.md doesn't require it, but the SSE
    # event consumers benefit from a uniform top-level identifier.
    if isinstance(response, dict) and "agent" not in response:
        response = {"agent": agent_name, **response}
    return response
