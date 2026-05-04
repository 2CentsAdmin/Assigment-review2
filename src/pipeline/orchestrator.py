"""Async pipeline orchestrator.

Sequence per request:
  1. Safety guard (sync, < 10ms) -> emit `safety_verdict`.
     If blocked, emit `done` and return — classifier never runs.
  2. Load user from fixtures (or emit `error` + `done` if unknown user).
  3. Classifier (sync but possibly slow LLM call -> wrap in
     asyncio.to_thread). Emit `classification`.
  4. Dispatch to agent (real or stub) via asyncio.to_thread. Emit
     `agent_response`.
  5. Append turn to the session store.
  6. Emit `done`.

The whole thing is wrapped in `asyncio.timeout(timeout)` and a try/except
that converts any failure into an `error` + `done` SSE pair instead of
propagating to the HTTP layer. ASSIGNMENT.md requires structured SSE
errors, never stack traces.

Per ASSIGNMENT.md "Safety Precedence":
  - The safety guard runs first. If it blocks, the classifier doesn't run.
  - The classifier's safety_verdict (already set to blocked=False in
    classify.py) is informational only.
"""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from src.classifier.classify import classify
from src.agents.registry import dispatch
from src.config import settings
from src.pipeline.sse import done_event, error_event, format_event
from src.safety.guard import check
from src.schemas import Query
from src.sessions.store import InMemorySessionStore
from src.users import load_user_by_id


async def _orchestrate_inner(
    query: Query,
    *,
    sessions: InMemorySessionStore,
    llm: Any,
) -> AsyncIterator[dict[str, str]]:
    # 1. Safety guard
    verdict = check(query.query)
    yield format_event("safety_verdict", verdict.model_dump())
    if verdict.blocked:
        yield done_event()
        return

    # 2. Load user
    user = load_user_by_id(query.user_id)
    if user is None:
        yield error_event(f"unknown user_id: {query.user_id!r}", "UserNotFound")
        yield done_event()
        return

    # 3. Classifier
    history = sessions.get_recent(query.session_id)
    classification = await asyncio.to_thread(
        classify, query.query, history=history, user=user, llm=llm
    )
    yield format_event("classification", classification.model_dump())

    # 4. Dispatch to agent
    response = await asyncio.to_thread(dispatch, classification, user, llm=llm)
    yield format_event("agent_response", response)

    # 5. Persist turn
    sessions.append(query.session_id, query.query)

    # 6. Done
    yield done_event()


async def orchestrate(
    query: Query,
    *,
    sessions: InMemorySessionStore,
    llm: Any,
    timeout: float | None = None,
) -> AsyncIterator[dict[str, str]]:
    """Public entry. Wraps the inner generator with a hard timeout and
    a structured-error fallback so the HTTP layer never sees an
    exception."""
    timeout = timeout if timeout is not None else settings.pipeline_timeout_seconds

    try:
        async with asyncio.timeout(timeout):
            async for event in _orchestrate_inner(query, sessions=sessions, llm=llm):
                yield event
    except asyncio.TimeoutError:
        yield error_event(
            f"pipeline exceeded {timeout}s timeout", "TimeoutError"
        )
        yield done_event()
    except Exception as exc:  # last-resort safety net
        yield error_event(str(exc) or repr(exc), type(exc).__name__)
        yield done_event()
