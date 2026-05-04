"""Pipeline timeout behaviour.

ASSIGNMENT.md: "The pipeline enforces a sane timeout — pick a number
and defend it." We picked 30 s in production (~5x the p95 e2e target);
this test exercises the timeout machinery itself with a much shorter
budget so it runs fast.

A slow LLM (5 s blocking call) is injected; the pipeline is given a
0.1 s budget. The orchestrator must produce safety_verdict (the safety
guard runs first and is fast), then convert the timeout into a
structured `error` event with `type=TimeoutError`, then `done`. No hang,
no exception propagation.
"""
from __future__ import annotations

import json
import time

import pytest

from src.pipeline.orchestrator import orchestrate
from src.schemas import Query
from src.sessions.store import InMemorySessionStore


class _SlowLLM:
    """Blocking LLMClient — simulates an unresponsive upstream."""

    def complete_structured(self, **_kwargs):
        time.sleep(5.0)
        return {
            "agent": "general_query",
            "intent": "general_query",
            "entities": {},
            "safety_verdict": {"blocked": False, "category": None, "message": None},
        }


@pytest.mark.asyncio
async def test_pipeline_timeout_emits_structured_error_event():
    sessions = InMemorySessionStore()
    query = Query(session_id="t1", user_id="usr_001", query="how is my portfolio doing")

    started = time.perf_counter()
    events: list[dict] = []
    async for event in orchestrate(query, sessions=sessions, llm=_SlowLLM(), timeout=0.1):
        events.append(event)
    elapsed = time.perf_counter() - started

    # Must finish well under the 5s blocking call — proves the timeout fired.
    assert elapsed < 2.0, f"orchestrator did not honour timeout: {elapsed:.3f}s"

    names = [e["event"] for e in events]
    assert names[0] == "safety_verdict", names
    assert "error" in names, names
    assert names[-1] == "done", names

    error_event = next(e for e in events if e["event"] == "error")
    payload = json.loads(error_event["data"])
    assert payload["type"] == "TimeoutError"
    assert "timeout" in payload["error"].lower()
