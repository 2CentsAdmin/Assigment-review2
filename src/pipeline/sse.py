"""SSE event helpers for the orchestrator.

`sse-starlette.EventSourceResponse` accepts an async iterable of dicts
shaped `{"event": str, "data": str}` (data must be a string — JSON
encoded if structured). These helpers keep the orchestrator readable.
"""
from __future__ import annotations

import json
from typing import Any


def format_event(event_name: str, data: dict[str, Any]) -> dict[str, str]:
    """Build one SSE message for sse-starlette to emit on the wire."""
    return {"event": event_name, "data": json.dumps(data)}


def error_event(message: str, error_type: str = "PipelineError") -> dict[str, str]:
    """Structured SSE error event — never a stack trace, never a 500."""
    return format_event("error", {"error": message, "type": error_type})


def done_event() -> dict[str, str]:
    """Terminal event the client uses to know the stream is complete."""
    return format_event("done", {})
