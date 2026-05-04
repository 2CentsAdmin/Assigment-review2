"""FastAPI application — single SSE endpoint POST /chat.

Wires the pipeline together:
  - Safety guard (sync) -> classifier (LLM) -> agent (real or stub) -> SSE
  - Streaming via sse-starlette's EventSourceResponse — the only response
    mode per ASSIGNMENT.md ("No JSON fallback path").
  - The LLM client is FastAPI-DI-injected so tests can override it with
    FakeLLMClient via app.dependency_overrides.

Run locally:
    uvicorn src.app:app --reload
    curl -N -X POST http://localhost:8000/chat \\
      -H 'Content-Type: application/json' \\
      -d '{"session_id":"s1","user_id":"usr_003","query":"how is my portfolio doing"}'
"""
from __future__ import annotations

from fastapi import Depends, FastAPI
from sse_starlette.sse import EventSourceResponse

from src.llm.client import LLMClient, OpenAIClient
from src.pipeline.orchestrator import orchestrate
from src.schemas import Query
from src.sessions.store import sessions

app = FastAPI(
    title="Valura AI Co-Investor",
    description="AI agent ecosystem helping novice investors build, monitor, grow, and protect their portfolio.",
    version="0.1.0",
)


def get_llm_client() -> LLMClient:
    """Dependency: production wiring uses the real OpenAI client.
    Tests override via app.dependency_overrides[get_llm_client] = ..."""
    return OpenAIClient()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness probe — no LLM, no I/O."""
    return {"status": "ok"}


@app.post("/chat")
async def chat(
    query: Query,
    llm: LLMClient = Depends(get_llm_client),
) -> EventSourceResponse:
    """Run one user query through the full pipeline and stream the result.

    Always returns an SSE stream. Errors and blocked queries surface as
    structured SSE events (`error`, `safety_verdict`) — never HTTP 500
    or 4xx. This matches the assignment's "SSE is the only response mode"
    constraint.
    """
    return EventSourceResponse(
        orchestrate(query, sessions=sessions, llm=llm),
        media_type="text/event-stream",
    )
