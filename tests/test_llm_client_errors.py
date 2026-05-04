"""LLM client behaviour when the OPENAI_API_KEY is missing or wrong.

Per ASSIGNMENT.md the test suite must run without OPENAI_API_KEY in CI;
the OpenAIClient is therefore designed to fail at first request, NOT at
import or construction. This test file pins that behaviour so a future
refactor doesn't accidentally introduce eager validation that breaks CI.
"""
from __future__ import annotations

import pytest

from src.llm.client import LLMClient, OpenAIClient


def test_openai_client_constructs_without_key(monkeypatch):
    """Constructor must not raise even when no key is in the environment."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAIClient(api_key=None)
    # No exception expected; just that we got an object.
    assert client is not None


def test_openai_client_request_raises_actionable_error_without_key(monkeypatch):
    """First request without a key fails clearly, with guidance pointing
    to FakeLLMClient + env-var setup."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAIClient(api_key=None)

    with pytest.raises(RuntimeError) as exc_info:
        client.complete_structured(
            messages=[{"role": "user", "content": "hi"}],
            schema={"type": "object", "properties": {}, "required": []},
        )

    msg = str(exc_info.value)
    assert "OPENAI_API_KEY" in msg
    assert "FakeLLMClient" in msg or "test" in msg.lower()


def test_openai_client_satisfies_protocol():
    """Type-check guard: OpenAIClient must satisfy the LLMClient Protocol so
    DI substitution works in the FastAPI app."""
    client: LLMClient = OpenAIClient(api_key="sk-not-real")
    assert hasattr(client, "complete_structured")
