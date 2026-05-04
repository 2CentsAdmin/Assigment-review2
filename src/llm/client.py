"""LLM client abstraction.

Every component that calls an LLM depends on the `LLMClient` Protocol, never
on `openai` directly. Tests inject `FakeLLMClient`; production injects
`OpenAIClient`. CI must run with no `OPENAI_API_KEY`, so the OpenAI SDK is
imported lazily inside the implementation.
"""
from __future__ import annotations

from typing import Any, Protocol


class LLMClient(Protocol):
    """Single-method contract: take messages + a JSON schema, return a dict."""

    def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        schema_name: str = "response",
    ) -> dict[str, Any]: ...


class OpenAIClient:
    """Production implementation backed by the OpenAI structured-outputs API."""

    def __init__(self, *, api_key: str | None = None, model: str | None = None):
        from src.config import settings

        self._api_key = api_key or settings.openai_api_key
        self._model = model or settings.openai_model
        self._client = None  # lazy

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Inject a FakeLLMClient in tests "
                "or set the env var in production."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=self._api_key)
        return self._client

    def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        schema_name: str = "response",
    ) -> dict[str, Any]:
        import json

        client = self._ensure_client()
        response = client.chat.completions.create(
            model=self._model,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema,
                    "strict": True,
                },
            },
        )
        return json.loads(response.choices[0].message.content)
