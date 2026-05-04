"""Test-only LLM client. CI must run without `OPENAI_API_KEY`, so every test
that exercises classifier / agent code injects this instead of `OpenAIClient`.

Two construction modes:
  - dict: substring -> response. The first prompt that contains a key wins.
  - callable: receives the messages list + schema_name, returns a response.
"""
from __future__ import annotations

from typing import Any, Callable, Union

ResponseSource = Union[
    dict[str, dict[str, Any]],
    Callable[[list[dict[str, str]], str], dict[str, Any]],
]


class FakeLLMClient:
    def __init__(self, source: ResponseSource | None = None, *, default: dict[str, Any] | None = None):
        self._source = source if source is not None else {}
        self._default = default
        self.calls: list[dict[str, Any]] = []

    def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        schema_name: str = "response",
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "schema_name": schema_name})

        if callable(self._source):
            return self._source(messages, schema_name)

        if isinstance(self._source, dict):
            joined = " ".join(m.get("content", "") for m in messages).lower()
            for needle, response in self._source.items():
                if needle.lower() in joined:
                    return response

        if self._default is not None:
            return self._default

        raise LookupError(
            f"FakeLLMClient: no canned response matched. "
            f"Messages joined snippet: {joined[:200] if isinstance(self._source, dict) else '(callable)'}"
        )
