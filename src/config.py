"""Runtime settings loaded from environment / .env.

`OPENAI_API_KEY` is intentionally Optional so the test suite can import this
module (and any module that depends on it) without a key set — CI requires it.
The OpenAI client checks for a real key at request time, not at import time.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    app_env: Literal["development", "production", "test"] = "development"

    pipeline_timeout_seconds: float = 30.0


settings = Settings()
