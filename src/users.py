"""User-fixture loader for the HTTP layer.

Tests use the conftest `load_user` fixture; the running app uses this
helper. Same JSON files (`fixtures/users/*.json`), just a different
caller. Loaded once at import time and cached in a module-level dict
keyed by user_id.
"""
from __future__ import annotations

import json
from pathlib import Path

_FIXTURES_USERS = Path(__file__).resolve().parent.parent / "fixtures" / "users"

_CACHE: dict[str, dict] | None = None


def _load_all() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not _FIXTURES_USERS.exists():
        return out
    for path in _FIXTURES_USERS.glob("*.json"):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        if "user_id" in user:
            out[user["user_id"]] = user
    return out


def load_user_by_id(user_id: str) -> dict | None:
    """Return the user dict by id, or None if not found."""
    global _CACHE
    if _CACHE is None:
        _CACHE = _load_all()
    return _CACHE.get(user_id)
