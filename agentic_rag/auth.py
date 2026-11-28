"""API-key authentication helpers (pure functions — no I/O, unit-tested).

The server enforces these in middleware (see middleware.py), not inside the
agent code: auth is a transport concern, the crew never sees credentials.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping

HEADER_NAME = "x-api-key"


def extract_api_key(headers: Mapping[str, str]) -> str:
    """Read the API key from request headers, case-insensitively."""
    for name, value in headers.items():
        if name.lower() == HEADER_NAME:
            return value.strip()
    return ""


def verify_api_key(provided: str, valid_keys: set[str]) -> bool:
    """Constant-time comparison against the configured key set.

    Returns False when no keys are configured: fail closed. (For local
    development, set API_KEY in .env — see .env.example.)
    """
    if not provided or not valid_keys:
        return False
    return any(hmac.compare_digest(provided, key) for key in valid_keys)
