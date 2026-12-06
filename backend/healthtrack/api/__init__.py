"""API router package and shared process-local rate limiter."""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

# Note: In-memory storage is process-local; multi-worker deployments require an external store.
limiter = Limiter(key_func=get_remote_address)

_predict_rate_limit: str = "30/minute"


def set_predict_rate_limit(rate_limit: str) -> None:
    """Update the active rate-limit expression configured at app startup."""
    global _predict_rate_limit
    _predict_rate_limit = rate_limit


def get_predict_rate_limit() -> str:
    """Return the active prediction rate-limit string for SlowAPI."""
    return _predict_rate_limit
