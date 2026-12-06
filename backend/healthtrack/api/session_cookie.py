"""Signed anonymous session cookie helpers (HMAC-SHA256)."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time

from fastapi import Request, Response

from healthtrack.config import Settings

SESSION_COOKIE_NAME = "healthtrack_session"
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{24,64}$")


def _sign_payload(session_id: str, expires_at: int, secret: bytes) -> str:
    """Compute HMAC-SHA256 signature over session_id and expiration epoch."""
    message = f"{session_id}.{expires_at}".encode("ascii")
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def issue_signed_cookie_value(secret: bytes, ttl_seconds: int) -> tuple[str, str]:
    """Generate a fresh session ID and its signed cookie token."""
    session_id = secrets.token_urlsafe(24)
    expires_at = int(time.time()) + ttl_seconds
    sig = _sign_payload(session_id, expires_at, secret)
    return session_id, f"{session_id}.{expires_at}.{sig}"


def verify_signed_cookie_value(token: str | None, secret: bytes) -> str | None:
    """Verify signed session cookie token; return session_id if valid and unexpired."""
    if not token:
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    session_id, exp_raw, provided_sig = parts
    if not _SESSION_ID_PATTERN.fullmatch(session_id):
        return None
    try:
        expires_at = int(exp_raw)
    except ValueError:
        return None
    if expires_at < int(time.time()):
        return None
    expected_sig = _sign_payload(session_id, expires_at, secret)
    if not hmac.compare_digest(expected_sig, provided_sig):
        return None
    return session_id


def _should_use_secure_cookie(request: Request, settings: Settings) -> bool:
    """Determine whether the Secure cookie flag should be enabled."""
    if settings.cookie_secure is not None:
        return settings.cookie_secure
    forwarded_proto = request.headers.get("x-forwarded-proto", "").lower()
    if request.url.scheme == "https" or forwarded_proto == "https":
        return True
    hostname = (request.url.hostname or "").lower()
    return settings.environment == "production" and hostname not in {
        "localhost",
        "127.0.0.1",
        "testserver",
    }


def set_session_cookie(
    response: Response,
    request: Request,
    token: str,
    settings: Settings,
) -> None:
    """Attach the signed HttpOnly, SameSite=Lax session cookie to response."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.session_ttl_seconds,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_should_use_secure_cookie(request, settings),
    )


def get_valid_session_id(request: Request) -> str | None:
    """Return verified session ID from request cookie, or None if missing/invalid."""
    secret: bytes = request.app.state.session_secret_bytes
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_signed_cookie_value(token, secret)


def get_or_issue_session_id(request: Request, response: Response) -> str:
    """Return existing valid session ID or issue and attach a fresh signed cookie."""
    existing = get_valid_session_id(request)
    if existing is not None:
        return existing

    settings: Settings = request.app.state.settings
    secret: bytes = request.app.state.session_secret_bytes
    session_id, token = issue_signed_cookie_value(secret, settings.session_ttl_seconds)
    set_session_cookie(response, request, token, settings)
    return session_id
