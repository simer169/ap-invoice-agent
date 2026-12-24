"""Demo auth: one shared API key in the X-API-Key header. Fails closed when no key is configured.

Good enough for a portfolio demo behind HTTPS; real users and roles come later. The key only
proves the caller is the dashboard: the acting user is sent in each decision and audited.
"""

import secrets

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from ap_agent.config import get_api_key

API_KEY_HEADER = "X-API-Key"

_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def expected_api_key() -> str | None:
    """The configured key (overridden in tests)."""
    return get_api_key()


def require_api_key(
    supplied: str | None = Security(_header),
    expected: str | None = Depends(expected_api_key),
) -> None:
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "API_KEY is not configured on the server"
        )
    if not supplied or not secrets.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "missing or invalid API key",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )
