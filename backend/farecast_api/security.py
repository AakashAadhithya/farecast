"""API key check for administrative endpoints.

Public endpoints (predict, feedback, zones, status) need no key. Endpoints that change
the system (queue or claim pipeline jobs, roll back the model, receive alerts) require
the shared key from the FARECAST_API_KEY environment variable, sent as either
``X-API-Key: <key>`` or ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import hmac

from fastapi import Request

from farecast_api.errors import UnauthorizedError


def require_api_key(request: Request) -> None:
    """FastAPI dependency: raise 401 unless the request carries the correct key."""
    expected = request.app.state.settings.api_key
    supplied = request.headers.get("X-API-Key", "")
    auth = request.headers.get("Authorization", "")
    if not supplied and auth.lower().startswith("bearer "):
        supplied = auth[7:].strip()
    # compare_digest takes the same time whether or not the keys match (no timing leak).
    if not supplied or not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise UnauthorizedError("A valid API key is required for this action")
