"""API-key authentication dependency.

Clients authenticate by sending one of the following headers on every request:

    Authorization: Bearer <api_key>
    X-API-Key: <api_key>

If the application's settings.API_KEY is not configured, authentication is
disabled (dev mode). In production, set API_KEY in .env to a long random value.
"""

import hmac

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from rag_app.logger import get_logger

logger = get_logger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)


def get_api_key(
    request: Request,
    auth: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_api_key: str | None = Header(None, alias="X-API-Key"),
) -> str | None:
    """Validate an API key from the Authorization or X-API-Key header.

    Returns the validated key string, or None when auth is not configured.

    Raises:
        HTTPException 401: When API_KEY is configured but no valid key is provided.
    """
    app_settings = request.app.state.settings
    # Auth disabled when API_KEY is not set (local/dev convenience).
    if app_settings.API_KEY is None:
        return None

    expected_key = app_settings.API_KEY.get_secret_value()
    expected_key_bytes = expected_key.encode("utf-8")
    # Collect candidate keys from both supported header styles.
    candidates: list[str] = []
    if auth is not None and auth.credentials:
        candidates.append(auth.credentials)
    if x_api_key:
        candidates.append(x_api_key)

    if not candidates:
        logger.warning("Authentication failed: missing API key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Constant-time comparison to prevent timing attacks.
    if not any(
        hmac.compare_digest(candidate.encode("utf-8"), expected_key_bytes)
        for candidate in candidates
    ):
        logger.warning("Authentication failed: invalid API key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return expected_key
