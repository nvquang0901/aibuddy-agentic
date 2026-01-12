"""
FastAPI Dependencies for Authentication
Optional and conditional token verification
"""
from typing import Optional
from dataclasses import dataclass

from fastapi import Header, HTTPException, Depends

from .config import get_auth_config
from .token_checker import verify_token


@dataclass
class CurrentUser:
    """Current authenticated user."""
    id: str
    username: Optional[str] = None
    session_id: Optional[str] = None
    auth_disabled: bool = False

    @classmethod
    def from_payload(cls, payload: dict) -> "CurrentUser":
        """Create CurrentUser from JWT payload.

        Supports token structure from aibuddy-api:
        { user: { id, username }, sessionId, type: 'access' }
        """
        # Extract user info from nested structure (aibuddy-api format)
        user_data = payload.get("user", {})

        # Get user ID: try nested user.id first, then fallback to top-level fields
        user_id = (
            user_data.get("id") or  # aibuddy-api format: user.id
            payload.get("sub") or   # Standard JWT format
            payload.get("id") or    # Alternative format
            payload.get("user_id") or  # Another alternative
            "anonymous"
        )

        # Get username: try nested user.username first
        username = user_data.get("username") or payload.get("username")

        return cls(
            id=user_id,
            username=username,
            session_id=payload.get("sessionId"),
            auth_disabled=payload.get("auth_disabled", False),
        )


def optional_verify_token(
    authorization: Optional[str] = Header(None)
) -> Optional[dict]:
    """
    Optional token verification.
    Returns None if no token provided, but verifies if token is present.

    Args:
        authorization: Optional Authorization header value

    Returns:
        Decoded JWT payload or None if no token
    """
    config = get_auth_config()

    # If auth is disabled, return anonymous user
    if not config.jwt_enabled:
        return {"sub": "anonymous", "auth_disabled": True}

    # No token provided
    if not authorization:
        return None

    # Token provided, verify it
    return verify_token(authorization)


def get_current_user_optional(
    authorization: Optional[str] = Header(None)
) -> Optional[dict]:
    """
    Get current user from token if available.
    Alias for optional_verify_token.

    Args:
        authorization: Optional Authorization header value

    Returns:
        User payload or None
    """
    return optional_verify_token(authorization)


def get_current_user(
    authorization: str = Header(..., description="Bearer JWT token")
) -> CurrentUser:
    """
    Get current user from token (REQUIRED).
    Raises 401 if no token or invalid token.

    Args:
        authorization: Authorization header value (required)

    Returns:
        CurrentUser object

    Raises:
        HTTPException 401: If no token or invalid token
    """
    config = get_auth_config()

    # If auth is disabled, return anonymous user
    if not config.jwt_enabled:
        return CurrentUser(id="anonymous", auth_disabled=True)

    # Verify token (will raise 401 if invalid)
    payload = verify_token(authorization)

    return CurrentUser.from_payload(payload)


async def verify_session_ownership(
    session_id: str,
    current_user: CurrentUser,
    session_repo,  # Injected repository
) -> None:
    """
    Verify that the current user owns the session.

    Args:
        session_id: Session ID to verify
        current_user: Current authenticated user
        session_repo: Session repository instance

    Raises:
        HTTPException 404: If session not found
        HTTPException 403: If user doesn't own the session
    """
    session = await session_repo.get_session(session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail={"error": "Session not found", "sessionId": session_id}
        )

    if session.user_id != current_user.id:
        raise HTTPException(
            status_code=403,
            detail={"error": "Access denied", "sessionId": session_id}
        )
