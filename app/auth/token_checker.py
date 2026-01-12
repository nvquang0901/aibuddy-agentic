"""
Token Checker
JWT token verification for protected endpoints
Ported from original token_checker.py
"""
import jwt
from fastapi import Header, HTTPException

from .config import get_auth_config


def verify_token(authorization: str = Header(...)) -> dict:
    """
    Get JWT from header Authorization: Bearer <token>
    Decode and verify with PyJWT

    Args:
        authorization: Authorization header value

    Returns:
        Decoded JWT payload

    Raises:
        HTTPException: 401 for authentication failures
    """
    config = get_auth_config()

    # Check if auth is disabled
    if not config.jwt_enabled:
        return {"sub": "anonymous", "auth_disabled": True}

    # Validate header format
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Invalid authorization header format"
        )

    token = authorization.split(" ")[1]

    try:
        payload = jwt.decode(
            token,
            config.jwt_secret,
            algorithms=[config.jwt_algorithm]
        )
        return payload

    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")

    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

    except Exception as e:
        raise HTTPException(
            status_code=401,
            detail="Authentication failed"
        )
