"""
Authentication module for AI Buddy Agentic
Provides JWT token verification for protected endpoints
"""

from .config import AuthConfig, get_auth_config
from .token_checker import verify_token
from .dependencies import optional_verify_token

__all__ = [
    "AuthConfig",
    "get_auth_config",
    "verify_token",
    "optional_verify_token",
]
