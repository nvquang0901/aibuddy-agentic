"""
Lifecycle management module for AI Buddy Agentic.

This module provides:
- Application lifespan management
- Resource context managers
- Graceful shutdown handling

Usage:
    from core.lifecycle import app_lifespan

    app = FastAPI(lifespan=app_lifespan)
"""

from core.lifecycle.lifespan import app_lifespan, create_app_lifespan
from core.lifecycle.resources import (
    HTTPClientResource,
    RedisResource,
    DatabaseResource,
)

__all__ = [
    "app_lifespan",
    "create_app_lifespan",
    "HTTPClientResource",
    "RedisResource",
    "DatabaseResource",
]
