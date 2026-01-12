"""
Shared utilities for MCP services.

This module provides common utilities used across MCP services:

- RateLimitConfig: Configuration for rate limiting from environment variables
- InMemoryRateLimiter: Simple in-memory sliding window rate limiter
- RateLimitMiddleware: FastAPI middleware for automatic rate limiting
- rate_limit_dependency: FastAPI dependency for per-endpoint rate limiting

Usage with middleware (recommended for most cases):
    from mcp.shared import RateLimitMiddleware
    app.add_middleware(RateLimitMiddleware)

Usage with dependency (for specific endpoints):
    from mcp.shared import rate_limit_dependency
    @app.post("/endpoint", dependencies=[Depends(rate_limit_dependency)])
    async def my_endpoint(): ...

Environment Variables:
    RATE_LIMIT_RPM: Requests per minute (default: 60)
    RATE_LIMIT_RPS: Requests per second / burst limit (default: 10)
    RATE_LIMIT_ENABLED: Enable/disable rate limiting (default: true)
    RATE_LIMIT_EXEMPT_PATHS: Comma-separated exempt paths (default: /health,/metrics)
"""
from .rate_limiter import (
    RateLimitConfig,
    InMemoryRateLimiter,
    RateLimitMiddleware,
    get_rate_limit_config,
    get_rate_limiter,
    rate_limit_dependency,
)

__all__ = [
    "RateLimitConfig",
    "InMemoryRateLimiter",
    "RateLimitMiddleware",
    "get_rate_limit_config",
    "get_rate_limiter",
    "rate_limit_dependency",
]
