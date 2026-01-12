"""
Simple In-Memory Rate Limiter for MCP Services
Provides FastAPI middleware and dependency-based rate limiting.
"""
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
import structlog

logger = structlog.get_logger(__name__)


class RateLimitConfig(BaseSettings):
    """Rate limit configuration from environment."""

    # Default limits
    requests_per_minute: int = Field(
        default=60,
        validation_alias=AliasChoices("RATE_LIMIT_RPM", "rate_limit_rpm"),
        description="Default requests per minute"
    )
    requests_per_second: int = Field(
        default=10,
        validation_alias=AliasChoices("RATE_LIMIT_RPS", "rate_limit_rps"),
        description="Burst limit: requests per second"
    )

    # Enable/disable
    enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("RATE_LIMIT_ENABLED", "rate_limit_enabled"),
        description="Enable rate limiting"
    )

    # Identification
    use_user_id_header: bool = Field(
        default=True,
        validation_alias=AliasChoices("RATE_LIMIT_USE_USER_ID", "rate_limit_use_user_id"),
        description="Use X-User-ID header for identification"
    )
    user_id_header: str = Field(
        default="X-User-ID",
        description="Header name for user identification"
    )

    # Exempt paths (comma-separated)
    exempt_paths: str = Field(
        default="/health,/metrics,/docs,/openapi.json",
        validation_alias=AliasChoices("RATE_LIMIT_EXEMPT_PATHS", "rate_limit_exempt_paths"),
        description="Comma-separated paths exempt from rate limiting"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_exempt_paths(self) -> List[str]:
        """Get list of exempt paths."""
        return [p.strip() for p in self.exempt_paths.split(",") if p.strip()]


@dataclass
class SlidingWindowCounter:
    """
    Thread-safe sliding window counter for rate limiting.
    Uses a list of timestamps with cleanup on access.
    """
    window_seconds: float
    max_requests: int
    _timestamps: List[float] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def is_allowed(self) -> Tuple[bool, int, float]:
        """
        Check if a request is allowed.

        Returns:
            Tuple of (allowed, remaining, retry_after_seconds)
        """
        async with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds

            # Remove expired timestamps
            self._timestamps = [t for t in self._timestamps if t > cutoff]

            current_count = len(self._timestamps)

            if current_count >= self.max_requests:
                # Calculate retry-after based on oldest timestamp
                if self._timestamps:
                    oldest = min(self._timestamps)
                    retry_after = oldest + self.window_seconds - now
                else:
                    retry_after = self.window_seconds
                return False, 0, max(0.1, retry_after)

            # Add current request
            self._timestamps.append(now)
            remaining = self.max_requests - current_count - 1

            return True, remaining, 0

    async def get_usage(self) -> Tuple[int, int]:
        """Get current usage (used, remaining)."""
        async with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds
            self._timestamps = [t for t in self._timestamps if t > cutoff]
            used = len(self._timestamps)
            return used, max(0, self.max_requests - used)


class InMemoryRateLimiter:
    """
    Simple in-memory rate limiter with per-client sliding windows.

    Note: This is per-process only. For multi-process deployments,
    use Redis-based rate limiting instead.
    """

    def __init__(self, config: Optional[RateLimitConfig] = None):
        """Initialize rate limiter."""
        self.config = config or RateLimitConfig()
        self._minute_counters: Dict[str, SlidingWindowCounter] = {}
        self._second_counters: Dict[str, SlidingWindowCounter] = {}
        self._cleanup_task: Optional[asyncio.Task] = None

    def _get_counters(self, client_id: str) -> Tuple[SlidingWindowCounter, SlidingWindowCounter]:
        """Get or create counters for client."""
        if client_id not in self._minute_counters:
            self._minute_counters[client_id] = SlidingWindowCounter(
                window_seconds=60.0,
                max_requests=self.config.requests_per_minute
            )
        if client_id not in self._second_counters:
            self._second_counters[client_id] = SlidingWindowCounter(
                window_seconds=1.0,
                max_requests=self.config.requests_per_second
            )
        return self._minute_counters[client_id], self._second_counters[client_id]

    async def is_allowed(self, client_id: str) -> Tuple[bool, int, float]:
        """
        Check if request from client is allowed.

        Args:
            client_id: Client identifier (user_id or IP)

        Returns:
            Tuple of (allowed, remaining, retry_after)
        """
        if not self.config.enabled:
            return True, self.config.requests_per_minute, 0

        minute_counter, second_counter = self._get_counters(client_id)

        # Check burst limit (per second)
        allowed_burst, _, retry_burst = await second_counter.is_allowed()
        if not allowed_burst:
            return False, 0, retry_burst

        # Check sustained limit (per minute)
        allowed_sustained, remaining, retry_sustained = await minute_counter.is_allowed()
        if not allowed_sustained:
            return False, remaining, retry_sustained

        return True, remaining, 0

    async def cleanup_old_entries(self):
        """Cleanup old counter entries to prevent memory leak."""
        # Remove clients with no recent activity
        now = time.time()
        cutoff = now - 300  # 5 minutes of inactivity

        for counters in [self._minute_counters, self._second_counters]:
            to_remove = []
            for client_id, counter in counters.items():
                async with counter._lock:
                    if not counter._timestamps or max(counter._timestamps) < cutoff:
                        to_remove.append(client_id)

            for client_id in to_remove:
                del counters[client_id]

        if to_remove:
            logger.debug("rate_limiter_cleanup", removed_clients=len(to_remove))

    def start_cleanup_task(self, interval: float = 60.0):
        """Start background cleanup task."""
        async def _cleanup_loop():
            while True:
                await asyncio.sleep(interval)
                await self.cleanup_old_entries()

        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(_cleanup_loop())

    def stop_cleanup_task(self):
        """Stop background cleanup task."""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            self._cleanup_task = None


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware for rate limiting.

    Usage:
        app = FastAPI()
        app.add_middleware(RateLimitMiddleware)

        # Or with custom config:
        config = RateLimitConfig(requests_per_minute=100)
        app.add_middleware(RateLimitMiddleware, config=config)
    """

    def __init__(
        self,
        app: ASGIApp,
        config: Optional[RateLimitConfig] = None,
        limiter: Optional[InMemoryRateLimiter] = None
    ):
        super().__init__(app)
        self.config = config or RateLimitConfig()
        self.limiter = limiter or InMemoryRateLimiter(self.config)
        self._exempt_paths = set(self.config.get_exempt_paths())

    async def dispatch(self, request: Request, call_next: Callable):
        """Process request with rate limiting."""
        # Check if path is exempt
        if request.url.path in self._exempt_paths:
            return await call_next(request)

        # Skip if disabled
        if not self.config.enabled:
            return await call_next(request)

        # Get client identifier
        client_id = self._get_client_id(request)

        # Check rate limit
        allowed, remaining, retry_after = await self.limiter.is_allowed(client_id)

        if not allowed:
            logger.warning(
                "rate_limit_exceeded",
                client_id=client_id,
                path=request.url.path,
                retry_after=retry_after
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": "Too Many Requests",
                    "message": f"Rate limit exceeded. Retry after {retry_after:.1f} seconds.",
                    "retry_after": round(retry_after, 1)
                },
                headers={
                    "Retry-After": str(int(retry_after) + 1),
                    "X-RateLimit-Limit": str(self.config.requests_per_minute),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(time.time() + retry_after))
                }
            )

        # Process request and add rate limit headers
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.config.requests_per_minute)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(int(time.time() + 60))

        return response

    def _get_client_id(self, request: Request) -> str:
        """Get client identifier from request."""
        # Try user ID header first
        if self.config.use_user_id_header:
            user_id = request.headers.get(self.config.user_id_header)
            if user_id:
                return f"user:{user_id}"

        # Fall back to IP address
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            ip = forwarded.split(",")[0].strip()
        elif request.client:
            ip = request.client.host
        else:
            ip = "unknown"

        return f"ip:{ip}"


# Global limiter instance
_limiter: Optional[InMemoryRateLimiter] = None
_config: Optional[RateLimitConfig] = None


def get_rate_limit_config() -> RateLimitConfig:
    """Get or create global rate limit config."""
    global _config
    if _config is None:
        _config = RateLimitConfig()
    return _config


def get_rate_limiter() -> InMemoryRateLimiter:
    """Get or create global rate limiter instance."""
    global _limiter
    if _limiter is None:
        _limiter = InMemoryRateLimiter(get_rate_limit_config())
    return _limiter


async def rate_limit_dependency(request: Request) -> None:
    """
    FastAPI dependency for rate limiting.

    Usage:
        from mcp.shared.rate_limiter import rate_limit_dependency

        @app.post("/endpoint")
        async def endpoint(_: None = Depends(rate_limit_dependency)):
            ...
    """
    config = get_rate_limit_config()

    # Check if path is exempt
    exempt_paths = set(config.get_exempt_paths())
    if request.url.path in exempt_paths:
        return

    # Skip if disabled
    if not config.enabled:
        return

    limiter = get_rate_limiter()

    # Get client identifier
    if config.use_user_id_header:
        user_id = request.headers.get(config.user_id_header)
        if user_id:
            client_id = f"user:{user_id}"
        else:
            client_id = _get_ip_from_request(request)
    else:
        client_id = _get_ip_from_request(request)

    # Check rate limit
    allowed, remaining, retry_after = await limiter.is_allowed(client_id)

    if not allowed:
        logger.warning(
            "rate_limit_exceeded",
            client_id=client_id,
            path=request.url.path,
            retry_after=retry_after
        )
        raise HTTPException(
            status_code=429,
            detail={
                "error": "Too Many Requests",
                "message": f"Rate limit exceeded. Retry after {retry_after:.1f} seconds.",
                "retry_after": round(retry_after, 1)
            },
            headers={
                "Retry-After": str(int(retry_after) + 1),
                "X-RateLimit-Limit": str(config.requests_per_minute),
                "X-RateLimit-Remaining": "0"
            }
        )


def _get_ip_from_request(request: Request) -> str:
    """Extract IP address from request."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        ip = forwarded.split(",")[0].strip()
    elif request.client:
        ip = request.client.host
    else:
        ip = "unknown"
    return f"ip:{ip}"
