"""
Rate Limiting Middleware
Sliding window rate limiting using Redis
"""
import time
import json
from typing import Dict, Tuple, Optional, Callable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response, JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
import structlog

try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from ..config.redis_config import RedisConfig, get_redis_config
from ..config.performance_config import get_performance_config
from ..redis import RedisPoolManager

logger = structlog.get_logger(__name__)


class RateLimiter:
    """
    Sliding window rate limiter using Redis.

    Algorithm:
    1. Use sorted set with timestamps as scores
    2. Remove entries older than window
    3. Count remaining entries
    4. Add current request if under limit

    Usage:
        limiter = RateLimiter(redis_url)
        await limiter.connect()

        allowed, remaining, retry_after = await limiter.is_allowed(
            key="user:123",
            limit=100,
            window=60
        )
    """

    RATE_LIMIT_PREFIX = "rate_limit:"

    def __init__(
        self,
        config: Optional[RedisConfig] = None,
        redis_client: Optional[redis.Redis] = None
    ):
        """
        Initialize rate limiter.

        Args:
            config: Redis configuration
            redis_client: Existing Redis client (optional)
        """
        if not REDIS_AVAILABLE:
            raise RuntimeError("redis package not installed")

        self.config = config or get_redis_config()
        self._client = redis_client
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Check if connected to Redis"""
        return self._connected and self._client is not None

    async def connect(self):
        """Connect to Redis server"""
        if self._connected:
            return

        if self._client is None:
            # Use shared pool when feature flag enabled (Task 1.3.2)
            perf_config = get_performance_config()
            if perf_config.feature_redis_pool_enabled:
                self._client = await RedisPoolManager.get_client()
                logger.info("rate_limiter_using_shared_pool")
            else:
                self._client = redis.from_url(
                    self.config.get_url(),
                    decode_responses=True
                )

        try:
            await self._client.ping()
            self._connected = True
            logger.info("rate_limiter_connected")
        except Exception as e:
            logger.error("rate_limiter_connection_failed", error=str(e))
            raise

    async def disconnect(self):
        """Disconnect from Redis"""
        if self._client:
            # Don't close shared pool client - lifecycle managed by RedisPoolManager
            perf_config = get_performance_config()
            if not perf_config.feature_redis_pool_enabled:
                await self._client.close()
            self._client = None
            self._connected = False

    async def is_allowed(
        self,
        key: str,
        limit: int,
        window: int
    ) -> Tuple[bool, int, int]:
        """
        Check if request is allowed under rate limit.

        Args:
            key: Rate limit key (e.g., "user:123" or "ip:192.168.1.1")
            limit: Maximum requests allowed
            window: Time window in seconds

        Returns:
            Tuple of (is_allowed, remaining, retry_after)
            - is_allowed: True if request is allowed
            - remaining: Number of requests remaining
            - retry_after: Seconds until limit resets (0 if allowed)
        """
        if not self.is_connected:
            await self.connect()

        now = time.time()
        window_start = now - window
        rate_key = f"{self.RATE_LIMIT_PREFIX}{key}"

        # Use pipeline for atomic operations
        pipe = self._client.pipeline()

        # Remove old entries
        pipe.zremrangebyscore(rate_key, 0, window_start)

        # Count current entries
        pipe.zcard(rate_key)

        # Get oldest entry time (for retry_after calculation)
        pipe.zrange(rate_key, 0, 0, withscores=True)

        results = await pipe.execute()

        current_count = results[1]
        oldest_entries = results[2]

        if current_count >= limit:
            # Rate limit exceeded
            if oldest_entries:
                oldest_time = oldest_entries[0][1]
                retry_after = int(oldest_time + window - now) + 1
            else:
                retry_after = window

            logger.warning(
                "rate_limit_exceeded",
                key=key,
                limit=limit,
                current=current_count
            )

            return False, 0, retry_after

        # Add current request
        await self._client.zadd(rate_key, {str(now): now})

        # Set expiry on key
        await self._client.expire(rate_key, window)

        remaining = limit - current_count - 1

        return True, remaining, 0

    async def get_current_count(self, key: str, window: int) -> int:
        """
        Get current request count for key.

        Args:
            key: Rate limit key
            window: Time window in seconds

        Returns:
            Current request count
        """
        if not self.is_connected:
            await self.connect()

        now = time.time()
        window_start = now - window
        rate_key = f"{self.RATE_LIMIT_PREFIX}{key}"

        # Remove old and count
        pipe = self._client.pipeline()
        pipe.zremrangebyscore(rate_key, 0, window_start)
        pipe.zcard(rate_key)
        results = await pipe.execute()

        return results[1]

    async def reset(self, key: str):
        """Reset rate limit for key"""
        if not self.is_connected:
            await self.connect()

        rate_key = f"{self.RATE_LIMIT_PREFIX}{key}"
        await self._client.delete(rate_key)


class RateLimitMiddleware:
    """
    ASGI middleware for rate limiting.

    Features:
    - Per-endpoint rate limits
    - User ID or IP-based limiting
    - Standard rate limit headers
    - 429 response for exceeded limits

    Usage:
        app = FastAPI()
        app.add_middleware(RateLimitMiddleware, redis_url="redis://localhost:6379")
    """

    def __init__(
        self,
        app: ASGIApp,
        config: Optional[RedisConfig] = None,
        identifier_header: str = "X-User-ID"
    ):
        """
        Initialize rate limit middleware.

        Args:
            app: ASGI application
            config: Redis configuration
            identifier_header: Header for user identification
        """
        self.app = app
        self.config = config or get_redis_config()
        self.identifier_header = identifier_header
        self._limiter: Optional[RateLimiter] = None
        self._endpoint_limits = self.config.get_endpoint_limits()

    async def _get_limiter(self) -> RateLimiter:
        """Get or create rate limiter"""
        if self._limiter is None:
            self._limiter = RateLimiter(self.config)
            await self._limiter.connect()
        return self._limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        """ASGI interface"""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Build request object
        request = Request(scope, receive)

        # Get identifier
        identifier = self._get_identifier(request)

        # Get limit for endpoint
        path = request.url.path
        limit = self._get_limit_for_path(path)

        if limit == 0:
            # No rate limit for this endpoint
            await self.app(scope, receive, send)
            return

        try:
            limiter = await self._get_limiter()
            key = f"{identifier}:{path}"

            allowed, remaining, retry_after = await limiter.is_allowed(
                key=key,
                limit=limit,
                window=self.config.rate_limit_window
            )

            if not allowed:
                # Return 429
                response = JSONResponse(
                    status_code=429,
                    content={
                        "error": "Too Many Requests",
                        "message": f"Rate limit exceeded. Try again in {retry_after} seconds.",
                        "retry_after": retry_after
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(limit),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset": str(int(time.time()) + retry_after)
                    }
                )
                await response(scope, receive, send)
                return

            # Add rate limit headers
            async def send_wrapper(message):
                if message["type"] == "http.response.start":
                    headers = list(message.get("headers", []))
                    headers.extend([
                        (b"X-RateLimit-Limit", str(limit).encode()),
                        (b"X-RateLimit-Remaining", str(remaining).encode()),
                        (b"X-RateLimit-Reset", str(int(time.time()) + self.config.rate_limit_window).encode()),
                    ])
                    message["headers"] = headers
                await send(message)

            await self.app(scope, receive, send_wrapper)

        except Exception as e:
            # Log error but don't block request
            logger.error("rate_limit_error", error=str(e))
            await self.app(scope, receive, send)

    def _get_identifier(self, request: Request) -> str:
        """Get identifier from request (user ID or IP)"""
        # Try user ID header first
        user_id = request.headers.get(self.identifier_header)
        if user_id:
            return f"user:{user_id}"

        # Fall back to client IP
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            ip = forwarded.split(",")[0].strip()
        else:
            ip = request.client.host if request.client else "unknown"

        return f"ip:{ip}"

    def _get_limit_for_path(self, path: str) -> int:
        """Get rate limit for request path"""
        # Check exact match
        if path in self._endpoint_limits:
            return self._endpoint_limits[path]

        # Check prefix match
        for endpoint, limit in self._endpoint_limits.items():
            if endpoint != "default" and path.startswith(endpoint):
                return limit

        return self._endpoint_limits.get("default", 100)


# Factory function for FastAPI
def create_rate_limit_middleware(
    app: ASGIApp,
    config: Optional[RedisConfig] = None
) -> RateLimitMiddleware:
    """Create rate limit middleware instance"""
    return RateLimitMiddleware(app, config)
