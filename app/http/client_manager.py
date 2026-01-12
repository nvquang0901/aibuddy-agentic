"""
HTTP Client Manager
Singleton HTTP client with connection pooling for improved performance.
Supports up to 100 concurrent connections by default.
"""
import asyncio
import logging
import time
from typing import Optional, Any

import httpx

from app.config.performance_config import get_performance_config
from app.metrics import http_request_duration, update_http_pool_metrics

logger = logging.getLogger(__name__)


class HTTPClientManager:
    """
    Singleton HTTP client manager with connection pooling.

    This class manages a shared httpx.AsyncClient instance that is reused
    across all HTTP requests, eliminating the overhead of creating new
    connections for each request.

    Usage:
        client = await HTTPClientManager.get_client()
        response = await client.post(url, json=data)

    Lifecycle:
        - Client is lazily initialized on first use
        - Call close() during application shutdown
    """

    _instance: Optional[httpx.AsyncClient] = None
    _lock: Optional[asyncio.Lock] = None
    _initialized: bool = False

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        """Get or create lock lazily within event loop."""
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    async def get_client(cls) -> httpx.AsyncClient:
        """
        Get or create the shared HTTP client instance.

        Returns:
            httpx.AsyncClient: Shared client with connection pooling

        Thread Safety:
            Uses asyncio.Lock to ensure only one client is created
        """
        if cls._instance is None:
            async with cls._get_lock():
                # Double-check after acquiring lock
                if cls._instance is None:
                    config = get_performance_config()

                    limits = httpx.Limits(
                        max_connections=config.http_max_connections,
                        max_keepalive_connections=config.http_max_keepalive,
                        keepalive_expiry=30.0,
                    )

                    timeout = httpx.Timeout(
                        connect=5.0,
                        read=30.0,
                        write=10.0,
                        pool=config.http_pool_timeout,
                    )

                    cls._instance = httpx.AsyncClient(
                        limits=limits,
                        timeout=timeout,
                        http2=True,  # Enable HTTP/2 for better performance
                    )
                    cls._initialized = True

                    logger.info(
                        "http_client_initialized",
                        extra={
                            "max_connections": config.http_max_connections,
                            "max_keepalive": config.http_max_keepalive,
                            "pool_timeout": config.http_pool_timeout,
                        }
                    )

        return cls._instance

    @classmethod
    async def close(cls) -> None:
        """
        Close the shared HTTP client.

        Should be called during application shutdown to release resources.
        """
        async with cls._get_lock():
            if cls._instance is not None:
                await cls._instance.aclose()
                cls._instance = None
                cls._initialized = False
                logger.info("http_client_closed")

    @classmethod
    async def reset(cls) -> None:
        """
        Reset the HTTP client for test isolation.

        This method closes the existing client and resets all state,
        allowing a fresh client to be created on next use.
        """
        await cls.close()
        logger.debug("http_client_reset")

    @classmethod
    def is_initialized(cls) -> bool:
        """Check if the client has been initialized."""
        return cls._initialized

    @classmethod
    def get_pool_stats(cls) -> dict:
        """
        Get connection pool statistics.

        Returns:
            dict: Pool statistics or empty dict if not initialized
        """
        if cls._instance is None:
            return {}

        # httpx doesn't expose pool stats directly, but we can get limits
        config = get_performance_config()
        return {
            "max_connections": config.http_max_connections,
            "max_keepalive": config.http_max_keepalive,
            "initialized": cls._initialized,
        }

    @classmethod
    async def request(
        cls,
        method: str,
        url: str,
        **kwargs: Any
    ) -> httpx.Response:
        """
        Make an instrumented HTTP request with metrics tracking (Task 1.4.4).

        Args:
            method: HTTP method (GET, POST, etc.)
            url: Request URL
            **kwargs: Additional arguments passed to httpx

        Returns:
            httpx.Response: Response object
        """
        client = await cls.get_client()

        # Extract endpoint for labeling (use path without query params)
        from urllib.parse import urlparse
        parsed = urlparse(url)
        endpoint = parsed.path or "/"

        start_time = time.time()
        status_code = "error"

        try:
            response = await client.request(method, url, **kwargs)
            status_code = str(response.status_code)
            return response
        finally:
            duration = time.time() - start_time
            http_request_duration.labels(
                method=method.upper(),
                endpoint=endpoint,
                status_code=status_code
            ).observe(duration)

    @classmethod
    async def post(cls, url: str, **kwargs: Any) -> httpx.Response:
        """Make instrumented POST request."""
        return await cls.request("POST", url, **kwargs)

    @classmethod
    async def get(cls, url: str, **kwargs: Any) -> httpx.Response:
        """Make instrumented GET request."""
        return await cls.request("GET", url, **kwargs)

    @classmethod
    def update_metrics(cls) -> None:
        """Update HTTP pool metrics (Task 1.4.4)."""
        if cls._instance is not None:
            config = get_performance_config()
            # httpx doesn't expose active connection count directly
            # We report max as proxy for available
            update_http_pool_metrics(
                active=0,  # Not directly available from httpx
                available=config.http_max_connections
            )


async def get_http_client() -> httpx.AsyncClient:
    """
    Convenience function to get the shared HTTP client.

    Returns:
        httpx.AsyncClient: Shared client with connection pooling
    """
    return await HTTPClientManager.get_client()
