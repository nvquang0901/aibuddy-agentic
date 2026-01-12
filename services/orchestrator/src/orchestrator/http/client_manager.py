"""
HTTP Client Manager for Orchestrator
Singleton HTTP client with connection pooling for improved performance.
"""
import asyncio
import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


class HTTPClientManager:
    """
    Singleton HTTP client manager with connection pooling for Orchestrator.

    Configuration via environment variables:
        PERF_HTTP_MAX_CONNECTIONS: Max connections (default: 100)
        PERF_HTTP_MAX_KEEPALIVE: Max keepalive connections (default: 20)
        PERF_HTTP_POOL_TIMEOUT: Pool timeout (default: 5.0)
        PERF_FEATURE_HTTP_POOLING_ENABLED: Enable pooling (default: true)
    """

    _instance: Optional[httpx.AsyncClient] = None
    _lock: asyncio.Lock = asyncio.Lock()
    _initialized: bool = False

    @classmethod
    def _get_config(cls) -> dict:
        """Get configuration from environment variables."""
        return {
            "max_connections": int(os.getenv("PERF_HTTP_MAX_CONNECTIONS", "100")),
            "max_keepalive": int(os.getenv("PERF_HTTP_MAX_KEEPALIVE", "20")),
            "pool_timeout": float(os.getenv("PERF_HTTP_POOL_TIMEOUT", "5.0")),
            "enabled": os.getenv("PERF_FEATURE_HTTP_POOLING_ENABLED", "true").lower() == "true",
        }

    @classmethod
    async def get_client(cls) -> httpx.AsyncClient:
        """
        Get or create the shared HTTP client instance.

        Returns:
            httpx.AsyncClient: Shared client with connection pooling
        """
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    config = cls._get_config()

                    limits = httpx.Limits(
                        max_connections=config["max_connections"],
                        max_keepalive_connections=config["max_keepalive"],
                        keepalive_expiry=30.0,
                    )

                    timeout = httpx.Timeout(
                        connect=5.0,
                        read=30.0,
                        write=10.0,
                        pool=config["pool_timeout"],
                    )

                    cls._instance = httpx.AsyncClient(
                        limits=limits,
                        timeout=timeout,
                        http2=True,
                    )
                    cls._initialized = True

                    logger.info(
                        "Orchestrator HTTP client initialized: max_connections=%d, max_keepalive=%d",
                        config["max_connections"],
                        config["max_keepalive"]
                    )

        return cls._instance

    @classmethod
    async def close(cls) -> None:
        """Close the shared HTTP client."""
        async with cls._lock:
            if cls._instance is not None:
                await cls._instance.aclose()
                cls._instance = None
                cls._initialized = False
                logger.info("Orchestrator HTTP client closed")

    @classmethod
    def is_initialized(cls) -> bool:
        """Check if the client has been initialized."""
        return cls._initialized

    @classmethod
    def is_pooling_enabled(cls) -> bool:
        """Check if HTTP pooling is enabled."""
        return cls._get_config()["enabled"]
