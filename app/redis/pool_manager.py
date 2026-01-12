"""
Redis Pool Manager
Centralized Redis connection pool for improved performance.
Supports up to 200 concurrent connections by default.
"""
import asyncio
import logging
import time
from typing import Any, Callable, Optional, TypeVar

import redis.asyncio as redis
from redis.asyncio.connection import ConnectionPool

from app.config.performance_config import get_performance_config
from app.config.redis_config import get_redis_config
from app.metrics import (
    redis_operation_duration,
    redis_connection_errors,
    update_redis_pool_metrics,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RedisPoolManager:
    """
    Singleton Redis connection pool manager.

    This class manages a shared Redis connection pool that is reused
    across all Redis operations, eliminating the overhead of creating
    new connections for each operation.

    Usage:
        client = RedisPoolManager.get_client()
        await client.get("key")

    Lifecycle:
        - Pool is lazily initialized on first use
        - Call close() during application shutdown
    """

    _pool: Optional[ConnectionPool] = None
    _client: Optional[redis.Redis] = None
    _lock: Optional[asyncio.Lock] = None
    _initialized: bool = False

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        """Get or create lock lazily within event loop."""
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    async def get_pool(cls) -> ConnectionPool:
        """
        Get or create the shared connection pool.

        Returns:
            ConnectionPool: Shared Redis connection pool

        Thread Safety:
            Uses asyncio.Lock with double-checked locking pattern
        """
        if cls._pool is None:
            async with cls._get_lock():
                # Double-check after acquiring lock
                if cls._pool is None:
                    perf_config = get_performance_config()
                    redis_config = get_redis_config()

                    cls._pool = ConnectionPool(
                        host=redis_config.host,
                        port=redis_config.port,
                        db=redis_config.db,
                        password=redis_config.password,
                        max_connections=perf_config.redis_max_connections,
                        socket_timeout=perf_config.redis_socket_timeout,
                        socket_connect_timeout=2.0,
                        retry_on_timeout=True,
                        decode_responses=True,
                    )

                    logger.info(
                        "redis_pool_initialized",
                        extra={
                            "host": redis_config.host,
                            "port": redis_config.port,
                            "max_connections": perf_config.redis_max_connections,
                        }
                    )

        return cls._pool

    @classmethod
    async def get_client(cls) -> redis.Redis:
        """
        Get or create the shared Redis client.

        Returns:
            redis.Redis: Shared Redis client with connection pooling

        Thread Safety:
            Uses asyncio.Lock with double-checked locking pattern
        """
        if cls._client is None:
            # Get pool first (outside our lock to avoid deadlock)
            pool = await cls.get_pool()
            async with cls._get_lock():
                # Double-check after acquiring lock
                if cls._client is None:
                    cls._client = redis.Redis(connection_pool=pool)
                    cls._initialized = True

        return cls._client

    @classmethod
    async def close(cls) -> None:
        """
        Close the Redis client and connection pool.

        Should be called during application shutdown to release resources.
        """
        async with cls._get_lock():
            if cls._client is not None:
                await cls._client.aclose()
                cls._client = None

            if cls._pool is not None:
                await cls._pool.disconnect()
                cls._pool = None

            cls._initialized = False
            logger.info("redis_pool_closed")

    @classmethod
    def is_initialized(cls) -> bool:
        """Check if the pool has been initialized."""
        return cls._initialized

    @classmethod
    def get_pool_stats(cls) -> dict:
        """
        Get connection pool statistics.

        Returns:
            dict: Pool statistics including active and available connections
        """
        if cls._pool is None:
            return {
                "initialized": False,
                "active": 0,
                "available": 0,
                "max_connections": 0,
            }

        perf_config = get_performance_config()

        # Get pool info
        in_use = len(cls._pool._in_use_connections) if hasattr(cls._pool, '_in_use_connections') else 0
        available = len(cls._pool._available_connections) if hasattr(cls._pool, '_available_connections') else 0

        return {
            "initialized": cls._initialized,
            "active": in_use,
            "available": available,
            "max_connections": perf_config.redis_max_connections,
        }

    @classmethod
    async def execute_with_metrics(
        cls,
        operation: str,
        func: Callable[..., T],
        *args: Any,
        **kwargs: Any
    ) -> T:
        """
        Execute a Redis operation with timing metrics (Task 1.4.5).

        Args:
            operation: Name of the operation for metrics
            func: Async function to execute
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func

        Returns:
            Result of the function execution
        """
        start = time.time()
        try:
            result = await func(*args, **kwargs)
            return result
        except Exception as e:
            redis_connection_errors.inc()
            raise
        finally:
            duration = time.time() - start
            # Record operation duration (Task 1.4.5)
            redis_operation_duration.labels(operation=operation).observe(duration)
            logger.debug(
                "redis_operation",
                extra={
                    "operation": operation,
                    "duration_ms": duration * 1000,
                }
            )

    @classmethod
    def update_metrics(cls) -> None:
        """Update Redis pool metrics (Task 1.4.5)."""
        stats = cls.get_pool_stats()
        update_redis_pool_metrics(
            active=stats.get("active", 0),
            available=stats.get("available", 0)
        )

    @classmethod
    async def health_check(cls) -> bool:
        """
        Check Redis connection health.

        Returns:
            bool: True if Redis is healthy, False otherwise
        """
        try:
            client = await cls.get_client()
            await client.ping()
            return True
        except Exception as e:
            logger.error(f"redis_health_check_failed: {e}")
            return False

    @classmethod
    async def reset(cls) -> None:
        """
        Reset the Redis pool for test isolation.

        This method closes the existing pool and resets all state,
        allowing a fresh pool to be created on next use.
        """
        await cls.close()
        logger.debug("redis_pool_reset")


async def get_redis_client() -> redis.Redis:
    """
    Convenience function to get the shared Redis client.

    Returns:
        redis.Redis: Shared client with connection pooling
    """
    return await RedisPoolManager.get_client()
