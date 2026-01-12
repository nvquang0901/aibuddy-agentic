"""
Provider factories for creating service instances.

This module contains factory functions for creating common service
instances used throughout the application. These factories are designed
to be registered with the DIContainer for lazy instantiation.

Usage:
    from core.di import container
    from core.di.providers import create_http_client

    container.register_factory(httpx.AsyncClient, create_http_client)
    client = await container.resolve_async(httpx.AsyncClient)
"""

import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


async def create_http_client(
    max_connections: int = 100,
    max_keepalive: int = 20,
    timeout: float = 30.0,
    http2: bool = True,
) -> httpx.AsyncClient:
    """
    Create a configured HTTP client with connection pooling.

    Args:
        max_connections: Maximum number of concurrent connections
        max_keepalive: Maximum number of keepalive connections
        timeout: Request timeout in seconds
        http2: Whether to enable HTTP/2

    Returns:
        Configured httpx.AsyncClient instance
    """
    limits = httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive,
        keepalive_expiry=30.0,
    )

    timeout_config = httpx.Timeout(
        connect=5.0,
        read=timeout,
        write=10.0,
        pool=5.0,
    )

    client = httpx.AsyncClient(
        limits=limits,
        timeout=timeout_config,
        http2=http2,
    )

    logger.info(
        "Created HTTP client",
        extra={
            "max_connections": max_connections,
            "max_keepalive": max_keepalive,
            "http2": http2,
        }
    )

    return client


async def create_redis_client(
    host: str = "localhost",
    port: int = 6379,
    db: int = 0,
    password: Optional[str] = None,
    max_connections: int = 200,
    socket_timeout: float = 5.0,
) -> Any:
    """
    Create a configured Redis client with connection pooling.

    Args:
        host: Redis host
        port: Redis port
        db: Redis database number
        password: Redis password (optional)
        max_connections: Maximum pool connections
        socket_timeout: Socket timeout in seconds

    Returns:
        Configured redis.Redis instance
    """
    try:
        import redis.asyncio as redis
        from redis.asyncio.connection import ConnectionPool

        pool = ConnectionPool(
            host=host,
            port=port,
            db=db,
            password=password,
            max_connections=max_connections,
            socket_timeout=socket_timeout,
            socket_connect_timeout=2.0,
            retry_on_timeout=True,
            decode_responses=True,
        )

        client = redis.Redis(connection_pool=pool)

        logger.info(
            "Created Redis client",
            extra={
                "host": host,
                "port": port,
                "db": db,
                "max_connections": max_connections,
            }
        )

        return client

    except ImportError:
        logger.warning("redis package not available")
        raise


async def create_database_connection(
    mongodb_uri: str = "mongodb://localhost:27017",
    database_name: str = "ai_buddy",
    max_pool_size: int = 100,
    min_pool_size: int = 10,
) -> Any:
    """
    Create a configured MongoDB database connection.

    Args:
        mongodb_uri: MongoDB connection URI
        database_name: Name of the database
        max_pool_size: Maximum connection pool size
        min_pool_size: Minimum connection pool size

    Returns:
        AsyncIOMotorDatabase instance
    """
    try:
        from motor.motor_asyncio import AsyncIOMotorClient

        client = AsyncIOMotorClient(
            mongodb_uri,
            maxPoolSize=max_pool_size,
            minPoolSize=min_pool_size,
            connectTimeoutMS=5000,
            serverSelectionTimeoutMS=5000,
            socketTimeoutMS=30000,
        )

        db = client[database_name]

        # Verify connection
        await client.admin.command("ping")

        logger.info(
            "Created MongoDB connection",
            extra={
                "database": database_name,
                "max_pool_size": max_pool_size,
            }
        )

        return db

    except ImportError:
        logger.warning("motor package not available")
        raise


def get_provider_config_from_env() -> dict:
    """
    Load provider configuration from environment variables.

    Returns:
        Dict with configuration for all providers
    """
    import os

    # Get MongoDB config from centralized DatabaseConfig
    try:
        from database import get_db_config
        db_config = get_db_config()
        mongodb_config = {
            "uri": db_config.mongodb_uri,
            "database": db_config.database_name,
            "max_pool_size": db_config.max_pool_size,
            "min_pool_size": db_config.min_pool_size,
        }
    except ImportError:
        # Fallback if database package not available
        mongodb_config = {
            "uri": os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
            "database": os.getenv("MONGODB_DATABASE", "ai_buddy"),
            "max_pool_size": int(os.getenv("MONGODB_MAX_POOL_SIZE", "100")),
            "min_pool_size": int(os.getenv("MONGODB_MIN_POOL_SIZE", "10")),
        }

    return {
        "http": {
            "max_connections": int(os.getenv("HTTP_MAX_CONNECTIONS", "100")),
            "max_keepalive": int(os.getenv("HTTP_MAX_KEEPALIVE", "20")),
            "timeout": float(os.getenv("HTTP_TIMEOUT", "30.0")),
            "http2": os.getenv("HTTP2_ENABLED", "true").lower() == "true",
        },
        "redis": {
            "host": os.getenv("REDIS_HOST", "localhost"),
            "port": int(os.getenv("REDIS_PORT", "6379")),
            "db": int(os.getenv("REDIS_DB", "0")),
            "password": os.getenv("REDIS_PASSWORD"),
            "max_connections": int(os.getenv("REDIS_MAX_CONNECTIONS", "200")),
            "socket_timeout": float(os.getenv("REDIS_SOCKET_TIMEOUT", "5.0")),
        },
        "mongodb": mongodb_config,
    }
