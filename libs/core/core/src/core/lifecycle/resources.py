"""
Resource context managers for proper lifecycle management.

This module provides context managers for managing the lifecycle of
common resources like HTTP clients, Redis connections, and database
connections.

Usage:
    async with HTTPClientResource() as client:
        response = await client.get(url)
"""

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

import httpx

logger = logging.getLogger(__name__)


class HTTPClientResource:
    """
    HTTP client resource with automatic lifecycle management.

    This class wraps an httpx.AsyncClient with proper connection
    pooling and cleanup.

    Usage:
        resource = HTTPClientResource(max_connections=100)
        async with resource.lifespan() as client:
            response = await client.get(url)
    """

    def __init__(
        self,
        max_connections: int = 100,
        max_keepalive: int = 20,
        timeout: float = 30.0,
        http2: bool = True,
    ):
        self.max_connections = max_connections
        self.max_keepalive = max_keepalive
        self.timeout = timeout
        self.http2 = http2
        self._client: Optional[httpx.AsyncClient] = None

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[httpx.AsyncClient, None]:
        """
        Context manager for HTTP client lifecycle.

        Yields:
            Configured httpx.AsyncClient
        """
        limits = httpx.Limits(
            max_connections=self.max_connections,
            max_keepalive_connections=self.max_keepalive,
            keepalive_expiry=30.0,
        )

        timeout = httpx.Timeout(
            connect=5.0,
            read=self.timeout,
            write=10.0,
            pool=5.0,
        )

        self._client = httpx.AsyncClient(
            limits=limits,
            timeout=timeout,
            http2=self.http2,
        )

        logger.info("HTTP client started")

        try:
            yield self._client
        finally:
            await self._client.aclose()
            self._client = None
            logger.info("HTTP client closed")

    async def close(self) -> None:
        """Close the client if open."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class RedisResource:
    """
    Redis resource with automatic lifecycle management.

    This class wraps a Redis client with proper connection pooling
    and cleanup.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        max_connections: int = 200,
        socket_timeout: float = 5.0,
    ):
        self.host = host
        self.port = port
        self.db = db
        self.password = password
        self.max_connections = max_connections
        self.socket_timeout = socket_timeout
        self._client: Optional[Any] = None
        self._pool: Optional[Any] = None

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[Any, None]:
        """
        Context manager for Redis client lifecycle.

        Yields:
            Configured redis.Redis client
        """
        try:
            import redis.asyncio as redis
            from redis.asyncio.connection import ConnectionPool

            self._pool = ConnectionPool(
                host=self.host,
                port=self.port,
                db=self.db,
                password=self.password,
                max_connections=self.max_connections,
                socket_timeout=self.socket_timeout,
                socket_connect_timeout=2.0,
                retry_on_timeout=True,
                decode_responses=True,
            )

            self._client = redis.Redis(connection_pool=self._pool)

            # Verify connection
            await self._client.ping()

            logger.info(f"Redis client started: {self.host}:{self.port}")

            try:
                yield self._client
            finally:
                await self._client.aclose()
                await self._pool.disconnect()
                self._client = None
                self._pool = None
                logger.info("Redis client closed")

        except ImportError:
            logger.error("redis package not available")
            raise

    async def close(self) -> None:
        """Close the client if open."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._pool is not None:
            await self._pool.disconnect()
            self._pool = None


class DatabaseResource:
    """
    MongoDB database resource with automatic lifecycle management.

    This class wraps a Motor client with proper connection pooling
    and cleanup.
    """

    def __init__(
        self,
        mongodb_uri: str = "mongodb://localhost:27017",
        database_name: str = "ai_buddy",
        max_pool_size: int = 100,
        min_pool_size: int = 10,
    ):
        self.mongodb_uri = mongodb_uri
        self.database_name = database_name
        self.max_pool_size = max_pool_size
        self.min_pool_size = min_pool_size
        self._client: Optional[Any] = None
        self._db: Optional[Any] = None

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[Any, None]:
        """
        Context manager for database lifecycle.

        Yields:
            AsyncIOMotorDatabase instance
        """
        try:
            from motor.motor_asyncio import AsyncIOMotorClient

            self._client = AsyncIOMotorClient(
                self.mongodb_uri,
                maxPoolSize=self.max_pool_size,
                minPoolSize=self.min_pool_size,
                connectTimeoutMS=5000,
                serverSelectionTimeoutMS=5000,
                socketTimeoutMS=30000,
            )

            self._db = self._client[self.database_name]

            # Verify connection
            await self._client.admin.command("ping")

            logger.info(f"MongoDB connected: {self.database_name}")

            try:
                yield self._db
            finally:
                self._client.close()
                self._client = None
                self._db = None
                logger.info("MongoDB connection closed")

        except ImportError:
            logger.error("motor package not available")
            raise

    async def close(self) -> None:
        """Close the connection if open."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
