"""MongoDB connection manager."""

import asyncio
import logging
from typing import Optional
from contextlib import asynccontextmanager
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from database.config import DatabaseConfig

logger = logging.getLogger(__name__)


class DatabaseConnection:
    """MongoDB connection manager with connection pooling."""

    _instance: Optional["DatabaseConnection"] = None
    _client: Optional[AsyncIOMotorClient] = None
    _db: Optional[AsyncIOMotorDatabase] = None
    _lock: asyncio.Lock = asyncio.Lock()

    def __init__(self, config: Optional[DatabaseConfig] = None):
        """Initialize database connection.

        Args:
            config: Database configuration. Uses defaults if None.
        """
        self.config = config or DatabaseConfig()

    @classmethod
    async def get_instance(cls, config: Optional[DatabaseConfig] = None) -> "DatabaseConnection":
        """
        Get singleton instance.

        Thread Safety:
            Uses asyncio.Lock with double-checked locking pattern
        """
        if cls._instance is None:
            async with cls._lock:
                # Double-check after acquiring lock
                if cls._instance is None:
                    cls._instance = cls(config)
        return cls._instance

    async def connect(self) -> AsyncIOMotorDatabase:
        """
        Establish database connection.

        Returns:
            AsyncIOMotorDatabase instance

        Thread Safety:
            Uses asyncio.Lock with double-checked locking pattern
        """
        if self._db is not None:
            return self._db

        async with self._lock:
            # Double-check after acquiring lock
            if self._db is not None:
                return self._db

            logger.info(f"Connecting to MongoDB: {self.config.database_name}")

            self._client = AsyncIOMotorClient(
                self.config.mongodb_uri,
                maxPoolSize=self.config.max_pool_size,
                minPoolSize=self.config.min_pool_size,
                connectTimeoutMS=self.config.connect_timeout_ms,
                serverSelectionTimeoutMS=self.config.server_selection_timeout_ms,
                socketTimeoutMS=self.config.socket_timeout_ms,
            )

            self._db = self._client[self.config.database_name]

            # Verify connection
            await self.health_check()

            logger.info("MongoDB connection established")
            return self._db

    async def disconnect(self) -> None:
        """Close database connection."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            logger.info("MongoDB connection closed")

    async def health_check(self) -> bool:
        """Check if database connection is healthy.

        Returns:
            True if healthy, False otherwise
        """
        try:
            if self._client is None:
                return False

            # Ping the server
            await self._client.admin.command("ping")
            return True

        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False

    @property
    def database(self) -> Optional[AsyncIOMotorDatabase]:
        """Get current database instance."""
        return self._db

    @property
    def client(self) -> Optional[AsyncIOMotorClient]:
        """Get current client instance."""
        return self._client


# Global connection instance
_connection: Optional[DatabaseConnection] = None
_connection_lock: asyncio.Lock = asyncio.Lock()


async def get_database(config: Optional[DatabaseConfig] = None) -> AsyncIOMotorDatabase:
    """
    Get database instance.

    Args:
        config: Optional database configuration

    Returns:
        AsyncIOMotorDatabase instance

    Thread Safety:
        Uses asyncio.Lock with double-checked locking pattern
    """
    global _connection

    if _connection is None:
        async with _connection_lock:
            # Double-check after acquiring lock
            if _connection is None:
                _connection = DatabaseConnection(config)

    return await _connection.connect()


async def close_database() -> None:
    """Close global database connection."""
    global _connection

    async with _connection_lock:
        if _connection is not None:
            await _connection.disconnect()
            _connection = None


async def reset_database() -> None:
    """
    Reset the database connection for test isolation.

    This closes the connection and resets both the global instance
    and the class singleton.
    """
    global _connection

    async with _connection_lock:
        if _connection is not None:
            await _connection.disconnect()
            _connection = None

    # Also reset the class singleton
    async with DatabaseConnection._lock:
        if DatabaseConnection._instance is not None:
            await DatabaseConnection._instance.disconnect()
            DatabaseConnection._instance = None
            DatabaseConnection._client = None
            DatabaseConnection._db = None

    logger.debug("database_connection_reset")


@asynccontextmanager
async def database_context(config: Optional[DatabaseConfig] = None):
    """Context manager for database connection.

    Usage:
        async with database_context() as db:
            await db.collection.find_one({})
    """
    db = await get_database(config)
    try:
        yield db
    finally:
        pass  # Don't close on context exit for connection pooling
