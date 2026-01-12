"""Database configuration."""

from typing import Optional
from urllib.parse import urlparse
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseConfig(BaseSettings):
    """MongoDB database configuration."""

    # MongoDB connection URI (full connection string)
    # Example: mongodb://user:pass@host:27017/dbname?authSource=admin
    mongodb_uri: str = Field(
        default="mongodb://localhost:27017/ai_buddy_be",
        validation_alias=AliasChoices("MONGODB_URI", "mongodb_uri")
    )

    @property
    def database_name(self) -> str:
        """Extract database name from URI."""
        try:
            parsed = urlparse(self.mongodb_uri)
            # Path is like "/dbname" or "/dbname?options"
            path = parsed.path.lstrip("/")
            if path:
                # Remove query string if present
                db_name = path.split("?")[0]
                if db_name:
                    return db_name
        except Exception:
            pass
        return "ai_buddy_be"

    # Connection pool settings
    max_pool_size: int = 100
    min_pool_size: int = 10

    # Timeouts (in milliseconds)
    connect_timeout_ms: int = 10000
    server_selection_timeout_ms: int = 30000
    socket_timeout_ms: int = 20000

    # Session settings
    default_session_ttl_hours: int = 24

    # Cleanup settings
    cleanup_old_conversations_days: int = 90

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Singleton instance
_db_config: Optional[DatabaseConfig] = None


def get_db_config() -> DatabaseConfig:
    """Get singleton DatabaseConfig instance.

    Returns:
        DatabaseConfig instance loaded from environment
    """
    global _db_config
    if _db_config is None:
        _db_config = DatabaseConfig()
    return _db_config
