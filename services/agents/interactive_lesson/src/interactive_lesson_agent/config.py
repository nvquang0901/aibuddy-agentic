"""Interactive Lesson Agent configuration.

Uses thread-safe singleton pattern for configuration access.
"""

import threading
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

logger = structlog.get_logger(__name__)


class InteractiveLessonConfig(BaseSettings):
    """Interactive Lesson Agent settings loaded from environment."""

    # Server settings
    host: str = Field(
        default="0.0.0.0",
        validation_alias=AliasChoices("HOST", "host"),
    )
    port: int = Field(
        default=8013,
        validation_alias=AliasChoices("PORT", "port"),
    )
    debug: bool = Field(
        default=False,
        validation_alias=AliasChoices("DEBUG", "debug"),
    )
    cors_origins: str = Field(
        default="*",
        validation_alias=AliasChoices("CORS_ORIGINS", "cors_origins"),
    )

    # MCP Gateway (centralized MCP routing)
    mcp_gateway_url: str = Field(
        default="http://mcp-gateway:8001",
        validation_alias=AliasChoices("MCP_GATEWAY_URL", "mcp_gateway_url"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# =============================================================================
# Thread-Safe Singleton
# =============================================================================

_config: Optional[InteractiveLessonConfig] = None
_config_lock: threading.Lock = threading.Lock()


def get_config() -> InteractiveLessonConfig:
    """Get configuration singleton (thread-safe).

    Uses double-checked locking for efficiency.

    Returns:
        InteractiveLessonConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = InteractiveLessonConfig()
                logger.debug("interactive_lesson_config_initialized")
    return _config


def set_config(config: InteractiveLessonConfig) -> None:
    """Set configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    global _config
    with _config_lock:
        _config = config
        logger.debug("interactive_lesson_config_set")


def reset_config() -> None:
    """Reset configuration singleton (for testing)."""
    global _config
    with _config_lock:
        _config = None
        logger.debug("interactive_lesson_config_reset")


# For direct import (backward compatible, but thread-safe now)
settings = get_config()
