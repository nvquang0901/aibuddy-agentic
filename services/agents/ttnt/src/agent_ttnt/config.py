"""TTNT Agent configuration.

Extends BaseAgentConfig from agent-commons with TTNT-specific settings.
Uses thread-safe singleton pattern for configuration access.
"""

import threading
from typing import List, Optional
from pydantic import AliasChoices, Field
from pydantic_settings import SettingsConfigDict
import structlog

from agent_commons import BaseAgentConfig

logger = structlog.get_logger(__name__)


class TTNTAgentConfig(BaseAgentConfig):
    """Configuration for TTNT Agent.

    Extends BaseAgentConfig with TTNT-specific settings for AI/ML education.
    Inherits common fields: subject_code, subject_name, qdrant_subject, kb_id,
    max_iterations, max_tokens, host, port, mcp_gateway_url, qa_bank settings,
    hint policy settings, etc.
    """

    # Override defaults for TTNT agent
    subject_code: str = Field(
        default="ttnt",
        validation_alias=AliasChoices("TTNT_SUBJECT_CODE", "SUBJECT_CODE"),
    )
    subject_name: str = Field(
        default="Tri Tue Nhan Tao",
        validation_alias=AliasChoices("TTNT_SUBJECT_NAME", "SUBJECT_NAME"),
    )
    qdrant_subject: str = Field(
        default="ttnt",
        validation_alias=AliasChoices("TTNT_QDRANT_SUBJECT", "QDRANT_SUBJECT"),
    )
    kb_id: int = Field(
        default=10,
        validation_alias=AliasChoices("TTNT_KB_ID", "KB_ID"),
    )
    port: int = Field(
        default=8001,
        validation_alias=AliasChoices("TTNT_PORT", "PORT"),
    )

    # Tool whitelist (override default)
    allowed_tools: List[str] = Field(
        default=["kb_search", "calculate", "respond"],
        validation_alias=AliasChoices("TTNT_ALLOWED_TOOLS", "ALLOWED_TOOLS"),
    )

    # TTNT-specific settings
    code_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("TTNT_CODE_FORMATTING_ENABLED", "CODE_FORMATTING_ENABLED"),
    )
    math_notation_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("TTNT_MATH_NOTATION_ENABLED", "MATH_NOTATION_ENABLED"),
    )
    default_code_language: str = Field(
        default="python",
        validation_alias=AliasChoices("TTNT_DEFAULT_CODE_LANGUAGE", "DEFAULT_CODE_LANGUAGE"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# =============================================================================
# Thread-Safe Singleton
# =============================================================================

_config: Optional[TTNTAgentConfig] = None
_config_lock: threading.Lock = threading.Lock()


def get_config() -> TTNTAgentConfig:
    """Get configuration singleton (thread-safe).

    Uses double-checked locking for efficiency.

    Returns:
        TTNTAgentConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = TTNTAgentConfig()
                logger.debug("ttnt_config_initialized")
    return _config


def set_config(config: TTNTAgentConfig) -> None:
    """Set configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    global _config
    with _config_lock:
        _config = config
        logger.debug("ttnt_config_set")


def reset_config() -> None:
    """Reset configuration singleton (for testing)."""
    global _config
    with _config_lock:
        _config = None
        logger.debug("ttnt_config_reset")
