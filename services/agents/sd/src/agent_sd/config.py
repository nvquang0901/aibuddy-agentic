"""SD Agent configuration.

Extends BaseAgentConfig from agent-commons with SD-specific settings.
Uses thread-safe singleton pattern for configuration access.
"""

import threading
from typing import List, Optional
from pydantic import AliasChoices, Field
from pydantic_settings import SettingsConfigDict
import structlog

from agent_commons import BaseAgentConfig

logger = structlog.get_logger(__name__)


class SDAgentConfig(BaseAgentConfig):
    """Configuration for SD Agent.

    Extends BaseAgentConfig with SD-specific settings for life skills education.
    Inherits common fields: subject_code, subject_name, qdrant_subject, kb_id,
    max_iterations, max_tokens, host, port, mcp_gateway_url, qa_bank settings,
    hint policy settings, etc.
    """

    # Override defaults for SD agent
    subject_code: str = Field(
        default="sd",
        validation_alias=AliasChoices("SD_SUBJECT_CODE", "SUBJECT_CODE"),
    )
    subject_name: str = Field(
        default="Sống đẹp theo gương Bác Hồ",
        validation_alias=AliasChoices("SD_SUBJECT_NAME", "SUBJECT_NAME"),
    )
    qdrant_subject: str = Field(
        default="sd",
        validation_alias=AliasChoices("SD_QDRANT_SUBJECT", "QDRANT_SUBJECT"),
    )
    kb_id: int = Field(
        default=40,
        validation_alias=AliasChoices("SD_KB_ID", "KB_ID"),
    )
    port: int = Field(
        default=8004,
        validation_alias=AliasChoices("SD_PORT", "PORT"),
    )

    # Tool whitelist (override default)
    allowed_tools: List[str] = Field(
        default=["kb_search", "scenario_generator", "respond"],
        validation_alias=AliasChoices("SD_ALLOWED_TOOLS", "ALLOWED_TOOLS"),
    )

    # SD-specific settings
    enable_scenario_detection: bool = Field(
        default=True,
        validation_alias=AliasChoices("SD_ENABLE_SCENARIO_DETECTION", "ENABLE_SCENARIO_DETECTION"),
    )
    enable_sensitivity_filter: bool = Field(
        default=True,
        validation_alias=AliasChoices("SD_ENABLE_SENSITIVITY_FILTER", "ENABLE_SENSITIVITY_FILTER"),
    )
    enable_age_appropriate_content: bool = Field(
        default=True,
        validation_alias=AliasChoices("SD_ENABLE_AGE_APPROPRIATE_CONTENT", "ENABLE_AGE_APPROPRIATE_CONTENT"),
    )

    # Sensitivity levels
    sensitivity_levels: List[str] = Field(
        default=["low", "medium", "high"],
        validation_alias=AliasChoices("SD_SENSITIVITY_LEVELS", "SENSITIVITY_LEVELS"),
    )
    default_sensitivity: str = Field(
        default="medium",
        validation_alias=AliasChoices("SD_DEFAULT_SENSITIVITY", "DEFAULT_SENSITIVITY"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# =============================================================================
# Thread-Safe Singleton
# =============================================================================

_config: Optional[SDAgentConfig] = None
_config_lock: threading.Lock = threading.Lock()


def get_config() -> SDAgentConfig:
    """Get configuration singleton (thread-safe).

    Uses double-checked locking for efficiency.

    Returns:
        SDAgentConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = SDAgentConfig()
                logger.debug("sd_config_initialized")
    return _config


def set_config(config: SDAgentConfig) -> None:
    """Set configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    global _config
    with _config_lock:
        _config = config
        logger.debug("sd_config_set")


def reset_config() -> None:
    """Reset configuration singleton (for testing).

    Clears the singleton instance, allowing fresh configuration
    on next access.
    """
    global _config
    with _config_lock:
        _config = None
        logger.debug("sd_config_reset")
