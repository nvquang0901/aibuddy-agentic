"""HTLT Agent configuration using agent-commons.

Refactored to use agent-commons BaseAgentConfig.
Uses thread-safe singleton pattern for configuration access.
"""

import threading
from typing import List, Optional
from pydantic import AliasChoices, Field
import structlog

from agent_commons import BaseAgentConfig

logger = structlog.get_logger(__name__)


class HTLTAgentConfig(BaseAgentConfig):
    """Configuration for HTLT Agent.

    Extends BaseAgentConfig with HTLT-specific settings.
    HTLT (Hanh Trinh Ly Tuong) - History & Geography agent.
    Uses KB-only mode (no full ReAct loop).
    """

    # Override defaults
    subject_code: str = Field(
        default="htlt",
        validation_alias=AliasChoices("HTLT_SUBJECT_CODE", "htlt_subject_code"),
    )
    subject_name: str = Field(
        default="Hanh Trinh Ly Tuong",
        validation_alias=AliasChoices("HTLT_SUBJECT_NAME", "htlt_subject_name"),
    )
    kb_id: int = Field(
        default=20,
        validation_alias=AliasChoices("HTLT_KB_ID", "htlt_kb_id"),
    )
    port: int = Field(
        default=8002,
        validation_alias=AliasChoices("HTLT_PORT", "htlt_port"),
    )
    max_iterations: int = Field(
        default=1,  # Single pass in KB-only mode
        validation_alias=AliasChoices("HTLT_MAX_ITERATIONS", "htlt_max_iterations"),
    )
    enforce_hint_policy: bool = Field(
        default=False,  # No hint policy for KB-only
        validation_alias=AliasChoices("HTLT_ENFORCE_HINT_POLICY", "htlt_enforce_hint_policy"),
    )
    allowed_tools: List[str] = Field(
        default=["kb_search", "respond"],
        validation_alias=AliasChoices("HTLT_ALLOWED_TOOLS", "htlt_allowed_tools"),
    )

    # HTLT-specific: Qdrant collection subject
    qdrant_subject: str = Field(
        default="htlt",
        validation_alias=AliasChoices("HTLT_QDRANT_SUBJECT", "htlt_qdrant_subject"),
    )

    # HTLT-specific: KB-only mode
    kb_only_mode: bool = Field(
        default=True,
        validation_alias=AliasChoices("HTLT_KB_ONLY_MODE", "htlt_kb_only_mode"),
        description="Use KB-only mode without full ReAct loop",
    )

    # HTLT-specific: Timeline and date formatting
    timeline_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("HTLT_TIMELINE_FORMATTING_ENABLED", "htlt_timeline_formatting_enabled"),
        description="Enable timeline formatting for historical events",
    )
    date_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("HTLT_DATE_FORMATTING_ENABLED", "htlt_date_formatting_enabled"),
        description="Enable date formatting for historical dates",
    )
    default_timeline_format: str = Field(
        default="year_event",
        validation_alias=AliasChoices("HTLT_DEFAULT_TIMELINE_FORMAT", "htlt_default_timeline_format"),
        description="Default format for timeline display (year_event = 'year - event')",
    )


# =============================================================================
# Thread-Safe Singleton
# =============================================================================

_config: Optional[HTLTAgentConfig] = None
_config_lock: threading.Lock = threading.Lock()


def get_config() -> HTLTAgentConfig:
    """Get configuration singleton (thread-safe).

    Uses double-checked locking for efficiency.

    Returns:
        HTLTAgentConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = HTLTAgentConfig()
                logger.debug("htlt_config_initialized")
    return _config


def set_config(config: HTLTAgentConfig) -> None:
    """Set configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    global _config
    with _config_lock:
        _config = config
        logger.debug("htlt_config_set")


def reset_config() -> None:
    """Reset configuration singleton (for testing)."""
    global _config
    with _config_lock:
        _config = None
        logger.debug("htlt_config_reset")
