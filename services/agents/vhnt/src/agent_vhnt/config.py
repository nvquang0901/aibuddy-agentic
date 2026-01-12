"""VHNT Agent configuration using agent-commons.

Refactored to use agent-commons BaseAgentConfig.
Uses thread-safe singleton pattern for configuration access.
"""

import threading
from typing import List, Optional
from pydantic import AliasChoices, Field
import structlog

from agent_commons import BaseAgentConfig

logger = structlog.get_logger(__name__)


class VHNTAgentConfig(BaseAgentConfig):
    """Configuration for VHNT Agent.

    Extends BaseAgentConfig with VHNT-specific settings.
    VHNT = Van Hoc Nghe Thuat (Literature & Art)
    """

    # Override defaults
    subject_code: str = Field(
        default="vhnt",
        validation_alias=AliasChoices("VHNT_SUBJECT_CODE", "vhnt_subject_code"),
    )
    subject_name: str = Field(
        default="Văn học - Nghệ thuật",
        validation_alias=AliasChoices("VHNT_SUBJECT_NAME", "vhnt_subject_name"),
    )
    kb_id: int = Field(
        default=30,
        validation_alias=AliasChoices("VHNT_KB_ID", "vhnt_kb_id"),
    )
    port: int = Field(
        default=8003,
        validation_alias=AliasChoices("VHNT_PORT", "vhnt_port"),
    )
    allowed_tools: List[str] = Field(
        default=["kb_search", "respond"],
        validation_alias=AliasChoices("VHNT_ALLOWED_TOOLS", "vhnt_allowed_tools"),
    )

    # VHNT-specific: Qdrant collection subject (for proper collection matching)
    qdrant_subject: str = Field(
        default="vhnt",
        validation_alias=AliasChoices("VHNT_QDRANT_SUBJECT", "vhnt_qdrant_subject"),
    )

    # VHNT-specific: Poetry and literature formatting
    poetry_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("VHNT_POETRY_FORMATTING_ENABLED", "vhnt_poetry_formatting_enabled"),
        description="Enable special formatting for poetry content",
    )
    citation_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("VHNT_CITATION_FORMATTING_ENABLED", "vhnt_citation_formatting_enabled"),
        description="Enable citation formatting for literary references",
    )
    preserve_verse_structure: bool = Field(
        default=True,
        validation_alias=AliasChoices("VHNT_PRESERVE_VERSE_STRUCTURE", "vhnt_preserve_verse_structure"),
        description="Preserve original verse structure in poetry responses",
    )


# =============================================================================
# Thread-Safe Singleton
# =============================================================================

_config: Optional[VHNTAgentConfig] = None
_config_lock: threading.Lock = threading.Lock()


def get_config() -> VHNTAgentConfig:
    """Get configuration singleton (thread-safe).

    Uses double-checked locking for efficiency.

    Returns:
        VHNTAgentConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = VHNTAgentConfig()
                logger.debug("vhnt_config_initialized")
    return _config


def set_config(config: VHNTAgentConfig) -> None:
    """Set configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    global _config
    with _config_lock:
        _config = config
        logger.debug("vhnt_config_set")


def reset_config() -> None:
    """Reset configuration singleton (for testing)."""
    global _config
    with _config_lock:
        _config = None
        logger.debug("vhnt_config_reset")
