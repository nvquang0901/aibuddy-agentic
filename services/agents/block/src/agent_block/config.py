"""Block Agent configuration using agent-commons.

Refactored to use agent-commons BaseAgentConfig.
Uses thread-safe singleton pattern for configuration access.
"""

import threading
from typing import List, Optional
from pydantic import AliasChoices, Field
import structlog

from agent_commons import BaseAgentConfig

logger = structlog.get_logger(__name__)


class BlockAgentConfig(BaseAgentConfig):
    """Configuration for Block Agent.

    Extends BaseAgentConfig with Block-specific settings.
    Block = Visual Programming / Block Coding (Scratch, Blockly, MakeCode)
    """

    # Override defaults
    subject_code: str = Field(
        default="block",
        validation_alias=AliasChoices("BLOCK_SUBJECT_CODE", "block_subject_code"),
    )
    subject_name: str = Field(
        default="Lập Trình Trực Quan",
        validation_alias=AliasChoices("BLOCK_SUBJECT_NAME", "block_subject_name"),
    )
    kb_id: int = Field(
        default=15,
        validation_alias=AliasChoices("BLOCK_KB_ID", "block_kb_id"),
    )
    port: int = Field(
        default=8005,
        validation_alias=AliasChoices("BLOCK_PORT", "block_port"),
    )
    allowed_tools: List[str] = Field(
        default=["kb_search", "respond"],
        validation_alias=AliasChoices("BLOCK_ALLOWED_TOOLS", "block_allowed_tools"),
    )

    # Block-specific: Code block formatting
    block_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("BLOCK_BLOCK_FORMATTING_ENABLED", "block_block_formatting_enabled"),
        description="Enable block code formatting for visual programming",
    )
    step_formatting_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("BLOCK_STEP_FORMATTING_ENABLED", "block_step_formatting_enabled"),
        description="Enable step-by-step tutorial formatting",
    )
    default_programming_platform: str = Field(
        default="scratch",
        validation_alias=AliasChoices("BLOCK_DEFAULT_PROGRAMMING_PLATFORM", "block_default_programming_platform"),
        description="Default visual programming platform (scratch, blockly, makecode)",
    )


# =============================================================================
# Thread-Safe Singleton
# =============================================================================

_config: Optional[BlockAgentConfig] = None
_config_lock: threading.Lock = threading.Lock()


def get_config() -> BlockAgentConfig:
    """Get configuration singleton (thread-safe).

    Uses double-checked locking for efficiency.

    Returns:
        BlockAgentConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = BlockAgentConfig()
                logger.debug("block_config_initialized")
    return _config


def set_config(config: BlockAgentConfig) -> None:
    """Set configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    global _config
    with _config_lock:
        _config = config
        logger.debug("block_config_set")


def reset_config() -> None:
    """Reset configuration singleton (for testing)."""
    global _config
    with _config_lock:
        _config = None
        logger.debug("block_config_reset")
