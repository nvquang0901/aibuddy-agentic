"""
Base configuration class for AI Buddy subject agents.

Provides shared configuration fields that are common across all agents,
reducing duplication and ensuring consistency.

Thread-safe singleton pattern ensures configuration is only instantiated once
even under concurrent access.
"""

import threading
from typing import List, Optional, Type, TypeVar
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

import structlog

logger = structlog.get_logger(__name__)

# Type variable for config classes
ConfigT = TypeVar("ConfigT", bound="BaseAgentConfig")


class BaseAgentConfig(BaseSettings):
    """Base configuration for subject agents.

    Contains all common configuration fields. Subject-specific agents
    should extend this class and add their own fields.

    Example:
        class SDAgentConfig(BaseAgentConfig):
            # SD-specific fields
            enable_scenario_detection: bool = Field(default=True)
            sensitivity_levels: List[str] = Field(default=["low", "medium", "high"])

            class Config:
                env_prefix = "SD_"
    """

    # ============================================
    # Subject Identification
    # ============================================
    subject_code: str = Field(
        default="",
        description="Subject code (sd, ttnt, vhnt, htlt, block)"
    )
    subject_name: str = Field(
        default="",
        description="Human-readable subject name"
    )
    qdrant_subject: str = Field(
        default="",
        description="Qdrant collection subject identifier"
    )

    # ============================================
    # ReAct Settings (common across all agents)
    # ============================================
    max_iterations: int = Field(
        default=10,
        description="Maximum ReAct loop iterations"
    )
    max_tokens: int = Field(
        default=4096,
        description="Maximum tokens for LLM response"
    )

    # ============================================
    # Knowledge Base Settings
    # ============================================
    kb_id: int = Field(
        default=10,
        description="Default knowledge base ID"
    )
    kb_search_strategy: str = Field(
        default="prefetch_plus_llm",
        description="KB search strategy"
    )
    kb_max_additional_searches: int = Field(
        default=2,
        description="Maximum additional KB searches"
    )

    # ============================================
    # QA Bank Settings
    # ============================================
    qa_bank_enabled: bool = Field(
        default=True,
        description="Enable QA bank search"
    )
    qa_bank_collection: str = Field(
        default="qa_bank_collection",
        description="QA bank collection name"
    )
    qa_bank_threshold: float = Field(
        default=0.82,
        description="QA bank similarity threshold"
    )
    qa_bank_top_k: int = Field(
        default=3,
        description="Number of QA results to return"
    )

    # ============================================
    # Intent Detection
    # ============================================
    intent_detection_mode: str = Field(
        default="hybrid",
        description="Intent detection mode (hybrid, rule, llm)"
    )

    # ============================================
    # Guardrails
    # ============================================
    enforce_hint_policy: bool = Field(
        default=True,
        description="Enforce hint policy limits"
    )
    enforce_kb_search_limit: bool = Field(
        default=True,
        description="Enforce KB search limits"
    )

    # ============================================
    # Hint Policy (common values)
    # ============================================
    max_hints_easy: int = Field(
        default=2,
        description="Maximum hints for easy questions"
    )
    max_hints_medium: int = Field(
        default=3,
        description="Maximum hints for medium questions"
    )
    max_hints_hard: int = Field(
        default=4,
        description="Maximum hints for hard questions"
    )
    default_max_hints: int = Field(
        default=3,
        description="Default maximum hints"
    )

    # ============================================
    # Tool Whitelist
    # ============================================
    allowed_tools: List[str] = Field(
        default=["kb_search", "respond"],
        description="Allowed MCP tools for this agent"
    )

    # ============================================
    # Logging
    # ============================================
    enable_logging: bool = Field(
        default=True,
        description="Enable structured logging"
    )
    log_level: str = Field(
        default="INFO",
        description="Log level (DEBUG, INFO, WARNING, ERROR)"
    )

    # ============================================
    # Server Settings
    # ============================================
    host: str = Field(
        default="0.0.0.0",
        description="Server host"
    )
    port: int = Field(
        default=8000,
        description="Server port"
    )

    # ============================================
    # MCP Gateway
    # ============================================
    mcp_gateway_url: str = Field(
        default="http://mcp-gateway:8001/mcp",
        validation_alias=AliasChoices("MCP_GATEWAY_URL", "mcp_gateway_url"),
        description="MCP Gateway URL"
    )

    # ============================================
    # Learning & Adaptation Service
    # ============================================
    adaptation_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("ADAPTATION_ENABLED", "adaptation_enabled"),
        description="Enable prompt adaptation from learning service"
    )
    adaptation_service_url: str = Field(
        default="http://learning-adaptation:8020",
        validation_alias=AliasChoices("ADAPTATION_SERVICE_URL", "adaptation_service_url"),
        description="Learning & Adaptation Service URL"
    )
    adaptation_timeout: float = Field(
        default=5.0,
        validation_alias=AliasChoices("ADAPTATION_TIMEOUT", "adaptation_timeout"),
        description="Timeout for adaptation requests in seconds"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_max_hints_for_difficulty(self, difficulty: str) -> int:
        """Get maximum hints for a given difficulty level.

        Args:
            difficulty: Difficulty level (easy, medium, hard)

        Returns:
            Maximum hints allowed
        """
        difficulty_map = {
            "easy": self.max_hints_easy,
            "medium": self.max_hints_medium,
            "hard": self.max_hints_hard,
        }
        return difficulty_map.get(difficulty.lower(), self.default_max_hints)


# =============================================================================
# Thread-Safe Singleton Configuration Holder
# =============================================================================


class ThreadSafeConfigHolder:
    """Thread-safe configuration holder using double-checked locking.

    This class ensures that configuration is only instantiated once,
    even when accessed concurrently from multiple threads.

    Example:
        # Get config with default class
        config = ThreadSafeConfigHolder.get()

        # Get config with specific class
        config = ThreadSafeConfigHolder.get(SDAgentConfig)

        # Reset for testing
        ThreadSafeConfigHolder.reset()
    """

    _instance: Optional[BaseAgentConfig] = None
    _lock: threading.Lock = threading.Lock()

    @classmethod
    def get(cls, config_class: Type[ConfigT] = None) -> ConfigT:
        """Get configuration singleton with thread-safe lazy initialization.

        Uses double-checked locking pattern for efficiency:
        - First check without lock (fast path for already-initialized case)
        - Second check with lock (thread-safe initialization)

        Args:
            config_class: Configuration class to instantiate. Defaults to BaseAgentConfig.

        Returns:
            Configuration instance
        """
        if cls._instance is None:
            with cls._lock:
                # Double-check after acquiring lock
                if cls._instance is None:
                    actual_class = config_class or BaseAgentConfig
                    cls._instance = actual_class()
                    logger.debug(
                        "config_initialized",
                        config_class=actual_class.__name__,
                    )
        return cls._instance

    @classmethod
    def set(cls, config: BaseAgentConfig) -> None:
        """Set configuration singleton (thread-safe).

        Args:
            config: Configuration instance to set
        """
        with cls._lock:
            cls._instance = config
            logger.debug(
                "config_set",
                config_class=type(config).__name__,
            )

    @classmethod
    def reset(cls) -> None:
        """Reset configuration singleton (for testing).

        This method clears the singleton instance, allowing a fresh
        configuration to be created on next access.
        """
        with cls._lock:
            cls._instance = None
            logger.debug("config_reset")

    @classmethod
    def is_initialized(cls) -> bool:
        """Check if configuration has been initialized.

        Returns:
            True if configuration is initialized, False otherwise
        """
        return cls._instance is not None


# =============================================================================
# Backward-Compatible Functions
# =============================================================================

# Singleton instance (kept for backward compatibility, but uses ThreadSafeConfigHolder)
_base_config: Optional[BaseAgentConfig] = None


def get_base_config() -> BaseAgentConfig:
    """Get base configuration singleton (thread-safe).

    This function uses ThreadSafeConfigHolder internally to ensure
    thread-safe access to the configuration.

    Returns:
        BaseAgentConfig instance
    """
    return ThreadSafeConfigHolder.get(BaseAgentConfig)


def set_base_config(config: BaseAgentConfig) -> None:
    """Set base configuration singleton (thread-safe).

    Args:
        config: Configuration to set
    """
    ThreadSafeConfigHolder.set(config)


def reset_config() -> None:
    """Reset configuration singleton (for testing).

    Clears the singleton instance, allowing fresh configuration
    on next access.
    """
    ThreadSafeConfigHolder.reset()
