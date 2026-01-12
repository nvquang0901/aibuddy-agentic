"""
Agent Behavior Configuration
Configurable settings for agent behaviors
"""
from typing import Optional, List
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator

from .enums import (
    IntentDetectionMode,
    KBSearchStrategy,
    ToolSelectionMode,
    DifficultyLevel,
    HINT_LIMITS,
)


class AgentBehaviorConfig(BaseSettings):
    """
    Configurable behavior system for agents.

    All settings can be configured via environment variables with AGENT_ prefix.
    Example: AGENT_INTENT_DETECTION_MODE=hybrid
    """

    # === Intent Detection ===
    intent_detection_mode: IntentDetectionMode = Field(
        default=IntentDetectionMode.HYBRID,
        description="How to detect user intent: keyword, llm, hybrid, or keyword_verify",
    )
    intent_confidence_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for keyword detection before LLM fallback (0.0-1.0)",
    )

    # === KB Search ===
    kb_search_strategy: KBSearchStrategy = Field(
        default=KBSearchStrategy.PREFETCH_PLUS_LLM,
        description="KB search strategy: always, intent_based, llm_decides, or prefetch_plus_llm",
    )
    kb_prefetch_enabled: bool = Field(
        default=True,
        description="Whether to prefetch KB results before ReAct loop",
    )
    kb_max_additional_searches: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum additional KB searches allowed in ReAct loop (0-10)",
    )

    # === Tool Selection ===
    tool_selection_mode: ToolSelectionMode = Field(
        default=ToolSelectionMode.GUIDED,
        description="Tool selection mode: fixed, guided, or llm",
    )
    allowed_tools: List[str] = Field(
        default=["kb_search", "calculate", "respond"],
        description="List of tools allowed for the agent",
    )

    # === ReAct Loop ===
    enable_react_loop: bool = Field(
        default=True,
        description="Enable ReAct reasoning loop (False = fixed pipeline)",
    )
    max_iterations: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum ReAct loop iterations (1-20)",
    )

    # === Guardrails ===
    enforce_kb_search_for_learning: bool = Field(
        default=True,
        description="Enforce KB search for learning-related queries",
    )
    enforce_hint_policy: bool = Field(
        default=True,
        description="Enforce hint limits per difficulty level",
    )

    # === Hint Policy ===
    max_hints_easy: int = Field(
        default=HINT_LIMITS[DifficultyLevel.EASY],
        description="Maximum hints for easy questions",
    )
    max_hints_medium: int = Field(
        default=HINT_LIMITS[DifficultyLevel.MEDIUM],
        description="Maximum hints for medium questions",
    )
    max_hints_hard: int = Field(
        default=HINT_LIMITS[DifficultyLevel.HARD],
        description="Maximum hints for hard questions",
    )

    # === Profile ===
    profile: Optional[str] = Field(
        default=None,
        description="Configuration profile name: production, balanced, or experimental",
    )

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        use_enum_values=True,
    )

    def get_max_hints(self, difficulty: DifficultyLevel) -> int:
        """Get maximum hints for a difficulty level."""
        if difficulty == DifficultyLevel.EASY:
            return self.max_hints_easy
        elif difficulty == DifficultyLevel.MEDIUM:
            return self.max_hints_medium
        else:
            return self.max_hints_hard

    def is_deterministic_mode(self) -> bool:
        """Check if current config uses deterministic (non-LLM) modes."""
        return (
            self.intent_detection_mode == IntentDetectionMode.KEYWORD
            and self.kb_search_strategy in [KBSearchStrategy.ALWAYS, KBSearchStrategy.INTENT_BASED]
            and self.tool_selection_mode == ToolSelectionMode.FIXED_PIPELINE
            and not self.enable_react_loop
        )


# Global config instance
_config: Optional[AgentBehaviorConfig] = None


def get_config() -> AgentBehaviorConfig:
    """Get or create global config instance."""
    global _config
    if _config is None:
        _config = AgentBehaviorConfig()
    return _config


def reset_config() -> None:
    """Reset global config instance (useful for testing)."""
    global _config
    _config = None
