"""Context truncation configuration."""

from typing import List
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ContextConfig(BaseSettings):
    """Configuration for context management."""

    # Token limits
    max_context_tokens: int = Field(
        default=20000,  # Max tokens for context
        validation_alias=AliasChoices("CONTEXT_MAX_CONTEXT_TOKENS", "context_max_context_tokens"),
    )
    trigger_threshold: float = Field(
        default=0.9,  # Trigger at 90% of max
        validation_alias=AliasChoices("CONTEXT_TRIGGER_THRESHOLD", "context_trigger_threshold"),
    )
    target_after_truncation: float = Field(
        default=0.6,  # Target 60% after truncation
        validation_alias=AliasChoices("CONTEXT_TARGET_AFTER_TRUNCATION", "context_target_after_truncation"),
    )

    # Sliding window
    window_size: int = Field(
        default=10,  # Number of recent messages to keep
        validation_alias=AliasChoices("CONTEXT_WINDOW_SIZE", "context_window_size"),
    )
    min_messages: int = Field(
        default=3,  # Minimum messages to preserve
        validation_alias=AliasChoices("CONTEXT_MIN_MESSAGES", "context_min_messages"),
    )

    # Protected content
    protect_system_prompt: bool = Field(
        default=True,
        validation_alias=AliasChoices("CONTEXT_PROTECT_SYSTEM_PROMPT", "context_protect_system_prompt"),
    )
    protect_tool_definitions: bool = Field(
        default=True,
        validation_alias=AliasChoices("CONTEXT_PROTECT_TOOL_DEFINITIONS", "context_protect_tool_definitions"),
    )
    protect_latest_query: bool = Field(
        default=True,
        validation_alias=AliasChoices("CONTEXT_PROTECT_LATEST_QUERY", "context_protect_latest_query"),
    )

    # Summarization
    enable_summarization: bool = Field(
        default=True,
        validation_alias=AliasChoices("CONTEXT_ENABLE_SUMMARIZATION", "context_enable_summarization"),
    )
    summary_max_tokens: int = Field(
        default=500,
        validation_alias=AliasChoices("CONTEXT_SUMMARY_MAX_TOKENS", "context_summary_max_tokens"),
    )
    summarize_threshold: int = Field(
        default=5,  # Summarize after this many truncations
        validation_alias=AliasChoices("CONTEXT_SUMMARIZE_THRESHOLD", "context_summarize_threshold"),
    )

    # Token counting
    tokens_per_character: float = Field(
        default=0.25,  # Rough estimate: 4 chars per token
        validation_alias=AliasChoices("CONTEXT_TOKENS_PER_CHARACTER", "context_tokens_per_character"),
    )
    model_name: str = Field(
        default="gpt-4o-mini",  # For tiktoken
        validation_alias=AliasChoices("CONTEXT_MODEL_NAME", "context_model_name"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def trigger_tokens(self) -> int:
        """Get token count that triggers truncation."""
        return int(self.max_context_tokens * self.trigger_threshold)

    @property
    def target_tokens(self) -> int:
        """Get target token count after truncation."""
        return int(self.max_context_tokens * self.target_after_truncation)
