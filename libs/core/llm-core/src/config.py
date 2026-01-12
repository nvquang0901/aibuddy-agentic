"""
Configuration for LLM Core Package
"""
from typing import Optional, List
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMCoreConfig(BaseSettings):
    """Configuration settings for LLM Core"""

    # Model settings
    default_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("LLM_MODEL", "llm_model")
    )
    tokenizer_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("TOKENIZER_MODEL", "tokenizer_model")
    )

    # Token budget defaults
    default_system_tokens: int = Field(default=1000)
    default_task_tokens: int = Field(default=500)
    default_search_tokens: int = Field(default=2000)
    default_history_tokens: int = Field(default=1500)
    default_query_tokens: int = Field(default=500)
    default_response_tokens: int = Field(default=2500)

    # Prompt library settings
    prompts_base_path: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("PROMPTS_BASE_PATH", "prompts_base_path")
    )
    enable_hot_reload: bool = Field(
        default=True,
        validation_alias=AliasChoices("ENABLE_HOT_RELOAD", "enable_hot_reload")
    )

    # Cache settings
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")
    enable_caching: bool = Field(default=True)

    # Validation
    strict_validation: bool = Field(
        default=True,
        description="Raise error on undefined variables"
    )

    # Valid subjects and tasks
    valid_subjects: List[str] = Field(
        default=["ttnt", "vhnt", "htlt", "sd", "block"]
    )
    valid_tasks: List[str] = Field(
        default=["question_answering", "quiz_creation", "quiz_evaluation"]
    )

    # Grade ranges
    min_grade: int = Field(default=1)
    max_grade: int = Field(default=12)

    # Token warning threshold
    token_warning_threshold: float = Field(
        default=0.8,
        description="Warn when token utilization exceeds this percentage"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instance
config = LLMCoreConfig()


def get_config() -> LLMCoreConfig:
    """Get the global config instance"""
    return config
