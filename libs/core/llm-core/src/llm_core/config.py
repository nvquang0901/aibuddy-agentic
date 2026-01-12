"""LLM Configuration."""

from typing import Optional, Literal
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """Configuration for LLM providers.

    Environment Variables:
        LLM_PROVIDER: LLM provider (openai or anthropic)
        OPENAI_API_KEY: OpenAI API key
        ANTHROPIC_API_KEY: Anthropic API key
        LLM_MODEL: Model name to use
        LLM_TEMPERATURE: Temperature for generation
        LLM_MAX_TOKENS: Maximum tokens in response
        OPENAI_API_BASE: OpenAI API base URL (for custom endpoints)
    """

    provider: Literal["openai", "anthropic"] = Field(
        default="openai",
        validation_alias=AliasChoices("LLM_PROVIDER", "llm_provider"),
        description="LLM provider to use",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "openai_api_key"),
        description="OpenAI API key",
    )
    anthropic_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "anthropic_api_key"),
        description="Anthropic API key",
    )
    model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("LLM_MODEL", "llm_model"),
        description="Model to use",
    )
    temperature: float = Field(
        default=0.7,
        validation_alias=AliasChoices("LLM_TEMPERATURE", "llm_temperature"),
        description="Temperature for generation",
    )
    max_tokens: int = Field(
        default=4096,
        validation_alias=AliasChoices("LLM_MAX_TOKENS", "llm_max_tokens"),
        description="Maximum tokens in response",
    )
    openai_api_base: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_BASE", "openai_api_base"),
        description="OpenAI API base URL (for custom endpoints)",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def api_key(self) -> Optional[str]:
        """Get the API key for the current provider."""
        if self.provider == "openai":
            return self.openai_api_key
        return self.anthropic_api_key

    @property
    def default_model(self) -> str:
        """Get default model for provider if not specified."""
        if self.model:
            return self.model
        if self.provider == "openai":
            return "gpt-4o-mini"
        return "claude-3-haiku-20240307"

    @property
    def recommended_max_tokens(self) -> int:
        """Get recommended max_tokens based on model and use case.

        Returns configured max_tokens, or intelligent default based on model:
        - For educational/chat use cases: Keep responses concise (512-2048)
        - Config value takes precedence
        """
        if self.max_tokens:
            return self.max_tokens

        # Intelligent defaults based on model context window
        # For student Q&A, shorter is better for readability
        model_lower = self.model.lower()

        if "gpt-4o" in model_lower or "gpt-4-turbo" in model_lower:
            return 1024  # Medium responses for modern models
        elif "gpt-3.5" in model_lower:
            return 512   # Shorter for older models
        elif "claude" in model_lower:
            return 2048  # Claude can handle longer responses
        else:
            return 1024  # Safe default


# Singleton instance
_config: Optional[LLMConfig] = None


def get_llm_config() -> LLMConfig:
    """Get LLM config singleton."""
    global _config
    if _config is None:
        _config = LLMConfig()
    return _config


def reset_llm_config() -> None:
    """Reset LLM config singleton (for testing)."""
    global _config
    _config = None
