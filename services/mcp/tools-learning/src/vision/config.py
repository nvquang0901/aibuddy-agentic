"""Vision Service Configuration."""
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _get_openai_api_key() -> Optional[str]:
    """Get OpenAI API key from centralized LLMConfig."""
    try:
        from llm_core import get_llm_config
        return get_llm_config().openai_api_key
    except Exception:
        return None


class VisionConfig(BaseSettings):
    """Configuration for Vision Service."""

    openai_api_key: Optional[str] = Field(
        default_factory=_get_openai_api_key,
        validation_alias=AliasChoices("OPENAI_API_KEY", "openai_api_key"),
    )
    model: str = Field(
        default="gpt-4o",
        validation_alias=AliasChoices("VISION_MODEL", "vision_model"),
        description="OpenAI model for vision analysis"
    )
    max_images: int = Field(
        default=5,
        validation_alias=AliasChoices("VISION_MAX_IMAGES", "vision_max_images"),
        description="Maximum images per request"
    )
    max_tokens: int = Field(
        default=4096,
        validation_alias=AliasChoices("VISION_MAX_TOKENS", "vision_max_tokens"),
        description="Maximum tokens for response"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instance
_config: Optional[VisionConfig] = None


def get_config() -> VisionConfig:
    """Get or create global VisionConfig instance."""
    global _config
    if _config is None:
        _config = VisionConfig()
    return _config


def reset_config() -> None:
    """Reset config singleton for test isolation."""
    global _config
    _config = None
