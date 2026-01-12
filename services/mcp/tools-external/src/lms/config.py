"""
LMS Configuration
Settings for LMS/SCORM integration
"""
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LMSConfig(BaseSettings):
    """
    LMS configuration settings.

    Environment Variables:
        LMS_BASE_URL: Base URL for LMS API
        LMS_API_KEY: API key for authentication
        LMS_URL_TTL: SCORM URL TTL in seconds (default: 1800 = 30 minutes)
        LMS_TIMEOUT: HTTP request timeout (default: 30)
    """

    base_url: str = Field(
        default="http://api-lms-dev.aibuddy.vn",
        description="LMS API base URL (matching aibuddy-ai)",
        validation_alias=AliasChoices("LMS_BASE_URL", "lms_base_url"),
    )
    api_key: str = Field(
        default="",
        description="LMS API key",
        validation_alias=AliasChoices("LMS_API_KEY", "lms_api_key"),
    )
    url_ttl: int = Field(
        default=1800,  # 30 minutes
        description="SCORM launch URL TTL in seconds",
        validation_alias=AliasChoices("LMS_URL_TTL", "lms_url_ttl"),
    )
    timeout: int = Field(
        default=30,
        description="HTTP request timeout in seconds",
        validation_alias=AliasChoices("LMS_TIMEOUT", "lms_timeout"),
    )
    signature_max_age: int = Field(
        default=300,
        description="Signature validity in seconds (default: 5 minutes)",
        validation_alias=AliasChoices("LMS_SIGNATURE_MAX_AGE", "lms_signature_max_age"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instance
_config: Optional[LMSConfig] = None


def get_lms_config() -> LMSConfig:
    """Get or create global LMS config instance"""
    global _config
    if _config is None:
        _config = LMSConfig()
    return _config


def reset_lms_config() -> None:
    """Reset LMS config singleton for test isolation."""
    global _config
    _config = None
