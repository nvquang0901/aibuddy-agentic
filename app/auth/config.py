"""
Authentication Configuration
JWT settings for token verification
"""
from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AuthConfig(BaseSettings):
    """JWT Authentication configuration."""

    jwt_secret: str = Field(
        default="your-secret-key-change-in-production",
        validation_alias=AliasChoices("JWT_SECRET", "jwt_secret"),
        description="Secret key for JWT signing"
    )
    jwt_algorithm: str = Field(
        default="HS256",
        validation_alias=AliasChoices("JWT_ALGORITHM", "jwt_algorithm"),
        description="JWT signing algorithm"
    )
    jwt_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("JWT_ENABLED", "jwt_enabled"),
        description="Enable/disable JWT authentication"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_auth_config() -> AuthConfig:
    """Get cached auth configuration (singleton)."""
    return AuthConfig()
