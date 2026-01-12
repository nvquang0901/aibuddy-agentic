"""Music Service Configuration."""
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MusicConfig(BaseSettings):
    """Configuration for Music Service."""

    default_threshold: float = 70.0
    database_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MUSIC_DATABASE_URL", "music_database_url"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instance
_config: Optional[MusicConfig] = None


def get_config() -> MusicConfig:
    """Get or create global MusicConfig instance."""
    global _config
    if _config is None:
        _config = MusicConfig()
    return _config


def reset_config() -> None:
    """Reset config singleton for test isolation."""
    global _config
    _config = None
