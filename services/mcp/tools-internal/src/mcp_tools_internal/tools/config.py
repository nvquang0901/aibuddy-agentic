"""Tools configuration."""

from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ToolsConfig(BaseSettings):
    """Configuration for all tools."""

    # SCORM API - configure via SCORM_API_URL env var
    scorm_api_url: str = Field(
        default="",
        validation_alias=AliasChoices("SCORM_API_URL", "scorm_api_url"),
        description="SCORM API URL - must be configured for SCORM tools to work"
    )
    scorm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("SCORM_API_KEY", "scorm_api_key")
    )

    # Book API - configure via BOOK_API_URL env var
    book_api_url: str = Field(
        default="",
        validation_alias=AliasChoices("BOOK_API_URL", "book_api_url"),
        description="Book API URL - must be configured for book tools to work"
    )
    book_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("BOOK_API_KEY", "book_api_key")
    )

    # Weather API
    weather_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("WEATHER_API_KEY", "weather_api_key")
    )
    weather_api_url: str = Field(
        default="https://api.openweathermap.org/data/2.5",
        validation_alias=AliasChoices("WEATHER_API_URL", "weather_api_url")
    )

    # DateTime settings
    default_timezone: str = Field(
        default="Asia/Ho_Chi_Minh",
        validation_alias=AliasChoices("TOOLS_INTERNAL_DEFAULT_TIMEZONE", "default_timezone"),
        description="Default timezone for datetime tools"
    )

    # Security settings
    allowed_hosts: str = Field(
        default="*",
        validation_alias=AliasChoices("TOOLS_INTERNAL_ALLOWED_HOSTS", "allowed_hosts"),
        description="Comma-separated list of allowed hosts, or * for all"
    )

    # Input validation settings
    max_date_input_length: int = Field(
        default=100,
        validation_alias=AliasChoices("TOOLS_INTERNAL_MAX_DATE_INPUT_LENGTH", "max_date_input_length"),
        description="Maximum length for date input strings"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
