"""
MinIO Configuration
Settings for PDF storage service
"""
import json
from typing import Optional, Dict
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices, Field, field_validator


class MinIOConfig(BaseSettings):
    """
    MinIO configuration settings.

    Environment Variables:
        MINIO_ENDPOINT: MinIO server endpoint (default: minio:9000)
        MINIO_ACCESS_KEY: Access key for authentication
        MINIO_SECRET_KEY: Secret key for authentication
        MINIO_SECURE: Use HTTPS (default: False)
        MINIO_BUCKET: Bucket name for books (default: aibuddy-books)
        MINIO_URL_TTL: Presigned URL TTL in seconds (default: 60)
    """

    endpoint: str = Field(
        default="minio:9000",
        description="MinIO server endpoint",
        validation_alias=AliasChoices("MINIO_ENDPOINT", "minio_endpoint"),
    )
    access_key: str = Field(
        default="minioadmin",
        description="MinIO access key",
        validation_alias=AliasChoices("MINIO_ACCESS_KEY", "minio_access_key"),
    )
    secret_key: str = Field(
        default="minioadmin",
        description="MinIO secret key",
        validation_alias=AliasChoices("MINIO_SECRET_KEY", "minio_secret_key"),
    )
    secure: bool = Field(
        default=False,
        description="Use HTTPS connection",
        validation_alias=AliasChoices("MINIO_SECURE", "minio_secure"),
    )
    bucket: str = Field(
        default="aibuddy-books",
        description="Bucket name for PDF books",
        validation_alias=AliasChoices("MINIO_BUCKET", "minio_bucket"),
    )
    url_ttl: int = Field(
        default=60,
        description="Presigned URL TTL in seconds",
        validation_alias=AliasChoices("MINIO_URL_TTL", "minio_url_ttl"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Default practice page numbers (can be overridden via environment)
DEFAULT_PRACTICE_PAGE_NUMBERS = {
    "1": {
        "1": 2, "3": 2, "4": 2, "5": 3, "6": 2, "7": 2,
        "8": 3, "9": 3, "10": 2, "11": 3, "12": 2, "13": 2
    },
    "2": {
        "2": 3, "3": 3, "4": 3, "5": 3, "8": 3
    },
    "3": {
        "2": 4
    }
}


class PracticeConfig(BaseSettings):
    """
    Practice data configuration.

    Environment Variables:
        PRACTICE_PAGE_NUMBERS: JSON string of page numbers by class/lesson
        PRACTICE_DEFAULT_PAGE: Default page number if not found
    """

    page_numbers_json: Optional[str] = Field(
        default=None,
        description="JSON string of practice page numbers: {class: {lesson: page}}",
        validation_alias=AliasChoices("PRACTICE_PAGE_NUMBERS", "practice_page_numbers"),
    )
    default_page: int = Field(
        default=1,
        description="Default page number when not found in mapping",
        validation_alias=AliasChoices("PRACTICE_DEFAULT_PAGE", "practice_default_page"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("page_numbers_json", mode="before")
    @classmethod
    def validate_json(cls, v: Optional[str]) -> Optional[str]:
        """Validate JSON string is parseable"""
        if v is not None:
            try:
                json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON for practice_page_numbers: {e}")
        return v

    def get_page_numbers(self) -> Dict[str, Dict[str, int]]:
        """Get practice page numbers, with fallback to defaults."""
        if self.page_numbers_json:
            try:
                return json.loads(self.page_numbers_json)
            except json.JSONDecodeError:
                pass
        return DEFAULT_PRACTICE_PAGE_NUMBERS

    def get_page_number(self, class_num: int, lesson_num: int) -> int:
        """Get page number for a specific class and lesson."""
        page_numbers = self.get_page_numbers()
        return page_numbers.get(
            str(class_num), {}
        ).get(str(lesson_num), self.default_page)


# Global config instances
_config: Optional[MinIOConfig] = None
_practice_config: Optional[PracticeConfig] = None


def get_minio_config() -> MinIOConfig:
    """Get or create global MinIO config instance"""
    global _config
    if _config is None:
        _config = MinIOConfig()
    return _config


def get_practice_config() -> PracticeConfig:
    """Get or create global Practice config instance"""
    global _practice_config
    if _practice_config is None:
        _practice_config = PracticeConfig()
    return _practice_config


def reset_minio_config() -> None:
    """Reset MinIO config singleton for test isolation."""
    global _config
    _config = None


def reset_practice_config() -> None:
    """Reset Practice config singleton for test isolation."""
    global _practice_config
    _practice_config = None


def reset_all_configs() -> None:
    """Reset all config singletons for test isolation."""
    reset_minio_config()
    reset_practice_config()
