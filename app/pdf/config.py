"""
MinIO Configuration for PDF storage
"""
import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
import structlog

logger = structlog.get_logger(__name__)


class MinIOConfig(BaseSettings):
    """MinIO configuration settings from environment variables."""

    endpoint: str = Field(
        default="minio:9000",
        description="MinIO server endpoint",
        alias="MINIO_ENDPOINT",
    )
    access_key: str = Field(
        default="minioadmin",
        description="MinIO access key",
        alias="MINIO_ACCESS_KEY",
    )
    secret_key: str = Field(
        default="minioadmin",
        description="MinIO secret key",
        alias="MINIO_SECRET_KEY",
    )
    secure: bool = Field(
        default=False,
        description="Use HTTPS connection",
        alias="MINIO_SECURE",
    )
    bucket: str = Field(
        default="aibuddy-books",
        description="Bucket name for PDF books",
        alias="MINIO_BUCKET",
    )

    @field_validator("endpoint", mode="before")
    @classmethod
    def strip_http_prefix(cls, v: str) -> str:
        """Strip http:// or https:// prefix from endpoint."""
        if v.startswith("http://"):
            return v[7:]
        if v.startswith("https://"):
            return v[8:]
        return v

    class Config:
        env_file = ".env"
        extra = "ignore"
        populate_by_name = True


# Global config instance
_config: Optional[MinIOConfig] = None


def get_minio_config() -> MinIOConfig:
    """Get or create global MinIO config instance."""
    global _config
    if _config is None:
        _config = MinIOConfig()
        # Log config for debugging (mask credentials)
        logger.info(
            "minio_config_initialized",
            endpoint=_config.endpoint,
            bucket=_config.bucket,
            secure=_config.secure,
            access_key_set=bool(_config.access_key),
            secret_key_set=bool(_config.secret_key),
            access_key_prefix=_config.access_key[:4] + "***" if _config.access_key else None,
        )
    return _config
