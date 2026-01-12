"""
Redis Configuration
Settings for Redis connection, job queue, and rate limiting
"""
from typing import Optional, Dict
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RedisConfig(BaseSettings):
    """
    Redis configuration settings.

    Environment Variables:
        REDIS_URL: Full Redis URL (redis://host:port)
        REDIS_HOST: Redis hostname (default: localhost)
        REDIS_PORT: Redis port (default: 6379)
        REDIS_PASSWORD: Redis password (optional)
        REDIS_DB: Redis database number (default: 0)

    Job Queue Settings:
        REDIS_JOB_TTL: Job data TTL in seconds (default: 600)
        REDIS_JOB_MAX_RETRIES: Max retry attempts (default: 3)
        REDIS_JOB_CLEANUP_INTERVAL: Cleanup interval in seconds (default: 60)

    Rate Limit Settings:
        REDIS_RATE_LIMIT_WINDOW: Window size in seconds (default: 60)
        REDIS_RATE_LIMIT_DEFAULT: Default requests per window (default: 100)
        REDIS_RATE_LIMIT_CHAT: Chat endpoint limit (default: 20)
        REDIS_RATE_LIMIT_TTS: TTS endpoint limit (default: 30)
        REDIS_RATE_LIMIT_STT: STT endpoint limit (default: 30)
    """

    # Connection settings (field names without redis_ prefix to work with env_prefix)
    url: Optional[str] = Field(
        default=None,
        description="Full Redis URL (overrides host/port)"
    )
    host: str = Field(default="localhost", description="Redis hostname")
    port: int = Field(default=6379, description="Redis port")
    password: Optional[str] = Field(default=None, description="Redis password")
    db: int = Field(default=0, description="Redis database number")

    # Job queue settings
    job_ttl: int = Field(
        default=600,
        description="Job data TTL in seconds"
    )
    job_max_retries: int = Field(
        default=3,
        description="Maximum retry attempts for failed jobs"
    )
    job_cleanup_interval: int = Field(
        default=60,
        description="Interval for cleaning up stuck jobs (seconds)"
    )
    job_backoff_base: float = Field(
        default=2.0,
        description="Base for exponential backoff calculation"
    )
    job_initial_delay: float = Field(
        default=1.0,
        description="Initial delay for first retry (seconds)"
    )

    # Chat history settings
    chat_history_ttl: int = Field(
        default=86400,
        description="Chat history TTL in seconds (default: 24 hours)"
    )
    chat_max_messages: int = Field(
        default=100,
        description="Maximum messages per session"
    )

    # Rate limit settings
    rate_limit_window: int = Field(
        default=60,
        description="Rate limit window in seconds"
    )
    rate_limit_default: int = Field(
        default=100,
        description="Default requests allowed per window"
    )
    rate_limit_chat: int = Field(
        default=20,
        description="Chat endpoint requests per window"
    )
    rate_limit_tts: int = Field(
        default=30,
        description="TTS endpoint requests per window"
    )
    rate_limit_stt: int = Field(
        default=30,
        description="STT endpoint requests per window"
    )
    rate_limit_stream: int = Field(
        default=10,
        description="Streaming endpoint requests per window"
    )

    # Session API rate limits (PRD 9.1)
    rate_limit_sessions_list: int = Field(
        default=100,
        description="List sessions requests per window"
    )
    rate_limit_sessions_create: int = Field(
        default=10,
        description="Create session requests per window"
    )
    rate_limit_sessions_search: int = Field(
        default=30,
        description="Search sessions requests per window"
    )

    model_config = SettingsConfigDict(
        env_prefix="REDIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_url(self) -> str:
        """
        Get Redis connection URL.

        Returns:
            Redis URL string
        """
        if self.url:
            return self.url

        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"

    def get_endpoint_limits(self) -> Dict[str, int]:
        """
        Get endpoint-specific rate limits.

        Returns:
            Dictionary mapping endpoint patterns to limits
        """
        return {
            "/api/chat": self.rate_limit_chat,
            "/api/chat/stream": self.rate_limit_stream,
            "/api/speak/tts": self.rate_limit_tts,
            "/api/speak/stt": self.rate_limit_stt,
            "/ws/chat": self.rate_limit_stream,
            # Session API limits (PRD 9.1)
            "/api/sessions": self.rate_limit_sessions_list,
            "/api/sessions/search": self.rate_limit_sessions_search,
            "default": self.rate_limit_default,
        }


# Global config instance
_config: Optional[RedisConfig] = None


def get_redis_config() -> RedisConfig:
    """Get or create global Redis config instance"""
    global _config
    if _config is None:
        _config = RedisConfig()
    return _config


def reset_redis_config() -> None:
    """
    Reset the Redis config for test isolation.

    This allows a fresh config to be created on next access.
    """
    global _config
    _config = None
