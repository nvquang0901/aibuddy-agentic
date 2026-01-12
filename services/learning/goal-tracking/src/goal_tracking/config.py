"""Configuration for Goal Tracking Service."""

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Service configuration loaded from environment variables."""

    # Service settings
    service_name: str = "goal-tracking"
    service_port: int = 8021
    debug: bool = False

    # Redis settings - field names match env var names
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_PASSWORD: Optional[str] = Field(default=None)
    redis_cache_ttl: int = 3600  # 1 hour

    @property
    def redis_url(self) -> str:
        """Build Redis connection URL."""
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/0"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/0"

    # Kafka settings
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_consumer_group: str = "goal-tracking-group"
    kafka_topics_progress: str = "progress-events"
    kafka_topics_notifications: str = "notification-events"
    kafka_topics_goals: str = "goal-events"

    # Goal settings
    default_goal_duration_days: int = 30
    max_milestones_per_goal: int = 20
    progress_update_threshold: float = 0.05  # 5% minimum change to trigger update

    # Notification settings
    reminder_check_interval: int = 3600  # 1 hour
    notification_batch_size: int = 100

    # Analytics settings
    analytics_retention_days: int = 365
    streak_grace_period_hours: int = 36  # Hours before streak breaks

    # Integration URLs
    learning_service_url: Optional[str] = None
    agent_tutor_url: Optional[str] = None

    # CORS settings
    cors_allowed_origins: str = "http://localhost:3000,http://localhost:8080"

    def get_cors_origins(self) -> list[str]:
        """Parse CORS origins from comma-separated string."""
        origins = [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]
        return origins if origins else ["*"]

    model_config = SettingsConfigDict(
        env_prefix="",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


settings = Settings()
