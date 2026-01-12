"""Configuration for Learning and Adaptation Service."""

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Service configuration loaded from environment variables."""

    # Service settings
    service_name: str = "learning-adaptation"
    service_port: int = 8020
    debug: bool = False

    # Redis settings - field names match env var names
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_PASSWORD: Optional[str] = Field(default=None)
    redis_cache_ttl: int = 3600  # 1 hour default TTL

    @property
    def redis_url(self) -> str:
        """Build Redis connection URL."""
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/0"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/0"

    # Kafka settings
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_consumer_group: str = "learning-adaptation-group"
    kafka_topics_feedback: str = "feedback-events"
    kafka_topics_interactions: str = "interaction-events"
    kafka_topics_adaptations: str = "adaptation-events"

    # Learning settings
    learning_batch_size: int = 100
    learning_min_samples: int = 10  # Min samples before learning
    learning_update_interval: int = 300  # 5 minutes
    pattern_similarity_threshold: float = 0.75

    # Adaptation settings
    adaptation_cache_ttl: int = 1800  # 30 minutes
    adaptation_max_history: int = 50
    adaptation_confidence_threshold: float = 0.7

    # LLM settings (for pattern analysis)
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    llm_provider: str = "openai"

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
