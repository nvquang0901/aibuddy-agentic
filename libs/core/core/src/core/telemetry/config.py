"""
Telemetry Configuration
Settings for Opik, OpenTelemetry, and Prometheus metrics
"""
from typing import Optional
from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TelemetryConfig(BaseSettings):
    """Telemetry configuration settings."""

    # Opik LLM Tracing
    use_opik: bool = Field(
        default=False,
        validation_alias=AliasChoices("USE_OPIK", "use_opik"),
        description="Enable Opik LLM tracing"
    )
    opik_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OPIK_API_KEY", "opik_api_key"),
        description="Opik API key"
    )
    opik_workspace: str = Field(
        default="default",
        validation_alias=AliasChoices("OPIK_WORKSPACE", "opik_workspace"),
        description="Opik workspace name"
    )

    # OpenTelemetry
    otel_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("OTEL_ENABLED", "otel_enabled"),
        description="Enable OpenTelemetry tracing"
    )
    otel_endpoint: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OTEL_EXPORTER_OTLP_ENDPOINT", "otel_exporter_otlp_endpoint"),
        description="OTLP exporter endpoint"
    )
    otel_service_name: str = Field(
        default="ai-buddy-agentic",
        validation_alias=AliasChoices("OTEL_SERVICE_NAME", "otel_service_name"),
        description="Service name for traces"
    )

    # Prometheus Metrics
    metrics_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("METRICS_ENABLED", "metrics_enabled"),
        description="Enable Prometheus metrics"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_telemetry_config() -> TelemetryConfig:
    """Get cached telemetry configuration (singleton)."""
    return TelemetryConfig()
