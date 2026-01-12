"""
Telemetry Module
Combines Opik (LLM tracing) and OpenTelemetry (observability)
"""

from .config import TelemetryConfig, get_telemetry_config
from .opik_tracer import setup_opik, track, dummy_track
from .otel_tracer import setup_otel, get_tracer, create_span
from .metrics import get_metrics, MetricsCollector
from .decorators import trace

__all__ = [
    # Config
    "TelemetryConfig",
    "get_telemetry_config",
    # Opik
    "setup_opik",
    "track",
    "dummy_track",
    # OpenTelemetry
    "setup_otel",
    "get_tracer",
    "create_span",
    # Metrics
    "get_metrics",
    "MetricsCollector",
    # Decorators
    "trace",
]


def setup_telemetry():
    """Initialize all telemetry systems."""
    setup_opik()
    setup_otel()
