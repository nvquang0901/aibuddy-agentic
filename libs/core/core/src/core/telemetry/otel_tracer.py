"""
OpenTelemetry Tracer
Standard observability with OTLP export
"""
import logging
from contextlib import contextmanager
from typing import Optional, Any, Generator

from .config import get_telemetry_config

logger = logging.getLogger(__name__)

# Global tracer instance
_tracer = None
_initialized = False


class DummySpan:
    """Dummy span when OpenTelemetry is disabled."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set_attribute(self, key: str, value: Any):
        pass

    def add_event(self, name: str, attributes: dict = None):
        pass

    def set_status(self, status: Any):
        pass


class DummyTracer:
    """Dummy tracer when OpenTelemetry is disabled."""

    def start_as_current_span(self, name: str, **kwargs):
        return DummySpan()


def setup_otel():
    """
    Initialize OpenTelemetry tracing.
    Should be called once at app startup.
    """
    global _tracer, _initialized

    config = get_telemetry_config()

    if not config.otel_enabled:
        logger.info("[OpenTelemetry] Tracing disabled via OTEL_ENABLED=false")
        _tracer = DummyTracer()
        _initialized = True
        return

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.resources import Resource, SERVICE_NAME
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        # Create resource
        resource = Resource(attributes={
            SERVICE_NAME: config.otel_service_name
        })

        # Create tracer provider
        provider = TracerProvider(resource=resource)

        # Configure exporter if endpoint is provided
        if config.otel_endpoint:
            exporter = OTLPSpanExporter(endpoint=config.otel_endpoint)
            processor = BatchSpanProcessor(exporter)
            provider.add_span_processor(processor)

        # Set as global provider
        trace.set_tracer_provider(provider)

        # Get tracer
        _tracer = trace.get_tracer(config.otel_service_name)
        _initialized = True

        logger.info(f"[OpenTelemetry] Tracing enabled | Service: {config.otel_service_name}")

    except ImportError:
        logger.warning("[OpenTelemetry] opentelemetry packages not installed, using dummy tracer")
        _tracer = DummyTracer()
        _initialized = True

    except Exception as e:
        logger.error(f"[OpenTelemetry] Initialization failed: {e}")
        _tracer = DummyTracer()
        _initialized = True


def get_tracer():
    """Get the global tracer instance."""
    global _tracer, _initialized

    if not _initialized:
        setup_otel()

    return _tracer


@contextmanager
def create_span(name: str, attributes: dict = None) -> Generator[Any, None, None]:
    """
    Create a new span for tracing.

    Args:
        name: Span name
        attributes: Optional attributes to set

    Yields:
        The span context
    """
    tracer = get_tracer()

    with tracer.start_as_current_span(name) as span:
        if attributes and hasattr(span, 'set_attribute'):
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield span


def reset_otel_tracer() -> None:
    """Reset the global tracer for test isolation."""
    global _tracer, _initialized
    _tracer = None
    _initialized = False
