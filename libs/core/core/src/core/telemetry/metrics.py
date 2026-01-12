"""
Prometheus Metrics
Metrics collection for monitoring
"""
import logging
from typing import Optional
from functools import lru_cache

from .config import get_telemetry_config

logger = logging.getLogger(__name__)


class DummyCounter:
    """Dummy counter when metrics disabled."""

    def inc(self, amount: float = 1):
        pass

    def labels(self, **kwargs):
        return self


class DummyHistogram:
    """Dummy histogram when metrics disabled."""

    def observe(self, amount: float):
        pass

    def labels(self, **kwargs):
        return self


class DummyGauge:
    """Dummy gauge when metrics disabled."""

    def set(self, value: float):
        pass

    def inc(self, amount: float = 1):
        pass

    def dec(self, amount: float = 1):
        pass

    def labels(self, **kwargs):
        return self


class MetricsCollector:
    """
    Prometheus metrics collector.
    Provides counters, histograms, and gauges for monitoring.
    """

    def __init__(self):
        self._initialized = False
        self._enabled = False

        # Metrics
        self._request_total = None
        self._request_latency = None
        self._llm_tokens_total = None
        self._tts_cache_total = None
        self._active_connections = None

    def initialize(self):
        """Initialize metrics if enabled."""
        if self._initialized:
            return

        config = get_telemetry_config()

        if not config.metrics_enabled:
            logger.info("[Metrics] Prometheus metrics disabled")
            self._setup_dummy_metrics()
            self._initialized = True
            return

        try:
            from prometheus_client import Counter, Histogram, Gauge

            self._request_total = Counter(
                'aibuddy_request_total',
                'Total number of requests',
                ['method', 'endpoint', 'status']
            )

            self._request_latency = Histogram(
                'aibuddy_request_latency_seconds',
                'Request latency in seconds',
                ['method', 'endpoint'],
                buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
            )

            self._llm_tokens_total = Counter(
                'aibuddy_llm_tokens_total',
                'Total LLM tokens used',
                ['model', 'type']  # type: input/output
            )

            self._tts_cache_total = Counter(
                'aibuddy_tts_cache_total',
                'TTS cache hits and misses',
                ['result']  # result: hit/miss
            )

            self._active_connections = Gauge(
                'aibuddy_active_connections',
                'Number of active connections',
                ['type']  # type: websocket/sse
            )

            self._enabled = True
            self._initialized = True
            logger.info("[Metrics] Prometheus metrics enabled")

        except ImportError:
            logger.warning("[Metrics] prometheus_client not installed, using dummy metrics")
            self._setup_dummy_metrics()
            self._initialized = True

        except Exception as e:
            logger.error(f"[Metrics] Initialization failed: {e}")
            self._setup_dummy_metrics()
            self._initialized = True

    def _setup_dummy_metrics(self):
        """Setup dummy metrics when disabled or failed."""
        self._request_total = DummyCounter()
        self._request_latency = DummyHistogram()
        self._llm_tokens_total = DummyCounter()
        self._tts_cache_total = DummyCounter()
        self._active_connections = DummyGauge()

    def record_request(
        self,
        method: str,
        endpoint: str,
        status: int,
        latency: float
    ):
        """
        Record a request.

        Args:
            method: HTTP method
            endpoint: Request endpoint
            status: Response status code
            latency: Request latency in seconds
        """
        if not self._initialized:
            self.initialize()

        self._request_total.labels(
            method=method,
            endpoint=endpoint,
            status=str(status)
        ).inc()

        self._request_latency.labels(
            method=method,
            endpoint=endpoint
        ).observe(latency)

    def record_llm_tokens(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int
    ):
        """
        Record LLM token usage.

        Args:
            model: LLM model name
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
        """
        if not self._initialized:
            self.initialize()

        self._llm_tokens_total.labels(model=model, type='input').inc(input_tokens)
        self._llm_tokens_total.labels(model=model, type='output').inc(output_tokens)

    def record_tts_cache(self, hit: bool):
        """
        Record TTS cache hit/miss.

        Args:
            hit: True if cache hit, False if miss
        """
        if not self._initialized:
            self.initialize()

        result = 'hit' if hit else 'miss'
        self._tts_cache_total.labels(result=result).inc()

    def set_active_connections(self, connection_type: str, count: int):
        """
        Set active connection count.

        Args:
            connection_type: Type of connection (websocket, sse)
            count: Number of active connections
        """
        if not self._initialized:
            self.initialize()

        self._active_connections.labels(type=connection_type).set(count)


# Global metrics instance
_metrics: Optional[MetricsCollector] = None


@lru_cache(maxsize=1)
def get_metrics() -> MetricsCollector:
    """Get the global metrics collector (singleton)."""
    global _metrics
    if _metrics is None:
        _metrics = MetricsCollector()
        _metrics.initialize()
    return _metrics


def reset_metrics() -> None:
    """Reset the global metrics collector for test isolation."""
    global _metrics
    get_metrics.cache_clear()
    _metrics = None
