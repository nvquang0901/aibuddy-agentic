"""Metrics Aggregator - Prometheus/OpenTelemetry integration."""

import asyncio
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Generator, List, Optional, Union

import structlog

from resource_optimization.models import (
    MetricType,
    MetricDefinition,
    MetricValue,
    MetricSeries,
)

logger = structlog.get_logger(__name__)


class MetricBackend(ABC):
    """Abstract metric backend interface."""

    @abstractmethod
    def counter(self, name: str, value: float = 1, labels: Optional[Dict[str, str]] = None):
        """Increment counter."""
        pass

    @abstractmethod
    def gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Set gauge value."""
        pass

    @abstractmethod
    def histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Observe histogram value."""
        pass

    @abstractmethod
    def summary(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Observe summary value."""
        pass


class InMemoryBackend(MetricBackend):
    """In-memory metrics backend for development/testing."""

    def __init__(self, max_values: int = 10000):
        """Initialize in-memory backend.

        Args:
            max_values: Maximum values to keep per metric
        """
        self.max_values = max_values
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._summaries: Dict[str, List[float]] = defaultdict(list)
        self._labels: Dict[str, Dict[str, str]] = {}

    def _make_key(self, name: str, labels: Optional[Dict[str, str]]) -> str:
        """Make metric key with labels."""
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}"

    def counter(self, name: str, value: float = 1, labels: Optional[Dict[str, str]] = None):
        key = self._make_key(name, labels)
        self._counters[key] += value
        if labels:
            self._labels[key] = labels

    def gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        key = self._make_key(name, labels)
        self._gauges[key] = value
        if labels:
            self._labels[key] = labels

    def histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        key = self._make_key(name, labels)
        self._histograms[key].append(value)
        if len(self._histograms[key]) > self.max_values:
            self._histograms[key] = self._histograms[key][-self.max_values:]
        if labels:
            self._labels[key] = labels

    def summary(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        key = self._make_key(name, labels)
        self._summaries[key].append(value)
        if len(self._summaries[key]) > self.max_values:
            self._summaries[key] = self._summaries[key][-self.max_values:]
        if labels:
            self._labels[key] = labels

    def get_counter(self, name: str, labels: Optional[Dict[str, str]] = None) -> float:
        """Get counter value."""
        return self._counters.get(self._make_key(name, labels), 0)

    def get_gauge(self, name: str, labels: Optional[Dict[str, str]] = None) -> Optional[float]:
        """Get gauge value."""
        return self._gauges.get(self._make_key(name, labels))

    def get_histogram_values(self, name: str, labels: Optional[Dict[str, str]] = None) -> List[float]:
        """Get histogram values."""
        return self._histograms.get(self._make_key(name, labels), [])

    def get_all_metrics(self) -> Dict[str, Any]:
        """Get all metrics."""
        return {
            "counters": dict(self._counters),
            "gauges": dict(self._gauges),
            "histograms": {k: {"count": len(v), "sum": sum(v), "values": v[-100:]}
                         for k, v in self._histograms.items()},
            "summaries": {k: {"count": len(v), "sum": sum(v)}
                         for k, v in self._summaries.items()},
        }


class PrometheusBackend(MetricBackend):
    """Prometheus metrics backend."""

    def __init__(self, prefix: str = "app"):
        """Initialize Prometheus backend.

        Args:
            prefix: Metric name prefix
        """
        self.prefix = prefix
        self._metrics: Dict[str, Any] = {}

        try:
            from prometheus_client import Counter, Gauge, Histogram, Summary
            self._Counter = Counter
            self._Gauge = Gauge
            self._Histogram = Histogram
            self._Summary = Summary
            self._available = True
        except ImportError:
            logger.warning("prometheus_client not installed")
            self._available = False

    def _get_or_create(self, metric_type: str, name: str, labels: List[str] = None):
        """Get or create a Prometheus metric."""
        if not self._available:
            return None

        full_name = f"{self.prefix}_{name}"
        if full_name not in self._metrics:
            label_names = labels or []
            if metric_type == "counter":
                self._metrics[full_name] = self._Counter(full_name, name, label_names)
            elif metric_type == "gauge":
                self._metrics[full_name] = self._Gauge(full_name, name, label_names)
            elif metric_type == "histogram":
                self._metrics[full_name] = self._Histogram(full_name, name, label_names)
            elif metric_type == "summary":
                self._metrics[full_name] = self._Summary(full_name, name, label_names)

        return self._metrics[full_name]

    def counter(self, name: str, value: float = 1, labels: Optional[Dict[str, str]] = None):
        metric = self._get_or_create("counter", name, list(labels.keys()) if labels else None)
        if metric:
            if labels:
                metric.labels(**labels).inc(value)
            else:
                metric.inc(value)

    def gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        metric = self._get_or_create("gauge", name, list(labels.keys()) if labels else None)
        if metric:
            if labels:
                metric.labels(**labels).set(value)
            else:
                metric.set(value)

    def histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        metric = self._get_or_create("histogram", name, list(labels.keys()) if labels else None)
        if metric:
            if labels:
                metric.labels(**labels).observe(value)
            else:
                metric.observe(value)

    def summary(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        metric = self._get_or_create("summary", name, list(labels.keys()) if labels else None)
        if metric:
            if labels:
                metric.labels(**labels).observe(value)
            else:
                metric.observe(value)


class OpenTelemetryBackend(MetricBackend):
    """OpenTelemetry metrics backend."""

    def __init__(self, service_name: str = "app"):
        """Initialize OpenTelemetry backend.

        Args:
            service_name: Service name
        """
        self.service_name = service_name
        self._meter = None
        self._metrics: Dict[str, Any] = {}

        try:
            from opentelemetry import metrics
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.resources import Resource

            resource = Resource.create({"service.name": service_name})
            provider = MeterProvider(resource=resource)
            metrics.set_meter_provider(provider)
            self._meter = metrics.get_meter(service_name)
            self._available = True
        except ImportError:
            logger.warning("opentelemetry packages not installed")
            self._available = False

    def _get_or_create(self, metric_type: str, name: str):
        """Get or create an OpenTelemetry metric."""
        if not self._available or not self._meter:
            return None

        if name not in self._metrics:
            if metric_type == "counter":
                self._metrics[name] = self._meter.create_counter(name)
            elif metric_type == "gauge":
                self._metrics[name] = self._meter.create_up_down_counter(name)
            elif metric_type == "histogram":
                self._metrics[name] = self._meter.create_histogram(name)

        return self._metrics.get(name)

    def counter(self, name: str, value: float = 1, labels: Optional[Dict[str, str]] = None):
        metric = self._get_or_create("counter", name)
        if metric:
            metric.add(value, labels or {})

    def gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        # OpenTelemetry uses up_down_counter for gauge-like behavior
        metric = self._get_or_create("gauge", name)
        if metric:
            # This is a simplification - proper implementation would track state
            metric.add(value, labels or {})

    def histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        metric = self._get_or_create("histogram", name)
        if metric:
            metric.record(value, labels or {})

    def summary(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        # OpenTelemetry doesn't have Summary, use Histogram
        self.histogram(name, value, labels)


class MetricsAggregator:
    """Central metrics aggregation and management."""

    def __init__(
        self,
        backend: Optional[MetricBackend] = None,
        enable_prometheus: bool = False,
        enable_opentelemetry: bool = False,
    ):
        """Initialize metrics aggregator.

        Args:
            backend: Custom backend
            enable_prometheus: Enable Prometheus
            enable_opentelemetry: Enable OpenTelemetry
        """
        self._backends: List[MetricBackend] = []

        # Always have in-memory backend
        self._memory_backend = InMemoryBackend()
        self._backends.append(self._memory_backend)

        if backend:
            self._backends.append(backend)

        if enable_prometheus:
            self._backends.append(PrometheusBackend())

        if enable_opentelemetry:
            self._backends.append(OpenTelemetryBackend())

        # Metric definitions
        self._definitions: Dict[str, MetricDefinition] = {}

        # Time series data
        self._series: Dict[str, MetricSeries] = {}

    def define(
        self,
        name: str,
        metric_type: MetricType,
        description: str = "",
        unit: str = "",
        labels: Optional[List[str]] = None,
    ):
        """Define a metric.

        Args:
            name: Metric name
            metric_type: Metric type
            description: Description
            unit: Unit of measurement
            labels: Label names
        """
        self._definitions[name] = MetricDefinition(
            name=name,
            type=metric_type,
            description=description,
            unit=unit,
            labels=labels or [],
        )

    def counter(
        self,
        name: str,
        value: float = 1,
        labels: Optional[Dict[str, str]] = None,
    ):
        """Increment a counter.

        Args:
            name: Metric name
            value: Increment value
            labels: Labels
        """
        for backend in self._backends:
            backend.counter(name, value, labels)

        self._record_series(name, value, labels)

    def gauge(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ):
        """Set a gauge value.

        Args:
            name: Metric name
            value: Gauge value
            labels: Labels
        """
        for backend in self._backends:
            backend.gauge(name, value, labels)

        self._record_series(name, value, labels)

    def histogram(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ):
        """Record a histogram value.

        Args:
            name: Metric name
            value: Observed value
            labels: Labels
        """
        for backend in self._backends:
            backend.histogram(name, value, labels)

        self._record_series(name, value, labels)

    def summary(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ):
        """Record a summary value.

        Args:
            name: Metric name
            value: Observed value
            labels: Labels
        """
        for backend in self._backends:
            backend.summary(name, value, labels)

        self._record_series(name, value, labels)

    @contextmanager
    def timer(
        self,
        name: str,
        labels: Optional[Dict[str, str]] = None,
    ) -> Generator[None, None, None]:
        """Context manager for timing operations.

        Args:
            name: Metric name
            labels: Labels

        Yields:
            None
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            duration = time.perf_counter() - start
            self.histogram(name, duration, labels)

    def _record_series(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]],
    ):
        """Record value in time series.

        Args:
            name: Metric name
            value: Value
            labels: Labels
        """
        key = self._make_series_key(name, labels)
        if key not in self._series:
            self._series[key] = MetricSeries(name=name, labels=labels or {})

        self._series[key].add(value)

        # Limit series length
        if len(self._series[key].values) > 10000:
            self._series[key].values = self._series[key].values[-10000:]

    def _make_series_key(self, name: str, labels: Optional[Dict[str, str]]) -> str:
        """Make series key."""
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}"

    def get_series(
        self,
        name: str,
        labels: Optional[Dict[str, str]] = None,
        minutes: Optional[int] = None,
    ) -> Optional[MetricSeries]:
        """Get metric time series.

        Args:
            name: Metric name
            labels: Labels
            minutes: Filter to last N minutes

        Returns:
            MetricSeries or None
        """
        key = self._make_series_key(name, labels)
        series = self._series.get(key)

        if series and minutes:
            cutoff = datetime.utcnow() - timedelta(minutes=minutes)
            filtered_values = [
                (ts, v) for ts, v in series.values
                if ts >= cutoff
            ]
            filtered_series = MetricSeries(name=series.name, labels=series.labels)
            filtered_series.values = filtered_values
            return filtered_series

        return series

    def get_all_metrics(self) -> Dict[str, Any]:
        """Get all metrics from memory backend.

        Returns:
            All metrics
        """
        return self._memory_backend.get_all_metrics()

    def get_counter(
        self,
        name: str,
        labels: Optional[Dict[str, str]] = None,
    ) -> float:
        """Get counter value.

        Args:
            name: Metric name
            labels: Labels

        Returns:
            Counter value
        """
        return self._memory_backend.get_counter(name, labels)

    def get_gauge(
        self,
        name: str,
        labels: Optional[Dict[str, str]] = None,
    ) -> Optional[float]:
        """Get gauge value.

        Args:
            name: Metric name
            labels: Labels

        Returns:
            Gauge value
        """
        return self._memory_backend.get_gauge(name, labels)

    def get_histogram_stats(
        self,
        name: str,
        labels: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        """Get histogram statistics.

        Args:
            name: Metric name
            labels: Labels

        Returns:
            Statistics dict
        """
        values = self._memory_backend.get_histogram_values(name, labels)
        if not values:
            return {}

        sorted_values = sorted(values)
        n = len(values)

        return {
            "count": n,
            "sum": sum(values),
            "min": min(values),
            "max": max(values),
            "avg": sum(values) / n,
            "p50": sorted_values[int(n * 0.5)] if n > 0 else 0,
            "p90": sorted_values[int(n * 0.9)] if n > 0 else 0,
            "p99": sorted_values[int(n * 0.99)] if n > 0 else 0,
        }


# Standard metric names
class StandardMetrics:
    """Standard metric name constants."""

    # Request metrics
    REQUESTS_TOTAL = "requests_total"
    REQUESTS_DURATION = "request_duration_seconds"
    REQUESTS_IN_PROGRESS = "requests_in_progress"

    # Error metrics
    ERRORS_TOTAL = "errors_total"

    # Resource metrics
    CPU_USAGE = "cpu_usage_percent"
    MEMORY_USAGE = "memory_usage_percent"
    DISK_USAGE = "disk_usage_percent"

    # Cache metrics
    CACHE_HITS = "cache_hits_total"
    CACHE_MISSES = "cache_misses_total"
    CACHE_SIZE = "cache_size"

    # Pool metrics
    POOL_SIZE = "pool_size"
    POOL_AVAILABLE = "pool_available"
    POOL_IN_USE = "pool_in_use"

    # LLM metrics
    LLM_REQUESTS = "llm_requests_total"
    LLM_TOKENS_INPUT = "llm_tokens_input_total"
    LLM_TOKENS_OUTPUT = "llm_tokens_output_total"
    LLM_COST = "llm_cost_usd_total"
    LLM_LATENCY = "llm_latency_seconds"


def create_standard_metrics(aggregator: MetricsAggregator):
    """Create standard metric definitions.

    Args:
        aggregator: Metrics aggregator
    """
    # Request metrics
    aggregator.define(
        StandardMetrics.REQUESTS_TOTAL,
        MetricType.COUNTER,
        "Total number of requests",
        labels=["method", "endpoint", "status"],
    )
    aggregator.define(
        StandardMetrics.REQUESTS_DURATION,
        MetricType.HISTOGRAM,
        "Request duration in seconds",
        unit="seconds",
        labels=["method", "endpoint"],
    )

    # Error metrics
    aggregator.define(
        StandardMetrics.ERRORS_TOTAL,
        MetricType.COUNTER,
        "Total number of errors",
        labels=["type", "code"],
    )

    # Resource metrics
    aggregator.define(
        StandardMetrics.CPU_USAGE,
        MetricType.GAUGE,
        "CPU usage percentage",
        unit="percent",
    )
    aggregator.define(
        StandardMetrics.MEMORY_USAGE,
        MetricType.GAUGE,
        "Memory usage percentage",
        unit="percent",
    )

    # LLM metrics
    aggregator.define(
        StandardMetrics.LLM_REQUESTS,
        MetricType.COUNTER,
        "Total LLM requests",
        labels=["provider", "model"],
    )
    aggregator.define(
        StandardMetrics.LLM_TOKENS_INPUT,
        MetricType.COUNTER,
        "Total input tokens",
        labels=["provider", "model"],
    )
    aggregator.define(
        StandardMetrics.LLM_TOKENS_OUTPUT,
        MetricType.COUNTER,
        "Total output tokens",
        labels=["provider", "model"],
    )
    aggregator.define(
        StandardMetrics.LLM_COST,
        MetricType.COUNTER,
        "Total LLM cost in USD",
        unit="usd",
        labels=["provider", "model"],
    )
    aggregator.define(
        StandardMetrics.LLM_LATENCY,
        MetricType.HISTOGRAM,
        "LLM request latency",
        unit="seconds",
        labels=["provider", "model"],
    )


# Global metrics aggregator
_default_aggregator: Optional[MetricsAggregator] = None


def get_metrics() -> MetricsAggregator:
    """Get the global metrics aggregator.

    Returns:
        MetricsAggregator instance
    """
    global _default_aggregator
    if _default_aggregator is None:
        _default_aggregator = MetricsAggregator()
        create_standard_metrics(_default_aggregator)
    return _default_aggregator


def counter(name: str, value: float = 1, labels: Optional[Dict[str, str]] = None):
    """Increment a counter.

    Args:
        name: Metric name
        value: Increment value
        labels: Labels
    """
    get_metrics().counter(name, value, labels)


def gauge(name: str, value: float, labels: Optional[Dict[str, str]] = None):
    """Set a gauge value.

    Args:
        name: Metric name
        value: Gauge value
        labels: Labels
    """
    get_metrics().gauge(name, value, labels)


def histogram(name: str, value: float, labels: Optional[Dict[str, str]] = None):
    """Record a histogram value.

    Args:
        name: Metric name
        value: Observed value
        labels: Labels
    """
    get_metrics().histogram(name, value, labels)


@contextmanager
def timer(name: str, labels: Optional[Dict[str, str]] = None) -> Generator[None, None, None]:
    """Context manager for timing operations.

    Args:
        name: Metric name
        labels: Labels

    Yields:
        None
    """
    with get_metrics().timer(name, labels):
        yield


def reset_metrics_aggregator() -> None:
    """Reset the global metrics aggregator for test isolation."""
    global _default_aggregator
    _default_aggregator = None
