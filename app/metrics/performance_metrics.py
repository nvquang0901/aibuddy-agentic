"""
Performance Metrics
Prometheus metrics for monitoring system performance.
Designed to support 20M users with 1M concurrent connections.
"""
from prometheus_client import Counter, Gauge, Histogram

# ==============================================================================
# Connection Metrics
# ==============================================================================

# WebSocket connection metrics
ws_active_connections = Gauge(
    "ws_active_connections",
    "Current number of active WebSocket connections"
)

ws_max_connections = Gauge(
    "ws_max_connections",
    "Maximum allowed WebSocket connections"
)

ws_rejected_connections = Counter(
    "ws_rejected_connections_total",
    "Total number of rejected WebSocket connections due to capacity limits"
)

# HTTP connection pool metrics
http_pool_active = Gauge(
    "http_pool_active_connections",
    "Number of active HTTP pool connections"
)

http_pool_available = Gauge(
    "http_pool_available_connections",
    "Number of available HTTP pool connections"
)

# Redis connection pool metrics
redis_pool_active = Gauge(
    "redis_pool_active_connections",
    "Number of active Redis pool connections"
)

redis_pool_available = Gauge(
    "redis_pool_available_connections",
    "Number of available Redis pool connections"
)

# ==============================================================================
# Latency Metrics (Histograms)
# ==============================================================================

# HTTP request latency
http_request_duration = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    labelnames=["method", "endpoint", "status_code"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
)

# WebSocket message processing time
ws_message_duration = Histogram(
    "ws_message_duration_seconds",
    "WebSocket message processing time in seconds",
    labelnames=["message_type"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
)

# Redis operation latency
redis_operation_duration = Histogram(
    "redis_operation_duration_seconds",
    "Redis operation latency in seconds",
    labelnames=["operation"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
)

# ==============================================================================
# Error Counters
# ==============================================================================

redis_connection_errors = Counter(
    "redis_connection_errors_total",
    "Total number of Redis connection errors"
)

# ==============================================================================
# Load Balancer Metrics
# ==============================================================================

sticky_session_evictions = Counter(
    "sticky_session_evictions_total",
    "Total number of sticky session LRU evictions"
)

sticky_session_expirations = Counter(
    "sticky_session_expirations_total",
    "Total number of sticky session expirations"
)

# ==============================================================================
# Utility Functions
# ==============================================================================


def update_ws_metrics(active: int, max_conn: int) -> None:
    """
    Update WebSocket connection metrics.

    Args:
        active: Current number of active connections
        max_conn: Maximum allowed connections
    """
    ws_active_connections.set(active)
    ws_max_connections.set(max_conn)


def update_http_pool_metrics(active: int, available: int) -> None:
    """
    Update HTTP pool metrics.

    Args:
        active: Number of active connections
        available: Number of available connections
    """
    http_pool_active.set(active)
    http_pool_available.set(available)


def update_redis_pool_metrics(active: int, available: int) -> None:
    """
    Update Redis pool metrics.

    Args:
        active: Number of active connections
        available: Number of available connections
    """
    redis_pool_active.set(active)
    redis_pool_available.set(available)
