"""
Metrics Package
Prometheus metrics for performance monitoring.
"""
from .performance_metrics import (
    # Connection metrics
    ws_active_connections,
    ws_max_connections,
    ws_rejected_connections,
    http_pool_active,
    http_pool_available,
    redis_pool_active,
    redis_pool_available,
    # Latency metrics
    http_request_duration,
    ws_message_duration,
    redis_operation_duration,
    # Counters
    redis_connection_errors,
    sticky_session_evictions,
    sticky_session_expirations,
    # Utility functions
    update_ws_metrics,
    update_http_pool_metrics,
    update_redis_pool_metrics,
)

__all__ = [
    # Connection metrics
    "ws_active_connections",
    "ws_max_connections",
    "ws_rejected_connections",
    "http_pool_active",
    "http_pool_available",
    "redis_pool_active",
    "redis_pool_available",
    # Latency metrics
    "http_request_duration",
    "ws_message_duration",
    "redis_operation_duration",
    # Counters
    "redis_connection_errors",
    "sticky_session_evictions",
    "sticky_session_expirations",
    # Utility functions
    "update_ws_metrics",
    "update_http_pool_metrics",
    "update_redis_pool_metrics",
]
