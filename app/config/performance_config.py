"""
Performance Configuration
Settings for performance optimization including connection pooling, rate limiting, and feature flags.
Designed to support 20M users with 1M concurrent connections.
"""
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PerformanceConfig(BaseSettings):
    """
    Performance configuration settings.

    Environment Variables (prefix: PERF_):
        HTTP Pooling:
            PERF_HTTP_MAX_CONNECTIONS: Max HTTP connections (default: 100)
            PERF_HTTP_MAX_KEEPALIVE: Max keepalive connections (default: 20)
            PERF_HTTP_POOL_TIMEOUT: Pool timeout in seconds (default: 5.0)

        WebSocket:
            PERF_WS_MAX_CONNECTIONS: Max WebSocket connections (default: 100000)
            PERF_WS_CLEANUP_INTERVAL: Cleanup interval in seconds (default: 30)
            PERF_WS_AGGRESSIVE_CLEANUP_THRESHOLD: Threshold for aggressive cleanup (default: 0.8)
            PERF_WS_RECEIVE_TIMEOUT: Receive timeout in seconds (default: 30)
            PERF_WS_BROADCAST_BATCH_SIZE: Batch size for broadcasts (default: 100)

        Redis:
            PERF_REDIS_MAX_CONNECTIONS: Max Redis connections (default: 200)
            PERF_REDIS_SOCKET_TIMEOUT: Socket timeout in seconds (default: 5.0)
            PERF_REDIS_SESSION_TTL: Session TTL in seconds (default: 7200)

        Streaming:
            PERF_SSE_CHUNK_DELAY_MS: SSE chunk delay in milliseconds (default: 0)

        Cache:
            PERF_CACHE_NUM_SHARDS: Number of cache shards (default: 16)

        Load Balancer:
            PERF_LB_MAX_STICKY_SESSIONS: Max sticky sessions (default: 100000)
            PERF_LB_RESPONSE_HISTORY_SIZE: Response history size (default: 1000)
            PERF_LB_STICKY_SESSION_TTL: Sticky session TTL in seconds (default: 3600)

        Job Queue:
            PERF_JOB_USE_SCHEDULED_RETRY: Use scheduled retry (default: True)

        Feature Flags:
            PERF_FEATURE_HTTP_POOLING_ENABLED: Enable HTTP pooling (default: True)
            PERF_FEATURE_WS_CONNECTION_LIMITS_ENABLED: Enable WS limits (default: True)
            PERF_FEATURE_REDIS_POOL_ENABLED: Enable Redis pooling (default: True)
            PERF_FEATURE_BOUNDED_LOAD_BALANCER_ENABLED: Enable bounded LB (default: True)
            PERF_FEATURE_FAST_STREAMING_ENABLED: Enable fast streaming (default: True)
            PERF_FEATURE_ASYNC_ENCODING_ENABLED: Enable async encoding (default: True)
            PERF_FEATURE_SHARDED_CACHE_ENABLED: Enable sharded cache (default: True)
            PERF_FEATURE_NONBLOCKING_JOB_RETRY_ENABLED: Enable non-blocking retry (default: True)
            PERF_FEATURE_WS_TIMEOUT_OPTIMIZATION_ENABLED: Enable WS timeout opt (default: True)
            PERF_FEATURE_PARALLEL_BROADCAST_ENABLED: Enable parallel broadcast (default: True)
            PERF_FEATURE_OPTIMIZED_SESSION_TTL_ENABLED: Enable optimized TTL (default: True)
    """

    # HTTP Pooling (FR-4.1)
    http_max_connections: int = Field(
        default=100,
        ge=10,
        le=1000,
        description="Maximum HTTP connections in pool"
    )
    http_max_keepalive: int = Field(
        default=20,
        ge=5,
        le=100,
        description="Maximum keepalive connections"
    )
    http_pool_timeout: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="HTTP pool timeout in seconds"
    )

    # WebSocket (FR-4.2, FR-4.9, FR-4.10)
    ws_max_connections: int = Field(
        default=100_000,
        ge=1000,
        le=1_000_000,
        description="Maximum WebSocket connections"
    )
    ws_cleanup_interval: int = Field(
        default=30,
        ge=5,
        le=300,
        description="WebSocket cleanup interval in seconds"
    )
    ws_aggressive_cleanup_threshold: float = Field(
        default=0.8,
        ge=0.5,
        le=0.95,
        description="Threshold for aggressive cleanup (0.8 = 80% capacity)"
    )
    ws_receive_timeout: int = Field(
        default=30,
        ge=5,
        le=120,
        description="WebSocket receive timeout in seconds"
    )
    ws_broadcast_batch_size: int = Field(
        default=100,
        ge=10,
        le=1000,
        description="Batch size for parallel broadcasts"
    )
    ws_drain_timeout: float = Field(
        default=30.0,
        ge=5.0,
        le=120.0,
        description="Timeout for graceful connection draining on shutdown"
    )

    # Redis (FR-4.3, FR-4.11)
    redis_max_connections: int = Field(
        default=200,
        ge=10,
        le=1000,
        description="Maximum Redis connections in pool"
    )
    redis_socket_timeout: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="Redis socket timeout in seconds"
    )
    redis_session_ttl: int = Field(
        default=7200,
        ge=300,
        le=86400,
        description="Session TTL in seconds (default: 2 hours)"
    )

    # Streaming (FR-4.5)
    sse_chunk_delay_ms: int = Field(
        default=0,
        ge=0,
        le=100,
        description="SSE chunk delay in milliseconds (0 = no delay)"
    )

    # Cache (FR-4.7)
    cache_num_shards: int = Field(
        default=16,
        ge=1,
        le=64,
        description="Number of cache shards for lock distribution"
    )

    # Load Balancer (FR-4.4)
    lb_max_sticky_sessions: int = Field(
        default=100_000,
        ge=1000,
        le=1_000_000,
        description="Maximum sticky sessions before LRU eviction"
    )
    lb_response_history_size: int = Field(
        default=1000,
        ge=100,
        le=10000,
        description="Response time history size per backend"
    )
    lb_sticky_session_ttl: int = Field(
        default=3600,
        ge=60,
        le=86400,
        description="Sticky session TTL in seconds"
    )

    # Job Queue (FR-4.8)
    job_use_scheduled_retry: bool = Field(
        default=True,
        description="Use Redis ZADD for scheduled retries instead of blocking sleep"
    )

    # Feature Flags (11 total)
    feature_http_pooling_enabled: bool = Field(
        default=True,
        description="Enable HTTP connection pooling"
    )
    feature_ws_connection_limits_enabled: bool = Field(
        default=True,
        description="Enable WebSocket connection limits"
    )
    feature_redis_pool_enabled: bool = Field(
        default=True,
        description="Enable Redis connection pooling"
    )
    feature_bounded_load_balancer_enabled: bool = Field(
        default=True,
        description="Enable bounded load balancer with LRU eviction"
    )
    feature_fast_streaming_enabled: bool = Field(
        default=True,
        description="Enable fast streaming (no artificial delay)"
    )
    feature_async_encoding_enabled: bool = Field(
        default=True,
        description="Enable async base64 encoding for large files"
    )
    feature_sharded_cache_enabled: bool = Field(
        default=True,
        description="Enable sharded cache locks"
    )
    feature_nonblocking_job_retry_enabled: bool = Field(
        default=True,
        description="Enable non-blocking job retry"
    )
    feature_ws_timeout_optimization_enabled: bool = Field(
        default=True,
        description="Enable WebSocket timeout optimization"
    )
    feature_parallel_broadcast_enabled: bool = Field(
        default=True,
        description="Enable parallel broadcast"
    )
    feature_optimized_session_ttl_enabled: bool = Field(
        default=True,
        description="Enable optimized session TTL with sliding window"
    )
    feature_true_streaming_enabled: bool = Field(
        default=True,
        description="Enable true end-to-end LLM streaming (reduces TTFB from ~3s to ~100ms)"
    )

    model_config = SettingsConfigDict(
        env_prefix="PERF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instance
_config: Optional[PerformanceConfig] = None


def get_performance_config() -> PerformanceConfig:
    """Get or create global performance config instance."""
    global _config
    if _config is None:
        _config = PerformanceConfig()
    return _config


def reset_performance_config() -> None:
    """Reset the global config instance (useful for testing)."""
    global _config
    _config = None
