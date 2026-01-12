"""HTTP/FastAPI Utilities.

Provides FastAPI application utilities:
- App factory: create_agent_app
- Lifespan: create_agent_lifespan, AgentDependencies
- Middleware: HealthCheckFilter, LatencyTracker
- Models: BaseQueryRequest, BaseQueryResponse
- Streaming: StreamMetrics, buffered_stream
"""

from agent_commons.http.models import (
    BaseQueryRequest,
    BaseQueryResponse,
    HealthResponse,
    MetadataResponse,
    InfoResponse,
    ErrorResponse,
)
from agent_commons.http.middleware import (
    HealthCheckFilter,
    setup_health_check_filter,
    LatencyTracker,
    RequestIdMiddleware,
    AgentLogger,
    # Request context functions
    set_request_context,
    get_request_id,
    get_request_elapsed_ms,
    clear_request_context,
    build_request_headers,
    REQUEST_ID_HEADER,
)
from agent_commons.http.lifespan import (
    create_agent_lifespan,
    AgentDependencies,
    get_dependencies,
    initialize_adaptation_client,
)
from agent_commons.http.app import create_agent_app, add_custom_endpoint, get_user_friendly_error
from agent_commons.http.streaming import (
    StreamMetrics,
    TokenBuffer,
    StreamingResponse,
    stream_with_metrics,
    buffered_stream,
)

__all__ = [
    # Models
    "BaseQueryRequest",
    "BaseQueryResponse",
    "HealthResponse",
    "MetadataResponse",
    "InfoResponse",
    "ErrorResponse",
    # Middleware
    "HealthCheckFilter",
    "setup_health_check_filter",
    "LatencyTracker",
    "RequestIdMiddleware",
    "AgentLogger",
    # Request Context
    "set_request_context",
    "get_request_id",
    "get_request_elapsed_ms",
    "clear_request_context",
    "build_request_headers",
    "REQUEST_ID_HEADER",
    # Lifespan
    "create_agent_lifespan",
    "AgentDependencies",
    "get_dependencies",
    "initialize_adaptation_client",
    # App Factory
    "create_agent_app",
    "add_custom_endpoint",
    "get_user_friendly_error",
    # Streaming
    "StreamMetrics",
    "TokenBuffer",
    "StreamingResponse",
    "stream_with_metrics",
    "buffered_stream",
]
