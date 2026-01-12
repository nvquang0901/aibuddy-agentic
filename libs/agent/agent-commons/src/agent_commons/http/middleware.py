"""
Common FastAPI middleware for AI Buddy subject agents.

Provides shared middleware components to reduce code duplication.
"""

import logging
import time
import uuid
from contextvars import ContextVar
from typing import Optional, Dict, Any

# ============================================
# REQUEST CONTEXT FOR TRACING
# ============================================

# Context variables (thread-safe, async-safe)
_request_id: ContextVar[Optional[str]] = ContextVar("agent_request_id", default=None)
_request_start_time: ContextVar[Optional[float]] = ContextVar("agent_request_start_time", default=None)
_request_metadata: ContextVar[Dict[str, Any]] = ContextVar("agent_request_metadata", default={})

REQUEST_ID_HEADER = "X-Request-ID"


def set_request_context(
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    query: Optional[str] = None,
) -> str:
    """Set request context for current async task.

    Args:
        request_id: Request ID (from header or generated)
        session_id: Session ID
        query: User query

    Returns:
        The request ID being used
    """
    rid = request_id or generate_request_id()
    _request_id.set(rid)
    _request_start_time.set(time.time())
    _request_metadata.set({
        "session_id": session_id,
        "query": query[:50] if query else None,
    })
    return rid


def get_request_id() -> Optional[str]:
    """Get current request ID from context."""
    return _request_id.get()


def get_request_elapsed_ms() -> float:
    """Get elapsed time since request started in ms."""
    start = _request_start_time.get()
    if start:
        return (time.time() - start) * 1000
    return 0.0


def clear_request_context():
    """Clear request context."""
    _request_id.set(None)
    _request_start_time.set(None)
    _request_metadata.set({})


def generate_request_id() -> str:
    """Generate unique request ID.

    Format: req_{timestamp_ms}_{short_uuid}
    """
    timestamp_ms = int(time.time() * 1000)
    short_uuid = uuid.uuid4().hex[:8]
    return f"req_{timestamp_ms}_{short_uuid}"


def build_request_headers() -> Dict[str, str]:
    """Build HTTP headers with request ID for outgoing calls.

    Use this when calling MCP tools or other services.

    Returns:
        Dict with X-Request-ID if context is set
    """
    headers = {}
    request_id = get_request_id()
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id
    return headers


class AgentLogger:
    """Context-aware logger for agents.

    Automatically includes request ID and elapsed time in log messages.

    Usage:
        from agent_commons.http.middleware import AgentLogger

        logger = AgentLogger("my_agent")
        logger.info("Processing query", query="hello")
    """

    def __init__(self, name: str):
        self.name = name
        self._logger = logging.getLogger(name)

    def _format(self, message: str, **kwargs) -> str:
        """Format message with request context."""
        request_id = get_request_id()
        elapsed_ms = get_request_elapsed_ms()

        prefix = f"[{self.name}]"
        if request_id:
            prefix = f"[{request_id}|{self.name}|{elapsed_ms:.0f}ms]"

        if kwargs:
            kwargs_str = " ".join(f"{k}={v}" for k, v in kwargs.items())
            return f"{prefix} {message} | {kwargs_str}"

        return f"{prefix} {message}"

    def debug(self, message: str, **kwargs):
        self._logger.debug(self._format(message, **kwargs))

    def info(self, message: str, **kwargs):
        self._logger.info(self._format(message, **kwargs))

    def warning(self, message: str, **kwargs):
        self._logger.warning(self._format(message, **kwargs))

    def error(self, message: str, **kwargs):
        self._logger.error(self._format(message, **kwargs))

    def exception(self, message: str, **kwargs):
        self._logger.exception(self._format(message, **kwargs))


class HealthCheckFilter(logging.Filter):
    """Filter out health check endpoint logs from uvicorn access logs.

    This prevents log spam from frequent health check requests by
    load balancers and orchestrators.

    Usage:
        from agent_commons import HealthCheckFilter, setup_health_check_filter

        # Option 1: Manual setup
        logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

        # Option 2: Use helper function
        setup_health_check_filter()
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter out health check requests.

        Args:
            record: Log record to filter

        Returns:
            False if this is a health check request, True otherwise
        """
        message = record.getMessage()
        # Filter GET and HEAD requests to /health endpoint
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True


def setup_health_check_filter(logger_name: str = "uvicorn.access") -> None:
    """Setup health check filter on the specified logger.

    Args:
        logger_name: Name of the logger to filter (default: uvicorn.access)
    """
    logging.getLogger(logger_name).addFilter(HealthCheckFilter())


class RequestIdMiddleware:
    """Middleware to propagate or create request ID for tracing.

    Reads X-Request-ID from incoming headers (propagated from orchestrator)
    and sets it in the request context for use by handlers.

    Usage:
        from agent_commons.http.middleware import RequestIdMiddleware

        app.add_middleware(RequestIdMiddleware)
    """

    def __init__(self, app, header_name: str = "X-Request-ID"):
        self.app = app
        self.header_name = header_name
        self._logger = logging.getLogger(__name__)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            # Get or generate request ID
            headers = dict(scope.get("headers", []))
            header_key = self.header_name.lower().encode()

            if header_key in headers:
                request_id = headers[header_key].decode()
                source = "propagated"
            else:
                request_id = generate_request_id()
                source = "generated"

            # Set request context for async-safe access
            set_request_context(request_id=request_id)

            # Add to scope for access in handlers (backward compatibility)
            scope["request_id"] = request_id

            # Log request start
            path = scope.get("path", "")
            method = scope.get("method", "")
            self._logger.info(
                f"[{request_id}] REQUEST START ({source}) | "
                f"method={method} path={path}"
            )

            # Wrap send to add response header and log
            start_time = time.time()

            async def send_wrapper(message):
                if message["type"] == "http.response.start":
                    # Add request ID to response headers
                    headers = list(message.get("headers", []))
                    headers.append((self.header_name.encode(), request_id.encode()))
                    message["headers"] = headers

                    elapsed_ms = (time.time() - start_time) * 1000
                    status = message.get("status", 0)
                    self._logger.info(
                        f"[{request_id}] REQUEST END | "
                        f"status={status} elapsed={elapsed_ms:.0f}ms"
                    )

                await send(message)

            try:
                await self.app(scope, receive, send_wrapper)
            finally:
                clear_request_context()
        else:
            await self.app(scope, receive, send)


class LatencyTracker:
    """Context manager for tracking operation latency.

    Usage:
        with LatencyTracker() as tracker:
            # Do some work
            pass
        print(f"Operation took {tracker.latency_ms:.2f}ms")

    Or as decorator:
        @LatencyTracker.track("operation_name")
        async def my_operation():
            pass
    """

    def __init__(self):
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None

    def __enter__(self):
        import time
        self._start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        self._end_time = time.time()
        return False

    @property
    def latency_ms(self) -> float:
        """Get latency in milliseconds."""
        if self._start_time is None or self._end_time is None:
            return 0.0
        return (self._end_time - self._start_time) * 1000

    @staticmethod
    def track(operation_name: str):
        """Decorator to track async function latency.

        Args:
            operation_name: Name of the operation for logging

        Returns:
            Decorator function
        """
        import functools
        import time

        def decorator(func):
            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                start = time.time()
                try:
                    result = await func(*args, **kwargs)
                    return result
                finally:
                    latency_ms = (time.time() - start) * 1000
                    logging.getLogger(__name__).debug(
                        f"{operation_name} completed in {latency_ms:.2f}ms"
                    )

            return wrapper

        return decorator
