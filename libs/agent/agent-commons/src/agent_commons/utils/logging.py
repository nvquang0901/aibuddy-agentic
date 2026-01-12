"""
Logging utilities for AI Buddy subject agents.

Provides structured logging with structlog support, falling back to
standard logging if structlog is not available.
"""

import logging
import sys
from typing import Any, Optional

# Try to import structlog, fallback to standard logging
try:
    import structlog
    STRUCTLOG_AVAILABLE = True
except ImportError:
    STRUCTLOG_AVAILABLE = False


def configure_logging(
    service_name: str,
    log_level: str = "INFO",
    json_logs: bool = False,
    add_timestamp: bool = True,
) -> None:
    """Configure logging for an agent service.

    Uses structlog if available, otherwise configures standard logging
    with a structured format.

    Args:
        service_name: Service name for log context
        log_level: Log level (DEBUG, INFO, WARNING, ERROR)
        json_logs: Use JSON format (recommended for production)
        add_timestamp: Add ISO timestamp to logs

    Example:
        from agent_commons import configure_logging

        configure_logging(
            service_name="agent-sd",
            log_level="INFO",
            json_logs=True,
        )
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    if STRUCTLOG_AVAILABLE:
        _configure_structlog(service_name, level, json_logs, add_timestamp)
    else:
        _configure_standard_logging(service_name, level, add_timestamp)


def _configure_structlog(
    service_name: str,
    level: int,
    json_logs: bool,
    add_timestamp: bool,
) -> None:
    """Configure structlog for structured logging."""
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if add_timestamp:
        shared_processors.insert(0, structlog.processors.TimeStamper(fmt="iso"))

    if json_logs:
        # JSON output for production
        processors = shared_processors + [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Console output for development
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure standard logging to work with structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    # Add service context
    structlog.contextvars.bind_contextvars(service=service_name)


def _configure_standard_logging(
    service_name: str,
    level: int,
    add_timestamp: bool,
) -> None:
    """Configure standard logging as fallback."""
    if add_timestamp:
        fmt = f"%(asctime)s | %(levelname)-8s | {service_name} | %(name)s | %(message)s"
    else:
        fmt = f"%(levelname)-8s | {service_name} | %(name)s | %(message)s"

    logging.basicConfig(
        format=fmt,
        level=level,
        stream=sys.stdout,
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def get_logger(name: Optional[str] = None) -> Any:
    """Get a logger instance.

    Returns structlog logger if available, otherwise standard logger.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance (structlog or standard)

    Example:
        from agent_commons import get_logger

        logger = get_logger(__name__)
        logger.info("Processing query", query=query, session_id=session_id)
    """
    if STRUCTLOG_AVAILABLE:
        return structlog.get_logger(name)
    else:
        return logging.getLogger(name)


def bind_context(**kwargs) -> None:
    """Bind context variables for structured logging.

    Args:
        **kwargs: Context variables to bind

    Example:
        from agent_commons import bind_context

        bind_context(session_id="abc123", user_id="user1")
        logger.info("Query received")  # Will include session_id and user_id
    """
    if STRUCTLOG_AVAILABLE:
        structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Clear bound context variables."""
    if STRUCTLOG_AVAILABLE:
        structlog.contextvars.clear_contextvars()


class LogContext:
    """Context manager for temporary log context.

    Example:
        from agent_commons import LogContext, get_logger

        logger = get_logger(__name__)
        with LogContext(session_id="abc123"):
            logger.info("Processing")  # Includes session_id
        logger.info("Done")  # No session_id
    """

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._bound_keys = []

    def __enter__(self):
        if STRUCTLOG_AVAILABLE:
            structlog.contextvars.bind_contextvars(**self.kwargs)
            self._bound_keys = list(self.kwargs.keys())
        return self

    def __exit__(self, *args):
        if STRUCTLOG_AVAILABLE and self._bound_keys:
            # Clear context by unbinding the keys we bound
            structlog.contextvars.unbind_contextvars(*self._bound_keys)


# Convenience exports for common log patterns
def log_request(logger: Any, endpoint: str, **kwargs) -> None:
    """Log an incoming request."""
    logger.info("request_received", endpoint=endpoint, **kwargs)


def log_response(logger: Any, endpoint: str, status_code: int, latency_ms: float, **kwargs) -> None:
    """Log an outgoing response."""
    logger.info(
        "response_sent",
        endpoint=endpoint,
        status_code=status_code,
        latency_ms=round(latency_ms, 2),
        **kwargs,
    )


def log_error(logger: Any, error: Exception, context: Optional[str] = None, **kwargs) -> None:
    """Log an error with context."""
    logger.error(
        "error_occurred",
        error_type=type(error).__name__,
        error_message=str(error),
        context=context,
        **kwargs,
    )


def log_tool_call(logger: Any, tool_name: str, latency_ms: float, success: bool, **kwargs) -> None:
    """Log a tool call (MCP)."""
    logger.info(
        "tool_called",
        tool_name=tool_name,
        latency_ms=round(latency_ms, 2),
        success=success,
        **kwargs,
    )


def log_llm_call(logger: Any, model: str, tokens: int, latency_ms: float, **kwargs) -> None:
    """Log an LLM call."""
    logger.info(
        "llm_called",
        model=model,
        tokens=tokens,
        latency_ms=round(latency_ms, 2),
        **kwargs,
    )
