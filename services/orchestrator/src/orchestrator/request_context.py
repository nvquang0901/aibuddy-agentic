"""Request context management for tracing and debugging.

Provides request ID generation and context-aware logging.
"""

import logging
import uuid
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

# Context variable for request ID (thread-safe)
_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
_request_start_time: ContextVar[Optional[float]] = ContextVar("request_start_time", default=None)
_request_metadata: ContextVar[Dict[str, Any]] = ContextVar("request_metadata", default={})

logger = logging.getLogger(__name__)


@dataclass
class RequestContext:
    """Request context with tracing information."""
    request_id: str
    session_id: Optional[str] = None
    start_time: float = field(default_factory=time.time)
    message: str = ""
    intent: Optional[str] = None
    agent: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def generate_request_id() -> str:
    """Generate a unique request ID.

    Format: req_{timestamp_ms}_{short_uuid}
    Example: req_1704067200123_a1b2c3d4

    Returns:
        Unique request ID string
    """
    timestamp_ms = int(time.time() * 1000)
    short_uuid = uuid.uuid4().hex[:8]
    return f"req_{timestamp_ms}_{short_uuid}"


def set_request_context(
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    message: Optional[str] = None,
) -> str:
    """Set the current request context.

    Args:
        request_id: Optional request ID (generated if not provided)
        session_id: Optional session ID
        message: Optional user message

    Returns:
        The request ID being used
    """
    rid = request_id or generate_request_id()
    _request_id.set(rid)
    _request_start_time.set(time.time())
    _request_metadata.set({
        "session_id": session_id,
        "message": message[:50] if message else None,
    })
    return rid


def get_request_id() -> Optional[str]:
    """Get the current request ID.

    Returns:
        Current request ID or None
    """
    return _request_id.get()


def get_request_elapsed_ms() -> float:
    """Get elapsed time since request started.

    Returns:
        Elapsed time in milliseconds
    """
    start = _request_start_time.get()
    if start:
        return (time.time() - start) * 1000
    return 0.0


def clear_request_context():
    """Clear the current request context."""
    _request_id.set(None)
    _request_start_time.set(None)
    _request_metadata.set({})


def log_with_context(
    level: int,
    message: str,
    extra: Optional[Dict[str, Any]] = None,
    logger_instance: Optional[logging.Logger] = None,
):
    """Log a message with request context.

    Args:
        level: Logging level
        message: Log message
        extra: Additional context data
        logger_instance: Logger to use (defaults to module logger)
    """
    log = logger_instance or logger

    request_id = get_request_id()
    elapsed_ms = get_request_elapsed_ms()
    metadata = _request_metadata.get()

    # Build log prefix with request ID
    prefix = ""
    if request_id:
        prefix = f"[{request_id}]"
        if elapsed_ms > 0:
            prefix = f"[{request_id}|{elapsed_ms:.0f}ms]"

    # Combine extra data
    log_extra = {
        "request_id": request_id,
        "elapsed_ms": elapsed_ms,
        **(metadata or {}),
        **(extra or {}),
    }

    log.log(level, f"{prefix} {message}", extra={"context": log_extra})


def log_debug(message: str, extra: Optional[Dict[str, Any]] = None, logger_instance: Optional[logging.Logger] = None):
    """Log debug message with context."""
    log_with_context(logging.DEBUG, message, extra, logger_instance)


def log_info(message: str, extra: Optional[Dict[str, Any]] = None, logger_instance: Optional[logging.Logger] = None):
    """Log info message with context."""
    log_with_context(logging.INFO, message, extra, logger_instance)


def log_warning(message: str, extra: Optional[Dict[str, Any]] = None, logger_instance: Optional[logging.Logger] = None):
    """Log warning message with context."""
    log_with_context(logging.WARNING, message, extra, logger_instance)


def log_error(message: str, extra: Optional[Dict[str, Any]] = None, logger_instance: Optional[logging.Logger] = None):
    """Log error message with context."""
    log_with_context(logging.ERROR, message, extra, logger_instance)


class RequestLogger:
    """Context-aware logger wrapper for a specific component."""

    def __init__(self, name: str):
        """Initialize logger for component.

        Args:
            name: Component name (e.g., "coordinator", "router")
        """
        self.name = name
        self._logger = logging.getLogger(name)

    def _format(self, message: str, **kwargs) -> str:
        """Format message with request context."""
        request_id = get_request_id()
        elapsed_ms = get_request_elapsed_ms()

        prefix = f"[{self.name}]"
        if request_id:
            prefix = f"[{request_id}|{self.name}|{elapsed_ms:.0f}ms]"

        # Format kwargs into message
        if kwargs:
            kwargs_str = " ".join(f"{k}={v}" for k, v in kwargs.items())
            return f"{prefix} {message} | {kwargs_str}"

        return f"{prefix} {message}"

    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self._logger.debug(self._format(message, **kwargs))

    def info(self, message: str, **kwargs):
        """Log info message."""
        self._logger.info(self._format(message, **kwargs))

    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self._logger.warning(self._format(message, **kwargs))

    def error(self, message: str, **kwargs):
        """Log error message."""
        self._logger.error(self._format(message, **kwargs))

    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        self._logger.exception(self._format(message, **kwargs))


# Pre-configured loggers for common components
coordinator_logger = RequestLogger("orchestrator.coordinator")
router_logger = RequestLogger("orchestrator.router")
qa_bank_logger = RequestLogger("orchestrator.qa_bank")
content_logger = RequestLogger("orchestrator.content")
agent_logger = RequestLogger("orchestrator.agent")
