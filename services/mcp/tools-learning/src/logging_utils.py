"""
Logging utilities for MCP Tools Learning server.

Provides context-aware logging with request tracking support.
Supports X-Request-ID propagation from HTTP headers for end-to-end tracing.
"""

import time
import functools
from typing import Any, Callable, Optional
from contextvars import ContextVar

import structlog

logger = structlog.get_logger(__name__)

# ============================================
# HTTP REQUEST ID TRACKING
# ============================================

REQUEST_ID_HEADER = "X-Request-ID"

# Context variable for HTTP request ID (propagated from client)
_http_request_id: ContextVar[Optional[str]] = ContextVar("http_request_id", default=None)
_http_request_start: ContextVar[Optional[float]] = ContextVar("http_request_start", default=None)


def set_http_request_id(request_id: Optional[str]) -> None:
    """Set HTTP request ID from incoming header."""
    _http_request_id.set(request_id)
    _http_request_start.set(time.time())


def get_http_request_id() -> Optional[str]:
    """Get current HTTP request ID."""
    return _http_request_id.get()


def get_http_elapsed_ms() -> float:
    """Get elapsed time since HTTP request started."""
    start = _http_request_start.get()
    if start:
        return (time.time() - start) * 1000
    return 0.0


def clear_http_request_context() -> None:
    """Clear HTTP request context."""
    _http_request_id.set(None)
    _http_request_start.set(None)


# ============================================
# TOOL CALL TRACKING
# ============================================

# Context variable for tracking tool call context
_tool_call_id: ContextVar[Optional[str]] = ContextVar("tool_call_id", default=None)
_tool_start_time: ContextVar[Optional[float]] = ContextVar("tool_start_time", default=None)


def get_tool_call_id() -> Optional[str]:
    """Get current tool call ID."""
    return _tool_call_id.get()


def get_tool_elapsed_ms() -> float:
    """Get elapsed time since tool call started."""
    start = _tool_start_time.get()
    if start:
        return (time.time() - start) * 1000
    return 0.0


def mcp_log(level: str, message: str, **kwargs):
    """Log with MCP tool context and HTTP request ID.

    Args:
        level: Log level (debug, info, warning, error)
        message: Log message
        **kwargs: Additional context
    """
    # Include HTTP request ID (from X-Request-ID header) for end-to-end tracing
    http_request_id = get_http_request_id()
    if http_request_id:
        kwargs["request_id"] = http_request_id
        kwargs["http_elapsed_ms"] = round(get_http_elapsed_ms(), 1)

    # Include tool call context
    tool_call_id = get_tool_call_id()
    elapsed_ms = get_tool_elapsed_ms()

    if tool_call_id:
        kwargs["tool_call_id"] = tool_call_id
        kwargs["tool_elapsed_ms"] = round(elapsed_ms, 1)

    log_func = getattr(logger, level, logger.info)
    log_func(message, **kwargs)


def tool_logged(func: Callable) -> Callable:
    """Decorator to add logging to MCP tool functions.

    Usage:
        @mcp.tool()
        @tool_logged
        async def my_tool(arg: str) -> dict:
            # tool implementation
            pass
    """
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        # Generate a simple call ID for this tool invocation
        import uuid
        call_id = f"mcp_{uuid.uuid4().hex[:8]}"
        _tool_call_id.set(call_id)
        _tool_start_time.set(time.time())

        tool_name = func.__name__
        mcp_log("info", "mcp_tool_start", tool_name=tool_name)

        try:
            result = await func(*args, **kwargs)
            mcp_log("info", "mcp_tool_end", tool_name=tool_name, success=True)
            return result
        except Exception as e:
            mcp_log("error", "mcp_tool_error", tool_name=tool_name, error=str(e))
            raise
        finally:
            _tool_call_id.set(None)
            _tool_start_time.set(None)

    return wrapper


class MCPLogger:
    """Context-aware logger for MCP tools.

    Usage:
        from logging_utils import MCPLogger

        logger = MCPLogger("search_kb")
        logger.info("Searching", query="hello")
    """

    def __init__(self, component: str):
        self.component = component
        self._logger = structlog.get_logger(f"mcp.{component}")

    def _format(self, message: str, **kwargs) -> dict:
        """Add context to kwargs."""
        # Include HTTP request ID for end-to-end tracing
        http_request_id = get_http_request_id()
        if http_request_id:
            kwargs["request_id"] = http_request_id
            kwargs["http_elapsed_ms"] = round(get_http_elapsed_ms(), 1)

        # Include tool call context
        tool_call_id = get_tool_call_id()
        elapsed_ms = get_tool_elapsed_ms()

        if tool_call_id:
            kwargs["tool_call_id"] = tool_call_id
            kwargs["tool_elapsed_ms"] = round(elapsed_ms, 1)

        kwargs["component"] = self.component
        return kwargs

    def debug(self, message: str, **kwargs):
        self._logger.debug(message, **self._format(message, **kwargs))

    def info(self, message: str, **kwargs):
        self._logger.info(message, **self._format(message, **kwargs))

    def warning(self, message: str, **kwargs):
        self._logger.warning(message, **self._format(message, **kwargs))

    def error(self, message: str, **kwargs):
        self._logger.error(message, **self._format(message, **kwargs))
