"""MCP Client Wrapper for Streamable HTTP connections."""

import asyncio
import time
from typing import Any, Callable, Optional, Dict
from contextlib import asynccontextmanager
from contextvars import ContextVar

import structlog
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = structlog.get_logger(__name__)

# ============================================
# REQUEST CONTEXT FOR MCP TRACING
# ============================================

REQUEST_ID_HEADER = "X-Request-ID"

# Try to import from agent_commons for request ID propagation
try:
    from agent_commons.http.middleware import get_request_id, get_request_elapsed_ms
except ImportError:
    # Fallback if agent_commons not available
    _mcp_request_id: ContextVar[Optional[str]] = ContextVar("mcp_request_id", default=None)

    def get_request_id() -> Optional[str]:
        return _mcp_request_id.get()

    def get_request_elapsed_ms() -> float:
        return 0.0


def _build_mcp_headers() -> Dict[str, str]:
    """Build headers for MCP connection with request ID."""
    headers = {}
    request_id = get_request_id()
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id
    return headers


def _mcp_log(level: str, message: str, **kwargs):
    """Log with request ID context for MCP operations."""
    request_id = get_request_id()
    elapsed_ms = get_request_elapsed_ms()

    if request_id:
        kwargs["request_id"] = request_id
        kwargs["elapsed_ms"] = round(elapsed_ms, 1)

    log_func = getattr(logger, level, logger.info)
    log_func(message, **kwargs)


class MCPClientWrapper:
    """
    Wrapper for MCP client with connection management and retry logic.

    Usage:
        client = MCPClientWrapper(gateway_url="http://mcp-gateway:8001/mcp")
        async with client.connect() as session:
            result = await session.call_tool("search_knowledge_base", {"query": "test"})
    """

    def __init__(
        self,
        gateway_url: str,
        timeout: float = 30.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        on_progress: Optional[Callable[[str, float, Optional[float]], None]] = None,
    ):
        """
        Initialize MCP client wrapper.

        Args:
            gateway_url: URL to MCP gateway (e.g., http://mcp-gateway:8001/mcp)
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
            on_progress: Optional callback for progress notifications
        """
        self.gateway_url = gateway_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.on_progress = on_progress
        self._session: Optional[ClientSession] = None

    @asynccontextmanager
    async def connect(self):
        """
        Connect to MCP gateway and yield a session.

        Automatically propagates X-Request-ID header for tracing.

        Yields:
            ClientSession: Connected MCP session
        """
        # Build headers with request ID for tracing
        headers = _build_mcp_headers()

        for attempt in range(self.max_retries):
            try:
                async with streamablehttp_client(
                    self.gateway_url,
                    headers=headers if headers else None,
                    timeout=self.timeout,
                ) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        _mcp_log("info", "mcp_client_connected", url=self.gateway_url)
                        self._session = session
                        yield session
                        return
            except Exception as e:
                _mcp_log(
                    "warning",
                    "mcp_client_connection_failed",
                    url=self.gateway_url,
                    attempt=attempt + 1,
                    max_retries=self.max_retries,
                    error=str(e)
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """
        Call a tool through the MCP gateway.

        Args:
            name: Tool name
            arguments: Tool arguments

        Returns:
            Tool result
        """
        start_time = time.time()
        _mcp_log("debug", "mcp_tool_call_start", tool_name=name)

        async with self.connect() as session:
            result = await session.call_tool(name, arguments)

            duration_ms = (time.time() - start_time) * 1000
            _mcp_log("debug", "mcp_tool_call_end", tool_name=name, duration_ms=round(duration_ms, 2))

            return result

    async def list_tools(self) -> list[dict[str, Any]]:
        """
        List available tools from the gateway.

        Returns:
            List of tool definitions
        """
        async with self.connect() as session:
            result = await session.list_tools()
            return [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.inputSchema,
                }
                for tool in result.tools
            ]


async def create_mcp_client(
    gateway_url: str,
    timeout: float = 30.0,
) -> MCPClientWrapper:
    """
    Factory function to create an MCP client.

    Args:
        gateway_url: URL to MCP gateway
        timeout: Request timeout in seconds

    Returns:
        MCPClientWrapper instance
    """
    return MCPClientWrapper(gateway_url=gateway_url, timeout=timeout)
