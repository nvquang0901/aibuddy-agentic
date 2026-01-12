"""MCP Client Manager - Compatible with mcp_client library using official MCP SDK."""

import asyncio
import time
import logging
from typing import Dict, Optional, List, Any
from contextvars import ContextVar

import structlog

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from .config import MCPClientConfig, MCPManagerConfig
from .models import ToolDefinition, ToolResult

_structlog = structlog.get_logger(__name__)

# ============================================
# REQUEST ID TRACKING
# ============================================

REQUEST_ID_HEADER = "X-Request-ID"

# Try to import from agent_commons for request ID propagation
try:
    from agent_commons.http.middleware import get_request_id, get_request_elapsed_ms
except ImportError:
    # Fallback if agent_commons not available
    _manager_request_id: ContextVar[Optional[str]] = ContextVar("manager_request_id", default=None)

    def get_request_id() -> Optional[str]:
        return _manager_request_id.get()

    def get_request_elapsed_ms() -> float:
        return 0.0


def _mcp_log(level: str, message: str, **kwargs):
    """Log with request ID context for MCP manager operations."""
    request_id = get_request_id()
    elapsed_ms = get_request_elapsed_ms()

    if request_id:
        kwargs["request_id"] = request_id
        kwargs["elapsed_ms"] = round(elapsed_ms, 1)

    log_func = getattr(_structlog, level, _structlog.info)
    log_func(message, **kwargs)


# Wrapper for backward compatibility
class _LoggerWrapper:
    """Logger wrapper that includes request_id in all log calls."""

    def debug(self, message: str, **kwargs):
        _mcp_log("debug", message, **kwargs)

    def info(self, message: str, **kwargs):
        _mcp_log("info", message, **kwargs)

    def warning(self, message: str, **kwargs):
        _mcp_log("warning", message, **kwargs)

    def error(self, message: str, **kwargs):
        _mcp_log("error", message, **kwargs)


logger = _LoggerWrapper()


def _build_mcp_headers() -> Optional[Dict[str, str]]:
    """Build headers for MCP connection with request ID."""
    request_id = get_request_id()
    if request_id:
        return {REQUEST_ID_HEADER: request_id}
    return None


class ToolRegistry:
    """Registry for tool definitions."""

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        """Get tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> List[ToolDefinition]:
        """List all tools."""
        return list(self._tools.values())

    def clear(self) -> None:
        """Clear all tools."""
        self._tools.clear()

    def get_tool_descriptions(self) -> str:
        """Get formatted descriptions of all tools."""
        descriptions = []
        for tool in self._tools.values():
            descriptions.append(f"- **{tool.name}**: {tool.description}")
        return "\n".join(descriptions)


class MCPClientManager:
    """Manager for MCP server connections using official MCP SDK."""

    def __init__(self, config: Optional[MCPManagerConfig] = None):
        """Initialize manager.

        Args:
            config: Manager configuration
        """
        self.config = config or MCPManagerConfig()
        self._server_configs: Dict[str, MCPClientConfig] = {}
        self._tool_registry = ToolRegistry()
        self._tool_to_server: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._connected: Dict[str, bool] = {}

    @property
    def server_names(self) -> List[str]:
        """Get list of registered server names."""
        return list(self._server_configs.keys())

    @property
    def tool_count(self) -> int:
        """Get total tool count across all servers."""
        return len(self._tool_to_server)

    @property
    def tool_registry(self) -> ToolRegistry:
        """Get the tool registry."""
        return self._tool_registry

    async def register_server(
        self,
        name: str,
        config: MCPClientConfig,
    ) -> None:
        """Register and connect to an MCP server.

        Args:
            name: Server name
            config: Client configuration
        """
        async with self._lock:
            if name in self._server_configs:
                logger.warning("server_already_registered", name=name)
                return

            logger.info("registering_mcp_server", name=name, url=config.server_url)

            # Store config
            config.name = name
            self._server_configs[name] = config

            # Discover tools from server
            tools = await self._discover_tools(config)

            # Register tools
            for tool in tools:
                self._tool_registry.register(tool)
                self._tool_to_server[tool.name] = name

            self._connected[name] = True

            logger.info(
                "server_registered",
                name=name,
                tool_count=len(tools)
            )

    async def _discover_tools(self, config: MCPClientConfig) -> List[ToolDefinition]:
        """Discover tools from a server.

        Args:
            config: Client configuration

        Returns:
            List of tool definitions
        """
        if not config.server_url:
            return []

        # Build MCP endpoint URL
        mcp_url = config.server_url.rstrip("/")
        if not mcp_url.endswith("/mcp"):
            mcp_url = f"{mcp_url}/mcp"

        tools: List[ToolDefinition] = []

        for attempt in range(config.max_retries):
            try:
                async with streamablehttp_client(mcp_url) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()

                        result = await session.list_tools()

                        for tool in result.tools:
                            tools.append(ToolDefinition(
                                name=tool.name,
                                description=tool.description or "",
                                input_schema=tool.inputSchema or {},
                            ))

                        return tools

            except Exception as e:
                if attempt < config.max_retries - 1:
                    await asyncio.sleep(config.retry_base_delay * (attempt + 1))
                    continue

                logger.error(
                    "tool_discovery_failed",
                    server=config.name,
                    error=str(e),
                    attempt=attempt + 1
                )

        return []

    async def unregister_server(self, name: str) -> None:
        """Unregister an MCP server.

        Args:
            name: Server name
        """
        async with self._lock:
            if name not in self._server_configs:
                return

            logger.info("unregistering_mcp_server", name=name)

            # Remove config
            del self._server_configs[name]

            # Remove tool mappings
            tools_to_remove = [
                tool_name
                for tool_name, server_name in self._tool_to_server.items()
                if server_name == name
            ]
            for tool_name in tools_to_remove:
                del self._tool_to_server[tool_name]
                if self._tool_registry.get(tool_name):
                    self._tool_registry._tools.pop(tool_name, None)

            self._connected.pop(name, None)

            logger.info("server_unregistered", name=name)

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        """Call a tool on the appropriate server.

        Args:
            tool_name: Name of tool to call
            arguments: Tool arguments
            timeout: Custom timeout

        Returns:
            ToolResult with execution result
        """
        start_time = time.time()

        # Find server for tool
        server_name = self._tool_to_server.get(tool_name)
        if not server_name:
            return ToolResult.fail(
                code=-32601,
                message=f"Tool not found: {tool_name}",
            )

        config = self._server_configs.get(server_name)
        if not config or not config.server_url:
            return ToolResult.fail(
                code=-32601,
                message=f"Server not available: {server_name}",
            )

        # Build MCP endpoint URL
        mcp_url = config.server_url.rstrip("/")
        if not mcp_url.endswith("/mcp"):
            mcp_url = f"{mcp_url}/mcp"

        # Build headers with request ID for tracing
        headers = _build_mcp_headers()
        request_id_debug = get_request_id()
        logger.debug(
            "mcp_call_headers",
            tool_name=tool_name,
            request_id=request_id_debug,
            has_headers=headers is not None,
            headers_keys=list(headers.keys()) if headers else [],
        )

        try:
            async with streamablehttp_client(mcp_url, headers=headers) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    result = await session.call_tool(tool_name, arguments or {})

                    # Extract content from result
                    content = []
                    if hasattr(result, 'content'):
                        for item in result.content:
                            if hasattr(item, 'text'):
                                content.append(item.text)
                            elif hasattr(item, 'data'):
                                content.append(str(item.data))

                    execution_time = (time.time() - start_time) * 1000

                    return ToolResult.ok(
                        content="\n".join(content) if content else str(result),
                        execution_time_ms=execution_time,
                    )

        except asyncio.TimeoutError:
            execution_time = (time.time() - start_time) * 1000
            return ToolResult.fail(
                code=-32000,
                message=f"Tool timeout: {tool_name}",
                execution_time_ms=execution_time,
            )
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            logger.error(
                "tool_call_failed",
                tool=tool_name,
                server=server_name,
                error=str(e)
            )
            return ToolResult.fail(
                code=-32603,
                message=str(e),
                execution_time_ms=execution_time,
            )

    def list_all_tools(self) -> List[ToolDefinition]:
        """List all tools from all servers.

        Returns:
            List of tool definitions
        """
        return self._tool_registry.list_tools()

    async def list_tools(self) -> List[dict]:
        """List all tools as dicts (MCPClientProtocol compatible).

        Returns:
            List of tool definitions as dicts
        """
        tools = self.list_all_tools()
        return [tool.model_dump() for tool in tools]

    def get_tools_by_server(self, server_name: str) -> List[ToolDefinition]:
        """Get tools from a specific server.

        Args:
            server_name: Server name

        Returns:
            List of tool definitions
        """
        return [
            self._tool_registry.get(name)
            for name, server in self._tool_to_server.items()
            if server == server_name and self._tool_registry.get(name)
        ]

    def get_tool_descriptions(self) -> str:
        """Get formatted descriptions of all tools.

        Returns:
            Formatted string of tool descriptions
        """
        descriptions = []
        for name in self._server_configs:
            tools = self.get_tools_by_server(name)
            if tools:
                server_desc = f"## Server: {name}\n"
                for tool in tools:
                    server_desc += f"- **{tool.name}**: {tool.description}\n"
                descriptions.append(server_desc)

        return "\n\n".join(descriptions)

    def get_server_for_tool(self, tool_name: str) -> Optional[str]:
        """Get server name for a tool.

        Args:
            tool_name: Tool name

        Returns:
            Server name if found
        """
        return self._tool_to_server.get(tool_name)

    async def refresh_tools(self, server_name: Optional[str] = None) -> None:
        """Refresh tool definitions.

        Args:
            server_name: Optional specific server to refresh
        """
        async with self._lock:
            if server_name:
                config = self._server_configs.get(server_name)
                if config:
                    tools = await self._discover_tools(config)
                    for tool in tools:
                        self._tool_registry.register(tool)
                        self._tool_to_server[tool.name] = server_name
            else:
                # Refresh all
                for name, config in self._server_configs.items():
                    tools = await self._discover_tools(config)
                    for tool in tools:
                        self._tool_registry.register(tool)
                        self._tool_to_server[tool.name] = name

    async def disconnect_all(self) -> None:
        """Disconnect from all servers."""
        async with self._lock:
            self._server_configs.clear()
            self._tool_to_server.clear()
            self._tool_registry.clear()
            self._connected.clear()

        logger.info("all_mcp_servers_disconnected")

    async def health_check(self) -> Dict[str, bool]:
        """Check health of all connections.

        Returns:
            Dict mapping server names to health status
        """
        return dict(self._connected)

    @property
    def is_connected(self) -> bool:
        """Check if any server is connected."""
        return any(self._connected.values())
