"""
MCP Gateway - Aggregating FastMCP Server
Aggregates tools from multiple tool servers using Streamable HTTP transport.
Uses official MCP SDK 1.25.0

NOTE: This module uses some private MCP SDK APIs for dynamic tool registration.
See _register_tool_with_mcp() for details and version compatibility notes.
"""

import asyncio
import logging
import warnings
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from contextlib import asynccontextmanager

import httpx
import structlog
import mcp
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .config import get_settings, MCPServerSettings

# =============================================================================
# MCP SDK Version Compatibility
# =============================================================================
# This gateway uses internal MCP SDK APIs that may change between versions.
# The code is tested with the version below. If you upgrade the SDK, verify
# that tool registration still works correctly.

TESTED_MCP_VERSION = "1.25.0"
_version_warning_shown = False


def _check_mcp_version():
    """Check MCP SDK version and warn if different from tested version."""
    global _version_warning_shown
    if _version_warning_shown:
        return

    try:
        current_version = getattr(mcp, "__version__", "unknown")
        if current_version != TESTED_MCP_VERSION and current_version != "unknown":
            warnings.warn(
                f"MCP SDK version {current_version} differs from tested version {TESTED_MCP_VERSION}. "
                f"Dynamic tool registration may not work correctly. "
                f"See _register_tool_with_mcp() for details.",
                DeprecationWarning,
                stacklevel=2
            )
            logger.warning(
                "mcp_version_mismatch",
                current=current_version,
                tested=TESTED_MCP_VERSION,
                message="Dynamic tool registration may not work correctly"
            )
        _version_warning_shown = True
    except Exception:
        pass  # Silently ignore version check errors


# Check version at module load
_check_mcp_version()

logger = structlog.get_logger(__name__)


@dataclass
class ToolServerConfig:
    """Configuration for a tool server."""
    name: str
    url: str
    enabled: bool = True


@dataclass
class DiscoveredTool:
    """Information about a discovered tool."""
    name: str  # Original tool name
    description: str
    input_schema: Dict[str, Any]
    server_name: str
    server_url: str
    namespaced_name: str = ""  # Namespaced name (e.g., "learning.kb_search")

    def __post_init__(self):
        if not self.namespaced_name:
            self.namespaced_name = self.name


@dataclass
class ServerStatus:
    """Status of a tool server."""
    name: str
    url: str
    healthy: bool = False
    tools: List[DiscoveredTool] = field(default_factory=list)
    last_check: float = 0.0
    error: Optional[str] = None


class ToolAggregator:
    """
    Aggregates tools from multiple MCP servers using Streamable HTTP.

    Connects to each tool server, discovers tools, and proxies calls.
    Supports connection pooling and tool namespacing.
    """

    def __init__(
        self,
        timeout: float = 30.0,
        max_retries: int = 3,
        settings: Optional[MCPServerSettings] = None
    ):
        """Initialize tool aggregator.

        Args:
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts for connections
            settings: Configuration settings
        """
        self._servers: Dict[str, ServerStatus] = {}
        self._tools: Dict[str, DiscoveredTool] = {}  # Keyed by namespaced_name
        self._timeout = timeout
        self._max_retries = max_retries
        self._lock = asyncio.Lock()
        self._settings = settings or get_settings()

        # Connection pool for HTTP requests (reuse connections)
        self._http_client: Optional[httpx.AsyncClient] = None
        if self._settings.connection_pool_enabled:
            limits = httpx.Limits(
                max_connections=self._settings.connection_pool_max_connections,
                max_keepalive_connections=self._settings.connection_pool_max_keepalive,
                keepalive_expiry=self._settings.connection_pool_keepalive_expiry
            )
            self._http_client = httpx.AsyncClient(
                limits=limits,
                timeout=httpx.Timeout(timeout)
            )
            logger.info(
                "connection_pool_initialized",
                max_connections=limits.max_connections,
                max_keepalive=limits.max_keepalive_connections
            )

    async def close(self):
        """Close the HTTP client and release resources."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
            logger.info("connection_pool_closed")

    def _get_namespaced_name(self, tool_name: str, server_name: str) -> str:
        """Get namespaced tool name based on settings.

        Args:
            tool_name: Original tool name
            server_name: Server that provides this tool

        Returns:
            Namespaced name if enabled, otherwise original name
        """
        if self._settings.enable_tool_namespace:
            sep = self._settings.namespace_separator
            return f"{server_name}{sep}{tool_name}"
        return tool_name

    def register_server(self, config: ToolServerConfig) -> None:
        """Register a tool server for discovery.

        Args:
            config: Server configuration
        """
        if not config.enabled:
            logger.info("server_disabled", name=config.name)
            return

        self._servers[config.name] = ServerStatus(
            name=config.name,
            url=config.url.rstrip("/"),
        )
        logger.info("server_registered", name=config.name, url=config.url)

    async def discover_tools(self, server_name: str) -> List[DiscoveredTool]:
        """Discover tools from a specific server using Streamable HTTP.

        Args:
            server_name: Name of server to discover from

        Returns:
            List of discovered tools
        """
        if server_name not in self._servers:
            raise ValueError(f"Unknown server: {server_name}")

        server = self._servers[server_name]
        tools: List[DiscoveredTool] = []

        # Build the MCP endpoint URL
        mcp_url = f"{server.url}/mcp"

        for attempt in range(self._max_retries):
            try:
                async with streamablehttp_client(mcp_url) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()

                        # List tools from server
                        result = await session.list_tools()

                        for tool in result.tools:
                            # Generate namespaced name
                            namespaced = self._get_namespaced_name(tool.name, server_name)

                            discovered = DiscoveredTool(
                                name=tool.name,
                                description=tool.description or "",
                                input_schema=tool.inputSchema or {},
                                server_name=server_name,
                                server_url=server.url,
                                namespaced_name=namespaced,
                            )
                            tools.append(discovered)

                            # Store by namespaced name to prevent collision
                            async with self._lock:
                                self._tools[namespaced] = discovered

                        server.tools = tools
                        server.healthy = True
                        server.error = None

                        logger.info(
                            "tools_discovered",
                            server=server_name,
                            count=len(tools)
                        )
                        return tools

            except Exception as e:
                if attempt < self._max_retries - 1:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue

                server.healthy = False
                server.error = str(e)
                logger.error(
                    "discovery_failed",
                    server=server_name,
                    error=str(e),
                    attempt=attempt + 1
                )

        return []

    async def discover_all(self) -> Dict[str, List[DiscoveredTool]]:
        """Discover tools from all registered servers.

        Returns:
            Dict mapping server name to list of discovered tools
        """
        results: Dict[str, List[DiscoveredTool]] = {}

        # Discover from all servers concurrently
        tasks = [
            self.discover_tools(name)
            for name in self._servers
        ]

        server_names = list(self._servers.keys())
        tool_lists = await asyncio.gather(*tasks, return_exceptions=True)

        for name, tools in zip(server_names, tool_lists):
            if isinstance(tools, Exception):
                logger.error("discovery_exception", server=name, error=str(tools))
                results[name] = []
            else:
                results[name] = tools

        total = sum(len(t) for t in results.values())
        logger.info(
            "discovery_complete",
            total_tools=total,
            servers=len(results)
        )

        return results

    def _build_backend_headers(self) -> Optional[Dict[str, str]]:
        """Build headers for backend tool server calls.

        Includes X-Request-ID for end-to-end tracing.
        """
        # Import here to avoid circular dependency
        try:
            from mcp_gateway.server import get_gateway_request_id, REQUEST_ID_HEADER
            request_id = get_gateway_request_id()
            if request_id:
                return {REQUEST_ID_HEADER: request_id}
        except ImportError:
            pass
        return None

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call a tool on its origin server.

        Args:
            tool_name: Namespaced name of tool to call (e.g., "learning.kb_search" or "kb_search")
            arguments: Tool arguments

        Returns:
            Tool result
        """
        # Build headers for backend call (includes X-Request-ID)
        headers = self._build_backend_headers()

        # DEBUG: Log tool call start
        logger.debug(
            "[DEBUG] ========== MCP GATEWAY TOOL CALL START ==========",
            tool_name=tool_name,
            arguments_keys=list(arguments.keys()) if arguments else [],
            arguments_preview={k: str(v)[:100] for k, v in (arguments or {}).items()},
            has_request_id=headers is not None and "X-Request-ID" in (headers or {}),
        )

        async with self._lock:
            tool_info = self._tools.get(tool_name)

        if not tool_info:
            logger.debug(f"[DEBUG] Tool not found: {tool_name}")
            raise ValueError(f"Tool not found: {tool_name}")

        mcp_url = f"{tool_info.server_url}/mcp"
        logger.debug(
            "[DEBUG] MCP Gateway routing to backend",
            original_name=tool_info.name,
            server=tool_info.server_name,
            mcp_url=mcp_url,
        )

        try:
            # Pass headers to backend for request ID propagation
            async with streamablehttp_client(mcp_url, headers=headers) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    # Use original tool name when calling backend (not namespaced)
                    result = await session.call_tool(tool_info.name, arguments)

                    # DEBUG: Log tool call success
                    logger.debug(
                        "[DEBUG] ========== MCP GATEWAY TOOL CALL END ==========",
                        tool_name=tool_name,
                        result_type=type(result).__name__,
                        has_content=hasattr(result, 'content'),
                    )
                    return result

        except Exception as e:
            logger.error(
                "tool_call_failed",
                tool=tool_name,
                original_name=tool_info.name,
                server=tool_info.server_name,
                error=str(e)
            )
            raise

    def get_tool(self, name: str) -> Optional[DiscoveredTool]:
        """Get tool info by name."""
        return self._tools.get(name)

    def list_tools(self) -> List[DiscoveredTool]:
        """List all discovered tools."""
        return list(self._tools.values())

    def get_all_servers(self) -> List[ServerStatus]:
        """Get all servers."""
        return list(self._servers.values())

    @property
    def tool_count(self) -> int:
        """Get count of discovered tools."""
        return len(self._tools)

    @property
    def server_count(self) -> int:
        """Get count of registered servers."""
        return len(self._servers)


# Global instances
_discovery_task: Optional[asyncio.Task] = None

# Create FastMCP server - disable DNS rebinding protection for Docker internal network
mcp = FastMCP(
    "mcp-gateway",
    host="0.0.0.0",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


class AggregatorFactory:
    """
    Factory for managing ToolAggregator instances.

    Provides singleton access with support for dependency injection in tests.
    """
    _instance: Optional[ToolAggregator] = None

    @classmethod
    def get_aggregator(cls, aggregator: Optional[ToolAggregator] = None) -> ToolAggregator:
        """
        Get or create a ToolAggregator instance.

        Args:
            aggregator: Optional aggregator to use (for testing/DI)

        Returns:
            ToolAggregator instance
        """
        if aggregator is not None:
            return aggregator
        if cls._instance is None:
            cls._instance = ToolAggregator()
        return cls._instance

    @classmethod
    def set_aggregator(cls, aggregator: Optional[ToolAggregator]) -> None:
        """
        Set the global aggregator instance.

        Useful for testing with mock aggregators.

        Args:
            aggregator: Aggregator instance to set, or None to clear
        """
        cls._instance = aggregator

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance. For testing purposes only."""
        cls._instance = None


def get_aggregator() -> ToolAggregator:
    """
    Get global aggregator instance.

    This function provides backward compatibility with the old global variable pattern.
    Internally delegates to AggregatorFactory.

    Returns:
        ToolAggregator instance
    """
    return AggregatorFactory.get_aggregator()


def set_aggregator(aggregator: Optional[ToolAggregator]) -> None:
    """
    Set the global aggregator instance for testing.

    Args:
        aggregator: Aggregator instance to set, or None to reset
    """
    AggregatorFactory.set_aggregator(aggregator)


async def reset_gateway() -> None:
    """Reset the gateway for test isolation."""
    global _discovery_task, _registered_dynamic_tools

    # Cancel discovery task
    if _discovery_task:
        _discovery_task.cancel()
        try:
            await _discovery_task
        except asyncio.CancelledError:
            pass
        _discovery_task = None

    # Close aggregator
    if AggregatorFactory._instance is not None:
        await AggregatorFactory._instance.close()
        AggregatorFactory.reset()

    # Clear registered tools
    _registered_dynamic_tools.clear()

    # Reset settings
    from .config import reset_settings
    reset_settings()


async def periodic_discovery():
    """Periodically discover tools from servers."""
    settings = get_settings()
    aggregator = get_aggregator()

    while True:
        await asyncio.sleep(settings.discovery_interval)

        try:
            logger.debug("running_periodic_discovery")
            await aggregator.discover_all()

            # Re-register dynamic tools after discovery
            await register_dynamic_tools()

        except Exception as e:
            logger.error("periodic_discovery_error", error=str(e))


# Track registered dynamic tools to avoid duplicates
_registered_dynamic_tools: set = set()


def _json_schema_to_python_type(
    prop_info: Dict[str, Any],
    prop_name: str,
    parent_model_name: str,
    created_models: Dict[str, Any]
) -> Any:
    """
    Convert a JSON schema property to a Python type.

    Handles nested objects, arrays with typed items, and complex types.

    Args:
        prop_info: JSON schema property definition
        prop_name: Name of the property
        parent_model_name: Name of parent model (for nested model naming)
        created_models: Dict to track created nested models

    Returns:
        Python type annotation
    """
    from pydantic import create_model, Field
    from mcp.server.fastmcp.utilities.func_metadata import ArgModelBase
    from typing import Any as TypingAny, List as TypingList, Dict as TypingDict

    json_type = prop_info.get("type", "string")

    # Handle complex types (anyOf, oneOf, allOf) - use Any as fallback
    if any(key in prop_info for key in ("anyOf", "oneOf", "allOf")):
        logger.debug(
            "complex_schema_type_fallback",
            property=prop_name,
            message="Complex schema types (anyOf/oneOf/allOf) not fully supported, using Any"
        )
        return TypingAny

    # Handle $ref references - use Any as fallback
    if "$ref" in prop_info:
        logger.debug(
            "schema_ref_fallback",
            property=prop_name,
            ref=prop_info["$ref"],
            message="Schema $ref not fully supported, using Any"
        )
        return TypingAny

    # Handle nested objects
    if json_type == "object":
        nested_properties = prop_info.get("properties")
        if nested_properties:
            # Create nested model
            nested_model_name = f"{parent_model_name}_{prop_name.title().replace('_', '')}"
            nested_required = set(prop_info.get("required", []))
            nested_fields = {}

            for nested_prop, nested_info in nested_properties.items():
                nested_type = _json_schema_to_python_type(
                    nested_info, nested_prop, nested_model_name, created_models
                )
                if nested_prop in nested_required:
                    nested_fields[nested_prop] = (
                        nested_type,
                        Field(..., description=nested_info.get("description", ""))
                    )
                else:
                    nested_fields[nested_prop] = (
                        Optional[nested_type],
                        Field(default=nested_info.get("default"), description=nested_info.get("description", ""))
                    )

            nested_model = create_model(nested_model_name, __base__=ArgModelBase, **nested_fields)
            created_models[nested_model_name] = nested_model
            return nested_model
        else:
            # Object without properties schema - use dict
            return TypingDict[str, TypingAny]

    # Handle arrays with items schema
    if json_type == "array":
        items_schema = prop_info.get("items")
        if items_schema:
            item_type = _json_schema_to_python_type(
                items_schema, f"{prop_name}_item", parent_model_name, created_models
            )
            return TypingList[item_type]
        else:
            # Array without items schema - use list[Any]
            return TypingList[TypingAny]

    # Simple type mapping
    type_mapping = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "null": type(None),
    }
    return type_mapping.get(json_type, TypingAny)


def create_arg_model_from_schema(tool_name: str, schema: Dict[str, Any]):
    """
    Create a Pydantic ArgModel from a JSON schema.

    Supports:
    - Simple types (string, integer, number, boolean)
    - Nested objects with their own properties
    - Arrays with typed items
    - Optional fields with defaults

    Complex types (anyOf, oneOf, allOf, $ref) fall back to Any with a warning.

    Args:
        tool_name: Name of the tool (used for model naming)
        schema: JSON schema dict

    Returns:
        Pydantic model class
    """
    from pydantic import create_model, Field
    from mcp.server.fastmcp.utilities.func_metadata import ArgModelBase

    # Extract properties from schema
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))

    # Track created nested models
    created_models: Dict[str, Any] = {}

    # Build field definitions for create_model
    model_name = f"{tool_name.replace('-', '_').replace('.', '_')}Arguments"
    field_definitions = {}

    for prop_name, prop_info in properties.items():
        # Get Python type (handles nested objects and arrays)
        python_type = _json_schema_to_python_type(
            prop_info, prop_name, model_name, created_models
        )

        # Handle required vs optional fields
        if prop_name in required:
            field_definitions[prop_name] = (
                python_type,
                Field(..., description=prop_info.get("description", ""))
            )
        else:
            default = prop_info.get("default")
            field_definitions[prop_name] = (
                Optional[python_type],
                Field(default=default, description=prop_info.get("description", ""))
            )

    # Create dynamic model class inheriting from ArgModelBase
    arg_model = create_model(model_name, __base__=ArgModelBase, **field_definitions)

    return arg_model


def create_proxy_tool(tool_info: DiscoveredTool, aggregator: ToolAggregator):
    """Create a proxy tool that forwards calls to the backend server.

    Args:
        tool_info: Information about the discovered tool
        aggregator: ToolAggregator instance for calling backend

    Returns:
        FastMCPTool instance ready for registration
    """
    from mcp.server.fastmcp.tools import Tool as FastMCPTool
    from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata

    async def call_handler(**kwargs) -> str:
        """Handle tool calls by proxying to the backend server."""
        try:
            # Use namespaced name for lookup in aggregator
            result = await aggregator.call_tool(tool_info.namespaced_name, kwargs)

            # Extract content from MCP result
            if hasattr(result, 'content'):
                contents = []
                for item in result.content:
                    if hasattr(item, 'text'):
                        contents.append(item.text)
                    elif hasattr(item, 'data'):
                        contents.append(str(item.data))
                return "\n".join(contents) if contents else "Success"

            return str(result)

        except Exception as e:
            logger.error(
                "proxy_tool_error",
                tool=tool_info.namespaced_name,
                original=tool_info.name,
                error=str(e)
            )
            raise

    # Create ArgModel from the original tool's input schema
    arg_model = create_arg_model_from_schema(tool_info.namespaced_name, tool_info.input_schema)

    # Create FuncMetadata with the dynamic arg model
    fn_metadata = FuncMetadata(arg_model=arg_model)

    # Create a FastMCPTool with namespaced name for external visibility
    return FastMCPTool(
        fn=call_handler,
        name=tool_info.namespaced_name,  # Use namespaced name
        description=f"[{tool_info.server_name}] {tool_info.description}",
        parameters=tool_info.input_schema,
        fn_metadata=fn_metadata,
        is_async=True,
    )


def _register_tool_with_mcp(proxy_tool, tool_name: str) -> bool:
    """Register a tool with FastMCP using internal API.

    Note: FastMCP doesn't provide a public API for runtime tool registration.
    This uses internal attributes which may change between SDK versions.
    The code includes fallback handling for API changes.

    Args:
        proxy_tool: FastMCPTool instance to register
        tool_name: Name of the tool for logging

    Returns:
        True if registration succeeded, False otherwise
    """
    try:
        # Try the known internal structure (MCP SDK 1.25.0)
        # Warning: This may break on SDK upgrades
        if hasattr(mcp, '_tool_manager') and hasattr(mcp._tool_manager, '_tools'):
            mcp._tool_manager._tools[tool_name] = proxy_tool
            return True

        # Fallback: Try alternative attribute names that might exist in future versions
        if hasattr(mcp, 'tool_manager') and hasattr(mcp.tool_manager, 'tools'):
            mcp.tool_manager.tools[tool_name] = proxy_tool
            return True

        logger.warning(
            "mcp_internal_api_changed",
            message="FastMCP internal API structure has changed. Tool registration may fail.",
            tool=tool_name
        )
        return False

    except Exception as e:
        logger.error("tool_registration_internal_error", tool=tool_name, error=str(e))
        return False


async def register_dynamic_tools():
    """Register discovered tools as FastMCP tools dynamically.

    This function registers proxy tools that forward calls to backend servers.
    Tools are registered with namespaced names if configured.
    """
    global _registered_dynamic_tools
    aggregator = get_aggregator()

    registered_count = 0
    skipped_count = 0

    for tool_info in aggregator.list_tools():
        # Skip if already registered (use namespaced name as key)
        if tool_info.namespaced_name in _registered_dynamic_tools:
            continue

        try:
            # Create a proxy tool with proper schema
            proxy_tool = create_proxy_tool(tool_info, aggregator)

            # Register with FastMCP (using internal API with fallback)
            if _register_tool_with_mcp(proxy_tool, tool_info.namespaced_name):
                _registered_dynamic_tools.add(tool_info.namespaced_name)
                registered_count += 1
                logger.debug(
                    "dynamic_tool_registered",
                    tool=tool_info.namespaced_name,
                    server=tool_info.server_name
                )
            else:
                skipped_count += 1

        except Exception as e:
            skipped_count += 1
            logger.warning(
                "tool_registration_skipped",
                tool=tool_info.namespaced_name,
                reason=str(e)
            )

    if registered_count > 0 or skipped_count > 0:
        logger.info(
            "dynamic_tools_registration_complete",
            registered=registered_count,
            skipped=skipped_count,
            total=len(_registered_dynamic_tools)
        )


# ============================================
# Gateway Management Tools
# ============================================

@mcp.tool()
async def gateway_list_servers() -> dict:
    """
    List all registered tool servers and their status.

    Returns:
        Dict with server information
    """
    aggregator = get_aggregator()
    servers = aggregator.get_all_servers()

    return {
        "servers": [
            {
                "name": s.name,
                "url": s.url,
                "healthy": s.healthy,
                "tools_count": len(s.tools),
                "error": s.error,
            }
            for s in servers
        ],
        "total": len(servers),
        "healthy": len([s for s in servers if s.healthy])
    }


@mcp.tool()
async def gateway_list_tools() -> dict:
    """
    List all available tools from all servers.

    Returns:
        Dict with tool information including namespaced names
    """
    aggregator = get_aggregator()
    tools = aggregator.list_tools()

    return {
        "tools": [
            {
                "name": t.namespaced_name,  # Use namespaced name
                "original_name": t.name,
                "description": t.description,
                "server": t.server_name,
            }
            for t in tools
        ],
        "total": len(tools)
    }


@mcp.tool()
async def gateway_refresh() -> dict:
    """
    Manually trigger tool discovery from all servers.

    Returns:
        Discovery results
    """
    aggregator = get_aggregator()
    results = await aggregator.discover_all()

    # Re-register dynamic tools
    await register_dynamic_tools()

    return {
        "success": True,
        "discovered": {
            name: len(tools) for name, tools in results.items()
        },
        "total_tools": aggregator.tool_count
    }


# ============================================
# Startup and Entry Point
# ============================================

async def startup():
    """Initialize gateway on startup."""
    global _discovery_task

    settings = get_settings()
    aggregator = get_aggregator()

    logger.info("starting_mcp_gateway", name=settings.server_name)

    # Register tool servers
    for server_config in settings.get_tool_servers():
        aggregator.register_server(ToolServerConfig(
            name=server_config["name"],
            url=server_config["url"],
            enabled=server_config.get("enabled", True),
        ))

    # Initial discovery
    await aggregator.discover_all()

    # Register discovered tools with FastMCP
    await register_dynamic_tools()

    logger.info(
        "gateway_started",
        tools=aggregator.tool_count,
        servers=aggregator.server_count
    )

    # Start periodic discovery
    if settings.discovery_enabled:
        _discovery_task = asyncio.create_task(periodic_discovery())


async def shutdown():
    """Cleanup on shutdown."""
    global _discovery_task

    if _discovery_task:
        _discovery_task.cancel()
        try:
            await _discovery_task
        except asyncio.CancelledError:
            pass

    # Close aggregator's connection pool
    aggregator = get_aggregator()
    await aggregator.close()

    logger.info("gateway_stopped")


from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from contextvars import ContextVar

# ============================================
# REQUEST ID TRACKING FOR GATEWAY
# ============================================

REQUEST_ID_HEADER = "X-Request-ID"

# Context variable for HTTP request ID
_gateway_request_id: ContextVar[Optional[str]] = ContextVar("gateway_request_id", default=None)


def set_gateway_request_id(request_id: Optional[str]) -> None:
    """Set request ID in gateway context."""
    _gateway_request_id.set(request_id)


def get_gateway_request_id() -> Optional[str]:
    """Get current request ID from gateway context."""
    return _gateway_request_id.get()


def clear_gateway_request_context() -> None:
    """Clear gateway request context."""
    _gateway_request_id.set(None)


class GatewayRequestIdMiddleware(BaseHTTPMiddleware):
    """Middleware to capture X-Request-ID header for end-to-end tracing.

    Makes request ID available to tool aggregator for forwarding to backends.
    """

    async def dispatch(self, request: Request, call_next):
        # Capture X-Request-ID from incoming header
        request_id = request.headers.get(REQUEST_ID_HEADER)

        if request_id:
            set_gateway_request_id(request_id)
            logger.debug(
                "gateway_request_id_captured",
                request_id=request_id,
                path=request.url.path,
            )

        try:
            response = await call_next(request)

            # Include request ID in response header
            if request_id:
                response.headers[REQUEST_ID_HEADER] = request_id

            return response
        finally:
            clear_gateway_request_context()


async def health_check(request):
    """Health check endpoint."""
    aggregator = get_aggregator()
    return JSONResponse({
        "status": "healthy",
        "service": "mcp-gateway",
        "tools_count": aggregator.tool_count,
        "servers_count": aggregator.server_count,
    })


@asynccontextmanager
async def lifespan(app):
    """Lifespan context manager for gateway startup/shutdown."""
    # Initialize the MCP session manager
    async with mcp.session_manager.run():
        # Run gateway startup (register servers, discover tools)
        await startup()
        yield
        # Run gateway shutdown
        await shutdown()


# Create ASGI app with health endpoint and lifespan
# Note: Using mcp.run() directly doesn't work with uvicorn --reload
# Instead, we create a combined app with health route
_mcp_app = mcp.streamable_http_app()
app = Starlette(
    routes=[
        Route("/health", health_check),
        Mount("/", app=_mcp_app),
    ],
    lifespan=lifespan,
)

# Add middleware for request ID tracking (runs first - outermost)
app.add_middleware(GatewayRequestIdMiddleware)


def main():
    """Run the MCP gateway server."""
    import uvicorn

    settings = get_settings()

    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Set log level
    logging.basicConfig(level=getattr(logging, settings.log_level.upper()))

    logger.info("starting_mcp_gateway_server")

    # Run uvicorn with the combined app
    # Startup is handled in lifespan context manager
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
