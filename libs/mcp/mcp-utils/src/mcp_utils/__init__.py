"""MCP Utils - Shared utilities for MCP client connections.

This module provides a drop-in replacement for the old mcp_client library,
using the official MCP SDK 1.25.0 with Streamable HTTP transport.

Migration from mcp_client:
    # Old import
    from mcp_client import MCPClientManager, MCPClientConfig, ToolDefinition

    # New import (compatible interface)
    from mcp_utils import MCPClientManager, MCPClientConfig, ToolDefinition
"""

from mcp_utils.client import MCPClientWrapper, create_mcp_client
from mcp_utils.config import MCPClientConfig, MCPManagerConfig
from mcp_utils.models import (
    ToolDefinition,
    ToolResult,
    ToolError,
    ServerCapabilities,
    ServerInfo,
)
from mcp_utils.manager import MCPClientManager, ToolRegistry

__all__ = [
    # Client wrapper (low-level)
    "MCPClientWrapper",
    "create_mcp_client",
    # Config
    "MCPClientConfig",
    "MCPManagerConfig",
    # Models
    "ToolDefinition",
    "ToolResult",
    "ToolError",
    "ServerCapabilities",
    "ServerInfo",
    # Manager (high-level, compatible with mcp_client)
    "MCPClientManager",
    "ToolRegistry",
]
