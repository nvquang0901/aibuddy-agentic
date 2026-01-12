"""MCP Server configuration."""

import json
from typing import Optional, List
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPServerSettings(BaseSettings):
    """MCP Server settings from environment."""

    # Server settings
    server_name: str = Field(
        default="ai-buddy-mcp",
        validation_alias=AliasChoices("MCP_SERVER_NAME", "mcp_gateway_name")
    )
    server_version: str = Field(
        default="1.0.0",
        validation_alias=AliasChoices("MCP_SERVER_VERSION", "mcp_gateway_version")
    )
    host: str = Field(
        default="0.0.0.0",
        validation_alias=AliasChoices("MCP_HOST", "mcp_host")
    )
    port: int = Field(
        default=8000,
        validation_alias=AliasChoices("MCP_PORT", "mcp_port")
    )
    log_level: str = Field(
        default="INFO",
        validation_alias=AliasChoices("LOG_LEVEL", "log_level")
    )

    # Tool timeouts
    default_timeout: float = Field(
        default=30.0,
        validation_alias=AliasChoices("MCP_DEFAULT_TIMEOUT", "mcp_default_timeout")
    )
    max_concurrent: int = Field(
        default=10,
        validation_alias=AliasChoices("MCP_MAX_CONCURRENT", "mcp_max_concurrent")
    )

    # Discovery settings
    discovery_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCP_DISCOVERY_ENABLED", "mcp_discovery_enabled")
    )
    discovery_interval: float = Field(
        default=60.0,
        validation_alias=AliasChoices("MCP_DISCOVERY_INTERVAL", "mcp_discovery_interval")
    )
    discovery_timeout: float = Field(
        default=10.0,
        validation_alias=AliasChoices("MCP_DISCOVERY_TIMEOUT", "mcp_discovery_timeout")
    )

    # Tool servers JSON config: [{"name": "...", "url": "...", "enabled": true}]
    tool_servers_json: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MCP_TOOL_SERVERS", "mcp_tool_servers")
    )

    # Individual service URLs (fallback if tool_servers_json not set)
    # All tool servers now use FastMCP with Streamable HTTP transport
    tools_internal_url: Optional[str] = Field(
        default="http://mcp-tools-internal:8002",
        validation_alias=AliasChoices("MCP_TOOLS_INTERNAL_URL", "mcp_tools_internal_url")
    )
    tools_external_url: Optional[str] = Field(
        default="http://mcp-tools-external:8003",
        validation_alias=AliasChoices("MCP_TOOLS_EXTERNAL_URL", "mcp_tools_external_url")
    )
    tools_learning_url: Optional[str] = Field(
        default="http://mcp-tools-learning:8004",
        validation_alias=AliasChoices("MCP_TOOLS_LEARNING_URL", "mcp_tools_learning_url")
    )

    # Enable/disable tool groups (for individual URLs)
    enable_internal_tools: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCP_ENABLE_INTERNAL", "mcp_enable_internal")
    )
    enable_external_tools: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCP_ENABLE_EXTERNAL", "mcp_enable_external")
    )
    enable_learning_tools: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCP_ENABLE_LEARNING", "mcp_enable_learning")
    )

    # Local tools settings
    enable_local_tools: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCP_ENABLE_LOCAL", "mcp_enable_local")
    )
    default_timezone: str = Field(
        default="Asia/Ho_Chi_Minh",
        validation_alias=AliasChoices("DEFAULT_TIMEZONE", "default_timezone")
    )

    # Tool namespace settings - prevent collision between servers
    enable_tool_namespace: bool = Field(
        default=False,
        validation_alias=AliasChoices("MCP_ENABLE_TOOL_NAMESPACE", "mcp_enable_tool_namespace"),
        description="Prefix tool names with server name (e.g., 'learning.kb_search')"
    )
    namespace_separator: str = Field(
        default=".",
        validation_alias=AliasChoices("MCP_NAMESPACE_SEPARATOR", "mcp_namespace_separator"),
        description="Separator for tool namespace prefix"
    )

    # Connection pooling settings
    connection_pool_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCP_CONNECTION_POOL_ENABLED", "mcp_connection_pool_enabled"),
        description="Enable HTTP connection pooling for backend servers"
    )
    connection_pool_max_connections: int = Field(
        default=100,
        validation_alias=AliasChoices("MCP_POOL_MAX_CONNECTIONS", "mcp_pool_max_connections"),
        description="Maximum connections per pool"
    )
    connection_pool_max_keepalive: int = Field(
        default=20,
        validation_alias=AliasChoices("MCP_POOL_MAX_KEEPALIVE", "mcp_pool_max_keepalive"),
        description="Maximum keepalive connections per host"
    )
    connection_pool_keepalive_expiry: float = Field(
        default=30.0,
        validation_alias=AliasChoices("MCP_POOL_KEEPALIVE_EXPIRY", "mcp_pool_keepalive_expiry"),
        description="Keepalive connection expiry in seconds"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_tool_servers(self) -> List[dict]:
        """Get list of tool server configurations.

        Returns:
            List of server configs with name, url, enabled
        """
        # Try JSON config first
        if self.tool_servers_json:
            try:
                return json.loads(self.tool_servers_json)
            except json.JSONDecodeError:
                pass

        # Build from individual URLs
        servers = []

        if self.tools_internal_url and self.enable_internal_tools:
            servers.append({
                "name": "internal",
                "url": self.tools_internal_url,
                "enabled": True,
            })

        if self.tools_external_url and self.enable_external_tools:
            servers.append({
                "name": "external",
                "url": self.tools_external_url,
                "enabled": True,
            })

        if self.tools_learning_url and self.enable_learning_tools:
            servers.append({
                "name": "learning",
                "url": self.tools_learning_url,
                "enabled": True,
            })

        return servers


# Global settings instance
_settings: Optional[MCPServerSettings] = None


def get_settings() -> MCPServerSettings:
    """Get settings singleton."""
    global _settings
    if _settings is None:
        _settings = MCPServerSettings()
    return _settings


def reset_settings() -> None:
    """Reset settings singleton for test isolation."""
    global _settings
    _settings = None
