"""MCP Client configuration - Compatible with mcp_client library."""

from typing import Optional, Dict, Literal
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPClientConfig(BaseModel):
    """Configuration for a single MCP client connection."""

    # Server identification
    name: str = "default"

    # Transport configuration
    transport_type: Literal["stdio", "http", "streamable-http"] = "streamable-http"

    # Stdio transport
    server_command: Optional[str] = None
    server_args: list[str] = Field(default_factory=list)
    server_env: Dict[str, str] = Field(default_factory=dict)

    # HTTP transport (for Streamable HTTP)
    server_url: Optional[str] = None

    # Connection settings
    connection_timeout: float = 30.0
    request_timeout: float = 60.0

    # Tool-specific timeouts
    tool_timeout_default: float = 30.0
    tool_timeouts: Dict[str, float] = Field(default_factory=dict)

    # Retry settings
    max_retries: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 30.0

    # Health check
    health_check_interval: float = 30.0

    # Cache settings
    cache_ttl: float = 300.0

    def get_tool_timeout(self, tool_name: str) -> float:
        """Get timeout for a specific tool."""
        return self.tool_timeouts.get(tool_name, self.tool_timeout_default)


class MCPManagerConfig(BaseSettings):
    """Configuration for MCP Client Manager."""

    # Default connection settings
    default_connection_timeout: float = 30.0
    default_request_timeout: float = 60.0
    default_tool_timeout: float = 30.0

    # Global settings
    max_concurrent_calls: int = 10
    global_cache_ttl: float = 300.0

    model_config = SettingsConfigDict(
        env_prefix="MCP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
