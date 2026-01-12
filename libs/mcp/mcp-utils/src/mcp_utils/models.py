"""MCP Client data models - Compatible with mcp_client library."""

from typing import Optional, Any, Dict
from pydantic import BaseModel, Field


class ToolDefinition(BaseModel):
    """Tool definition from MCP server."""
    name: str
    description: str = ""
    input_schema: Dict[str, Any] = Field(default_factory=dict, alias="inputSchema")

    class Config:
        populate_by_name = True


class ToolError(BaseModel):
    """Tool execution error."""
    code: int
    message: str
    details: Optional[Dict[str, Any]] = None


class ToolResult(BaseModel):
    """Result from tool execution."""
    success: bool = True
    content: Any = None
    error: Optional[ToolError] = None
    execution_time_ms: float = 0.0

    @classmethod
    def ok(cls, content: Any, execution_time_ms: float = 0.0) -> "ToolResult":
        """Create successful result."""
        return cls(
            success=True,
            content=content,
            execution_time_ms=execution_time_ms,
        )

    @classmethod
    def fail(
        cls,
        code: int,
        message: str,
        details: Optional[Dict] = None,
        execution_time_ms: float = 0.0,
    ) -> "ToolResult":
        """Create failed result."""
        return cls(
            success=False,
            error=ToolError(code=code, message=message, details=details),
            execution_time_ms=execution_time_ms,
        )


class ServerCapabilities(BaseModel):
    """MCP server capabilities."""
    tools: bool = True
    prompts: bool = False
    resources: bool = False
    sampling: bool = False


class ServerInfo(BaseModel):
    """MCP server information."""
    name: str
    version: str = "1.0.0"
    capabilities: ServerCapabilities = Field(default_factory=ServerCapabilities)
