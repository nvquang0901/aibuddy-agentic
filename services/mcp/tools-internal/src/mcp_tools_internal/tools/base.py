"""Tool base classes and models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


class ContentType(str, Enum):
    """Content block type."""
    TEXT = "text"
    IMAGE = "image"
    JSON = "json"


@dataclass
class ContentBlock:
    """Content block in tool output."""
    type: ContentType
    data: Any
    mime_type: Optional[str] = None


@dataclass
class ToolOutput:
    """Output from tool execution."""
    is_success: bool
    content: List[ContentBlock] = field(default_factory=list)
    error_msg: Optional[str] = None

    @classmethod
    def success(cls, text: str) -> "ToolOutput":
        """Create success output with text."""
        return cls(
            is_success=True,
            content=[ContentBlock(type=ContentType.TEXT, data=text)]
        )

    @classmethod
    def error(cls, message: str) -> "ToolOutput":
        """Create error output."""
        return cls(is_success=False, error_msg=message, content=[])

    @classmethod
    def json(cls, data: Any) -> "ToolOutput":
        """Create success output with JSON data."""
        return cls(
            is_success=True,
            content=[ContentBlock(type=ContentType.JSON, data=data)]
        )


class Tool(ABC):
    """Abstract base class for MCP tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Tool description."""
        pass

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """JSON schema for tool input."""
        pass

    @abstractmethod
    async def execute(self, arguments: Dict[str, Any]) -> ToolOutput:
        """Execute the tool.

        Args:
            arguments: Tool arguments matching input_schema

        Returns:
            ToolOutput with result or error
        """
        pass


class SimpleTool(Tool):
    """Simple tool with configurable properties."""

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
    ):
        self._name = name
        self._description = description
        self._input_schema = input_schema

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def input_schema(self) -> Dict[str, Any]:
        return self._input_schema


def create_tool(
    name: str,
    description: str,
    input_schema: Dict[str, Any],
    handler,
) -> Tool:
    """Create a tool from a handler function."""
    class FunctionTool(SimpleTool):
        async def execute(self, arguments: Dict[str, Any]) -> ToolOutput:
            try:
                result = await handler(arguments)
                if isinstance(result, ToolOutput):
                    return result
                return ToolOutput.success(str(result))
            except Exception as e:
                return ToolOutput.error(str(e))

    return FunctionTool(name, description, input_schema)


__all__ = ["Tool", "SimpleTool", "ToolOutput", "ContentBlock", "ContentType", "create_tool"]
