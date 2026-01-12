"""LLM Models."""

from typing import Optional, List, Literal, Any
from pydantic import BaseModel, Field


class Message(BaseModel):
    """Chat message."""

    role: Literal["system", "user", "assistant"] = Field(
        description="Role of the message sender"
    )
    content: str = Field(description="Message content")


class ToolCall(BaseModel):
    """Tool call from LLM response."""

    id: str = Field(description="Tool call ID")
    name: str = Field(description="Tool name")
    arguments: dict = Field(default_factory=dict, description="Tool arguments")


class ChatResponse(BaseModel):
    """Chat response from LLM."""

    content: str = Field(description="Response content")
    model: str = Field(description="Model used")
    usage: Optional[dict] = Field(default=None, description="Token usage info")
    finish_reason: Optional[str] = Field(default=None, description="Finish reason")
    tool_calls: Optional[List[ToolCall]] = Field(default=None, description="Tool calls requested by LLM")
