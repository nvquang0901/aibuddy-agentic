"""
Message Schemas - Pydantic models for Message API
Uses camelCase aliases for API compatibility
"""
from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict


class MessageResponse(BaseModel):
    """Message response with camelCase aliases."""

    model_config = ConfigDict(populate_by_name=True)

    message_id: str = Field(..., alias="messageId")
    session_id: str = Field(..., alias="sessionId")
    user_id: str = Field(..., alias="userId")
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime
    tokens: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_model(cls, message) -> "MessageResponse":
        """Create from database Message model."""
        return cls(
            message_id=message.id,
            session_id=message.session_id,
            user_id=message.user_id,
            role=message.role,
            content=message.content,
            timestamp=message.timestamp,
            tokens=message.tokens,
            metadata=message.metadata,
        )


class MessagesListResponse(BaseModel):
    """Response for list messages endpoint with cursor pagination."""

    model_config = ConfigDict(populate_by_name=True)

    messages: List[MessageResponse]
    next_cursor: Optional[str] = Field(None, alias="nextCursor")
    has_more: bool = Field(False, alias="hasMore")
