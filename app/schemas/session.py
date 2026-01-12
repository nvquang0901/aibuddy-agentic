"""
Session Schemas - Pydantic models for Session API
Uses camelCase aliases for API compatibility
"""
from datetime import datetime
from typing import Optional, List, Literal
from pydantic import BaseModel, Field, ConfigDict


class SessionResponse(BaseModel):
    """Session response with camelCase aliases."""

    model_config = ConfigDict(populate_by_name=True)

    session_id: str = Field(..., alias="sessionId")
    user_id: str = Field(..., alias="userId")
    title: str
    last_message: Optional[str] = Field(None, alias="lastMessage")
    message_count: int = Field(0, alias="messageCount")
    subject: Optional[str] = None
    grade: Optional[int] = None
    status: Literal["active", "archived", "deleted"] = "active"
    created_at: datetime = Field(..., alias="createdAt")
    updated_at: datetime = Field(..., alias="updatedAt")

    @classmethod
    def from_model(cls, session) -> "SessionResponse":
        """Create from database Session model."""
        return cls(
            session_id=session.id,
            user_id=session.user_id,
            title=session.title,
            last_message=session.last_message,
            message_count=session.message_count,
            subject=session.subject,
            grade=getattr(session, 'grade', None),
            status=session.status,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )


class SessionListResponse(BaseModel):
    """Response for list sessions endpoint with cursor pagination."""

    model_config = ConfigDict(populate_by_name=True)

    sessions: List[SessionResponse]
    next_cursor: Optional[str] = Field(None, alias="nextCursor")
    has_more: bool = Field(False, alias="hasMore")
    total: Optional[int] = None


class CreateSessionRequest(BaseModel):
    """Request to create a new session."""

    model_config = ConfigDict(populate_by_name=True)

    title: Optional[str] = Field(None, max_length=500)
    subject: Optional[str] = None
    grade: Optional[int] = Field(None, ge=1, le=12, description="Student grade level (1-12)")


class UpdateSessionRequest(BaseModel):
    """Request to update a session."""

    model_config = ConfigDict(populate_by_name=True)

    title: str = Field(..., min_length=1, max_length=500)
