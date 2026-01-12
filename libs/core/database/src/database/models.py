"""Database models for conversation storage."""

from datetime import datetime, timedelta
from typing import Optional, List, Literal, Any, Dict
from pydantic import BaseModel, Field
import uuid


def generate_uuid() -> str:
    """Generate a UUID string."""
    return str(uuid.uuid4())


class ToolCallRecord(BaseModel):
    """Tool call record within a message."""
    id: str = Field(default_factory=generate_uuid)
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Any] = None
    status: Literal["pending", "success", "error"] = "pending"
    error_message: Optional[str] = None
    duration_ms: Optional[float] = None


class MessageRecord(BaseModel):
    """Message record within a conversation."""
    id: str = Field(default_factory=generate_uuid)
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    tool_call_id: Optional[str] = None
    tokens: int = 0
    model: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentAction(BaseModel):
    """Agent action within an iteration."""
    tool_name: str
    tool_input: Dict[str, Any] = Field(default_factory=dict)
    tool_output: Optional[Any] = None


class AgentIteration(BaseModel):
    """Agent iteration (ReAct loop step)."""
    id: str = Field(default_factory=generate_uuid, alias="_id")
    conversation_id: str
    message_id: str
    iteration_number: int
    thought: Optional[str] = None
    action: Optional[AgentAction] = None
    observation: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    status: Literal["running", "success", "error", "max_iterations"] = "running"

    class Config:
        populate_by_name = True


class Conversation(BaseModel):
    """Conversation document."""
    id: str = Field(default_factory=generate_uuid, alias="_id")
    session_id: str
    messages: List[MessageRecord] = Field(default_factory=list)
    summary: Optional[str] = None
    truncation_count: int = 0
    last_truncated_at: Optional[datetime] = None
    total_tokens: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        populate_by_name = True


class Session(BaseModel):
    """Session document - represents a chat conversation."""
    id: str = Field(default_factory=generate_uuid, alias="_id")
    user_id: str
    user_class: Optional[str] = None  # e.g., "student", "teacher", "admin"
    grade: Optional[int] = None  # Student grade level (1-12)
    # New fields for conversation management
    title: str = Field(default="Cuộc trò chuyện mới")
    last_message: Optional[str] = None  # Preview of last user message (100 chars)
    message_count: int = Field(default=0)
    subject: Optional[str] = None  # ttnt, vhnt, sd, htlt, block
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    last_active_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: datetime = Field(
        default_factory=lambda: datetime.utcnow() + timedelta(hours=24)
    )
    status: Literal["active", "archived", "deleted", "closed", "expired"] = "active"
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        populate_by_name = True

    @classmethod
    def create(
        cls,
        user_id: str,
        user_class: Optional[str] = None,
        grade: Optional[int] = None,
        title: Optional[str] = None,
        subject: Optional[str] = None,
        ttl_hours: int = 24,
        metadata: Optional[Dict] = None,
    ) -> "Session":
        """Create a new session with TTL."""
        now = datetime.utcnow()
        return cls(
            user_id=user_id,
            user_class=user_class,
            grade=grade,
            title=title or "Cuộc trò chuyện mới",
            subject=subject,
            created_at=now,
            updated_at=now,
            last_active_at=now,
            expires_at=now + timedelta(hours=ttl_hours),
            metadata=metadata or {},
        )


class Message(BaseModel):
    """Message document - stored in separate collection for scalability."""
    id: str = Field(default_factory=generate_uuid, alias="_id")
    session_id: str
    user_id: str  # Denormalized from session for efficient search
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    tokens: int = Field(default=0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        populate_by_name = True

    @classmethod
    def create(
        cls,
        session_id: str,
        user_id: str,
        role: Literal["user", "assistant", "system"],
        content: str,
        message_id: Optional[str] = None,
        tokens: int = 0,
        metadata: Optional[Dict] = None,
    ) -> "Message":
        """Create a new message."""
        return cls(
            id=message_id or generate_uuid(),
            session_id=session_id,
            user_id=user_id,
            role=role,
            content=content,
            timestamp=datetime.utcnow(),
            tokens=tokens,
            metadata=metadata or {},
        )
