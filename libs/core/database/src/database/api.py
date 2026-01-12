"""FastAPI endpoints for database operations."""

from typing import Optional, List
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel, Field

from database.connection import get_database
from database.repositories import (
    SessionRepository,
    ConversationRepository,
    IterationRepository,
)
from database.models import Session, Conversation, MessageRecord, AgentIteration


# Request/Response models
class CreateSessionRequest(BaseModel):
    user_id: str
    user_class: Optional[str] = None
    grade: Optional[int] = Field(None, ge=1, le=12, description="Student grade level (1-12)")
    ttl_hours: int = 24
    metadata: Optional[dict] = None


class SessionResponse(BaseModel):
    id: str
    user_id: str
    user_class: Optional[str]
    grade: Optional[int] = None
    created_at: datetime
    last_active_at: datetime
    expires_at: datetime
    status: str


class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    timestamp: datetime
    tokens: int


class MessagesListResponse(BaseModel):
    conversation_id: str
    messages: List[MessageResponse]
    total_count: int


class IterationResponse(BaseModel):
    id: str
    iteration_number: int
    thought: Optional[str]
    action: Optional[dict]
    observation: Optional[str]
    status: str
    started_at: datetime
    completed_at: Optional[datetime]
    duration_ms: Optional[float]


# Router
router = APIRouter(prefix="/api/v1", tags=["database"])


# Dependency injection
async def get_session_repo() -> SessionRepository:
    db = await get_database()
    return SessionRepository(db)


async def get_conversation_repo() -> ConversationRepository:
    db = await get_database()
    return ConversationRepository(db)


async def get_iteration_repo() -> IterationRepository:
    db = await get_database()
    return IterationRepository(db)


# Session endpoints
@router.post("/sessions", response_model=SessionResponse)
async def create_session(
    request: CreateSessionRequest,
    repo: SessionRepository = Depends(get_session_repo),
):
    """Create a new session."""
    session = await repo.create_session(
        user_id=request.user_id,
        user_class=request.user_class,
        grade=request.grade,
        ttl_hours=request.ttl_hours,
        metadata=request.metadata,
    )
    return SessionResponse(
        id=session.id,
        user_id=session.user_id,
        user_class=session.user_class,
        grade=session.grade,
        created_at=session.created_at,
        last_active_at=session.last_active_at,
        expires_at=session.expires_at,
        status=session.status,
    )


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    repo: SessionRepository = Depends(get_session_repo),
):
    """Get session details."""
    session = await repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên")

    return SessionResponse(
        id=session.id,
        user_id=session.user_id,
        user_class=session.user_class,
        grade=session.grade,
        created_at=session.created_at,
        last_active_at=session.last_active_at,
        expires_at=session.expires_at,
        status=session.status,
    )


@router.patch("/sessions/{session_id}/touch")
async def touch_session(
    session_id: str,
    repo: SessionRepository = Depends(get_session_repo),
):
    """Update session last_active timestamp."""
    success = await repo.touch_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên hoặc phiên đã hết hạn")
    return {"status": "ok", "message": "Đã cập nhật phiên"}


@router.delete("/sessions/{session_id}")
async def close_session(
    session_id: str,
    repo: SessionRepository = Depends(get_session_repo),
):
    """Close a session."""
    success = await repo.close_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên")
    return {"status": "ok", "message": "Đã đóng phiên"}


@router.get("/users/{user_id}/sessions", response_model=List[SessionResponse])
async def list_user_sessions(
    user_id: str,
    active_only: bool = True,
    repo: SessionRepository = Depends(get_session_repo),
):
    """List sessions for a user."""
    if active_only:
        sessions = await repo.list_active_sessions(user_id)
    else:
        sessions = await repo.list_all_user_sessions(user_id)

    return [
        SessionResponse(
            id=s.id,
            user_id=s.user_id,
            user_class=s.user_class,
            created_at=s.created_at,
            last_active_at=s.last_active_at,
            expires_at=s.expires_at,
            status=s.status,
        )
        for s in sessions
    ]


# Conversation endpoints
@router.get("/conversations/{conversation_id}/messages", response_model=MessagesListResponse)
async def get_conversation_messages(
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=500),
    repo: ConversationRepository = Depends(get_conversation_repo),
):
    """Get messages from a conversation with pagination."""
    conversation = await repo.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc hội thoại")

    messages = await repo.get_recent_messages(conversation_id, limit=limit)

    return MessagesListResponse(
        conversation_id=conversation_id,
        messages=[
            MessageResponse(
                id=m.id,
                role=m.role,
                content=m.content,
                timestamp=m.timestamp,
                tokens=m.tokens,
            )
            for m in messages
        ],
        total_count=len(conversation.messages),
    )


@router.get("/conversations/{conversation_id}/iterations", response_model=List[IterationResponse])
async def get_conversation_iterations(
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    repo: IterationRepository = Depends(get_iteration_repo),
):
    """Get agent iterations for a conversation."""
    iterations = await repo.get_iterations_by_conversation(
        conversation_id, limit=limit
    )

    return [
        IterationResponse(
            id=i.id,
            iteration_number=i.iteration_number,
            thought=i.thought,
            action=i.action.model_dump() if i.action else None,
            observation=i.observation,
            status=i.status,
            started_at=i.started_at,
            completed_at=i.completed_at,
            duration_ms=i.duration_ms,
        )
        for i in iterations
    ]


@router.get("/sessions/{session_id}/conversation")
async def get_session_conversation(
    session_id: str,
    repo: ConversationRepository = Depends(get_conversation_repo),
):
    """Get conversation for a session."""
    conversation = await repo.get_conversation_by_session(session_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc hội thoại")

    return {
        "id": conversation.id,
        "session_id": conversation.session_id,
        "message_count": len(conversation.messages),
        "total_tokens": conversation.total_tokens,
        "has_summary": conversation.summary is not None,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
    }


# Search endpoint
@router.get("/search/messages")
async def search_messages(
    query: str = Query(..., min_length=1),
    session_id: Optional[str] = None,
    limit: int = Query(default=20, ge=1, le=100),
    repo: ConversationRepository = Depends(get_conversation_repo),
):
    """Search messages across conversations."""
    results = await repo.search_messages(
        query=query,
        session_id=session_id,
        limit=limit,
    )
    return {"query": query, "results": results}
