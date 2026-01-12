"""
Sessions API - CRUD endpoints for conversation sessions
Replaces NodeAPI conversations with Agentic Sessions
"""
from typing import Optional
from fastapi import APIRouter, HTTPException, Depends, Query
import structlog

# Database imports
try:
    from database.connection import get_database
    from database.repositories import SessionRepository, MessageRepository
    DATABASE_AVAILABLE = True
except ImportError:
    DATABASE_AVAILABLE = False

# Local imports
from app.auth.dependencies import get_current_user, CurrentUser, verify_session_ownership
from app.schemas.session import (
    SessionResponse,
    SessionListResponse,
    CreateSessionRequest,
    UpdateSessionRequest,
)
from app.schemas.message import (
    MessageResponse,
    MessagesListResponse,
)

logger = structlog.get_logger(__name__)

# Router
sessions_router = APIRouter(prefix="/api/sessions", tags=["sessions"])


# Dependency injection
async def get_session_repo() -> SessionRepository:
    """Get SessionRepository instance."""
    if not DATABASE_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail={"error": "Database not available", "code": "DATABASE_UNAVAILABLE"}
        )
    db = await get_database()
    return SessionRepository(db)


async def get_message_repo() -> MessageRepository:
    """Get MessageRepository instance."""
    if not DATABASE_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail={"error": "Database not available", "code": "DATABASE_UNAVAILABLE"}
        )
    db = await get_database()
    return MessageRepository(db)


# ============ Session CRUD Endpoints ============

@sessions_router.get("", response_model=SessionListResponse)
async def list_sessions(
    cursor: Optional[str] = Query(None, description="Pagination cursor"),
    limit: int = Query(20, ge=1, le=100, description="Max sessions to return"),
    subject: Optional[str] = Query(None, description="Filter by subject"),
    search: Optional[str] = Query(None, description="Search keyword"),
    current_user: CurrentUser = Depends(get_current_user),
    session_repo: SessionRepository = Depends(get_session_repo),
    message_repo: MessageRepository = Depends(get_message_repo),
):
    """
    List sessions for the current user with cursor-based pagination.

    - **cursor**: Pagination cursor from previous response
    - **limit**: Maximum sessions to return (1-100)
    - **subject**: Filter by subject (ttnt, vhnt, sd, etc.)
    - **search**: Search keyword to filter by title or message content
    """
    logger.info(
        "sessions_list",
        user_id=current_user.id,
        cursor=cursor,
        limit=limit,
        subject=subject,
        search=search,
    )

    try:
        if search:
            # Use 2-phase search
            sessions = await session_repo.search_sessions_2phase(
                user_id=current_user.id,
                keyword=search,
                limit=limit,
                subject=subject,
                message_search_func=message_repo.search_by_content,
            )
            # Search doesn't support cursor pagination
            return SessionListResponse(
                sessions=[SessionResponse.from_model(s) for s in sessions],
                next_cursor=None,
                has_more=False,
            )
        else:
            # Regular list with cursor pagination
            sessions, next_cursor, has_more = await session_repo.list_by_user(
                user_id=current_user.id,
                cursor=cursor,
                limit=limit,
                subject=subject,
            )

            return SessionListResponse(
                sessions=[SessionResponse.from_model(s) for s in sessions],
                next_cursor=next_cursor,
                has_more=has_more,
            )

    except Exception as e:
        logger.error("sessions_list_failed", error=str(e), user_id=current_user.id)
        raise HTTPException(
            status_code=500,
            detail={"error": "Failed to list sessions", "code": "LIST_FAILED"}
        )


@sessions_router.post("", response_model=SessionResponse, status_code=201)
async def create_session(
    request: CreateSessionRequest,
    current_user: CurrentUser = Depends(get_current_user),
    session_repo: SessionRepository = Depends(get_session_repo),
):
    """
    Create a new session.

    - **title**: Optional session title (auto-generated from first message if not provided)
    - **subject**: Optional subject filter (ttnt, vhnt, sd, etc.)
    - **grade**: Optional student grade level (1-12)
    """
    logger.info(
        "session_create",
        user_id=current_user.id,
        title=request.title,
        subject=request.subject,
        grade=request.grade,
    )

    try:
        session = await session_repo.create_session(
            user_id=current_user.id,
            title=request.title,
            subject=request.subject,
            grade=request.grade,
        )

        logger.info(
            "session_created",
            session_id=session.id,
            user_id=current_user.id,
            grade=request.grade,
        )

        return SessionResponse.from_model(session)

    except Exception as e:
        logger.error("session_create_failed", error=str(e), user_id=current_user.id)
        raise HTTPException(
            status_code=500,
            detail={"error": "Failed to create session", "code": "CREATE_FAILED"}
        )


@sessions_router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    session_repo: SessionRepository = Depends(get_session_repo),
):
    """Get a single session by ID."""
    logger.info(
        "session_get",
        session_id=session_id,
        user_id=current_user.id,
    )

    # Verify ownership
    await verify_session_ownership(session_id, current_user, session_repo)

    session = await session_repo.get_session(session_id)
    return SessionResponse.from_model(session)


@sessions_router.put("/{session_id}", response_model=SessionResponse)
async def update_session(
    session_id: str,
    request: UpdateSessionRequest,
    current_user: CurrentUser = Depends(get_current_user),
    session_repo: SessionRepository = Depends(get_session_repo),
):
    """
    Update session title.

    - **title**: New title for the session
    """
    logger.info(
        "session_update",
        session_id=session_id,
        user_id=current_user.id,
        title=request.title,
    )

    # Verify ownership
    await verify_session_ownership(session_id, current_user, session_repo)

    try:
        success = await session_repo.update_title(session_id, request.title)

        if not success:
            raise HTTPException(
                status_code=500,
                detail={"error": "Failed to update session", "code": "UPDATE_FAILED"}
            )

        # Return updated session
        session = await session_repo.get_session(session_id)

        logger.info(
            "session_updated",
            session_id=session_id,
            user_id=current_user.id,
        )

        return SessionResponse.from_model(session)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("session_update_failed", error=str(e), session_id=session_id)
        raise HTTPException(
            status_code=500,
            detail={"error": "Failed to update session", "code": "UPDATE_FAILED"}
        )


@sessions_router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    session_repo: SessionRepository = Depends(get_session_repo),
):
    """
    Soft delete a session.

    The session is marked as deleted but not permanently removed.
    It will be hard deleted after 30 days by the cleanup job.
    """
    logger.info(
        "session_delete",
        session_id=session_id,
        user_id=current_user.id,
    )

    # Verify ownership
    await verify_session_ownership(session_id, current_user, session_repo)

    try:
        success = await session_repo.soft_delete(session_id)

        if not success:
            raise HTTPException(
                status_code=500,
                detail={"error": "Failed to delete session", "code": "DELETE_FAILED"}
            )

        logger.info(
            "session_deleted",
            session_id=session_id,
            user_id=current_user.id,
        )

        return {"status": "ok", "sessionId": session_id, "message": "Session deleted"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("session_delete_failed", error=str(e), session_id=session_id)
        raise HTTPException(
            status_code=500,
            detail={"error": "Failed to delete session", "code": "DELETE_FAILED"}
        )


# ============ Messages Endpoint ============

@sessions_router.get("/{session_id}/messages", response_model=MessagesListResponse)
async def get_session_messages(
    session_id: str,
    limit: int = Query(50, ge=1, le=200, description="Max messages to return"),
    before: Optional[str] = Query(None, alias="before", description="Get messages before this message ID"),
    current_user: CurrentUser = Depends(get_current_user),
    session_repo: SessionRepository = Depends(get_session_repo),
    message_repo: MessageRepository = Depends(get_message_repo),
):
    """
    Get messages for a session with cursor-based pagination.

    - **limit**: Maximum messages to return (1-200)
    - **before**: Get messages before this message ID (for pagination)
    """
    logger.info(
        "session_messages_get",
        session_id=session_id,
        user_id=current_user.id,
        limit=limit,
        before=before,
    )

    # Verify ownership
    await verify_session_ownership(session_id, current_user, session_repo)

    try:
        messages = await message_repo.get_messages(
            session_id=session_id,
            limit=limit + 1,  # Fetch one extra to check has_more
            before_id=before,
        )

        has_more = len(messages) > limit
        if has_more:
            messages = messages[:limit]

        # Get next cursor (first message ID for "before" pagination)
        next_cursor = messages[0].id if messages and has_more else None

        return MessagesListResponse(
            messages=[MessageResponse.from_model(m) for m in messages],
            next_cursor=next_cursor,
            has_more=has_more,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("session_messages_failed", error=str(e), session_id=session_id)
        raise HTTPException(
            status_code=500,
            detail={"error": "Failed to get messages", "code": "MESSAGES_FAILED"}
        )
