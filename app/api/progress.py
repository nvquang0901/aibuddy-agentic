"""
Progress API
Endpoints for tracking and retrieving learning progress
"""
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
import structlog

from ..models.progress import (
    TrackActivityRequest,
    LearningProgress,
    SessionProgress,
    QuizAttempt,
    ProgressReport,
)
from ..services.progress_service import get_progress_service

logger = structlog.get_logger(__name__)

# Router
progress_router = APIRouter(prefix="/api/progress", tags=["progress"])


@progress_router.post("/track")
async def track_activity(request: TrackActivityRequest):
    """
    Track a learning activity.

    Activities tracked:
    - question: Asked a question
    - quiz_start: Started a quiz
    - quiz_complete: Completed a quiz
    - hint_used: Used a hint
    - session_start: Started a session
    - session_end: Ended a session
    - topic_viewed: Viewed a topic

    Returns:
        Success status
    """
    service = await get_progress_service()
    success = await service.track_activity(request)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to track activity")

    return {"status": "tracked", "activity_type": request.activity_type.value}


@progress_router.get("/{user_id}", response_model=LearningProgress)
async def get_user_progress(user_id: str):
    """
    Get overall learning progress for a user.

    Args:
        user_id: User identifier

    Returns:
        LearningProgress with aggregated statistics
    """
    service = await get_progress_service()
    progress = await service.get_user_progress(user_id)

    logger.info(
        "progress_retrieved",
        user_id=user_id,
        total_questions=progress.total_questions,
        total_quizzes=progress.total_quizzes
    )

    return progress


@progress_router.get("/{user_id}/subject/{subject}", response_model=LearningProgress)
async def get_progress_by_subject(user_id: str, subject: str):
    """
    Get learning progress for a specific subject.

    Args:
        user_id: User identifier
        subject: Subject code (math, physics, etc.)

    Returns:
        LearningProgress for the subject
    """
    service = await get_progress_service()
    progress = await service.get_progress_by_subject(user_id, subject)

    return progress


@progress_router.get("/{user_id}/report", response_model=ProgressReport)
async def generate_report(
    user_id: str,
    period_days: int = Query(default=30, ge=1, le=365, description="Report period in days")
):
    """
    Generate comprehensive progress report.

    Args:
        user_id: User identifier
        period_days: Report period in days (default: 30)

    Returns:
        ProgressReport with insights and recommendations
    """
    service = await get_progress_service()
    report = await service.generate_report(user_id, period_days)

    logger.info(
        "report_generated",
        user_id=user_id,
        period_days=period_days,
        subjects_count=len(report.by_subject)
    )

    return report


@progress_router.get("/session/{session_id}", response_model=Optional[SessionProgress])
async def get_session_progress(session_id: str):
    """
    Get progress for a specific session.

    Args:
        session_id: Session identifier

    Returns:
        SessionProgress or null if not found
    """
    service = await get_progress_service()
    progress = await service.get_session_progress(session_id)

    if progress is None:
        raise HTTPException(status_code=404, detail="Session not found")

    return progress


@progress_router.post("/quiz")
async def record_quiz(
    user_id: str = Query(..., description="User identifier"),
    session_id: str = Query(..., description="Session identifier"),
    attempt: QuizAttempt = ...
):
    """
    Record a quiz attempt.

    Args:
        user_id: User identifier
        session_id: Session identifier
        attempt: Quiz attempt data

    Returns:
        Success status
    """
    service = await get_progress_service()
    await service.record_quiz_attempt(user_id, session_id, attempt)

    return {
        "status": "recorded",
        "quiz_id": attempt.quiz_id,
        "score": attempt.score
    }


@progress_router.get("/{user_id}/quizzes")
async def get_quiz_history(
    user_id: str,
    limit: int = Query(default=20, ge=1, le=100, description="Maximum results")
):
    """
    Get quiz attempt history.

    Args:
        user_id: User identifier
        limit: Maximum number of attempts to return

    Returns:
        List of quiz attempts
    """
    service = await get_progress_service()
    history = await service.get_quiz_history(user_id, limit)

    return {
        "user_id": user_id,
        "count": len(history),
        "attempts": [a.model_dump() for a in history]
    }


@progress_router.get("/{user_id}/summary")
async def get_progress_summary(user_id: str):
    """
    Get a quick summary of user progress.

    Args:
        user_id: User identifier

    Returns:
        Summary statistics
    """
    service = await get_progress_service()
    progress = await service.get_user_progress(user_id)

    return progress.to_report_dict()
