"""
Progress Service
Track and manage user learning progress
"""
import os
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from collections import defaultdict
import structlog
import redis.asyncio as redis

from ..models.progress import (
    LearningProgress,
    SessionProgress,
    QuizAttempt,
    ActivityType,
    TrackActivityRequest,
    ProgressReport,
    SubjectStats,
    get_subject_display_name,
)
from ..config import get_redis_config

logger = structlog.get_logger(__name__)

# Redis key prefixes
PROGRESS_PREFIX = "progress:"
SESSION_PREFIX = "session:"
QUIZ_PREFIX = "quiz:"
ACTIVITY_PREFIX = "activity:"

# TTL for session data (24 hours)
SESSION_TTL = 24 * 60 * 60


class ProgressService:
    """
    Service for tracking and managing user learning progress.

    Stores progress data in Redis with periodic aggregation.
    Supports:
    - Activity tracking (questions, quizzes, hints, etc.)
    - Session progress management
    - User progress aggregation
    - Report generation

    Usage:
        service = ProgressService()
        await service.connect()
        await service.track_activity(request)
        progress = await service.get_user_progress(user_id)
    """

    def __init__(self, redis_url: Optional[str] = None):
        """
        Initialize progress service.

        Args:
            redis_url: Redis connection URL (defaults to config)
        """
        config = get_redis_config()
        self.redis_url = redis_url or config.get_url()
        self._redis: Optional[redis.Redis] = None

    async def connect(self):
        """Connect to Redis"""
        if self._redis is None:
            self._redis = redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True
            )
            logger.info("progress_service_connected")

    async def disconnect(self):
        """Disconnect from Redis"""
        if self._redis:
            await self._redis.close()
            self._redis = None
            logger.info("progress_service_disconnected")

    async def _get_redis(self) -> redis.Redis:
        """Get Redis connection, connecting if needed"""
        if self._redis is None:
            await self.connect()
        return self._redis

    # ==================== Activity Tracking ====================

    async def track_activity(self, request: TrackActivityRequest) -> bool:
        """
        Track a user activity.

        Args:
            request: Activity tracking request

        Returns:
            True if tracked successfully
        """
        r = await self._get_redis()

        try:
            activity_key = f"{ACTIVITY_PREFIX}{request.user_id}:{request.session_id}"
            timestamp = datetime.utcnow().isoformat()

            # Store activity in list
            activity_data = {
                "type": request.activity_type.value,
                "subject": request.subject,
                "grade": request.grade,
                "data": request.data,
                "timestamp": timestamp,
            }

            await r.rpush(activity_key, str(activity_data))
            await r.expire(activity_key, SESSION_TTL)

            # Update counters based on activity type
            await self._update_counters(request)

            # Update session progress
            await self._update_session(request)

            logger.info(
                "activity_tracked",
                user_id=request.user_id,
                session_id=request.session_id,
                activity_type=request.activity_type.value
            )

            return True

        except Exception as e:
            logger.error(
                "activity_track_error",
                user_id=request.user_id,
                error=str(e)
            )
            return False

    async def _update_counters(self, request: TrackActivityRequest):
        """Update progress counters based on activity type"""
        r = await self._get_redis()
        user_key = f"{PROGRESS_PREFIX}{request.user_id}"

        # Increment appropriate counter
        if request.activity_type == ActivityType.QUESTION:
            await r.hincrby(user_key, "total_questions", 1)

        elif request.activity_type == ActivityType.QUIZ_COMPLETE:
            await r.hincrby(user_key, "total_quizzes", 1)
            # Update average score
            if "score" in request.data:
                await self._update_avg_score(request.user_id, request.data["score"])

        elif request.activity_type == ActivityType.HINT_USED:
            await r.hincrby(user_key, "total_hints_used", 1)

        elif request.activity_type == ActivityType.SESSION_START:
            await r.hincrby(user_key, "total_sessions", 1)

        # Update last activity
        await r.hset(user_key, "last_activity", datetime.utcnow().isoformat())

        # Track by subject if provided
        if request.subject:
            subject_key = f"{PROGRESS_PREFIX}{request.user_id}:{request.subject}"
            if request.activity_type == ActivityType.QUESTION:
                await r.hincrby(subject_key, "questions", 1)
            elif request.activity_type == ActivityType.QUIZ_COMPLETE:
                await r.hincrby(subject_key, "quizzes", 1)

    async def _update_avg_score(self, user_id: str, new_score: float):
        """Update running average quiz score"""
        r = await self._get_redis()
        user_key = f"{PROGRESS_PREFIX}{user_id}"

        # Get current values
        current = await r.hmget(user_key, "avg_quiz_score", "total_quizzes")
        current_avg = float(current[0] or 0)
        total_quizzes = int(current[1] or 1)

        # Calculate new average
        new_avg = ((current_avg * (total_quizzes - 1)) + new_score) / total_quizzes
        await r.hset(user_key, "avg_quiz_score", str(new_avg))

    async def _update_session(self, request: TrackActivityRequest):
        """Update session progress"""
        r = await self._get_redis()
        session_key = f"{SESSION_PREFIX}{request.session_id}"

        # Ensure session exists
        if not await r.exists(session_key):
            await r.hset(session_key, mapping={
                "user_id": request.user_id,
                "started_at": datetime.utcnow().isoformat(),
                "subject": request.subject,
                "grade": request.grade,
                "questions_count": 0,
                "hints_used": 0,
            })
            await r.expire(session_key, SESSION_TTL)

        # Update session counters
        if request.activity_type == ActivityType.QUESTION:
            await r.hincrby(session_key, "questions_count", 1)
        elif request.activity_type == ActivityType.HINT_USED:
            await r.hincrby(session_key, "hints_used", 1)
        elif request.activity_type == ActivityType.SESSION_END:
            await r.hset(session_key, "ended_at", datetime.utcnow().isoformat())

        # Track topics
        if "topic" in request.data:
            topics_key = f"{session_key}:topics"
            await r.sadd(topics_key, request.data["topic"])
            await r.expire(topics_key, SESSION_TTL)

    # ==================== Progress Retrieval ====================

    async def get_user_progress(self, user_id: str) -> LearningProgress:
        """
        Get overall learning progress for a user.

        Args:
            user_id: User identifier

        Returns:
            LearningProgress instance
        """
        r = await self._get_redis()
        user_key = f"{PROGRESS_PREFIX}{user_id}"

        # Get progress data
        data = await r.hgetall(user_key)

        if not data:
            return LearningProgress(user_id=user_id)

        # Parse datetime
        last_activity = None
        if data.get("last_activity"):
            try:
                last_activity = datetime.fromisoformat(data["last_activity"])
            except ValueError:
                pass

        return LearningProgress(
            user_id=user_id,
            total_sessions=int(data.get("total_sessions", 0)),
            total_questions=int(data.get("total_questions", 0)),
            total_quizzes=int(data.get("total_quizzes", 0)),
            avg_quiz_score=float(data.get("avg_quiz_score", 0)),
            total_hints_used=int(data.get("total_hints_used", 0)),
            total_time_minutes=float(data.get("total_time_minutes", 0)),
            last_activity=last_activity,
        )

    async def get_progress_by_subject(
        self,
        user_id: str,
        subject: str
    ) -> LearningProgress:
        """
        Get learning progress for a specific subject.

        Args:
            user_id: User identifier
            subject: Subject code

        Returns:
            LearningProgress for the subject
        """
        r = await self._get_redis()
        subject_key = f"{PROGRESS_PREFIX}{user_id}:{subject}"

        data = await r.hgetall(subject_key)

        return LearningProgress(
            user_id=user_id,
            subject=subject,
            total_questions=int(data.get("questions", 0)),
            total_quizzes=int(data.get("quizzes", 0)),
            avg_quiz_score=float(data.get("avg_score", 0)),
        )

    async def get_session_progress(self, session_id: str) -> Optional[SessionProgress]:
        """
        Get progress for a specific session.

        Args:
            session_id: Session identifier

        Returns:
            SessionProgress or None if not found
        """
        r = await self._get_redis()
        session_key = f"{SESSION_PREFIX}{session_id}"

        data = await r.hgetall(session_key)

        if not data:
            return None

        # Get topics
        topics_key = f"{session_key}:topics"
        topics = list(await r.smembers(topics_key))

        # Parse datetimes
        started_at = datetime.fromisoformat(data.get("started_at", datetime.utcnow().isoformat()))
        ended_at = None
        if data.get("ended_at"):
            try:
                ended_at = datetime.fromisoformat(data["ended_at"])
            except ValueError:
                pass

        return SessionProgress(
            session_id=session_id,
            user_id=data.get("user_id", ""),
            started_at=started_at,
            ended_at=ended_at,
            subject=data.get("subject", ""),
            grade=data.get("grade", ""),
            questions_count=int(data.get("questions_count", 0)),
            hints_used=int(data.get("hints_used", 0)),
            topics=topics,
        )

    # ==================== Report Generation ====================

    async def generate_report(
        self,
        user_id: str,
        period_days: int = 30
    ) -> ProgressReport:
        """
        Generate comprehensive progress report.

        Args:
            user_id: User identifier
            period_days: Report period in days

        Returns:
            ProgressReport instance
        """
        # Get overall progress
        overall = await self.get_user_progress(user_id)

        # Get progress by subject
        subjects = ["math", "physics", "chemistry", "biology", "history", "literature", "english"]
        by_subject = {}

        for subject in subjects:
            progress = await self.get_progress_by_subject(user_id, subject)
            if progress.total_questions > 0 or progress.total_quizzes > 0:
                by_subject[subject] = progress

        # Generate insights
        strengths = []
        areas_to_improve = []
        recommendations = []

        # Analyze quiz performance
        if overall.avg_quiz_score >= 80:
            strengths.append("Điểm kiểm tra cao (>80%)")
        elif overall.avg_quiz_score < 60 and overall.total_quizzes > 0:
            areas_to_improve.append("Điểm kiểm tra cần cải thiện")
            recommendations.append("Ôn tập lại các bài đã học trước khi làm bài kiểm tra")

        # Analyze activity
        if overall.total_questions > 50:
            strengths.append("Tích cực đặt câu hỏi")
        if overall.total_hints_used > overall.total_questions * 0.5:
            areas_to_improve.append("Phụ thuộc nhiều vào gợi ý")
            recommendations.append("Thử tự giải quyết vấn đề trước khi xem gợi ý")

        # Subject recommendations
        for subject, progress in by_subject.items():
            if progress.avg_quiz_score < 60:
                display_name = get_subject_display_name(subject)
                recommendations.append(f"Dành thêm thời gian ôn tập môn {display_name}")

        period_end = datetime.utcnow()
        period_start = period_end - timedelta(days=period_days)

        return ProgressReport(
            user_id=user_id,
            period_start=period_start,
            period_end=period_end,
            overall=overall,
            by_subject=by_subject,
            strengths=strengths,
            areas_to_improve=areas_to_improve,
            recommendations=recommendations,
        )

    # ==================== Quiz Tracking ====================

    async def record_quiz_attempt(
        self,
        user_id: str,
        session_id: str,
        attempt: QuizAttempt
    ):
        """
        Record a quiz attempt.

        Args:
            user_id: User identifier
            session_id: Session identifier
            attempt: Quiz attempt data
        """
        r = await self._get_redis()

        # Store quiz attempt
        quiz_key = f"{QUIZ_PREFIX}{user_id}"
        await r.rpush(quiz_key, attempt.model_dump_json())

        # Track activity
        await self.track_activity(TrackActivityRequest(
            user_id=user_id,
            session_id=session_id,
            activity_type=ActivityType.QUIZ_COMPLETE,
            subject=attempt.subject,
            data={
                "quiz_id": attempt.quiz_id,
                "topic": attempt.topic,
                "score": attempt.score,
                "questions_total": attempt.questions_total,
                "questions_correct": attempt.questions_correct,
            }
        ))

    async def get_quiz_history(
        self,
        user_id: str,
        limit: int = 20
    ) -> List[QuizAttempt]:
        """
        Get quiz attempt history.

        Args:
            user_id: User identifier
            limit: Maximum number of attempts to return

        Returns:
            List of QuizAttempt instances
        """
        r = await self._get_redis()
        quiz_key = f"{QUIZ_PREFIX}{user_id}"

        # Get recent attempts
        attempts_json = await r.lrange(quiz_key, -limit, -1)

        attempts = []
        for json_str in attempts_json:
            try:
                attempt = QuizAttempt.model_validate_json(json_str)
                attempts.append(attempt)
            except Exception:
                continue

        return list(reversed(attempts))


# Global service instance
_progress_service: Optional[ProgressService] = None


async def get_progress_service() -> ProgressService:
    """Get or create global progress service instance"""
    global _progress_service
    if _progress_service is None:
        _progress_service = ProgressService()
        await _progress_service.connect()
    return _progress_service


async def reset_progress_service() -> None:
    """
    Reset the global ProgressService instance for test isolation.

    Properly disconnects from Redis before resetting.
    """
    global _progress_service
    if _progress_service is not None:
        await _progress_service.disconnect()
        _progress_service = None
