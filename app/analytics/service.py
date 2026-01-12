"""
Analytics Service
Track events and generate analytics data
"""
import os
import csv
import io
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict, Any
from collections import defaultdict
import uuid
import structlog
import redis.asyncio as redis

from .models import (
    AnalyticsEvent,
    EventType,
    DailyStats,
    WeeklyStats,
    UsageMetrics,
    SubjectBreakdown,
    TopicStats,
    QuizPerformance,
    OverviewCard,
    DashboardOverview,
)
from ..config import get_redis_config

logger = structlog.get_logger(__name__)

# Redis key prefixes
EVENTS_PREFIX = "analytics:events:"
DAILY_PREFIX = "analytics:daily:"
USERS_PREFIX = "analytics:users:"
SUBJECTS_PREFIX = "analytics:subjects:"
TOPICS_PREFIX = "analytics:topics:"

# Event TTL (30 days)
EVENT_TTL = 30 * 24 * 60 * 60

# Subject display names
SUBJECT_NAMES = {
    "math": "Toán học",
    "physics": "Vật lý",
    "chemistry": "Hóa học",
    "biology": "Sinh học",
    "history": "Lịch sử",
    "geography": "Địa lý",
    "literature": "Ngữ văn",
    "english": "Tiếng Anh",
}


class AnalyticsService:
    """
    Service for tracking and analyzing usage metrics.

    Features:
    - Event tracking with metadata
    - Daily/weekly aggregations
    - Subject and topic breakdown
    - Quiz performance analysis
    - Data export (CSV)

    Usage:
        service = AnalyticsService()
        await service.connect()
        await service.track_event(EventType.CHAT, user_id, subject)
        metrics = await service.get_usage_metrics(start_date, end_date)
    """

    def __init__(self, redis_url: Optional[str] = None):
        """
        Initialize analytics service.

        Args:
            redis_url: Redis connection URL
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
            logger.info("analytics_service_connected")

    async def disconnect(self):
        """Disconnect from Redis"""
        if self._redis:
            await self._redis.close()
            self._redis = None

    async def _get_redis(self) -> redis.Redis:
        """Get Redis connection"""
        if self._redis is None:
            await self.connect()
        return self._redis

    # ==================== Event Tracking ====================

    async def track_event(
        self,
        event_type: EventType,
        user_id: str = "",
        subject: str = "",
        session_id: str = "",
        metadata: Dict[str, Any] = None,
        latency_ms: float = None,
        token_count: int = None,
        error_message: str = None
    ) -> str:
        """
        Track an analytics event.

        Args:
            event_type: Type of event
            user_id: User identifier
            subject: Subject code
            session_id: Session identifier
            metadata: Additional metadata
            latency_ms: Request latency
            token_count: Token count
            error_message: Error message if failed

        Returns:
            Event ID
        """
        r = await self._get_redis()
        event_id = str(uuid.uuid4())[:8]
        timestamp = datetime.utcnow()
        date_key = timestamp.strftime("%Y-%m-%d")

        # Create event
        event = AnalyticsEvent(
            id=event_id,
            event_type=event_type,
            user_id=user_id,
            session_id=session_id,
            subject=subject,
            metadata=metadata or {},
            created_at=timestamp,
            latency_ms=latency_ms,
            token_count=token_count,
            error_message=error_message,
        )

        try:
            # Store event
            event_key = f"{EVENTS_PREFIX}{date_key}"
            await r.rpush(event_key, event.model_dump_json())
            await r.expire(event_key, EVENT_TTL)

            # Update daily counters
            daily_key = f"{DAILY_PREFIX}{date_key}"
            await r.hincrby(daily_key, "total_events", 1)
            await r.hincrby(daily_key, f"{event_type.value}_count", 1)

            if latency_ms:
                await r.hincrbyfloat(daily_key, "total_latency", latency_ms)
            if token_count:
                await r.hincrby(daily_key, "total_tokens", token_count)

            await r.expire(daily_key, EVENT_TTL)

            # Track unique users
            if user_id:
                users_key = f"{USERS_PREFIX}{date_key}"
                await r.sadd(users_key, user_id)
                await r.expire(users_key, EVENT_TTL)

            # Track unique sessions
            if session_id:
                sessions_key = f"{DAILY_PREFIX}{date_key}:sessions"
                await r.sadd(sessions_key, session_id)
                await r.expire(sessions_key, EVENT_TTL)

            # Track subject usage
            if subject:
                subjects_key = f"{SUBJECTS_PREFIX}{date_key}"
                await r.hincrby(subjects_key, subject, 1)
                await r.expire(subjects_key, EVENT_TTL)

            logger.debug(
                "event_tracked",
                event_id=event_id,
                event_type=event_type.value,
                user_id=user_id
            )

            return event_id

        except Exception as e:
            logger.error("event_track_error", error=str(e))
            return ""

    # ==================== Metrics Retrieval ====================

    async def get_usage_metrics(
        self,
        start_date: date,
        end_date: date
    ) -> UsageMetrics:
        """
        Get usage metrics for a date range.

        Args:
            start_date: Start date
            end_date: End date

        Returns:
            UsageMetrics aggregation
        """
        r = await self._get_redis()

        total_events = 0
        total_latency = 0
        total_tokens = 0
        error_count = 0
        all_users = set()
        all_sessions = set()
        chat_count = 0
        quiz_count = 0

        current = start_date
        while current <= end_date:
            date_key = current.strftime("%Y-%m-%d")

            # Get daily stats
            daily_key = f"{DAILY_PREFIX}{date_key}"
            data = await r.hgetall(daily_key)

            if data:
                total_events += int(data.get("total_events", 0))
                total_latency += float(data.get("total_latency", 0))
                total_tokens += int(data.get("total_tokens", 0))
                error_count += int(data.get("error_count", 0))
                chat_count += int(data.get("chat_count", 0))
                quiz_count += int(data.get("quiz_count", 0))

            # Get unique users
            users_key = f"{USERS_PREFIX}{date_key}"
            users = await r.smembers(users_key)
            all_users.update(users)

            # Get unique sessions
            sessions_key = f"{DAILY_PREFIX}{date_key}:sessions"
            sessions = await r.smembers(sessions_key)
            all_sessions.update(sessions)

            current += timedelta(days=1)

        total_users = len(all_users)
        total_sessions = len(all_sessions)

        return UsageMetrics(
            period_start=datetime.combine(start_date, datetime.min.time()),
            period_end=datetime.combine(end_date, datetime.max.time()),
            total_events=total_events,
            total_users=total_users,
            total_sessions=total_sessions,
            total_questions=chat_count,
            total_quizzes=quiz_count,
            avg_events_per_user=total_events / max(total_users, 1),
            avg_sessions_per_user=total_sessions / max(total_users, 1),
            avg_questions_per_session=chat_count / max(total_sessions, 1),
            avg_latency_ms=total_latency / max(total_events, 1),
            error_rate=(error_count / max(total_events, 1)) * 100,
        )

    async def get_daily_stats(self, target_date: date) -> DailyStats:
        """
        Get statistics for a specific day.

        Args:
            target_date: Date to get stats for

        Returns:
            DailyStats for the day
        """
        r = await self._get_redis()
        date_key = target_date.strftime("%Y-%m-%d")

        # Get daily data
        daily_key = f"{DAILY_PREFIX}{date_key}"
        data = await r.hgetall(daily_key)

        # Get unique counts
        users_key = f"{USERS_PREFIX}{date_key}"
        sessions_key = f"{DAILY_PREFIX}{date_key}:sessions"
        unique_users = await r.scard(users_key)
        unique_sessions = await r.scard(sessions_key)

        # Get subject breakdown
        subjects_key = f"{SUBJECTS_PREFIX}{date_key}"
        subjects = await r.hgetall(subjects_key)

        total_events = int(data.get("total_events", 0))
        total_latency = float(data.get("total_latency", 0))

        return DailyStats(
            date=target_date,
            total_events=total_events,
            unique_users=unique_users,
            unique_sessions=unique_sessions,
            chat_count=int(data.get("chat_count", 0)),
            quiz_count=int(data.get("quiz_count", 0)),
            tts_count=int(data.get("tts_count", 0)),
            stt_count=int(data.get("stt_count", 0)),
            error_count=int(data.get("error_count", 0)),
            avg_latency_ms=total_latency / max(total_events, 1),
            total_tokens=int(data.get("total_tokens", 0)),
            subjects={k: int(v) for k, v in subjects.items()},
        )

    async def get_subject_breakdown(self) -> List[SubjectBreakdown]:
        """
        Get usage breakdown by subject.

        Returns:
            List of SubjectBreakdown sorted by usage
        """
        r = await self._get_redis()

        # Aggregate last 30 days
        end_date = date.today()
        start_date = end_date - timedelta(days=30)

        subject_totals = defaultdict(int)
        total = 0

        current = start_date
        while current <= end_date:
            date_key = current.strftime("%Y-%m-%d")
            subjects_key = f"{SUBJECTS_PREFIX}{date_key}"
            subjects = await r.hgetall(subjects_key)

            for subject, count in subjects.items():
                subject_totals[subject] += int(count)
                total += int(count)

            current += timedelta(days=1)

        # Build breakdown
        breakdowns = []
        for subject, count in subject_totals.items():
            breakdowns.append(SubjectBreakdown(
                subject=subject,
                display_name=SUBJECT_NAMES.get(subject, subject.title()),
                event_count=count,
                percentage=(count / max(total, 1)) * 100,
            ))

        return sorted(breakdowns, key=lambda x: x.event_count, reverse=True)

    async def get_quiz_performance(self) -> QuizPerformance:
        """
        Get quiz performance statistics.

        Returns:
            QuizPerformance metrics
        """
        # This would aggregate from quiz attempts in progress service
        # For now return placeholder
        return QuizPerformance(
            total_quizzes=0,
            total_questions=0,
            avg_score=0,
            pass_rate=0,
        )

    async def get_popular_topics(self, limit: int = 10) -> List[TopicStats]:
        """
        Get most popular topics.

        Args:
            limit: Maximum topics to return

        Returns:
            List of TopicStats sorted by popularity
        """
        r = await self._get_redis()

        # Aggregate last 30 days
        end_date = date.today()
        start_date = end_date - timedelta(days=30)

        topic_counts = defaultdict(int)

        current = start_date
        while current <= end_date:
            date_key = current.strftime("%Y-%m-%d")
            topics_key = f"{TOPICS_PREFIX}{date_key}"
            topics = await r.hgetall(topics_key)

            for topic, count in topics.items():
                topic_counts[topic] += int(count)

            current += timedelta(days=1)

        # Build stats
        stats = []
        for topic, count in topic_counts.items():
            stats.append(TopicStats(
                topic=topic,
                subject="",  # Would need to track subject with topic
                query_count=count,
            ))

        return sorted(stats, key=lambda x: x.query_count, reverse=True)[:limit]

    # ==================== Dashboard ====================

    async def get_dashboard_overview(self) -> DashboardOverview:
        """
        Get dashboard overview data.

        Returns:
            DashboardOverview with cards and charts
        """
        today = date.today()
        yesterday = today - timedelta(days=1)
        week_ago = today - timedelta(days=7)

        # Get today's stats
        today_stats = await self.get_daily_stats(today)
        yesterday_stats = await self.get_daily_stats(yesterday)

        # Get weekly metrics
        weekly_metrics = await self.get_usage_metrics(week_ago, today)

        # Calculate changes
        user_change = 0
        if yesterday_stats.unique_users > 0:
            user_change = ((today_stats.unique_users - yesterday_stats.unique_users)
                          / yesterday_stats.unique_users) * 100

        event_change = 0
        if yesterday_stats.total_events > 0:
            event_change = ((today_stats.total_events - yesterday_stats.total_events)
                           / yesterday_stats.total_events) * 100

        # Build cards
        cards = [
            OverviewCard(
                title="Người dùng hôm nay",
                value=str(today_stats.unique_users),
                change=user_change,
                trend="up" if user_change > 0 else "down" if user_change < 0 else "stable"
            ),
            OverviewCard(
                title="Tổng tương tác",
                value=str(today_stats.total_events),
                change=event_change,
                trend="up" if event_change > 0 else "down" if event_change < 0 else "stable"
            ),
            OverviewCard(
                title="Câu hỏi",
                value=str(today_stats.chat_count),
            ),
            OverviewCard(
                title="Bài kiểm tra",
                value=str(today_stats.quiz_count),
            ),
        ]

        # Build daily chart data (last 7 days)
        daily_chart = []
        for i in range(7):
            d = today - timedelta(days=6-i)
            stats = await self.get_daily_stats(d)
            daily_chart.append({
                "date": d.isoformat(),
                "users": stats.unique_users,
                "events": stats.total_events,
                "chats": stats.chat_count,
            })

        # Get subject breakdown
        subjects = await self.get_subject_breakdown()
        subject_chart = [
            {"name": s.display_name, "value": s.event_count}
            for s in subjects[:5]
        ]

        return DashboardOverview(
            cards=cards,
            daily_chart=daily_chart,
            subject_chart=subject_chart,
        )

    # ==================== Export ====================

    async def export_data(
        self,
        start_date: date,
        end_date: date,
        format: str = "csv"
    ) -> bytes:
        """
        Export analytics data.

        Args:
            start_date: Start date
            end_date: End date
            format: Export format ("csv")

        Returns:
            Exported data as bytes
        """
        if format != "csv":
            raise ValueError(f"Unsupported format: {format}")

        # Collect daily stats
        stats_list = []
        current = start_date
        while current <= end_date:
            stats = await self.get_daily_stats(current)
            stats_list.append({
                "date": stats.date.isoformat(),
                "total_events": stats.total_events,
                "unique_users": stats.unique_users,
                "unique_sessions": stats.unique_sessions,
                "chat_count": stats.chat_count,
                "quiz_count": stats.quiz_count,
                "tts_count": stats.tts_count,
                "stt_count": stats.stt_count,
                "error_count": stats.error_count,
                "avg_latency_ms": round(stats.avg_latency_ms, 2),
            })
            current += timedelta(days=1)

        # Write CSV
        output = io.StringIO()
        if stats_list:
            writer = csv.DictWriter(output, fieldnames=stats_list[0].keys())
            writer.writeheader()
            writer.writerows(stats_list)

        return output.getvalue().encode("utf-8")


# Global service instance
_analytics_service: Optional[AnalyticsService] = None


async def get_analytics_service() -> AnalyticsService:
    """Get or create global analytics service instance"""
    global _analytics_service
    if _analytics_service is None:
        _analytics_service = AnalyticsService()
        await _analytics_service.connect()
    return _analytics_service


async def reset_analytics_service() -> None:
    """Reset the global analytics service for test isolation."""
    global _analytics_service
    if _analytics_service is not None:
        await _analytics_service.disconnect()
        _analytics_service = None
