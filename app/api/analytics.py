"""
Analytics API
Endpoints for analytics dashboard and data export
"""
from datetime import date, timedelta
from typing import Optional
from fastapi import APIRouter, Query, Response
from fastapi.responses import StreamingResponse
import io
import structlog

from ..analytics import get_analytics_service
from ..analytics.models import (
    DailyStats,
    UsageMetrics,
    SubjectBreakdown,
    QuizPerformance,
    TopicStats,
    DashboardOverview,
)

logger = structlog.get_logger(__name__)

# Router
analytics_router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@analytics_router.get("/overview", response_model=DashboardOverview)
async def get_overview():
    """
    Get dashboard overview.

    Returns overview cards, daily charts, and subject breakdown
    for displaying on the analytics dashboard.
    """
    service = await get_analytics_service()
    overview = await service.get_dashboard_overview()

    logger.info("analytics_overview_retrieved")

    return overview


@analytics_router.get("/usage", response_model=UsageMetrics)
async def get_usage_metrics(
    start_date: Optional[date] = Query(
        default=None,
        description="Start date (defaults to 7 days ago)"
    ),
    end_date: Optional[date] = Query(
        default=None,
        description="End date (defaults to today)"
    )
):
    """
    Get usage metrics for a date range.

    Args:
        start_date: Start date (default: 7 days ago)
        end_date: End date (default: today)

    Returns:
        UsageMetrics with aggregated statistics
    """
    if end_date is None:
        end_date = date.today()
    if start_date is None:
        start_date = end_date - timedelta(days=7)

    service = await get_analytics_service()
    metrics = await service.get_usage_metrics(start_date, end_date)

    logger.info(
        "usage_metrics_retrieved",
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        total_events=metrics.total_events
    )

    return metrics


@analytics_router.get("/daily/{target_date}", response_model=DailyStats)
async def get_daily_stats(target_date: date):
    """
    Get statistics for a specific day.

    Args:
        target_date: Date to get stats for

    Returns:
        DailyStats for the day
    """
    service = await get_analytics_service()
    stats = await service.get_daily_stats(target_date)

    return stats


@analytics_router.get("/subjects")
async def get_subject_breakdown():
    """
    Get usage breakdown by subject.

    Returns list of subjects sorted by usage,
    with event counts and percentages.
    """
    service = await get_analytics_service()
    breakdown = await service.get_subject_breakdown()

    return {
        "subjects": [s.model_dump() for s in breakdown],
        "total_subjects": len(breakdown)
    }


@analytics_router.get("/quizzes", response_model=QuizPerformance)
async def get_quiz_performance():
    """
    Get quiz performance statistics.

    Returns aggregate quiz metrics including
    average scores, pass rates, and distribution.
    """
    service = await get_analytics_service()
    performance = await service.get_quiz_performance()

    return performance


@analytics_router.get("/topics")
async def get_popular_topics(
    limit: int = Query(default=10, ge=1, le=50, description="Maximum topics")
):
    """
    Get most popular topics.

    Args:
        limit: Maximum number of topics to return

    Returns:
        List of topics sorted by popularity
    """
    service = await get_analytics_service()
    topics = await service.get_popular_topics(limit)

    return {
        "topics": [t.model_dump() for t in topics],
        "count": len(topics)
    }


@analytics_router.get("/export")
async def export_data(
    start_date: Optional[date] = Query(
        default=None,
        description="Start date (defaults to 30 days ago)"
    ),
    end_date: Optional[date] = Query(
        default=None,
        description="End date (defaults to today)"
    ),
    format: str = Query(default="csv", description="Export format (csv)")
):
    """
    Export analytics data.

    Args:
        start_date: Start date (default: 30 days ago)
        end_date: End date (default: today)
        format: Export format (only "csv" supported)

    Returns:
        CSV file download
    """
    if end_date is None:
        end_date = date.today()
    if start_date is None:
        start_date = end_date - timedelta(days=30)

    service = await get_analytics_service()
    data = await service.export_data(start_date, end_date, format)

    logger.info(
        "analytics_exported",
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        format=format
    )

    # Return as downloadable file
    filename = f"analytics_{start_date}_{end_date}.csv"

    return Response(
        content=data,
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename={filename}"
        }
    )


@analytics_router.get("/realtime")
async def get_realtime_stats():
    """
    Get real-time statistics.

    Returns current active users and recent activity.
    """
    service = await get_analytics_service()
    today_stats = await service.get_daily_stats(date.today())

    return {
        "active_users": today_stats.unique_users,
        "active_sessions": today_stats.unique_sessions,
        "events_today": today_stats.total_events,
        "chats_today": today_stats.chat_count,
        "quizzes_today": today_stats.quiz_count,
        "errors_today": today_stats.error_count,
        "avg_latency_ms": round(today_stats.avg_latency_ms, 2),
    }


@analytics_router.get("/trends")
async def get_trends(
    days: int = Query(default=7, ge=1, le=90, description="Number of days")
):
    """
    Get usage trends over time.

    Args:
        days: Number of days to include

    Returns:
        Daily data points for charting
    """
    service = await get_analytics_service()

    trends = []
    today = date.today()

    for i in range(days):
        d = today - timedelta(days=days - 1 - i)
        stats = await service.get_daily_stats(d)
        trends.append({
            "date": d.isoformat(),
            "users": stats.unique_users,
            "sessions": stats.unique_sessions,
            "events": stats.total_events,
            "chats": stats.chat_count,
            "quizzes": stats.quiz_count,
            "errors": stats.error_count,
        })

    return {
        "period_days": days,
        "data": trends
    }
