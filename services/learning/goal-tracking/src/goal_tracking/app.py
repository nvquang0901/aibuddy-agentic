"""FastAPI Application for Goal Tracking Service."""

import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from aiokafka import AIOKafkaProducer
import redis.asyncio as redis

# Use shared database library
from database import DatabaseConnection, get_db_config

from goal_tracking.config import settings
from goal_tracking.models import (
    Goal,
    GoalStatus,
    GoalCategory,
    Milestone,
    CreateGoalRequest,
    UpdateGoalRequest,
    RecordProgressRequest,
    GoalResponse,
    GoalListResponse,
    ProgressResponse,
    AnalyticsResponse,
    ProgressEntry,
    Notification,
)
from goal_tracking.goals import GoalService
from goal_tracking.progress import ProgressService
from goal_tracking.analytics import AnalyticsService
from goal_tracking.notifications import NotificationService

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class HealthCheckFilter(logging.Filter):
    """Filter out health check endpoint logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True


# Filter out health check logs from uvicorn access logs
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

# Global service instances
db_connection: Optional[DatabaseConnection] = None
redis_client: Optional[redis.Redis] = None
kafka_producer: Optional[AIOKafkaProducer] = None
goal_service: Optional[GoalService] = None
progress_service: Optional[ProgressService] = None
analytics_service: Optional[AnalyticsService] = None
notification_service: Optional[NotificationService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global db_connection, redis_client, kafka_producer
    global goal_service, progress_service, analytics_service, notification_service

    logger.info("Starting Goal Tracking Service...")

    # Initialize MongoDB using shared database library
    try:
        db_config = get_db_config()
        db_connection = DatabaseConnection(db_config)
        db = await db_connection.connect()
        logger.info(f"Connected to MongoDB: {db_config.database_name}")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise

    # Initialize Redis
    try:
        redis_client = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        await redis_client.ping()
        logger.info("Connected to Redis")
    except Exception as e:
        logger.warning(f"Failed to connect to Redis: {e}. Continuing without cache.")
        redis_client = None

    # Initialize Kafka producer
    try:
        kafka_producer = AIOKafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers,
        )
        await kafka_producer.start()
        logger.info("Kafka producer started")
    except Exception as e:
        logger.warning(f"Failed to start Kafka producer: {e}. Notifications disabled.")
        kafka_producer = None

    # Initialize services
    goal_service = GoalService(db, redis_client)
    await goal_service.initialize()

    progress_service = ProgressService(db, goal_service, redis_client)
    await progress_service.initialize()

    analytics_service = AnalyticsService(db, goal_service, progress_service, redis_client)

    notification_service = NotificationService(
        db, goal_service, analytics_service, kafka_producer
    )
    await notification_service.initialize()
    await notification_service.start_scheduler()

    logger.info("Goal Tracking Service started successfully")

    yield

    # Cleanup
    logger.info("Shutting down Goal Tracking Service...")

    if notification_service:
        await notification_service.stop_scheduler()

    if kafka_producer:
        await kafka_producer.stop()

    if redis_client:
        await redis_client.close()

    if db_connection:
        await db_connection.disconnect()

    logger.info("Goal Tracking Service stopped")


# Create FastAPI app
app = FastAPI(
    title="Goal Tracking Service",
    description="Goal setting, progress tracking, and analytics",
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware - use configured origins from environment
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
logger.info(f"CORS configured with origins: {settings.get_cors_origins()}")


# =============================================================================
# Health & Status Endpoints
# =============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": settings.service_name}


@app.get("/metadata")
async def get_metadata():
    """Get service metadata."""
    return {
        "service": settings.service_name,
        "version": "0.1.0",
        "features": [
            "goal_management",
            "milestone_tracking",
            "progress_tracking",
            "analytics",
            "notifications",
            "streaks",
        ],
    }


# =============================================================================
# Goal Endpoints
# =============================================================================

@app.post("/goals", response_model=Goal)
async def create_goal(
    user_id: str,
    request: CreateGoalRequest,
):
    """Create a new goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.create_goal(user_id, request)
    return goal


@app.get("/goals/{goal_id}", response_model=GoalResponse)
async def get_goal(
    goal_id: str,
    include_analytics: bool = False,
):
    """Get goal by ID."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.get_goal(goal_id)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal not found")

    analytics = None
    if include_analytics and analytics_service:
        analytics = await analytics_service.get_goal_analytics(goal_id)

    return GoalResponse(goal=goal, analytics=analytics)


@app.get("/users/{user_id}/goals", response_model=GoalListResponse)
async def get_user_goals(
    user_id: str,
    status: Optional[GoalStatus] = None,
    category: Optional[GoalCategory] = None,
    limit: int = Query(default=50, le=200),
    include_completed: bool = True,
):
    """Get goals for a user."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goals = await goal_service.get_user_goals(
        user_id,
        status=status,
        category=category,
        limit=limit,
        include_completed=include_completed,
    )

    counts = await goal_service.count_user_goals(user_id)

    return GoalListResponse(
        goals=goals,
        total=counts["total"],
        active=counts["active"],
        completed=counts["completed"],
    )


@app.patch("/goals/{goal_id}", response_model=Goal)
async def update_goal(
    goal_id: str,
    request: UpdateGoalRequest,
):
    """Update a goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.update_goal(goal_id, request)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal not found")

    return goal


@app.post("/goals/{goal_id}/activate", response_model=Goal)
async def activate_goal(goal_id: str):
    """Activate a goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.activate_goal(goal_id)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal not found")

    return goal


@app.post("/goals/{goal_id}/pause", response_model=Goal)
async def pause_goal(goal_id: str):
    """Pause a goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.pause_goal(goal_id)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal not found or not active")

    return goal


@app.post("/goals/{goal_id}/complete", response_model=Goal)
async def complete_goal(
    goal_id: str,
    background_tasks: BackgroundTasks,
):
    """Mark goal as completed."""
    if not goal_service or not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.complete_goal(goal_id)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal not found")

    # Send completion notification
    background_tasks.add_task(
        notification_service.notify_goal_completed,
        goal.user_id,
        goal.id,
        goal.title,
        goal.total_points,
    )

    return goal


@app.post("/goals/{goal_id}/abandon", response_model=Goal)
async def abandon_goal(
    goal_id: str,
    reason: Optional[str] = None,
):
    """Abandon a goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.abandon_goal(goal_id, reason)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal not found")

    return goal


@app.delete("/goals/{goal_id}")
async def delete_goal(goal_id: str):
    """Delete a goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    success = await goal_service.delete_goal(goal_id)
    if not success:
        raise HTTPException(status_code=404, detail="Goal not found")

    return {"status": "deleted", "goal_id": goal_id}


# =============================================================================
# Milestone Endpoints
# =============================================================================

@app.post("/goals/{goal_id}/milestones", response_model=Goal)
async def add_milestone(
    goal_id: str,
    milestone: Milestone,
):
    """Add milestone to goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        goal = await goal_service.add_milestone(goal_id, milestone)
        if not goal:
            raise HTTPException(status_code=404, detail="Goal not found")
        return goal
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/goals/{goal_id}/milestones/{milestone_id}/complete", response_model=Goal)
async def complete_milestone(
    goal_id: str,
    milestone_id: str,
    background_tasks: BackgroundTasks,
):
    """Complete a milestone."""
    if not goal_service or not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.complete_milestone(goal_id, milestone_id)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal or milestone not found")

    # Find the milestone for notification
    for m in goal.milestones:
        if m.id == milestone_id:
            background_tasks.add_task(
                notification_service.notify_milestone_achieved,
                goal.user_id,
                goal.id,
                m.title,
                m.reward_points,
            )
            break

    return goal


@app.delete("/goals/{goal_id}/milestones/{milestone_id}", response_model=Goal)
async def remove_milestone(
    goal_id: str,
    milestone_id: str,
):
    """Remove milestone from goal."""
    if not goal_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    goal = await goal_service.remove_milestone(goal_id, milestone_id)
    if not goal:
        raise HTTPException(status_code=404, detail="Goal or milestone not found")

    return goal


# =============================================================================
# Progress Endpoints
# =============================================================================

@app.post("/progress", response_model=ProgressResponse)
async def record_progress(
    user_id: str,
    request: RecordProgressRequest,
    background_tasks: BackgroundTasks,
):
    """Record progress for a goal."""
    if not progress_service or not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        result = await progress_service.record_progress(user_id, request)

        # Send notifications if milestone achieved or goal completed
        if result.milestone_achieved:
            background_tasks.add_task(
                notification_service.notify_milestone_achieved,
                user_id,
                result.goal.id,
                result.milestone_achieved.title,
                result.milestone_achieved.reward_points,
            )

        if result.goal_completed:
            background_tasks.add_task(
                notification_service.notify_goal_completed,
                user_id,
                result.goal.id,
                result.goal.title,
                result.goal.total_points,
            )

        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/goals/{goal_id}/progress", response_model=List[ProgressEntry])
async def get_goal_progress(
    goal_id: str,
    limit: int = Query(default=50, le=200),
):
    """Get progress history for a goal."""
    if not progress_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    entries = await progress_service.get_progress_history(goal_id, limit=limit)
    return entries


@app.get("/users/{user_id}/progress")
async def get_user_progress(
    user_id: str,
    days: int = Query(default=30, le=365),
):
    """Get user progress summary."""
    if not progress_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    summary = await progress_service.get_progress_summary(user_id, days=days)
    daily = await progress_service.get_daily_progress(user_id, days=days)

    return {
        "summary": summary,
        "daily_progress": daily,
    }


# =============================================================================
# Analytics Endpoints
# =============================================================================

@app.get("/users/{user_id}/analytics", response_model=AnalyticsResponse)
async def get_user_analytics(
    user_id: str,
    period_days: int = Query(default=30, le=365),
):
    """Get analytics for a user."""
    if not analytics_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    user_analytics = await analytics_service.get_user_analytics(user_id, period_days)
    streak_info = await analytics_service.get_streak_info(user_id)

    return AnalyticsResponse(
        user_analytics=user_analytics,
        streak_info=streak_info,
    )


@app.get("/goals/{goal_id}/analytics")
async def get_goal_analytics(
    goal_id: str,
    period_days: int = Query(default=30, le=365),
):
    """Get analytics for a goal."""
    if not analytics_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    analytics = await analytics_service.get_goal_analytics(goal_id, period_days)
    if not analytics:
        raise HTTPException(status_code=404, detail="Goal not found")

    chart_data = await analytics_service.get_progress_chart_data(goal_id, period_days)

    return {
        "analytics": analytics,
        "chart_data": chart_data,
    }


@app.get("/users/{user_id}/streak")
async def get_streak_info(user_id: str):
    """Get streak information for a user."""
    if not analytics_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    streak = await analytics_service.get_streak_info(user_id)
    return streak


@app.get("/users/{user_id}/heatmap")
async def get_activity_heatmap(
    user_id: str,
    year: Optional[int] = None,
):
    """Get activity heatmap data."""
    if not analytics_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    heatmap = await analytics_service.get_activity_heatmap(user_id, year)
    return {"heatmap": heatmap}


@app.get("/leaderboard")
async def get_leaderboard(
    metric: str = Query(default="streak", regex="^(streak|progress|goals_completed)$"),
    limit: int = Query(default=10, le=50),
):
    """Get leaderboard."""
    if not analytics_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    leaderboard = await analytics_service.get_leaderboard(metric, limit)
    return {"metric": metric, "entries": leaderboard}


# =============================================================================
# Notification Endpoints
# =============================================================================

@app.get("/users/{user_id}/notifications", response_model=List[Notification])
async def get_notifications(
    user_id: str,
    limit: int = Query(default=50, le=100),
    unread_only: bool = False,
):
    """Get notifications for a user."""
    if not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    notifications = await notification_service.get_user_notifications(
        user_id, limit=limit, unread_only=unread_only
    )
    return notifications


@app.get("/users/{user_id}/notifications/count")
async def get_notification_count(user_id: str):
    """Get unread notification count."""
    if not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    count = await notification_service.get_unread_count(user_id)
    return {"unread_count": count}


@app.post("/notifications/{notification_id}/read")
async def mark_notification_read(
    notification_id: str,
    user_id: str,
):
    """Mark notification as read."""
    if not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    success = await notification_service.mark_as_read(notification_id, user_id)
    if not success:
        raise HTTPException(status_code=404, detail="Notification not found")

    return {"status": "read"}


@app.post("/users/{user_id}/notifications/read-all")
async def mark_all_notifications_read(user_id: str):
    """Mark all notifications as read."""
    if not notification_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    count = await notification_service.mark_all_as_read(user_id)
    return {"marked_count": count}


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "goal_tracking.app:app",
        host="0.0.0.0",
        port=settings.service_port,
        reload=settings.debug,
    )
