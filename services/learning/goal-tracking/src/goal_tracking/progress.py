"""Progress tracking service."""

import logging
import uuid
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
import redis.asyncio as redis

from goal_tracking.models import (
    ProgressEntry,
    ProgressType,
    DailyProgress,
    Goal,
    GoalStatus,
    Milestone,
    MilestoneStatus,
    RecordProgressRequest,
    ProgressResponse,
)
from goal_tracking.goals import GoalService
from goal_tracking.config import settings

logger = logging.getLogger(__name__)


class ProgressService:
    """Service for tracking progress."""

    COLLECTION_NAME = "progress_entries"
    DAILY_COLLECTION = "daily_progress"

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        goal_service: GoalService,
        redis_client: Optional[redis.Redis] = None,
    ):
        """Initialize progress service.

        Args:
            db: MongoDB database instance
            goal_service: Goal service instance
            redis_client: Redis client for caching
        """
        self.db = db
        self.goal_service = goal_service
        self.redis = redis_client
        self.collection = db[self.COLLECTION_NAME]
        self.daily_collection = db[self.DAILY_COLLECTION]

    async def initialize(self):
        """Initialize indexes."""
        # Progress entries indexes
        await self.collection.create_index("goal_id")
        await self.collection.create_index("user_id")
        await self.collection.create_index("created_at")
        await self.collection.create_index([("user_id", 1), ("created_at", -1)])
        await self.collection.create_index([("goal_id", 1), ("created_at", -1)])

        # Daily progress indexes
        await self.daily_collection.create_index([("user_id", 1), ("date", -1)])
        await self.daily_collection.create_index([("goal_id", 1), ("date", -1)])

        logger.info("Progress service initialized with indexes")

    async def record_progress(
        self,
        user_id: str,
        request: RecordProgressRequest,
    ) -> ProgressResponse:
        """Record progress for a goal.

        Args:
            user_id: User identifier
            request: Progress record request

        Returns:
            ProgressResponse with updated goal
        """
        # Get current goal state
        goal = await self.goal_service.get_goal(request.goal_id)
        if not goal:
            raise ValueError(f"Goal not found: {request.goal_id}")

        if goal.user_id != user_id:
            raise ValueError("Goal does not belong to user")

        if goal.status != GoalStatus.ACTIVE:
            raise ValueError(f"Cannot record progress for {goal.status} goal")

        # Create progress entry
        entry = ProgressEntry(
            id=str(uuid.uuid4()),
            goal_id=request.goal_id,
            user_id=user_id,
            progress_type=request.progress_type,
            value=request.value,
            previous_value=goal.current_value,
            unit=goal.unit,
            milestone_id=request.milestone_id,
            session_id=request.session_id,
            source=request.source,
            title=request.title,
            description=request.description,
            duration_minutes=request.duration_minutes,
            metadata=request.metadata,
        )

        # Store progress entry
        await self.collection.insert_one(entry.model_dump())
        logger.info(f"Recorded progress entry {entry.id} for goal {request.goal_id}")

        # Update goal progress
        new_value = goal.current_value + request.value
        updated_goal = await self.goal_service.update_progress(
            request.goal_id,
            new_value,
            increment=False,
        )

        # Update streak
        await self.goal_service.update_streak(request.goal_id)

        # Check milestone completion
        milestone_achieved = None
        if request.milestone_id:
            milestone_achieved = await self._check_milestone_completion(
                updated_goal, request.milestone_id
            )

        # Update daily progress
        await self._update_daily_progress(user_id, request.goal_id, entry)

        # Check goal completion
        goal_completed = updated_goal.status == GoalStatus.COMPLETED

        # Refresh goal
        updated_goal = await self.goal_service.get_goal(request.goal_id)

        return ProgressResponse(
            progress_entry=entry,
            goal=updated_goal,
            milestone_achieved=milestone_achieved,
            goal_completed=goal_completed,
            streak_updated=True,
            new_streak=updated_goal.streak_days,
        )

    async def record_session_progress(
        self,
        user_id: str,
        goal_id: str,
        session_id: str,
        duration_minutes: int,
        progress_value: float,
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ProgressResponse:
        """Record progress from a learning session.

        Args:
            user_id: User identifier
            goal_id: Goal identifier
            session_id: Session identifier
            duration_minutes: Session duration
            progress_value: Progress made
            title: Session title
            metadata: Additional metadata

        Returns:
            ProgressResponse
        """
        request = RecordProgressRequest(
            goal_id=goal_id,
            value=progress_value,
            progress_type=ProgressType.SESSION,
            session_id=session_id,
            source="tutor",
            title=title or "Learning session",
            duration_minutes=duration_minutes,
            metadata=metadata or {},
        )

        return await self.record_progress(user_id, request)

    async def get_progress_history(
        self,
        goal_id: str,
        limit: int = 50,
        since: Optional[datetime] = None,
    ) -> List[ProgressEntry]:
        """Get progress history for a goal.

        Args:
            goal_id: Goal identifier
            limit: Maximum entries
            since: Filter entries after this time

        Returns:
            List of ProgressEntry
        """
        query: Dict[str, Any] = {"goal_id": goal_id}
        if since:
            query["created_at"] = {"$gte": since}

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)

        entries = []
        async for doc in cursor:
            entries.append(ProgressEntry(**doc))

        return entries

    async def get_user_progress_history(
        self,
        user_id: str,
        limit: int = 50,
        since: Optional[datetime] = None,
        goal_id: Optional[str] = None,
    ) -> List[ProgressEntry]:
        """Get progress history for a user.

        Args:
            user_id: User identifier
            limit: Maximum entries
            since: Filter entries after this time
            goal_id: Filter by goal

        Returns:
            List of ProgressEntry
        """
        query: Dict[str, Any] = {"user_id": user_id}
        if since:
            query["created_at"] = {"$gte": since}
        if goal_id:
            query["goal_id"] = goal_id

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)

        entries = []
        async for doc in cursor:
            entries.append(ProgressEntry(**doc))

        return entries

    async def get_daily_progress(
        self,
        user_id: str,
        days: int = 30,
        goal_id: Optional[str] = None,
    ) -> List[DailyProgress]:
        """Get daily progress aggregation.

        Args:
            user_id: User identifier
            days: Number of days to retrieve
            goal_id: Filter by goal

        Returns:
            List of DailyProgress
        """
        start_date = (datetime.utcnow() - timedelta(days=days)).date()

        query: Dict[str, Any] = {
            "user_id": user_id,
            "date": {"$gte": start_date.isoformat()},
        }
        if goal_id:
            query["goal_id"] = goal_id

        cursor = self.daily_collection.find(query).sort("date", -1)

        entries = []
        async for doc in cursor:
            # Convert date string back to date object
            doc["date"] = date.fromisoformat(doc["date"]) if isinstance(doc["date"], str) else doc["date"]
            entries.append(DailyProgress(**doc))

        return entries

    async def get_today_progress(
        self,
        user_id: str,
        goal_id: Optional[str] = None,
    ) -> Optional[DailyProgress]:
        """Get today's progress.

        Args:
            user_id: User identifier
            goal_id: Filter by goal

        Returns:
            DailyProgress or None
        """
        today = date.today().isoformat()

        query: Dict[str, Any] = {
            "user_id": user_id,
            "date": today,
        }
        if goal_id:
            query["goal_id"] = goal_id

        doc = await self.daily_collection.find_one(query)
        if doc:
            doc["date"] = date.fromisoformat(doc["date"]) if isinstance(doc["date"], str) else doc["date"]
            return DailyProgress(**doc)

        return None

    async def _check_milestone_completion(
        self,
        goal: Goal,
        milestone_id: str,
    ) -> Optional[Milestone]:
        """Check if milestone should be marked complete.

        Args:
            goal: Goal object
            milestone_id: Milestone identifier

        Returns:
            Completed Milestone or None
        """
        for milestone in goal.milestones:
            if milestone.id == milestone_id:
                if milestone.status != MilestoneStatus.COMPLETED:
                    # Check if target reached
                    if goal.current_value >= milestone.target_value:
                        await self.goal_service.complete_milestone(goal.id, milestone_id)
                        milestone.status = MilestoneStatus.COMPLETED
                        milestone.completed_at = datetime.utcnow()
                        return milestone
                break

        return None

    async def _update_daily_progress(
        self,
        user_id: str,
        goal_id: str,
        entry: ProgressEntry,
    ):
        """Update daily progress aggregation.

        Args:
            user_id: User identifier
            goal_id: Goal identifier
            entry: Progress entry
        """
        today = date.today().isoformat()

        update = {
            "$inc": {
                "total_sessions": 1 if entry.progress_type == ProgressType.SESSION else 0,
                "total_duration_minutes": entry.duration_minutes or 0,
                "total_progress_value": entry.value,
                "milestones_completed": 1 if entry.progress_type == ProgressType.MILESTONE else 0,
            },
            "$push": {
                "activities": entry.title or entry.progress_type.value,
            },
            "$setOnInsert": {
                "user_id": user_id,
                "goal_id": goal_id,
                "date": today,
            },
        }

        await self.daily_collection.update_one(
            {"user_id": user_id, "goal_id": goal_id, "date": today},
            update,
            upsert=True,
        )

        # Also update user-level daily progress (without goal_id filter)
        await self.daily_collection.update_one(
            {"user_id": user_id, "goal_id": None, "date": today},
            update,
            upsert=True,
        )

    async def calculate_progress_rate(
        self,
        goal_id: str,
        days: int = 7,
    ) -> Dict[str, float]:
        """Calculate progress rate for a goal.

        Args:
            goal_id: Goal identifier
            days: Days to analyze

        Returns:
            Dict with rate statistics
        """
        start_date = datetime.utcnow() - timedelta(days=days)

        # Get progress entries
        entries = await self.get_progress_history(goal_id, limit=1000, since=start_date)

        if not entries:
            return {
                "average_daily": 0,
                "total_progress": 0,
                "active_days": 0,
                "consistency": 0,
            }

        # Calculate statistics
        total_progress = sum(e.value for e in entries)

        # Group by date
        daily_values: Dict[str, float] = {}
        for entry in entries:
            day_key = entry.created_at.date().isoformat()
            daily_values[day_key] = daily_values.get(day_key, 0) + entry.value

        active_days = len(daily_values)
        average_daily = total_progress / days if days > 0 else 0
        consistency = active_days / days if days > 0 else 0

        return {
            "average_daily": average_daily,
            "total_progress": total_progress,
            "active_days": active_days,
            "consistency": consistency,
        }

    async def get_progress_summary(
        self,
        user_id: str,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Get progress summary for a user.

        Args:
            user_id: User identifier
            days: Days to summarize

        Returns:
            Summary dictionary
        """
        start_date = datetime.utcnow() - timedelta(days=days)

        # Aggregate progress
        pipeline = [
            {
                "$match": {
                    "user_id": user_id,
                    "created_at": {"$gte": start_date},
                }
            },
            {
                "$group": {
                    "_id": None,
                    "total_entries": {"$sum": 1},
                    "total_progress": {"$sum": "$value"},
                    "total_duration": {"$sum": {"$ifNull": ["$duration_minutes", 0]}},
                    "unique_goals": {"$addToSet": "$goal_id"},
                    "session_count": {
                        "$sum": {
                            "$cond": [{"$eq": ["$progress_type", "session"]}, 1, 0]
                        }
                    },
                }
            },
        ]

        result = await self.collection.aggregate(pipeline).to_list(1)

        if result:
            data = result[0]
            return {
                "total_entries": data["total_entries"],
                "total_progress": data["total_progress"],
                "total_duration_minutes": data["total_duration"],
                "goals_worked_on": len(data["unique_goals"]),
                "session_count": data["session_count"],
                "period_days": days,
            }

        return {
            "total_entries": 0,
            "total_progress": 0,
            "total_duration_minutes": 0,
            "goals_worked_on": 0,
            "session_count": 0,
            "period_days": days,
        }
