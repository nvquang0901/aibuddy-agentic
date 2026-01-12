"""Goal management service."""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
import redis.asyncio as redis

from goal_tracking.models import (
    Goal,
    GoalStatus,
    GoalCategory,
    GoalPriority,
    Milestone,
    MilestoneStatus,
    CreateGoalRequest,
    UpdateGoalRequest,
)
from goal_tracking.config import settings

logger = logging.getLogger(__name__)


class GoalService:
    """Service for managing goals."""

    COLLECTION_NAME = "goals"

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        redis_client: Optional[redis.Redis] = None,
    ):
        """Initialize goal service.

        Args:
            db: MongoDB database instance
            redis_client: Redis client for caching
        """
        self.db = db
        self.redis = redis_client
        self.collection = db[self.COLLECTION_NAME]

    async def initialize(self):
        """Initialize indexes."""
        await self.collection.create_index("user_id")
        await self.collection.create_index("status")
        await self.collection.create_index("category")
        await self.collection.create_index([("user_id", 1), ("status", 1)])
        await self.collection.create_index([("user_id", 1), ("created_at", -1)])
        await self.collection.create_index("target_date")
        logger.info("Goal service initialized with indexes")

    async def create_goal(
        self,
        user_id: str,
        request: CreateGoalRequest,
    ) -> Goal:
        """Create a new goal.

        Args:
            user_id: User identifier
            request: Goal creation request

        Returns:
            Created Goal
        """
        goal_id = str(uuid.uuid4())

        # Process milestones
        milestones = []
        for i, m in enumerate(request.milestones):
            milestone = Milestone(
                id=str(uuid.uuid4()),
                title=m.title,
                description=m.description,
                target_value=m.target_value,
                unit=m.unit,
                order=i,
                target_date=m.target_date,
                reward_points=m.reward_points,
            )
            milestones.append(milestone)

        goal = Goal(
            id=goal_id,
            user_id=user_id,
            title=request.title,
            description=request.description,
            category=request.category,
            tags=request.tags,
            priority=request.priority,
            status=GoalStatus.DRAFT,
            target_value=request.target_value,
            unit=request.unit,
            milestones=milestones,
            start_date=request.start_date or datetime.utcnow(),
            target_date=request.target_date,
            reminder_enabled=request.reminder_enabled,
            reminder_frequency=request.reminder_frequency,
            reminder_time=request.reminder_time,
        )

        await self.collection.insert_one(goal.model_dump())
        logger.info(f"Created goal {goal_id} for user {user_id}")

        await self._invalidate_cache(user_id)
        return goal

    async def get_goal(self, goal_id: str) -> Optional[Goal]:
        """Get goal by ID.

        Args:
            goal_id: Goal identifier

        Returns:
            Goal or None
        """
        doc = await self.collection.find_one({"id": goal_id})
        if doc:
            return Goal(**doc)
        return None

    async def get_user_goals(
        self,
        user_id: str,
        status: Optional[GoalStatus] = None,
        category: Optional[GoalCategory] = None,
        limit: int = 50,
        include_completed: bool = True,
    ) -> List[Goal]:
        """Get goals for a user.

        Args:
            user_id: User identifier
            status: Filter by status
            category: Filter by category
            limit: Maximum results
            include_completed: Include completed goals

        Returns:
            List of Goals
        """
        # Check cache
        cache_key = f"goals:{user_id}:{status}:{category}:{include_completed}"
        if self.redis:
            cached = await self.redis.get(cache_key)
            if cached:
                import json
                data = json.loads(cached)
                return [Goal(**g) for g in data]

        query: Dict[str, Any] = {"user_id": user_id}

        if status:
            query["status"] = status.value
        elif not include_completed:
            query["status"] = {"$nin": [GoalStatus.COMPLETED.value, GoalStatus.ABANDONED.value]}

        if category:
            query["category"] = category.value

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)

        goals = []
        async for doc in cursor:
            goals.append(Goal(**doc))

        # Cache results
        if self.redis:
            import json
            await self.redis.setex(
                cache_key,
                settings.redis_cache_ttl,
                json.dumps([g.model_dump() for g in goals], default=str),
            )

        return goals

    async def get_active_goals(self, user_id: str) -> List[Goal]:
        """Get active goals for a user.

        Args:
            user_id: User identifier

        Returns:
            List of active Goals
        """
        return await self.get_user_goals(
            user_id,
            status=GoalStatus.ACTIVE,
            include_completed=False,
        )

    async def update_goal(
        self,
        goal_id: str,
        request: UpdateGoalRequest,
    ) -> Optional[Goal]:
        """Update a goal.

        Args:
            goal_id: Goal identifier
            request: Update request

        Returns:
            Updated Goal or None
        """
        update_data = request.model_dump(exclude_unset=True)
        if not update_data:
            return await self.get_goal(goal_id)

        update_data["updated_at"] = datetime.utcnow()

        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {"$set": update_data},
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            logger.info(f"Updated goal {goal_id}")
            return goal

        return None

    async def activate_goal(self, goal_id: str) -> Optional[Goal]:
        """Activate a goal.

        Args:
            goal_id: Goal identifier

        Returns:
            Updated Goal or None
        """
        goal = await self.get_goal(goal_id)
        if not goal:
            return None

        if goal.status not in [GoalStatus.DRAFT, GoalStatus.PAUSED]:
            logger.warning(f"Cannot activate goal {goal_id} with status {goal.status}")
            return goal

        update_data = {
            "status": GoalStatus.ACTIVE.value,
            "updated_at": datetime.utcnow(),
        }

        if not goal.start_date:
            update_data["start_date"] = datetime.utcnow()

        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {"$set": update_data},
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            logger.info(f"Activated goal {goal_id}")
            return goal

        return None

    async def pause_goal(self, goal_id: str) -> Optional[Goal]:
        """Pause a goal.

        Args:
            goal_id: Goal identifier

        Returns:
            Updated Goal or None
        """
        result = await self.collection.find_one_and_update(
            {"id": goal_id, "status": GoalStatus.ACTIVE.value},
            {"$set": {"status": GoalStatus.PAUSED.value, "updated_at": datetime.utcnow()}},
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            logger.info(f"Paused goal {goal_id}")
            return goal

        return None

    async def complete_goal(self, goal_id: str) -> Optional[Goal]:
        """Mark goal as completed.

        Args:
            goal_id: Goal identifier

        Returns:
            Updated Goal or None
        """
        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {
                "$set": {
                    "status": GoalStatus.COMPLETED.value,
                    "completed_at": datetime.utcnow(),
                    "current_value": await self._get_target_value(goal_id),
                    "updated_at": datetime.utcnow(),
                }
            },
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            logger.info(f"Completed goal {goal_id}")
            return goal

        return None

    async def abandon_goal(self, goal_id: str, reason: Optional[str] = None) -> Optional[Goal]:
        """Abandon a goal.

        Args:
            goal_id: Goal identifier
            reason: Optional reason for abandoning

        Returns:
            Updated Goal or None
        """
        update_data = {
            "status": GoalStatus.ABANDONED.value,
            "updated_at": datetime.utcnow(),
        }

        if reason:
            update_data["metadata.abandon_reason"] = reason

        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {"$set": update_data},
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            logger.info(f"Abandoned goal {goal_id}")
            return goal

        return None

    async def delete_goal(self, goal_id: str) -> bool:
        """Delete a goal.

        Args:
            goal_id: Goal identifier

        Returns:
            True if deleted
        """
        goal = await self.get_goal(goal_id)
        if not goal:
            return False

        result = await self.collection.delete_one({"id": goal_id})
        if result.deleted_count > 0:
            await self._invalidate_cache(goal.user_id)
            logger.info(f"Deleted goal {goal_id}")
            return True

        return False

    # =========================================================================
    # Milestone Management
    # =========================================================================

    async def add_milestone(
        self,
        goal_id: str,
        milestone: Milestone,
    ) -> Optional[Goal]:
        """Add milestone to goal.

        Args:
            goal_id: Goal identifier
            milestone: Milestone to add

        Returns:
            Updated Goal or None
        """
        goal = await self.get_goal(goal_id)
        if not goal:
            return None

        if len(goal.milestones) >= settings.max_milestones_per_goal:
            raise ValueError(f"Maximum {settings.max_milestones_per_goal} milestones allowed")

        milestone.id = str(uuid.uuid4())
        milestone.order = len(goal.milestones)

        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {
                "$push": {"milestones": milestone.model_dump()},
                "$set": {"updated_at": datetime.utcnow()},
            },
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            return goal

        return None

    async def update_milestone(
        self,
        goal_id: str,
        milestone_id: str,
        updates: Dict[str, Any],
    ) -> Optional[Goal]:
        """Update a milestone.

        Args:
            goal_id: Goal identifier
            milestone_id: Milestone identifier
            updates: Fields to update

        Returns:
            Updated Goal or None
        """
        update_fields = {f"milestones.$.{k}": v for k, v in updates.items()}
        update_fields["updated_at"] = datetime.utcnow()

        result = await self.collection.find_one_and_update(
            {"id": goal_id, "milestones.id": milestone_id},
            {"$set": update_fields},
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            return goal

        return None

    async def complete_milestone(
        self,
        goal_id: str,
        milestone_id: str,
    ) -> Optional[Goal]:
        """Mark milestone as completed.

        Args:
            goal_id: Goal identifier
            milestone_id: Milestone identifier

        Returns:
            Updated Goal or None
        """
        return await self.update_milestone(
            goal_id,
            milestone_id,
            {
                "status": MilestoneStatus.COMPLETED.value,
                "completed_at": datetime.utcnow(),
            },
        )

    async def remove_milestone(
        self,
        goal_id: str,
        milestone_id: str,
    ) -> Optional[Goal]:
        """Remove milestone from goal.

        Args:
            goal_id: Goal identifier
            milestone_id: Milestone identifier

        Returns:
            Updated Goal or None
        """
        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {
                "$pull": {"milestones": {"id": milestone_id}},
                "$set": {"updated_at": datetime.utcnow()},
            },
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            return goal

        return None

    # =========================================================================
    # Progress Updates
    # =========================================================================

    async def update_progress(
        self,
        goal_id: str,
        new_value: float,
        increment: bool = False,
    ) -> Optional[Goal]:
        """Update goal progress.

        Args:
            goal_id: Goal identifier
            new_value: New progress value or increment
            increment: If True, add to current value

        Returns:
            Updated Goal or None
        """
        if increment:
            result = await self.collection.find_one_and_update(
                {"id": goal_id},
                {
                    "$inc": {"current_value": new_value},
                    "$set": {"updated_at": datetime.utcnow()},
                },
                return_document=True,
            )
        else:
            result = await self.collection.find_one_and_update(
                {"id": goal_id},
                {
                    "$set": {
                        "current_value": new_value,
                        "updated_at": datetime.utcnow(),
                    }
                },
                return_document=True,
            )

        if result:
            goal = Goal(**result)

            # Check if goal should be completed
            if goal.current_value >= goal.target_value and goal.status == GoalStatus.ACTIVE:
                return await self.complete_goal(goal_id)

            await self._invalidate_cache(goal.user_id)
            return goal

        return None

    async def update_streak(
        self,
        goal_id: str,
        activity_date: Optional[datetime] = None,
    ) -> Optional[Goal]:
        """Update goal streak.

        Args:
            goal_id: Goal identifier
            activity_date: Date of activity (default: now)

        Returns:
            Updated Goal or None
        """
        goal = await self.get_goal(goal_id)
        if not goal:
            return None

        activity_date = activity_date or datetime.utcnow()
        today = activity_date.date()

        # Check if streak continues
        if goal.last_activity_date:
            days_since_last = (today - goal.last_activity_date).days

            if days_since_last == 0:
                # Same day, no streak change
                return goal
            elif days_since_last == 1:
                # Consecutive day, increment streak
                new_streak = goal.streak_days + 1
            else:
                # Streak broken (considering grace period)
                grace_hours = settings.streak_grace_period_hours
                hours_since_last = (activity_date - datetime.combine(
                    goal.last_activity_date, datetime.min.time()
                )).total_seconds() / 3600

                if hours_since_last <= grace_hours:
                    new_streak = goal.streak_days + 1
                else:
                    new_streak = 1
        else:
            new_streak = 1

        longest_streak = max(goal.longest_streak, new_streak)

        result = await self.collection.find_one_and_update(
            {"id": goal_id},
            {
                "$set": {
                    "streak_days": new_streak,
                    "longest_streak": longest_streak,
                    "last_activity_date": today.isoformat(),
                    "updated_at": datetime.utcnow(),
                }
            },
            return_document=True,
        )

        if result:
            goal = Goal(**result)
            await self._invalidate_cache(goal.user_id)
            return goal

        return None

    # =========================================================================
    # Queries
    # =========================================================================

    async def get_expiring_goals(
        self,
        days_ahead: int = 7,
    ) -> List[Goal]:
        """Get goals expiring soon.

        Args:
            days_ahead: Days to look ahead

        Returns:
            List of expiring Goals
        """
        deadline = datetime.utcnow() + timedelta(days=days_ahead)

        cursor = self.collection.find({
            "status": GoalStatus.ACTIVE.value,
            "target_date": {
                "$lte": deadline,
                "$gte": datetime.utcnow(),
            },
        }).sort("target_date", 1)

        goals = []
        async for doc in cursor:
            goals.append(Goal(**doc))

        return goals

    async def get_goals_needing_attention(
        self,
        user_id: str,
    ) -> List[Goal]:
        """Get goals that need attention (behind schedule, no recent activity).

        Args:
            user_id: User identifier

        Returns:
            List of Goals needing attention
        """
        # Goals with no activity in last 3 days
        cutoff_date = (datetime.utcnow() - timedelta(days=3)).date().isoformat()

        cursor = self.collection.find({
            "user_id": user_id,
            "status": GoalStatus.ACTIVE.value,
            "$or": [
                {"last_activity_date": {"$lt": cutoff_date}},
                {"last_activity_date": None},
            ],
        })

        goals = []
        async for doc in cursor:
            goals.append(Goal(**doc))

        return goals

    async def count_user_goals(
        self,
        user_id: str,
        status: Optional[GoalStatus] = None,
    ) -> Dict[str, int]:
        """Count goals by status.

        Args:
            user_id: User identifier
            status: Filter by specific status

        Returns:
            Dict with counts
        """
        pipeline = [
            {"$match": {"user_id": user_id}},
            {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        ]

        result = {}
        async for doc in self.collection.aggregate(pipeline):
            result[doc["_id"]] = doc["count"]

        return {
            "total": sum(result.values()),
            "active": result.get(GoalStatus.ACTIVE.value, 0),
            "completed": result.get(GoalStatus.COMPLETED.value, 0),
            "draft": result.get(GoalStatus.DRAFT.value, 0),
            "paused": result.get(GoalStatus.PAUSED.value, 0),
            "abandoned": result.get(GoalStatus.ABANDONED.value, 0),
        }

    # =========================================================================
    # Helpers
    # =========================================================================

    async def _get_target_value(self, goal_id: str) -> float:
        """Get goal's target value."""
        goal = await self.get_goal(goal_id)
        return goal.target_value if goal else 100

    async def _invalidate_cache(self, user_id: str):
        """Invalidate user's goal cache."""
        if self.redis:
            keys = await self.redis.keys(f"goals:{user_id}:*")
            if keys:
                await self.redis.delete(*keys)
