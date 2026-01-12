"""Analytics service for goal tracking."""

import logging
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
import redis.asyncio as redis

from goal_tracking.models import (
    Goal,
    GoalStatus,
    GoalAnalytics,
    UserAnalytics,
    StreakInfo,
    DailyProgress,
)
from goal_tracking.goals import GoalService
from goal_tracking.progress import ProgressService
from goal_tracking.config import settings

logger = logging.getLogger(__name__)


class AnalyticsService:
    """Service for computing analytics and statistics."""

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        goal_service: GoalService,
        progress_service: ProgressService,
        redis_client: Optional[redis.Redis] = None,
    ):
        """Initialize analytics service.

        Args:
            db: MongoDB database instance
            goal_service: Goal service
            progress_service: Progress service
            redis_client: Redis client for caching
        """
        self.db = db
        self.goal_service = goal_service
        self.progress_service = progress_service
        self.redis = redis_client

    async def get_goal_analytics(
        self,
        goal_id: str,
        period_days: int = 30,
    ) -> Optional[GoalAnalytics]:
        """Get analytics for a single goal.

        Args:
            goal_id: Goal identifier
            period_days: Analysis period

        Returns:
            GoalAnalytics or None
        """
        goal = await self.goal_service.get_goal(goal_id)
        if not goal:
            return None

        # Check cache
        cache_key = f"analytics:goal:{goal_id}:{period_days}"
        if self.redis:
            cached = await self.redis.get(cache_key)
            if cached:
                import json
                return GoalAnalytics(**json.loads(cached))

        period_start = datetime.utcnow() - timedelta(days=period_days)

        # Get progress history
        progress_entries = await self.progress_service.get_progress_history(
            goal_id, limit=1000, since=period_start
        )

        # Calculate progress stats
        total_progress = sum(e.value for e in progress_entries)
        total_time = sum(e.duration_minutes or 0 for e in progress_entries)
        total_sessions = sum(1 for e in progress_entries if e.duration_minutes)

        # Daily progress calculation
        daily_values: Dict[str, float] = {}
        for entry in progress_entries:
            day_key = entry.created_at.date().isoformat()
            daily_values[day_key] = daily_values.get(day_key, 0) + entry.value

        active_days = len(daily_values)
        average_daily = total_progress / period_days if period_days > 0 else 0
        best_daily = max(daily_values.values()) if daily_values else 0
        average_session = total_time / total_sessions if total_sessions > 0 else 0

        # Milestone stats
        milestones_total = len(goal.milestones)
        milestones_completed = goal.milestones_completed
        milestones_on_track = sum(
            1 for m in goal.milestones
            if m.target_date and m.target_date > datetime.utcnow()
            and m.progress_percentage >= self._expected_progress(m.target_date, goal.start_date)
        )

        # Estimate completion
        estimated_completion = None
        on_track = True
        days_ahead_behind = 0

        if average_daily > 0:
            remaining = goal.target_value - goal.current_value
            days_to_complete = remaining / average_daily
            estimated_completion = datetime.utcnow() + timedelta(days=days_to_complete)

            if goal.target_date:
                days_ahead_behind = (goal.target_date - estimated_completion).days
                on_track = days_ahead_behind >= 0

        analytics = GoalAnalytics(
            goal_id=goal_id,
            user_id=goal.user_id,
            total_progress=total_progress,
            average_daily_progress=average_daily,
            best_daily_progress=best_daily,
            total_time_minutes=total_time,
            average_session_minutes=average_session,
            total_sessions=total_sessions,
            milestones_total=milestones_total,
            milestones_completed=milestones_completed,
            milestones_on_track=milestones_on_track,
            current_streak=goal.streak_days,
            longest_streak=goal.longest_streak,
            total_active_days=active_days,
            estimated_completion_date=estimated_completion,
            on_track=on_track,
            days_ahead_behind=days_ahead_behind,
            period_start=period_start,
            period_end=datetime.utcnow(),
        )

        # Cache result
        if self.redis:
            import json
            await self.redis.setex(
                cache_key,
                settings.redis_cache_ttl,
                json.dumps(analytics.model_dump(), default=str),
            )

        return analytics

    async def get_user_analytics(
        self,
        user_id: str,
        period_days: int = 30,
    ) -> UserAnalytics:
        """Get analytics for a user across all goals.

        Args:
            user_id: User identifier
            period_days: Analysis period

        Returns:
            UserAnalytics
        """
        # Check cache
        cache_key = f"analytics:user:{user_id}:{period_days}"
        if self.redis:
            cached = await self.redis.get(cache_key)
            if cached:
                import json
                return UserAnalytics(**json.loads(cached))

        period_start = datetime.utcnow() - timedelta(days=period_days)

        # Get goal counts
        goal_counts = await self.goal_service.count_user_goals(user_id)

        # Get all user goals
        all_goals = await self.goal_service.get_user_goals(user_id, limit=200)

        # Calculate aggregates
        total_points = sum(g.total_points for g in all_goals)
        current_streak = max((g.streak_days for g in all_goals if g.is_active), default=0)
        longest_streak = max((g.longest_streak for g in all_goals), default=0)

        # Get progress summary
        progress_summary = await self.progress_service.get_progress_summary(user_id, period_days)

        # Activity tracking
        today = date.today()
        week_start = today - timedelta(days=today.weekday())
        month_start = today.replace(day=1)

        # Get daily progress for activity calculation
        daily_progress = await self.progress_service.get_daily_progress(
            user_id, days=period_days
        )

        active_days_week = sum(
            1 for d in daily_progress
            if d.date >= week_start and d.total_sessions > 0
        )
        active_days_month = sum(
            1 for d in daily_progress
            if d.date >= month_start and d.total_sessions > 0
        )

        # Top categories
        category_counts: Dict[str, int] = {}
        for goal in all_goals:
            cat = goal.category.value
            category_counts[cat] = category_counts.get(cat, 0) + 1

        # Last activity
        last_activity = None
        for goal in all_goals:
            if goal.last_activity_date:
                if not last_activity or goal.last_activity_date > last_activity:
                    last_activity = goal.last_activity_date

        # Completion rate
        completion_rate = 0
        if goal_counts["total"] > 0:
            completion_rate = goal_counts["completed"] / goal_counts["total"]

        analytics = UserAnalytics(
            user_id=user_id,
            total_goals=goal_counts["total"],
            active_goals=goal_counts["active"],
            completed_goals=goal_counts["completed"],
            completion_rate=completion_rate,
            total_progress_points=total_points,
            total_time_minutes=progress_summary["total_duration_minutes"],
            total_sessions=progress_summary["session_count"],
            current_streak=current_streak,
            longest_streak=longest_streak,
            active_days_this_week=active_days_week,
            active_days_this_month=active_days_month,
            top_categories=category_counts,
            last_activity_date=last_activity,
            period_start=period_start,
            period_end=datetime.utcnow(),
        )

        # Cache result
        if self.redis:
            import json
            await self.redis.setex(
                cache_key,
                settings.redis_cache_ttl,
                json.dumps(analytics.model_dump(), default=str),
            )

        return analytics

    async def get_streak_info(self, user_id: str) -> StreakInfo:
        """Get streak information for a user.

        Args:
            user_id: User identifier

        Returns:
            StreakInfo
        """
        # Get active goals
        active_goals = await self.goal_service.get_active_goals(user_id)

        if not active_goals:
            return StreakInfo(user_id=user_id)

        # Find best streak
        current_streak = 0
        longest_streak = 0
        last_activity = None
        streak_start = None

        for goal in active_goals:
            if goal.streak_days > current_streak:
                current_streak = goal.streak_days
                streak_start = None
                if goal.last_activity_date:
                    streak_start = goal.last_activity_date - timedelta(days=current_streak - 1)

            if goal.longest_streak > longest_streak:
                longest_streak = goal.longest_streak

            if goal.last_activity_date:
                if not last_activity or goal.last_activity_date > last_activity:
                    last_activity = goal.last_activity_date

        # Calculate risk
        today = date.today()
        is_at_risk = True
        hours_until_break = None

        if last_activity:
            if last_activity == today:
                is_at_risk = False
            else:
                # Calculate hours until streak breaks
                grace_deadline = datetime.combine(
                    last_activity + timedelta(days=1),
                    datetime.min.time()
                ) + timedelta(hours=settings.streak_grace_period_hours)

                if datetime.utcnow() < grace_deadline:
                    hours_until_break = int(
                        (grace_deadline - datetime.utcnow()).total_seconds() / 3600
                    )
                    is_at_risk = hours_until_break < 12  # Warning if less than 12 hours

        return StreakInfo(
            user_id=user_id,
            current_streak=current_streak,
            longest_streak=longest_streak,
            last_activity_date=last_activity,
            streak_start_date=streak_start,
            is_at_risk=is_at_risk,
            hours_until_break=hours_until_break,
        )

    async def get_leaderboard(
        self,
        metric: str = "streak",
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get leaderboard by metric.

        Args:
            metric: Metric to rank by (streak, progress, goals_completed)
            limit: Number of entries

        Returns:
            List of leaderboard entries
        """
        goals_collection = self.db["goals"]

        if metric == "streak":
            pipeline = [
                {"$match": {"status": GoalStatus.ACTIVE.value}},
                {"$group": {
                    "_id": "$user_id",
                    "best_streak": {"$max": "$streak_days"},
                    "longest_streak": {"$max": "$longest_streak"},
                }},
                {"$sort": {"best_streak": -1}},
                {"$limit": limit},
            ]
        elif metric == "goals_completed":
            pipeline = [
                {"$match": {"status": GoalStatus.COMPLETED.value}},
                {"$group": {
                    "_id": "$user_id",
                    "completed_count": {"$sum": 1},
                }},
                {"$sort": {"completed_count": -1}},
                {"$limit": limit},
            ]
        else:  # progress
            pipeline = [
                {"$group": {
                    "_id": "$user_id",
                    "total_progress": {"$sum": "$current_value"},
                    "total_points": {"$sum": "$total_points"},
                }},
                {"$sort": {"total_progress": -1}},
                {"$limit": limit},
            ]

        results = []
        rank = 1
        async for doc in goals_collection.aggregate(pipeline):
            entry = {
                "rank": rank,
                "user_id": doc["_id"],
                **{k: v for k, v in doc.items() if k != "_id"},
            }
            results.append(entry)
            rank += 1

        return results

    async def get_activity_heatmap(
        self,
        user_id: str,
        year: Optional[int] = None,
    ) -> Dict[str, int]:
        """Get activity heatmap data (like GitHub contribution graph).

        Args:
            user_id: User identifier
            year: Year to get data for (default: current)

        Returns:
            Dict mapping date strings to activity counts
        """
        year = year or date.today().year
        start_date = date(year, 1, 1)
        end_date = date(year, 12, 31)

        # Get daily progress
        daily_progress = await self.progress_service.get_daily_progress(
            user_id, days=(end_date - start_date).days + 1
        )

        heatmap = {}
        for dp in daily_progress:
            if start_date <= dp.date <= end_date:
                # Activity level: 0-4 based on sessions
                if dp.total_sessions == 0:
                    level = 0
                elif dp.total_sessions == 1:
                    level = 1
                elif dp.total_sessions <= 3:
                    level = 2
                elif dp.total_sessions <= 5:
                    level = 3
                else:
                    level = 4

                heatmap[dp.date.isoformat()] = level

        return heatmap

    async def get_progress_chart_data(
        self,
        goal_id: str,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Get data for progress chart.

        Args:
            goal_id: Goal identifier
            days: Number of days

        Returns:
            Chart data dictionary
        """
        goal = await self.goal_service.get_goal(goal_id)
        if not goal:
            return {}

        daily_progress = await self.progress_service.get_daily_progress(
            goal.user_id, days=days, goal_id=goal_id
        )

        # Build cumulative progress
        dates = []
        values = []
        cumulative = 0

        # Sort by date
        daily_progress.sort(key=lambda x: x.date)

        for dp in daily_progress:
            cumulative += dp.total_progress_value
            dates.append(dp.date.isoformat())
            values.append(cumulative)

        # Calculate trend line
        target_per_day = goal.target_value / days if days > 0 else 0
        trend_values = [target_per_day * (i + 1) for i in range(len(dates))]

        return {
            "dates": dates,
            "actual": values,
            "trend": trend_values,
            "target": goal.target_value,
            "current": goal.current_value,
        }

    def _expected_progress(
        self,
        target_date: datetime,
        start_date: Optional[datetime],
    ) -> float:
        """Calculate expected progress percentage at current time.

        Args:
            target_date: Target completion date
            start_date: Start date

        Returns:
            Expected progress percentage
        """
        if not start_date:
            return 0

        total_duration = (target_date - start_date).days
        elapsed = (datetime.utcnow() - start_date).days

        if total_duration <= 0:
            return 100

        return min(100, (elapsed / total_duration) * 100)
