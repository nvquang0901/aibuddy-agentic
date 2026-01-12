"""Notification service for goal tracking."""

import asyncio
import logging
import uuid
import json
from datetime import datetime, date, timedelta, time
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
from aiokafka import AIOKafkaProducer
from croniter import croniter

from goal_tracking.models import (
    Notification,
    NotificationType,
    NotificationEvent,
    Goal,
    GoalStatus,
    ReminderFrequency,
)
from goal_tracking.goals import GoalService
from goal_tracking.analytics import AnalyticsService
from goal_tracking.config import settings

logger = logging.getLogger(__name__)


class NotificationService:
    """Service for managing notifications and reminders."""

    COLLECTION_NAME = "notifications"

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        goal_service: GoalService,
        analytics_service: AnalyticsService,
        kafka_producer: Optional[AIOKafkaProducer] = None,
    ):
        """Initialize notification service.

        Args:
            db: MongoDB database instance
            goal_service: Goal service
            analytics_service: Analytics service
            kafka_producer: Kafka producer for sending notifications
        """
        self.db = db
        self.goal_service = goal_service
        self.analytics_service = analytics_service
        self.kafka_producer = kafka_producer
        self.collection = db[self.COLLECTION_NAME]
        self._scheduler_task: Optional[asyncio.Task] = None
        self._running = False

    async def initialize(self):
        """Initialize indexes."""
        await self.collection.create_index("user_id")
        await self.collection.create_index("goal_id")
        await self.collection.create_index("sent")
        await self.collection.create_index("scheduled_for")
        await self.collection.create_index([("user_id", 1), ("sent", 1)])
        logger.info("Notification service initialized with indexes")

    async def start_scheduler(self):
        """Start the notification scheduler."""
        self._running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        logger.info("Notification scheduler started")

    async def stop_scheduler(self):
        """Stop the notification scheduler."""
        self._running = False
        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        logger.info("Notification scheduler stopped")

    async def _scheduler_loop(self):
        """Main scheduler loop."""
        while self._running:
            try:
                await self._process_scheduled_notifications()
                await self._generate_reminders()
                await self._check_streaks()
                await self._check_deadlines()
            except Exception as e:
                logger.error(f"Scheduler error: {e}", exc_info=True)

            await asyncio.sleep(settings.reminder_check_interval)

    async def create_notification(
        self,
        user_id: str,
        notification_type: NotificationType,
        title: str,
        message: str,
        goal_id: Optional[str] = None,
        milestone_id: Optional[str] = None,
        scheduled_for: Optional[datetime] = None,
        action_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Notification:
        """Create a notification.

        Args:
            user_id: User identifier
            notification_type: Type of notification
            title: Notification title
            message: Notification message
            goal_id: Related goal ID
            milestone_id: Related milestone ID
            scheduled_for: When to send (None = immediate)
            action_url: URL for action button
            metadata: Additional metadata

        Returns:
            Created Notification
        """
        notification = Notification(
            id=str(uuid.uuid4()),
            user_id=user_id,
            notification_type=notification_type,
            title=title,
            message=message,
            goal_id=goal_id,
            milestone_id=milestone_id,
            scheduled_for=scheduled_for,
            action_url=action_url,
            metadata=metadata or {},
        )

        await self.collection.insert_one(notification.model_dump())
        logger.debug(f"Created notification {notification.id} for user {user_id}")

        # Send immediately if not scheduled
        if not scheduled_for or scheduled_for <= datetime.utcnow():
            await self._send_notification(notification)

        return notification

    async def _send_notification(self, notification: Notification):
        """Send a notification via Kafka.

        Args:
            notification: Notification to send
        """
        if not self.kafka_producer:
            logger.warning("Kafka producer not available, skipping notification send")
            return

        event = NotificationEvent(
            event_id=str(uuid.uuid4()),
            notification=notification,
        )

        try:
            await self.kafka_producer.send_and_wait(
                settings.kafka_topics_notifications,
                json.dumps(event.model_dump(), default=str).encode("utf-8"),
            )

            # Mark as sent
            await self.collection.update_one(
                {"id": notification.id},
                {"$set": {"sent": True, "sent_at": datetime.utcnow()}},
            )

            logger.debug(f"Sent notification {notification.id}")

        except Exception as e:
            logger.error(f"Failed to send notification: {e}")

    async def _process_scheduled_notifications(self):
        """Process scheduled notifications that are due."""
        now = datetime.utcnow()

        cursor = self.collection.find({
            "sent": False,
            "scheduled_for": {"$lte": now},
        }).limit(settings.notification_batch_size)

        async for doc in cursor:
            notification = Notification(**doc)
            await self._send_notification(notification)

    async def _generate_reminders(self):
        """Generate reminder notifications for goals."""
        # Get all goals with reminders enabled
        goals_collection = self.db["goals"]

        cursor = goals_collection.find({
            "status": GoalStatus.ACTIVE.value,
            "reminder_enabled": True,
        })

        now = datetime.utcnow()
        today = date.today()

        async for doc in cursor:
            goal = Goal(**doc)

            # Check if reminder should be sent
            should_remind = await self._should_send_reminder(goal, now, today)

            if should_remind:
                # Check if we already sent a reminder today
                existing = await self.collection.find_one({
                    "user_id": goal.user_id,
                    "goal_id": goal.id,
                    "notification_type": NotificationType.REMINDER.value,
                    "created_at": {"$gte": datetime.combine(today, time.min)},
                })

                if not existing:
                    await self.create_notification(
                        user_id=goal.user_id,
                        notification_type=NotificationType.REMINDER,
                        title=f"Time to work on: {goal.title}",
                        message=self._get_reminder_message(goal),
                        goal_id=goal.id,
                        action_url=f"/goals/{goal.id}",
                    )

    async def _should_send_reminder(
        self,
        goal: Goal,
        now: datetime,
        today: date,
    ) -> bool:
        """Check if reminder should be sent.

        Args:
            goal: Goal to check
            now: Current datetime
            today: Current date

        Returns:
            True if reminder should be sent
        """
        if not goal.reminder_enabled:
            return False

        # Check frequency
        if goal.reminder_frequency == ReminderFrequency.DAILY:
            # Check time
            if goal.reminder_time:
                reminder_time = datetime.strptime(goal.reminder_time, "%H:%M").time()
                if now.hour != reminder_time.hour:
                    return False
            return True

        elif goal.reminder_frequency == ReminderFrequency.WEEKLY:
            # Check day of week
            if goal.reminder_days and today.weekday() not in goal.reminder_days:
                return False
            return True

        return False

    def _get_reminder_message(self, goal: Goal) -> str:
        """Generate reminder message.

        Args:
            goal: Goal for reminder

        Returns:
            Reminder message
        """
        progress = goal.progress_percentage
        streak = goal.streak_days

        messages = []

        if progress < 25:
            messages.append("You're just getting started!")
        elif progress < 50:
            messages.append("You're making good progress!")
        elif progress < 75:
            messages.append("You're more than halfway there!")
        else:
            messages.append("You're almost done! Keep going!")

        if streak > 0:
            messages.append(f"Current streak: {streak} days")

        if goal.days_remaining is not None:
            if goal.days_remaining <= 7:
                messages.append(f"Only {goal.days_remaining} days left!")
            elif goal.days_remaining <= 30:
                messages.append(f"{goal.days_remaining} days remaining")

        return " ".join(messages)

    async def _check_streaks(self):
        """Check for streak warnings."""
        # Get users with active goals at risk
        goals_collection = self.db["goals"]
        today = date.today()
        yesterday = today - timedelta(days=1)

        # Find goals where last activity was yesterday (streak at risk)
        cursor = goals_collection.find({
            "status": GoalStatus.ACTIVE.value,
            "streak_days": {"$gt": 0},
            "last_activity_date": yesterday.isoformat(),
        })

        async for doc in cursor:
            goal = Goal(**doc)

            # Check if warning already sent today
            existing = await self.collection.find_one({
                "user_id": goal.user_id,
                "goal_id": goal.id,
                "notification_type": NotificationType.STREAK_WARNING.value,
                "created_at": {"$gte": datetime.combine(today, time.min)},
            })

            if not existing:
                await self.create_notification(
                    user_id=goal.user_id,
                    notification_type=NotificationType.STREAK_WARNING,
                    title=f"Your {goal.streak_days}-day streak is at risk!",
                    message=f"Don't break your streak on '{goal.title}'! Log some progress today to keep it going.",
                    goal_id=goal.id,
                    action_url=f"/goals/{goal.id}",
                )

    async def _check_deadlines(self):
        """Check for approaching deadlines."""
        # Get goals with deadlines in the next 7 days
        deadline_threshold = datetime.utcnow() + timedelta(days=7)
        today = date.today()

        goals = await self.goal_service.get_expiring_goals(days_ahead=7)

        for goal in goals:
            days_left = goal.days_remaining or 0

            # Notify at 7 days, 3 days, and 1 day
            notify_days = [7, 3, 1]

            if days_left in notify_days:
                # Check if already notified today
                existing = await self.collection.find_one({
                    "user_id": goal.user_id,
                    "goal_id": goal.id,
                    "notification_type": NotificationType.DEADLINE_APPROACHING.value,
                    "created_at": {"$gte": datetime.combine(today, time.min)},
                })

                if not existing:
                    urgency = "Tomorrow" if days_left == 1 else f"In {days_left} days"
                    progress = goal.progress_percentage

                    await self.create_notification(
                        user_id=goal.user_id,
                        notification_type=NotificationType.DEADLINE_APPROACHING,
                        title=f"Deadline approaching: {goal.title}",
                        message=f"Your goal is due {urgency.lower()}. Current progress: {progress:.0f}%",
                        goal_id=goal.id,
                        action_url=f"/goals/{goal.id}",
                        metadata={"days_remaining": days_left},
                    )

    async def notify_milestone_achieved(
        self,
        user_id: str,
        goal_id: str,
        milestone_title: str,
        reward_points: int = 0,
    ):
        """Send notification for milestone achievement.

        Args:
            user_id: User identifier
            goal_id: Goal identifier
            milestone_title: Milestone title
            reward_points: Points earned
        """
        message = f"Great job completing '{milestone_title}'!"
        if reward_points > 0:
            message += f" You earned {reward_points} points!"

        await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.MILESTONE_ACHIEVED,
            title="Milestone Achieved!",
            message=message,
            goal_id=goal_id,
            metadata={"reward_points": reward_points},
        )

    async def notify_goal_completed(
        self,
        user_id: str,
        goal_id: str,
        goal_title: str,
        total_points: int = 0,
    ):
        """Send notification for goal completion.

        Args:
            user_id: User identifier
            goal_id: Goal identifier
            goal_title: Goal title
            total_points: Total points earned
        """
        message = f"Congratulations! You've completed '{goal_title}'!"
        if total_points > 0:
            message += f" Total points earned: {total_points}"

        await self.create_notification(
            user_id=user_id,
            notification_type=NotificationType.GOAL_COMPLETED,
            title="Goal Completed!",
            message=message,
            goal_id=goal_id,
            metadata={"total_points": total_points},
        )

    async def get_user_notifications(
        self,
        user_id: str,
        limit: int = 50,
        unread_only: bool = False,
    ) -> List[Notification]:
        """Get notifications for a user.

        Args:
            user_id: User identifier
            limit: Maximum notifications
            unread_only: Only return unread

        Returns:
            List of Notifications
        """
        query: Dict[str, Any] = {"user_id": user_id, "sent": True}
        if unread_only:
            query["read"] = False

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)

        notifications = []
        async for doc in cursor:
            notifications.append(Notification(**doc))

        return notifications

    async def mark_as_read(
        self,
        notification_id: str,
        user_id: str,
    ) -> bool:
        """Mark notification as read.

        Args:
            notification_id: Notification identifier
            user_id: User identifier (for verification)

        Returns:
            True if marked
        """
        result = await self.collection.update_one(
            {"id": notification_id, "user_id": user_id},
            {"$set": {"read": True, "read_at": datetime.utcnow()}},
        )
        return result.modified_count > 0

    async def mark_all_as_read(self, user_id: str) -> int:
        """Mark all notifications as read.

        Args:
            user_id: User identifier

        Returns:
            Number of notifications marked
        """
        result = await self.collection.update_many(
            {"user_id": user_id, "read": False},
            {"$set": {"read": True, "read_at": datetime.utcnow()}},
        )
        return result.modified_count

    async def get_unread_count(self, user_id: str) -> int:
        """Get count of unread notifications.

        Args:
            user_id: User identifier

        Returns:
            Unread count
        """
        return await self.collection.count_documents({
            "user_id": user_id,
            "sent": True,
            "read": False,
        })
