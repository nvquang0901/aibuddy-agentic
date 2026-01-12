"""Feedback collection and storage service."""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
import redis.asyncio as redis

from learning_adaptation.models import (
    Feedback,
    FeedbackStats,
    FeedbackType,
    FeedbackSource,
    SubmitFeedbackRequest,
)
from learning_adaptation.config import settings

logger = logging.getLogger(__name__)


class FeedbackService:
    """Service for collecting and managing user feedback."""

    COLLECTION_NAME = "feedback"
    STATS_COLLECTION = "feedback_stats"

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        redis_client: Optional[redis.Redis] = None,
    ):
        """Initialize feedback service.

        Args:
            db: MongoDB database instance
            redis_client: Redis client for caching
        """
        self.db = db
        self.redis = redis_client
        self.collection = db[self.COLLECTION_NAME]
        self.stats_collection = db[self.STATS_COLLECTION]

    async def initialize(self):
        """Initialize indexes and collections."""
        # Create indexes
        await self.collection.create_index("session_id")
        await self.collection.create_index("user_id")
        await self.collection.create_index("conversation_id")
        await self.collection.create_index("message_id")
        await self.collection.create_index("created_at")
        await self.collection.create_index("feedback_type")
        await self.collection.create_index([
            ("user_id", 1),
            ("created_at", -1),
        ])
        logger.info("Feedback service initialized with indexes")

    async def submit_feedback(
        self,
        request: SubmitFeedbackRequest,
        original_query: Optional[str] = None,
        original_response: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Feedback:
        """Submit user feedback.

        Args:
            request: Feedback submission request
            original_query: The original user query (overrides request if provided)
            original_response: The original AI response (overrides request if provided)
            agent_id: ID of the agent that generated the response (overrides request if provided)

        Returns:
            The created Feedback object
        """
        feedback = Feedback(
            id=str(uuid.uuid4()),
            session_id=request.session_id,
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            message_id=request.message_id,
            feedback_type=request.feedback_type,
            source=FeedbackSource.USER,
            rating=request.rating,
            is_positive=request.is_positive,
            correction=request.correction,
            original_query=original_query or getattr(request, 'original_query', None),
            original_response=original_response or getattr(request, 'original_response', None),
            agent_id=agent_id or getattr(request, 'agent_id', None),
            metadata=request.metadata,
        )

        # Determine is_positive from feedback type if not set
        if feedback.is_positive is None:
            if feedback.feedback_type == FeedbackType.THUMBS_UP:
                feedback.is_positive = True
            elif feedback.feedback_type == FeedbackType.THUMBS_DOWN:
                feedback.is_positive = False
            elif feedback.rating is not None:
                feedback.is_positive = feedback.rating >= 3.5

        # Store in MongoDB
        await self.collection.insert_one(feedback.model_dump())
        logger.info(f"Stored feedback {feedback.id} for message {feedback.message_id}")

        # Invalidate stats cache
        if self.redis:
            await self._invalidate_stats_cache(feedback.user_id)

        return feedback

    async def get_feedback(self, feedback_id: str) -> Optional[Feedback]:
        """Get feedback by ID.

        Args:
            feedback_id: Feedback identifier

        Returns:
            Feedback object or None
        """
        doc = await self.collection.find_one({"id": feedback_id})
        if doc:
            return Feedback(**doc)
        return None

    async def get_feedback_for_message(self, message_id: str) -> List[Feedback]:
        """Get all feedback for a message.

        Args:
            message_id: Message identifier

        Returns:
            List of Feedback objects
        """
        cursor = self.collection.find({"message_id": message_id})
        feedbacks = []
        async for doc in cursor:
            feedbacks.append(Feedback(**doc))
        return feedbacks

    async def get_user_feedback(
        self,
        user_id: str,
        limit: int = 100,
        since: Optional[datetime] = None,
    ) -> List[Feedback]:
        """Get feedback from a specific user.

        Args:
            user_id: User identifier
            limit: Maximum number of results
            since: Filter feedback after this time

        Returns:
            List of Feedback objects
        """
        query: Dict[str, Any] = {"user_id": user_id}
        if since:
            query["created_at"] = {"$gte": since}

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)
        feedbacks = []
        async for doc in cursor:
            feedbacks.append(Feedback(**doc))
        return feedbacks

    async def get_recent_feedback(
        self,
        limit: int = 100,
        feedback_type: Optional[FeedbackType] = None,
        agent_id: Optional[str] = None,
    ) -> List[Feedback]:
        """Get recent feedback.

        Args:
            limit: Maximum number of results
            feedback_type: Filter by type
            agent_id: Filter by agent

        Returns:
            List of Feedback objects
        """
        query: Dict[str, Any] = {}
        if feedback_type:
            query["feedback_type"] = feedback_type.value
        if agent_id:
            query["agent_id"] = agent_id

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)
        feedbacks = []
        async for doc in cursor:
            feedbacks.append(Feedback(**doc))
        return feedbacks

    async def get_negative_feedback(
        self,
        limit: int = 100,
        since: Optional[datetime] = None,
    ) -> List[Feedback]:
        """Get negative feedback for learning.

        Args:
            limit: Maximum number of results
            since: Filter feedback after this time

        Returns:
            List of negative Feedback objects
        """
        query: Dict[str, Any] = {"is_positive": False}
        if since:
            query["created_at"] = {"$gte": since}

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)
        feedbacks = []
        async for doc in cursor:
            feedbacks.append(Feedback(**doc))
        return feedbacks

    async def get_corrections(
        self,
        limit: int = 100,
        since: Optional[datetime] = None,
    ) -> List[Feedback]:
        """Get feedback with corrections.

        Args:
            limit: Maximum number of results
            since: Filter feedback after this time

        Returns:
            List of Feedback objects with corrections
        """
        query: Dict[str, Any] = {
            "feedback_type": FeedbackType.CORRECTION.value,
            "correction": {"$ne": None},
        }
        if since:
            query["created_at"] = {"$gte": since}

        cursor = self.collection.find(query).sort("created_at", -1).limit(limit)
        feedbacks = []
        async for doc in cursor:
            feedbacks.append(Feedback(**doc))
        return feedbacks

    async def compute_stats(
        self,
        user_id: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> FeedbackStats:
        """Compute feedback statistics.

        Args:
            user_id: Filter by user (None for global)
            since: Filter feedback after this time

        Returns:
            FeedbackStats object
        """
        # Check cache first
        cache_key = f"feedback_stats:{user_id or 'global'}"
        if self.redis:
            cached = await self.redis.get(cache_key)
            if cached:
                import json
                return FeedbackStats(**json.loads(cached))

        # Build aggregation pipeline
        match_stage: Dict[str, Any] = {}
        if user_id:
            match_stage["user_id"] = user_id
        if since:
            match_stage["created_at"] = {"$gte": since}

        pipeline = []
        if match_stage:
            pipeline.append({"$match": match_stage})

        pipeline.append({
            "$group": {
                "_id": None,
                "total": {"$sum": 1},
                "positive_count": {
                    "$sum": {"$cond": [{"$eq": ["$is_positive", True]}, 1, 0]}
                },
                "negative_count": {
                    "$sum": {"$cond": [{"$eq": ["$is_positive", False]}, 1, 0]}
                },
                "correction_count": {
                    "$sum": {"$cond": [{"$ne": ["$correction", None]}, 1, 0]}
                },
                "avg_rating": {"$avg": "$rating"},
            }
        })

        result = await self.collection.aggregate(pipeline).to_list(1)

        if result:
            data = result[0]
            stats = FeedbackStats(
                total_feedback=data["total"],
                positive_count=data["positive_count"],
                negative_count=data["negative_count"],
                correction_count=data["correction_count"],
                average_rating=data["avg_rating"],
            )
        else:
            stats = FeedbackStats()

        # Get agent stats
        agent_pipeline = []
        if match_stage:
            agent_pipeline.append({"$match": match_stage})

        agent_pipeline.append({
            "$group": {
                "_id": "$agent_id",
                "count": {"$sum": 1},
                "positive": {
                    "$sum": {"$cond": [{"$eq": ["$is_positive", True]}, 1, 0]}
                },
                "avg_rating": {"$avg": "$rating"},
            }
        })

        agent_results = await self.collection.aggregate(agent_pipeline).to_list(100)
        for agent_data in agent_results:
            if agent_data["_id"]:
                stats.agent_stats[agent_data["_id"]] = {
                    "count": agent_data["count"],
                    "positive": agent_data["positive"],
                    "avg_rating": agent_data["avg_rating"],
                }

        # Cache the stats
        if self.redis:
            import json
            await self.redis.setex(
                cache_key,
                settings.redis_cache_ttl,
                json.dumps(stats.model_dump(), default=str),
            )

        return stats

    async def _invalidate_stats_cache(self, user_id: Optional[str] = None):
        """Invalidate stats cache."""
        if self.redis:
            keys_to_delete = ["feedback_stats:global"]
            if user_id:
                keys_to_delete.append(f"feedback_stats:{user_id}")
            for key in keys_to_delete:
                await self.redis.delete(key)

    async def record_implicit_feedback(
        self,
        session_id: str,
        conversation_id: str,
        message_id: str,
        signal_type: str,
        signal_value: Any,
        user_id: Optional[str] = None,
    ) -> Feedback:
        """Record implicit feedback from user behavior.

        Args:
            session_id: Session identifier
            conversation_id: Conversation identifier
            message_id: Message identifier
            signal_type: Type of implicit signal (e.g., "dwell_time", "follow_up")
            signal_value: Value of the signal
            user_id: User identifier

        Returns:
            Created Feedback object
        """
        # Interpret signal as positive/negative
        is_positive = None
        if signal_type == "dwell_time":
            # Long dwell time might indicate engagement
            is_positive = signal_value > 5000  # 5 seconds
        elif signal_type == "follow_up":
            # Follow-up questions might indicate satisfaction
            is_positive = True
        elif signal_type == "retry":
            # Retry indicates dissatisfaction
            is_positive = False
        elif signal_type == "copy":
            # Copying response indicates usefulness
            is_positive = True

        feedback = Feedback(
            id=str(uuid.uuid4()),
            session_id=session_id,
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            feedback_type=FeedbackType.IMPLICIT,
            source=FeedbackSource.AUTOMATED,
            is_positive=is_positive,
            metadata={
                "signal_type": signal_type,
                "signal_value": signal_value,
            },
        )

        await self.collection.insert_one(feedback.model_dump())
        logger.debug(f"Recorded implicit feedback {feedback.id}")

        return feedback
