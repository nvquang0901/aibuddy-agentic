"""Human feedback collection and management."""

import asyncio
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

from human_loop.models import (
    HumanFeedback,
    FeedbackType,
)

logger = structlog.get_logger(__name__)


class FeedbackConfig(BaseModel):
    """Feedback collection configuration."""

    enable_ratings: bool = Field(default=True)
    enable_thumbs: bool = Field(default=True)
    enable_corrections: bool = Field(default=True)
    enable_comments: bool = Field(default=True)

    min_rating: float = Field(default=0.0)
    max_rating: float = Field(default=5.0)

    require_feedback_for_low_rating: bool = Field(default=True)
    low_rating_threshold: float = Field(default=2.0)

    categories: List[str] = Field(
        default_factory=lambda: [
            "accuracy",
            "helpfulness",
            "clarity",
            "completeness",
            "relevance",
        ]
    )


class FeedbackMetrics(BaseModel):
    """Metrics for feedback collection."""

    total_feedback: int = 0
    ratings_count: int = 0
    thumbs_up_count: int = 0
    thumbs_down_count: int = 0
    corrections_count: int = 0
    comments_count: int = 0

    avg_rating: float = 0.0
    thumbs_ratio: float = 0.0  # Positive ratio

    # By category
    category_counts: Dict[str, int] = Field(default_factory=dict)
    category_avg_ratings: Dict[str, float] = Field(default_factory=dict)


class FeedbackAggregation(BaseModel):
    """Aggregated feedback for a target."""

    target_type: str
    target_id: str
    feedback_count: int = 0
    avg_rating: Optional[float] = None
    thumbs_up: int = 0
    thumbs_down: int = 0
    corrections: List[str] = Field(default_factory=list)
    common_categories: List[str] = Field(default_factory=list)
    sentiment: str = "neutral"  # positive, negative, neutral, mixed


class FeedbackCollector:
    """Collects and manages human feedback."""

    def __init__(
        self,
        name: str = "default",
        config: Optional[FeedbackConfig] = None,
    ):
        """Initialize feedback collector.

        Args:
            name: Collector name
            config: Configuration
        """
        self.name = name
        self.config = config or FeedbackConfig()
        self._feedback: Dict[str, HumanFeedback] = {}
        self._by_target: Dict[str, List[str]] = defaultdict(list)
        self._by_user: Dict[str, List[str]] = defaultdict(list)
        self._metrics = FeedbackMetrics()
        self._listeners: Dict[str, List[Callable]] = defaultdict(list)

        # Running totals for averages
        self._total_rating: float = 0.0
        self._category_totals: Dict[str, float] = defaultdict(float)
        self._category_counts: Dict[str, int] = defaultdict(int)

    @property
    def metrics(self) -> FeedbackMetrics:
        """Get metrics."""
        return self._metrics

    def on(self, event: str, callback: Callable):
        """Register event listener."""
        self._listeners[event].append(callback)

    async def _emit(self, event: str, data: Any = None):
        """Emit event."""
        for callback in self._listeners.get(event, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(data)
                else:
                    callback(data)
            except Exception as e:
                logger.warning(f"Event listener error: {e}")

    async def submit_rating(
        self,
        user_id: str,
        target_type: str,
        target_id: str,
        rating: float,
        comment: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> HumanFeedback:
        """Submit a rating.

        Args:
            user_id: User submitting
            target_type: Type of target
            target_id: Target ID
            rating: Rating value
            comment: Optional comment
            context: Additional context

        Returns:
            Created feedback
        """
        rating = max(self.config.min_rating, min(rating, self.config.max_rating))

        if self.config.require_feedback_for_low_rating:
            if rating <= self.config.low_rating_threshold and not comment:
                raise ValueError("Comment required for low ratings")

        feedback = HumanFeedback(
            user_id=user_id,
            feedback_type=FeedbackType.RATING,
            target_type=target_type,
            target_id=target_id,
            rating=rating,
            comment=comment,
            context=context or {},
        )

        return await self._store_feedback(feedback)

    async def submit_thumbs(
        self,
        user_id: str,
        target_type: str,
        target_id: str,
        thumbs_up: bool,
        comment: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> HumanFeedback:
        """Submit thumbs up/down feedback.

        Args:
            user_id: User submitting
            target_type: Type of target
            target_id: Target ID
            thumbs_up: True for thumbs up
            comment: Optional comment
            context: Additional context

        Returns:
            Created feedback
        """
        feedback = HumanFeedback(
            user_id=user_id,
            feedback_type=FeedbackType.THUMBS,
            target_type=target_type,
            target_id=target_id,
            thumbs_up=thumbs_up,
            comment=comment,
            context=context or {},
        )

        return await self._store_feedback(feedback)

    async def submit_correction(
        self,
        user_id: str,
        target_type: str,
        target_id: str,
        correction: str,
        comment: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> HumanFeedback:
        """Submit a correction.

        Args:
            user_id: User submitting
            target_type: Type of target
            target_id: Target ID
            correction: Corrected content
            comment: Optional comment
            context: Additional context

        Returns:
            Created feedback
        """
        feedback = HumanFeedback(
            user_id=user_id,
            feedback_type=FeedbackType.CORRECTION,
            target_type=target_type,
            target_id=target_id,
            correction=correction,
            comment=comment,
            context=context or {},
        )

        return await self._store_feedback(feedback)

    async def submit_detailed_feedback(
        self,
        user_id: str,
        target_type: str,
        target_id: str,
        accuracy_rating: Optional[float] = None,
        helpfulness_rating: Optional[float] = None,
        clarity_rating: Optional[float] = None,
        categories: Optional[List[str]] = None,
        improvement_suggestions: Optional[str] = None,
        comment: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> HumanFeedback:
        """Submit detailed feedback.

        Args:
            user_id: User submitting
            target_type: Type of target
            target_id: Target ID
            accuracy_rating: Accuracy rating
            helpfulness_rating: Helpfulness rating
            clarity_rating: Clarity rating
            categories: Feedback categories
            improvement_suggestions: Suggestions
            comment: General comment
            context: Additional context

        Returns:
            Created feedback
        """
        # Calculate overall rating
        ratings = [r for r in [accuracy_rating, helpfulness_rating, clarity_rating] if r is not None]
        overall_rating = sum(ratings) / len(ratings) if ratings else None

        feedback = HumanFeedback(
            user_id=user_id,
            feedback_type=FeedbackType.DETAILED,
            target_type=target_type,
            target_id=target_id,
            rating=overall_rating,
            accuracy_rating=accuracy_rating,
            helpfulness_rating=helpfulness_rating,
            clarity_rating=clarity_rating,
            categories=categories or [],
            improvement_suggestions=improvement_suggestions,
            comment=comment,
            context=context or {},
        )

        return await self._store_feedback(feedback)

    async def _store_feedback(self, feedback: HumanFeedback) -> HumanFeedback:
        """Store feedback and update metrics.

        Args:
            feedback: Feedback to store

        Returns:
            Stored feedback
        """
        self._feedback[feedback.id] = feedback
        self._by_target[f"{feedback.target_type}:{feedback.target_id}"].append(feedback.id)
        self._by_user[feedback.user_id].append(feedback.id)

        # Update metrics
        self._metrics.total_feedback += 1

        if feedback.feedback_type == FeedbackType.RATING:
            self._metrics.ratings_count += 1
            if feedback.rating is not None:
                self._total_rating += feedback.rating
                self._metrics.avg_rating = self._total_rating / self._metrics.ratings_count

        elif feedback.feedback_type == FeedbackType.THUMBS:
            if feedback.thumbs_up:
                self._metrics.thumbs_up_count += 1
            else:
                self._metrics.thumbs_down_count += 1
            total_thumbs = self._metrics.thumbs_up_count + self._metrics.thumbs_down_count
            self._metrics.thumbs_ratio = self._metrics.thumbs_up_count / total_thumbs if total_thumbs > 0 else 0

        elif feedback.feedback_type == FeedbackType.CORRECTION:
            self._metrics.corrections_count += 1

        if feedback.comment:
            self._metrics.comments_count += 1

        # Update category metrics
        for category in feedback.categories:
            self._metrics.category_counts[category] = self._metrics.category_counts.get(category, 0) + 1

        logger.info(
            "Feedback stored",
            feedback_id=feedback.id,
            type=feedback.feedback_type.value,
            target=f"{feedback.target_type}:{feedback.target_id}",
        )

        await self._emit("feedback_received", feedback)
        return feedback

    async def get_feedback(self, feedback_id: str) -> Optional[HumanFeedback]:
        """Get feedback by ID."""
        return self._feedback.get(feedback_id)

    async def get_feedback_for_target(
        self,
        target_type: str,
        target_id: str,
        feedback_type: Optional[FeedbackType] = None,
        limit: int = 100,
    ) -> List[HumanFeedback]:
        """Get feedback for a target.

        Args:
            target_type: Target type
            target_id: Target ID
            feedback_type: Filter by type
            limit: Max results

        Returns:
            List of feedback
        """
        key = f"{target_type}:{target_id}"
        feedback_ids = self._by_target.get(key, [])

        feedback_list = [self._feedback[fid] for fid in feedback_ids if fid in self._feedback]

        if feedback_type:
            feedback_list = [f for f in feedback_list if f.feedback_type == feedback_type]

        return sorted(feedback_list, key=lambda f: f.created_at, reverse=True)[:limit]

    async def get_user_feedback(
        self,
        user_id: str,
        limit: int = 100,
    ) -> List[HumanFeedback]:
        """Get feedback from a user.

        Args:
            user_id: User ID
            limit: Max results

        Returns:
            List of feedback
        """
        feedback_ids = self._by_user.get(user_id, [])
        feedback_list = [self._feedback[fid] for fid in feedback_ids if fid in self._feedback]
        return sorted(feedback_list, key=lambda f: f.created_at, reverse=True)[:limit]

    async def aggregate_feedback(
        self,
        target_type: str,
        target_id: str,
    ) -> FeedbackAggregation:
        """Aggregate feedback for a target.

        Args:
            target_type: Target type
            target_id: Target ID

        Returns:
            Aggregated feedback
        """
        feedback_list = await self.get_feedback_for_target(target_type, target_id, limit=1000)

        if not feedback_list:
            return FeedbackAggregation(
                target_type=target_type,
                target_id=target_id,
            )

        # Aggregate
        ratings = [f.rating for f in feedback_list if f.rating is not None]
        thumbs_up = sum(1 for f in feedback_list if f.thumbs_up is True)
        thumbs_down = sum(1 for f in feedback_list if f.thumbs_up is False)
        corrections = [f.correction for f in feedback_list if f.correction]

        # Count categories
        category_counts: Dict[str, int] = defaultdict(int)
        for f in feedback_list:
            for cat in f.categories:
                category_counts[cat] += 1

        # Sort categories by frequency
        common_categories = sorted(category_counts.keys(), key=lambda c: category_counts[c], reverse=True)[:5]

        # Determine sentiment
        avg_rating = sum(ratings) / len(ratings) if ratings else None
        thumbs_ratio = thumbs_up / (thumbs_up + thumbs_down) if (thumbs_up + thumbs_down) > 0 else 0.5

        if avg_rating is not None:
            if avg_rating >= 4.0:
                sentiment = "positive"
            elif avg_rating <= 2.0:
                sentiment = "negative"
            else:
                sentiment = "neutral"
        elif thumbs_ratio >= 0.7:
            sentiment = "positive"
        elif thumbs_ratio <= 0.3:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        return FeedbackAggregation(
            target_type=target_type,
            target_id=target_id,
            feedback_count=len(feedback_list),
            avg_rating=avg_rating,
            thumbs_up=thumbs_up,
            thumbs_down=thumbs_down,
            corrections=corrections[:10],
            common_categories=common_categories,
            sentiment=sentiment,
        )

    async def get_low_rated_targets(
        self,
        target_type: str,
        threshold: float = 2.0,
        min_feedback: int = 3,
        limit: int = 100,
    ) -> List[FeedbackAggregation]:
        """Get targets with low ratings for review.

        Args:
            target_type: Target type to check
            threshold: Rating threshold
            min_feedback: Minimum feedback count
            limit: Max results

        Returns:
            List of low-rated target aggregations
        """
        results = []

        # Get all targets of type
        target_keys = [k for k in self._by_target.keys() if k.startswith(f"{target_type}:")]

        for key in target_keys:
            _, target_id = key.split(":", 1)
            agg = await self.aggregate_feedback(target_type, target_id)

            if agg.feedback_count >= min_feedback and agg.avg_rating is not None:
                if agg.avg_rating <= threshold:
                    results.append(agg)

        # Sort by rating (lowest first)
        results.sort(key=lambda a: a.avg_rating or 0)
        return results[:limit]

    def get_status(self) -> Dict[str, Any]:
        """Get collector status."""
        return {
            "name": self.name,
            "total_feedback": len(self._feedback),
            "unique_targets": len(self._by_target),
            "unique_users": len(self._by_user),
            "metrics": self._metrics.model_dump(),
        }


# Global collector registry
_collectors: Dict[str, FeedbackCollector] = {}


def get_feedback_collector(
    name: str = "default",
    config: Optional[FeedbackConfig] = None,
) -> FeedbackCollector:
    """Get or create a feedback collector.

    Args:
        name: Collector name
        config: Configuration

    Returns:
        FeedbackCollector instance
    """
    if name not in _collectors:
        _collectors[name] = FeedbackCollector(name, config)
    return _collectors[name]
