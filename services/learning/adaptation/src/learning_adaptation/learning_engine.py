"""Learning Engine - Pattern analysis and learning from feedback."""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from collections import defaultdict

from motor.motor_asyncio import AsyncIOMotorDatabase
import redis.asyncio as redis

from learning_adaptation.models import (
    Feedback,
    FeedbackType,
    LearningPattern,
    PatternType,
    PatternMatch,
    InteractionEvent,
)
from learning_adaptation.config import settings

logger = logging.getLogger(__name__)


class LearningEngine:
    """Engine for learning patterns from feedback and interactions."""

    PATTERNS_COLLECTION = "learning_patterns"
    INTERACTIONS_COLLECTION = "interactions"

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        redis_client: Optional[redis.Redis] = None,
        llm=None,
    ):
        """Initialize learning engine.

        Args:
            db: MongoDB database instance
            redis_client: Redis client for caching
            llm: LLM client for pattern analysis
        """
        self.db = db
        self.redis = redis_client
        self.llm = llm
        self.patterns_collection = db[self.PATTERNS_COLLECTION]
        self.interactions_collection = db[self.INTERACTIONS_COLLECTION]

    async def initialize(self):
        """Initialize indexes and collections."""
        # Pattern indexes
        await self.patterns_collection.create_index("pattern_type")
        await self.patterns_collection.create_index("user_id")
        await self.patterns_collection.create_index("agent_id")
        await self.patterns_collection.create_index("is_active")
        await self.patterns_collection.create_index([
            ("user_id", 1),
            ("pattern_type", 1),
            ("is_active", 1),
        ])

        # Interaction indexes
        await self.interactions_collection.create_index("session_id")
        await self.interactions_collection.create_index("user_id")
        await self.interactions_collection.create_index("timestamp")

        logger.info("Learning engine initialized with indexes")

    async def store_interaction(self, event: InteractionEvent):
        """Store an interaction for learning.

        Args:
            event: Interaction event to store
        """
        await self.interactions_collection.insert_one(event.model_dump())
        logger.debug(f"Stored interaction {event.event_id}")

    async def learn_from_feedback(
        self,
        feedbacks: List[Feedback],
        user_id: Optional[str] = None,
    ) -> List[LearningPattern]:
        """Learn patterns from a batch of feedback.

        Args:
            feedbacks: List of feedback to analyze
            user_id: User scope for patterns (None for global)

        Returns:
            List of new/updated patterns
        """
        if len(feedbacks) < settings.learning_min_samples:
            logger.debug(f"Not enough samples ({len(feedbacks)}) for learning")
            return []

        patterns = []

        # 1. Learn from corrections
        corrections = [f for f in feedbacks if f.correction]
        if corrections:
            correction_patterns = await self._learn_from_corrections(corrections, user_id)
            patterns.extend(correction_patterns)

        # 2. Learn from negative feedback
        negative = [f for f in feedbacks if f.is_positive is False]
        if negative:
            error_patterns = await self._learn_error_patterns(negative, user_id)
            patterns.extend(error_patterns)

        # 3. Learn from positive feedback
        positive = [f for f in feedbacks if f.is_positive is True]
        if positive:
            success_patterns = await self._learn_success_patterns(positive, user_id)
            patterns.extend(success_patterns)

        # 4. Learn interaction patterns
        interaction_patterns = await self._learn_interaction_patterns(feedbacks, user_id)
        patterns.extend(interaction_patterns)

        logger.info(f"Learned {len(patterns)} patterns from {len(feedbacks)} feedbacks")
        return patterns

    async def _learn_from_corrections(
        self,
        corrections: List[Feedback],
        user_id: Optional[str],
    ) -> List[LearningPattern]:
        """Learn from user corrections."""
        patterns = []

        # Group corrections by agent
        by_agent: Dict[str, List[Feedback]] = defaultdict(list)
        for f in corrections:
            by_agent[f.agent_id or "unknown"].append(f)

        for agent_id, agent_corrections in by_agent.items():
            if len(agent_corrections) >= 3:
                # Analyze common issues in corrections
                pattern_data = {
                    "corrections": [
                        {
                            "original": f.original_response,
                            "corrected": f.correction,
                            "query": f.original_query,
                        }
                        for f in agent_corrections[:10]
                    ],
                    "common_issues": await self._extract_common_issues(agent_corrections),
                }

                pattern = LearningPattern(
                    id=str(uuid.uuid4()),
                    pattern_type=PatternType.ERROR_PATTERN,
                    name=f"correction_pattern_{agent_id}",
                    description=f"Common corrections for agent {agent_id}",
                    pattern_data=pattern_data,
                    conditions={"agent_id": agent_id},
                    confidence=min(0.5 + len(agent_corrections) * 0.05, 0.95),
                    sample_count=len(agent_corrections),
                    user_id=user_id,
                    agent_id=agent_id,
                )

                await self._store_pattern(pattern)
                patterns.append(pattern)

        return patterns

    async def _learn_error_patterns(
        self,
        negative_feedback: List[Feedback],
        user_id: Optional[str],
    ) -> List[LearningPattern]:
        """Learn patterns from negative feedback."""
        patterns = []

        # Group by agent
        by_agent: Dict[str, List[Feedback]] = defaultdict(list)
        for f in negative_feedback:
            by_agent[f.agent_id or "unknown"].append(f)

        for agent_id, agent_feedback in by_agent.items():
            if len(agent_feedback) >= settings.learning_min_samples:
                # Analyze what went wrong
                error_queries = [f.original_query for f in agent_feedback if f.original_query]

                pattern_data = {
                    "error_queries": error_queries[:20],
                    "error_count": len(agent_feedback),
                    "time_range": {
                        "start": min(f.created_at for f in agent_feedback).isoformat(),
                        "end": max(f.created_at for f in agent_feedback).isoformat(),
                    },
                }

                pattern = LearningPattern(
                    id=str(uuid.uuid4()),
                    pattern_type=PatternType.ERROR_PATTERN,
                    name=f"error_pattern_{agent_id}",
                    description=f"Error patterns for agent {agent_id}",
                    pattern_data=pattern_data,
                    conditions={"agent_id": agent_id},
                    confidence=min(0.4 + len(agent_feedback) * 0.03, 0.9),
                    sample_count=len(agent_feedback),
                    success_rate=0.0,
                    user_id=user_id,
                    agent_id=agent_id,
                )

                await self._store_pattern(pattern)
                patterns.append(pattern)

        return patterns

    async def _learn_success_patterns(
        self,
        positive_feedback: List[Feedback],
        user_id: Optional[str],
    ) -> List[LearningPattern]:
        """Learn patterns from positive feedback."""
        patterns = []

        # Group by agent
        by_agent: Dict[str, List[Feedback]] = defaultdict(list)
        for f in positive_feedback:
            by_agent[f.agent_id or "unknown"].append(f)

        for agent_id, agent_feedback in by_agent.items():
            if len(agent_feedback) >= settings.learning_min_samples:
                # Analyze what worked well
                success_queries = [f.original_query for f in agent_feedback if f.original_query]
                avg_rating = sum(
                    f.rating for f in agent_feedback if f.rating
                ) / max(1, sum(1 for f in agent_feedback if f.rating))

                pattern_data = {
                    "success_queries": success_queries[:20],
                    "success_count": len(agent_feedback),
                    "avg_rating": avg_rating,
                }

                pattern = LearningPattern(
                    id=str(uuid.uuid4()),
                    pattern_type=PatternType.SUCCESS_PATTERN,
                    name=f"success_pattern_{agent_id}",
                    description=f"Success patterns for agent {agent_id}",
                    pattern_data=pattern_data,
                    conditions={"agent_id": agent_id},
                    confidence=min(0.5 + len(agent_feedback) * 0.04, 0.95),
                    sample_count=len(agent_feedback),
                    success_rate=1.0,
                    user_id=user_id,
                    agent_id=agent_id,
                )

                await self._store_pattern(pattern)
                patterns.append(pattern)

        return patterns

    async def _learn_interaction_patterns(
        self,
        feedbacks: List[Feedback],
        user_id: Optional[str],
    ) -> List[LearningPattern]:
        """Learn interaction patterns from feedback."""
        patterns = []

        if not user_id:
            return patterns  # Interaction patterns are user-specific

        # Analyze user preferences
        positive = [f for f in feedbacks if f.is_positive]
        negative = [f for f in feedbacks if f.is_positive is False]

        if len(positive) >= 5:
            # Extract preferred response style
            pattern_data = {
                "preferred_queries": [f.original_query for f in positive if f.original_query][:10],
                "preferred_responses": [f.original_response for f in positive if f.original_response][:10],
            }

            # Use LLM to analyze style if available
            if self.llm and pattern_data["preferred_responses"]:
                style_analysis = await self._analyze_response_style(
                    pattern_data["preferred_responses"]
                )
                pattern_data["style_analysis"] = style_analysis

            pattern = LearningPattern(
                id=str(uuid.uuid4()),
                pattern_type=PatternType.RESPONSE_STYLE,
                name=f"style_preference_{user_id}",
                description=f"Response style preferences for user {user_id}",
                pattern_data=pattern_data,
                conditions={"user_id": user_id},
                confidence=min(0.5 + len(positive) * 0.05, 0.9),
                sample_count=len(positive),
                success_rate=len(positive) / max(1, len(feedbacks)),
                user_id=user_id,
            )

            await self._store_pattern(pattern)
            patterns.append(pattern)

        return patterns

    async def _extract_common_issues(
        self,
        corrections: List[Feedback],
    ) -> List[str]:
        """Extract common issues from corrections using LLM."""
        if not self.llm:
            return []

        corrections_text = "\n".join([
            f"Original: {f.original_response}\nCorrected: {f.correction}"
            for f in corrections[:5]
            if f.original_response and f.correction
        ])

        if not corrections_text:
            return []

        prompt = f"""Analyze these corrections and identify common issues:

{corrections_text}

List the top 3 common issues as a JSON array of strings. Example: ["issue1", "issue2", "issue3"]"""

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            import json
            content = result.content.strip()
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content.strip())
        except Exception as e:
            logger.warning(f"Failed to extract common issues: {e}")
            return []

    async def _analyze_response_style(
        self,
        responses: List[str],
    ) -> Dict[str, Any]:
        """Analyze response style using LLM."""
        if not self.llm:
            return {}

        responses_text = "\n---\n".join(responses[:5])

        prompt = f"""Analyze the style of these responses that the user liked:

{responses_text}

Describe the style in JSON format:
{{
    "tone": "formal/casual/friendly/professional",
    "length": "concise/moderate/detailed",
    "structure": "bullet_points/paragraphs/mixed",
    "language_complexity": "simple/moderate/technical",
    "key_characteristics": ["characteristic1", "characteristic2"]
}}"""

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            import json
            content = result.content.strip()
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content.strip())
        except Exception as e:
            logger.warning(f"Failed to analyze response style: {e}")
            return {}

    async def _store_pattern(self, pattern: LearningPattern):
        """Store or update a pattern."""
        # Check for existing similar pattern
        existing = await self.patterns_collection.find_one({
            "name": pattern.name,
            "user_id": pattern.user_id,
            "agent_id": pattern.agent_id,
            "is_active": True,
        })

        if existing:
            # Update existing pattern
            await self.patterns_collection.update_one(
                {"_id": existing["_id"]},
                {
                    "$set": {
                        "pattern_data": pattern.pattern_data,
                        "confidence": pattern.confidence,
                        "sample_count": pattern.sample_count,
                        "success_rate": pattern.success_rate,
                        "updated_at": datetime.utcnow(),
                        "version": existing.get("version", 1) + 1,
                    }
                }
            )
            logger.debug(f"Updated pattern {pattern.name}")
        else:
            # Insert new pattern
            await self.patterns_collection.insert_one(pattern.model_dump())
            logger.debug(f"Created pattern {pattern.name}")

    async def get_patterns(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        pattern_type: Optional[PatternType] = None,
        active_only: bool = True,
    ) -> List[LearningPattern]:
        """Get learning patterns.

        Args:
            user_id: Filter by user
            agent_id: Filter by agent
            pattern_type: Filter by type
            active_only: Only return active patterns

        Returns:
            List of LearningPattern objects
        """
        query: Dict[str, Any] = {}

        if user_id:
            query["$or"] = [{"user_id": user_id}, {"user_id": None}]
        if agent_id:
            query["$or"] = query.get("$or", []) + [{"agent_id": agent_id}, {"agent_id": None}]
        if pattern_type:
            query["pattern_type"] = pattern_type.value
        if active_only:
            query["is_active"] = True

        cursor = self.patterns_collection.find(query).sort("confidence", -1)
        patterns = []
        async for doc in cursor:
            patterns.append(LearningPattern(**doc))
        return patterns

    async def match_patterns(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> List[PatternMatch]:
        """Match patterns to a query.

        Args:
            query: User query
            user_id: User identifier
            agent_id: Agent identifier
            context: Additional context

        Returns:
            List of matched patterns with scores
        """
        patterns = await self.get_patterns(user_id=user_id, agent_id=agent_id)
        matches = []

        for pattern in patterns:
            score = self._compute_match_score(pattern, query, context)
            if score >= settings.pattern_similarity_threshold:
                matches.append(PatternMatch(
                    pattern=pattern,
                    match_score=score,
                    matched_conditions=self._get_matched_conditions(pattern, context),
                ))

        # Sort by score
        matches.sort(key=lambda m: m.match_score, reverse=True)
        return matches

    def _compute_match_score(
        self,
        pattern: LearningPattern,
        query: str,
        context: Optional[Dict[str, Any]],
    ) -> float:
        """Compute match score between pattern and query."""
        score = pattern.confidence * 0.5  # Base score from confidence

        # Check conditions
        conditions = pattern.conditions
        context = context or {}

        if "user_id" in conditions:
            if context.get("user_id") == conditions["user_id"]:
                score += 0.2

        if "agent_id" in conditions:
            if context.get("agent_id") == conditions["agent_id"]:
                score += 0.2

        # Simple keyword matching with pattern data
        pattern_data = pattern.pattern_data
        query_lower = query.lower()

        if "success_queries" in pattern_data:
            for pq in pattern_data["success_queries"]:
                if pq and query_lower in pq.lower():
                    score += 0.1
                    break

        if "error_queries" in pattern_data:
            for eq in pattern_data["error_queries"]:
                if eq and query_lower in eq.lower():
                    score += 0.1
                    break

        return min(score, 1.0)

    def _get_matched_conditions(
        self,
        pattern: LearningPattern,
        context: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Get list of matched conditions."""
        matched = []
        context = context or {}

        for key, value in pattern.conditions.items():
            if context.get(key) == value:
                matched.append(key)

        return matched

    async def deactivate_pattern(self, pattern_id: str) -> bool:
        """Deactivate a pattern.

        Args:
            pattern_id: Pattern identifier

        Returns:
            True if deactivated
        """
        result = await self.patterns_collection.update_one(
            {"id": pattern_id},
            {"$set": {"is_active": False, "updated_at": datetime.utcnow()}}
        )
        return result.modified_count > 0

    async def get_learning_stats(self) -> Dict[str, Any]:
        """Get learning statistics."""
        total_patterns = await self.patterns_collection.count_documents({})
        active_patterns = await self.patterns_collection.count_documents({"is_active": True})
        total_interactions = await self.interactions_collection.count_documents({})

        # Patterns by type
        pipeline = [
            {"$match": {"is_active": True}},
            {"$group": {"_id": "$pattern_type", "count": {"$sum": 1}}},
        ]
        by_type = {}
        async for doc in self.patterns_collection.aggregate(pipeline):
            by_type[doc["_id"]] = doc["count"]

        return {
            "total_patterns": total_patterns,
            "active_patterns": active_patterns,
            "total_interactions": total_interactions,
            "patterns_by_type": by_type,
        }
