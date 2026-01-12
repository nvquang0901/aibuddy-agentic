"""Adaptation Manager - Apply learned patterns to improve responses."""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
import redis.asyncio as redis

from learning_adaptation.models import (
    Adaptation,
    AdaptationType,
    AdaptationResult,
    LearningPattern,
    PatternType,
    PatternMatch,
)
from learning_adaptation.learning_engine import LearningEngine
from learning_adaptation.config import settings

logger = logging.getLogger(__name__)


class AdaptationManager:
    """Manages and applies adaptations based on learned patterns."""

    ADAPTATIONS_COLLECTION = "adaptations"

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        learning_engine: LearningEngine,
        redis_client: Optional[redis.Redis] = None,
    ):
        """Initialize adaptation manager.

        Args:
            db: MongoDB database instance
            learning_engine: Learning engine for pattern matching
            redis_client: Redis client for caching
        """
        self.db = db
        self.learning_engine = learning_engine
        self.redis = redis_client
        self.collection = db[self.ADAPTATIONS_COLLECTION]

    async def initialize(self):
        """Initialize indexes and collections."""
        await self.collection.create_index("adaptation_type")
        await self.collection.create_index("user_id")
        await self.collection.create_index("agent_id")
        await self.collection.create_index("is_active")
        await self.collection.create_index("priority")
        await self.collection.create_index([
            ("user_id", 1),
            ("is_active", 1),
            ("priority", -1),
        ])
        logger.info("Adaptation manager initialized with indexes")

    async def create_adaptation_from_pattern(
        self,
        pattern: LearningPattern,
    ) -> Optional[Adaptation]:
        """Create an adaptation from a learning pattern.

        Args:
            pattern: Learning pattern to convert

        Returns:
            Created Adaptation or None
        """
        adaptation = None

        if pattern.pattern_type == PatternType.ERROR_PATTERN:
            adaptation = await self._create_error_adaptation(pattern)
        elif pattern.pattern_type == PatternType.SUCCESS_PATTERN:
            adaptation = await self._create_success_adaptation(pattern)
        elif pattern.pattern_type == PatternType.RESPONSE_STYLE:
            adaptation = await self._create_style_adaptation(pattern)
        elif pattern.pattern_type == PatternType.TOPIC_PREFERENCE:
            adaptation = await self._create_topic_adaptation(pattern)

        if adaptation:
            await self._store_adaptation(adaptation)
            logger.info(f"Created adaptation {adaptation.name} from pattern {pattern.name}")

        return adaptation

    async def _create_error_adaptation(
        self,
        pattern: LearningPattern,
    ) -> Adaptation:
        """Create adaptation to avoid errors."""
        pattern_data = pattern.pattern_data
        common_issues = pattern_data.get("common_issues", [])

        # Build system instruction to avoid errors
        system_instruction = "When responding, please be careful to avoid these common issues:\n"
        for issue in common_issues[:5]:
            system_instruction += f"- {issue}\n"

        if not common_issues:
            system_instruction = (
                "Previous responses have received negative feedback. "
                "Please ensure your response is accurate, complete, and helpful."
            )

        return Adaptation(
            id=str(uuid.uuid4()),
            adaptation_type=AdaptationType.PROMPT_MODIFICATION,
            name=f"error_avoidance_{pattern.agent_id or 'global'}",
            description=f"Avoid common errors identified from feedback",
            system_instruction=system_instruction,
            trigger_conditions=pattern.conditions,
            source_pattern_id=pattern.id,
            priority=10,  # High priority for error avoidance
            user_id=pattern.user_id,
            agent_id=pattern.agent_id,
        )

    async def _create_success_adaptation(
        self,
        pattern: LearningPattern,
    ) -> Adaptation:
        """Create adaptation to replicate success."""
        pattern_data = pattern.pattern_data
        avg_rating = pattern_data.get("avg_rating", 0)

        context_additions = {
            "success_rate": pattern.success_rate,
            "avg_rating": avg_rating,
            "successful_approach": True,
        }

        return Adaptation(
            id=str(uuid.uuid4()),
            adaptation_type=AdaptationType.CONTEXT_ENRICHMENT,
            name=f"success_replication_{pattern.agent_id or 'global'}",
            description=f"Context from successful interactions (rating: {avg_rating:.1f})",
            context_additions=context_additions,
            trigger_conditions=pattern.conditions,
            source_pattern_id=pattern.id,
            priority=5,
            user_id=pattern.user_id,
            agent_id=pattern.agent_id,
        )

    async def _create_style_adaptation(
        self,
        pattern: LearningPattern,
    ) -> Adaptation:
        """Create adaptation for response style."""
        pattern_data = pattern.pattern_data
        style_analysis = pattern_data.get("style_analysis", {})

        # Build style instruction
        tone = style_analysis.get("tone", "professional")
        length = style_analysis.get("length", "moderate")
        structure = style_analysis.get("structure", "paragraphs")
        complexity = style_analysis.get("language_complexity", "moderate")

        system_instruction = f"""Adjust your response style based on user preferences:
- Tone: {tone}
- Length: {length}
- Structure: {structure}
- Language complexity: {complexity}"""

        key_chars = style_analysis.get("key_characteristics", [])
        if key_chars:
            system_instruction += "\n- Key characteristics: " + ", ".join(key_chars)

        return Adaptation(
            id=str(uuid.uuid4()),
            adaptation_type=AdaptationType.RESPONSE_STYLE,
            name=f"style_preference_{pattern.user_id}",
            description=f"Response style adapted to user preferences",
            system_instruction=system_instruction,
            context_additions={"preferred_style": style_analysis},
            trigger_conditions=pattern.conditions,
            source_pattern_id=pattern.id,
            priority=3,
            user_id=pattern.user_id,
            agent_id=pattern.agent_id,
        )

    async def _create_topic_adaptation(
        self,
        pattern: LearningPattern,
    ) -> Adaptation:
        """Create adaptation for topic preferences."""
        pattern_data = pattern.pattern_data
        preferred_topics = pattern_data.get("preferred_topics", [])
        avoided_topics = pattern_data.get("avoided_topics", [])

        context_additions = {
            "preferred_topics": preferred_topics,
            "avoided_topics": avoided_topics,
        }

        prompt_suffix = ""
        if preferred_topics:
            prompt_suffix = f"\n\nUser is particularly interested in: {', '.join(preferred_topics[:3])}"

        return Adaptation(
            id=str(uuid.uuid4()),
            adaptation_type=AdaptationType.CONTEXT_ENRICHMENT,
            name=f"topic_preference_{pattern.user_id}",
            description=f"Topic preferences for personalization",
            prompt_suffix=prompt_suffix if prompt_suffix else None,
            context_additions=context_additions,
            trigger_conditions=pattern.conditions,
            source_pattern_id=pattern.id,
            priority=2,
            user_id=pattern.user_id,
            agent_id=pattern.agent_id,
        )

    async def _store_adaptation(self, adaptation: Adaptation):
        """Store or update an adaptation."""
        existing = await self.collection.find_one({
            "name": adaptation.name,
            "user_id": adaptation.user_id,
            "agent_id": adaptation.agent_id,
            "is_active": True,
        })

        if existing:
            await self.collection.update_one(
                {"_id": existing["_id"]},
                {
                    "$set": {
                        "system_instruction": adaptation.system_instruction,
                        "prompt_prefix": adaptation.prompt_prefix,
                        "prompt_suffix": adaptation.prompt_suffix,
                        "context_additions": adaptation.context_additions,
                        "trigger_conditions": adaptation.trigger_conditions,
                        "updated_at": datetime.utcnow(),
                    }
                }
            )
        else:
            await self.collection.insert_one(adaptation.model_dump())

    async def get_adaptations(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        adaptation_type: Optional[AdaptationType] = None,
        active_only: bool = True,
    ) -> List[Adaptation]:
        """Get adaptations.

        Args:
            user_id: Filter by user
            agent_id: Filter by agent
            adaptation_type: Filter by type
            active_only: Only return active adaptations

        Returns:
            List of Adaptation objects
        """
        query: Dict[str, Any] = {}

        # Include global and user-specific adaptations
        if user_id:
            query["$or"] = [{"user_id": user_id}, {"user_id": None}]
        if agent_id:
            if "$or" in query:
                # Combine with agent filter
                query["$and"] = [
                    {"$or": query.pop("$or")},
                    {"$or": [{"agent_id": agent_id}, {"agent_id": None}]},
                ]
            else:
                query["$or"] = [{"agent_id": agent_id}, {"agent_id": None}]

        if adaptation_type:
            query["adaptation_type"] = adaptation_type.value
        if active_only:
            query["is_active"] = True

        cursor = self.collection.find(query).sort("priority", -1)
        adaptations = []
        async for doc in cursor:
            adaptations.append(Adaptation(**doc))
        return adaptations

    async def apply_adaptations(
        self,
        prompt: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> AdaptationResult:
        """Apply all relevant adaptations to a prompt.

        Args:
            prompt: Original prompt
            user_id: User identifier
            agent_id: Agent identifier
            session_id: Session identifier
            context: Additional context

        Returns:
            AdaptationResult with adapted prompt
        """
        context = context or {}
        context["user_id"] = user_id
        context["agent_id"] = agent_id
        context["session_id"] = session_id

        # Check cache first
        cache_key = f"adaptations:{user_id}:{agent_id}"
        adaptations = None

        if self.redis:
            cached = await self.redis.get(cache_key)
            if cached:
                import json
                cached_data = json.loads(cached)
                adaptations = [Adaptation(**a) for a in cached_data]

        if adaptations is None:
            # Get applicable adaptations
            adaptations = await self.get_adaptations(
                user_id=user_id,
                agent_id=agent_id,
            )

            # Also get pattern-based adaptations
            pattern_matches = await self.learning_engine.match_patterns(
                query=prompt,
                user_id=user_id,
                agent_id=agent_id,
                context=context,
            )

            # Create temporary adaptations from matched patterns
            for match in pattern_matches:
                if match.match_score >= settings.adaptation_confidence_threshold:
                    temp_adaptation = await self._pattern_to_temp_adaptation(match)
                    if temp_adaptation:
                        adaptations.append(temp_adaptation)

            # Cache adaptations
            if self.redis and adaptations:
                import json
                await self.redis.setex(
                    cache_key,
                    settings.adaptation_cache_ttl,
                    json.dumps([a.model_dump() for a in adaptations], default=str),
                )

        # Apply adaptations
        result = AdaptationResult(
            original_prompt=prompt,
            adapted_prompt=prompt,
            applied_adaptations=[],
            context_enrichments={},
            system_instructions=[],
        )

        # Sort by priority (higher first)
        adaptations.sort(key=lambda a: a.priority, reverse=True)

        for adaptation in adaptations:
            if not self._should_apply(adaptation, context):
                continue

            # Apply prompt modifications
            if adaptation.prompt_prefix:
                result.adapted_prompt = adaptation.prompt_prefix + "\n" + result.adapted_prompt
            if adaptation.prompt_suffix:
                result.adapted_prompt = result.adapted_prompt + "\n" + adaptation.prompt_suffix

            # Collect system instructions
            if adaptation.system_instruction:
                result.system_instructions.append(adaptation.system_instruction)

            # Merge context additions
            if adaptation.context_additions:
                result.context_enrichments.update(adaptation.context_additions)

            result.applied_adaptations.append(adaptation.name)

        logger.debug(
            f"Applied {len(result.applied_adaptations)} adaptations to prompt"
        )

        return result

    def _should_apply(
        self,
        adaptation: Adaptation,
        context: Dict[str, Any],
    ) -> bool:
        """Check if adaptation should be applied based on conditions."""
        if not adaptation.is_active:
            return False

        conditions = adaptation.trigger_conditions

        # Check each condition
        for key, expected_value in conditions.items():
            actual_value = context.get(key)
            if actual_value is not None and actual_value != expected_value:
                return False

        return True

    async def _pattern_to_temp_adaptation(
        self,
        match: PatternMatch,
    ) -> Optional[Adaptation]:
        """Convert pattern match to temporary adaptation."""
        pattern = match.pattern

        if pattern.pattern_type == PatternType.RESPONSE_STYLE:
            style = pattern.pattern_data.get("style_analysis", {})
            if style:
                return Adaptation(
                    id=f"temp_{pattern.id}",
                    adaptation_type=AdaptationType.RESPONSE_STYLE,
                    name=f"temp_style_{pattern.id}",
                    description="Temporary style adaptation from pattern",
                    context_additions={"preferred_style": style},
                    priority=1,
                    is_active=True,
                )

        elif pattern.pattern_type == PatternType.ERROR_PATTERN:
            issues = pattern.pattern_data.get("common_issues", [])
            if issues:
                return Adaptation(
                    id=f"temp_{pattern.id}",
                    adaptation_type=AdaptationType.PROMPT_MODIFICATION,
                    name=f"temp_error_{pattern.id}",
                    description="Temporary error avoidance from pattern",
                    system_instruction=f"Avoid these issues: {', '.join(issues[:3])}",
                    priority=8,
                    is_active=True,
                )

        return None

    async def deactivate_adaptation(self, adaptation_id: str) -> bool:
        """Deactivate an adaptation.

        Args:
            adaptation_id: Adaptation identifier

        Returns:
            True if deactivated
        """
        result = await self.collection.update_one(
            {"id": adaptation_id},
            {"$set": {"is_active": False, "updated_at": datetime.utcnow()}}
        )

        # Invalidate cache
        if self.redis:
            # Clear all adaptation caches (simplified)
            keys = await self.redis.keys("adaptations:*")
            if keys:
                await self.redis.delete(*keys)

        return result.modified_count > 0

    async def get_adaptation_stats(self) -> Dict[str, Any]:
        """Get adaptation statistics."""
        total = await self.collection.count_documents({})
        active = await self.collection.count_documents({"is_active": True})

        # By type
        pipeline = [
            {"$match": {"is_active": True}},
            {"$group": {"_id": "$adaptation_type", "count": {"$sum": 1}}},
        ]
        by_type = {}
        async for doc in self.collection.aggregate(pipeline):
            by_type[doc["_id"]] = doc["count"]

        return {
            "total_adaptations": total,
            "active_adaptations": active,
            "adaptations_by_type": by_type,
        }

    async def refresh_adaptations_from_patterns(self):
        """Refresh adaptations from all active patterns."""
        patterns = await self.learning_engine.get_patterns(active_only=True)

        created_count = 0
        for pattern in patterns:
            if pattern.confidence >= settings.adaptation_confidence_threshold:
                adaptation = await self.create_adaptation_from_pattern(pattern)
                if adaptation:
                    created_count += 1

        logger.info(f"Refreshed {created_count} adaptations from {len(patterns)} patterns")
        return created_count
