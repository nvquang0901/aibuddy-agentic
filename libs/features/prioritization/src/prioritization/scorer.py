"""
Priority Scorer Module

Multi-factor priority scoring with customizable weights and
pluggable scoring functions.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Callable

import structlog

from .models import (
    FactorScore,
    FactorWeight,
    PriorityLevel,
    PriorityScore,
    ScoringConfig,
    ScoringFactor,
)

logger = structlog.get_logger()


# ============================================================
# Factor Scorers
# ============================================================


class FactorScorer(ABC):
    """Abstract base class for factor scorers."""

    factor: ScoringFactor

    @abstractmethod
    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Calculate score for this factor (0-100)."""
        pass


class UrgencyScorer(FactorScorer):
    """Scores based on urgency level."""

    factor = ScoringFactor.URGENCY

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score urgency based on explicit level or deadline."""
        urgency = item.get("urgency")

        if urgency is not None:
            if isinstance(urgency, (int, float)):
                return min(100, max(0, float(urgency)))
            # Map string urgency levels
            urgency_map = {
                "lowest": 10,
                "low": 25,
                "medium": 50,
                "high": 75,
                "highest": 90,
                "critical": 100,
            }
            return urgency_map.get(str(urgency).lower(), 50)

        # Infer from deadline if no explicit urgency
        deadline = item.get("deadline")
        if deadline:
            if isinstance(deadline, str):
                deadline = datetime.fromisoformat(deadline)
            time_until = (deadline - datetime.now()).total_seconds()
            hours_until = time_until / 3600

            if hours_until < 0:
                return 100  # Overdue
            elif hours_until < 1:
                return 95
            elif hours_until < 4:
                return 80
            elif hours_until < 24:
                return 60
            elif hours_until < 72:
                return 40
            return 20

        return 50  # Default medium urgency


class ImpactScorer(FactorScorer):
    """Scores based on business/user impact."""

    factor = ScoringFactor.IMPACT

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score impact based on affected users, revenue, etc."""
        impact = item.get("impact")

        if impact is not None:
            if isinstance(impact, (int, float)):
                return min(100, max(0, float(impact)))
            impact_map = {
                "minimal": 10,
                "low": 25,
                "medium": 50,
                "high": 75,
                "critical": 100,
            }
            return impact_map.get(str(impact).lower(), 50)

        # Calculate from affected metrics
        score = 50.0
        affected_users = item.get("affected_users", 0)
        if affected_users > 10000:
            score += 30
        elif affected_users > 1000:
            score += 20
        elif affected_users > 100:
            score += 10

        revenue_impact = item.get("revenue_impact", 0)
        if revenue_impact > 100000:
            score += 20
        elif revenue_impact > 10000:
            score += 10

        return min(100, score)


class EffortScorer(FactorScorer):
    """Scores based on effort required (inverse - less effort = higher score)."""

    factor = ScoringFactor.EFFORT

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score effort (inverse relationship)."""
        effort = item.get("effort")

        if effort is not None:
            if isinstance(effort, (int, float)):
                # Assume 0-100 scale, invert it
                return max(0, 100 - float(effort))
            effort_map = {
                "trivial": 90,
                "low": 75,
                "medium": 50,
                "high": 25,
                "extreme": 10,
            }
            return effort_map.get(str(effort).lower(), 50)

        # Estimate from duration
        estimated_hours = item.get("estimated_hours", 0)
        if estimated_hours > 0:
            if estimated_hours < 1:
                return 90
            elif estimated_hours < 4:
                return 70
            elif estimated_hours < 8:
                return 50
            elif estimated_hours < 24:
                return 30
            return 10

        return 50


class CostScorer(FactorScorer):
    """Scores based on cost (inverse - less cost = higher score)."""

    factor = ScoringFactor.COST

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score cost (inverse relationship)."""
        cost = item.get("cost")

        if cost is not None:
            if isinstance(cost, (int, float)):
                # Normalize against budget if available
                budget = item.get("budget", context.get("budget", 10000) if context else 10000)
                cost_ratio = float(cost) / budget if budget > 0 else 1.0
                return max(0, 100 - (cost_ratio * 100))

        return 50


class RiskScorer(FactorScorer):
    """Scores based on risk level (high risk = low priority for risky items)."""

    factor = ScoringFactor.RISK

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score risk (can be configured as direct or inverse)."""
        risk = item.get("risk")
        # By default, higher risk = lower priority (risk-averse)
        inverse = item.get("risk_inverse", True)

        if risk is not None:
            if isinstance(risk, (int, float)):
                base_score = min(100, max(0, float(risk)))
            else:
                risk_map = {
                    "minimal": 10,
                    "low": 25,
                    "medium": 50,
                    "high": 75,
                    "critical": 100,
                }
                base_score = risk_map.get(str(risk).lower(), 50)

            return 100 - base_score if inverse else base_score

        return 50


class ValueScorer(FactorScorer):
    """Scores based on business value."""

    factor = ScoringFactor.VALUE

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score value delivered."""
        value = item.get("value")

        if value is not None:
            if isinstance(value, (int, float)):
                return min(100, max(0, float(value)))
            value_map = {
                "minimal": 10,
                "low": 25,
                "medium": 50,
                "high": 75,
                "critical": 100,
            }
            return value_map.get(str(value).lower(), 50)

        # Calculate ROI if cost and benefit available
        benefit = item.get("benefit", 0)
        cost = item.get("cost", 1)
        if benefit > 0 and cost > 0:
            roi = benefit / cost
            if roi > 10:
                return 100
            elif roi > 5:
                return 80
            elif roi > 2:
                return 60
            elif roi > 1:
                return 40
            return 20

        return 50


class DependencyScorer(FactorScorer):
    """Scores based on dependencies (items blocking others get higher priority)."""

    factor = ScoringFactor.DEPENDENCIES

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score based on dependency relationships."""
        # Items that block many others should have higher priority
        blocked_by_count = len(item.get("blocked_by", []))
        blocks_count = len(item.get("blocks", []))

        # High score if this item blocks many others
        if blocks_count > 5:
            blocking_score = 90
        elif blocks_count > 2:
            blocking_score = 70
        elif blocks_count > 0:
            blocking_score = 60
        else:
            blocking_score = 50

        # Penalty if blocked by many items (can't start yet)
        if blocked_by_count > 3:
            penalty = 30
        elif blocked_by_count > 1:
            penalty = 15
        elif blocked_by_count > 0:
            penalty = 5
        else:
            penalty = 0

        return max(0, blocking_score - penalty)


class AgeScorer(FactorScorer):
    """Scores based on item age (older items get boost)."""

    factor = ScoringFactor.AGE

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score based on age."""
        created_at = item.get("created_at")

        if created_at:
            if isinstance(created_at, str):
                created_at = datetime.fromisoformat(created_at)
            age = datetime.now() - created_at
            age_hours = age.total_seconds() / 3600

            # Gradual increase with age
            if age_hours > 168:  # > 1 week
                return 90
            elif age_hours > 72:  # > 3 days
                return 75
            elif age_hours > 24:  # > 1 day
                return 60
            elif age_hours > 4:
                return 45
            return 30

        return 50


class DeadlineScorer(FactorScorer):
    """Scores based on deadline proximity."""

    factor = ScoringFactor.DEADLINE

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score based on deadline."""
        deadline = item.get("deadline")

        if not deadline:
            return 50  # No deadline, medium priority

        if isinstance(deadline, str):
            deadline = datetime.fromisoformat(deadline)

        time_until = (deadline - datetime.now()).total_seconds()
        hours_until = time_until / 3600

        if hours_until < 0:
            return 100  # Overdue
        elif hours_until < 1:
            return 95
        elif hours_until < 4:
            return 85
        elif hours_until < 12:
            return 70
        elif hours_until < 24:
            return 55
        elif hours_until < 72:
            return 40
        elif hours_until < 168:
            return 30
        return 20


class UserPriorityScorer(FactorScorer):
    """Scores based on user-assigned priority."""

    factor = ScoringFactor.USER_PRIORITY

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score based on user priority."""
        priority = item.get("user_priority") or item.get("priority")

        if priority is not None:
            if isinstance(priority, (int, float)):
                return min(100, max(0, float(priority)))

            # Handle PriorityLevel enum or string
            priority_str = str(priority).lower()
            priority_map = {
                "lowest": 10,
                "low": 25,
                "medium": 50,
                "high": 75,
                "highest": 90,
                "critical": 100,
                "urgent": 90,
            }
            return priority_map.get(priority_str, 50)

        return 50


class SystemLoadScorer(FactorScorer):
    """Scores based on current system load."""

    factor = ScoringFactor.SYSTEM_LOAD

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score considering system load."""
        context = context or {}
        current_load = context.get("system_load", 0.5)  # 0-1 scale

        # During high load, prioritize quick items
        estimated_duration = item.get("estimated_duration_seconds", 0)

        if current_load > 0.8:
            # Very high load - strongly prefer quick tasks
            if estimated_duration < 60:
                return 90
            elif estimated_duration < 300:
                return 70
            elif estimated_duration < 900:
                return 50
            return 30
        elif current_load > 0.5:
            # Medium load - slight preference for quick tasks
            if estimated_duration < 300:
                return 70
            return 50
        else:
            # Low load - can handle longer tasks
            return 60


class ResourceAvailabilityScorer(FactorScorer):
    """Scores based on resource availability."""

    factor = ScoringFactor.RESOURCE_AVAILABILITY

    def score(self, item: dict[str, Any], context: dict[str, Any] | None = None) -> float:
        """Score based on required resources availability."""
        context = context or {}
        required_resources = item.get("required_resources", [])

        if not required_resources:
            return 70  # No specific resources needed

        available_resources = context.get("available_resources", {})
        total_availability = 0

        for resource in required_resources:
            resource_id = resource if isinstance(resource, str) else resource.get("id")
            availability = available_resources.get(resource_id, 0.5)
            total_availability += availability

        avg_availability = total_availability / len(required_resources) if required_resources else 0.5
        return avg_availability * 100


# ============================================================
# Scoring Engine
# ============================================================


class ScoringEngine:
    """Engine for calculating priority scores."""

    def __init__(self, config: ScoringConfig | None = None):
        self.config = config or self._default_config()
        self._scorers: dict[ScoringFactor, FactorScorer] = {}
        self._custom_scorers: dict[str, Callable[[dict, dict | None], float]] = {}
        self._register_default_scorers()

    def _default_config(self) -> ScoringConfig:
        """Create default scoring configuration."""
        return ScoringConfig(
            weights=[
                FactorWeight(factor=ScoringFactor.URGENCY, weight=0.20),
                FactorWeight(factor=ScoringFactor.IMPACT, weight=0.20),
                FactorWeight(factor=ScoringFactor.VALUE, weight=0.15),
                FactorWeight(factor=ScoringFactor.DEADLINE, weight=0.15),
                FactorWeight(factor=ScoringFactor.USER_PRIORITY, weight=0.15),
                FactorWeight(factor=ScoringFactor.EFFORT, weight=0.10),
                FactorWeight(factor=ScoringFactor.DEPENDENCIES, weight=0.05),
            ],
            normalize=True,
        )

    def _register_default_scorers(self) -> None:
        """Register built-in factor scorers."""
        default_scorers: list[FactorScorer] = [
            UrgencyScorer(),
            ImpactScorer(),
            EffortScorer(),
            CostScorer(),
            RiskScorer(),
            ValueScorer(),
            DependencyScorer(),
            AgeScorer(),
            DeadlineScorer(),
            UserPriorityScorer(),
            SystemLoadScorer(),
            ResourceAvailabilityScorer(),
        ]
        for scorer in default_scorers:
            self._scorers[scorer.factor] = scorer

    def register_scorer(self, scorer: FactorScorer) -> None:
        """Register a custom factor scorer."""
        self._scorers[scorer.factor] = scorer
        logger.debug("scorer_registered", factor=scorer.factor.value)

    def register_custom_scorer(
        self,
        name: str,
        scorer_func: Callable[[dict, dict | None], float],
    ) -> None:
        """Register a custom scoring function."""
        self._custom_scorers[name] = scorer_func
        logger.debug("custom_scorer_registered", name=name)

    def update_config(self, config: ScoringConfig) -> None:
        """Update scoring configuration."""
        self.config = config

    def update_weight(self, factor: ScoringFactor, weight: float) -> None:
        """Update weight for a specific factor."""
        for fw in self.config.weights:
            if fw.factor == factor:
                fw.weight = weight
                return
        # Add if not exists
        self.config.weights.append(FactorWeight(factor=factor, weight=weight))

    def score(
        self,
        item: dict[str, Any],
        item_id: str | None = None,
        context: dict[str, Any] | None = None,
        valid_for: timedelta | None = None,
    ) -> PriorityScore:
        """Calculate priority score for an item."""
        item_id = item_id or item.get("id", "unknown")
        factor_scores: list[FactorScore] = []
        total_weight = 0.0
        weighted_sum = 0.0

        for weight_config in self.config.weights:
            if not weight_config.enabled:
                continue

            factor = weight_config.factor
            weight = weight_config.weight

            # Get scorer
            if weight_config.custom_scorer and weight_config.custom_scorer in self._custom_scorers:
                raw_score = self._custom_scorers[weight_config.custom_scorer](item, context)
            elif factor in self._scorers:
                raw_score = self._scorers[factor].score(item, context)
            else:
                logger.warning("no_scorer_found", factor=factor.value)
                continue

            # Calculate weighted score
            weighted_score = raw_score * weight
            weighted_sum += weighted_score
            total_weight += weight

            factor_scores.append(FactorScore(
                factor=factor,
                raw_value=raw_score,
                weighted_value=weighted_score,
                weight=weight,
            ))

        # Normalize
        if self.config.normalize and total_weight > 0:
            total_score = weighted_sum / total_weight
        else:
            total_score = weighted_sum

        # Clamp to configured range
        total_score = max(self.config.min_score, min(self.config.max_score, total_score))

        # Determine level
        level = PriorityLevel.from_score(total_score)

        # Calculate validity
        valid_until = None
        if valid_for:
            valid_until = datetime.now() + valid_for

        result = PriorityScore(
            item_id=item_id,
            total_score=total_score,
            level=level,
            factor_scores=factor_scores,
            computed_at=datetime.now(),
            valid_until=valid_until,
        )

        logger.debug(
            "priority_scored",
            item_id=item_id,
            score=total_score,
            level=level.value,
        )

        return result

    def score_batch(
        self,
        items: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[PriorityScore]:
        """Score multiple items."""
        return [self.score(item, context=context) for item in items]

    def rank(
        self,
        items: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
        descending: bool = True,
    ) -> list[tuple[dict[str, Any], PriorityScore]]:
        """Score and rank items by priority."""
        scored = [(item, self.score(item, context=context)) for item in items]
        scored.sort(key=lambda x: x[1].total_score, reverse=descending)
        return scored


# ============================================================
# Priority Scorer (High-level API)
# ============================================================


class PriorityScorer:
    """High-level priority scorer with presets and utilities."""

    def __init__(self, config: ScoringConfig | None = None):
        self.engine = ScoringEngine(config)
        self._score_cache: dict[str, PriorityScore] = {}

    @classmethod
    def with_preset(cls, preset: str) -> "PriorityScorer":
        """Create scorer with a preset configuration."""
        presets = {
            "urgency_focused": ScoringConfig(
                weights=[
                    FactorWeight(factor=ScoringFactor.URGENCY, weight=0.35),
                    FactorWeight(factor=ScoringFactor.DEADLINE, weight=0.30),
                    FactorWeight(factor=ScoringFactor.IMPACT, weight=0.20),
                    FactorWeight(factor=ScoringFactor.USER_PRIORITY, weight=0.15),
                ]
            ),
            "value_focused": ScoringConfig(
                weights=[
                    FactorWeight(factor=ScoringFactor.VALUE, weight=0.35),
                    FactorWeight(factor=ScoringFactor.IMPACT, weight=0.25),
                    FactorWeight(factor=ScoringFactor.COST, weight=0.20),
                    FactorWeight(factor=ScoringFactor.EFFORT, weight=0.20),
                ]
            ),
            "risk_averse": ScoringConfig(
                weights=[
                    FactorWeight(factor=ScoringFactor.RISK, weight=0.30),
                    FactorWeight(factor=ScoringFactor.VALUE, weight=0.25),
                    FactorWeight(factor=ScoringFactor.IMPACT, weight=0.25),
                    FactorWeight(factor=ScoringFactor.EFFORT, weight=0.20),
                ]
            ),
            "quick_wins": ScoringConfig(
                weights=[
                    FactorWeight(factor=ScoringFactor.EFFORT, weight=0.35),
                    FactorWeight(factor=ScoringFactor.VALUE, weight=0.30),
                    FactorWeight(factor=ScoringFactor.IMPACT, weight=0.20),
                    FactorWeight(factor=ScoringFactor.URGENCY, weight=0.15),
                ]
            ),
            "deadline_driven": ScoringConfig(
                weights=[
                    FactorWeight(factor=ScoringFactor.DEADLINE, weight=0.40),
                    FactorWeight(factor=ScoringFactor.URGENCY, weight=0.25),
                    FactorWeight(factor=ScoringFactor.DEPENDENCIES, weight=0.20),
                    FactorWeight(factor=ScoringFactor.IMPACT, weight=0.15),
                ]
            ),
            "balanced": ScoringConfig(
                weights=[
                    FactorWeight(factor=ScoringFactor.URGENCY, weight=0.20),
                    FactorWeight(factor=ScoringFactor.IMPACT, weight=0.20),
                    FactorWeight(factor=ScoringFactor.VALUE, weight=0.15),
                    FactorWeight(factor=ScoringFactor.DEADLINE, weight=0.15),
                    FactorWeight(factor=ScoringFactor.EFFORT, weight=0.15),
                    FactorWeight(factor=ScoringFactor.USER_PRIORITY, weight=0.15),
                ]
            ),
        }

        config = presets.get(preset, presets["balanced"])
        return cls(config)

    def score(
        self,
        item: dict[str, Any],
        item_id: str | None = None,
        context: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> PriorityScore:
        """Score an item with optional caching."""
        item_id = item_id or item.get("id")

        if use_cache and item_id and item_id in self._score_cache:
            cached = self._score_cache[item_id]
            if cached.valid_until and datetime.now() < cached.valid_until:
                return cached

        result = self.engine.score(
            item,
            item_id=item_id,
            context=context,
            valid_for=timedelta(minutes=5),
        )

        if item_id:
            self._score_cache[item_id] = result

        return result

    def score_and_rank(
        self,
        items: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[tuple[dict[str, Any], PriorityScore]]:
        """Score and rank items, optionally limiting results."""
        ranked = self.engine.rank(items, context=context)
        if limit:
            ranked = ranked[:limit]
        return ranked

    def get_top_priority(
        self,
        items: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], PriorityScore] | None:
        """Get the highest priority item."""
        ranked = self.score_and_rank(items, context=context, limit=1)
        return ranked[0] if ranked else None

    def filter_by_level(
        self,
        items: list[dict[str, Any]],
        min_level: PriorityLevel,
        context: dict[str, Any] | None = None,
    ) -> list[tuple[dict[str, Any], PriorityScore]]:
        """Filter items by minimum priority level."""
        min_score = min_level.numeric_value
        scored = self.engine.rank(items, context=context)
        return [(item, score) for item, score in scored if score.total_score >= min_score]

    def invalidate_cache(self, item_id: str | None = None) -> None:
        """Invalidate cached scores."""
        if item_id:
            self._score_cache.pop(item_id, None)
        else:
            self._score_cache.clear()

    def register_custom_scorer(
        self,
        name: str,
        scorer_func: Callable[[dict, dict | None], float],
        factor: ScoringFactor = ScoringFactor.CUSTOM,
        weight: float = 0.1,
    ) -> None:
        """Register and enable a custom scorer."""
        self.engine.register_custom_scorer(name, scorer_func)
        self.engine.config.weights.append(
            FactorWeight(factor=factor, weight=weight, custom_scorer=name)
        )


# ============================================================
# Builder Pattern
# ============================================================


class ScoringConfigBuilder:
    """Builder for creating scoring configurations."""

    def __init__(self):
        self._weights: list[FactorWeight] = []
        self._normalize = True
        self._min_score = 0.0
        self._max_score = 100.0

    def add_factor(
        self,
        factor: ScoringFactor,
        weight: float,
        enabled: bool = True,
    ) -> "ScoringConfigBuilder":
        """Add a factor with weight."""
        self._weights.append(FactorWeight(
            factor=factor,
            weight=weight,
            enabled=enabled,
        ))
        return self

    def urgency(self, weight: float) -> "ScoringConfigBuilder":
        """Add urgency factor."""
        return self.add_factor(ScoringFactor.URGENCY, weight)

    def impact(self, weight: float) -> "ScoringConfigBuilder":
        """Add impact factor."""
        return self.add_factor(ScoringFactor.IMPACT, weight)

    def value(self, weight: float) -> "ScoringConfigBuilder":
        """Add value factor."""
        return self.add_factor(ScoringFactor.VALUE, weight)

    def deadline(self, weight: float) -> "ScoringConfigBuilder":
        """Add deadline factor."""
        return self.add_factor(ScoringFactor.DEADLINE, weight)

    def effort(self, weight: float) -> "ScoringConfigBuilder":
        """Add effort factor."""
        return self.add_factor(ScoringFactor.EFFORT, weight)

    def cost(self, weight: float) -> "ScoringConfigBuilder":
        """Add cost factor."""
        return self.add_factor(ScoringFactor.COST, weight)

    def risk(self, weight: float) -> "ScoringConfigBuilder":
        """Add risk factor."""
        return self.add_factor(ScoringFactor.RISK, weight)

    def user_priority(self, weight: float) -> "ScoringConfigBuilder":
        """Add user priority factor."""
        return self.add_factor(ScoringFactor.USER_PRIORITY, weight)

    def normalize(self, enabled: bool) -> "ScoringConfigBuilder":
        """Set normalization."""
        self._normalize = enabled
        return self

    def score_range(self, min_val: float, max_val: float) -> "ScoringConfigBuilder":
        """Set score range."""
        self._min_score = min_val
        self._max_score = max_val
        return self

    def build(self) -> ScoringConfig:
        """Build the configuration."""
        return ScoringConfig(
            weights=self._weights,
            normalize=self._normalize,
            min_score=self._min_score,
            max_score=self._max_score,
        )


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_scorer: PriorityScorer | None = None


def get_priority_scorer() -> PriorityScorer:
    """Get the default priority scorer instance."""
    global _default_scorer
    if _default_scorer is None:
        _default_scorer = PriorityScorer()
    return _default_scorer


def score_priority(
    item: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> PriorityScore:
    """Score an item's priority using the default scorer."""
    return get_priority_scorer().score(item, context=context)


def rank_by_priority(
    items: list[dict[str, Any]],
    context: dict[str, Any] | None = None,
) -> list[tuple[dict[str, Any], PriorityScore]]:
    """Rank items by priority using the default scorer."""
    return get_priority_scorer().score_and_rank(items, context=context)
