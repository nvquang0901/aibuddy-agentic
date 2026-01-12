"""
Priority Arbiter Module

Conflict resolution and priority negotiation for competing items.
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable
from uuid import uuid4

import structlog

from .models import (
    Conflict,
    ConflictType,
    NegotiationOffer,
    PriorityEvent,
    PriorityLevel,
    ResolutionResult,
    ResolutionStrategy,
)

logger = structlog.get_logger()


# ============================================================
# Conflict Detection
# ============================================================


class ConflictDetector:
    """Detects priority conflicts between items."""

    def __init__(self):
        self._resource_allocations: dict[str, list[str]] = defaultdict(list)
        self._deadlines: dict[str, datetime] = {}
        self._dependencies: dict[str, set[str]] = defaultdict(set)

    def register_resource_request(
        self,
        item_id: str,
        resource_id: str,
    ) -> None:
        """Register that an item needs a resource."""
        self._resource_allocations[resource_id].append(item_id)

    def register_deadline(
        self,
        item_id: str,
        deadline: datetime,
    ) -> None:
        """Register an item's deadline."""
        self._deadlines[item_id] = deadline

    def register_dependency(
        self,
        item_id: str,
        depends_on: str,
    ) -> None:
        """Register a dependency relationship."""
        self._dependencies[item_id].add(depends_on)

    def detect_conflicts(
        self,
        items: list[dict[str, Any]],
    ) -> list[Conflict]:
        """Detect all conflicts among items."""
        conflicts: list[Conflict] = []

        # Resource contention
        conflicts.extend(self._detect_resource_conflicts(items))

        # Deadline overlaps
        conflicts.extend(self._detect_deadline_conflicts(items))

        # Dependency conflicts
        conflicts.extend(self._detect_dependency_conflicts(items))

        # Priority ties
        conflicts.extend(self._detect_priority_ties(items))

        return conflicts

    def _detect_resource_conflicts(
        self,
        items: list[dict[str, Any]],
    ) -> list[Conflict]:
        """Detect resource contention conflicts."""
        conflicts = []

        for resource_id, item_ids in self._resource_allocations.items():
            if len(item_ids) > 1:
                conflicts.append(Conflict(
                    conflict_id=str(uuid4()),
                    conflict_type=ConflictType.RESOURCE_CONTENTION,
                    item_ids=item_ids.copy(),
                    resource_id=resource_id,
                    severity=min(1.0, len(item_ids) / 5),
                    description=f"Resource '{resource_id}' requested by {len(item_ids)} items",
                ))

        return conflicts

    def _detect_deadline_conflicts(
        self,
        items: list[dict[str, Any]],
    ) -> list[Conflict]:
        """Detect deadline overlap conflicts."""
        conflicts = []

        # Group items by deadline proximity
        deadline_groups: dict[str, list[str]] = defaultdict(list)

        for item_id, deadline in self._deadlines.items():
            # Round to hour for grouping
            key = deadline.strftime("%Y-%m-%d-%H")
            deadline_groups[key].append(item_id)

        for key, item_ids in deadline_groups.items():
            if len(item_ids) > 1:
                conflicts.append(Conflict(
                    conflict_id=str(uuid4()),
                    conflict_type=ConflictType.DEADLINE_OVERLAP,
                    item_ids=item_ids,
                    severity=min(1.0, len(item_ids) / 3),
                    description=f"{len(item_ids)} items have deadlines in the same hour",
                ))

        return conflicts

    def _detect_dependency_conflicts(
        self,
        items: list[dict[str, Any]],
    ) -> list[Conflict]:
        """Detect dependency conflicts (circular, missing)."""
        conflicts = []

        # Check for circular dependencies
        for item_id, deps in self._dependencies.items():
            visited = set()
            stack = list(deps)

            while stack:
                current = stack.pop()
                if current == item_id:
                    # Circular dependency found
                    conflicts.append(Conflict(
                        conflict_id=str(uuid4()),
                        conflict_type=ConflictType.DEPENDENCY_CONFLICT,
                        item_ids=[item_id, current],
                        severity=0.9,
                        description=f"Circular dependency detected involving {item_id}",
                    ))
                    break

                if current not in visited:
                    visited.add(current)
                    stack.extend(self._dependencies.get(current, set()))

        return conflicts

    def _detect_priority_ties(
        self,
        items: list[dict[str, Any]],
    ) -> list[Conflict]:
        """Detect priority tie conflicts."""
        conflicts = []

        # Group by priority score (rounded)
        score_groups: dict[int, list[str]] = defaultdict(list)

        for item in items:
            score = int(item.get("priority_score", 50))
            item_id = item.get("id", "unknown")
            score_groups[score].append(item_id)

        for score, item_ids in score_groups.items():
            if len(item_ids) > 1:
                conflicts.append(Conflict(
                    conflict_id=str(uuid4()),
                    conflict_type=ConflictType.PRIORITY_TIE,
                    item_ids=item_ids,
                    severity=0.3,
                    description=f"{len(item_ids)} items have the same priority score ({score})",
                ))

        return conflicts

    def clear(self) -> None:
        """Clear all registered data."""
        self._resource_allocations.clear()
        self._deadlines.clear()
        self._dependencies.clear()


# ============================================================
# Resolution Strategies
# ============================================================


class ResolutionStrategyHandler(ABC):
    """Abstract base class for resolution strategies."""

    strategy: ResolutionStrategy

    @abstractmethod
    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Resolve a conflict."""
        pass


class HighestPriorityStrategy(ResolutionStrategyHandler):
    """Resolve by selecting highest priority item."""

    strategy = ResolutionStrategy.HIGHEST_PRIORITY

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Select item with highest priority."""
        best_id = None
        best_score = -1

        for item_id in conflict.item_ids:
            item = items.get(item_id, {})
            score = item.get("priority_score", 0)
            if score > best_score:
                best_score = score
                best_id = item_id

        # Others are delayed
        delayed = [i for i in conflict.item_ids if i != best_id]

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=best_id,
            delayed_items=delayed,
        )


class EarliestDeadlineStrategy(ResolutionStrategyHandler):
    """Resolve by selecting item with earliest deadline."""

    strategy = ResolutionStrategy.EARLIEST_DEADLINE

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Select item with earliest deadline."""
        best_id = None
        best_deadline = datetime.max

        for item_id in conflict.item_ids:
            item = items.get(item_id, {})
            deadline = item.get("deadline")
            if deadline:
                if isinstance(deadline, str):
                    deadline = datetime.fromisoformat(deadline)
                if deadline < best_deadline:
                    best_deadline = deadline
                    best_id = item_id

        # If no deadlines, fall back to first item
        if best_id is None and conflict.item_ids:
            best_id = conflict.item_ids[0]

        delayed = [i for i in conflict.item_ids if i != best_id]

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=best_id,
            delayed_items=delayed,
        )


class ShortestFirstStrategy(ResolutionStrategyHandler):
    """Resolve by selecting shortest duration item."""

    strategy = ResolutionStrategy.SHORTEST_FIRST

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Select item with shortest duration."""
        best_id = None
        best_duration = float("inf")

        for item_id in conflict.item_ids:
            item = items.get(item_id, {})
            duration = item.get("estimated_duration_seconds", float("inf"))
            if duration < best_duration:
                best_duration = duration
                best_id = item_id

        if best_id is None and conflict.item_ids:
            best_id = conflict.item_ids[0]

        delayed = [i for i in conflict.item_ids if i != best_id]

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=best_id,
            delayed_items=delayed,
        )


class LongestFirstStrategy(ResolutionStrategyHandler):
    """Resolve by selecting longest duration item (to avoid starvation)."""

    strategy = ResolutionStrategy.LONGEST_FIRST

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Select item with longest duration."""
        best_id = None
        best_duration = -1

        for item_id in conflict.item_ids:
            item = items.get(item_id, {})
            duration = item.get("estimated_duration_seconds", 0)
            if duration > best_duration:
                best_duration = duration
                best_id = item_id

        if best_id is None and conflict.item_ids:
            best_id = conflict.item_ids[0]

        delayed = [i for i in conflict.item_ids if i != best_id]

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=best_id,
            delayed_items=delayed,
        )


class RoundRobinStrategy(ResolutionStrategyHandler):
    """Resolve using round-robin selection."""

    strategy = ResolutionStrategy.ROUND_ROBIN

    def __init__(self):
        self._last_selected: dict[str, int] = {}

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Select next item in round-robin order."""
        key = conflict.resource_id or "default"
        last_index = self._last_selected.get(key, -1)

        next_index = (last_index + 1) % len(conflict.item_ids)
        self._last_selected[key] = next_index

        winner_id = conflict.item_ids[next_index]
        delayed = [i for i in conflict.item_ids if i != winner_id]

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=winner_id,
            delayed_items=delayed,
        )


class WeightedFairStrategy(ResolutionStrategyHandler):
    """Resolve using weighted fair selection based on priority."""

    strategy = ResolutionStrategy.WEIGHTED_FAIR

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Select based on weighted fairness."""
        import random

        # Calculate weights from priorities
        weights = []
        for item_id in conflict.item_ids:
            item = items.get(item_id, {})
            score = item.get("priority_score", 50)
            weights.append(max(1, score))

        total = sum(weights)
        probabilities = [w / total for w in weights]

        # Weighted random selection
        winner_idx = random.choices(range(len(conflict.item_ids)), weights=probabilities)[0]
        winner_id = conflict.item_ids[winner_idx]

        delayed = [i for i in conflict.item_ids if i != winner_id]

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=winner_id,
            delayed_items=delayed,
        )


class PreemptionStrategy(ResolutionStrategyHandler):
    """Resolve by preempting lower priority items."""

    strategy = ResolutionStrategy.PREEMPTION

    def __init__(self, preemption_threshold: float = 30.0):
        self.threshold = preemption_threshold

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> ResolutionResult:
        """Preempt if priority difference exceeds threshold."""
        # Sort by priority
        sorted_items = sorted(
            conflict.item_ids,
            key=lambda x: items.get(x, {}).get("priority_score", 0),
            reverse=True,
        )

        winner_id = sorted_items[0]
        winner_score = items.get(winner_id, {}).get("priority_score", 0)

        preempted = []
        delayed = []

        for item_id in sorted_items[1:]:
            item_score = items.get(item_id, {}).get("priority_score", 0)
            if winner_score - item_score >= self.threshold:
                preempted.append(item_id)
            else:
                delayed.append(item_id)

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=self.strategy,
            winner_id=winner_id,
            delayed_items=delayed,
            preempted_items=preempted,
        )


# ============================================================
# Negotiation System
# ============================================================


class NegotiationManager:
    """Manages priority negotiations between items."""

    def __init__(self, max_rounds: int = 5):
        self.max_rounds = max_rounds
        self._offers: dict[str, list[NegotiationOffer]] = defaultdict(list)
        self._negotiation_handlers: list[Callable[[NegotiationOffer], bool]] = []

    def add_handler(self, handler: Callable[[NegotiationOffer], bool]) -> None:
        """Add a negotiation handler."""
        self._negotiation_handlers.append(handler)

    def create_offer(
        self,
        conflict_id: str,
        item_id: str,
        proposed_priority: float,
        proposed_delay: timedelta | None = None,
        compensation: dict[str, Any] | None = None,
    ) -> NegotiationOffer:
        """Create a negotiation offer."""
        offer = NegotiationOffer(
            offer_id=str(uuid4()),
            conflict_id=conflict_id,
            item_id=item_id,
            proposed_priority=proposed_priority,
            proposed_delay=proposed_delay,
            compensation=compensation,
        )
        self._offers[conflict_id].append(offer)
        return offer

    def evaluate_offer(
        self,
        offer: NegotiationOffer,
        current_priority: float,
        deadline: datetime | None = None,
    ) -> bool:
        """Evaluate if an offer should be accepted."""
        # Accept if proposed priority is higher
        if offer.proposed_priority > current_priority:
            return True

        # Accept if compensation is offered
        if offer.compensation:
            compensation_value = offer.compensation.get("value", 0)
            priority_loss = current_priority - offer.proposed_priority
            if compensation_value >= priority_loss * 10:
                return True

        # Reject if delay would violate deadline
        if offer.proposed_delay and deadline:
            new_time = datetime.now() + offer.proposed_delay
            if new_time > deadline:
                return False

        # Run custom handlers
        for handler in self._negotiation_handlers:
            if handler(offer):
                return True

        return False

    def negotiate(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
    ) -> ResolutionResult:
        """Run negotiation process for a conflict."""
        new_priorities: dict[str, float] = {}
        delayed_items: list[str] = []

        # Sort by priority
        sorted_ids = sorted(
            conflict.item_ids,
            key=lambda x: items.get(x, {}).get("priority_score", 0),
            reverse=True,
        )

        # Highest priority item stays
        winner_id = sorted_ids[0]

        # Negotiate with others
        for round_num in range(self.max_rounds):
            all_resolved = True

            for item_id in sorted_ids[1:]:
                if item_id in new_priorities:
                    continue

                item = items.get(item_id, {})
                current_priority = item.get("priority_score", 50)
                deadline = item.get("deadline")

                # Create offer from winner
                offer = self.create_offer(
                    conflict_id=conflict.conflict_id,
                    item_id=item_id,
                    proposed_priority=current_priority - 10,
                    proposed_delay=timedelta(minutes=5),
                )

                if self.evaluate_offer(offer, current_priority, deadline):
                    offer.accepted = True
                    new_priorities[item_id] = offer.proposed_priority
                    delayed_items.append(item_id)
                else:
                    all_resolved = False

            if all_resolved:
                break

        return ResolutionResult(
            conflict_id=conflict.conflict_id,
            strategy_used=ResolutionStrategy.NEGOTIATION,
            winner_id=winner_id,
            new_priorities=new_priorities,
            delayed_items=delayed_items,
        )

    def get_offers(self, conflict_id: str) -> list[NegotiationOffer]:
        """Get all offers for a conflict."""
        return self._offers.get(conflict_id, [])


# ============================================================
# Priority Arbiter
# ============================================================


class PriorityArbiter:
    """
    Main arbiter for resolving priority conflicts.

    Combines conflict detection, multiple resolution strategies,
    and negotiation capabilities.
    """

    def __init__(
        self,
        default_strategy: ResolutionStrategy = ResolutionStrategy.HIGHEST_PRIORITY,
    ):
        self.default_strategy = default_strategy
        self.detector = ConflictDetector()
        self.negotiation_manager = NegotiationManager()

        self._strategies: dict[ResolutionStrategy, ResolutionStrategyHandler] = {}
        self._conflict_history: list[Conflict] = []
        self._resolution_history: list[ResolutionResult] = []
        self._event_handlers: list[Callable[[PriorityEvent], None]] = []

        # Register default strategies
        self._register_default_strategies()

    def _register_default_strategies(self) -> None:
        """Register built-in resolution strategies."""
        strategies: list[ResolutionStrategyHandler] = [
            HighestPriorityStrategy(),
            EarliestDeadlineStrategy(),
            ShortestFirstStrategy(),
            LongestFirstStrategy(),
            RoundRobinStrategy(),
            WeightedFairStrategy(),
            PreemptionStrategy(),
        ]
        for strategy in strategies:
            self._strategies[strategy.strategy] = strategy

    def register_strategy(self, handler: ResolutionStrategyHandler) -> None:
        """Register a custom resolution strategy."""
        self._strategies[handler.strategy] = handler

    def add_event_handler(self, handler: Callable[[PriorityEvent], None]) -> None:
        """Add event handler."""
        self._event_handlers.append(handler)

    def register_resource_request(
        self,
        item_id: str,
        resource_id: str,
    ) -> None:
        """Register a resource request for conflict detection."""
        self.detector.register_resource_request(item_id, resource_id)

    def register_deadline(
        self,
        item_id: str,
        deadline: datetime,
    ) -> None:
        """Register a deadline for conflict detection."""
        self.detector.register_deadline(item_id, deadline)

    def register_dependency(
        self,
        item_id: str,
        depends_on: str,
    ) -> None:
        """Register a dependency for conflict detection."""
        self.detector.register_dependency(item_id, depends_on)

    def detect_conflicts(
        self,
        items: list[dict[str, Any]],
    ) -> list[Conflict]:
        """Detect conflicts among items."""
        conflicts = self.detector.detect_conflicts(items)
        self._conflict_history.extend(conflicts)

        for conflict in conflicts:
            self._emit_event(PriorityEvent(
                event_id=str(uuid4()),
                event_type="conflict_detected",
                metadata={
                    "conflict_id": conflict.conflict_id,
                    "conflict_type": conflict.conflict_type.value,
                    "item_ids": conflict.item_ids,
                },
            ))

        return conflicts

    def resolve(
        self,
        conflict: Conflict,
        items: dict[str, dict[str, Any]],
        strategy: ResolutionStrategy | None = None,
    ) -> ResolutionResult:
        """Resolve a single conflict."""
        strategy = strategy or self._select_strategy(conflict)

        if strategy == ResolutionStrategy.NEGOTIATION:
            result = self.negotiation_manager.negotiate(conflict, items)
        else:
            handler = self._strategies.get(strategy)
            if handler is None:
                handler = self._strategies[ResolutionStrategy.HIGHEST_PRIORITY]
            result = handler.resolve(conflict, items)

        self._resolution_history.append(result)

        self._emit_event(PriorityEvent(
            event_id=str(uuid4()),
            event_type="conflict_resolved",
            metadata={
                "conflict_id": conflict.conflict_id,
                "strategy": result.strategy_used.value,
                "winner": result.winner_id,
            },
        ))

        logger.info(
            "conflict_resolved",
            conflict_id=conflict.conflict_id,
            strategy=result.strategy_used.value,
            winner=result.winner_id,
        )

        return result

    def resolve_all(
        self,
        items: list[dict[str, Any]],
        strategy: ResolutionStrategy | None = None,
    ) -> list[ResolutionResult]:
        """Detect and resolve all conflicts."""
        conflicts = self.detect_conflicts(items)
        items_dict = {item.get("id", str(i)): item for i, item in enumerate(items)}

        results = []
        for conflict in conflicts:
            result = self.resolve(conflict, items_dict, strategy)
            results.append(result)

        return results

    def _select_strategy(self, conflict: Conflict) -> ResolutionStrategy:
        """Select appropriate strategy based on conflict type."""
        strategy_map = {
            ConflictType.RESOURCE_CONTENTION: ResolutionStrategy.HIGHEST_PRIORITY,
            ConflictType.DEADLINE_OVERLAP: ResolutionStrategy.EARLIEST_DEADLINE,
            ConflictType.DEPENDENCY_CONFLICT: ResolutionStrategy.HIGHEST_PRIORITY,
            ConflictType.CAPACITY_EXCEEDED: ResolutionStrategy.PREEMPTION,
            ConflictType.PRIORITY_TIE: ResolutionStrategy.WEIGHTED_FAIR,
        }
        return strategy_map.get(conflict.conflict_type, self.default_strategy)

    def get_conflict_history(
        self,
        since: datetime | None = None,
    ) -> list[Conflict]:
        """Get conflict history."""
        if since:
            return [c for c in self._conflict_history if c.detected_at >= since]
        return self._conflict_history.copy()

    def get_resolution_history(
        self,
        since: datetime | None = None,
    ) -> list[ResolutionResult]:
        """Get resolution history."""
        if since:
            return [r for r in self._resolution_history if r.resolved_at >= since]
        return self._resolution_history.copy()

    def clear_history(self) -> None:
        """Clear conflict and resolution history."""
        self._conflict_history.clear()
        self._resolution_history.clear()
        self.detector.clear()

    def _emit_event(self, event: PriorityEvent) -> None:
        """Emit a priority event."""
        for handler in self._event_handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error("event_handler_failed", error=str(e))


# ============================================================
# Conflict Resolution Policies
# ============================================================


class ConflictPolicy:
    """Policy configuration for conflict resolution."""

    def __init__(
        self,
        strategy_by_type: dict[ConflictType, ResolutionStrategy] | None = None,
        enable_negotiation: bool = False,
        auto_preempt_threshold: float = 40.0,
        max_delayed_items: int = 10,
    ):
        self.strategy_by_type = strategy_by_type or {}
        self.enable_negotiation = enable_negotiation
        self.auto_preempt_threshold = auto_preempt_threshold
        self.max_delayed_items = max_delayed_items


class PolicyBasedArbiter(PriorityArbiter):
    """Arbiter that follows a configured policy."""

    def __init__(self, policy: ConflictPolicy):
        super().__init__()
        self.policy = policy

    def _select_strategy(self, conflict: Conflict) -> ResolutionStrategy:
        """Select strategy based on policy."""
        if self.policy.enable_negotiation and conflict.severity > 0.7:
            return ResolutionStrategy.NEGOTIATION

        return self.policy.strategy_by_type.get(
            conflict.conflict_type,
            super()._select_strategy(conflict)
        )


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_arbiter: PriorityArbiter | None = None


def get_priority_arbiter() -> PriorityArbiter:
    """Get the default priority arbiter."""
    global _default_arbiter
    if _default_arbiter is None:
        _default_arbiter = PriorityArbiter()
    return _default_arbiter


def detect_conflicts(items: list[dict[str, Any]]) -> list[Conflict]:
    """Detect conflicts using the default arbiter."""
    return get_priority_arbiter().detect_conflicts(items)


def resolve_conflict(
    conflict: Conflict,
    items: dict[str, dict[str, Any]],
    strategy: ResolutionStrategy | None = None,
) -> ResolutionResult:
    """Resolve a conflict using the default arbiter."""
    return get_priority_arbiter().resolve(conflict, items, strategy)


def resolve_all_conflicts(
    items: list[dict[str, Any]],
) -> list[ResolutionResult]:
    """Detect and resolve all conflicts."""
    return get_priority_arbiter().resolve_all(items)
