"""
Dynamic Priority Adjuster Module

Automatically adjusts priorities based on age, deadlines,
resource changes, and custom rules.
"""

import ast
import asyncio
import operator
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Callable

import structlog


# Safe operators for expression evaluation
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.And: lambda a, b: a and b,
    ast.Or: lambda a, b: a or b,
    ast.Not: operator.not_,
    ast.In: lambda a, b: a in b,
}


def _safe_eval_condition(condition: str, context: dict[str, Any]) -> bool:
    """Safely evaluate a condition expression using AST parsing."""
    try:
        tree = ast.parse(condition, mode='eval')
        return bool(_eval_node(tree.body, context))
    except Exception:
        return False


def _eval_node(node: ast.AST, context: dict[str, Any]) -> Any:
    """Recursively evaluate AST node."""
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.Name):
        return context.get(node.id)
    elif isinstance(node, ast.BinOp):
        left = _eval_node(node.left, context)
        right = _eval_node(node.right, context)
        op_func = _SAFE_OPERATORS.get(type(node.op))
        return op_func(left, right) if op_func else None
    elif isinstance(node, ast.Compare):
        left = _eval_node(node.left, context)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, context)
            op_func = _SAFE_OPERATORS.get(type(op))
            if not op_func or not op_func(left, right):
                return False
            left = right
        return True
    elif isinstance(node, ast.BoolOp):
        values = [_eval_node(v, context) for v in node.values]
        op = _SAFE_OPERATORS.get(type(node.op))
        if op:
            result = values[0]
            for v in values[1:]:
                result = op(result, v)
            return result
        return False
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_node(node.operand, context)
    elif isinstance(node, ast.Subscript):
        value = _eval_node(node.value, context)
        key = _eval_node(node.slice, context)
        return value[key] if value else None
    elif isinstance(node, ast.Attribute):
        value = _eval_node(node.value, context)
        return getattr(value, node.attr, None) if value else None
    else:
        return None

from .models import (
    AdjustmentResult,
    AdjustmentRule,
    AdjustmentTrigger,
    AgeBoostConfig,
    DeadlineConfig,
    PriorityEvent,
    PriorityLevel,
    PriorityScore,
)
from .scorer import PriorityScorer, get_priority_scorer

logger = structlog.get_logger()


# ============================================================
# Adjustment Strategies
# ============================================================


class AdjustmentStrategy(ABC):
    """Abstract base class for adjustment strategies."""

    @abstractmethod
    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate priority adjustment (-100 to +100)."""
        pass

    @abstractmethod
    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if this adjustment should apply."""
        pass


class AgeBoostStrategy(AdjustmentStrategy):
    """Boosts priority based on item age."""

    def __init__(self, config: AgeBoostConfig | None = None):
        self.config = config or AgeBoostConfig()

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if age boost should apply."""
        if not self.config.enabled:
            return False

        created_at = item.get("created_at")
        if not created_at:
            return False

        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)

        age_minutes = (datetime.now() - created_at).total_seconds() / 60
        return age_minutes >= self.config.start_after_minutes

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate age-based boost."""
        created_at = item.get("created_at")
        if not created_at:
            return 0.0

        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)

        age_minutes = (datetime.now() - created_at).total_seconds() / 60
        effective_age = max(0, age_minutes - self.config.start_after_minutes)

        boost = effective_age * self.config.boost_per_minute
        return min(boost, self.config.max_boost)


class DeadlineProximityStrategy(AdjustmentStrategy):
    """Boosts priority as deadline approaches."""

    def __init__(self, config: DeadlineConfig | None = None):
        self.config = config or DeadlineConfig()

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if deadline adjustment should apply."""
        if not self.config.enabled:
            return False
        return item.get("deadline") is not None

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate deadline-based boost."""
        deadline = item.get("deadline")
        if not deadline:
            return 0.0

        if isinstance(deadline, str):
            deadline = datetime.fromisoformat(deadline)

        minutes_until = (deadline - datetime.now()).total_seconds() / 60

        if minutes_until < 0:
            # Overdue
            return self.config.overdue_boost
        elif minutes_until < self.config.critical_threshold_minutes:
            # Critical
            return self.config.critical_boost
        elif minutes_until < self.config.warning_threshold_minutes:
            # Warning - linear interpolation
            progress = 1 - (minutes_until / self.config.warning_threshold_minutes)
            return self.config.warning_boost + (
                (self.config.critical_boost - self.config.warning_boost) * progress
            )

        return 0.0


class ResourceAvailabilityStrategy(AdjustmentStrategy):
    """Adjusts priority based on resource availability."""

    def __init__(self, boost_when_available: float = 15.0, penalty_when_unavailable: float = 20.0):
        self.boost_when_available = boost_when_available
        self.penalty_when_unavailable = penalty_when_unavailable

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if resource adjustment should apply."""
        return bool(item.get("required_resources"))

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate resource-based adjustment."""
        context = context or {}
        required = item.get("required_resources", [])
        available = context.get("available_resources", {})

        if not required:
            return 0.0

        available_count = 0
        for resource in required:
            resource_id = resource if isinstance(resource, str) else resource.get("id")
            if available.get(resource_id, 0) > 0.5:  # >50% available
                available_count += 1

        availability_ratio = available_count / len(required)

        if availability_ratio >= 0.8:
            return self.boost_when_available
        elif availability_ratio < 0.3:
            return -self.penalty_when_unavailable

        return 0.0


class SystemLoadStrategy(AdjustmentStrategy):
    """Adjusts priority based on system load."""

    def __init__(
        self,
        high_load_threshold: float = 0.8,
        low_load_threshold: float = 0.3,
        quick_task_threshold_seconds: int = 300,
    ):
        self.high_load_threshold = high_load_threshold
        self.low_load_threshold = low_load_threshold
        self.quick_task_threshold = quick_task_threshold_seconds

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if load adjustment should apply."""
        context = context or {}
        return "system_load" in context

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate load-based adjustment."""
        context = context or {}
        load = context.get("system_load", 0.5)
        duration = item.get("estimated_duration_seconds", 0)

        is_quick = duration > 0 and duration < self.quick_task_threshold

        if load > self.high_load_threshold:
            # High load - boost quick tasks, penalize long ones
            if is_quick:
                return 15.0
            elif duration > self.quick_task_threshold * 3:
                return -10.0
        elif load < self.low_load_threshold:
            # Low load - can handle longer tasks
            if not is_quick:
                return 5.0

        return 0.0


class DependencyStrategy(AdjustmentStrategy):
    """Adjusts priority based on dependency resolution."""

    def __init__(self, resolved_boost: float = 20.0, blocked_penalty: float = 30.0):
        self.resolved_boost = resolved_boost
        self.blocked_penalty = blocked_penalty

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if dependency adjustment should apply."""
        return bool(item.get("blocked_by") or item.get("dependencies"))

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate dependency-based adjustment."""
        context = context or {}
        blocked_by = item.get("blocked_by", [])
        resolved_items = context.get("resolved_items", set())

        if not blocked_by:
            return 0.0

        # Check how many blockers are resolved
        unresolved = [b for b in blocked_by if b not in resolved_items]

        if len(unresolved) == 0:
            # All dependencies resolved - boost
            return self.resolved_boost
        elif len(unresolved) == len(blocked_by):
            # No progress - penalty
            return -self.blocked_penalty
        else:
            # Partial progress
            progress = 1 - (len(unresolved) / len(blocked_by))
            return self.resolved_boost * progress - self.blocked_penalty * (1 - progress)


class EscalationStrategy(AdjustmentStrategy):
    """Adjusts priority for escalated items."""

    def __init__(self, escalation_boosts: dict[int, float] | None = None):
        self.escalation_boosts = escalation_boosts or {
            1: 10.0,
            2: 25.0,
            3: 40.0,
            4: 60.0,
        }

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if escalation adjustment should apply."""
        return item.get("escalation_level", 0) > 0

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate escalation-based boost."""
        level = item.get("escalation_level", 0)
        return self.escalation_boosts.get(level, max(self.escalation_boosts.values()))


class SLAWarningStrategy(AdjustmentStrategy):
    """Adjusts priority when SLA warning is triggered."""

    def __init__(self, warning_boost: float = 25.0, critical_boost: float = 50.0):
        self.warning_boost = warning_boost
        self.critical_boost = critical_boost

    def should_apply(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Check if SLA adjustment should apply."""
        return item.get("sla_status") in ("warning", "at_risk", "critical")

    def calculate_adjustment(
        self,
        item: dict[str, Any],
        current_score: float,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Calculate SLA-based boost."""
        status = item.get("sla_status", "")
        if status in ("critical", "at_risk"):
            return self.critical_boost
        elif status == "warning":
            return self.warning_boost
        return 0.0


# ============================================================
# Rule Engine
# ============================================================


class RuleEngine:
    """Engine for evaluating adjustment rules."""

    def __init__(self):
        self._rules: dict[str, AdjustmentRule] = {}
        self._last_triggered: dict[str, datetime] = {}

    def add_rule(self, rule: AdjustmentRule) -> None:
        """Add an adjustment rule."""
        self._rules[rule.rule_id] = rule
        logger.debug("rule_added", rule_id=rule.rule_id)

    def remove_rule(self, rule_id: str) -> None:
        """Remove an adjustment rule."""
        self._rules.pop(rule_id, None)

    def evaluate(
        self,
        item: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> list[tuple[AdjustmentRule, float]]:
        """Evaluate all rules and return applicable adjustments."""
        context = context or {}
        results: list[tuple[AdjustmentRule, float]] = []

        for rule in self._rules.values():
            if not rule.enabled:
                continue

            # Check cooldown
            last = self._last_triggered.get(f"{rule.rule_id}:{item.get('id', '')}")
            if last:
                elapsed = (datetime.now() - last).total_seconds()
                if elapsed < rule.cooldown_seconds:
                    continue

            # Evaluate condition
            if self._evaluate_condition(rule.condition, item, context):
                adjustment = min(rule.max_adjustment, max(-rule.max_adjustment, rule.adjustment))
                results.append((rule, adjustment))
                self._last_triggered[f"{rule.rule_id}:{item.get('id', '')}"] = datetime.now()

        return results

    def _evaluate_condition(
        self,
        condition: str,
        item: dict[str, Any],
        context: dict[str, Any],
    ) -> bool:
        """Safely evaluate a condition expression using AST parsing."""
        # Build evaluation context
        eval_context = {
            "item": item,
            "context": context,
            "now": datetime.now(),
            "timedelta": timedelta,
        }

        # Add item fields directly for convenience
        eval_context.update(item)

        # Safe evaluation using AST
        result = _safe_eval_condition(condition, eval_context)
        if not result:
            logger.debug("condition_eval_false", condition=condition)
        return result


# ============================================================
# Dynamic Adjuster
# ============================================================


class DynamicAdjuster:
    """Main class for dynamic priority adjustment."""

    def __init__(
        self,
        scorer: PriorityScorer | None = None,
        age_config: AgeBoostConfig | None = None,
        deadline_config: DeadlineConfig | None = None,
    ):
        self.scorer = scorer or get_priority_scorer()
        self._strategies: list[AdjustmentStrategy] = []
        self._rule_engine = RuleEngine()
        self._event_handlers: list[Callable[[PriorityEvent], None]] = []

        # Add default strategies
        self._strategies.append(AgeBoostStrategy(age_config))
        self._strategies.append(DeadlineProximityStrategy(deadline_config))
        self._strategies.append(ResourceAvailabilityStrategy())
        self._strategies.append(SystemLoadStrategy())
        self._strategies.append(DependencyStrategy())
        self._strategies.append(EscalationStrategy())
        self._strategies.append(SLAWarningStrategy())

    def add_strategy(self, strategy: AdjustmentStrategy) -> None:
        """Add a custom adjustment strategy."""
        self._strategies.append(strategy)

    def add_rule(self, rule: AdjustmentRule) -> None:
        """Add a custom adjustment rule."""
        self._rule_engine.add_rule(rule)

    def add_event_handler(self, handler: Callable[[PriorityEvent], None]) -> None:
        """Add event handler for priority changes."""
        self._event_handlers.append(handler)

    def adjust(
        self,
        item: dict[str, Any],
        current_score: float | None = None,
        context: dict[str, Any] | None = None,
    ) -> AdjustmentResult:
        """Apply all applicable adjustments to an item."""
        item_id = item.get("id", "unknown")

        # Get current score if not provided
        if current_score is None:
            score_result = self.scorer.score(item, context=context)
            current_score = score_result.total_score

        adjustments: list[dict[str, Any]] = []
        triggered_rules: list[str] = []
        total_adjustment = 0.0

        # Apply strategies
        for strategy in self._strategies:
            if strategy.should_apply(item, context):
                adj = strategy.calculate_adjustment(item, current_score, context)
                if adj != 0:
                    total_adjustment += adj
                    adjustments.append({
                        "strategy": strategy.__class__.__name__,
                        "adjustment": adj,
                    })

        # Apply rules
        rule_results = self._rule_engine.evaluate(item, context)
        for rule, adj in rule_results:
            total_adjustment += adj
            triggered_rules.append(rule.rule_id)
            adjustments.append({
                "rule": rule.rule_id,
                "adjustment": adj,
            })

        # Calculate final score
        adjusted_score = max(0, min(100, current_score + total_adjustment))

        result = AdjustmentResult(
            item_id=item_id,
            original_score=current_score,
            adjusted_score=adjusted_score,
            adjustments=adjustments,
            triggered_rules=triggered_rules,
        )

        # Fire events if score changed significantly
        if abs(adjusted_score - current_score) > 5:
            self._emit_event(PriorityEvent(
                event_id=f"adj_{item_id}_{datetime.now().timestamp()}",
                event_type="priority_adjusted",
                item_id=item_id,
                old_value=current_score,
                new_value=adjusted_score,
                metadata={"adjustments": adjustments},
            ))

        logger.debug(
            "priority_adjusted",
            item_id=item_id,
            original=current_score,
            adjusted=adjusted_score,
            adjustments=len(adjustments),
        )

        return result

    def adjust_batch(
        self,
        items: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[AdjustmentResult]:
        """Adjust priorities for multiple items."""
        return [self.adjust(item, context=context) for item in items]

    def _emit_event(self, event: PriorityEvent) -> None:
        """Emit a priority event to handlers."""
        for handler in self._event_handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error("event_handler_failed", error=str(e))


# ============================================================
# Background Adjuster
# ============================================================


class BackgroundAdjuster:
    """Background service for continuous priority adjustment."""

    def __init__(
        self,
        adjuster: DynamicAdjuster,
        interval_seconds: int = 60,
    ):
        self.adjuster = adjuster
        self.interval = interval_seconds
        self._items: dict[str, dict[str, Any]] = {}
        self._running = False
        self._task: asyncio.Task | None = None

    def register_item(self, item: dict[str, Any]) -> None:
        """Register an item for background adjustment."""
        item_id = item.get("id")
        if item_id:
            self._items[item_id] = item

    def unregister_item(self, item_id: str) -> None:
        """Unregister an item from background adjustment."""
        self._items.pop(item_id, None)

    async def start(self) -> None:
        """Start background adjustment loop."""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._adjustment_loop())
        logger.info("background_adjuster_started", interval=self.interval)

    async def stop(self) -> None:
        """Stop background adjustment loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("background_adjuster_stopped")

    async def _adjustment_loop(self) -> None:
        """Main adjustment loop."""
        while self._running:
            try:
                for item_id, item in list(self._items.items()):
                    try:
                        self.adjuster.adjust(item)
                    except Exception as e:
                        logger.error("adjustment_failed", item_id=item_id, error=str(e))

                await asyncio.sleep(self.interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("adjustment_loop_error", error=str(e))
                await asyncio.sleep(self.interval)


# ============================================================
# Adjustment Rules Builder
# ============================================================


class AdjustmentRuleBuilder:
    """Builder for creating adjustment rules."""

    def __init__(self, rule_id: str):
        self._rule_id = rule_id
        self._name = rule_id
        self._trigger = AdjustmentTrigger.MANUAL
        self._condition = "True"
        self._adjustment = 0.0
        self._max_adjustment = 50.0
        self._cooldown = 60
        self._enabled = True

    def name(self, name: str) -> "AdjustmentRuleBuilder":
        """Set rule name."""
        self._name = name
        return self

    def trigger(self, trigger: AdjustmentTrigger) -> "AdjustmentRuleBuilder":
        """Set trigger type."""
        self._trigger = trigger
        return self

    def when(self, condition: str) -> "AdjustmentRuleBuilder":
        """Set condition expression."""
        self._condition = condition
        return self

    def adjust_by(self, amount: float) -> "AdjustmentRuleBuilder":
        """Set adjustment amount."""
        self._adjustment = amount
        return self

    def max_adjustment(self, amount: float) -> "AdjustmentRuleBuilder":
        """Set maximum adjustment."""
        self._max_adjustment = amount
        return self

    def cooldown(self, seconds: int) -> "AdjustmentRuleBuilder":
        """Set cooldown period."""
        self._cooldown = seconds
        return self

    def enabled(self, enabled: bool) -> "AdjustmentRuleBuilder":
        """Set enabled state."""
        self._enabled = enabled
        return self

    def build(self) -> AdjustmentRule:
        """Build the rule."""
        return AdjustmentRule(
            rule_id=self._rule_id,
            name=self._name,
            trigger=self._trigger,
            condition=self._condition,
            adjustment=self._adjustment,
            max_adjustment=self._max_adjustment,
            cooldown_seconds=self._cooldown,
            enabled=self._enabled,
        )


# ============================================================
# Predefined Rules
# ============================================================


def create_vip_customer_rule(boost: float = 25.0) -> AdjustmentRule:
    """Create rule for VIP customer priority boost."""
    return (
        AdjustmentRuleBuilder("vip_customer")
        .name("VIP Customer Boost")
        .trigger(AdjustmentTrigger.MANUAL)
        .when("item.get('customer_tier') == 'vip'")
        .adjust_by(boost)
        .cooldown(0)
        .build()
    )


def create_high_value_rule(threshold: float = 10000, boost: float = 20.0) -> AdjustmentRule:
    """Create rule for high-value item priority boost."""
    return (
        AdjustmentRuleBuilder("high_value")
        .name("High Value Item Boost")
        .trigger(AdjustmentTrigger.MANUAL)
        .when(f"item.get('value', 0) > {threshold}")
        .adjust_by(boost)
        .cooldown(0)
        .build()
    )


def create_retry_boost_rule(boost_per_retry: float = 5.0) -> AdjustmentRule:
    """Create rule for boosting retried items."""
    return (
        AdjustmentRuleBuilder("retry_boost")
        .name("Retry Attempt Boost")
        .trigger(AdjustmentTrigger.MANUAL)
        .when("item.get('retry_count', 0) > 0")
        .adjust_by(boost_per_retry)
        .max_adjustment(25.0)
        .cooldown(0)
        .build()
    )


def create_stale_item_rule(stale_hours: int = 24, boost: float = 15.0) -> AdjustmentRule:
    """Create rule for boosting stale items."""
    return (
        AdjustmentRuleBuilder("stale_boost")
        .name("Stale Item Boost")
        .trigger(AdjustmentTrigger.TIME_BASED)
        .when(f"(now - item.get('created_at', now)).total_seconds() > {stale_hours * 3600}")
        .adjust_by(boost)
        .cooldown(3600)
        .build()
    )


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_adjuster: DynamicAdjuster | None = None
_background_adjuster: BackgroundAdjuster | None = None


def get_dynamic_adjuster() -> DynamicAdjuster:
    """Get the default dynamic adjuster instance."""
    global _default_adjuster
    if _default_adjuster is None:
        _default_adjuster = DynamicAdjuster()
    return _default_adjuster


def get_background_adjuster() -> BackgroundAdjuster:
    """Get the default background adjuster instance."""
    global _background_adjuster
    if _background_adjuster is None:
        _background_adjuster = BackgroundAdjuster(get_dynamic_adjuster())
    return _background_adjuster


def adjust_priority(
    item: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> AdjustmentResult:
    """Adjust an item's priority using the default adjuster."""
    return get_dynamic_adjuster().adjust(item, context=context)


def create_adjustment_rule(
    rule_id: str,
    condition: str,
    adjustment: float,
    trigger: AdjustmentTrigger = AdjustmentTrigger.MANUAL,
) -> AdjustmentRule:
    """Create a simple adjustment rule."""
    return (
        AdjustmentRuleBuilder(rule_id)
        .trigger(trigger)
        .when(condition)
        .adjust_by(adjustment)
        .build()
    )
