"""Auto-Scaler - Dynamic scaling based on metrics."""

import asyncio
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import structlog

from resource_optimization.models import (
    ResourceType,
    ScalingDirection,
    ScalingStrategy,
    ScalingRule,
    ScalingDecision,
    ScalingConfig,
    ResourceSnapshot,
)
from resource_optimization.monitor import ResourceMonitor, get_resource_monitor

logger = structlog.get_logger(__name__)


class MetricWindow:
    """Sliding window for metric values."""

    def __init__(self, window_size: int = 60):
        """Initialize metric window.

        Args:
            window_size: Number of values to keep
        """
        self._values: deque = deque(maxlen=window_size)

    def add(self, value: float, timestamp: Optional[datetime] = None):
        """Add a value.

        Args:
            value: Metric value
            timestamp: Value timestamp
        """
        ts = timestamp or datetime.utcnow()
        self._values.append((ts, value))

    def get_average(self, periods: Optional[int] = None) -> Optional[float]:
        """Get average value.

        Args:
            periods: Number of recent periods (None = all)

        Returns:
            Average value or None
        """
        if not self._values:
            return None

        values = list(self._values)
        if periods:
            values = values[-periods:]

        return sum(v[1] for v in values) / len(values)

    def get_max(self, periods: Optional[int] = None) -> Optional[float]:
        """Get maximum value.

        Args:
            periods: Number of recent periods

        Returns:
            Max value or None
        """
        if not self._values:
            return None

        values = list(self._values)
        if periods:
            values = values[-periods:]

        return max(v[1] for v in values)

    def get_min(self, periods: Optional[int] = None) -> Optional[float]:
        """Get minimum value.

        Args:
            periods: Number of recent periods

        Returns:
            Min value or None
        """
        if not self._values:
            return None

        values = list(self._values)
        if periods:
            values = values[-periods:]

        return min(v[1] for v in values)

    def get_trend(self, periods: int = 10) -> float:
        """Get trend (positive = increasing, negative = decreasing).

        Args:
            periods: Number of periods for trend

        Returns:
            Trend value
        """
        if len(self._values) < 2:
            return 0.0

        values = list(self._values)[-periods:]
        if len(values) < 2:
            return 0.0

        # Simple linear regression slope
        n = len(values)
        sum_x = sum(range(n))
        sum_y = sum(v[1] for v in values)
        sum_xy = sum(i * v[1] for i, v in enumerate(values))
        sum_x2 = sum(i * i for i in range(n))

        denominator = n * sum_x2 - sum_x * sum_x
        if denominator == 0:
            return 0.0

        return (n * sum_xy - sum_x * sum_y) / denominator


class AutoScaler:
    """Automatic scaling based on resource metrics."""

    def __init__(
        self,
        config: Optional[ScalingConfig] = None,
        monitor: Optional[ResourceMonitor] = None,
    ):
        """Initialize auto-scaler.

        Args:
            config: Scaling configuration
            monitor: Resource monitor instance
        """
        self.config = config or ScalingConfig()
        self._monitor = monitor

        self._rules: Dict[str, ScalingRule] = {}
        self._metric_windows: Dict[str, MetricWindow] = {}
        self._decisions: List[ScalingDecision] = []

        self._current_instances = 1
        self._last_scale_time: Optional[datetime] = None

        # Callbacks
        self._scale_up_callbacks: List[Callable] = []
        self._scale_down_callbacks: List[Callable] = []
        self._decision_callbacks: List[Callable] = []

        # State
        self._running = False
        self._scaler_task: Optional[asyncio.Task] = None

    @property
    def monitor(self) -> ResourceMonitor:
        if self._monitor is None:
            self._monitor = get_resource_monitor()
        return self._monitor

    async def start(self):
        """Start auto-scaler."""
        if self._running:
            return

        self._running = True

        # Register with monitor
        self.monitor.on_snapshot(self._on_snapshot)

        self._scaler_task = asyncio.create_task(self._scaling_loop())
        logger.info(
            "Auto-scaler started",
            strategy=self.config.strategy.value,
            interval=self.config.evaluation_interval_seconds,
        )

    async def stop(self):
        """Stop auto-scaler."""
        self._running = False
        if self._scaler_task:
            self._scaler_task.cancel()
            try:
                await self._scaler_task
            except asyncio.CancelledError:
                pass
        logger.info("Auto-scaler stopped")

    async def _scaling_loop(self):
        """Main scaling evaluation loop."""
        while self._running:
            try:
                await self._evaluate_scaling()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scaling evaluation error: {e}")

            await asyncio.sleep(self.config.evaluation_interval_seconds)

    async def _on_snapshot(self, snapshot: ResourceSnapshot):
        """Handle new resource snapshot.

        Args:
            snapshot: Resource snapshot
        """
        # Update metric windows
        self._update_metric_window("cpu", snapshot.cpu_percent, snapshot.timestamp)
        self._update_metric_window("memory", snapshot.memory_percent, snapshot.timestamp)
        self._update_metric_window("disk", snapshot.disk_percent, snapshot.timestamp)

    def _update_metric_window(
        self,
        metric_name: str,
        value: float,
        timestamp: datetime,
    ):
        """Update metric window.

        Args:
            metric_name: Metric name
            value: Metric value
            timestamp: Value timestamp
        """
        if metric_name not in self._metric_windows:
            self._metric_windows[metric_name] = MetricWindow()
        self._metric_windows[metric_name].add(value, timestamp)

    async def _evaluate_scaling(self):
        """Evaluate scaling rules and make decisions."""
        now = datetime.utcnow()

        # Check cooldown
        if self._last_scale_time:
            elapsed = (now - self._last_scale_time).total_seconds()
            if elapsed < self.config.cooldown_seconds:
                return

        for rule in self._rules.values():
            if not rule.enabled:
                continue

            decision = await self._evaluate_rule(rule)
            if decision and decision.direction != ScalingDirection.NONE:
                self._decisions.append(decision)
                await self._execute_decision(decision)
                break  # Only one scaling action per evaluation

    async def _evaluate_rule(self, rule: ScalingRule) -> Optional[ScalingDecision]:
        """Evaluate a single scaling rule.

        Args:
            rule: Scaling rule

        Returns:
            Scaling decision or None
        """
        window = self._metric_windows.get(rule.metric_name)
        if not window:
            return None

        avg_value = window.get_average(rule.evaluation_periods)
        if avg_value is None:
            return None

        # Determine scaling direction
        direction = ScalingDirection.NONE
        threshold_value = 0.0
        target_instances = self._current_instances

        if avg_value >= rule.scale_up_threshold:
            if self._current_instances < rule.max_instances:
                direction = ScalingDirection.UP
                threshold_value = rule.scale_up_threshold
                target_instances = min(
                    self._current_instances + rule.scale_up_amount,
                    rule.max_instances,
                )

        elif avg_value <= rule.scale_down_threshold:
            if self._current_instances > rule.min_instances:
                direction = ScalingDirection.DOWN
                threshold_value = rule.scale_down_threshold
                target_instances = max(
                    self._current_instances - rule.scale_down_amount,
                    rule.min_instances,
                )

        if direction == ScalingDirection.NONE:
            return None

        return ScalingDecision(
            rule_id=rule.id,
            direction=direction,
            current_value=avg_value,
            threshold_value=threshold_value,
            current_instances=self._current_instances,
            target_instances=target_instances,
            reason=f"{rule.metric_name} avg={avg_value:.1f}% threshold={threshold_value:.1f}%",
        )

    async def _execute_decision(self, decision: ScalingDecision):
        """Execute a scaling decision.

        Args:
            decision: Scaling decision
        """
        logger.info(
            f"Executing scaling decision",
            direction=decision.direction.value,
            current=decision.current_instances,
            target=decision.target_instances,
            reason=decision.reason,
        )

        # Notify callbacks
        await self._notify_decision_callbacks(decision)

        if decision.direction == ScalingDirection.UP:
            await self._scale_up(decision)
        elif decision.direction == ScalingDirection.DOWN:
            await self._scale_down(decision)

        decision.executed = True
        decision.executed_at = datetime.utcnow()
        self._current_instances = decision.target_instances
        self._last_scale_time = datetime.utcnow()

    async def _scale_up(self, decision: ScalingDecision):
        """Execute scale up.

        Args:
            decision: Scaling decision
        """
        for callback in self._scale_up_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(decision)
                else:
                    callback(decision)
            except Exception as e:
                logger.error(f"Scale up callback error: {e}")

    async def _scale_down(self, decision: ScalingDecision):
        """Execute scale down.

        Args:
            decision: Scaling decision
        """
        for callback in self._scale_down_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(decision)
                else:
                    callback(decision)
            except Exception as e:
                logger.error(f"Scale down callback error: {e}")

    async def _notify_decision_callbacks(self, decision: ScalingDecision):
        """Notify decision listeners."""
        for callback in self._decision_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(decision)
                else:
                    callback(decision)
            except Exception as e:
                logger.error(f"Decision callback error: {e}")

    def add_rule(self, rule: ScalingRule):
        """Add a scaling rule.

        Args:
            rule: Scaling rule
        """
        self._rules[rule.id] = rule
        logger.info(f"Added scaling rule: {rule.name}", rule_id=rule.id)

    def remove_rule(self, rule_id: str):
        """Remove a scaling rule.

        Args:
            rule_id: Rule ID
        """
        self._rules.pop(rule_id, None)

    def enable_rule(self, rule_id: str):
        """Enable a scaling rule.

        Args:
            rule_id: Rule ID
        """
        if rule_id in self._rules:
            self._rules[rule_id].enabled = True

    def disable_rule(self, rule_id: str):
        """Disable a scaling rule.

        Args:
            rule_id: Rule ID
        """
        if rule_id in self._rules:
            self._rules[rule_id].enabled = False

    def get_rules(self) -> List[ScalingRule]:
        """Get all scaling rules.

        Returns:
            List of rules
        """
        return list(self._rules.values())

    def get_decisions(
        self,
        limit: Optional[int] = None,
        direction: Optional[ScalingDirection] = None,
    ) -> List[ScalingDecision]:
        """Get scaling decisions.

        Args:
            limit: Maximum number
            direction: Filter by direction

        Returns:
            List of decisions
        """
        decisions = self._decisions

        if direction:
            decisions = [d for d in decisions if d.direction == direction]

        if limit:
            decisions = decisions[-limit:]

        return decisions

    def get_current_instances(self) -> int:
        """Get current instance count.

        Returns:
            Instance count
        """
        return self._current_instances

    def set_current_instances(self, count: int):
        """Set current instance count.

        Args:
            count: Instance count
        """
        self._current_instances = count

    def on_scale_up(self, callback: Callable):
        """Register scale up callback.

        Args:
            callback: Callback function(decision)
        """
        self._scale_up_callbacks.append(callback)

    def on_scale_down(self, callback: Callable):
        """Register scale down callback.

        Args:
            callback: Callback function(decision)
        """
        self._scale_down_callbacks.append(callback)

    def on_decision(self, callback: Callable):
        """Register decision callback.

        Args:
            callback: Callback function(decision)
        """
        self._decision_callbacks.append(callback)

    def get_metric_stats(self, metric_name: str) -> Dict[str, Any]:
        """Get statistics for a metric.

        Args:
            metric_name: Metric name

        Returns:
            Statistics dict
        """
        window = self._metric_windows.get(metric_name)
        if not window:
            return {}

        return {
            "average": window.get_average(),
            "max": window.get_max(),
            "min": window.get_min(),
            "trend": window.get_trend(),
            "average_5": window.get_average(5),
            "average_10": window.get_average(10),
        }


class PredictiveScaler:
    """Predictive auto-scaler using trend analysis."""

    def __init__(
        self,
        base_scaler: AutoScaler,
        prediction_window_minutes: int = 30,
        confidence_threshold: float = 0.7,
    ):
        """Initialize predictive scaler.

        Args:
            base_scaler: Base auto-scaler
            prediction_window_minutes: Prediction window
            confidence_threshold: Minimum confidence for predictions
        """
        self.base_scaler = base_scaler
        self.prediction_window = prediction_window_minutes
        self.confidence_threshold = confidence_threshold

        self._predictions: List[Dict[str, Any]] = []

    def predict_scaling_need(self, metric_name: str) -> Dict[str, Any]:
        """Predict if scaling will be needed.

        Args:
            metric_name: Metric to analyze

        Returns:
            Prediction dict
        """
        stats = self.base_scaler.get_metric_stats(metric_name)
        if not stats:
            return {"predicted": False, "confidence": 0.0}

        current = stats.get("average", 0)
        trend = stats.get("trend", 0)

        # Predict value after prediction window
        # Simple linear extrapolation
        samples_per_minute = 60 / self.base_scaler.config.evaluation_interval_seconds
        future_samples = int(self.prediction_window * samples_per_minute)
        predicted_value = current + (trend * future_samples)

        # Check against thresholds
        for rule in self.base_scaler.get_rules():
            if rule.metric_name == metric_name:
                if predicted_value >= rule.scale_up_threshold:
                    confidence = min(1.0, (predicted_value - current) / rule.scale_up_threshold)
                    prediction = {
                        "predicted": True,
                        "direction": ScalingDirection.UP,
                        "predicted_value": predicted_value,
                        "current_value": current,
                        "trend": trend,
                        "confidence": confidence,
                        "time_to_threshold_minutes": self._time_to_threshold(
                            current, trend, rule.scale_up_threshold, samples_per_minute
                        ),
                    }
                    self._predictions.append(prediction)
                    return prediction

                elif predicted_value <= rule.scale_down_threshold:
                    confidence = min(1.0, (current - predicted_value) / (100 - rule.scale_down_threshold))
                    prediction = {
                        "predicted": True,
                        "direction": ScalingDirection.DOWN,
                        "predicted_value": predicted_value,
                        "current_value": current,
                        "trend": trend,
                        "confidence": confidence,
                        "time_to_threshold_minutes": self._time_to_threshold(
                            current, trend, rule.scale_down_threshold, samples_per_minute
                        ),
                    }
                    self._predictions.append(prediction)
                    return prediction

        return {"predicted": False, "confidence": 0.0}

    def _time_to_threshold(
        self,
        current: float,
        trend: float,
        threshold: float,
        samples_per_minute: float,
    ) -> Optional[float]:
        """Calculate time to reach threshold.

        Args:
            current: Current value
            trend: Trend per sample
            threshold: Target threshold
            samples_per_minute: Samples per minute

        Returns:
            Minutes to threshold or None
        """
        if trend == 0:
            return None

        samples_needed = (threshold - current) / trend
        if samples_needed < 0:
            return None

        return samples_needed / samples_per_minute


class ScheduledScaler:
    """Schedule-based auto-scaler."""

    def __init__(self, base_scaler: AutoScaler):
        """Initialize scheduled scaler.

        Args:
            base_scaler: Base auto-scaler
        """
        self.base_scaler = base_scaler
        self._schedules: List[Dict[str, Any]] = []
        self._running = False
        self._scheduler_task: Optional[asyncio.Task] = None

    def add_schedule(
        self,
        name: str,
        instances: int,
        hour: int,
        minute: int = 0,
        days: Optional[List[int]] = None,
    ):
        """Add a scaling schedule.

        Args:
            name: Schedule name
            instances: Target instances
            hour: Hour (0-23)
            minute: Minute (0-59)
            days: Days of week (0=Monday, None=every day)
        """
        self._schedules.append({
            "name": name,
            "instances": instances,
            "hour": hour,
            "minute": minute,
            "days": days,
            "last_executed": None,
        })

    async def start(self):
        """Start scheduler."""
        if self._running:
            return

        self._running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        logger.info("Scheduled scaler started")

    async def stop(self):
        """Stop scheduler."""
        self._running = False
        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass

    async def _scheduler_loop(self):
        """Main scheduler loop."""
        while self._running:
            try:
                now = datetime.utcnow()
                for schedule in self._schedules:
                    if self._should_execute(schedule, now):
                        await self._execute_schedule(schedule, now)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler error: {e}")

            await asyncio.sleep(60)  # Check every minute

    def _should_execute(self, schedule: Dict, now: datetime) -> bool:
        """Check if schedule should execute.

        Args:
            schedule: Schedule dict
            now: Current time

        Returns:
            True if should execute
        """
        if schedule["hour"] != now.hour or schedule["minute"] != now.minute:
            return False

        if schedule["days"] is not None and now.weekday() not in schedule["days"]:
            return False

        # Check if already executed today
        last = schedule.get("last_executed")
        if last and last.date() == now.date() and last.hour == now.hour:
            return False

        return True

    async def _execute_schedule(self, schedule: Dict, now: datetime):
        """Execute a schedule.

        Args:
            schedule: Schedule dict
            now: Current time
        """
        target = schedule["instances"]
        current = self.base_scaler.get_current_instances()

        if target != current:
            logger.info(
                f"Executing scheduled scaling: {schedule['name']}",
                current=current,
                target=target,
            )
            self.base_scaler.set_current_instances(target)

        schedule["last_executed"] = now


# Global auto-scaler instance
_default_scaler: Optional[AutoScaler] = None


def get_auto_scaler() -> AutoScaler:
    """Get the global auto-scaler.

    Returns:
        AutoScaler instance
    """
    global _default_scaler
    if _default_scaler is None:
        _default_scaler = AutoScaler()
    return _default_scaler


def create_cpu_scaling_rule(
    scale_up_threshold: float = 80.0,
    scale_down_threshold: float = 30.0,
    min_instances: int = 1,
    max_instances: int = 10,
) -> ScalingRule:
    """Create a CPU-based scaling rule.

    Args:
        scale_up_threshold: CPU % to scale up
        scale_down_threshold: CPU % to scale down
        min_instances: Minimum instances
        max_instances: Maximum instances

    Returns:
        ScalingRule
    """
    return ScalingRule(
        name="CPU Scaling",
        resource_type=ResourceType.CPU,
        metric_name="cpu",
        scale_up_threshold=scale_up_threshold,
        scale_down_threshold=scale_down_threshold,
        min_instances=min_instances,
        max_instances=max_instances,
    )


def create_memory_scaling_rule(
    scale_up_threshold: float = 85.0,
    scale_down_threshold: float = 40.0,
    min_instances: int = 1,
    max_instances: int = 10,
) -> ScalingRule:
    """Create a memory-based scaling rule.

    Args:
        scale_up_threshold: Memory % to scale up
        scale_down_threshold: Memory % to scale down
        min_instances: Minimum instances
        max_instances: Maximum instances

    Returns:
        ScalingRule
    """
    return ScalingRule(
        name="Memory Scaling",
        resource_type=ResourceType.MEMORY,
        metric_name="memory",
        scale_up_threshold=scale_up_threshold,
        scale_down_threshold=scale_down_threshold,
        min_instances=min_instances,
        max_instances=max_instances,
    )


def reset_auto_scaler() -> None:
    """Reset the global auto scaler for test isolation."""
    global _default_scaler
    _default_scaler = None
