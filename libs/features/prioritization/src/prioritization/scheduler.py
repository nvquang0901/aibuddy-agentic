"""
Priority Scheduler Module

Time-window scheduling, SLO enforcement, and deadline management
for prioritized items.
"""

import asyncio
import heapq
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable
from uuid import uuid4

import structlog

from .models import (
    PriorityEvent,
    PriorityLevel,
    PriorityScore,
    ScheduledItem,
    ScheduleSlot,
    ScheduleType,
    SLADefinition,
    SLAStatus,
    TimeWindow,
)
from .scorer import PriorityScorer, get_priority_scorer

logger = structlog.get_logger()


# ============================================================
# SLA Manager
# ============================================================


class SLAManager:
    """Manages SLA definitions and compliance tracking."""

    def __init__(self):
        self._slas: dict[str, SLADefinition] = {}
        self._violations: list[dict[str, Any]] = []
        self._warnings: list[dict[str, Any]] = []

    def register_sla(self, sla: SLADefinition) -> None:
        """Register an SLA definition."""
        self._slas[sla.sla_id] = sla
        logger.debug("sla_registered", sla_id=sla.sla_id, priority=sla.priority_level.value)

    def get_sla(self, sla_id: str) -> SLADefinition | None:
        """Get SLA by ID."""
        return self._slas.get(sla_id)

    def get_sla_for_priority(self, level: PriorityLevel) -> SLADefinition | None:
        """Get SLA for a priority level."""
        for sla in self._slas.values():
            if sla.priority_level == level:
                return sla
        return None

    def check_compliance(
        self,
        item: ScheduledItem,
        current_time: datetime | None = None,
    ) -> tuple[SLAStatus, float]:
        """Check SLA compliance for an item."""
        current_time = current_time or datetime.now()

        sla = None
        if item.sla_id:
            sla = self._slas.get(item.sla_id)
        if not sla:
            sla = self.get_sla_for_priority(item.priority_level)

        if not sla:
            return SLAStatus.COMPLIANT, 1.0

        # Calculate wait time
        wait_time = current_time - item.created_at
        max_wait = sla.max_wait_time

        # Calculate compliance ratio
        if wait_time > max_wait:
            status = SLAStatus.VIOLATED
            ratio = max_wait.total_seconds() / wait_time.total_seconds()
        elif wait_time > timedelta(seconds=max_wait.total_seconds() * sla.warning_threshold):
            status = SLAStatus.WARNING
            ratio = 1 - (wait_time.total_seconds() / max_wait.total_seconds())
        elif wait_time > timedelta(seconds=max_wait.total_seconds() * 0.5):
            status = SLAStatus.AT_RISK
            ratio = 1 - (wait_time.total_seconds() / max_wait.total_seconds())
        else:
            status = SLAStatus.COMPLIANT
            ratio = 1.0

        return status, ratio

    def record_violation(
        self,
        item: ScheduledItem,
        sla: SLADefinition,
        actual_wait: timedelta,
    ) -> None:
        """Record an SLA violation."""
        self._violations.append({
            "item_id": item.item_id,
            "sla_id": sla.sla_id,
            "priority": item.priority_level.value,
            "max_wait": sla.max_wait_time.total_seconds(),
            "actual_wait": actual_wait.total_seconds(),
            "recorded_at": datetime.now(),
        })
        logger.warning(
            "sla_violated",
            item_id=item.item_id,
            sla_id=sla.sla_id,
            actual_wait=actual_wait.total_seconds(),
        )

    def record_warning(
        self,
        item: ScheduledItem,
        sla: SLADefinition,
        current_wait: timedelta,
    ) -> None:
        """Record an SLA warning."""
        self._warnings.append({
            "item_id": item.item_id,
            "sla_id": sla.sla_id,
            "priority": item.priority_level.value,
            "max_wait": sla.max_wait_time.total_seconds(),
            "current_wait": current_wait.total_seconds(),
            "recorded_at": datetime.now(),
        })

    def get_violations(
        self,
        since: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Get recorded violations."""
        if since:
            return [v for v in self._violations if v["recorded_at"] >= since]
        return self._violations.copy()

    def get_warnings(
        self,
        since: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Get recorded warnings."""
        if since:
            return [w for w in self._warnings if w["recorded_at"] >= since]
        return self._warnings.copy()


# ============================================================
# Time Window Manager
# ============================================================


class TimeWindowManager:
    """Manages scheduling time windows."""

    def __init__(self):
        self._windows: list[TimeWindow] = []
        self._slots: dict[str, ScheduleSlot] = {}

    def add_window(self, window: TimeWindow) -> None:
        """Add a time window."""
        self._windows.append(window)
        self._windows.sort(key=lambda w: w.start)

    def remove_window(self, start: datetime) -> None:
        """Remove a time window by start time."""
        self._windows = [w for w in self._windows if w.start != start]

    def get_active_window(self, at: datetime | None = None) -> TimeWindow | None:
        """Get the currently active window."""
        at = at or datetime.now()
        for window in self._windows:
            if window.contains(at):
                return window
        return None

    def get_next_window(self, after: datetime | None = None) -> TimeWindow | None:
        """Get the next upcoming window."""
        after = after or datetime.now()
        for window in self._windows:
            if window.start > after:
                return window
        return None

    def get_available_windows(
        self,
        start: datetime,
        end: datetime,
        min_duration: timedelta | None = None,
    ) -> list[TimeWindow]:
        """Get available windows within a time range."""
        available = []
        for window in self._windows:
            if window.start >= start and window.end <= end:
                if min_duration is None or window.duration >= min_duration:
                    available.append(window)
        return available

    def find_slot(
        self,
        item: ScheduledItem,
        preferred_window: TimeWindow | None = None,
    ) -> ScheduleSlot | None:
        """Find a suitable slot for an item."""
        windows = [preferred_window] if preferred_window else self._windows

        for window in windows:
            if window is None:
                continue

            # Check priority compatibility
            if window.allowed_priorities:
                if item.priority_level not in window.allowed_priorities:
                    continue

            # Check capacity
            window_slots = [
                s for s in self._slots.values()
                if s.window.start == window.start and s.status == "scheduled"
            ]
            if window.max_items and len(window_slots) >= window.max_items:
                continue

            # Create slot
            slot = ScheduleSlot(
                slot_id=str(uuid4()),
                item_id=item.item_id,
                window=window,
            )
            self._slots[slot.slot_id] = slot
            return slot

        return None

    def release_slot(self, slot_id: str) -> None:
        """Release a scheduled slot."""
        self._slots.pop(slot_id, None)


# ============================================================
# Scheduling Strategies
# ============================================================


class SchedulingStrategy(ABC):
    """Abstract base class for scheduling strategies."""

    @abstractmethod
    def schedule(
        self,
        items: list[ScheduledItem],
        windows: list[TimeWindow],
        context: dict[str, Any] | None = None,
    ) -> list[tuple[ScheduledItem, ScheduleSlot | None]]:
        """Schedule items into windows."""
        pass


class PriorityFirstStrategy(SchedulingStrategy):
    """Schedule highest priority items first."""

    def schedule(
        self,
        items: list[ScheduledItem],
        windows: list[TimeWindow],
        context: dict[str, Any] | None = None,
    ) -> list[tuple[ScheduledItem, ScheduleSlot | None]]:
        """Schedule by priority."""
        # Sort by priority (descending)
        sorted_items = sorted(
            items,
            key=lambda x: x.priority_score,
            reverse=True,
        )

        results: list[tuple[ScheduledItem, ScheduleSlot | None]] = []
        window_slots: dict[int, int] = defaultdict(int)

        for item in sorted_items:
            slot = None
            for i, window in enumerate(windows):
                # Check capacity
                if window.max_items and window_slots[i] >= window.max_items:
                    continue

                # Check priority compatibility
                if window.allowed_priorities:
                    if item.priority_level not in window.allowed_priorities:
                        continue

                slot = ScheduleSlot(
                    slot_id=str(uuid4()),
                    item_id=item.item_id,
                    window=window,
                )
                window_slots[i] += 1
                break

            results.append((item, slot))

        return results


class DeadlineFirstStrategy(SchedulingStrategy):
    """Schedule items with earliest deadlines first (EDF)."""

    def schedule(
        self,
        items: list[ScheduledItem],
        windows: list[TimeWindow],
        context: dict[str, Any] | None = None,
    ) -> list[tuple[ScheduledItem, ScheduleSlot | None]]:
        """Schedule by deadline."""
        # Sort by deadline (earliest first), items without deadline go last
        def deadline_key(item: ScheduledItem) -> datetime:
            return item.deadline or datetime.max

        sorted_items = sorted(items, key=deadline_key)

        results: list[tuple[ScheduledItem, ScheduleSlot | None]] = []
        window_slots: dict[int, int] = defaultdict(int)

        for item in sorted_items:
            slot = None
            for i, window in enumerate(windows):
                # Check capacity
                if window.max_items and window_slots[i] >= window.max_items:
                    continue

                # Check if window ends before deadline
                if item.deadline and window.end > item.deadline:
                    continue

                slot = ScheduleSlot(
                    slot_id=str(uuid4()),
                    item_id=item.item_id,
                    window=window,
                )
                window_slots[i] += 1
                break

            results.append((item, slot))

        return results


class ShortestFirstStrategy(SchedulingStrategy):
    """Schedule shortest items first (SJF)."""

    def schedule(
        self,
        items: list[ScheduledItem],
        windows: list[TimeWindow],
        context: dict[str, Any] | None = None,
    ) -> list[tuple[ScheduledItem, ScheduleSlot | None]]:
        """Schedule by duration."""
        # Sort by estimated duration (shortest first)
        def duration_key(item: ScheduledItem) -> float:
            return item.estimated_duration.total_seconds() if item.estimated_duration else float("inf")

        sorted_items = sorted(items, key=duration_key)

        results: list[tuple[ScheduledItem, ScheduleSlot | None]] = []
        window_slots: dict[int, int] = defaultdict(int)

        for item in sorted_items:
            slot = None
            for i, window in enumerate(windows):
                # Check capacity
                if window.max_items and window_slots[i] >= window.max_items:
                    continue

                # Check if item fits in window
                if item.estimated_duration and item.estimated_duration > window.duration:
                    continue

                slot = ScheduleSlot(
                    slot_id=str(uuid4()),
                    item_id=item.item_id,
                    window=window,
                )
                window_slots[i] += 1
                break

            results.append((item, slot))

        return results


class HybridStrategy(SchedulingStrategy):
    """Hybrid strategy combining priority and deadline."""

    def __init__(
        self,
        priority_weight: float = 0.6,
        deadline_weight: float = 0.4,
    ):
        self.priority_weight = priority_weight
        self.deadline_weight = deadline_weight

    def schedule(
        self,
        items: list[ScheduledItem],
        windows: list[TimeWindow],
        context: dict[str, Any] | None = None,
    ) -> list[tuple[ScheduledItem, ScheduleSlot | None]]:
        """Schedule using hybrid scoring."""
        now = datetime.now()

        def hybrid_score(item: ScheduledItem) -> float:
            # Priority component (0-100)
            priority_score = item.priority_score

            # Deadline urgency component (0-100)
            if item.deadline:
                hours_until = (item.deadline - now).total_seconds() / 3600
                if hours_until < 0:
                    deadline_score = 100
                elif hours_until < 1:
                    deadline_score = 95
                elif hours_until < 4:
                    deadline_score = 80
                elif hours_until < 24:
                    deadline_score = 60
                else:
                    deadline_score = max(0, 50 - hours_until)
            else:
                deadline_score = 50

            return (
                self.priority_weight * priority_score +
                self.deadline_weight * deadline_score
            )

        sorted_items = sorted(items, key=hybrid_score, reverse=True)

        results: list[tuple[ScheduledItem, ScheduleSlot | None]] = []
        window_slots: dict[int, int] = defaultdict(int)

        for item in sorted_items:
            slot = None
            for i, window in enumerate(windows):
                if window.max_items and window_slots[i] >= window.max_items:
                    continue

                slot = ScheduleSlot(
                    slot_id=str(uuid4()),
                    item_id=item.item_id,
                    window=window,
                )
                window_slots[i] += 1
                break

            results.append((item, slot))

        return results


# ============================================================
# Priority Scheduler
# ============================================================


class PriorityScheduler:
    """Main scheduler for prioritized items."""

    def __init__(
        self,
        scorer: PriorityScorer | None = None,
        strategy: SchedulingStrategy | None = None,
    ):
        self.scorer = scorer or get_priority_scorer()
        self.strategy = strategy or HybridStrategy()
        self.sla_manager = SLAManager()
        self.window_manager = TimeWindowManager()

        self._scheduled: dict[str, ScheduledItem] = {}
        self._pending: list[ScheduledItem] = []
        self._heap: list[tuple[float, str, ScheduledItem]] = []
        self._event_handlers: list[Callable[[PriorityEvent], None]] = []

    def set_strategy(self, strategy: SchedulingStrategy) -> None:
        """Set scheduling strategy."""
        self.strategy = strategy

    def register_sla(self, sla: SLADefinition) -> None:
        """Register an SLA."""
        self.sla_manager.register_sla(sla)

    def add_window(self, window: TimeWindow) -> None:
        """Add a time window."""
        self.window_manager.add_window(window)

    def add_event_handler(self, handler: Callable[[PriorityEvent], None]) -> None:
        """Add event handler."""
        self._event_handlers.append(handler)

    def submit(
        self,
        item_data: dict[str, Any],
        deadline: datetime | None = None,
        estimated_duration: timedelta | None = None,
        sla_id: str | None = None,
    ) -> ScheduledItem:
        """Submit an item for scheduling."""
        item_id = item_data.get("id", str(uuid4()))

        # Score the item
        score = self.scorer.score(item_data, item_id=item_id)

        # Create scheduled item
        item = ScheduledItem(
            item_id=item_id,
            priority_score=score.total_score,
            priority_level=score.level,
            deadline=deadline,
            estimated_duration=estimated_duration,
            sla_id=sla_id,
            metadata=item_data,
        )

        # Add to heap (negative score for max-heap behavior)
        heapq.heappush(self._heap, (-item.priority_score, item_id, item))
        self._pending.append(item)

        logger.debug(
            "item_submitted",
            item_id=item_id,
            priority=score.level.value,
            score=score.total_score,
        )

        return item

    def schedule_next(self) -> ScheduledItem | None:
        """Get the next item to process."""
        while self._heap:
            _, item_id, item = heapq.heappop(self._heap)

            # Check if still pending
            if item not in self._pending:
                continue

            # Check SLA compliance
            status, _ = self.sla_manager.check_compliance(item)
            if status == SLAStatus.VIOLATED:
                sla = self.sla_manager.get_sla_for_priority(item.priority_level)
                if sla:
                    self.sla_manager.record_violation(
                        item, sla,
                        datetime.now() - item.created_at,
                    )

            # Remove from pending
            self._pending.remove(item)
            self._scheduled[item_id] = item

            # Find slot
            slot = self.window_manager.find_slot(item)
            if slot:
                item.scheduled_slot = slot

            self._emit_event(PriorityEvent(
                event_id=str(uuid4()),
                event_type="item_scheduled",
                item_id=item_id,
                new_value=item.priority_level.value,
            ))

            return item

        return None

    def schedule_batch(
        self,
        max_items: int | None = None,
    ) -> list[ScheduledItem]:
        """Schedule a batch of items."""
        results = []
        count = 0

        while (max_items is None or count < max_items):
            item = self.schedule_next()
            if item is None:
                break
            results.append(item)
            count += 1

        return results

    def reschedule(
        self,
        item_id: str,
        new_priority: float | None = None,
        new_deadline: datetime | None = None,
    ) -> ScheduledItem | None:
        """Reschedule an item with updated parameters."""
        # Find in pending
        item = None
        for pending in self._pending:
            if pending.item_id == item_id:
                item = pending
                break

        if item is None:
            return None

        # Update
        if new_priority is not None:
            item.priority_score = new_priority
            item.priority_level = PriorityLevel.from_score(new_priority)

        if new_deadline is not None:
            item.deadline = new_deadline

        # Re-heap (rebuild)
        self._heap = [
            (-i.priority_score, i.item_id, i)
            for i in self._pending
        ]
        heapq.heapify(self._heap)

        logger.debug("item_rescheduled", item_id=item_id)
        return item

    def cancel(self, item_id: str) -> bool:
        """Cancel a scheduled item."""
        # Remove from pending
        for i, item in enumerate(self._pending):
            if item.item_id == item_id:
                self._pending.pop(i)

                # Rebuild heap
                self._heap = [
                    (-i.priority_score, i.item_id, i)
                    for i in self._pending
                ]
                heapq.heapify(self._heap)

                # Release slot if any
                if item.scheduled_slot:
                    self.window_manager.release_slot(item.scheduled_slot.slot_id)

                logger.debug("item_cancelled", item_id=item_id)
                return True

        return False

    def complete(self, item_id: str) -> None:
        """Mark an item as completed."""
        item = self._scheduled.pop(item_id, None)
        if item and item.scheduled_slot:
            item.scheduled_slot.status = "completed"
            item.scheduled_slot.completed_at = datetime.now()

        self._emit_event(PriorityEvent(
            event_id=str(uuid4()),
            event_type="item_completed",
            item_id=item_id,
        ))

    def get_pending(self) -> list[ScheduledItem]:
        """Get all pending items sorted by priority."""
        return sorted(self._pending, key=lambda x: x.priority_score, reverse=True)

    def get_scheduled(self) -> dict[str, ScheduledItem]:
        """Get all scheduled items."""
        return self._scheduled.copy()

    def check_sla_warnings(self) -> list[ScheduledItem]:
        """Check for items at risk of SLA violation."""
        at_risk = []
        for item in self._pending:
            status, _ = self.sla_manager.check_compliance(item)
            if status in (SLAStatus.WARNING, SLAStatus.AT_RISK):
                at_risk.append(item)
                sla = self.sla_manager.get_sla_for_priority(item.priority_level)
                if sla:
                    self.sla_manager.record_warning(
                        item, sla,
                        datetime.now() - item.created_at,
                    )
        return at_risk

    def _emit_event(self, event: PriorityEvent) -> None:
        """Emit a priority event."""
        for handler in self._event_handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error("event_handler_failed", error=str(e))


# ============================================================
# Background Scheduler Service
# ============================================================


class SchedulerService:
    """Background service for continuous scheduling."""

    def __init__(
        self,
        scheduler: PriorityScheduler,
        process_callback: Callable[[ScheduledItem], Any],
        check_interval: int = 5,
        sla_check_interval: int = 30,
    ):
        self.scheduler = scheduler
        self.process_callback = process_callback
        self.check_interval = check_interval
        self.sla_check_interval = sla_check_interval

        self._running = False
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        """Start the scheduler service."""
        if self._running:
            return

        self._running = True
        self._tasks.append(asyncio.create_task(self._scheduling_loop()))
        self._tasks.append(asyncio.create_task(self._sla_check_loop()))

        logger.info("scheduler_service_started")

    async def stop(self) -> None:
        """Stop the scheduler service."""
        self._running = False
        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        logger.info("scheduler_service_stopped")

    async def _scheduling_loop(self) -> None:
        """Main scheduling loop."""
        while self._running:
            try:
                item = self.scheduler.schedule_next()
                if item:
                    try:
                        await self._process_item(item)
                        self.scheduler.complete(item.item_id)
                    except Exception as e:
                        logger.error("processing_failed", item_id=item.item_id, error=str(e))
                else:
                    await asyncio.sleep(self.check_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("scheduling_loop_error", error=str(e))
                await asyncio.sleep(self.check_interval)

    async def _sla_check_loop(self) -> None:
        """SLA monitoring loop."""
        while self._running:
            try:
                at_risk = self.scheduler.check_sla_warnings()
                if at_risk:
                    logger.warning("sla_items_at_risk", count=len(at_risk))
                await asyncio.sleep(self.sla_check_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("sla_check_error", error=str(e))
                await asyncio.sleep(self.sla_check_interval)

    async def _process_item(self, item: ScheduledItem) -> None:
        """Process a scheduled item."""
        if asyncio.iscoroutinefunction(self.process_callback):
            await self.process_callback(item)
        else:
            await asyncio.get_event_loop().run_in_executor(
                None, self.process_callback, item
            )


# ============================================================
# Predefined SLAs
# ============================================================


def create_critical_sla() -> SLADefinition:
    """Create SLA for critical priority items."""
    return SLADefinition(
        sla_id="critical_sla",
        name="Critical Priority SLA",
        priority_level=PriorityLevel.CRITICAL,
        max_wait_time=timedelta(minutes=5),
        max_execution_time=timedelta(minutes=30),
        target_completion_rate=0.99,
        warning_threshold=0.6,
    )


def create_high_sla() -> SLADefinition:
    """Create SLA for high priority items."""
    return SLADefinition(
        sla_id="high_sla",
        name="High Priority SLA",
        priority_level=PriorityLevel.HIGH,
        max_wait_time=timedelta(minutes=15),
        max_execution_time=timedelta(hours=1),
        target_completion_rate=0.95,
        warning_threshold=0.7,
    )


def create_medium_sla() -> SLADefinition:
    """Create SLA for medium priority items."""
    return SLADefinition(
        sla_id="medium_sla",
        name="Medium Priority SLA",
        priority_level=PriorityLevel.MEDIUM,
        max_wait_time=timedelta(hours=1),
        max_execution_time=timedelta(hours=4),
        target_completion_rate=0.90,
        warning_threshold=0.75,
    )


def create_low_sla() -> SLADefinition:
    """Create SLA for low priority items."""
    return SLADefinition(
        sla_id="low_sla",
        name="Low Priority SLA",
        priority_level=PriorityLevel.LOW,
        max_wait_time=timedelta(hours=4),
        max_execution_time=timedelta(hours=24),
        target_completion_rate=0.85,
        warning_threshold=0.8,
    )


def register_default_slas(scheduler: PriorityScheduler) -> None:
    """Register default SLA definitions."""
    scheduler.register_sla(create_critical_sla())
    scheduler.register_sla(create_high_sla())
    scheduler.register_sla(create_medium_sla())
    scheduler.register_sla(create_low_sla())


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_scheduler: PriorityScheduler | None = None


def get_priority_scheduler() -> PriorityScheduler:
    """Get the default priority scheduler instance."""
    global _default_scheduler
    if _default_scheduler is None:
        _default_scheduler = PriorityScheduler()
        register_default_slas(_default_scheduler)
    return _default_scheduler


def submit_item(
    item_data: dict[str, Any],
    deadline: datetime | None = None,
) -> ScheduledItem:
    """Submit an item to the default scheduler."""
    return get_priority_scheduler().submit(item_data, deadline=deadline)


def schedule_next() -> ScheduledItem | None:
    """Get the next item from the default scheduler."""
    return get_priority_scheduler().schedule_next()
