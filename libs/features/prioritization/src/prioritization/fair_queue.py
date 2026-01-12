"""
Fair Queue Module

Weighted fair queuing with starvation prevention and
multiple scheduling policies.
"""

import asyncio
import heapq
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Generic, TypeVar
from uuid import uuid4

import structlog

from .models import (
    PriorityEvent,
    PriorityLevel,
    QueueConfig,
    QueueItem,
    QueuePolicy,
    QueueStats,
)

logger = structlog.get_logger()

T = TypeVar("T")


# ============================================================
# Queue Implementations
# ============================================================


class BaseQueue(ABC, Generic[T]):
    """Abstract base class for queues."""

    @abstractmethod
    def enqueue(self, item: T) -> None:
        """Add an item to the queue."""
        pass

    @abstractmethod
    def dequeue(self) -> T | None:
        """Remove and return the next item."""
        pass

    @abstractmethod
    def peek(self) -> T | None:
        """Look at the next item without removing."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get queue length."""
        pass

    @abstractmethod
    def is_empty(self) -> bool:
        """Check if queue is empty."""
        pass


class FIFOQueue(BaseQueue[QueueItem]):
    """First-In-First-Out queue."""

    def __init__(self):
        self._queue: deque[QueueItem] = deque()

    def enqueue(self, item: QueueItem) -> None:
        self._queue.append(item)

    def dequeue(self) -> QueueItem | None:
        return self._queue.popleft() if self._queue else None

    def peek(self) -> QueueItem | None:
        return self._queue[0] if self._queue else None

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0


class LIFOQueue(BaseQueue[QueueItem]):
    """Last-In-First-Out queue (stack)."""

    def __init__(self):
        self._stack: list[QueueItem] = []

    def enqueue(self, item: QueueItem) -> None:
        self._stack.append(item)

    def dequeue(self) -> QueueItem | None:
        return self._stack.pop() if self._stack else None

    def peek(self) -> QueueItem | None:
        return self._stack[-1] if self._stack else None

    def __len__(self) -> int:
        return len(self._stack)

    def is_empty(self) -> bool:
        return len(self._stack) == 0


class PriorityQueue(BaseQueue[QueueItem]):
    """Priority-based queue using heap."""

    def __init__(self):
        self._heap: list[tuple[float, int, QueueItem]] = []
        self._counter = 0

    def enqueue(self, item: QueueItem) -> None:
        # Negative score for max-heap behavior
        heapq.heappush(self._heap, (-item.priority_score, self._counter, item))
        self._counter += 1

    def dequeue(self) -> QueueItem | None:
        if self._heap:
            _, _, item = heapq.heappop(self._heap)
            return item
        return None

    def peek(self) -> QueueItem | None:
        if self._heap:
            return self._heap[0][2]
        return None

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def update_priorities(self) -> None:
        """Rebuild heap with updated effective scores."""
        items = [item for _, _, item in self._heap]
        self._heap.clear()
        self._counter = 0
        for item in items:
            item.effective_score = item.calculate_effective_score()
            heapq.heappush(
                self._heap,
                (-item.effective_score, self._counter, item)
            )
            self._counter += 1


class DeadlineQueue(BaseQueue[QueueItem]):
    """Earliest-Deadline-First queue."""

    def __init__(self):
        self._heap: list[tuple[datetime, int, QueueItem]] = []
        self._counter = 0

    def enqueue(self, item: QueueItem) -> None:
        deadline = item.payload.get("deadline", datetime.max)
        if isinstance(deadline, str):
            deadline = datetime.fromisoformat(deadline)
        heapq.heappush(self._heap, (deadline, self._counter, item))
        self._counter += 1

    def dequeue(self) -> QueueItem | None:
        if self._heap:
            _, _, item = heapq.heappop(self._heap)
            return item
        return None

    def peek(self) -> QueueItem | None:
        if self._heap:
            return self._heap[0][2]
        return None

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0


# ============================================================
# Weighted Fair Queue
# ============================================================


@dataclass
class PriorityBucket:
    """Bucket for a priority level in WFQ."""

    level: PriorityLevel
    weight: float
    queue: deque[QueueItem] = field(default_factory=deque)
    virtual_time: float = 0.0
    deficit: float = 0.0

    def __len__(self) -> int:
        return len(self.queue)


class WeightedFairQueue(BaseQueue[QueueItem]):
    """
    Weighted Fair Queue implementation.

    Ensures fair scheduling across priority levels while
    respecting relative weights.
    """

    DEFAULT_WEIGHTS = {
        PriorityLevel.CRITICAL: 100,
        PriorityLevel.HIGHEST: 50,
        PriorityLevel.HIGH: 25,
        PriorityLevel.MEDIUM: 10,
        PriorityLevel.LOW: 5,
        PriorityLevel.LOWEST: 1,
    }

    def __init__(self, weights: dict[PriorityLevel, float] | None = None):
        self._weights = weights or self.DEFAULT_WEIGHTS
        self._buckets: dict[PriorityLevel, PriorityBucket] = {}

        # Initialize buckets
        for level, weight in self._weights.items():
            self._buckets[level] = PriorityBucket(level=level, weight=weight)

        self._total_items = 0
        self._round_robin_index = 0

    def enqueue(self, item: QueueItem) -> None:
        """Add item to appropriate priority bucket."""
        bucket = self._buckets.get(item.priority_level)
        if bucket is None:
            # Default to medium if unknown priority
            bucket = self._buckets[PriorityLevel.MEDIUM]

        bucket.queue.append(item)
        self._total_items += 1

    def dequeue(self) -> QueueItem | None:
        """Get next item using weighted fair scheduling."""
        if self._total_items == 0:
            return None

        # Find bucket with minimum virtual finish time
        min_vft = float("inf")
        selected_bucket: PriorityBucket | None = None

        for bucket in self._buckets.values():
            if len(bucket.queue) > 0:
                # Virtual finish time = virtual_time + (1 / weight)
                vft = bucket.virtual_time + (1.0 / bucket.weight)
                if vft < min_vft:
                    min_vft = vft
                    selected_bucket = bucket

        if selected_bucket and len(selected_bucket.queue) > 0:
            item = selected_bucket.queue.popleft()
            selected_bucket.virtual_time = min_vft
            self._total_items -= 1
            return item

        return None

    def peek(self) -> QueueItem | None:
        """Look at next item without removing."""
        min_vft = float("inf")
        selected_item: QueueItem | None = None

        for bucket in self._buckets.values():
            if len(bucket.queue) > 0:
                vft = bucket.virtual_time + (1.0 / bucket.weight)
                if vft < min_vft:
                    min_vft = vft
                    selected_item = bucket.queue[0]

        return selected_item

    def __len__(self) -> int:
        return self._total_items

    def is_empty(self) -> bool:
        return self._total_items == 0

    def get_bucket_stats(self) -> dict[str, dict[str, Any]]:
        """Get statistics for each bucket."""
        return {
            level.value: {
                "count": len(bucket.queue),
                "weight": bucket.weight,
                "virtual_time": bucket.virtual_time,
            }
            for level, bucket in self._buckets.items()
        }


class DeficitRoundRobinQueue(BaseQueue[QueueItem]):
    """
    Deficit Round Robin queue.

    Ensures fairness by tracking deficit counters that
    accumulate when a queue can't send.
    """

    DEFAULT_QUANTUMS = {
        PriorityLevel.CRITICAL: 100,
        PriorityLevel.HIGHEST: 50,
        PriorityLevel.HIGH: 25,
        PriorityLevel.MEDIUM: 10,
        PriorityLevel.LOW: 5,
        PriorityLevel.LOWEST: 2,
    }

    def __init__(self, quantums: dict[PriorityLevel, int] | None = None):
        self._quantums = quantums or self.DEFAULT_QUANTUMS
        self._buckets: dict[PriorityLevel, PriorityBucket] = {}

        for level, quantum in self._quantums.items():
            self._buckets[level] = PriorityBucket(
                level=level,
                weight=quantum,
                deficit=0,
            )

        self._total_items = 0
        self._level_order = list(self._buckets.keys())
        self._current_index = 0

    def enqueue(self, item: QueueItem) -> None:
        """Add item to appropriate bucket."""
        bucket = self._buckets.get(item.priority_level)
        if bucket is None:
            bucket = self._buckets[PriorityLevel.MEDIUM]

        bucket.queue.append(item)
        self._total_items += 1

    def dequeue(self) -> QueueItem | None:
        """Get next item using deficit round robin."""
        if self._total_items == 0:
            return None

        # Try each bucket in round-robin order
        attempts = 0
        while attempts < len(self._level_order):
            level = self._level_order[self._current_index]
            bucket = self._buckets[level]

            if len(bucket.queue) > 0:
                # Add quantum to deficit
                bucket.deficit += bucket.weight

                # Get item cost (default 1)
                item = bucket.queue[0]
                cost = item.payload.get("cost", 1)

                if bucket.deficit >= cost:
                    bucket.deficit -= cost
                    bucket.queue.popleft()
                    self._total_items -= 1

                    # Move to next bucket
                    self._current_index = (self._current_index + 1) % len(self._level_order)
                    return item

            # Reset deficit if queue is empty
            if len(bucket.queue) == 0:
                bucket.deficit = 0

            # Move to next bucket
            self._current_index = (self._current_index + 1) % len(self._level_order)
            attempts += 1

        return None

    def peek(self) -> QueueItem | None:
        """Look at next item without removing."""
        for level in self._level_order:
            bucket = self._buckets[level]
            if len(bucket.queue) > 0:
                return bucket.queue[0]
        return None

    def __len__(self) -> int:
        return self._total_items

    def is_empty(self) -> bool:
        return self._total_items == 0


# ============================================================
# Fair Queue Manager
# ============================================================


class FairQueueManager:
    """
    Manager for fair queuing with starvation prevention.

    Features:
    - Multiple queue policies
    - Aging-based priority boost
    - Starvation detection and prevention
    - Preemption support
    """

    def __init__(self, config: QueueConfig | None = None):
        self.config = config or QueueConfig()
        self._queue = self._create_queue(self.config.policy)
        self._items: dict[str, QueueItem] = {}
        self._starvation_victims: set[str] = set()
        self._preempted: list[QueueItem] = []
        self._stats = QueueStats(queue_id="main")

        # Metrics
        self._total_enqueued = 0
        self._total_dequeued = 0
        self._total_wait_time = 0.0
        self._max_wait_time = 0.0

    def _create_queue(self, policy: QueuePolicy) -> BaseQueue[QueueItem]:
        """Create queue based on policy."""
        if policy == QueuePolicy.FIFO:
            return FIFOQueue()
        elif policy == QueuePolicy.LIFO:
            return LIFOQueue()
        elif policy == QueuePolicy.PRIORITY:
            return PriorityQueue()
        elif policy == QueuePolicy.DEADLINE:
            return DeadlineQueue()
        elif policy == QueuePolicy.WEIGHTED_FAIR:
            return WeightedFairQueue()
        elif policy == QueuePolicy.DEFICIT_ROUND_ROBIN:
            return DeficitRoundRobinQueue()
        else:
            return PriorityQueue()

    def enqueue(
        self,
        item_id: str,
        priority_score: float,
        priority_level: PriorityLevel,
        weight: float = 1.0,
        payload: dict[str, Any] | None = None,
    ) -> QueueItem:
        """Add an item to the queue."""
        # Check capacity
        if self.config.max_size and len(self._queue) >= self.config.max_size:
            if self.config.preemption_enabled:
                # Try to preempt lowest priority item
                self._try_preempt(priority_score)
            else:
                raise ValueError("Queue is full")

        item = QueueItem(
            item_id=item_id,
            priority_score=priority_score,
            priority_level=priority_level,
            weight=weight,
            payload=payload or {},
        )
        item.effective_score = priority_score

        self._queue.enqueue(item)
        self._items[item_id] = item
        self._total_enqueued += 1

        logger.debug(
            "item_enqueued",
            item_id=item_id,
            priority=priority_level.value,
            queue_size=len(self._queue),
        )

        return item

    def dequeue(self) -> QueueItem | None:
        """Get the next item from the queue."""
        # Apply aging if enabled
        if self.config.enable_aging:
            self._apply_aging()

        # Check for starvation
        self._check_starvation()

        # Get next item
        item = self._queue.dequeue()

        if item:
            self._items.pop(item.item_id, None)
            self._starvation_victims.discard(item.item_id)
            self._total_dequeued += 1

            # Update wait time metrics
            wait_time = (datetime.now() - item.enqueued_at).total_seconds()
            self._total_wait_time += wait_time
            self._max_wait_time = max(self._max_wait_time, wait_time)

            logger.debug(
                "item_dequeued",
                item_id=item.item_id,
                wait_time=wait_time,
            )

        return item

    def peek(self) -> QueueItem | None:
        """Look at next item without removing."""
        return self._queue.peek()

    def remove(self, item_id: str) -> bool:
        """Remove a specific item from the queue."""
        if item_id not in self._items:
            return False

        # This is expensive for heap-based queues
        # Consider using a different data structure if removals are frequent
        item = self._items.pop(item_id)
        self._starvation_victims.discard(item_id)

        # Rebuild queue without the item
        remaining = []
        while not self._queue.is_empty():
            dequeued = self._queue.dequeue()
            if dequeued and dequeued.item_id != item_id:
                remaining.append(dequeued)

        for remaining_item in remaining:
            self._queue.enqueue(remaining_item)

        return True

    def boost(self, item_id: str, boost_amount: float) -> bool:
        """Boost an item's priority."""
        if item_id not in self._items:
            return False

        item = self._items[item_id]
        item.priority_score = min(100, item.priority_score + boost_amount)
        item.effective_score = item.priority_score
        item.boost_count += 1
        item.last_boosted_at = datetime.now()

        # Need to rebuild queue for priority queues
        if isinstance(self._queue, PriorityQueue):
            self._queue.update_priorities()

        logger.debug(
            "item_boosted",
            item_id=item_id,
            new_score=item.priority_score,
            boost_count=item.boost_count,
        )

        return True

    def _apply_aging(self) -> None:
        """Apply aging boost to all items."""
        boost_per_second = self.config.aging_boost_per_second
        now = datetime.now()

        for item in self._items.values():
            age_seconds = (now - item.enqueued_at).total_seconds()
            aging_boost = age_seconds * boost_per_second
            item.effective_score = item.priority_score + aging_boost

        # Update priority queue
        if isinstance(self._queue, PriorityQueue):
            self._queue.update_priorities()

    def _check_starvation(self) -> None:
        """Check for and handle starving items."""
        threshold_seconds = self.config.starvation_threshold_seconds
        boost = self.config.starvation_boost
        now = datetime.now()

        for item in self._items.values():
            wait_seconds = (now - item.enqueued_at).total_seconds()

            if wait_seconds > threshold_seconds and item.item_id not in self._starvation_victims:
                # Apply starvation boost
                item.priority_score = min(100, item.priority_score + boost)
                item.effective_score = item.priority_score
                self._starvation_victims.add(item.item_id)
                self._stats.starvation_count += 1

                logger.warning(
                    "starvation_detected",
                    item_id=item.item_id,
                    wait_seconds=wait_seconds,
                    new_score=item.priority_score,
                )

        # Update priority queue
        if isinstance(self._queue, PriorityQueue):
            self._queue.update_priorities()

    def _try_preempt(self, incoming_score: float) -> bool:
        """Try to preempt lowest priority item."""
        if not self.config.preemption_enabled:
            return False

        if incoming_score < self.config.preemption_threshold:
            return False

        # Find lowest priority item
        lowest_item: QueueItem | None = None
        lowest_score = float("inf")

        for item in self._items.values():
            if item.priority_score < lowest_score:
                lowest_score = item.priority_score
                lowest_item = item

        if lowest_item and incoming_score - lowest_score > 30:
            # Preempt
            self.remove(lowest_item.item_id)
            self._preempted.append(lowest_item)
            self._stats.preemption_count += 1

            logger.info(
                "item_preempted",
                preempted_id=lowest_item.item_id,
                preempted_score=lowest_score,
                incoming_score=incoming_score,
            )
            return True

        return False

    def get_preempted(self) -> list[QueueItem]:
        """Get and clear preempted items."""
        preempted = self._preempted.copy()
        self._preempted.clear()
        return preempted

    def get_stats(self) -> QueueStats:
        """Get queue statistics."""
        now = datetime.now()

        # Count by priority
        items_by_priority: dict[str, int] = defaultdict(int)
        for item in self._items.values():
            items_by_priority[item.priority_level.value] += 1

        # Calculate average wait time
        avg_wait = self._total_wait_time / self._total_dequeued if self._total_dequeued > 0 else 0

        # Calculate throughput
        # (simplified - should use time window in production)
        throughput = self._total_dequeued / 60 if self._total_dequeued > 0 else 0

        return QueueStats(
            queue_id="main",
            total_items=len(self._queue),
            items_by_priority=dict(items_by_priority),
            avg_wait_time_seconds=avg_wait,
            max_wait_time_seconds=self._max_wait_time,
            throughput_per_minute=throughput,
            starvation_count=self._stats.starvation_count,
            preemption_count=self._stats.preemption_count,
            computed_at=now,
        )

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return self._queue.is_empty()


# ============================================================
# Multi-Queue Manager
# ============================================================


class MultiQueueManager:
    """
    Manages multiple named queues with independent configurations.
    """

    def __init__(self):
        self._queues: dict[str, FairQueueManager] = {}

    def create_queue(
        self,
        queue_id: str,
        config: QueueConfig | None = None,
    ) -> FairQueueManager:
        """Create a new named queue."""
        if queue_id in self._queues:
            raise ValueError(f"Queue {queue_id} already exists")

        queue = FairQueueManager(config)
        self._queues[queue_id] = queue
        return queue

    def get_queue(self, queue_id: str) -> FairQueueManager | None:
        """Get a queue by ID."""
        return self._queues.get(queue_id)

    def delete_queue(self, queue_id: str) -> bool:
        """Delete a queue."""
        return self._queues.pop(queue_id, None) is not None

    def list_queues(self) -> list[str]:
        """List all queue IDs."""
        return list(self._queues.keys())

    def get_all_stats(self) -> dict[str, QueueStats]:
        """Get statistics for all queues."""
        return {
            queue_id: queue.get_stats()
            for queue_id, queue in self._queues.items()
        }


# ============================================================
# Background Queue Processor
# ============================================================


class QueueProcessor:
    """Background processor for fair queues."""

    def __init__(
        self,
        queue_manager: FairQueueManager,
        process_callback: Any,
        batch_size: int = 10,
        interval_seconds: float = 0.1,
    ):
        self.queue_manager = queue_manager
        self.process_callback = process_callback
        self.batch_size = batch_size
        self.interval = interval_seconds

        self._running = False
        self._task: asyncio.Task | None = None
        self._processed_count = 0

    async def start(self) -> None:
        """Start the processor."""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._process_loop())
        logger.info("queue_processor_started")

    async def stop(self) -> None:
        """Stop the processor."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("queue_processor_stopped", processed=self._processed_count)

    async def _process_loop(self) -> None:
        """Main processing loop."""
        while self._running:
            try:
                processed = 0
                while processed < self.batch_size:
                    item = self.queue_manager.dequeue()
                    if item is None:
                        break

                    try:
                        if asyncio.iscoroutinefunction(self.process_callback):
                            await self.process_callback(item)
                        else:
                            await asyncio.get_event_loop().run_in_executor(
                                None, self.process_callback, item
                            )
                        self._processed_count += 1
                        processed += 1
                    except Exception as e:
                        logger.error(
                            "item_processing_failed",
                            item_id=item.item_id,
                            error=str(e),
                        )

                await asyncio.sleep(self.interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("process_loop_error", error=str(e))
                await asyncio.sleep(self.interval)


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_queue_manager: FairQueueManager | None = None
_multi_queue_manager: MultiQueueManager | None = None


def get_fair_queue() -> FairQueueManager:
    """Get the default fair queue manager."""
    global _default_queue_manager
    if _default_queue_manager is None:
        _default_queue_manager = FairQueueManager()
    return _default_queue_manager


def get_multi_queue_manager() -> MultiQueueManager:
    """Get the multi-queue manager."""
    global _multi_queue_manager
    if _multi_queue_manager is None:
        _multi_queue_manager = MultiQueueManager()
    return _multi_queue_manager


def enqueue_item(
    item_id: str,
    priority_score: float,
    priority_level: PriorityLevel,
    payload: dict[str, Any] | None = None,
) -> QueueItem:
    """Enqueue an item to the default queue."""
    return get_fair_queue().enqueue(
        item_id=item_id,
        priority_score=priority_score,
        priority_level=priority_level,
        payload=payload,
    )


def dequeue_item() -> QueueItem | None:
    """Dequeue an item from the default queue."""
    return get_fair_queue().dequeue()
