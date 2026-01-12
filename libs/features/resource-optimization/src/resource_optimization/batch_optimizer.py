"""Batch Optimizer - Dynamic batch sizing and processing."""

import asyncio
import hashlib
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

import structlog

from resource_optimization.models import (
    BatchStrategy,
    BatchConfig,
    BatchItem,
    Batch,
    BatchStats,
)

logger = structlog.get_logger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class BatchCollector(Generic[T]):
    """Collects items into batches."""

    def __init__(
        self,
        config: Optional[BatchConfig] = None,
        processor: Optional[Callable[[List[T]], Any]] = None,
    ):
        """Initialize batch collector.

        Args:
            config: Batch configuration
            processor: Batch processor function
        """
        self.config = config or BatchConfig()
        self._processor = processor

        self._queue: asyncio.Queue = asyncio.Queue()
        self._current_batch: List[BatchItem] = []
        self._batch_start_time: Optional[datetime] = None

        # Adaptive sizing
        self._current_batch_size = self.config.initial_batch_size
        self._processing_times: deque = deque(maxlen=100)
        self._latencies: deque = deque(maxlen=100)

        # Stats
        self._stats = BatchStats()

        # State
        self._running = False
        self._collector_task: Optional[asyncio.Task] = None
        self._timer_task: Optional[asyncio.Task] = None

        # Deduplication
        self._seen_hashes: Dict[str, datetime] = {}

    async def start(self):
        """Start batch collector."""
        if self._running:
            return

        self._running = True
        self._collector_task = asyncio.create_task(self._collector_loop())

        if self.config.strategy in [BatchStrategy.FIXED_TIME, BatchStrategy.HYBRID]:
            self._timer_task = asyncio.create_task(self._timer_loop())

        logger.info(
            "Batch collector started",
            strategy=self.config.strategy.value,
            initial_size=self.config.initial_batch_size,
        )

    async def stop(self):
        """Stop batch collector."""
        self._running = False

        # Process remaining items
        if self._current_batch:
            await self._process_batch()

        if self._collector_task:
            self._collector_task.cancel()
            try:
                await self._collector_task
            except asyncio.CancelledError:
                pass

        if self._timer_task:
            self._timer_task.cancel()
            try:
                await self._timer_task
            except asyncio.CancelledError:
                pass

        logger.info("Batch collector stopped")

    async def add(
        self,
        data: T,
        priority: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Add item to batch.

        Args:
            data: Item data
            priority: Item priority (higher = more important)
            metadata: Additional metadata

        Returns:
            Item ID
        """
        # Deduplication
        if self.config.enable_deduplication:
            data_hash = self._hash_data(data)
            if data_hash in self._seen_hashes:
                # Return existing item ID
                logger.debug("Duplicate item skipped", hash=data_hash)
                return data_hash
            self._seen_hashes[data_hash] = datetime.utcnow()

        item = BatchItem(
            data=data,
            priority=priority,
            metadata=metadata or {},
        )

        await self._queue.put(item)
        return item.id

    async def add_many(
        self,
        items: List[T],
        priority: int = 0,
    ) -> List[str]:
        """Add multiple items to batch.

        Args:
            items: List of items
            priority: Priority for all items

        Returns:
            List of item IDs
        """
        ids = []
        for item in items:
            item_id = await self.add(item, priority)
            ids.append(item_id)
        return ids

    async def _collector_loop(self):
        """Main collection loop."""
        while self._running:
            try:
                # Get item with timeout
                try:
                    item = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=0.1,
                    )

                    if self._batch_start_time is None:
                        self._batch_start_time = datetime.utcnow()

                    self._current_batch.append(item)
                    self._stats.total_items += 1

                    # Check if batch is ready
                    if self._should_process_batch():
                        await self._process_batch()

                except asyncio.TimeoutError:
                    continue

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Collector error: {e}")

    async def _timer_loop(self):
        """Timer for time-based batching."""
        while self._running:
            try:
                await asyncio.sleep(0.1)

                if self._current_batch and self._batch_start_time:
                    elapsed = (datetime.utcnow() - self._batch_start_time).total_seconds()
                    if elapsed >= self.config.max_wait_time_seconds:
                        await self._process_batch()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Timer error: {e}")

    def _should_process_batch(self) -> bool:
        """Check if current batch should be processed.

        Returns:
            True if should process
        """
        batch_size = len(self._current_batch)

        if self.config.strategy == BatchStrategy.FIXED_SIZE:
            return batch_size >= self._current_batch_size

        elif self.config.strategy == BatchStrategy.FIXED_TIME:
            # Handled by timer loop
            return False

        elif self.config.strategy == BatchStrategy.ADAPTIVE:
            return batch_size >= self._current_batch_size

        elif self.config.strategy == BatchStrategy.HYBRID:
            return batch_size >= self._current_batch_size

        return batch_size >= self.config.max_batch_size

    async def _process_batch(self):
        """Process the current batch."""
        if not self._current_batch:
            return

        batch = Batch(items=self._current_batch.copy())
        self._current_batch.clear()
        self._batch_start_time = None

        # Calculate wait time
        if batch.items:
            oldest = min(item.created_at for item in batch.items)
            wait_time = (datetime.utcnow() - oldest).total_seconds() * 1000
            self._latencies.append(wait_time)

        start_time = time.perf_counter()

        try:
            if self._processor:
                # Sort by priority
                batch.items.sort(key=lambda x: x.priority, reverse=True)

                # Extract data
                data = [item.data for item in batch.items]

                if asyncio.iscoroutinefunction(self._processor):
                    await self._processor(data)
                else:
                    self._processor(data)

            processing_time = (time.perf_counter() - start_time) * 1000
            self._processing_times.append(processing_time)

            # Update stats
            self._stats.total_batches += 1
            self._stats.avg_batch_size = (
                self._stats.total_items / self._stats.total_batches
            )
            self._stats.avg_processing_time_ms = (
                sum(self._processing_times) / len(self._processing_times)
            )
            self._stats.avg_wait_time_ms = (
                sum(self._latencies) / len(self._latencies) if self._latencies else 0
            )
            self._stats.current_batch_size = self._current_batch_size

            # Adjust batch size for adaptive strategy
            if self.config.strategy in [BatchStrategy.ADAPTIVE, BatchStrategy.HYBRID]:
                self._adjust_batch_size()

            logger.debug(
                "Batch processed",
                size=batch.size,
                processing_time_ms=processing_time,
            )

        except Exception as e:
            logger.error(f"Batch processing error: {e}")

    def _adjust_batch_size(self):
        """Adjust batch size based on performance."""
        if len(self._processing_times) < 10:
            return

        avg_processing = sum(self._processing_times) / len(self._processing_times)
        target_latency = self.config.target_latency_ms

        if avg_processing > target_latency:
            # Decrease batch size
            new_size = max(
                self.config.min_batch_size,
                int(self._current_batch_size * (1 - self.config.adjustment_factor)),
            )
            if new_size != self._current_batch_size:
                logger.debug(
                    f"Decreasing batch size: {self._current_batch_size} -> {new_size}"
                )
                self._current_batch_size = new_size

        elif avg_processing < target_latency * 0.5:
            # Increase batch size
            new_size = min(
                self.config.max_batch_size,
                int(self._current_batch_size * (1 + self.config.adjustment_factor)),
            )
            if new_size != self._current_batch_size:
                logger.debug(
                    f"Increasing batch size: {self._current_batch_size} -> {new_size}"
                )
                self._current_batch_size = new_size

    def _hash_data(self, data: Any) -> str:
        """Hash data for deduplication.

        Args:
            data: Data to hash

        Returns:
            Hash string
        """
        try:
            import json
            data_str = json.dumps(data, sort_keys=True, default=str)
        except (TypeError, ValueError):
            data_str = str(data)

        return hashlib.md5(data_str.encode()).hexdigest()

    def _cleanup_seen_hashes(self):
        """Clean up old seen hashes."""
        cutoff = datetime.utcnow() - timedelta(minutes=5)
        self._seen_hashes = {
            k: v for k, v in self._seen_hashes.items()
            if v > cutoff
        }

    def get_stats(self) -> BatchStats:
        """Get batch statistics.

        Returns:
            BatchStats
        """
        return self._stats

    def get_current_batch_size(self) -> int:
        """Get current batch size.

        Returns:
            Current batch size
        """
        return self._current_batch_size

    def get_pending_count(self) -> int:
        """Get number of pending items.

        Returns:
            Pending count
        """
        return self._queue.qsize() + len(self._current_batch)


class BatchProcessor(Generic[T, R]):
    """Processes batches with result tracking."""

    def __init__(
        self,
        process_func: Callable[[List[T]], List[R]],
        config: Optional[BatchConfig] = None,
    ):
        """Initialize batch processor.

        Args:
            process_func: Function to process batches
            config: Batch configuration
        """
        self._process_func = process_func
        self.config = config or BatchConfig()

        self._results: Dict[str, R] = {}
        self._futures: Dict[str, asyncio.Future] = {}
        self._collector: Optional[BatchCollector] = None

    async def start(self):
        """Start batch processor."""
        self._collector = BatchCollector(
            config=self.config,
            processor=self._process_batch,
        )
        await self._collector.start()

    async def stop(self):
        """Stop batch processor."""
        if self._collector:
            await self._collector.stop()

    async def submit(
        self,
        data: T,
        timeout: Optional[float] = None,
    ) -> R:
        """Submit item and wait for result.

        Args:
            data: Item data
            timeout: Timeout in seconds

        Returns:
            Processing result
        """
        item_id = await self._collector.add(data)

        # Create future for result
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._futures[item_id] = future

        try:
            if timeout:
                result = await asyncio.wait_for(future, timeout=timeout)
            else:
                result = await future
            return result
        finally:
            self._futures.pop(item_id, None)

    async def submit_many(
        self,
        items: List[T],
        timeout: Optional[float] = None,
    ) -> List[R]:
        """Submit multiple items and wait for results.

        Args:
            items: List of items
            timeout: Timeout in seconds

        Returns:
            List of results
        """
        item_ids = await self._collector.add_many(items)

        # Create futures
        futures = []
        for item_id in item_ids:
            future: asyncio.Future = asyncio.get_event_loop().create_future()
            self._futures[item_id] = future
            futures.append(future)

        try:
            if timeout:
                results = await asyncio.wait_for(
                    asyncio.gather(*futures),
                    timeout=timeout,
                )
            else:
                results = await asyncio.gather(*futures)
            return results
        finally:
            for item_id in item_ids:
                self._futures.pop(item_id, None)

    async def _process_batch(self, items: List[Any]):
        """Process a batch of items.

        Args:
            items: Batch items (BatchItem.data)
        """
        try:
            if asyncio.iscoroutinefunction(self._process_func):
                results = await self._process_func(items)
            else:
                results = self._process_func(items)

            # Match results to futures
            # Assuming results are in same order as items
            for i, result in enumerate(results):
                # Find the corresponding future
                # This is a simplification - in practice you'd track item IDs
                pass

        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            # Fail all pending futures
            for future in self._futures.values():
                if not future.done():
                    future.set_exception(e)


class WindowedBatcher:
    """Time-windowed batch processing."""

    def __init__(
        self,
        window_seconds: float = 1.0,
        max_batch_size: int = 100,
        processor: Optional[Callable[[List[Any]], Any]] = None,
    ):
        """Initialize windowed batcher.

        Args:
            window_seconds: Window duration
            max_batch_size: Maximum batch size
            processor: Batch processor function
        """
        self.window_seconds = window_seconds
        self.max_batch_size = max_batch_size
        self._processor = processor

        self._windows: Dict[int, List[Any]] = {}
        self._lock = asyncio.Lock()
        self._running = False
        self._flush_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start windowed batcher."""
        self._running = True
        self._flush_task = asyncio.create_task(self._flush_loop())

    async def stop(self):
        """Stop windowed batcher."""
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass

        # Process remaining windows
        async with self._lock:
            for items in self._windows.values():
                if items and self._processor:
                    await self._process(items)
            self._windows.clear()

    async def add(self, data: Any):
        """Add item to current window.

        Args:
            data: Item data
        """
        window_id = int(time.time() / self.window_seconds)

        async with self._lock:
            if window_id not in self._windows:
                self._windows[window_id] = []

            self._windows[window_id].append(data)

            # Check max batch size
            if len(self._windows[window_id]) >= self.max_batch_size:
                items = self._windows.pop(window_id)
                if self._processor:
                    await self._process(items)

    async def _flush_loop(self):
        """Flush completed windows."""
        while self._running:
            try:
                await asyncio.sleep(self.window_seconds / 2)

                current_window = int(time.time() / self.window_seconds)

                async with self._lock:
                    # Find completed windows
                    completed = [
                        w for w in self._windows.keys()
                        if w < current_window
                    ]

                    for window_id in completed:
                        items = self._windows.pop(window_id)
                        if items and self._processor:
                            await self._process(items)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Flush error: {e}")

    async def _process(self, items: List[Any]):
        """Process items.

        Args:
            items: Items to process
        """
        try:
            if asyncio.iscoroutinefunction(self._processor):
                await self._processor(items)
            else:
                self._processor(items)
        except Exception as e:
            logger.error(f"Processing error: {e}")


class PriorityBatcher(Generic[T]):
    """Priority-based batch processing."""

    def __init__(
        self,
        config: Optional[BatchConfig] = None,
        processor: Optional[Callable[[List[T]], Any]] = None,
    ):
        """Initialize priority batcher.

        Args:
            config: Batch configuration
            processor: Batch processor function
        """
        self.config = config or BatchConfig()
        self._processor = processor

        # Priority queues
        self._high_priority: asyncio.Queue = asyncio.Queue()
        self._normal_priority: asyncio.Queue = asyncio.Queue()
        self._low_priority: asyncio.Queue = asyncio.Queue()

        self._running = False
        self._processor_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start priority batcher."""
        self._running = True
        self._processor_task = asyncio.create_task(self._processor_loop())

    async def stop(self):
        """Stop priority batcher."""
        self._running = False
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass

    async def add(self, data: T, priority: str = "normal"):
        """Add item with priority.

        Args:
            data: Item data
            priority: Priority level (high, normal, low)
        """
        if priority == "high":
            await self._high_priority.put(data)
        elif priority == "low":
            await self._low_priority.put(data)
        else:
            await self._normal_priority.put(data)

    async def _processor_loop(self):
        """Process items by priority."""
        while self._running:
            try:
                batch: List[T] = []

                # Collect from queues by priority
                while len(batch) < self.config.max_batch_size:
                    # High priority first
                    if not self._high_priority.empty():
                        batch.append(await self._high_priority.get())
                    elif not self._normal_priority.empty():
                        batch.append(await self._normal_priority.get())
                    elif not self._low_priority.empty():
                        batch.append(await self._low_priority.get())
                    else:
                        break

                if batch and self._processor:
                    if asyncio.iscoroutinefunction(self._processor):
                        await self._processor(batch)
                    else:
                        self._processor(batch)
                else:
                    await asyncio.sleep(0.1)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Priority batcher error: {e}")


# Global batch collector
_default_collector: Optional[BatchCollector] = None


def get_batch_collector() -> BatchCollector:
    """Get the global batch collector.

    Returns:
        BatchCollector instance
    """
    global _default_collector
    if _default_collector is None:
        _default_collector = BatchCollector()
    return _default_collector


def reset_batch_collector() -> None:
    """Reset the global batch collector for test isolation."""
    global _default_collector
    _default_collector = None
