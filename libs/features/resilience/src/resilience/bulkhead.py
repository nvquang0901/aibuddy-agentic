"""Bulkhead pattern implementation for resource isolation."""

import asyncio
from collections import deque
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, TypeVar

import structlog
from pydantic import BaseModel, Field

from resilience.errors import BulkheadError

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class BulkheadType(str, Enum):
    """Bulkhead implementation types."""

    SEMAPHORE = "semaphore"  # Limits concurrent executions
    THREAD_POOL = "thread_pool"  # Limits via thread pool (simulated with asyncio)


class BulkheadConfig(BaseModel):
    """Bulkhead configuration."""

    # Concurrency limits
    max_concurrent: int = Field(
        default=10,
        ge=1,
        description="Maximum concurrent executions",
    )
    max_wait_duration: float = Field(
        default=0.0,
        ge=0,
        description="Max time to wait for permit (0 = fail immediately)",
    )

    # Queue settings
    max_queue_size: int = Field(
        default=0,
        ge=0,
        description="Max waiting queue size (0 = no queue)",
    )
    queue_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Queue timeout in seconds",
    )

    # Fairness
    fair: bool = Field(
        default=True,
        description="Use FIFO ordering for waiting requests",
    )


class BulkheadMetrics(BaseModel):
    """Metrics for bulkhead."""

    total_calls: int = 0
    successful_calls: int = 0
    rejected_calls: int = 0
    queued_calls: int = 0
    current_concurrent: int = 0
    current_queue_size: int = 0
    max_concurrent_reached: int = 0
    total_wait_time: float = 0.0
    avg_wait_time: float = 0.0

    def record_call_start(self, wait_time: float = 0.0):
        """Record a call starting."""
        self.total_calls += 1
        self.current_concurrent += 1
        self.total_wait_time += wait_time
        if self.total_calls > 0:
            self.avg_wait_time = self.total_wait_time / self.total_calls

        if self.current_concurrent > self.max_concurrent_reached:
            self.max_concurrent_reached = self.current_concurrent

    def record_call_end(self, success: bool):
        """Record a call ending."""
        self.current_concurrent = max(0, self.current_concurrent - 1)
        if success:
            self.successful_calls += 1

    def record_rejected(self):
        """Record a rejected call."""
        self.rejected_calls += 1

    def record_queued(self):
        """Record a queued call."""
        self.queued_calls += 1
        self.current_queue_size += 1

    def record_dequeued(self):
        """Record a dequeued call."""
        self.current_queue_size = max(0, self.current_queue_size - 1)


class Bulkhead:
    """Semaphore-based bulkhead implementation."""

    def __init__(
        self,
        name: str,
        config: Optional[BulkheadConfig] = None,
    ):
        """Initialize bulkhead.

        Args:
            name: Bulkhead name
            config: Configuration
        """
        self.name = name
        self.config = config or BulkheadConfig()
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        self._metrics = BulkheadMetrics()
        self._queue: deque = deque()
        self._queue_events: Dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()
        self._listeners: List[Callable] = []

    @property
    def metrics(self) -> BulkheadMetrics:
        """Get metrics."""
        return self._metrics

    @property
    def available_permits(self) -> int:
        """Get available permits."""
        return self.config.max_concurrent - self._metrics.current_concurrent

    @property
    def queue_size(self) -> int:
        """Get current queue size."""
        return len(self._queue)

    def add_listener(self, callback: Callable):
        """Add event listener.

        Args:
            callback: Callback function(bulkhead, event, data)
        """
        self._listeners.append(callback)

    async def _notify_listeners(self, event: str, data: Any = None):
        """Notify listeners of event."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(self, event, data)
                else:
                    listener(self, event, data)
            except Exception as e:
                logger.warning(
                    "Bulkhead listener error",
                    bulkhead=self.name,
                    error=str(e),
                )

    async def _try_acquire(self) -> bool:
        """Try to acquire a permit without waiting.

        Returns:
            True if permit acquired
        """
        try:
            # Try to acquire without blocking
            return self._semaphore.locked() is False and await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=0.001,
            )
        except asyncio.TimeoutError:
            return False

    async def _acquire_with_timeout(self, timeout: float) -> bool:
        """Acquire permit with timeout.

        Args:
            timeout: Timeout in seconds

        Returns:
            True if permit acquired
        """
        try:
            return await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return False

    async def acquire(self) -> bool:
        """Acquire a permit.

        Returns:
            True if permit acquired

        Raises:
            BulkheadError: If cannot acquire permit
        """
        start_time = datetime.utcnow()

        # Try immediate acquisition
        if await self._try_acquire():
            self._metrics.record_call_start()
            return True

        # Check if we should wait
        if self.config.max_wait_duration > 0:
            acquired = await self._acquire_with_timeout(self.config.max_wait_duration)
            if acquired:
                wait_time = (datetime.utcnow() - start_time).total_seconds()
                self._metrics.record_call_start(wait_time)
                return True

        # Check if we should queue
        if self.config.max_queue_size > 0 and self.queue_size < self.config.max_queue_size:
            return await self._queue_and_wait(start_time)

        # Reject
        self._metrics.record_rejected()
        await self._notify_listeners("rejected")
        raise BulkheadError(
            f"Bulkhead '{self.name}' limit reached",
            bulkhead_name=self.name,
        )

    async def _queue_and_wait(self, start_time: datetime) -> bool:
        """Queue request and wait for permit.

        Args:
            start_time: When request started

        Returns:
            True if permit acquired
        """
        import uuid

        request_id = str(uuid.uuid4())
        event = asyncio.Event()

        async with self._lock:
            self._queue.append(request_id)
            self._queue_events[request_id] = event
            self._metrics.record_queued()

        await self._notify_listeners("queued", {"request_id": request_id})

        try:
            # Wait for event or timeout
            await asyncio.wait_for(event.wait(), timeout=self.config.queue_timeout)

            wait_time = (datetime.utcnow() - start_time).total_seconds()
            self._metrics.record_call_start(wait_time)
            return True

        except asyncio.TimeoutError:
            async with self._lock:
                if request_id in self._queue:
                    self._queue.remove(request_id)
                self._queue_events.pop(request_id, None)
                self._metrics.record_dequeued()

            self._metrics.record_rejected()
            raise BulkheadError(
                f"Bulkhead '{self.name}' queue timeout",
                bulkhead_name=self.name,
            )

    def release(self):
        """Release a permit."""
        self._semaphore.release()
        self._metrics.record_call_end(success=True)

        # Signal next queued request
        asyncio.create_task(self._signal_next())

    async def _signal_next(self):
        """Signal next queued request."""
        async with self._lock:
            if self._queue:
                request_id = self._queue.popleft()
                event = self._queue_events.pop(request_id, None)
                if event:
                    event.set()
                    self._metrics.record_dequeued()

    async def execute(
        self,
        func: Callable[..., T],
        *args,
        **kwargs,
    ) -> T:
        """Execute function with bulkhead protection.

        Args:
            func: Function to execute
            *args: Arguments
            **kwargs: Keyword arguments

        Returns:
            Function result
        """
        await self.acquire()

        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            return result
        finally:
            self.release()

    def get_status(self) -> Dict[str, Any]:
        """Get bulkhead status.

        Returns:
            Status dict
        """
        return {
            "name": self.name,
            "config": {
                "max_concurrent": self.config.max_concurrent,
                "max_wait_duration": self.config.max_wait_duration,
                "max_queue_size": self.config.max_queue_size,
            },
            "metrics": {
                "total_calls": self._metrics.total_calls,
                "successful_calls": self._metrics.successful_calls,
                "rejected_calls": self._metrics.rejected_calls,
                "current_concurrent": self._metrics.current_concurrent,
                "current_queue_size": self._metrics.current_queue_size,
                "available_permits": self.available_permits,
                "avg_wait_time": self._metrics.avg_wait_time,
            },
        }


class AdaptiveBulkhead(Bulkhead):
    """Bulkhead with adaptive concurrency limits."""

    def __init__(
        self,
        name: str,
        config: Optional[BulkheadConfig] = None,
        min_concurrent: int = 1,
        max_concurrent: int = 100,
        target_latency: float = 1.0,
        adjustment_interval: float = 10.0,
    ):
        """Initialize adaptive bulkhead.

        Args:
            name: Bulkhead name
            config: Base configuration
            min_concurrent: Minimum concurrency limit
            max_concurrent: Maximum concurrency limit
            target_latency: Target latency in seconds
            adjustment_interval: Interval for adjustments
        """
        super().__init__(name, config)
        self._min_concurrent = min_concurrent
        self._max_concurrent = max_concurrent
        self._target_latency = target_latency
        self._adjustment_interval = adjustment_interval
        self._latencies: deque = deque(maxlen=100)
        self._adjustment_task: Optional[asyncio.Task] = None

    async def start_adaptation(self):
        """Start adaptive adjustment loop."""
        self._adjustment_task = asyncio.create_task(self._adjustment_loop())

    async def stop_adaptation(self):
        """Stop adaptive adjustment loop."""
        if self._adjustment_task:
            self._adjustment_task.cancel()
            try:
                await self._adjustment_task
            except asyncio.CancelledError:
                pass

    async def _adjustment_loop(self):
        """Adjustment loop for adaptive concurrency."""
        while True:
            await asyncio.sleep(self._adjustment_interval)

            if not self._latencies:
                continue

            avg_latency = sum(self._latencies) / len(self._latencies)

            if avg_latency > self._target_latency * 1.2:
                # Latency too high, decrease concurrency
                new_limit = max(
                    self._min_concurrent,
                    int(self.config.max_concurrent * 0.9),
                )
                await self._adjust_limit(new_limit)
            elif avg_latency < self._target_latency * 0.8:
                # Latency low, increase concurrency
                new_limit = min(
                    self._max_concurrent,
                    int(self.config.max_concurrent * 1.1),
                )
                await self._adjust_limit(new_limit)

    async def _adjust_limit(self, new_limit: int):
        """Adjust concurrency limit.

        Args:
            new_limit: New limit
        """
        if new_limit == self.config.max_concurrent:
            return

        old_limit = self.config.max_concurrent
        self.config.max_concurrent = new_limit

        # Adjust semaphore
        diff = new_limit - old_limit
        if diff > 0:
            for _ in range(diff):
                self._semaphore.release()
        # Note: Can't easily decrease semaphore, relies on natural drain

        logger.info(
            "Adaptive bulkhead adjustment",
            bulkhead=self.name,
            old_limit=old_limit,
            new_limit=new_limit,
        )

        await self._notify_listeners("adjusted", {
            "old_limit": old_limit,
            "new_limit": new_limit,
        })

    async def execute(
        self,
        func: Callable[..., T],
        *args,
        **kwargs,
    ) -> T:
        """Execute with latency tracking."""
        start_time = datetime.utcnow()

        try:
            return await super().execute(func, *args, **kwargs)
        finally:
            latency = (datetime.utcnow() - start_time).total_seconds()
            self._latencies.append(latency)


class BulkheadRegistry:
    """Registry for bulkheads."""

    _instance: Optional["BulkheadRegistry"] = None
    _bulkheads: Dict[str, Bulkhead]

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._bulkheads = {}
        return cls._instance

    def get_or_create(
        self,
        name: str,
        config: Optional[BulkheadConfig] = None,
    ) -> Bulkhead:
        """Get or create a bulkhead.

        Args:
            name: Bulkhead name
            config: Configuration

        Returns:
            Bulkhead instance
        """
        if name not in self._bulkheads:
            self._bulkheads[name] = Bulkhead(name, config)
        return self._bulkheads[name]

    def get(self, name: str) -> Optional[Bulkhead]:
        """Get a bulkhead by name."""
        return self._bulkheads.get(name)

    def list_all(self) -> List[str]:
        """List all bulkhead names."""
        return list(self._bulkheads.keys())

    def get_all_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all bulkheads."""
        return {name: bh.get_status() for name, bh in self._bulkheads.items()}


# Global registry
_registry = BulkheadRegistry()


def get_bulkhead(
    name: str,
    config: Optional[BulkheadConfig] = None,
) -> Bulkhead:
    """Get or create a bulkhead.

    Args:
        name: Bulkhead name
        config: Configuration

    Returns:
        Bulkhead instance
    """
    return _registry.get_or_create(name, config)


def bulkhead(
    name: Optional[str] = None,
    max_concurrent: int = 10,
    max_wait_duration: float = 0.0,
    max_queue_size: int = 0,
    **config_kwargs,
):
    """Decorator to add bulkhead protection.

    Args:
        name: Bulkhead name (defaults to function name)
        max_concurrent: Maximum concurrent executions
        max_wait_duration: Max wait time for permit
        max_queue_size: Max queue size
        **config_kwargs: Additional config options

    Returns:
        Decorated function
    """
    config = BulkheadConfig(
        max_concurrent=max_concurrent,
        max_wait_duration=max_wait_duration,
        max_queue_size=max_queue_size,
        **config_kwargs,
    )

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        bulkhead_name = name or f"{func.__module__}.{func.__name__}"
        bh = get_bulkhead(bulkhead_name, config)

        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            return await bh.execute(func, *args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.get_event_loop().run_until_complete(
                bh.execute(func, *args, **kwargs)
            )

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
