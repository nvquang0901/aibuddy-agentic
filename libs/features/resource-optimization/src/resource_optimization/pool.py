"""Resource Pool - Generic pooling for objects, threads, buffers."""

import asyncio
from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

import structlog

from resource_optimization.models import (
    PoolConfig,
    PoolStrategy,
    PooledResource,
    PoolStats,
)

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class ResourceFactory(ABC, Generic[T]):
    """Factory for creating pooled resources."""

    @abstractmethod
    async def create(self) -> T:
        """Create a new resource.

        Returns:
            New resource instance
        """
        pass

    @abstractmethod
    async def destroy(self, resource: T):
        """Destroy a resource.

        Args:
            resource: Resource to destroy
        """
        pass

    @abstractmethod
    async def validate(self, resource: T) -> bool:
        """Validate a resource is healthy.

        Args:
            resource: Resource to validate

        Returns:
            True if healthy
        """
        pass

    async def reset(self, resource: T) -> T:
        """Reset a resource for reuse.

        Args:
            resource: Resource to reset

        Returns:
            Reset resource
        """
        return resource


class ResourcePool(Generic[T]):
    """Generic resource pool with configurable strategies."""

    def __init__(
        self,
        factory: ResourceFactory[T],
        config: Optional[PoolConfig] = None,
    ):
        """Initialize resource pool.

        Args:
            factory: Resource factory
            config: Pool configuration
        """
        self.factory = factory
        self.config = config or PoolConfig(name="default")

        self._available: deque = deque()
        self._in_use: Dict[str, tuple] = {}  # id -> (resource, PooledResource)
        self._all_resources: Dict[str, PooledResource] = {}

        self._lock = asyncio.Lock()
        self._available_event = asyncio.Event()
        self._closed = False

        # Stats
        self._total_acquisitions = 0
        self._total_releases = 0
        self._total_timeouts = 0
        self._total_created = 0
        self._total_destroyed = 0
        self._wait_times: List[float] = []
        self._use_times: List[float] = []

        # Health check task
        self._health_check_task: Optional[asyncio.Task] = None

    async def initialize(self):
        """Initialize pool with initial resources."""
        if self.config.pre_create:
            for _ in range(self.config.initial_size):
                await self._create_resource()

        if self.config.enable_health_check:
            self._health_check_task = asyncio.create_task(self._health_check_loop())

        logger.info(
            f"Pool initialized: {self.config.name}",
            initial_size=self.config.initial_size,
            max_size=self.config.max_size,
        )

    async def close(self):
        """Close pool and destroy all resources."""
        self._closed = True

        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass

        # Destroy all resources
        async with self._lock:
            while self._available:
                resource_id, resource = self._available.popleft()
                await self._destroy_resource(resource_id, resource)

            for resource_id, (resource, _) in list(self._in_use.items()):
                await self._destroy_resource(resource_id, resource)
                del self._in_use[resource_id]

        logger.info(f"Pool closed: {self.config.name}")

    async def acquire(self, timeout: Optional[float] = None) -> T:
        """Acquire a resource from the pool.

        Args:
            timeout: Timeout in seconds (None = use config)

        Returns:
            Resource instance

        Raises:
            TimeoutError: If timeout exceeded
            RuntimeError: If pool is closed
        """
        if self._closed:
            raise RuntimeError("Pool is closed")

        timeout = timeout or self.config.acquire_timeout_seconds
        start_time = datetime.utcnow()

        async with self._lock:
            # Try to get available resource
            resource = await self._get_available_resource()
            if resource:
                self._record_acquisition(start_time)
                return resource

            # Try to create new resource if under max
            total = len(self._all_resources)
            if total < self.config.max_size:
                resource = await self._create_and_acquire()
                if resource:
                    self._record_acquisition(start_time)
                    return resource

        # Wait for available resource
        try:
            while True:
                elapsed = (datetime.utcnow() - start_time).total_seconds()
                remaining = timeout - elapsed
                if remaining <= 0:
                    break

                self._available_event.clear()
                try:
                    await asyncio.wait_for(
                        self._available_event.wait(),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    break

                async with self._lock:
                    resource = await self._get_available_resource()
                    if resource:
                        self._record_acquisition(start_time)
                        return resource

        except asyncio.CancelledError:
            raise

        self._total_timeouts += 1
        raise TimeoutError(f"Timeout acquiring resource from pool: {self.config.name}")

    async def release(self, resource: T):
        """Release a resource back to the pool.

        Args:
            resource: Resource to release
        """
        if self._closed:
            return

        async with self._lock:
            # Find resource ID
            resource_id = None
            for rid, (r, _) in self._in_use.items():
                if r is resource:
                    resource_id = rid
                    break

            if not resource_id:
                logger.warning("Releasing unknown resource")
                return

            _, pooled = self._in_use.pop(resource_id)

            # Record use time
            if pooled.last_used_at:
                use_time = (datetime.utcnow() - pooled.last_used_at).total_seconds() * 1000
                self._use_times.append(use_time)
                if len(self._use_times) > 1000:
                    self._use_times = self._use_times[-1000:]

            pooled.use_count += 1
            pooled.is_in_use = False
            pooled.last_used_at = datetime.utcnow()
            self._total_releases += 1

            # Check if resource should be destroyed
            if await self._should_destroy(pooled, resource):
                await self._destroy_resource(resource_id, resource)
            else:
                # Reset and return to pool
                try:
                    resource = await self.factory.reset(resource)
                    self._available.append((resource_id, resource))
                    self._available_event.set()
                except Exception as e:
                    logger.error(f"Failed to reset resource: {e}")
                    await self._destroy_resource(resource_id, resource)

    async def _get_available_resource(self) -> Optional[T]:
        """Get an available resource based on strategy.

        Returns:
            Resource or None
        """
        while self._available:
            if self.config.strategy == PoolStrategy.LIFO:
                resource_id, resource = self._available.pop()
            else:  # FIFO, ROUND_ROBIN, LEAST_USED
                resource_id, resource = self._available.popleft()

            pooled = self._all_resources.get(resource_id)
            if not pooled:
                continue

            # Validate resource
            try:
                if await self.factory.validate(resource):
                    pooled.is_in_use = True
                    pooled.last_used_at = datetime.utcnow()
                    self._in_use[resource_id] = (resource, pooled)
                    return resource
            except Exception as e:
                logger.warning(f"Resource validation failed: {e}")

            # Invalid resource, destroy it
            await self._destroy_resource(resource_id, resource)

        return None

    async def _create_and_acquire(self) -> Optional[T]:
        """Create a new resource and acquire it.

        Returns:
            Resource or None
        """
        try:
            resource = await self.factory.create()
            pooled = PooledResource(
                is_in_use=True,
                last_used_at=datetime.utcnow(),
            )
            self._all_resources[pooled.id] = pooled
            self._in_use[pooled.id] = (resource, pooled)
            self._total_created += 1
            return resource
        except Exception as e:
            logger.error(f"Failed to create resource: {e}")
            return None

    async def _create_resource(self):
        """Create a new resource and add to pool."""
        try:
            resource = await self.factory.create()
            pooled = PooledResource()
            self._all_resources[pooled.id] = pooled
            self._available.append((pooled.id, resource))
            self._total_created += 1
            logger.debug(f"Created resource: {pooled.id}")
        except Exception as e:
            logger.error(f"Failed to create resource: {e}")

    async def _destroy_resource(self, resource_id: str, resource: T):
        """Destroy a resource.

        Args:
            resource_id: Resource ID
            resource: Resource instance
        """
        try:
            await self.factory.destroy(resource)
            self._all_resources.pop(resource_id, None)
            self._total_destroyed += 1
            logger.debug(f"Destroyed resource: {resource_id}")
        except Exception as e:
            logger.error(f"Failed to destroy resource: {e}")

    async def _should_destroy(self, pooled: PooledResource, resource: T) -> bool:
        """Check if resource should be destroyed.

        Args:
            pooled: Pooled resource metadata
            resource: Resource instance

        Returns:
            True if should destroy
        """
        now = datetime.utcnow()

        # Check max lifetime
        lifetime = (now - pooled.created_at).total_seconds()
        if lifetime > self.config.max_lifetime_seconds:
            return True

        # Check idle time
        if pooled.last_used_at:
            idle_time = (now - pooled.last_used_at).total_seconds()
            if idle_time > self.config.max_idle_seconds:
                # Keep minimum pool size
                if len(self._all_resources) > self.config.min_size:
                    return True

        # Check health
        if not pooled.is_healthy:
            return True

        return False

    async def _health_check_loop(self):
        """Periodic health check loop."""
        while not self._closed:
            try:
                await asyncio.sleep(self.config.health_check_interval_seconds)
                await self._run_health_checks()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check error: {e}")

    async def _run_health_checks(self):
        """Run health checks on available resources."""
        async with self._lock:
            to_check = list(self._available)

        for resource_id, resource in to_check:
            pooled = self._all_resources.get(resource_id)
            if not pooled:
                continue

            try:
                is_healthy = await self.factory.validate(resource)
                pooled.is_healthy = is_healthy
                pooled.last_health_check = datetime.utcnow()

                if not is_healthy:
                    async with self._lock:
                        # Remove from available
                        self._available = deque(
                            (rid, r) for rid, r in self._available
                            if rid != resource_id
                        )
                        await self._destroy_resource(resource_id, resource)

            except Exception as e:
                logger.warning(f"Health check failed for {resource_id}: {e}")
                pooled.is_healthy = False

    def _record_acquisition(self, start_time: datetime):
        """Record acquisition metrics.

        Args:
            start_time: Acquisition start time
        """
        self._total_acquisitions += 1
        wait_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        self._wait_times.append(wait_time)
        if len(self._wait_times) > 1000:
            self._wait_times = self._wait_times[-1000:]

    def get_stats(self) -> PoolStats:
        """Get pool statistics.

        Returns:
            Pool statistics
        """
        return PoolStats(
            pool_name=self.config.name,
            total_size=len(self._all_resources),
            available=len(self._available),
            in_use=len(self._in_use),
            total_acquisitions=self._total_acquisitions,
            total_releases=self._total_releases,
            total_timeouts=self._total_timeouts,
            total_created=self._total_created,
            total_destroyed=self._total_destroyed,
            avg_wait_time_ms=sum(self._wait_times) / len(self._wait_times) if self._wait_times else 0,
            avg_use_time_ms=sum(self._use_times) / len(self._use_times) if self._use_times else 0,
        )

    @property
    def size(self) -> int:
        return len(self._all_resources)

    @property
    def available_count(self) -> int:
        return len(self._available)

    @property
    def in_use_count(self) -> int:
        return len(self._in_use)


class ObjectPool(ResourcePool[T]):
    """Object pool with simple factory."""

    def __init__(
        self,
        create_func: Callable[[], T],
        destroy_func: Optional[Callable[[T], None]] = None,
        validate_func: Optional[Callable[[T], bool]] = None,
        reset_func: Optional[Callable[[T], T]] = None,
        config: Optional[PoolConfig] = None,
    ):
        """Initialize object pool.

        Args:
            create_func: Function to create objects
            destroy_func: Function to destroy objects
            validate_func: Function to validate objects
            reset_func: Function to reset objects
            config: Pool configuration
        """
        factory = _SimpleFactory(
            create_func=create_func,
            destroy_func=destroy_func,
            validate_func=validate_func,
            reset_func=reset_func,
        )
        super().__init__(factory, config)


class _SimpleFactory(ResourceFactory[T]):
    """Simple factory using callables."""

    def __init__(
        self,
        create_func: Callable[[], T],
        destroy_func: Optional[Callable[[T], None]] = None,
        validate_func: Optional[Callable[[T], bool]] = None,
        reset_func: Optional[Callable[[T], T]] = None,
    ):
        self._create = create_func
        self._destroy = destroy_func
        self._validate = validate_func
        self._reset = reset_func

    async def create(self) -> T:
        if asyncio.iscoroutinefunction(self._create):
            return await self._create()
        return self._create()

    async def destroy(self, resource: T):
        if self._destroy:
            if asyncio.iscoroutinefunction(self._destroy):
                await self._destroy(resource)
            else:
                self._destroy(resource)

    async def validate(self, resource: T) -> bool:
        if self._validate:
            if asyncio.iscoroutinefunction(self._validate):
                return await self._validate(resource)
            return self._validate(resource)
        return True

    async def reset(self, resource: T) -> T:
        if self._reset:
            if asyncio.iscoroutinefunction(self._reset):
                return await self._reset(resource)
            return self._reset(resource)
        return resource


class ThreadPool:
    """Thread pool wrapper with resource management."""

    def __init__(
        self,
        max_workers: int = 10,
        thread_name_prefix: str = "pool",
    ):
        """Initialize thread pool.

        Args:
            max_workers: Maximum worker threads
            thread_name_prefix: Thread name prefix
        """
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=thread_name_prefix,
        )
        self._submitted = 0
        self._completed = 0
        self._failed = 0

    async def submit(self, func: Callable, *args, **kwargs) -> Any:
        """Submit a function to execute in thread pool.

        Args:
            func: Function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Function result
        """
        loop = asyncio.get_event_loop()
        self._submitted += 1

        try:
            result = await loop.run_in_executor(
                self._executor,
                lambda: func(*args, **kwargs),
            )
            self._completed += 1
            return result
        except Exception as e:
            self._failed += 1
            raise

    def shutdown(self, wait: bool = True):
        """Shutdown thread pool.

        Args:
            wait: Wait for pending tasks
        """
        self._executor.shutdown(wait=wait)

    def get_stats(self) -> Dict[str, Any]:
        """Get thread pool stats.

        Returns:
            Stats dict
        """
        return {
            "max_workers": self.max_workers,
            "submitted": self._submitted,
            "completed": self._completed,
            "failed": self._failed,
            "pending": self._submitted - self._completed - self._failed,
        }


class BufferPool:
    """Pool of reusable byte buffers."""

    def __init__(
        self,
        buffer_size: int = 4096,
        pool_size: int = 100,
    ):
        """Initialize buffer pool.

        Args:
            buffer_size: Size of each buffer
            pool_size: Maximum pool size
        """
        self.buffer_size = buffer_size
        self.pool_size = pool_size
        self._available: deque = deque()
        self._total_created = 0
        self._total_reused = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> bytearray:
        """Acquire a buffer.

        Returns:
            Byte buffer
        """
        async with self._lock:
            if self._available:
                self._total_reused += 1
                buffer = self._available.popleft()
                # Clear buffer
                for i in range(len(buffer)):
                    buffer[i] = 0
                return buffer

        self._total_created += 1
        return bytearray(self.buffer_size)

    async def release(self, buffer: bytearray):
        """Release a buffer back to pool.

        Args:
            buffer: Buffer to release
        """
        async with self._lock:
            if len(self._available) < self.pool_size:
                self._available.append(buffer)

    def get_stats(self) -> Dict[str, Any]:
        """Get buffer pool stats.

        Returns:
            Stats dict
        """
        return {
            "buffer_size": self.buffer_size,
            "pool_size": self.pool_size,
            "available": len(self._available),
            "total_created": self._total_created,
            "total_reused": self._total_reused,
            "reuse_rate": self._total_reused / (self._total_created + self._total_reused)
            if (self._total_created + self._total_reused) > 0 else 0,
        }


# Pool registry
_pools: Dict[str, ResourcePool] = {}


def register_pool(name: str, pool: ResourcePool):
    """Register a pool.

    Args:
        name: Pool name
        pool: Pool instance
    """
    _pools[name] = pool


def get_pool(name: str) -> Optional[ResourcePool]:
    """Get a registered pool.

    Args:
        name: Pool name

    Returns:
        Pool or None
    """
    return _pools.get(name)


def list_pools() -> List[str]:
    """List registered pool names.

    Returns:
        List of pool names
    """
    return list(_pools.keys())


async def close_all_pools():
    """Close all registered pools."""
    for name, pool in _pools.items():
        try:
            await pool.close()
        except Exception as e:
            logger.error(f"Error closing pool {name}: {e}")
    _pools.clear()
