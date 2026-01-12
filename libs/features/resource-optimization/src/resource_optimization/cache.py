"""Distributed Cache - Redis/Memcached integration with multiple strategies and metrics."""

import asyncio
import hashlib
import json
import pickle
import time
import zlib
from abc import ABC, abstractmethod
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

import structlog

from resource_optimization.models import (
    CacheConfig,
    CacheStrategy,
    CacheBackend,
    CacheEntry,
    CacheStats,
)

# Import metrics if available
try:
    from resource_optimization.metrics import (
        get_metrics,
        StandardMetrics,
        counter as metrics_counter,
        gauge as metrics_gauge,
        histogram as metrics_histogram,
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class CacheBackendInterface(ABC):
    """Abstract interface for cache backends."""

    @abstractmethod
    async def get(self, key: str) -> Optional[bytes]:
        """Get value from cache.

        Args:
            key: Cache key

        Returns:
            Cached bytes or None
        """
        pass

    @abstractmethod
    async def set(
        self,
        key: str,
        value: bytes,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Set value in cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl_seconds: TTL in seconds

        Returns:
            True if successful
        """
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete from cache.

        Args:
            key: Cache key

        Returns:
            True if deleted
        """
        pass

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if key exists.

        Args:
            key: Cache key

        Returns:
            True if exists
        """
        pass

    @abstractmethod
    async def clear(self):
        """Clear all cache entries."""
        pass

    @abstractmethod
    async def close(self):
        """Close connection."""
        pass


class MemoryBackend(CacheBackendInterface):
    """In-memory cache backend with LRU eviction and sharded locks (Task 3.2.1)."""

    # Default number of shards for lock distribution
    DEFAULT_NUM_SHARDS = 16

    def __init__(self, max_size: int = 10000, num_shards: int = None):
        """Initialize memory backend.

        Args:
            max_size: Maximum entries
            num_shards: Number of lock shards (default: 16)
        """
        self.max_size = max_size
        self._cache: OrderedDict = OrderedDict()
        self._expiry: Dict[str, datetime] = {}

        # Sharded locks for reduced contention (Task 3.2.1)
        self._num_shards = num_shards or self.DEFAULT_NUM_SHARDS
        self._locks = [asyncio.Lock() for _ in range(self._num_shards)]
        # Global lock for operations that need full consistency (like clear)
        self._global_lock = asyncio.Lock()

    def _get_shard_lock(self, key: str) -> asyncio.Lock:
        """Get lock for a specific key based on hash (Task 3.2.1).

        Args:
            key: Cache key

        Returns:
            Lock for this key's shard
        """
        shard_index = hash(key) % self._num_shards
        return self._locks[shard_index]

    async def get(self, key: str) -> Optional[bytes]:
        lock = self._get_shard_lock(key)
        async with lock:
            # Check expiry
            if key in self._expiry:
                if datetime.utcnow() > self._expiry[key]:
                    del self._cache[key]
                    del self._expiry[key]
                    return None

            if key not in self._cache:
                return None

            # Move to end (LRU)
            self._cache.move_to_end(key)
            return self._cache[key]

    async def set(
        self,
        key: str,
        value: bytes,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        lock = self._get_shard_lock(key)
        async with lock:
            # Evict if at capacity (simplified - may slightly exceed max_size)
            while len(self._cache) >= self.max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                self._expiry.pop(oldest_key, None)

            self._cache[key] = value
            self._cache.move_to_end(key)

            if ttl_seconds:
                self._expiry[key] = datetime.utcnow() + timedelta(seconds=ttl_seconds)
            elif key in self._expiry:
                del self._expiry[key]

            return True

    async def delete(self, key: str) -> bool:
        lock = self._get_shard_lock(key)
        async with lock:
            if key in self._cache:
                del self._cache[key]
                self._expiry.pop(key, None)
                return True
            return False

    async def exists(self, key: str) -> bool:
        lock = self._get_shard_lock(key)
        async with lock:
            if key not in self._cache:
                return False

            if key in self._expiry and datetime.utcnow() > self._expiry[key]:
                del self._cache[key]
                del self._expiry[key]
                return False

            return True

    async def clear(self):
        # Use global lock for full consistency
        async with self._global_lock:
            self._cache.clear()
            self._expiry.clear()

    async def close(self):
        await self.clear()


class RedisBackend(CacheBackendInterface):
    """Redis cache backend."""

    def __init__(
        self,
        url: str = "redis://localhost:6379",
        prefix: str = "cache:",
        db: int = 0,
    ):
        """Initialize Redis backend.

        Args:
            url: Redis URL
            prefix: Key prefix
            db: Database number
        """
        self.url = url
        self.prefix = prefix
        self.db = db
        self._client = None

    async def _get_client(self):
        """Get or create Redis client."""
        if self._client is None:
            try:
                import redis.asyncio as redis
                self._client = redis.from_url(
                    self.url,
                    db=self.db,
                    decode_responses=False,
                )
            except ImportError:
                raise ImportError("redis package required: pip install redis")
        return self._client

    def _make_key(self, key: str) -> str:
        """Make prefixed key."""
        return f"{self.prefix}{key}"

    async def get(self, key: str) -> Optional[bytes]:
        client = await self._get_client()
        result = await client.get(self._make_key(key))
        return result

    async def set(
        self,
        key: str,
        value: bytes,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        client = await self._get_client()
        if ttl_seconds:
            await client.setex(self._make_key(key), ttl_seconds, value)
        else:
            await client.set(self._make_key(key), value)
        return True

    async def delete(self, key: str) -> bool:
        client = await self._get_client()
        result = await client.delete(self._make_key(key))
        return result > 0

    async def exists(self, key: str) -> bool:
        client = await self._get_client()
        return await client.exists(self._make_key(key)) > 0

    async def clear(self):
        client = await self._get_client()
        pattern = f"{self.prefix}*"
        cursor = 0
        while True:
            cursor, keys = await client.scan(cursor, match=pattern, count=100)
            if keys:
                await client.delete(*keys)
            if cursor == 0:
                break

    async def close(self):
        if self._client:
            await self._client.close()
            self._client = None


class MemcachedBackend(CacheBackendInterface):
    """Memcached cache backend."""

    def __init__(
        self,
        servers: List[str] = None,
        prefix: str = "cache:",
    ):
        """Initialize Memcached backend.

        Args:
            servers: List of server addresses
            prefix: Key prefix
        """
        self.servers = servers or ["localhost:11211"]
        self.prefix = prefix
        self._client = None

    def _get_client(self):
        """Get or create Memcached client."""
        if self._client is None:
            try:
                from pymemcache.client.hash import HashClient
                self._client = HashClient(
                    [(s.split(":")[0], int(s.split(":")[1])) for s in self.servers]
                )
            except ImportError:
                raise ImportError("pymemcache package required: pip install pymemcache")
        return self._client

    def _make_key(self, key: str) -> str:
        """Make prefixed key."""
        return f"{self.prefix}{key}"

    async def get(self, key: str) -> Optional[bytes]:
        client = self._get_client()
        result = client.get(self._make_key(key))
        return result

    async def set(
        self,
        key: str,
        value: bytes,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        client = self._get_client()
        client.set(self._make_key(key), value, expire=ttl_seconds or 0)
        return True

    async def delete(self, key: str) -> bool:
        client = self._get_client()
        return client.delete(self._make_key(key))

    async def exists(self, key: str) -> bool:
        client = self._get_client()
        return client.get(self._make_key(key)) is not None

    async def clear(self):
        client = self._get_client()
        client.flush_all()

    async def close(self):
        if self._client:
            self._client.close()
            self._client = None


class Cache:
    """High-level cache interface with serialization, stats, and Prometheus metrics."""

    def __init__(self, config: Optional[CacheConfig] = None):
        """Initialize cache.

        Args:
            config: Cache configuration
        """
        self.config = config or CacheConfig()
        self._backend: Optional[CacheBackendInterface] = None
        self._entries: Dict[str, CacheEntry] = {}

        # Cache name for metrics labels
        self.name = config.redis_prefix.rstrip(':') if config and config.redis_prefix else "default"

        # Stats
        self._stats = CacheStats(max_size=self.config.max_size)

    def _record_hit(self):
        """Record cache hit metric."""
        self._stats.hits += 1
        if METRICS_AVAILABLE:
            metrics_counter(StandardMetrics.CACHE_HITS, 1, {"cache": self.name})

    def _record_miss(self):
        """Record cache miss metric."""
        self._stats.misses += 1
        if METRICS_AVAILABLE:
            metrics_counter(StandardMetrics.CACHE_MISSES, 1, {"cache": self.name})

    def _record_latency(self, operation: str, duration: float):
        """Record cache operation latency."""
        if METRICS_AVAILABLE:
            metrics_histogram(
                "cache_operation_seconds",
                duration,
                {"cache": self.name, "operation": operation}
            )

    def _update_size_metrics(self):
        """Update cache size gauge."""
        if METRICS_AVAILABLE:
            metrics_gauge(StandardMetrics.CACHE_SIZE, self._stats.size, {"cache": self.name})
            metrics_gauge("cache_bytes_used", self._stats.bytes_used, {"cache": self.name})
            if self._stats.hits + self._stats.misses > 0:
                hit_rate = self._stats.hits / (self._stats.hits + self._stats.misses)
                metrics_gauge("cache_hit_rate", hit_rate, {"cache": self.name})

    async def initialize(self):
        """Initialize cache backend."""
        if self.config.backend == CacheBackend.REDIS:
            self._backend = RedisBackend(
                url=self.config.redis_url or "redis://localhost:6379",
                prefix=self.config.redis_prefix,
                db=self.config.redis_db,
            )
        elif self.config.backend == CacheBackend.MEMCACHED:
            self._backend = MemcachedBackend(
                servers=self.config.memcached_servers,
            )
        else:
            self._backend = MemoryBackend(max_size=self.config.max_size)

        logger.info(
            f"Cache initialized",
            backend=self.config.backend.value,
            strategy=self.config.strategy.value,
        )

    async def close(self):
        """Close cache."""
        if self._backend:
            await self._backend.close()

    async def get(
        self,
        key: str,
        default: T = None,
    ) -> Optional[T]:
        """Get value from cache.

        Args:
            key: Cache key
            default: Default value if not found

        Returns:
            Cached value or default
        """
        if not self._backend:
            await self.initialize()

        cache_key = self._make_key(key)
        start_time = time.perf_counter()

        try:
            data = await self._backend.get(cache_key)
            duration = time.perf_counter() - start_time

            if data is None:
                self._record_miss()
                self._record_latency("get", duration)
                return default

            value = self._deserialize(data)
            self._record_hit()
            self._record_latency("get", duration)

            # Update entry stats
            if cache_key in self._entries:
                entry = self._entries[cache_key]
                entry.last_accessed_at = datetime.utcnow()
                entry.access_count += 1

            return value

        except Exception as e:
            logger.error(f"Cache get error: {e}")
            self._record_miss()
            return default

    async def set(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Set value in cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl_seconds: TTL in seconds

        Returns:
            True if successful
        """
        if not self._backend:
            await self.initialize()

        cache_key = self._make_key(key)
        ttl = ttl_seconds or self.config.default_ttl_seconds
        start_time = time.perf_counter()

        try:
            data = self._serialize(value)

            # Compress if needed
            if self.config.enable_compression:
                if len(data) > self.config.compression_threshold_bytes:
                    data = zlib.compress(data)

            success = await self._backend.set(cache_key, data, ttl)
            duration = time.perf_counter() - start_time

            if success:
                self._stats.sets += 1
                self._stats.bytes_used += len(data)
                self._stats.size += 1

                # Track entry
                expires_at = datetime.utcnow() + timedelta(seconds=ttl) if ttl else None
                self._entries[cache_key] = CacheEntry(
                    key=cache_key,
                    size_bytes=len(data),
                    expires_at=expires_at,
                )

                # Update metrics
                self._record_latency("set", duration)
                self._update_size_metrics()

            return success

        except Exception as e:
            logger.error(f"Cache set error: {e}")
            return False

    async def delete(self, key: str) -> bool:
        """Delete from cache.

        Args:
            key: Cache key

        Returns:
            True if deleted
        """
        if not self._backend:
            return False

        cache_key = self._make_key(key)

        try:
            success = await self._backend.delete(cache_key)
            if success:
                self._stats.deletes += 1
                self._stats.size -= 1
                entry = self._entries.pop(cache_key, None)
                if entry:
                    self._stats.bytes_used -= entry.size_bytes
            return success

        except Exception as e:
            logger.error(f"Cache delete error: {e}")
            return False

    async def exists(self, key: str) -> bool:
        """Check if key exists.

        Args:
            key: Cache key

        Returns:
            True if exists
        """
        if not self._backend:
            return False

        cache_key = self._make_key(key)
        return await self._backend.exists(cache_key)

    async def clear(self):
        """Clear all cache entries."""
        if self._backend:
            await self._backend.clear()
            self._entries.clear()
            self._stats = CacheStats(max_size=self.config.max_size)

    async def get_or_set(
        self,
        key: str,
        factory: Callable[[], T],
        ttl_seconds: Optional[int] = None,
    ) -> T:
        """Get from cache or compute and cache.

        Args:
            key: Cache key
            factory: Factory function to compute value
            ttl_seconds: TTL in seconds

        Returns:
            Cached or computed value
        """
        value = await self.get(key)
        if value is not None:
            return value

        # Compute value
        if asyncio.iscoroutinefunction(factory):
            value = await factory()
        else:
            value = factory()

        await self.set(key, value, ttl_seconds)
        return value

    async def mget(self, keys: List[str]) -> Dict[str, Any]:
        """Get multiple values.

        Args:
            keys: List of cache keys

        Returns:
            Dict of key -> value
        """
        result = {}
        for key in keys:
            value = await self.get(key)
            if value is not None:
                result[key] = value
        return result

    async def mset(
        self,
        items: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
    ) -> int:
        """Set multiple values.

        Args:
            items: Dict of key -> value
            ttl_seconds: TTL in seconds

        Returns:
            Number of items set
        """
        count = 0
        for key, value in items.items():
            if await self.set(key, value, ttl_seconds):
                count += 1
        return count

    def _make_key(self, key: str) -> str:
        """Make cache key.

        Args:
            key: Raw key

        Returns:
            Cache key
        """
        # Hash long keys
        if len(key) > 200:
            return hashlib.sha256(key.encode()).hexdigest()
        return key

    def _serialize(self, value: Any) -> bytes:
        """Serialize value to bytes.

        Args:
            value: Value to serialize

        Returns:
            Serialized bytes
        """
        try:
            return json.dumps(value).encode("utf-8")
        except (TypeError, ValueError):
            return pickle.dumps(value)

    def _deserialize(self, data: bytes) -> Any:
        """Deserialize bytes to value.

        Args:
            data: Serialized bytes

        Returns:
            Deserialized value
        """
        # Try to decompress
        try:
            data = zlib.decompress(data)
        except zlib.error:
            pass

        # Try JSON first
        try:
            return json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return pickle.loads(data)

    def get_stats(self) -> CacheStats:
        """Get cache statistics.

        Returns:
            Cache statistics
        """
        return self._stats


class CacheDecorator:
    """Decorator for caching function results."""

    def __init__(
        self,
        cache: Cache,
        ttl_seconds: Optional[int] = None,
        key_prefix: str = "",
    ):
        """Initialize cache decorator.

        Args:
            cache: Cache instance
            ttl_seconds: Default TTL
            key_prefix: Key prefix
        """
        self.cache = cache
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix

    def __call__(self, func: Callable) -> Callable:
        """Decorate a function.

        Args:
            func: Function to decorate

        Returns:
            Decorated function
        """
        async def wrapper(*args, **kwargs):
            # Build cache key
            key_parts = [self.key_prefix, func.__name__]
            key_parts.extend(str(arg) for arg in args)
            key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
            cache_key = ":".join(key_parts)

            # Try cache
            result = await self.cache.get(cache_key)
            if result is not None:
                return result

            # Compute
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            # Cache result
            await self.cache.set(cache_key, result, self.ttl_seconds)
            return result

        return wrapper


def cached(
    ttl_seconds: Optional[int] = None,
    key_prefix: str = "",
):
    """Decorator factory for caching function results.

    Args:
        ttl_seconds: TTL in seconds
        key_prefix: Cache key prefix

    Returns:
        Decorator
    """
    def decorator(func: Callable) -> Callable:
        _cache: Optional[Cache] = None

        async def wrapper(*args, **kwargs):
            nonlocal _cache
            if _cache is None:
                _cache = get_cache()

            # Build cache key
            key_parts = [key_prefix, func.__module__, func.__name__]
            key_parts.extend(str(arg) for arg in args)
            key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
            cache_key = ":".join(filter(None, key_parts))

            return await _cache.get_or_set(
                cache_key,
                lambda: func(*args, **kwargs) if not asyncio.iscoroutinefunction(func)
                else func(*args, **kwargs),
                ttl_seconds,
            )

        return wrapper

    return decorator


class MultiLevelCache:
    """Multi-level cache (L1 memory + L2 distributed)."""

    def __init__(
        self,
        l1_config: Optional[CacheConfig] = None,
        l2_config: Optional[CacheConfig] = None,
    ):
        """Initialize multi-level cache.

        Args:
            l1_config: L1 (memory) config
            l2_config: L2 (distributed) config
        """
        l1_config = l1_config or CacheConfig(
            backend=CacheBackend.MEMORY,
            max_size=1000,
            default_ttl_seconds=300,
        )
        l2_config = l2_config or CacheConfig(
            backend=CacheBackend.REDIS,
            default_ttl_seconds=3600,
        )

        self._l1 = Cache(l1_config)
        self._l2 = Cache(l2_config)

    async def initialize(self):
        """Initialize both cache levels."""
        await self._l1.initialize()
        await self._l2.initialize()

    async def close(self):
        """Close both cache levels."""
        await self._l1.close()
        await self._l2.close()

    async def get(self, key: str, default: T = None) -> Optional[T]:
        """Get from cache (L1 first, then L2).

        Args:
            key: Cache key
            default: Default value

        Returns:
            Cached value or default
        """
        # Try L1
        value = await self._l1.get(key)
        if value is not None:
            return value

        # Try L2
        value = await self._l2.get(key)
        if value is not None:
            # Promote to L1
            await self._l1.set(key, value)
            return value

        return default

    async def set(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Set in both cache levels.

        Args:
            key: Cache key
            value: Value to cache
            ttl_seconds: TTL in seconds

        Returns:
            True if successful
        """
        l1_ok = await self._l1.set(key, value, ttl_seconds)
        l2_ok = await self._l2.set(key, value, ttl_seconds)
        return l1_ok and l2_ok

    async def delete(self, key: str) -> bool:
        """Delete from both levels.

        Args:
            key: Cache key

        Returns:
            True if deleted from either level
        """
        l1_ok = await self._l1.delete(key)
        l2_ok = await self._l2.delete(key)
        return l1_ok or l2_ok

    async def clear(self):
        """Clear both levels."""
        await self._l1.clear()
        await self._l2.clear()

    def get_stats(self) -> Dict[str, CacheStats]:
        """Get stats for both levels.

        Returns:
            Dict of level -> stats
        """
        return {
            "l1": self._l1.get_stats(),
            "l2": self._l2.get_stats(),
        }


# Global cache instance
_default_cache: Optional[Cache] = None


def get_cache() -> Cache:
    """Get the global cache.

    Returns:
        Cache instance
    """
    global _default_cache
    if _default_cache is None:
        _default_cache = Cache()
    return _default_cache


async def cache_get(key: str, default: T = None) -> Optional[T]:
    """Get from global cache.

    Args:
        key: Cache key
        default: Default value

    Returns:
        Cached value or default
    """
    cache = get_cache()
    return await cache.get(key, default)


async def cache_set(
    key: str,
    value: Any,
    ttl_seconds: Optional[int] = None,
) -> bool:
    """Set in global cache.

    Args:
        key: Cache key
        value: Value to cache
        ttl_seconds: TTL in seconds

    Returns:
        True if successful
    """
    cache = get_cache()
    return await cache.set(key, value, ttl_seconds)


def reset_cache() -> None:
    """Reset the global cache for test isolation."""
    global _default_cache
    _default_cache = None
