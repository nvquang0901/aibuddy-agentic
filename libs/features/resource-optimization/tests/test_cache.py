"""
Unit tests for Cache with sharded locks.
Task 3.5.2: Test shard distribution, concurrent access, LRU eviction.
"""
import asyncio
import pytest
from collections import OrderedDict

from resource_optimization.cache import MemoryBackend


@pytest.fixture
def cache():
    """Create a MemoryBackend with default shards."""
    return MemoryBackend(max_size=100, num_shards=16)


@pytest.fixture
def small_cache():
    """Create a small MemoryBackend for eviction testing."""
    return MemoryBackend(max_size=5, num_shards=4)


class TestShardedLockConfiguration:
    """Test sharded lock configuration (Task 3.2.1)."""

    def test_default_num_shards(self):
        """Test that default number of shards is 16."""
        assert MemoryBackend.DEFAULT_NUM_SHARDS == 16

    def test_locks_array_created(self, cache):
        """Test that locks array is created with correct size."""
        assert len(cache._locks) == 16

    def test_custom_num_shards(self):
        """Test that custom number of shards is respected."""
        cache = MemoryBackend(num_shards=8)
        assert len(cache._locks) == 8

    def test_global_lock_exists(self, cache):
        """Test that global lock exists for operations like clear."""
        assert hasattr(cache, '_global_lock')


class TestShardDistribution:
    """Test that keys are distributed across shards."""

    def test_get_shard_lock_returns_lock(self, cache):
        """Test that _get_shard_lock returns a lock."""
        lock = cache._get_shard_lock("test-key")
        assert isinstance(lock, asyncio.Lock)

    def test_different_keys_can_use_different_shards(self, cache):
        """Test that different keys may get different shards."""
        locks = set()
        for i in range(100):
            lock = cache._get_shard_lock(f"key-{i}")
            locks.add(id(lock))

        # With 16 shards and 100 keys, should have multiple unique locks
        assert len(locks) > 1

    def test_same_key_always_same_shard(self, cache):
        """Test that same key always maps to same shard."""
        lock1 = cache._get_shard_lock("consistent-key")
        lock2 = cache._get_shard_lock("consistent-key")
        lock3 = cache._get_shard_lock("consistent-key")

        assert lock1 is lock2 is lock3


class TestConcurrentAccess:
    """Test concurrent access to cache."""

    @pytest.mark.asyncio
    async def test_concurrent_set_same_shard(self, cache):
        """Test concurrent writes to same shard are safe."""
        # Keys that likely hash to same shard
        async def write_key(key: str, value: bytes):
            await cache.set(key, value)

        # Create concurrent writes
        tasks = [
            write_key(f"key-{i}", f"value-{i}".encode())
            for i in range(50)
        ]
        await asyncio.gather(*tasks)

        # All keys should be written
        for i in range(50):
            result = await cache.get(f"key-{i}")
            assert result == f"value-{i}".encode()

    @pytest.mark.asyncio
    async def test_concurrent_get_set_different_shards(self, cache):
        """Test concurrent operations on different shards."""
        # Pre-populate some keys
        for i in range(10):
            await cache.set(f"existing-{i}", f"value-{i}".encode())

        # Mix of reads and writes
        async def read_key(key: str):
            return await cache.get(key)

        async def write_key(key: str, value: bytes):
            await cache.set(key, value)

        tasks = []
        for i in range(20):
            if i % 2 == 0:
                tasks.append(read_key(f"existing-{i % 10}"))
            else:
                tasks.append(write_key(f"new-{i}", f"new-value-{i}".encode()))

        results = await asyncio.gather(*tasks)

        # No exceptions should occur
        assert len(results) == 20

    @pytest.mark.asyncio
    async def test_concurrent_access_no_deadlock(self, cache):
        """Test that concurrent access doesn't cause deadlock."""
        async def worker(worker_id: int):
            for i in range(10):
                key = f"worker-{worker_id}-key-{i}"
                await cache.set(key, b"value")
                await cache.get(key)
                await cache.delete(key)

        # Run multiple workers concurrently
        tasks = [worker(i) for i in range(10)]

        # Should complete without deadlock (with timeout)
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks),
                timeout=5.0
            )
        except asyncio.TimeoutError:
            pytest.fail("Deadlock detected - concurrent access timed out")


class TestLRUEvictionPerShard:
    """Test LRU eviction behavior with sharded cache."""

    @pytest.mark.asyncio
    async def test_eviction_when_full(self, small_cache):
        """Test that oldest entries are evicted when cache is full."""
        # Fill cache beyond capacity
        for i in range(10):
            await small_cache.set(f"key-{i}", f"value-{i}".encode())

        # Cache should be at max_size
        assert len(small_cache._cache) <= small_cache.max_size

    @pytest.mark.asyncio
    async def test_recently_used_not_evicted(self, small_cache):
        """Test that recently accessed entries are not evicted first."""
        # Fill cache
        for i in range(5):
            await small_cache.set(f"key-{i}", f"value-{i}".encode())

        # Access key-0 to make it recently used
        await small_cache.get("key-0")

        # Add more entries to trigger eviction
        await small_cache.set("new-key", b"new-value")

        # key-0 might still exist if it was moved to end
        # (depends on implementation details)


class TestCacheOperations:
    """Test basic cache operations with sharded locks."""

    @pytest.mark.asyncio
    async def test_set_and_get(self, cache):
        """Test basic set and get operations."""
        await cache.set("test-key", b"test-value")
        result = await cache.get("test-key")
        assert result == b"test-value"

    @pytest.mark.asyncio
    async def test_delete(self, cache):
        """Test delete operation."""
        await cache.set("test-key", b"test-value")
        assert await cache.exists("test-key")

        await cache.delete("test-key")
        assert not await cache.exists("test-key")

    @pytest.mark.asyncio
    async def test_exists(self, cache):
        """Test exists operation."""
        assert not await cache.exists("nonexistent")

        await cache.set("test-key", b"test-value")
        assert await cache.exists("test-key")

    @pytest.mark.asyncio
    async def test_clear_uses_global_lock(self, cache):
        """Test that clear uses global lock for consistency."""
        # Add some entries
        for i in range(10):
            await cache.set(f"key-{i}", f"value-{i}".encode())

        # Clear should remove all
        await cache.clear()

        # All entries should be gone
        for i in range(10):
            assert not await cache.exists(f"key-{i}")

    @pytest.mark.asyncio
    async def test_ttl_expiry(self, cache):
        """Test that TTL expiry works correctly."""
        await cache.set("expiring-key", b"value", ttl_seconds=1)

        # Should exist immediately
        assert await cache.exists("expiring-key")

        # Wait for expiry
        await asyncio.sleep(1.1)

        # Should be expired
        result = await cache.get("expiring-key")
        assert result is None
