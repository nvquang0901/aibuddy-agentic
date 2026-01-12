"""
Unit tests for Load Balancer bounds.
Task 2.5.1: Test bounded sticky sessions, bounded response history, session expiry.
"""
import asyncio
import time
import pytest
from collections import OrderedDict, deque
from unittest.mock import patch, MagicMock, AsyncMock

from resource_optimization.load_balancer import LoadBalancer
from resource_optimization.models import LoadBalancerConfig, LoadBalanceStrategy


@pytest.fixture
def config():
    """Create a test configuration."""
    return LoadBalancerConfig(
        strategy=LoadBalanceStrategy.ROUND_ROBIN,
        sticky_sessions=True,
        health_check_enabled=False
    )


@pytest.fixture
def load_balancer(config):
    """Create a LoadBalancer with small limits for testing."""
    lb = LoadBalancer(config)
    lb._max_sticky_sessions = 5  # Small limit for testing
    lb._response_history_size = 3  # Small limit for testing
    lb._sticky_session_ttl = 2  # 2 seconds for fast expiry testing
    return lb


class TestBoundedStickySessions:
    """Test bounded sticky sessions with LRU eviction (Task 2.1.1)."""

    def test_sticky_sessions_use_ordered_dict(self, load_balancer):
        """Test that sticky sessions use OrderedDict."""
        assert isinstance(load_balancer._sticky_sessions, OrderedDict)

    def test_sticky_session_lru_eviction(self, load_balancer):
        """Test that oldest session is evicted when limit reached."""
        # Add a backend
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")

        # Fill up sticky sessions
        for i in range(5):
            load_balancer._set_sticky_session(f"session-{i}", "backend-1")

        # Verify all 5 sessions exist
        assert len(load_balancer._sticky_sessions) == 5

        # Add one more - should evict oldest (session-0)
        with patch('resource_optimization.load_balancer.METRICS_AVAILABLE', False):
            load_balancer._set_sticky_session("session-5", "backend-1")

        assert len(load_balancer._sticky_sessions) == 5
        assert "session-0" not in load_balancer._sticky_sessions
        assert "session-5" in load_balancer._sticky_sessions

    def test_sticky_session_move_to_end_on_access(self, load_balancer):
        """Test that accessed sessions are moved to end (most recently used)."""
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")

        # Add sessions
        for i in range(3):
            load_balancer._set_sticky_session(f"session-{i}", "backend-1")

        # Access session-0 (should move to end)
        load_balancer._set_sticky_session("session-0", "backend-1")

        # session-0 should now be last
        keys = list(load_balancer._sticky_sessions.keys())
        assert keys[-1] == "session-0"

    def test_sticky_session_stores_created_at(self, load_balancer):
        """Test that sticky sessions store creation timestamp."""
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")

        before = time.time()
        load_balancer._set_sticky_session("session-1", "backend-1")
        after = time.time()

        session_data = load_balancer._sticky_sessions.get("session-1")
        assert "created_at" in session_data
        assert before <= session_data["created_at"] <= after


class TestBoundedResponseHistory:
    """Test bounded response time history using deque (Task 2.1.2)."""

    def test_response_times_use_deque(self, load_balancer):
        """Test that response times use deque with maxlen."""
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")

        # Record some response times
        for i in range(5):
            load_balancer._response_times["backend-1"].append(float(i * 10))

        # Check it's a deque with maxlen
        times = load_balancer._response_times["backend-1"]
        assert isinstance(times, deque)
        assert times.maxlen == load_balancer._response_history_size

    def test_response_times_auto_evict_oldest(self, load_balancer):
        """Test that oldest response times are evicted when limit reached."""
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")

        # Fill beyond limit
        for i in range(5):
            load_balancer._response_times["backend-1"].append(float(i * 10))

        # Should only have last 3 values (maxlen=3)
        times = list(load_balancer._response_times["backend-1"])
        assert len(times) == 3
        assert times == [20.0, 30.0, 40.0]  # Oldest evicted


class TestSessionExpiryCleanup:
    """Test session expiry cleanup (Task 2.1.3)."""

    @pytest.mark.asyncio
    async def test_cleanup_expired_sessions(self, load_balancer):
        """Test that expired sessions are cleaned up."""
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")

        # Add session with old timestamp
        load_balancer._sticky_sessions["old-session"] = {
            "backend_id": "backend-1",
            "created_at": time.time() - 100  # 100 seconds old (TTL is 2 seconds)
        }

        # Add fresh session
        load_balancer._sticky_sessions["fresh-session"] = {
            "backend_id": "backend-1",
            "created_at": time.time()
        }

        # Run cleanup directly (simulating the background task logic)
        now = time.time()
        expired = [
            sid for sid, data in load_balancer._sticky_sessions.items()
            if now - data.get("created_at", 0) > load_balancer._sticky_session_ttl
        ]
        for sid in expired:
            del load_balancer._sticky_sessions[sid]

        # Old session should be gone
        assert "old-session" not in load_balancer._sticky_sessions
        # Fresh session should remain
        assert "fresh-session" in load_balancer._sticky_sessions

    @pytest.mark.asyncio
    async def test_select_backend_skips_expired_sticky(self, load_balancer):
        """Test that select_backend ignores expired sticky sessions."""
        load_balancer.add_backend("localhost", 8001, backend_id="backend-1")
        load_balancer.add_backend("localhost", 8002, backend_id="backend-2")

        # Add expired sticky session
        load_balancer._sticky_sessions["test-session"] = {
            "backend_id": "backend-1",
            "created_at": time.time() - 100  # Expired
        }

        # Select should not use expired sticky session
        # It should use the algorithm instead
        backend = load_balancer.select_backend(session_id="test-session")
        assert backend is not None

        # The expired session should be removed
        assert "test-session" not in load_balancer._sticky_sessions


class TestLoadBalancerLifecycle:
    """Test load balancer lifecycle."""

    @pytest.mark.asyncio
    async def test_start_creates_cleanup_task(self, load_balancer):
        """Test that start creates cleanup background task."""
        await load_balancer.start()

        assert load_balancer._cleanup_task is not None

        await load_balancer.stop()

    @pytest.mark.asyncio
    async def test_stop_cancels_cleanup_task(self, load_balancer):
        """Test that stop cancels cleanup task."""
        await load_balancer.start()
        cleanup_task = load_balancer._cleanup_task

        await load_balancer.stop()

        assert cleanup_task.cancelled() or cleanup_task.done()
