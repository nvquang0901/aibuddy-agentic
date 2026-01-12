"""Unit tests for rate limiter."""
import pytest
import asyncio
from unittest.mock import MagicMock, patch

import sys
sys.path.insert(0, "d:/Gitlab/AI Buddy Agentic/ai-buddy-agentic/services/mcp/shared")

from rate_limiter import (
    RateLimitConfig,
    SlidingWindowCounter,
    InMemoryRateLimiter,
)


class TestRateLimitConfig:
    """Tests for RateLimitConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = RateLimitConfig()
        assert config.requests_per_minute == 60
        assert config.requests_per_second == 10
        assert config.enabled == True

    def test_exempt_paths_parsing(self):
        """Test parsing of exempt paths."""
        config = RateLimitConfig(exempt_paths="/health,/metrics,/api/docs")
        paths = config.get_exempt_paths()
        
        assert len(paths) == 3
        assert "/health" in paths
        assert "/metrics" in paths
        assert "/api/docs" in paths


class TestSlidingWindowCounter:
    """Tests for SlidingWindowCounter."""

    @pytest.mark.asyncio
    async def test_allows_within_limit(self):
        """Test that requests within limit are allowed."""
        counter = SlidingWindowCounter(window_seconds=1.0, max_requests=5)
        
        for _ in range(5):
            allowed, remaining, _ = await counter.is_allowed()
            assert allowed == True

    @pytest.mark.asyncio
    async def test_blocks_over_limit(self):
        """Test that requests over limit are blocked."""
        counter = SlidingWindowCounter(window_seconds=1.0, max_requests=3)
        
        # Exhaust limit
        for _ in range(3):
            await counter.is_allowed()
        
        # Next request should be blocked
        allowed, remaining, retry_after = await counter.is_allowed()
        assert allowed == False
        assert remaining == 0
        assert retry_after > 0

    @pytest.mark.asyncio
    async def test_window_slides(self):
        """Test that window slides and allows new requests."""
        counter = SlidingWindowCounter(window_seconds=0.1, max_requests=2)
        
        # Exhaust limit
        await counter.is_allowed()
        await counter.is_allowed()
        
        # Wait for window to slide
        await asyncio.sleep(0.15)
        
        # Should be allowed again
        allowed, _, _ = await counter.is_allowed()
        assert allowed == True

    @pytest.mark.asyncio
    async def test_get_usage(self):
        """Test get_usage returns correct values."""
        counter = SlidingWindowCounter(window_seconds=1.0, max_requests=5)
        
        await counter.is_allowed()
        await counter.is_allowed()
        
        used, remaining = await counter.get_usage()
        assert used == 2
        assert remaining == 3


class TestInMemoryRateLimiter:
    """Tests for InMemoryRateLimiter."""

    @pytest.mark.asyncio
    async def test_separate_clients(self):
        """Test that different clients have separate limits."""
        config = RateLimitConfig(requests_per_minute=2, requests_per_second=1)
        limiter = InMemoryRateLimiter(config)
        
        # Client 1 uses their limit
        await limiter.is_allowed("client1")
        await limiter.is_allowed("client1")
        
        # Client 2 should still be allowed
        allowed, _, _ = await limiter.is_allowed("client2")
        assert allowed == True

    @pytest.mark.asyncio
    async def test_disabled_limiter(self):
        """Test that disabled limiter allows all requests."""
        config = RateLimitConfig(enabled=False, requests_per_minute=1)
        limiter = InMemoryRateLimiter(config)
        
        # Should always allow when disabled
        for _ in range(10):
            allowed, _, _ = await limiter.is_allowed("client1")
            assert allowed == True

    @pytest.mark.asyncio
    async def test_burst_limit(self):
        """Test that burst limit (per second) is enforced."""
        config = RateLimitConfig(
            requests_per_minute=100,  # High minute limit
            requests_per_second=2     # Low burst limit
        )
        limiter = InMemoryRateLimiter(config)
        
        # Exhaust burst limit
        await limiter.is_allowed("client1")
        await limiter.is_allowed("client1")
        
        # Third request should be blocked by burst limit
        allowed, _, _ = await limiter.is_allowed("client1")
        assert allowed == False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
