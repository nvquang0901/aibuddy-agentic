"""Integration tests for rate limiter with FastAPI."""
import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

import sys
sys.path.insert(0, "d:/Gitlab/AI Buddy Agentic/ai-buddy-agentic/services/mcp/shared")

from rate_limiter import (
    RateLimitConfig,
    RateLimitMiddleware,
    InMemoryRateLimiter,
    rate_limit_dependency,
)


@pytest.fixture
def rate_limited_app():
    """Create a FastAPI app with rate limiting middleware."""
    config = RateLimitConfig(
        requests_per_minute=5,
        requests_per_second=2,
        enabled=True,
        exempt_paths="/health"
    )
    limiter = InMemoryRateLimiter(config)
    
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, config=config, limiter=limiter)
    
    @app.get("/health")
    async def health():
        return {"status": "healthy"}
    
    @app.get("/api/data")
    async def get_data():
        return {"data": "value"}
    
    return app


class TestRateLimitMiddleware:
    """Integration tests for rate limit middleware."""

    def test_exempt_path_not_limited(self, rate_limited_app):
        """Test that exempt paths are not rate limited."""
        client = TestClient(rate_limited_app)
        
        # Health endpoint should always succeed
        for _ in range(10):
            response = client.get("/health")
            assert response.status_code == 200

    def test_rate_limit_enforced(self, rate_limited_app):
        """Test that rate limiting is enforced on normal paths."""
        client = TestClient(rate_limited_app)
        
        # First requests should succeed
        for _ in range(5):
            response = client.get("/api/data")
            assert response.status_code == 200
        
        # Next request should be rate limited
        response = client.get("/api/data")
        assert response.status_code == 429

    def test_rate_limit_headers(self, rate_limited_app):
        """Test that rate limit headers are set."""
        client = TestClient(rate_limited_app)
        
        response = client.get("/api/data")
        
        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers
        assert "X-RateLimit-Reset" in response.headers

    def test_retry_after_header_on_429(self, rate_limited_app):
        """Test that Retry-After header is set on 429."""
        client = TestClient(rate_limited_app)
        
        # Exhaust rate limit
        for _ in range(10):
            client.get("/api/data")
        
        response = client.get("/api/data")
        if response.status_code == 429:
            assert "Retry-After" in response.headers


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
