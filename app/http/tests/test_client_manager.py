"""
Unit tests for HTTPClientManager.
Task 1.5.1: Test singleton behavior, connection limits, cleanup, and concurrent access.
"""
import asyncio
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

import httpx

from app.http.client_manager import HTTPClientManager, get_http_client
from app.config.performance_config import reset_performance_config


@pytest.fixture(autouse=True)
async def cleanup_client():
    """Clean up HTTPClientManager between tests."""
    yield
    await HTTPClientManager.close()
    reset_performance_config()


class TestHTTPClientManagerSingleton:
    """Test singleton behavior of HTTPClientManager."""

    @pytest.mark.asyncio
    async def test_get_client_returns_same_instance(self):
        """Test that get_client always returns the same instance."""
        client1 = await HTTPClientManager.get_client()
        client2 = await HTTPClientManager.get_client()
        assert client1 is client2

    @pytest.mark.asyncio
    async def test_is_initialized_after_get_client(self):
        """Test that is_initialized returns True after client creation."""
        assert not HTTPClientManager.is_initialized()
        await HTTPClientManager.get_client()
        assert HTTPClientManager.is_initialized()

    @pytest.mark.asyncio
    async def test_close_clears_instance(self):
        """Test that close clears the singleton instance."""
        await HTTPClientManager.get_client()
        assert HTTPClientManager.is_initialized()

        await HTTPClientManager.close()
        assert not HTTPClientManager.is_initialized()

    @pytest.mark.asyncio
    async def test_can_reinitialize_after_close(self):
        """Test that client can be reinitialized after close."""
        client1 = await HTTPClientManager.get_client()
        await HTTPClientManager.close()

        client2 = await HTTPClientManager.get_client()
        assert client2 is not None
        assert client1 is not client2


class TestHTTPClientManagerConcurrency:
    """Test concurrent access to HTTPClientManager."""

    @pytest.mark.asyncio
    async def test_concurrent_get_client_returns_same_instance(self):
        """Test that concurrent calls return the same instance."""
        # Create multiple concurrent get_client calls
        tasks = [HTTPClientManager.get_client() for _ in range(10)]
        clients = await asyncio.gather(*tasks)

        # All should be the same instance
        first_client = clients[0]
        for client in clients[1:]:
            assert client is first_client

    @pytest.mark.asyncio
    async def test_concurrent_initialization_is_safe(self):
        """Test that concurrent initialization doesn't create multiple clients."""
        # Reset to ensure clean state
        await HTTPClientManager.close()

        # Create race condition scenario
        async def get_with_delay():
            return await HTTPClientManager.get_client()

        tasks = [get_with_delay() for _ in range(20)]
        clients = await asyncio.gather(*tasks)

        # Verify all are the same instance
        unique_clients = set(id(c) for c in clients)
        assert len(unique_clients) == 1


class TestHTTPClientManagerConfiguration:
    """Test configuration of HTTPClientManager."""

    @pytest.mark.asyncio
    async def test_uses_performance_config(self):
        """Test that client uses values from PerformanceConfig."""
        with patch('app.http.client_manager.get_performance_config') as mock_config:
            mock_config.return_value = MagicMock(
                http_max_connections=50,
                http_max_keepalive=10,
                http_pool_timeout=3.0
            )

            # Reset to ensure fresh initialization
            await HTTPClientManager.close()
            client = await HTTPClientManager.get_client()

            assert client is not None
            # Verify config was called
            mock_config.assert_called()

    @pytest.mark.asyncio
    async def test_get_pool_stats_returns_config_values(self):
        """Test that get_pool_stats returns expected values."""
        await HTTPClientManager.get_client()
        stats = HTTPClientManager.get_pool_stats()

        assert "max_connections" in stats
        assert "max_keepalive" in stats
        assert "initialized" in stats
        assert stats["initialized"] is True

    @pytest.mark.asyncio
    async def test_get_pool_stats_empty_when_not_initialized(self):
        """Test that get_pool_stats returns empty dict before init."""
        await HTTPClientManager.close()
        stats = HTTPClientManager.get_pool_stats()
        assert stats == {}


class TestHTTPClientManagerCleanup:
    """Test cleanup behavior of HTTPClientManager."""

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self):
        """Test that calling close multiple times is safe."""
        await HTTPClientManager.get_client()

        # Should not raise
        await HTTPClientManager.close()
        await HTTPClientManager.close()
        await HTTPClientManager.close()

    @pytest.mark.asyncio
    async def test_close_before_init_is_safe(self):
        """Test that calling close before initialization is safe."""
        # Should not raise
        await HTTPClientManager.close()


class TestHTTPClientManagerInstrumentedRequests:
    """Test instrumented request methods (Task 1.4.4)."""

    @pytest.mark.asyncio
    async def test_request_method_tracks_metrics(self):
        """Test that request method tracks duration metrics."""
        with patch('app.http.client_manager.http_request_duration') as mock_metric:
            mock_labels = MagicMock()
            mock_metric.labels.return_value = mock_labels

            # Mock the actual HTTP request
            with patch.object(httpx.AsyncClient, 'request', new_callable=AsyncMock) as mock_request:
                mock_response = MagicMock()
                mock_response.status_code = 200
                mock_request.return_value = mock_response

                await HTTPClientManager.get_client()
                response = await HTTPClientManager.request("GET", "http://test.com/api/test")

                # Verify metrics were recorded
                mock_metric.labels.assert_called_once()
                labels_call = mock_metric.labels.call_args
                assert labels_call[1]["method"] == "GET"
                assert labels_call[1]["endpoint"] == "/api/test"
                assert labels_call[1]["status_code"] == "200"

    @pytest.mark.asyncio
    async def test_post_helper_method(self):
        """Test that post() helper works correctly."""
        with patch.object(HTTPClientManager, 'request', new_callable=AsyncMock) as mock_request:
            mock_request.return_value = MagicMock()

            await HTTPClientManager.post("http://test.com/api", json={"key": "value"})

            mock_request.assert_called_once_with("POST", "http://test.com/api", json={"key": "value"})

    @pytest.mark.asyncio
    async def test_get_helper_method(self):
        """Test that get() helper works correctly."""
        with patch.object(HTTPClientManager, 'request', new_callable=AsyncMock) as mock_request:
            mock_request.return_value = MagicMock()

            await HTTPClientManager.get("http://test.com/api", params={"q": "test"})

            mock_request.assert_called_once_with("GET", "http://test.com/api", params={"q": "test"})


class TestGetHttpClientFunction:
    """Test the convenience function."""

    @pytest.mark.asyncio
    async def test_get_http_client_returns_client(self):
        """Test that get_http_client returns a valid client."""
        client = await get_http_client()
        assert isinstance(client, httpx.AsyncClient)

    @pytest.mark.asyncio
    async def test_get_http_client_same_as_manager(self):
        """Test that get_http_client returns the same instance as manager."""
        client1 = await get_http_client()
        client2 = await HTTPClientManager.get_client()
        assert client1 is client2
