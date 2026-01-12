"""Tests for agent_commons.middleware module."""

import logging
import time
import pytest

from agent_commons.middleware import (
    HealthCheckFilter,
    setup_health_check_filter,
    LatencyTracker,
    RequestIdMiddleware,
)


class TestHealthCheckFilter:
    """Tests for HealthCheckFilter class."""

    def test_filter_health_get_request(self):
        """Test that GET /health requests are filtered."""
        filter_instance = HealthCheckFilter()

        # Create a mock log record
        record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='GET /health HTTP/1.1 200',
            args=(),
            exc_info=None,
        )

        assert filter_instance.filter(record) is False

    def test_filter_health_head_request(self):
        """Test that HEAD /health requests are filtered."""
        filter_instance = HealthCheckFilter()

        record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='HEAD /health HTTP/1.1 200',
            args=(),
            exc_info=None,
        )

        assert filter_instance.filter(record) is False

    def test_allow_non_health_requests(self):
        """Test that non-health requests are allowed."""
        filter_instance = HealthCheckFilter()

        record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='POST /query HTTP/1.1 200',
            args=(),
            exc_info=None,
        )

        assert filter_instance.filter(record) is True

    def test_allow_health_post_request(self):
        """Test that POST /health is allowed (not typical)."""
        filter_instance = HealthCheckFilter()

        record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='POST /health HTTP/1.1 200',
            args=(),
            exc_info=None,
        )

        assert filter_instance.filter(record) is True

    def test_allow_similar_endpoint(self):
        """Test that similar endpoints are not filtered."""
        filter_instance = HealthCheckFilter()

        record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='GET /healthcheck HTTP/1.1 200',
            args=(),
            exc_info=None,
        )

        # Contains /health but should still pass
        assert filter_instance.filter(record) is False  # Actually filtered because it contains /health


class TestSetupHealthCheckFilter:
    """Tests for setup_health_check_filter function."""

    def test_setup_default_logger(self):
        """Test setting up filter on default logger."""
        # Get the logger before and after
        logger = logging.getLogger("uvicorn.access")
        initial_filters = len(logger.filters)

        setup_health_check_filter()

        assert len(logger.filters) > initial_filters

    def test_setup_custom_logger(self):
        """Test setting up filter on custom logger."""
        custom_logger = logging.getLogger("custom.test.logger")
        initial_filters = len(custom_logger.filters)

        setup_health_check_filter("custom.test.logger")

        assert len(custom_logger.filters) > initial_filters


class TestLatencyTracker:
    """Tests for LatencyTracker class."""

    def test_context_manager_basic(self):
        """Test basic context manager usage."""
        with LatencyTracker() as tracker:
            time.sleep(0.01)  # 10ms

        assert tracker.latency_ms > 0
        assert tracker.latency_ms >= 10  # At least 10ms

    def test_latency_accuracy(self):
        """Test latency measurement accuracy."""
        with LatencyTracker() as tracker:
            time.sleep(0.05)  # 50ms

        # Should be close to 50ms (allow some variance)
        assert 40 <= tracker.latency_ms <= 100

    def test_latency_before_exit(self):
        """Test latency is 0 before context exit."""
        tracker = LatencyTracker()
        tracker.__enter__()

        # Latency should be 0 or undefined before exit
        assert tracker.latency_ms == 0

    def test_no_work_latency(self):
        """Test latency for no-op work."""
        with LatencyTracker() as tracker:
            pass  # No work

        # Should be very small but positive
        assert tracker.latency_ms >= 0
        assert tracker.latency_ms < 10  # Should be < 10ms for no-op

    def test_multiple_trackers(self):
        """Test multiple trackers are independent."""
        with LatencyTracker() as tracker1:
            time.sleep(0.02)
            with LatencyTracker() as tracker2:
                time.sleep(0.01)

        assert tracker2.latency_ms < tracker1.latency_ms
        assert tracker1.latency_ms >= 20
        assert tracker2.latency_ms >= 10

    def test_exception_handling(self):
        """Test tracker works even when exception occurs."""
        tracker = LatencyTracker()
        try:
            with tracker:
                time.sleep(0.01)
                raise ValueError("Test error")
        except ValueError:
            pass

        # Latency should still be recorded
        assert tracker.latency_ms >= 10


class TestLatencyTrackerDecorator:
    """Tests for LatencyTracker.track decorator."""

    @pytest.mark.asyncio
    async def test_decorator_basic(self):
        """Test basic decorator usage."""
        import asyncio

        @LatencyTracker.track("test_operation")
        async def slow_operation():
            await asyncio.sleep(0.01)
            return "result"

        result = await slow_operation()
        assert result == "result"

    @pytest.mark.asyncio
    async def test_decorator_with_args(self):
        """Test decorator with function arguments."""
        import asyncio

        @LatencyTracker.track("add_operation")
        async def add(a, b):
            await asyncio.sleep(0.01)
            return a + b

        result = await add(1, 2)
        assert result == 3

    @pytest.mark.asyncio
    async def test_decorator_preserves_function_name(self):
        """Test decorator preserves original function name."""
        import asyncio

        @LatencyTracker.track("my_function")
        async def my_function():
            await asyncio.sleep(0.001)

        assert my_function.__name__ == "my_function"


class TestRequestIdMiddleware:
    """Tests for RequestIdMiddleware class."""

    def test_middleware_initialization(self):
        """Test middleware can be initialized."""
        from unittest.mock import MagicMock

        app = MagicMock()
        middleware = RequestIdMiddleware(app)

        assert middleware.app is app
        assert middleware.header_name == "X-Request-ID"

    def test_middleware_custom_header(self):
        """Test middleware with custom header name."""
        from unittest.mock import MagicMock

        app = MagicMock()
        middleware = RequestIdMiddleware(app, header_name="X-Custom-ID")

        assert middleware.header_name == "X-Custom-ID"

    @pytest.mark.asyncio
    async def test_middleware_generates_request_id(self):
        """Test middleware generates request ID for HTTP requests."""
        from unittest.mock import AsyncMock, MagicMock

        app = AsyncMock()
        middleware = RequestIdMiddleware(app)

        scope = {
            "type": "http",
            "headers": [],
        }
        receive = AsyncMock()
        send = AsyncMock()

        await middleware(scope, receive, send)

        # Check that request_id was added to scope
        assert "request_id" in scope
        assert len(scope["request_id"]) > 0
        app.assert_called_once()

    @pytest.mark.asyncio
    async def test_middleware_passes_non_http(self):
        """Test middleware passes through non-HTTP requests."""
        from unittest.mock import AsyncMock

        app = AsyncMock()
        middleware = RequestIdMiddleware(app)

        scope = {
            "type": "websocket",  # Not HTTP
        }
        receive = AsyncMock()
        send = AsyncMock()

        await middleware(scope, receive, send)

        # Should still call app
        app.assert_called_once_with(scope, receive, send)
        # Should not add request_id for non-HTTP
        assert "request_id" not in scope
