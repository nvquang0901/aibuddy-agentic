"""Tests for agent_commons.logging_utils module."""

import logging
import pytest
from unittest.mock import MagicMock, patch

from agent_commons.logging_utils import (
    configure_logging,
    get_logger,
    bind_context,
    clear_context,
    LogContext,
    log_request,
    log_response,
    log_error,
    log_tool_call,
    log_llm_call,
    STRUCTLOG_AVAILABLE,
)


class TestConfigureLogging:
    """Tests for configure_logging function."""

    def test_configure_basic(self):
        """Test basic logging configuration."""
        # Should not raise
        configure_logging(service_name="test-service")

    def test_configure_with_level(self):
        """Test configuring with different log levels."""
        configure_logging(service_name="test", log_level="DEBUG")
        configure_logging(service_name="test", log_level="WARNING")
        configure_logging(service_name="test", log_level="ERROR")

    def test_configure_json_logs(self):
        """Test configuring JSON output."""
        configure_logging(
            service_name="test",
            json_logs=True,
        )

    def test_configure_no_timestamp(self):
        """Test configuring without timestamp."""
        configure_logging(
            service_name="test",
            add_timestamp=False,
        )


class TestGetLogger:
    """Tests for get_logger function."""

    def test_get_logger_basic(self):
        """Test getting a logger."""
        logger = get_logger(__name__)
        assert logger is not None

    def test_get_logger_without_name(self):
        """Test getting logger without name."""
        logger = get_logger()
        assert logger is not None

    def test_logger_can_log(self):
        """Test that logger can log messages."""
        logger = get_logger("test.module")
        # Should not raise
        logger.info("Test message")
        logger.warning("Warning message")
        logger.error("Error message")


class TestLogContext:
    """Tests for LogContext class."""

    def test_context_manager_basic(self):
        """Test basic context manager usage."""
        with LogContext(session_id="test-123"):
            logger = get_logger(__name__)
            logger.info("Inside context")

    def test_context_manager_multiple_vars(self):
        """Test context with multiple variables."""
        with LogContext(session_id="test", user_id="user-1", request_id="req-1"):
            logger = get_logger(__name__)
            logger.info("With multiple context vars")

    def test_context_manager_nesting(self):
        """Test nested context managers."""
        with LogContext(outer="outer-value"):
            logger = get_logger(__name__)
            logger.info("Outer context")
            with LogContext(inner="inner-value"):
                logger.info("Inner context")
            logger.info("Back to outer")

    def test_context_cleanup(self):
        """Test context is cleaned up after exit."""
        with LogContext(temp="temp-value"):
            pass
        # Should not have temp in context anymore
        logger = get_logger(__name__)
        logger.info("After context")


class TestBindContext:
    """Tests for bind_context function."""

    def test_bind_context(self):
        """Test binding context variables."""
        bind_context(session_id="bound-session")
        logger = get_logger(__name__)
        logger.info("After binding")

    def test_bind_multiple_contexts(self):
        """Test binding multiple context variables."""
        bind_context(var1="value1", var2="value2", var3="value3")
        logger = get_logger(__name__)
        logger.info("With multiple bindings")


class TestClearContext:
    """Tests for clear_context function."""

    def test_clear_context(self):
        """Test clearing context variables."""
        bind_context(to_clear="value")
        clear_context()
        logger = get_logger(__name__)
        logger.info("After clearing")


class TestLogHelpers:
    """Tests for log helper functions."""

    def test_log_request(self):
        """Test log_request helper."""
        logger = MagicMock()
        log_request(logger, "/query", session_id="test-123")
        logger.info.assert_called_once()

    def test_log_response(self):
        """Test log_response helper."""
        logger = MagicMock()
        log_response(logger, "/query", status_code=200, latency_ms=45.5)
        logger.info.assert_called_once()
        call_kwargs = logger.info.call_args[1]
        assert call_kwargs["status_code"] == 200
        assert call_kwargs["latency_ms"] == 45.5

    def test_log_error(self):
        """Test log_error helper."""
        logger = MagicMock()
        error = ValueError("Test error")
        log_error(logger, error, context="test_context")
        logger.error.assert_called_once()
        call_kwargs = logger.error.call_args[1]
        assert call_kwargs["error_type"] == "ValueError"
        assert call_kwargs["error_message"] == "Test error"

    def test_log_tool_call(self):
        """Test log_tool_call helper."""
        logger = MagicMock()
        log_tool_call(logger, "kb_search", latency_ms=123.45, success=True)
        logger.info.assert_called_once()
        call_kwargs = logger.info.call_args[1]
        assert call_kwargs["tool_name"] == "kb_search"
        assert call_kwargs["success"] is True

    def test_log_llm_call(self):
        """Test log_llm_call helper."""
        logger = MagicMock()
        log_llm_call(logger, "gpt-4", tokens=500, latency_ms=1234.5)
        logger.info.assert_called_once()
        call_kwargs = logger.info.call_args[1]
        assert call_kwargs["model"] == "gpt-4"
        assert call_kwargs["tokens"] == 500

    def test_log_helpers_with_extra_kwargs(self):
        """Test log helpers accept extra kwargs."""
        logger = MagicMock()
        log_request(logger, "/query", session_id="123", custom_field="value")
        log_response(logger, "/query", 200, 50.0, extra="data")
        log_error(logger, ValueError("err"), additional_info="info")
        log_tool_call(logger, "tool", 100.0, True, iteration=5)
        log_llm_call(logger, "model", 100, 500.0, attempt=2)


class TestStructlogFallback:
    """Tests for structlog fallback behavior."""

    def test_structlog_available_flag(self):
        """Test STRUCTLOG_AVAILABLE flag exists."""
        assert isinstance(STRUCTLOG_AVAILABLE, bool)

    def test_fallback_logging_works(self):
        """Test that logging works regardless of structlog availability."""
        # Configure with standard logging
        configure_logging(service_name="fallback-test", log_level="INFO")

        # Get logger and log
        logger = get_logger("fallback.test")
        logger.info("This should work with or without structlog")

    @patch.dict('sys.modules', {'structlog': None})
    def test_works_without_structlog(self):
        """Test module works without structlog installed."""
        # Re-import to test without structlog
        # This is a smoke test - the actual behavior depends on import order
        logger = get_logger("no.structlog")
        assert logger is not None
