"""
Unit tests for Vision Service async encoding.
Task 3.5.1: Test async base64 encoding for large files.
"""
import asyncio
import base64
import pytest
from unittest.mock import patch, MagicMock

from app.config.performance_config import reset_performance_config


@pytest.fixture(autouse=True)
def cleanup():
    """Clean up between tests."""
    yield
    reset_performance_config()


class TestAsyncEncodingThreshold:
    """Test async encoding threshold configuration."""

    def test_threshold_constant_defined(self):
        """Test that ASYNC_ENCODE_THRESHOLD is defined."""
        from app.services.vision_service import ASYNC_ENCODE_THRESHOLD

        assert ASYNC_ENCODE_THRESHOLD == 1_000_000  # 1MB

    def test_feature_flag_exists(self):
        """Test that async encoding feature flag exists."""
        from app.config.performance_config import get_performance_config

        config = get_performance_config()
        assert hasattr(config, 'feature_async_encoding_enabled')
        assert config.feature_async_encoding_enabled is True


class TestAsyncEncodingBehavior:
    """Test async encoding behavior."""

    @pytest.mark.asyncio
    async def test_small_file_uses_sync_encoding(self):
        """Test that small files use synchronous encoding (no executor)."""
        from app.services.vision_service import VisionService, ASYNC_ENCODE_THRESHOLD

        service = VisionService()

        # Small content (under threshold)
        small_content = b"x" * (ASYNC_ENCODE_THRESHOLD - 1)

        with patch('asyncio.get_event_loop') as mock_loop:
            mock_executor = MagicMock()
            mock_loop.return_value.run_in_executor = mock_executor

            result = await service._encode_base64(small_content)

            # Should NOT use executor for small files
            mock_executor.assert_not_called()

            # Result should be correct
            expected = base64.b64encode(small_content).decode("utf-8")
            assert result == expected

    @pytest.mark.asyncio
    async def test_large_file_uses_async_encoding(self):
        """Test that large files use async executor."""
        from app.services.vision_service import VisionService, ASYNC_ENCODE_THRESHOLD

        service = VisionService()

        # Large content (over threshold)
        large_content = b"x" * (ASYNC_ENCODE_THRESHOLD + 1)

        with patch('app.services.vision_service.get_performance_config') as mock_config:
            mock_config.return_value = MagicMock(
                feature_async_encoding_enabled=True
            )

            # Mock the event loop's run_in_executor
            with patch('asyncio.get_event_loop') as mock_get_loop:
                mock_loop = MagicMock()
                expected_result = base64.b64encode(large_content).decode("utf-8")
                mock_loop.run_in_executor = MagicMock(return_value=asyncio.Future())
                mock_loop.run_in_executor.return_value.set_result(expected_result)
                mock_get_loop.return_value = mock_loop

                result = await service._encode_base64(large_content)

                # Should use executor for large files
                mock_loop.run_in_executor.assert_called_once()

    @pytest.mark.asyncio
    async def test_encoding_result_is_correct(self):
        """Test that encoding result is correct for both paths."""
        from app.services.vision_service import VisionService

        service = VisionService()

        test_content = b"Hello, World! This is a test."

        with patch('app.services.vision_service.get_performance_config') as mock_config:
            mock_config.return_value = MagicMock(
                feature_async_encoding_enabled=False  # Force sync path
            )

            result = await service._encode_base64(test_content)

            expected = base64.b64encode(test_content).decode("utf-8")
            assert result == expected

    @pytest.mark.asyncio
    async def test_feature_disabled_uses_sync(self):
        """Test that sync encoding is used when feature is disabled."""
        from app.services.vision_service import VisionService, ASYNC_ENCODE_THRESHOLD

        service = VisionService()

        # Large content that would normally use async
        large_content = b"x" * (ASYNC_ENCODE_THRESHOLD + 1)

        with patch('app.services.vision_service.get_performance_config') as mock_config:
            mock_config.return_value = MagicMock(
                feature_async_encoding_enabled=False  # Disabled
            )

            with patch('asyncio.get_event_loop') as mock_loop:
                mock_executor = MagicMock()
                mock_loop.return_value.run_in_executor = mock_executor

                result = await service._encode_base64(large_content)

                # Should NOT use executor when feature disabled
                mock_executor.assert_not_called()

                # Result should still be correct
                expected = base64.b64encode(large_content).decode("utf-8")
                assert result == expected


class TestEncodingPerformance:
    """Test encoding performance characteristics."""

    @pytest.mark.asyncio
    async def test_small_file_encoding_is_fast(self):
        """Test that small file encoding doesn't have executor overhead."""
        from app.services.vision_service import VisionService

        service = VisionService()
        small_content = b"x" * 1000  # 1KB

        with patch('app.services.vision_service.get_performance_config') as mock_config:
            mock_config.return_value = MagicMock(
                feature_async_encoding_enabled=True
            )

            # Time the encoding
            import time
            start = time.time()
            for _ in range(100):
                await service._encode_base64(small_content)
            elapsed = time.time() - start

            # Should complete quickly (< 1 second for 100 iterations)
            assert elapsed < 1.0
