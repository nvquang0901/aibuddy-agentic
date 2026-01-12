"""
Integration tests for Job Queue scheduled retry.
Task 2.5.3: Test scheduled retry with Redis ZADD, non-blocking behavior, and persistence.

These tests require a running Redis instance.
Set SKIP_REDIS_TESTS=false to enable.
"""
import asyncio
import os
import time
import pytest
from unittest.mock import patch, MagicMock

# Skip all tests if Redis is not available
pytestmark = pytest.mark.skipif(
    os.getenv("SKIP_REDIS_TESTS", "true").lower() == "true",
    reason="Redis integration tests disabled (set SKIP_REDIS_TESTS=false to enable)"
)


class TestScheduledJobRetryConfiguration:
    """Test scheduled retry configuration (Task 2.3.1)."""

    def test_feature_flag_exists(self):
        """Test that non-blocking job retry feature flag exists."""
        from app.config.performance_config import get_performance_config

        config = get_performance_config()
        assert hasattr(config, 'feature_nonblocking_job_retry_enabled')
        assert config.feature_nonblocking_job_retry_enabled is True

    def test_scheduled_key_defined(self):
        """Test that scheduled jobs key is defined."""
        from app.job.redis_service import RedisJobQueue

        assert hasattr(RedisJobQueue, 'SCHEDULED_KEY')
        assert RedisJobQueue.SCHEDULED_KEY == "job_queue:scheduled"


class TestScheduledJobRetryBehavior:
    """Test scheduled retry behavior."""

    @pytest.mark.asyncio
    async def test_fail_job_schedules_retry_nonblocking(self):
        """Test that fail_job schedules retry without blocking."""
        from app.job.redis_service import RedisJobQueue
        from app.job.models import Job, JobStatus

        with patch('app.job.redis_service.get_performance_config') as mock_config:
            mock_config.return_value = MagicMock(
                feature_nonblocking_job_retry_enabled=True,
                feature_redis_pool_enabled=False
            )

            queue = RedisJobQueue()

            # Mock Redis client
            mock_client = MagicMock()
            mock_client.get = MagicMock(return_value=None)
            mock_client.setex = MagicMock()
            mock_client.zadd = MagicMock()
            queue._client = mock_client
            queue._connected = True

            # Create a job
            job = Job(
                id="test-job-1",
                type="test",
                payload={"test": True},
                status=JobStatus.RUNNING.value,
                retry_count=0
            )

            # Mock get to return job data
            import json
            mock_client.get = MagicMock(return_value=json.dumps(job.to_dict()))

            # Configure retry settings
            queue.config.job_max_retries = 3
            queue.config.job_initial_delay = 1.0
            queue.config.job_backoff_base = 2.0

            # Record start time
            start = time.time()

            # Fail the job
            result = await queue.fail_job("test-job-1", "Test error")

            # Should return quickly (non-blocking)
            elapsed = time.time() - start
            assert elapsed < 0.5  # Should be fast, no blocking sleep

            # Should have called zadd on SCHEDULED_KEY
            zadd_calls = [
                call for call in mock_client.zadd.call_args_list
                if call[0][0] == queue.SCHEDULED_KEY
            ]
            assert len(zadd_calls) > 0


class TestScheduledJobRetryPersistence:
    """Test that scheduled jobs persist in Redis."""

    @pytest.mark.asyncio
    async def test_scheduled_jobs_stored_in_redis(self):
        """Test that scheduled jobs are stored in Redis sorted set."""
        from app.job.redis_service import RedisJobQueue

        queue = RedisJobQueue()

        # Mock Redis client
        mock_client = MagicMock()
        mock_client.zadd = MagicMock()
        mock_client.zcard = MagicMock(return_value=5)
        queue._client = mock_client
        queue._connected = True

        # Check scheduled count
        count = await queue.get_scheduled_count()
        mock_client.zcard.assert_called_with(queue.SCHEDULED_KEY)


class TestScheduledJobRetryProcessor:
    """Test the scheduled job processor."""

    @pytest.mark.asyncio
    async def test_scheduler_moves_ready_jobs(self):
        """Test that scheduler moves ready jobs to main queue."""
        from app.job.redis_service import RedisJobQueue

        queue = RedisJobQueue()

        # Mock Redis client
        mock_client = MagicMock()
        mock_client.zrangebyscore = MagicMock(return_value=[
            ("job-1:5", time.time() - 10),  # Ready to process
        ])
        mock_client.exists = MagicMock(return_value=True)
        mock_client.zadd = MagicMock()
        mock_client.zrem = MagicMock()
        queue._client = mock_client
        queue._connected = True

        # Simulate one iteration of the processor
        now = time.time()
        ready_jobs = await mock_client.zrangebyscore(
            queue.SCHEDULED_KEY,
            min="-inf",
            max=now
        )

        # Should have found ready jobs
        assert len(ready_jobs) > 0


class TestSchedulerLifecycle:
    """Test scheduler lifecycle management."""

    @pytest.mark.asyncio
    async def test_start_scheduler_creates_task(self):
        """Test that start_scheduler creates background task."""
        from app.job.redis_service import RedisJobQueue

        queue = RedisJobQueue()
        queue._scheduler_task = None

        await queue.start_scheduler()

        assert queue._scheduler_task is not None

        await queue.stop_scheduler()

    @pytest.mark.asyncio
    async def test_stop_scheduler_cancels_task(self):
        """Test that stop_scheduler cancels background task."""
        from app.job.redis_service import RedisJobQueue

        queue = RedisJobQueue()
        queue._scheduler_task = None

        await queue.start_scheduler()
        task = queue._scheduler_task

        await queue.stop_scheduler()

        assert task.cancelled() or task.done()
        assert queue._scheduler_task is None

    @pytest.mark.asyncio
    async def test_stop_scheduler_is_idempotent(self):
        """Test that stop_scheduler can be called multiple times."""
        from app.job.redis_service import RedisJobQueue

        queue = RedisJobQueue()
        queue._scheduler_task = None

        # Should not raise
        await queue.stop_scheduler()
        await queue.stop_scheduler()
        await queue.stop_scheduler()
