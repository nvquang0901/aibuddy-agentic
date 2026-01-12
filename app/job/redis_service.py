"""
Redis Job Queue Service
Priority-based job queue with Redis backend
"""
import json
import time
import asyncio
from typing import Optional, Dict, Any, List
from datetime import datetime
import structlog

try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from .models import Job, JobStatus, JobPriority, JobResult, JobStats
from ..config.redis_config import RedisConfig, get_redis_config
from ..config.performance_config import get_performance_config
from ..redis import RedisPoolManager

logger = structlog.get_logger(__name__)


class RedisJobQueue:
    """
    Redis-based priority job queue.

    Features:
    - Priority queue using sorted set
    - Job status tracking
    - Automatic retry with exponential backoff
    - Dead letter queue for failed jobs
    - Job TTL for automatic cleanup

    Usage:
        queue = RedisJobQueue()
        await queue.connect()

        # Enqueue job
        job_id = await queue.enqueue_job("chat", {"query": "Hello"})

        # Dequeue and process
        job = await queue.dequeue_job()
        if job:
            try:
                result = await process(job)
                await queue.complete_job(job.id, result)
            except Exception as e:
                await queue.fail_job(job.id, str(e))
    """

    # Redis key prefixes
    QUEUE_KEY = "job_queue"
    SCHEDULED_KEY = "job_queue:scheduled"  # Scheduled jobs sorted set (Task 2.3.1)
    STATUS_PREFIX = "job_status:"
    DEAD_LETTER_KEY = "job_dead_letter"

    # Scheduler constants (Task 2.3.1)
    SCHEDULER_INTERVAL = 1.0  # Check scheduled jobs every second

    def __init__(self, config: Optional[RedisConfig] = None):
        """
        Initialize Redis job queue.

        Args:
            config: Redis configuration
        """
        if not REDIS_AVAILABLE:
            raise RuntimeError("redis package not installed")

        self.config = config or get_redis_config()
        self._client: Optional[redis.Redis] = None
        self._connected = False
        self._scheduler_task: Optional[asyncio.Task] = None  # Task 2.3.1

    @property
    def is_connected(self) -> bool:
        """Check if connected to Redis"""
        return self._connected and self._client is not None

    async def connect(self):
        """Connect to Redis server"""
        if self._connected:
            return

        try:
            # Use shared pool when feature flag enabled (Task 1.3.3)
            perf_config = get_performance_config()
            if perf_config.feature_redis_pool_enabled:
                self._client = await RedisPoolManager.get_client()
                logger.info("redis_job_queue_using_shared_pool")
            else:
                self._client = redis.from_url(
                    self.config.get_url(),
                    decode_responses=True
                )
            # Test connection
            await self._client.ping()
            self._connected = True
            logger.info("redis_connected", url=self.config.get_url())

            # Start scheduler for scheduled retries (Task 2.3.1)
            perf_config = get_performance_config()
            if perf_config.feature_nonblocking_job_retry_enabled:
                await self.start_scheduler()
        except Exception as e:
            logger.error("redis_connection_failed", error=str(e))
            raise

    async def disconnect(self):
        """Disconnect from Redis"""
        # Stop scheduler first (Task 2.3.1)
        await self.stop_scheduler()

        if self._client:
            # Don't close shared pool client - lifecycle managed by RedisPoolManager
            perf_config = get_performance_config()
            if not perf_config.feature_redis_pool_enabled:
                await self._client.close()
            self._client = None
            self._connected = False
            logger.info("redis_disconnected")

    async def enqueue_job(
        self,
        job_type: str,
        payload: Dict[str, Any],
        priority: int = JobPriority.NORMAL.value,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> str:
        """
        Add job to queue.

        Args:
            job_type: Type of job (chat, tts, stt, quiz)
            payload: Job data/parameters
            priority: Job priority (lower = higher)
            user_id: Optional user identifier
            session_id: Optional session identifier

        Returns:
            Job ID
        """
        if not self.is_connected:
            await self.connect()

        # Create job
        job = Job(
            type=job_type,
            payload=payload,
            priority=priority,
            user_id=user_id,
            session_id=session_id
        )

        # Store job data
        status_key = f"{self.STATUS_PREFIX}{job.id}"
        await self._client.setex(
            status_key,
            self.config.job_ttl,
            json.dumps(job.to_dict())
        )

        # Add to priority queue (score = priority + timestamp fraction for ordering)
        score = priority + (time.time() / 1e10)
        await self._client.zadd(self.QUEUE_KEY, {job.id: score})

        logger.info(
            "job_enqueued",
            job_id=job.id,
            job_type=job_type,
            priority=priority
        )

        return job.id

    async def dequeue_job(self, timeout: int = 30) -> Optional[Job]:
        """
        Get next job from queue (blocking).

        Args:
            timeout: Blocking timeout in seconds

        Returns:
            Job or None if timeout
        """
        if not self.is_connected:
            await self.connect()

        try:
            # Blocking pop from sorted set (lowest score = highest priority)
            result = await self._client.bzpopmin(self.QUEUE_KEY, timeout=timeout)

            if not result:
                return None

            _, job_id, _ = result

            # Get job data
            status_key = f"{self.STATUS_PREFIX}{job_id}"
            job_data = await self._client.get(status_key)

            if not job_data:
                logger.warning("job_data_not_found", job_id=job_id)
                return None

            job = Job.from_dict(json.loads(job_data))

            # Update status to running
            job.status = JobStatus.RUNNING.value
            job.started_at = datetime.utcnow()

            await self._client.setex(
                status_key,
                self.config.job_ttl,
                json.dumps(job.to_dict())
            )

            logger.info("job_dequeued", job_id=job.id, job_type=job.type)

            return job

        except asyncio.TimeoutError:
            return None
        except Exception as e:
            logger.error("dequeue_error", error=str(e))
            return None

    async def complete_job(
        self,
        job_id: str,
        result: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Mark job as completed.

        Args:
            job_id: Job identifier
            result: Job result data

        Returns:
            True if successful
        """
        if not self.is_connected:
            await self.connect()

        status_key = f"{self.STATUS_PREFIX}{job_id}"
        job_data = await self._client.get(status_key)

        if not job_data:
            logger.warning("complete_job_not_found", job_id=job_id)
            return False

        job = Job.from_dict(json.loads(job_data))
        job.status = JobStatus.COMPLETED.value
        job.completed_at = datetime.utcnow()
        job.result = result

        await self._client.setex(
            status_key,
            self.config.job_ttl,
            json.dumps(job.to_dict())
        )

        logger.info(
            "job_completed",
            job_id=job_id,
            execution_time_ms=self._calc_execution_time(job)
        )

        return True

    async def fail_job(self, job_id: str, error: str) -> bool:
        """
        Handle job failure with retry logic.

        Args:
            job_id: Job identifier
            error: Error message

        Returns:
            True if requeued, False if moved to dead letter
        """
        if not self.is_connected:
            await self.connect()

        status_key = f"{self.STATUS_PREFIX}{job_id}"
        job_data = await self._client.get(status_key)

        if not job_data:
            logger.warning("fail_job_not_found", job_id=job_id)
            return False

        job = Job.from_dict(json.loads(job_data))
        job.retry_count += 1
        job.error = error

        if job.is_retriable(self.config.job_max_retries):
            # Requeue with backoff
            job.status = JobStatus.PENDING.value
            job.started_at = None

            # Calculate backoff delay
            delay = self.config.job_initial_delay * (
                self.config.job_backoff_base ** (job.retry_count - 1)
            )
            delay = min(delay, 30)  # Cap at 30 seconds

            # Update job data
            await self._client.setex(
                status_key,
                self.config.job_ttl,
                json.dumps(job.to_dict())
            )

            # Requeue with lower priority
            new_priority = job.priority + job.retry_count

            # Task 2.3.1: Non-blocking scheduled retry
            perf_config = get_performance_config()
            if perf_config.feature_nonblocking_job_retry_enabled:
                # Use Redis ZADD for scheduled retry (non-blocking)
                scheduled_time = time.time() + delay
                await self._client.zadd(
                    self.SCHEDULED_KEY,
                    {f"{job_id}:{new_priority}": scheduled_time}
                )
                logger.info(
                    "job_scheduled_retry",
                    job_id=job_id,
                    retry_count=job.retry_count,
                    delay=delay,
                    scheduled_time=scheduled_time
                )
            else:
                # Legacy: Blocking sleep (for backward compatibility)
                score = new_priority + (time.time() / 1e10)
                await asyncio.sleep(delay)
                await self._client.zadd(self.QUEUE_KEY, {job_id: score})
                logger.info(
                    "job_requeued",
                    job_id=job_id,
                    retry_count=job.retry_count,
                    delay=delay
                )

            return True
        else:
            # Move to dead letter queue
            job.status = JobStatus.FAILED.value
            job.completed_at = datetime.utcnow()

            await self._client.setex(
                status_key,
                self.config.job_ttl * 10,  # Keep failed jobs longer
                json.dumps(job.to_dict())
            )

            # Add to dead letter queue
            await self._client.lpush(self.DEAD_LETTER_KEY, job_id)

            logger.error(
                "job_failed_permanently",
                job_id=job_id,
                retry_count=job.retry_count,
                error=error
            )

            return False

    async def get_job_status(self, job_id: str) -> Optional[Job]:
        """
        Get job status.

        Args:
            job_id: Job identifier

        Returns:
            Job or None if not found
        """
        if not self.is_connected:
            await self.connect()

        status_key = f"{self.STATUS_PREFIX}{job_id}"
        job_data = await self._client.get(status_key)

        if not job_data:
            return None

        return Job.from_dict(json.loads(job_data))

    async def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a pending job.

        Args:
            job_id: Job identifier

        Returns:
            True if cancelled
        """
        if not self.is_connected:
            await self.connect()

        # Remove from queue
        removed = await self._client.zrem(self.QUEUE_KEY, job_id)

        if removed:
            # Update status
            status_key = f"{self.STATUS_PREFIX}{job_id}"
            job_data = await self._client.get(status_key)

            if job_data:
                job = Job.from_dict(json.loads(job_data))
                job.status = JobStatus.CANCELLED.value
                job.completed_at = datetime.utcnow()

                await self._client.setex(
                    status_key,
                    self.config.job_ttl,
                    json.dumps(job.to_dict())
                )

            logger.info("job_cancelled", job_id=job_id)
            return True

        return False

    async def cleanup_stuck_jobs(self, max_age_minutes: int = 10) -> int:
        """
        Clean up stuck jobs (running too long).

        Args:
            max_age_minutes: Maximum age for running jobs

        Returns:
            Number of cleaned jobs
        """
        if not self.is_connected:
            await self.connect()

        cleaned = 0
        max_age = datetime.utcnow().timestamp() - (max_age_minutes * 60)

        # Scan for job status keys
        cursor = 0
        while True:
            cursor, keys = await self._client.scan(
                cursor,
                match=f"{self.STATUS_PREFIX}*",
                count=100
            )

            for key in keys:
                job_data = await self._client.get(key)
                if not job_data:
                    continue

                job = Job.from_dict(json.loads(job_data))

                # Check if stuck
                if (job.status == JobStatus.RUNNING.value and
                    job.started_at and
                    job.started_at.timestamp() < max_age):

                    await self.fail_job(job.id, "Job timeout - stuck in running state")
                    cleaned += 1

            if cursor == 0:
                break

        if cleaned > 0:
            logger.info("stuck_jobs_cleaned", count=cleaned)

        return cleaned

    async def get_stats(self) -> JobStats:
        """
        Get queue statistics.

        Returns:
            JobStats object
        """
        if not self.is_connected:
            await self.connect()

        stats = JobStats()

        # Count pending jobs
        stats.pending = await self._client.zcard(self.QUEUE_KEY)

        # Count dead letter jobs
        stats.dead_letter = await self._client.llen(self.DEAD_LETTER_KEY)

        # Count by status (scan all jobs)
        cursor = 0
        while True:
            cursor, keys = await self._client.scan(
                cursor,
                match=f"{self.STATUS_PREFIX}*",
                count=100
            )

            for key in keys:
                job_data = await self._client.get(key)
                if job_data:
                    job = Job.from_dict(json.loads(job_data))
                    if job.status == JobStatus.RUNNING.value:
                        stats.running += 1
                    elif job.status == JobStatus.COMPLETED.value:
                        stats.completed += 1
                    elif job.status == JobStatus.FAILED.value:
                        stats.failed += 1

            if cursor == 0:
                break

        return stats

    def _calc_execution_time(self, job: Job) -> Optional[float]:
        """Calculate execution time in milliseconds"""
        if job.started_at and job.completed_at:
            return (job.completed_at - job.started_at).total_seconds() * 1000
        return None

    # =========================================================================
    # Scheduled Job Retry (Task 2.3.1)
    # =========================================================================

    async def start_scheduler(self):
        """
        Start the background scheduler for processing scheduled jobs (Task 2.3.1).

        This replaces blocking sleep with a Redis sorted set approach.
        Jobs are stored with their scheduled execution time as the score.
        """
        if self._scheduler_task is not None:
            logger.warning("scheduler_already_running")
            return

        self._scheduler_task = asyncio.create_task(self._process_scheduled_jobs())
        logger.info("job_scheduler_started", interval=self.SCHEDULER_INTERVAL)

    async def stop_scheduler(self):
        """Stop the background scheduler (Task 2.3.1)."""
        if self._scheduler_task is not None:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
            self._scheduler_task = None
            logger.info("job_scheduler_stopped")

    async def _process_scheduled_jobs(self):
        """
        Background task to process scheduled jobs (Task 2.3.1).

        Moves jobs from the scheduled set to the main queue when their
        scheduled time has passed. This is non-blocking and persists
        across restarts (jobs are stored in Redis).
        """
        while True:
            try:
                await asyncio.sleep(self.SCHEDULER_INTERVAL)

                if not self.is_connected:
                    continue

                # Get jobs ready to be processed (score <= current time)
                now = time.time()
                ready_jobs = await self._client.zrangebyscore(
                    self.SCHEDULED_KEY,
                    min="-inf",
                    max=now,
                    withscores=True
                )

                if not ready_jobs:
                    continue

                moved_count = 0
                for job_data, _ in ready_jobs:
                    try:
                        # Parse job_id and priority from stored format
                        # Format: "job_id:priority"
                        parts = job_data.rsplit(":", 1)
                        if len(parts) != 2:
                            logger.warning("invalid_scheduled_job_format", data=job_data)
                            await self._client.zrem(self.SCHEDULED_KEY, job_data)
                            continue

                        job_id, priority_str = parts
                        priority = int(priority_str)

                        # Check if job still exists
                        status_key = f"{self.STATUS_PREFIX}{job_id}"
                        job_exists = await self._client.exists(status_key)

                        if job_exists:
                            # Move to main queue
                            score = priority + (time.time() / 1e10)
                            await self._client.zadd(self.QUEUE_KEY, {job_id: score})
                            moved_count += 1

                        # Remove from scheduled set
                        await self._client.zrem(self.SCHEDULED_KEY, job_data)

                    except Exception as e:
                        logger.error(
                            "process_scheduled_job_error",
                            job_data=job_data,
                            error=str(e)
                        )
                        # Remove invalid entry
                        await self._client.zrem(self.SCHEDULED_KEY, job_data)

                if moved_count > 0:
                    logger.info("scheduled_jobs_moved", count=moved_count)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("scheduler_error", error=str(e))

    async def get_scheduled_count(self) -> int:
        """
        Get the number of jobs waiting in the scheduled queue (Task 2.3.1).

        Returns:
            Number of scheduled jobs
        """
        if not self.is_connected:
            return 0

        return await self._client.zcard(self.SCHEDULED_KEY)


# Global queue instance
_queue: Optional[RedisJobQueue] = None


async def get_job_queue() -> RedisJobQueue:
    """Get or create global job queue instance"""
    global _queue
    if _queue is None:
        _queue = RedisJobQueue()
        await _queue.connect()
    return _queue
