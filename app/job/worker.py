"""
Job Worker
Background worker for processing queued jobs
"""
import asyncio
import signal
from typing import Dict, Callable, Any, Optional
from datetime import datetime
import structlog

from .models import Job, JobType, JobResult
from .redis_service import RedisJobQueue, get_job_queue
from ..config.redis_config import RedisConfig, get_redis_config

logger = structlog.get_logger(__name__)


# Type alias for job handlers
JobHandler = Callable[[Job], Any]


class JobWorker:
    """
    Background worker for processing jobs from Redis queue.

    Features:
    - Multiple job type handlers
    - Graceful shutdown
    - Automatic cleanup of stuck jobs
    - Logging and metrics

    Usage:
        worker = JobWorker()

        # Register handlers
        @worker.handler("chat")
        async def handle_chat(job: Job):
            return {"response": "Hello!"}

        # Run worker
        await worker.run()
    """

    def __init__(
        self,
        queue: Optional[RedisJobQueue] = None,
        config: Optional[RedisConfig] = None
    ):
        """
        Initialize job worker.

        Args:
            queue: Redis job queue instance
            config: Redis configuration
        """
        self.config = config or get_redis_config()
        self._queue = queue
        self._handlers: Dict[str, JobHandler] = {}
        self._running = False
        self._shutdown_event = asyncio.Event()
        self._cleanup_task: Optional[asyncio.Task] = None

    async def get_queue(self) -> RedisJobQueue:
        """Get queue instance (lazy initialization)."""
        if self._queue is None:
            self._queue = await get_job_queue()
        return self._queue

    def handler(self, job_type: str):
        """
        Decorator to register job handler.

        Args:
            job_type: Type of job to handle

        Usage:
            @worker.handler("chat")
            async def handle_chat(job: Job):
                return {"response": "..."}
        """
        def decorator(func: JobHandler) -> JobHandler:
            self._handlers[job_type] = func
            logger.info("handler_registered", job_type=job_type)
            return func
        return decorator

    def register_handler(self, job_type: str, handler: JobHandler):
        """
        Register handler for job type.

        Args:
            job_type: Type of job
            handler: Handler function
        """
        self._handlers[job_type] = handler
        logger.info("handler_registered", job_type=job_type)

    async def run(self, dequeue_timeout: int = 30):
        """
        Run worker main loop.

        Args:
            dequeue_timeout: Timeout for blocking dequeue
        """
        self._running = True
        logger.info("worker_starting", handlers=list(self._handlers.keys()))

        # Setup signal handlers
        self._setup_signals()

        # Start cleanup task
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

        queue = await self.get_queue()

        while self._running:
            try:
                # Check for shutdown
                if self._shutdown_event.is_set():
                    break

                # Dequeue job
                job = await queue.dequeue_job(timeout=dequeue_timeout)

                if job is None:
                    continue

                # Process job
                await self._process_job(job)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("worker_error", error=str(e))
                await asyncio.sleep(1)

        # Cleanup
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        logger.info("worker_stopped")

    async def _process_job(self, job: Job):
        """
        Process a single job.

        Args:
            job: Job to process
        """
        start_time = datetime.utcnow()

        logger.info(
            "job_processing_started",
            job_id=job.id,
            job_type=job.type
        )

        queue = await self.get_queue()

        try:
            # Get handler
            handler = self._handlers.get(job.type)

            if handler is None:
                raise ValueError(f"No handler for job type: {job.type}")

            # Execute handler
            if asyncio.iscoroutinefunction(handler):
                result = await handler(job)
            else:
                result = handler(job)

            # Complete job
            await queue.complete_job(job.id, result)

            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000

            logger.info(
                "job_processing_completed",
                job_id=job.id,
                job_type=job.type,
                execution_time_ms=execution_time
            )

        except Exception as e:
            logger.error(
                "job_processing_failed",
                job_id=job.id,
                job_type=job.type,
                error=str(e)
            )
            await queue.fail_job(job.id, str(e))

    async def _cleanup_loop(self):
        """Background loop for cleaning up stuck jobs"""
        while self._running:
            try:
                await asyncio.sleep(self.config.job_cleanup_interval)

                if not self._running:
                    break

                queue = await self.get_queue()
                cleaned = await queue.cleanup_stuck_jobs(max_age_minutes=10)

                if cleaned > 0:
                    logger.info("cleanup_completed", cleaned_jobs=cleaned)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("cleanup_error", error=str(e))

    def _setup_signals(self):
        """Setup signal handlers for graceful shutdown"""
        try:
            loop = asyncio.get_running_loop()

            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, self._handle_signal)

        except (NotImplementedError, AttributeError):
            # Windows doesn't support add_signal_handler
            pass

    def _handle_signal(self):
        """Handle shutdown signal"""
        logger.info("shutdown_signal_received")
        self.stop()

    def stop(self):
        """Stop worker gracefully"""
        logger.info("worker_stopping")
        self._running = False
        self._shutdown_event.set()

    async def process_single(self, job: Job) -> JobResult:
        """
        Process a single job synchronously (for testing).

        Args:
            job: Job to process

        Returns:
            Job result
        """
        start_time = datetime.utcnow()

        try:
            handler = self._handlers.get(job.type)

            if handler is None:
                raise ValueError(f"No handler for job type: {job.type}")

            if asyncio.iscoroutinefunction(handler):
                result = await handler(job)
            else:
                result = handler(job)

            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000

            return JobResult(
                job_id=job.id,
                status="completed",
                result=result,
                execution_time_ms=execution_time
            )

        except Exception as e:
            return JobResult(
                job_id=job.id,
                status="failed",
                error=str(e)
            )


# Default handlers for common job types
def register_default_handlers(worker: JobWorker):
    """Register default job handlers"""

    @worker.handler(JobType.CHAT.value)
    async def handle_chat(job: Job):
        """Handle chat job - placeholder"""
        # This would call the actual chat agent
        query = job.payload.get("query", "")
        return {"response": f"Processed: {query}"}

    @worker.handler(JobType.TTS.value)
    async def handle_tts(job: Job):
        """Handle TTS job - placeholder"""
        text = job.payload.get("text", "")
        return {"audio_url": f"/audio/{job.id}.mp3"}

    @worker.handler(JobType.STT.value)
    async def handle_stt(job: Job):
        """Handle STT job - placeholder"""
        audio_url = job.payload.get("audio_url", "")
        return {"text": "Transcribed text"}

    @worker.handler(JobType.QUIZ.value)
    async def handle_quiz(job: Job):
        """Handle quiz job - placeholder"""
        topic = job.payload.get("topic", "")
        return {"quiz_id": f"quiz_{job.id}"}


# Create default worker instance
def create_worker() -> JobWorker:
    """Create worker with default handlers"""
    worker = JobWorker()
    register_default_handlers(worker)
    return worker
