"""Dead letter queue for failed operations."""

import asyncio
import json
import uuid
from collections import deque
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

from resilience.errors import ErrorRecord, ErrorContext

logger = structlog.get_logger(__name__)


class DeadLetterStatus(str, Enum):
    """Dead letter entry status."""

    PENDING = "pending"  # Waiting to be processed
    PROCESSING = "processing"  # Currently being retried
    COMPLETED = "completed"  # Successfully processed
    FAILED = "failed"  # Permanently failed
    EXPIRED = "expired"  # Expired before processing


class DeadLetterEntry(BaseModel):
    """Entry in the dead letter queue."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    operation: str = Field(..., description="Operation that failed")
    payload: Dict[str, Any] = Field(default_factory=dict)
    error_message: str = Field(..., description="Original error message")
    error_type: str = Field(default="", description="Error type")
    context: ErrorContext = Field(default_factory=ErrorContext)

    status: DeadLetterStatus = Field(default=DeadLetterStatus.PENDING)
    retry_count: int = Field(default=0)
    max_retries: int = Field(default=3)

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    last_retry_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_retriable(self) -> bool:
        """Check if entry can be retried."""
        if self.status not in {DeadLetterStatus.PENDING, DeadLetterStatus.FAILED}:
            return False
        if self.retry_count >= self.max_retries:
            return False
        if self.expires_at and datetime.utcnow() > self.expires_at:
            return False
        return True

    @property
    def age_seconds(self) -> float:
        """Get age in seconds."""
        return (datetime.utcnow() - self.created_at).total_seconds()


class DeadLetterConfig(BaseModel):
    """Dead letter queue configuration."""

    max_size: int = Field(default=10000, ge=1, description="Maximum queue size")
    default_ttl: float = Field(default=86400.0, gt=0, description="Default TTL in seconds")
    default_max_retries: int = Field(default=3, ge=0, description="Default max retries")
    retry_delay: float = Field(default=60.0, ge=0, description="Delay between retries")
    batch_size: int = Field(default=10, ge=1, description="Batch size for processing")
    cleanup_interval: float = Field(default=3600.0, gt=0, description="Cleanup interval")


class DeadLetterMetrics(BaseModel):
    """Metrics for dead letter queue."""

    total_entries: int = 0
    pending_entries: int = 0
    processing_entries: int = 0
    completed_entries: int = 0
    failed_entries: int = 0
    expired_entries: int = 0
    total_retries: int = 0
    successful_retries: int = 0

    def record_added(self):
        """Record entry added."""
        self.total_entries += 1
        self.pending_entries += 1

    def record_processing(self):
        """Record entry being processed."""
        self.pending_entries -= 1
        self.processing_entries += 1

    def record_completed(self):
        """Record successful completion."""
        self.processing_entries -= 1
        self.completed_entries += 1

    def record_failed(self):
        """Record permanent failure."""
        self.processing_entries -= 1
        self.failed_entries += 1

    def record_retry(self, success: bool):
        """Record retry attempt."""
        self.total_retries += 1
        if success:
            self.successful_retries += 1

    def record_expired(self):
        """Record expired entry."""
        self.pending_entries -= 1
        self.expired_entries += 1


class DeadLetterQueue:
    """In-memory dead letter queue."""

    def __init__(
        self,
        name: str = "default",
        config: Optional[DeadLetterConfig] = None,
    ):
        """Initialize dead letter queue.

        Args:
            name: Queue name
            config: Configuration
        """
        self.name = name
        self.config = config or DeadLetterConfig()
        self._queue: Dict[str, DeadLetterEntry] = {}
        self._metrics = DeadLetterMetrics()
        self._handlers: Dict[str, Callable] = {}
        self._listeners: List[Callable] = []
        self._processing_task: Optional[asyncio.Task] = None
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False

    @property
    def metrics(self) -> DeadLetterMetrics:
        """Get metrics."""
        return self._metrics

    @property
    def size(self) -> int:
        """Get queue size."""
        return len(self._queue)

    def register_handler(self, operation: str, handler: Callable):
        """Register handler for operation.

        Args:
            operation: Operation name
            handler: Handler function
        """
        self._handlers[operation] = handler

    def add_listener(self, callback: Callable):
        """Add event listener."""
        self._listeners.append(callback)

    async def _notify_listeners(self, event: str, data: Any = None):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(self, event, data)
                else:
                    listener(self, event, data)
            except Exception as e:
                logger.warning("DLQ listener error", error=str(e))

    async def add(
        self,
        operation: str,
        payload: Dict[str, Any],
        error: Exception,
        context: Optional[ErrorContext] = None,
        max_retries: Optional[int] = None,
        ttl: Optional[float] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DeadLetterEntry:
        """Add entry to dead letter queue.

        Args:
            operation: Operation name
            payload: Operation payload
            error: Exception that caused failure
            context: Error context
            max_retries: Max retry attempts
            ttl: Time to live in seconds
            tags: Tags for categorization
            metadata: Additional metadata

        Returns:
            Created entry
        """
        if len(self._queue) >= self.config.max_size:
            # Remove oldest expired or failed entries
            await self._cleanup_old_entries()

        if len(self._queue) >= self.config.max_size:
            raise RuntimeError(f"Dead letter queue '{self.name}' is full")

        entry = DeadLetterEntry(
            operation=operation,
            payload=payload,
            error_message=str(error),
            error_type=type(error).__name__,
            context=context or ErrorContext(),
            max_retries=max_retries or self.config.default_max_retries,
            expires_at=datetime.utcnow() + timedelta(seconds=ttl or self.config.default_ttl),
            tags=tags or [],
            metadata=metadata or {},
        )

        self._queue[entry.id] = entry
        self._metrics.record_added()

        logger.info(
            "Added to dead letter queue",
            queue=self.name,
            entry_id=entry.id,
            operation=operation,
        )

        await self._notify_listeners("entry_added", entry)

        return entry

    async def get(self, entry_id: str) -> Optional[DeadLetterEntry]:
        """Get entry by ID.

        Args:
            entry_id: Entry ID

        Returns:
            Entry or None
        """
        return self._queue.get(entry_id)

    async def list_entries(
        self,
        status: Optional[DeadLetterStatus] = None,
        operation: Optional[str] = None,
        limit: int = 100,
    ) -> List[DeadLetterEntry]:
        """List entries.

        Args:
            status: Filter by status
            operation: Filter by operation
            limit: Max entries

        Returns:
            List of entries
        """
        entries = list(self._queue.values())

        if status:
            entries = [e for e in entries if e.status == status]
        if operation:
            entries = [e for e in entries if e.operation == operation]

        entries.sort(key=lambda e: e.created_at)
        return entries[:limit]

    async def retry(self, entry_id: str) -> bool:
        """Retry a dead letter entry.

        Args:
            entry_id: Entry ID

        Returns:
            True if successful
        """
        entry = self._queue.get(entry_id)
        if not entry:
            return False

        if not entry.is_retriable:
            logger.warning(
                "Entry not retriable",
                entry_id=entry_id,
                status=entry.status,
                retry_count=entry.retry_count,
            )
            return False

        handler = self._handlers.get(entry.operation)
        if not handler:
            logger.error(
                "No handler for operation",
                operation=entry.operation,
            )
            return False

        entry.status = DeadLetterStatus.PROCESSING
        entry.retry_count += 1
        entry.last_retry_at = datetime.utcnow()
        entry.updated_at = datetime.utcnow()
        self._metrics.record_processing()

        try:
            if asyncio.iscoroutinefunction(handler):
                await handler(entry.payload)
            else:
                handler(entry.payload)

            entry.status = DeadLetterStatus.COMPLETED
            entry.completed_at = datetime.utcnow()
            entry.updated_at = datetime.utcnow()
            self._metrics.record_completed()
            self._metrics.record_retry(success=True)

            logger.info(
                "Dead letter retry successful",
                entry_id=entry_id,
                operation=entry.operation,
            )

            await self._notify_listeners("retry_success", entry)
            return True

        except Exception as e:
            entry.error_message = str(e)
            entry.updated_at = datetime.utcnow()
            self._metrics.record_retry(success=False)

            if entry.retry_count >= entry.max_retries:
                entry.status = DeadLetterStatus.FAILED
                self._metrics.record_failed()
                await self._notify_listeners("permanently_failed", entry)
            else:
                entry.status = DeadLetterStatus.PENDING
                self._metrics.pending_entries += 1
                self._metrics.processing_entries -= 1

            logger.warning(
                "Dead letter retry failed",
                entry_id=entry_id,
                operation=entry.operation,
                error=str(e),
            )

            await self._notify_listeners("retry_failed", entry)
            return False

    async def delete(self, entry_id: str) -> bool:
        """Delete an entry.

        Args:
            entry_id: Entry ID

        Returns:
            True if deleted
        """
        if entry_id in self._queue:
            del self._queue[entry_id]
            return True
        return False

    async def purge(
        self,
        status: Optional[DeadLetterStatus] = None,
        older_than: Optional[timedelta] = None,
    ) -> int:
        """Purge entries.

        Args:
            status: Purge only this status
            older_than: Purge entries older than this

        Returns:
            Number of entries purged
        """
        to_delete = []
        cutoff = datetime.utcnow() - older_than if older_than else None

        for entry_id, entry in self._queue.items():
            if status and entry.status != status:
                continue
            if cutoff and entry.created_at > cutoff:
                continue
            to_delete.append(entry_id)

        for entry_id in to_delete:
            del self._queue[entry_id]

        logger.info(
            "Purged dead letter entries",
            queue=self.name,
            count=len(to_delete),
        )

        return len(to_delete)

    async def _cleanup_old_entries(self):
        """Clean up old entries."""
        now = datetime.utcnow()
        to_delete = []

        for entry_id, entry in self._queue.items():
            # Mark expired
            if entry.expires_at and now > entry.expires_at:
                if entry.status == DeadLetterStatus.PENDING:
                    entry.status = DeadLetterStatus.EXPIRED
                    self._metrics.record_expired()

            # Remove completed/expired/failed older than 1 hour
            if entry.status in {
                DeadLetterStatus.COMPLETED,
                DeadLetterStatus.EXPIRED,
                DeadLetterStatus.FAILED,
            }:
                if (now - entry.updated_at).total_seconds() > 3600:
                    to_delete.append(entry_id)

        for entry_id in to_delete:
            del self._queue[entry_id]

    async def start_processing(self):
        """Start automatic processing."""
        if self._running:
            return

        self._running = True
        self._processing_task = asyncio.create_task(self._process_loop())
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("Dead letter queue processing started", queue=self.name)

    async def stop_processing(self):
        """Stop automatic processing."""
        self._running = False
        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        logger.info("Dead letter queue processing stopped", queue=self.name)

    async def _process_loop(self):
        """Main processing loop."""
        while self._running:
            pending = await self.list_entries(
                status=DeadLetterStatus.PENDING,
                limit=self.config.batch_size,
            )

            for entry in pending:
                if entry.is_retriable:
                    await self.retry(entry.id)

            await asyncio.sleep(self.config.retry_delay)

    async def _cleanup_loop(self):
        """Cleanup loop."""
        while self._running:
            await self._cleanup_old_entries()
            await asyncio.sleep(self.config.cleanup_interval)

    def get_status(self) -> Dict[str, Any]:
        """Get queue status.

        Returns:
            Status dict
        """
        return {
            "name": self.name,
            "size": self.size,
            "running": self._running,
            "metrics": {
                "total_entries": self._metrics.total_entries,
                "pending_entries": self._metrics.pending_entries,
                "processing_entries": self._metrics.processing_entries,
                "completed_entries": self._metrics.completed_entries,
                "failed_entries": self._metrics.failed_entries,
                "expired_entries": self._metrics.expired_entries,
                "total_retries": self._metrics.total_retries,
                "successful_retries": self._metrics.successful_retries,
            },
        }


# Global registry
_queues: Dict[str, DeadLetterQueue] = {}


def get_dead_letter_queue(
    name: str = "default",
    config: Optional[DeadLetterConfig] = None,
) -> DeadLetterQueue:
    """Get or create dead letter queue.

    Args:
        name: Queue name
        config: Configuration

    Returns:
        DeadLetterQueue instance
    """
    if name not in _queues:
        _queues[name] = DeadLetterQueue(name, config)
    return _queues[name]
