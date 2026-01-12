"""Human review queue system."""

import asyncio
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set

import structlog
from pydantic import BaseModel, Field

from human_loop.models import (
    HumanTask,
    HumanUser,
    TaskStatus,
    TaskPriority,
    TaskType,
    TaskContext,
    DecisionType,
    DecisionOption,
    HumanDecision,
    ReviewResult,
    EscalationLevel,
)

logger = structlog.get_logger(__name__)


class QueueConfig(BaseModel):
    """Queue configuration."""

    max_size: int = Field(default=10000, ge=1)
    default_timeout: float = Field(default=3600.0, gt=0, description="Default timeout in seconds")
    default_priority: TaskPriority = Field(default=TaskPriority.MEDIUM)
    auto_expire: bool = Field(default=True)
    expire_check_interval: float = Field(default=60.0, gt=0)
    max_assignments_per_user: int = Field(default=10, ge=1)
    reassign_on_timeout: bool = Field(default=True)


class QueueMetrics(BaseModel):
    """Metrics for the queue."""

    total_tasks_created: int = 0
    total_tasks_completed: int = 0
    total_tasks_expired: int = 0
    total_tasks_cancelled: int = 0
    current_pending: int = 0
    current_assigned: int = 0
    avg_wait_time_seconds: float = 0.0
    avg_completion_time_seconds: float = 0.0

    # By priority
    pending_by_priority: Dict[str, int] = Field(default_factory=dict)

    # By type
    pending_by_type: Dict[str, int] = Field(default_factory=dict)


class TaskQueue:
    """Human task queue."""

    def __init__(
        self,
        name: str = "default",
        config: Optional[QueueConfig] = None,
    ):
        """Initialize task queue.

        Args:
            name: Queue name
            config: Queue configuration
        """
        self.name = name
        self.config = config or QueueConfig()

        # Task storage
        self._tasks: Dict[str, HumanTask] = {}
        self._pending_tasks: List[str] = []  # Ordered by priority/time

        # User management
        self._users: Dict[str, HumanUser] = {}
        self._user_assignments: Dict[str, Set[str]] = defaultdict(set)

        # Metrics
        self._metrics = QueueMetrics()
        self._completion_times: List[float] = []
        self._wait_times: List[float] = []

        # Event handlers
        self._listeners: Dict[str, List[Callable]] = defaultdict(list)

        # Background tasks
        self._running = False
        self._expire_task: Optional[asyncio.Task] = None

    @property
    def metrics(self) -> QueueMetrics:
        """Get metrics."""
        return self._metrics

    @property
    def size(self) -> int:
        """Get queue size."""
        return len(self._tasks)

    @property
    def pending_count(self) -> int:
        """Get pending task count."""
        return len(self._pending_tasks)

    def on(self, event: str, callback: Callable):
        """Register event listener.

        Args:
            event: Event name (task_created, task_assigned, task_completed, etc.)
            callback: Callback function
        """
        self._listeners[event].append(callback)

    async def _emit(self, event: str, data: Any = None):
        """Emit event to listeners."""
        for callback in self._listeners.get(event, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(data)
                else:
                    callback(data)
            except Exception as e:
                logger.warning(f"Event listener error: {e}")

    def register_user(self, user: HumanUser):
        """Register a human user.

        Args:
            user: User to register
        """
        self._users[user.id] = user
        logger.info(f"Registered user: {user.id}")

    def unregister_user(self, user_id: str):
        """Unregister a user.

        Args:
            user_id: User ID to unregister
        """
        if user_id in self._users:
            del self._users[user_id]
            # Unassign their tasks
            for task_id in list(self._user_assignments.get(user_id, [])):
                task = self._tasks.get(task_id)
                if task:
                    asyncio.create_task(self.unassign_task(task_id))

    async def create_task(
        self,
        task_type: TaskType,
        title: str,
        description: Optional[str] = None,
        instructions: Optional[str] = None,
        context: Optional[TaskContext] = None,
        priority: Optional[TaskPriority] = None,
        timeout_seconds: Optional[float] = None,
        decision_type: Optional[DecisionType] = None,
        options: Optional[List[DecisionOption]] = None,
        require_comment: bool = False,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> HumanTask:
        """Create a new task.

        Args:
            task_type: Type of task
            title: Task title
            description: Task description
            instructions: Instructions for human
            context: Task context
            priority: Task priority
            timeout_seconds: Timeout in seconds
            decision_type: Type of decision required
            options: Decision options
            require_comment: Whether comment is required
            tags: Task tags
            metadata: Additional metadata

        Returns:
            Created task
        """
        if len(self._tasks) >= self.config.max_size:
            raise RuntimeError(f"Queue '{self.name}' is full")

        task = HumanTask(
            task_type=task_type,
            title=title,
            description=description,
            instructions=instructions,
            context=context or TaskContext(),
            priority=priority or self.config.default_priority,
            timeout_seconds=timeout_seconds or self.config.default_timeout,
            decision_type=decision_type,
            options=options or [],
            require_comment=require_comment,
            tags=tags or [],
            metadata=metadata or {},
        )

        # Set due date based on timeout
        if task.timeout_seconds:
            task.due_at = datetime.utcnow() + timedelta(seconds=task.timeout_seconds)

        self._tasks[task.id] = task
        self._add_to_pending(task)

        # Update metrics
        self._metrics.total_tasks_created += 1
        self._metrics.current_pending += 1
        self._update_priority_metrics()
        self._update_type_metrics()

        logger.info(
            "Task created",
            task_id=task.id,
            task_type=task_type.value,
            priority=task.priority.value,
        )

        await self._emit("task_created", task)
        return task

    def _add_to_pending(self, task: HumanTask):
        """Add task to pending list maintaining priority order."""
        priority_order = {
            TaskPriority.CRITICAL: 0,
            TaskPriority.URGENT: 1,
            TaskPriority.HIGH: 2,
            TaskPriority.MEDIUM: 3,
            TaskPriority.LOW: 4,
        }

        # Find insertion point
        insert_idx = 0
        for i, task_id in enumerate(self._pending_tasks):
            existing = self._tasks.get(task_id)
            if existing:
                if priority_order[task.priority] < priority_order[existing.priority]:
                    insert_idx = i
                    break
                elif priority_order[task.priority] == priority_order[existing.priority]:
                    if task.created_at < existing.created_at:
                        insert_idx = i
                        break
            insert_idx = i + 1

        self._pending_tasks.insert(insert_idx, task.id)

    async def get_task(self, task_id: str) -> Optional[HumanTask]:
        """Get a task by ID.

        Args:
            task_id: Task ID

        Returns:
            Task or None
        """
        return self._tasks.get(task_id)

    async def assign_task(
        self,
        task_id: str,
        user_id: str,
    ) -> bool:
        """Assign task to user.

        Args:
            task_id: Task ID
            user_id: User ID

        Returns:
            True if assigned
        """
        task = self._tasks.get(task_id)
        if not task:
            return False

        if task.status != TaskStatus.PENDING:
            return False

        user = self._users.get(user_id)
        if not user:
            logger.warning(f"Unknown user: {user_id}")
            return False

        # Check user capacity
        current_assignments = len(self._user_assignments.get(user_id, set()))
        if current_assignments >= user.max_concurrent_tasks:
            logger.warning(f"User {user_id} at max capacity")
            return False

        # Assign
        task.status = TaskStatus.ASSIGNED
        task.assigned_to = user_id
        task.assigned_at = datetime.utcnow()
        task.updated_at = datetime.utcnow()

        if task_id in self._pending_tasks:
            self._pending_tasks.remove(task_id)

        self._user_assignments[user_id].add(task_id)

        # Update metrics
        self._metrics.current_pending -= 1
        self._metrics.current_assigned += 1

        logger.info(
            "Task assigned",
            task_id=task_id,
            user_id=user_id,
        )

        await self._emit("task_assigned", {"task": task, "user_id": user_id})
        return True

    async def unassign_task(self, task_id: str) -> bool:
        """Unassign a task.

        Args:
            task_id: Task ID

        Returns:
            True if unassigned
        """
        task = self._tasks.get(task_id)
        if not task:
            return False

        if task.assigned_to:
            self._user_assignments[task.assigned_to].discard(task_id)

        task.status = TaskStatus.PENDING
        old_assignee = task.assigned_to
        task.assigned_to = None
        task.assigned_at = None
        task.updated_at = datetime.utcnow()

        self._add_to_pending(task)

        # Update metrics
        self._metrics.current_pending += 1
        self._metrics.current_assigned -= 1

        logger.info(
            "Task unassigned",
            task_id=task_id,
            old_assignee=old_assignee,
        )

        await self._emit("task_unassigned", task)
        return True

    async def claim_next_task(
        self,
        user_id: str,
        task_types: Optional[List[TaskType]] = None,
        priorities: Optional[List[TaskPriority]] = None,
    ) -> Optional[HumanTask]:
        """Claim the next available task.

        Args:
            user_id: User claiming task
            task_types: Filter by task types
            priorities: Filter by priorities

        Returns:
            Claimed task or None
        """
        user = self._users.get(user_id)
        if not user:
            return None

        # Check capacity
        current = len(self._user_assignments.get(user_id, set()))
        if current >= user.max_concurrent_tasks:
            return None

        # Find matching task
        for task_id in self._pending_tasks:
            task = self._tasks.get(task_id)
            if not task or task.status != TaskStatus.PENDING:
                continue

            # Apply filters
            if task_types and task.task_type not in task_types:
                continue
            if priorities and task.priority not in priorities:
                continue

            # Check skill match
            if task.tags and user.skills:
                if not any(skill in task.tags for skill in user.skills):
                    continue

            # Assign task
            if await self.assign_task(task_id, user_id):
                return task

        return None

    async def complete_task(
        self,
        task_id: str,
        user_id: str,
        result: Dict[str, Any],
        status: TaskStatus = TaskStatus.COMPLETED,
        comment: Optional[str] = None,
    ) -> bool:
        """Complete a task.

        Args:
            task_id: Task ID
            user_id: User completing task
            result: Task result
            status: Final status
            comment: Optional comment

        Returns:
            True if completed
        """
        task = self._tasks.get(task_id)
        if not task:
            return False

        if task.assigned_to != user_id:
            logger.warning(f"Task {task_id} not assigned to {user_id}")
            return False

        task.status = status
        task.result = result
        task.human_comment = comment
        task.completed_at = datetime.utcnow()
        task.updated_at = datetime.utcnow()

        # Update assignments
        self._user_assignments[user_id].discard(task_id)

        # Update metrics
        self._metrics.current_assigned -= 1
        self._metrics.total_tasks_completed += 1

        # Track times
        wait_time = (task.assigned_at - task.created_at).total_seconds() if task.assigned_at else 0
        completion_time = task.wait_time_seconds

        self._wait_times.append(wait_time)
        self._completion_times.append(completion_time)

        # Update averages
        if self._wait_times:
            self._metrics.avg_wait_time_seconds = sum(self._wait_times) / len(self._wait_times)
        if self._completion_times:
            self._metrics.avg_completion_time_seconds = sum(self._completion_times) / len(self._completion_times)

        logger.info(
            "Task completed",
            task_id=task_id,
            user_id=user_id,
            status=status.value,
        )

        await self._emit("task_completed", task)
        return True

    async def submit_decision(
        self,
        task_id: str,
        user_id: str,
        decision: HumanDecision,
    ) -> bool:
        """Submit a decision for a task.

        Args:
            task_id: Task ID
            user_id: User ID
            decision: Decision made

        Returns:
            True if submitted
        """
        task = self._tasks.get(task_id)
        if not task:
            return False

        result = {
            "decision_id": decision.id,
            "decision_type": decision.decision_type.value,
            "selected_options": decision.selected_options,
            "value": decision.value,
            "confidence": decision.confidence,
        }

        return await self.complete_task(
            task_id,
            user_id,
            result,
            TaskStatus.COMPLETED,
            decision.comment,
        )

    async def approve_task(
        self,
        task_id: str,
        user_id: str,
        comment: Optional[str] = None,
    ) -> bool:
        """Approve a task.

        Args:
            task_id: Task ID
            user_id: User ID
            comment: Optional comment

        Returns:
            True if approved
        """
        return await self.complete_task(
            task_id,
            user_id,
            {"approved": True},
            TaskStatus.APPROVED,
            comment,
        )

    async def reject_task(
        self,
        task_id: str,
        user_id: str,
        reason: str,
        comment: Optional[str] = None,
    ) -> bool:
        """Reject a task.

        Args:
            task_id: Task ID
            user_id: User ID
            reason: Rejection reason
            comment: Optional comment

        Returns:
            True if rejected
        """
        return await self.complete_task(
            task_id,
            user_id,
            {"approved": False, "reason": reason},
            TaskStatus.REJECTED,
            comment,
        )

    async def cancel_task(self, task_id: str, reason: str = "") -> bool:
        """Cancel a task.

        Args:
            task_id: Task ID
            reason: Cancellation reason

        Returns:
            True if cancelled
        """
        task = self._tasks.get(task_id)
        if not task:
            return False

        if task.assigned_to:
            self._user_assignments[task.assigned_to].discard(task_id)

        if task_id in self._pending_tasks:
            self._pending_tasks.remove(task_id)
            self._metrics.current_pending -= 1
        elif task.status == TaskStatus.ASSIGNED:
            self._metrics.current_assigned -= 1

        task.status = TaskStatus.CANCELLED
        task.updated_at = datetime.utcnow()
        task.metadata["cancel_reason"] = reason

        self._metrics.total_tasks_cancelled += 1

        logger.info("Task cancelled", task_id=task_id, reason=reason)
        await self._emit("task_cancelled", task)
        return True

    async def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        task_type: Optional[TaskType] = None,
        assigned_to: Optional[str] = None,
        priority: Optional[TaskPriority] = None,
        limit: int = 100,
    ) -> List[HumanTask]:
        """List tasks with filters.

        Args:
            status: Filter by status
            task_type: Filter by type
            assigned_to: Filter by assignee
            priority: Filter by priority
            limit: Max results

        Returns:
            List of tasks
        """
        tasks = list(self._tasks.values())

        if status:
            tasks = [t for t in tasks if t.status == status]
        if task_type:
            tasks = [t for t in tasks if t.task_type == task_type]
        if assigned_to:
            tasks = [t for t in tasks if t.assigned_to == assigned_to]
        if priority:
            tasks = [t for t in tasks if t.priority == priority]

        tasks.sort(key=lambda t: t.created_at, reverse=True)
        return tasks[:limit]

    async def get_user_tasks(self, user_id: str) -> List[HumanTask]:
        """Get tasks assigned to user.

        Args:
            user_id: User ID

        Returns:
            List of assigned tasks
        """
        task_ids = self._user_assignments.get(user_id, set())
        return [self._tasks[tid] for tid in task_ids if tid in self._tasks]

    def _update_priority_metrics(self):
        """Update priority breakdown metrics."""
        counts: Dict[str, int] = defaultdict(int)
        for task_id in self._pending_tasks:
            task = self._tasks.get(task_id)
            if task:
                counts[task.priority.value] += 1
        self._metrics.pending_by_priority = dict(counts)

    def _update_type_metrics(self):
        """Update type breakdown metrics."""
        counts: Dict[str, int] = defaultdict(int)
        for task_id in self._pending_tasks:
            task = self._tasks.get(task_id)
            if task:
                counts[task.task_type.value] += 1
        self._metrics.pending_by_type = dict(counts)

    async def _expire_loop(self):
        """Background loop to expire old tasks."""
        while self._running:
            now = datetime.utcnow()

            for task_id in list(self._pending_tasks):
                task = self._tasks.get(task_id)
                if task and task.is_expired:
                    task.status = TaskStatus.EXPIRED
                    task.updated_at = now
                    self._pending_tasks.remove(task_id)
                    self._metrics.current_pending -= 1
                    self._metrics.total_tasks_expired += 1

                    logger.info("Task expired", task_id=task_id)
                    await self._emit("task_expired", task)

            # Also check assigned tasks
            if self.config.reassign_on_timeout:
                for user_id, task_ids in list(self._user_assignments.items()):
                    for task_id in list(task_ids):
                        task = self._tasks.get(task_id)
                        if task and task.due_at and now > task.due_at:
                            await self.unassign_task(task_id)

            self._update_priority_metrics()
            self._update_type_metrics()

            await asyncio.sleep(self.config.expire_check_interval)

    async def start(self):
        """Start queue background tasks."""
        if self._running:
            return

        self._running = True
        if self.config.auto_expire:
            self._expire_task = asyncio.create_task(self._expire_loop())

        logger.info(f"Task queue '{self.name}' started")

    async def stop(self):
        """Stop queue background tasks."""
        self._running = False
        if self._expire_task:
            self._expire_task.cancel()
            try:
                await self._expire_task
            except asyncio.CancelledError:
                pass

        logger.info(f"Task queue '{self.name}' stopped")

    def get_status(self) -> Dict[str, Any]:
        """Get queue status.

        Returns:
            Status dict
        """
        return {
            "name": self.name,
            "running": self._running,
            "size": self.size,
            "pending": self.pending_count,
            "users": len(self._users),
            "metrics": self._metrics.model_dump(),
        }


# Global queue registry
_queues: Dict[str, TaskQueue] = {}


def get_task_queue(
    name: str = "default",
    config: Optional[QueueConfig] = None,
) -> TaskQueue:
    """Get or create a task queue.

    Args:
        name: Queue name
        config: Queue configuration

    Returns:
        TaskQueue instance
    """
    if name not in _queues:
        _queues[name] = TaskQueue(name, config)
    return _queues[name]
