"""Task Delegation - Agent-to-agent task handoff."""

import asyncio
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

from agent_communication.models import (
    DelegatedTask,
    TaskStatus,
    MessagePriority,
    Message,
    MessageType,
    AgentCard,
)
from agent_communication.bus import MessageBus, get_message_bus
from agent_communication.card import AgentCardManager, get_card_manager

logger = structlog.get_logger(__name__)


class DelegationPolicy(BaseModel):
    """Policy for task delegation."""

    # Selection criteria
    prefer_low_load: bool = Field(default=True)
    prefer_high_trust: bool = Field(default=True)
    require_capabilities: bool = Field(default=True)

    # Limits
    max_delegation_depth: int = Field(default=5)
    max_concurrent_delegations: int = Field(default=10)

    # Timeouts
    acceptance_timeout: float = Field(default=30.0)
    completion_timeout: float = Field(default=300.0)

    # Retry
    retry_on_rejection: bool = Field(default=True)
    max_retries: int = Field(default=3)

    # Fallback
    allow_self_execution: bool = Field(default=True)
    fallback_agent_id: Optional[str] = None


class DelegationResult(BaseModel):
    """Result of task delegation."""

    task_id: str
    success: bool
    delegate_id: Optional[str] = None
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    delegation_time_ms: float = 0.0
    execution_time_ms: float = 0.0


class TaskDelegator:
    """Manages task delegation between agents."""

    def __init__(
        self,
        agent_id: str,
        policy: Optional[DelegationPolicy] = None,
        bus: Optional[MessageBus] = None,
        card_manager: Optional[AgentCardManager] = None,
    ):
        """Initialize delegator.

        Args:
            agent_id: This agent's ID
            policy: Delegation policy
            bus: Message bus
            card_manager: Agent card manager
        """
        self.agent_id = agent_id
        self.policy = policy or DelegationPolicy()
        self.bus = bus or get_message_bus()
        self.card_manager = card_manager or get_card_manager()

        self._pending_tasks: Dict[str, DelegatedTask] = {}
        self._active_delegations: Dict[str, asyncio.Future] = {}
        self._task_handlers: Dict[str, Callable] = {}
        self._listeners: List[Callable] = []

        # Metrics
        self._delegated_count = 0
        self._accepted_count = 0
        self._rejected_count = 0
        self._completed_count = 0
        self._failed_count = 0

    async def start(self):
        """Start listening for delegation messages."""
        self.bus.subscribe(
            subscriber_id=self.agent_id,
            handler=self._handle_delegation_message,
            message_types=[MessageType.DELEGATION],
        )
        logger.info("Task delegator started", agent_id=self.agent_id)

    async def stop(self):
        """Stop delegator."""
        self.bus.unsubscribe(self.agent_id)
        logger.info("Task delegator stopped", agent_id=self.agent_id)

    def register_task_handler(self, task_type: str, handler: Callable):
        """Register handler for a task type.

        Args:
            task_type: Task type
            handler: Handler function
        """
        self._task_handlers[task_type] = handler
        logger.debug("Task handler registered", task_type=task_type)

    async def delegate(
        self,
        task: DelegatedTask,
        target_agent_id: Optional[str] = None,
        wait_for_completion: bool = True,
    ) -> DelegationResult:
        """Delegate a task to another agent.

        Args:
            task: Task to delegate
            target_agent_id: Target agent (None = auto-select)
            wait_for_completion: Wait for task completion

        Returns:
            DelegationResult
        """
        start_time = datetime.utcnow()
        self._delegated_count += 1

        # Check delegation depth
        if task.delegation_depth >= self.policy.max_delegation_depth:
            return DelegationResult(
                task_id=task.id,
                success=False,
                error=f"Max delegation depth ({self.policy.max_delegation_depth}) exceeded",
            )

        # Find target agent if not specified
        if not target_agent_id:
            target_agent_id = await self._select_delegate(task)

        if not target_agent_id:
            if self.policy.allow_self_execution:
                # Execute locally
                return await self._execute_locally(task)
            return DelegationResult(
                task_id=task.id,
                success=False,
                error="No suitable delegate found",
            )

        # Update task
        task.delegator_id = self.agent_id
        task.delegate_id = target_agent_id
        task.delegation_chain.append(self.agent_id)
        task.status = TaskStatus.PENDING

        self._pending_tasks[task.id] = task

        # Send delegation message
        message = Message(
            type=MessageType.DELEGATION,
            sender_id=self.agent_id,
            recipient_id=target_agent_id,
            subject="task_delegation",
            body={
                "action": "delegate",
                "task": task.model_dump(),
            },
            priority=task.priority,
        )

        # Create completion future
        completion_future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._active_delegations[task.id] = completion_future

        await self.bus.send(message)
        await self._notify_listeners("delegated", task)

        delegation_time = (datetime.utcnow() - start_time).total_seconds() * 1000

        if not wait_for_completion:
            return DelegationResult(
                task_id=task.id,
                success=True,
                delegate_id=target_agent_id,
                status=TaskStatus.DELEGATED,
                delegation_time_ms=delegation_time,
            )

        # Wait for completion
        try:
            result = await asyncio.wait_for(
                completion_future,
                timeout=task.timeout_seconds,
            )

            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000

            return DelegationResult(
                task_id=task.id,
                success=result.get("success", False),
                delegate_id=target_agent_id,
                status=TaskStatus(result.get("status", "completed")),
                result=result.get("result"),
                error=result.get("error"),
                delegation_time_ms=delegation_time,
                execution_time_ms=execution_time,
            )

        except asyncio.TimeoutError:
            self._failed_count += 1
            return DelegationResult(
                task_id=task.id,
                success=False,
                delegate_id=target_agent_id,
                status=TaskStatus.FAILED,
                error="Task execution timeout",
                delegation_time_ms=delegation_time,
            )

    async def _select_delegate(self, task: DelegatedTask) -> Optional[str]:
        """Select best delegate for task.

        Args:
            task: Task to delegate

        Returns:
            Agent ID or None
        """
        candidates: List[AgentCard] = []

        # Find agents with required capabilities
        if task.required_capabilities:
            for cap_name in task.required_capabilities:
                agents = self.card_manager.find_by_capability(cap_name)
                if not candidates:
                    candidates = agents
                else:
                    # Intersection
                    candidate_ids = {a.id for a in candidates}
                    candidates = [a for a in agents if a.id in candidate_ids]
        else:
            candidates = [
                c for c in self.card_manager.list_all()
                if c.is_available and c.id != self.agent_id
            ]

        if not candidates:
            return None

        # Filter out self and agents in delegation chain
        candidates = [
            c for c in candidates
            if c.id != self.agent_id and c.id not in task.delegation_chain
        ]

        if not candidates:
            return None

        # Score and rank candidates
        scored = []
        for candidate in candidates:
            score = 0.0

            if self.policy.prefer_low_load:
                score += (1.0 - candidate.load) * 50

            if self.policy.prefer_high_trust:
                score += candidate.trust_level * 10

            scored.append((candidate, score))

        # Sort by score descending
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[0][0].id if scored else None

    async def _execute_locally(self, task: DelegatedTask) -> DelegationResult:
        """Execute task locally.

        Args:
            task: Task to execute

        Returns:
            DelegationResult
        """
        start_time = datetime.utcnow()

        handler = self._task_handlers.get(task.task_type)
        if not handler:
            return DelegationResult(
                task_id=task.id,
                success=False,
                error=f"No handler for task type: {task.task_type}",
            )

        try:
            task.status = TaskStatus.IN_PROGRESS
            task.started_at = datetime.utcnow()

            if asyncio.iscoroutinefunction(handler):
                result = await handler(task)
            else:
                result = handler(task)

            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.utcnow()
            task.result = result
            self._completed_count += 1

            execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000

            return DelegationResult(
                task_id=task.id,
                success=True,
                delegate_id=self.agent_id,
                status=TaskStatus.COMPLETED,
                result=result,
                execution_time_ms=execution_time,
            )

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            self._failed_count += 1

            return DelegationResult(
                task_id=task.id,
                success=False,
                delegate_id=self.agent_id,
                status=TaskStatus.FAILED,
                error=str(e),
            )

    async def _handle_delegation_message(self, message: Message):
        """Handle incoming delegation message.

        Args:
            message: Delegation message
        """
        body = message.body
        action = body.get("action")

        if action == "delegate":
            await self._handle_delegation_request(message)
        elif action == "accept":
            await self._handle_acceptance(message)
        elif action == "reject":
            await self._handle_rejection(message)
        elif action == "progress":
            await self._handle_progress(message)
        elif action == "complete":
            await self._handle_completion(message)
        elif action == "fail":
            await self._handle_failure(message)

    async def _handle_delegation_request(self, message: Message):
        """Handle delegation request.

        Args:
            message: Request message
        """
        task_data = message.body.get("task", {})
        task = DelegatedTask.model_validate(task_data)

        logger.info(
            "Received delegation request",
            task_id=task.id,
            task_type=task.task_type,
            from_agent=message.sender_id,
        )

        # Check if we can handle this task
        handler = self._task_handlers.get(task.task_type)
        if not handler:
            await self._send_rejection(
                task.id,
                message.sender_id,
                "No handler for task type",
            )
            return

        # Accept and execute
        await self._send_acceptance(task.id, message.sender_id)
        self._accepted_count += 1

        # Execute task
        result = await self._execute_locally(task)

        # Send completion
        if result.success:
            await self._send_completion(
                task.id,
                message.sender_id,
                result.result,
            )
        else:
            await self._send_failure(
                task.id,
                message.sender_id,
                result.error or "Unknown error",
            )

    async def _handle_acceptance(self, message: Message):
        """Handle task acceptance."""
        task_id = message.body.get("task_id")
        if task_id in self._pending_tasks:
            task = self._pending_tasks[task_id]
            task.status = TaskStatus.ACCEPTED
            task.accepted_at = datetime.utcnow()
            await self._notify_listeners("accepted", task)

    async def _handle_rejection(self, message: Message):
        """Handle task rejection."""
        task_id = message.body.get("task_id")
        reason = message.body.get("reason", "Unknown")

        self._rejected_count += 1

        if task_id in self._pending_tasks:
            task = self._pending_tasks[task_id]
            task.status = TaskStatus.REJECTED
            task.error = reason
            await self._notify_listeners("rejected", task)

            # Complete future with failure
            if task_id in self._active_delegations:
                future = self._active_delegations.pop(task_id)
                if not future.done():
                    future.set_result({
                        "success": False,
                        "status": "rejected",
                        "error": reason,
                    })

    async def _handle_progress(self, message: Message):
        """Handle progress update."""
        task_id = message.body.get("task_id")
        progress = message.body.get("progress", 0.0)

        if task_id in self._pending_tasks:
            task = self._pending_tasks[task_id]
            task.progress = progress
            task.status = TaskStatus.IN_PROGRESS
            await self._notify_listeners("progress", task)

    async def _handle_completion(self, message: Message):
        """Handle task completion."""
        task_id = message.body.get("task_id")
        result = message.body.get("result")

        self._completed_count += 1

        if task_id in self._pending_tasks:
            task = self._pending_tasks.pop(task_id)
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.utcnow()
            task.result = result
            await self._notify_listeners("completed", task)

        if task_id in self._active_delegations:
            future = self._active_delegations.pop(task_id)
            if not future.done():
                future.set_result({
                    "success": True,
                    "status": "completed",
                    "result": result,
                })

    async def _handle_failure(self, message: Message):
        """Handle task failure."""
        task_id = message.body.get("task_id")
        error = message.body.get("error", "Unknown error")

        self._failed_count += 1

        if task_id in self._pending_tasks:
            task = self._pending_tasks.pop(task_id)
            task.status = TaskStatus.FAILED
            task.error = error
            await self._notify_listeners("failed", task)

        if task_id in self._active_delegations:
            future = self._active_delegations.pop(task_id)
            if not future.done():
                future.set_result({
                    "success": False,
                    "status": "failed",
                    "error": error,
                })

    async def _send_acceptance(self, task_id: str, recipient_id: str):
        """Send acceptance message."""
        message = Message(
            type=MessageType.DELEGATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={"action": "accept", "task_id": task_id},
        )
        await self.bus.send(message)

    async def _send_rejection(self, task_id: str, recipient_id: str, reason: str):
        """Send rejection message."""
        message = Message(
            type=MessageType.DELEGATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={"action": "reject", "task_id": task_id, "reason": reason},
        )
        await self.bus.send(message)

    async def _send_completion(self, task_id: str, recipient_id: str, result: Any):
        """Send completion message."""
        message = Message(
            type=MessageType.DELEGATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={"action": "complete", "task_id": task_id, "result": result},
        )
        await self.bus.send(message)

    async def _send_failure(self, task_id: str, recipient_id: str, error: str):
        """Send failure message."""
        message = Message(
            type=MessageType.DELEGATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={"action": "fail", "task_id": task_id, "error": error},
        )
        await self.bus.send(message)

    def add_listener(self, callback: Callable):
        """Add event listener."""
        self._listeners.append(callback)

    async def _notify_listeners(self, event_type: str, task: DelegatedTask):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(event_type, task)
                else:
                    listener(event_type, task)
            except Exception as e:
                logger.warning(f"Listener error: {e}")

    def get_metrics(self) -> Dict[str, Any]:
        """Get delegator metrics."""
        return {
            "delegated": self._delegated_count,
            "accepted": self._accepted_count,
            "rejected": self._rejected_count,
            "completed": self._completed_count,
            "failed": self._failed_count,
            "pending": len(self._pending_tasks),
            "active": len(self._active_delegations),
            "success_rate": self._completed_count / self._delegated_count if self._delegated_count > 0 else 0,
        }


def create_task(
    name: str,
    originator_id: str,
    task_type: str = "generic",
    input_data: Any = None,
    required_capabilities: Optional[List[str]] = None,
    priority: MessagePriority = MessagePriority.NORMAL,
    timeout_seconds: float = 300.0,
    **metadata,
) -> DelegatedTask:
    """Create a delegatable task.

    Args:
        name: Task name
        originator_id: Original requester ID
        task_type: Task type
        input_data: Input data
        required_capabilities: Required capabilities
        priority: Priority
        timeout_seconds: Timeout
        **metadata: Additional metadata

    Returns:
        DelegatedTask
    """
    return DelegatedTask(
        name=name,
        originator_id=originator_id,
        delegator_id=originator_id,
        task_type=task_type,
        input_data=input_data,
        required_capabilities=required_capabilities or [],
        priority=priority,
        timeout_seconds=timeout_seconds,
        metadata=metadata,
    )
