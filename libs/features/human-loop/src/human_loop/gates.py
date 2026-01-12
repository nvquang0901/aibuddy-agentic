"""Decision gates requiring human input."""

import asyncio
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, TypeVar

import structlog
from pydantic import BaseModel, Field

from human_loop.models import (
    HumanTask,
    TaskType,
    TaskStatus,
    TaskPriority,
    TaskContext,
    DecisionType,
    DecisionOption,
    HumanDecision,
)
from human_loop.queue import TaskQueue, get_task_queue

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class GateConfig(BaseModel):
    """Decision gate configuration."""

    name: str = Field(..., description="Gate name")
    description: Optional[str] = Field(default=None)

    # Decision settings
    decision_type: DecisionType = Field(default=DecisionType.BINARY)
    options: List[DecisionOption] = Field(default_factory=list)
    require_comment: bool = Field(default=False)

    # Timing
    timeout_seconds: float = Field(default=3600.0, gt=0)
    priority: TaskPriority = Field(default=TaskPriority.MEDIUM)

    # Behavior
    default_on_timeout: Optional[str] = Field(
        default=None,
        description="Default decision if timeout",
    )
    block_on_pending: bool = Field(default=True)

    # Conditions
    always_require: bool = Field(default=False)
    require_when: Optional[str] = Field(
        default=None,
        description="Condition expression",
    )


class GateResult(BaseModel):
    """Result from a decision gate."""

    gate_name: str
    task_id: str
    passed: bool
    decision: Optional[HumanDecision] = None
    timed_out: bool = False
    error: Optional[str] = None
    wait_time_seconds: float = 0.0


class DecisionGate:
    """A gate requiring human decision."""

    def __init__(
        self,
        config: GateConfig,
        queue: Optional[TaskQueue] = None,
    ):
        """Initialize decision gate.

        Args:
            config: Gate configuration
            queue: Task queue to use
        """
        self.config = config
        self.queue = queue or get_task_queue()
        self._pending_tasks: Dict[str, asyncio.Future] = {}
        self._results: Dict[str, GateResult] = {}

    async def check(
        self,
        context: Optional[TaskContext] = None,
        title: Optional[str] = None,
        description: Optional[str] = None,
        wait: bool = True,
        **metadata,
    ) -> GateResult:
        """Check the gate (request human decision).

        Args:
            context: Task context
            title: Override title
            description: Override description
            wait: Wait for decision
            **metadata: Additional metadata

        Returns:
            GateResult
        """
        start_time = datetime.utcnow()

        # Create task
        task = await self.queue.create_task(
            task_type=TaskType.DECISION,
            title=title or f"Decision required: {self.config.name}",
            description=description or self.config.description,
            context=context,
            priority=self.config.priority,
            timeout_seconds=self.config.timeout_seconds,
            decision_type=self.config.decision_type,
            options=self.config.options,
            require_comment=self.config.require_comment,
            tags=["gate", self.config.name],
            metadata=metadata,
        )

        if not wait:
            return GateResult(
                gate_name=self.config.name,
                task_id=task.id,
                passed=False,
                wait_time_seconds=0,
            )

        # Create future for waiting
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_tasks[task.id] = future

        # Register completion callback
        async def on_complete(completed_task: HumanTask):
            if completed_task.id == task.id and task.id in self._pending_tasks:
                fut = self._pending_tasks.pop(task.id)
                if not fut.done():
                    fut.set_result(completed_task)

        self.queue.on("task_completed", on_complete)

        try:
            completed = await asyncio.wait_for(
                future,
                timeout=self.config.timeout_seconds,
            )

            wait_time = (datetime.utcnow() - start_time).total_seconds()

            # Parse decision
            decision = None
            passed = False

            if completed.result:
                decision = HumanDecision(
                    task_id=task.id,
                    user_id=completed.assigned_to or "",
                    decision_type=self.config.decision_type,
                    selected_options=completed.result.get("selected_options", []),
                    value=completed.result.get("value"),
                    comment=completed.human_comment,
                )

                # Determine if passed
                if self.config.decision_type == DecisionType.BINARY:
                    passed = completed.status == TaskStatus.APPROVED
                else:
                    passed = completed.status == TaskStatus.COMPLETED

            result = GateResult(
                gate_name=self.config.name,
                task_id=task.id,
                passed=passed,
                decision=decision,
                wait_time_seconds=wait_time,
            )

            self._results[task.id] = result
            return result

        except asyncio.TimeoutError:
            wait_time = (datetime.utcnow() - start_time).total_seconds()

            # Handle timeout
            if self.config.default_on_timeout:
                passed = self.config.default_on_timeout.lower() in {"yes", "true", "approve", "pass"}
            else:
                passed = False

            result = GateResult(
                gate_name=self.config.name,
                task_id=task.id,
                passed=passed,
                timed_out=True,
                wait_time_seconds=wait_time,
            )

            self._results[task.id] = result
            return result

    async def get_result(self, task_id: str) -> Optional[GateResult]:
        """Get result for a task.

        Args:
            task_id: Task ID

        Returns:
            GateResult or None
        """
        return self._results.get(task_id)


class ConfirmationGate(DecisionGate):
    """Simple yes/no confirmation gate."""

    def __init__(
        self,
        name: str,
        question: str,
        timeout_seconds: float = 3600.0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        default_on_timeout: Optional[bool] = None,
        queue: Optional[TaskQueue] = None,
    ):
        """Initialize confirmation gate.

        Args:
            name: Gate name
            question: Confirmation question
            timeout_seconds: Timeout
            priority: Priority
            default_on_timeout: Default if timeout
            queue: Task queue
        """
        config = GateConfig(
            name=name,
            description=question,
            decision_type=DecisionType.BINARY,
            options=[
                DecisionOption(id="yes", label="Yes", value=True),
                DecisionOption(id="no", label="No", value=False),
            ],
            timeout_seconds=timeout_seconds,
            priority=priority,
            default_on_timeout="yes" if default_on_timeout else "no" if default_on_timeout is False else None,
        )
        super().__init__(config, queue)


class MultiChoiceGate(DecisionGate):
    """Multiple choice decision gate."""

    def __init__(
        self,
        name: str,
        question: str,
        choices: List[Dict[str, Any]],
        allow_multiple: bool = False,
        timeout_seconds: float = 3600.0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        queue: Optional[TaskQueue] = None,
    ):
        """Initialize multi-choice gate.

        Args:
            name: Gate name
            question: Question
            choices: List of choice dicts with id, label, value
            allow_multiple: Allow multiple selections
            timeout_seconds: Timeout
            priority: Priority
            queue: Task queue
        """
        options = [
            DecisionOption(
                id=c.get("id", str(i)),
                label=c.get("label", str(c.get("value"))),
                value=c.get("value"),
                description=c.get("description"),
            )
            for i, c in enumerate(choices)
        ]

        config = GateConfig(
            name=name,
            description=question,
            decision_type=DecisionType.MULTIPLE_CHOICE,
            options=options,
            timeout_seconds=timeout_seconds,
            priority=priority,
        )
        super().__init__(config, queue)


class ReviewGate(DecisionGate):
    """Gate for reviewing and optionally correcting content."""

    def __init__(
        self,
        name: str,
        content_description: str,
        allow_correction: bool = True,
        require_comment_on_reject: bool = True,
        timeout_seconds: float = 3600.0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        queue: Optional[TaskQueue] = None,
    ):
        """Initialize review gate.

        Args:
            name: Gate name
            content_description: Description of content being reviewed
            allow_correction: Allow corrections
            require_comment_on_reject: Require comment on rejection
            timeout_seconds: Timeout
            priority: Priority
            queue: Task queue
        """
        options = [
            DecisionOption(id="approve", label="Approve", value="approve"),
            DecisionOption(id="reject", label="Reject", value="reject"),
        ]
        if allow_correction:
            options.append(
                DecisionOption(id="correct", label="Approve with corrections", value="correct")
            )

        config = GateConfig(
            name=name,
            description=content_description,
            decision_type=DecisionType.MULTIPLE_CHOICE,
            options=options,
            require_comment=require_comment_on_reject,
            timeout_seconds=timeout_seconds,
            priority=priority,
        )
        super().__init__(config, queue)


class GateRegistry:
    """Registry of decision gates."""

    def __init__(self):
        """Initialize registry."""
        self._gates: Dict[str, DecisionGate] = {}

    def register(self, gate: DecisionGate):
        """Register a gate.

        Args:
            gate: Gate to register
        """
        self._gates[gate.config.name] = gate

    def get(self, name: str) -> Optional[DecisionGate]:
        """Get a gate by name.

        Args:
            name: Gate name

        Returns:
            DecisionGate or None
        """
        return self._gates.get(name)

    def list_gates(self) -> List[str]:
        """List all gate names.

        Returns:
            List of gate names
        """
        return list(self._gates.keys())

    async def check(self, name: str, **kwargs) -> GateResult:
        """Check a gate by name.

        Args:
            name: Gate name
            **kwargs: Arguments for check()

        Returns:
            GateResult

        Raises:
            ValueError: If gate not found
        """
        gate = self.get(name)
        if not gate:
            raise ValueError(f"Gate not found: {name}")
        return await gate.check(**kwargs)


# Global registry
_registry = GateRegistry()


def get_gate_registry() -> GateRegistry:
    """Get the global gate registry."""
    return _registry


def register_gate(gate: DecisionGate):
    """Register a gate in the global registry."""
    _registry.register(gate)


def human_decision(
    gate_name: str,
    title: Optional[str] = None,
    description: Optional[str] = None,
    priority: TaskPriority = TaskPriority.MEDIUM,
    timeout: float = 3600.0,
    on_reject: str = "raise",  # "raise", "return_none", "return_false"
):
    """Decorator requiring human decision before execution.

    Args:
        gate_name: Gate name
        title: Task title
        description: Task description
        priority: Priority
        timeout: Timeout in seconds
        on_reject: Action on rejection

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            # Create confirmation gate
            gate = ConfirmationGate(
                name=gate_name,
                question=description or f"Allow execution of {func.__name__}?",
                timeout_seconds=timeout,
                priority=priority,
            )

            context = TaskContext(
                metadata={
                    "function": func.__name__,
                    "args": str(args),
                    "kwargs": str(kwargs),
                }
            )

            result = await gate.check(
                context=context,
                title=title or f"Approve: {func.__name__}",
            )

            if not result.passed:
                if on_reject == "raise":
                    raise PermissionError(f"Human rejected execution of {func.__name__}")
                elif on_reject == "return_none":
                    return None
                elif on_reject == "return_false":
                    return False

            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def require_confirmation(
    question: str,
    timeout: float = 3600.0,
    default_on_timeout: Optional[bool] = None,
):
    """Decorator requiring confirmation before execution.

    Args:
        question: Confirmation question
        timeout: Timeout in seconds
        default_on_timeout: Default if timeout

    Returns:
        Decorated function
    """
    return human_decision(
        gate_name="confirmation",
        description=question,
        timeout=timeout,
    )


def sensitive_operation(
    operation_name: str,
    timeout: float = 3600.0,
):
    """Decorator for sensitive operations requiring approval.

    Args:
        operation_name: Operation name
        timeout: Timeout in seconds

    Returns:
        Decorated function
    """
    return human_decision(
        gate_name=f"sensitive_{operation_name}",
        title=f"Sensitive Operation: {operation_name}",
        description=f"This operation ({operation_name}) requires human approval. Please review and confirm.",
        priority=TaskPriority.HIGH,
        timeout=timeout,
    )
