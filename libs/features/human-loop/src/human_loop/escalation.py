"""Escalation system for routing issues to humans."""

import asyncio
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

from human_loop.models import (
    EscalationRequest,
    EscalationLevel,
    TaskStatus,
    TaskPriority,
    TaskContext,
    HumanUser,
)

logger = structlog.get_logger(__name__)


class EscalationRule(BaseModel):
    """Rule for automatic escalation."""

    name: str = Field(..., description="Rule name")
    description: Optional[str] = Field(default=None)

    # Trigger conditions
    trigger_keywords: List[str] = Field(default_factory=list)
    trigger_on_low_confidence: float = Field(default=0.3, ge=0, le=1)
    trigger_on_error_types: List[str] = Field(default_factory=list)
    trigger_on_sensitive_topics: List[str] = Field(default_factory=list)

    # Escalation settings
    target_level: EscalationLevel = Field(default=EscalationLevel.L2)
    priority: TaskPriority = Field(default=TaskPriority.HIGH)
    timeout_minutes: float = Field(default=30.0, gt=0)

    # Auto-escalation
    auto_escalate_after_minutes: Optional[float] = Field(default=None)
    max_escalation_level: EscalationLevel = Field(default=EscalationLevel.L3)

    def should_escalate(
        self,
        content: Optional[str] = None,
        confidence: Optional[float] = None,
        error_type: Optional[str] = None,
    ) -> bool:
        """Check if should escalate based on rule.

        Args:
            content: Content to check
            confidence: AI confidence score
            error_type: Error type if any

        Returns:
            True if should escalate
        """
        # Check confidence threshold
        if confidence is not None and confidence < self.trigger_on_low_confidence:
            return True

        # Check error types
        if error_type and self.trigger_on_error_types:
            if any(et in error_type for et in self.trigger_on_error_types):
                return True

        # Check keywords
        if content and self.trigger_keywords:
            content_lower = content.lower()
            if any(kw.lower() in content_lower for kw in self.trigger_keywords):
                return True

        # Check sensitive topics
        if content and self.trigger_on_sensitive_topics:
            content_lower = content.lower()
            if any(topic.lower() in content_lower for topic in self.trigger_on_sensitive_topics):
                return True

        return False


class EscalationPath(BaseModel):
    """Defines an escalation path."""

    name: str = Field(..., description="Path name")
    levels: List[EscalationLevel] = Field(
        default_factory=lambda: [
            EscalationLevel.L1,
            EscalationLevel.L2,
            EscalationLevel.L3,
        ]
    )
    timeout_per_level: Dict[str, float] = Field(
        default_factory=lambda: {
            "l1": 15.0,
            "l2": 30.0,
            "l3": 60.0,
        },
        description="Timeout in minutes per level",
    )
    assignees_per_level: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="User IDs per level",
    )


class EscalationManager:
    """Manages escalations to humans."""

    def __init__(self, name: str = "default"):
        """Initialize escalation manager.

        Args:
            name: Manager name
        """
        self.name = name
        self._requests: Dict[str, EscalationRequest] = {}
        self._rules: List[EscalationRule] = []
        self._paths: Dict[str, EscalationPath] = {}
        self._users: Dict[str, HumanUser] = {}
        self._level_handlers: Dict[EscalationLevel, List[str]] = {}
        self._listeners: Dict[str, List[Callable]] = {}
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None

    def add_rule(self, rule: EscalationRule):
        """Add an escalation rule.

        Args:
            rule: Rule to add
        """
        self._rules.append(rule)
        logger.info(f"Added escalation rule: {rule.name}")

    def add_path(self, path: EscalationPath):
        """Add an escalation path.

        Args:
            path: Path to add
        """
        self._paths[path.name] = path
        logger.info(f"Added escalation path: {path.name}")

    def register_user(self, user: HumanUser):
        """Register a user for handling escalations.

        Args:
            user: User to register
        """
        self._users[user.id] = user

        # Add to level handlers
        level = user.escalation_level
        if level not in self._level_handlers:
            self._level_handlers[level] = []
        if user.id not in self._level_handlers[level]:
            self._level_handlers[level].append(user.id)

    def on(self, event: str, callback: Callable):
        """Register event listener."""
        if event not in self._listeners:
            self._listeners[event] = []
        self._listeners[event].append(callback)

    async def _emit(self, event: str, data: Any = None):
        """Emit event."""
        for callback in self._listeners.get(event, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(data)
                else:
                    callback(data)
            except Exception as e:
                logger.warning(f"Event listener error: {e}")

    def should_escalate(
        self,
        content: Optional[str] = None,
        confidence: Optional[float] = None,
        error_type: Optional[str] = None,
    ) -> Optional[EscalationRule]:
        """Check if should escalate based on rules.

        Args:
            content: Content to check
            confidence: AI confidence
            error_type: Error type

        Returns:
            Matching rule or None
        """
        for rule in self._rules:
            if rule.should_escalate(content, confidence, error_type):
                return rule
        return None

    async def escalate(
        self,
        reason: str,
        description: Optional[str] = None,
        context: Optional[TaskContext] = None,
        source_task_id: Optional[str] = None,
        target_level: EscalationLevel = EscalationLevel.L2,
        priority: TaskPriority = TaskPriority.HIGH,
        path_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EscalationRequest:
        """Create an escalation request.

        Args:
            reason: Reason for escalation
            description: Detailed description
            context: Task context
            source_task_id: Source task ID if any
            target_level: Target escalation level
            priority: Priority
            path_name: Escalation path to use
            metadata: Additional metadata

        Returns:
            Created escalation request
        """
        request = EscalationRequest(
            reason=reason,
            description=description,
            context=context or TaskContext(),
            source_task_id=source_task_id,
            current_level=EscalationLevel.L1,
            target_level=target_level,
            priority=priority,
            metadata=metadata or {},
        )

        # Set escalation path
        if path_name and path_name in self._paths:
            path = self._paths[path_name]
            request.escalation_path = [level.value for level in path.levels]

        self._requests[request.id] = request

        # Auto-assign if possible
        await self._try_assign(request)

        logger.info(
            "Escalation created",
            request_id=request.id,
            reason=reason,
            target_level=target_level.value,
        )

        await self._emit("escalation_created", request)
        return request

    async def escalate_from_ai(
        self,
        ai_output: str,
        original_input: str,
        confidence: float,
        reason: str = "Low confidence or sensitive content",
        **kwargs,
    ) -> EscalationRequest:
        """Escalate from AI based on output and confidence.

        Args:
            ai_output: AI generated output
            original_input: Original user input
            confidence: AI confidence score
            reason: Escalation reason
            **kwargs: Additional arguments

        Returns:
            Created escalation request
        """
        context = TaskContext(
            original_input=original_input,
            ai_output=ai_output,
            ai_confidence=confidence,
        )

        # Check rules for target level
        rule = self.should_escalate(
            content=original_input + " " + ai_output,
            confidence=confidence,
        )

        target_level = EscalationLevel.L2
        priority = TaskPriority.HIGH

        if rule:
            target_level = rule.target_level
            priority = rule.priority
            if not reason:
                reason = f"Triggered by rule: {rule.name}"

        return await self.escalate(
            reason=reason,
            context=context,
            target_level=target_level,
            priority=priority,
            source_type="ai",
            **kwargs,
        )

    async def _try_assign(self, request: EscalationRequest):
        """Try to assign escalation to a handler.

        Args:
            request: Escalation request
        """
        level = request.target_level
        handlers = self._level_handlers.get(level, [])

        # Find available handler
        for handler_id in handlers:
            user = self._users.get(handler_id)
            if user:
                request.assigned_to = handler_id
                request.status = TaskStatus.ASSIGNED
                logger.info(
                    "Escalation assigned",
                    request_id=request.id,
                    handler=handler_id,
                )
                await self._emit("escalation_assigned", {
                    "request": request,
                    "handler_id": handler_id,
                })
                return

        logger.warning(
            "No handler available for escalation",
            request_id=request.id,
            level=level.value,
        )

    async def escalate_further(self, request_id: str) -> bool:
        """Escalate to next level.

        Args:
            request_id: Request ID

        Returns:
            True if escalated further
        """
        request = self._requests.get(request_id)
        if not request:
            return False

        level_order = [
            EscalationLevel.L1,
            EscalationLevel.L2,
            EscalationLevel.L3,
            EscalationLevel.MANAGER,
            EscalationLevel.EXECUTIVE,
        ]

        current_idx = level_order.index(request.current_level)
        if current_idx >= len(level_order) - 1:
            logger.warning("Already at highest escalation level")
            return False

        # Move to next level
        request.current_level = level_order[current_idx + 1]
        request.target_level = request.current_level
        request.escalation_count += 1
        request.assigned_to = None
        request.status = TaskStatus.ESCALATED

        # Try to assign at new level
        await self._try_assign(request)

        logger.info(
            "Escalation elevated",
            request_id=request_id,
            new_level=request.current_level.value,
        )

        await self._emit("escalation_elevated", request)
        return True

    async def resolve(
        self,
        request_id: str,
        user_id: str,
        resolution: str,
    ) -> bool:
        """Resolve an escalation.

        Args:
            request_id: Request ID
            user_id: User resolving
            resolution: Resolution description

        Returns:
            True if resolved
        """
        request = self._requests.get(request_id)
        if not request:
            return False

        request.status = TaskStatus.COMPLETED
        request.resolution = resolution
        request.resolved_by = user_id
        request.resolved_at = datetime.utcnow()

        logger.info(
            "Escalation resolved",
            request_id=request_id,
            user_id=user_id,
        )

        await self._emit("escalation_resolved", request)
        return True

    async def get_request(self, request_id: str) -> Optional[EscalationRequest]:
        """Get an escalation request."""
        return self._requests.get(request_id)

    async def get_pending_escalations(
        self,
        level: Optional[EscalationLevel] = None,
        user_id: Optional[str] = None,
    ) -> List[EscalationRequest]:
        """Get pending escalations.

        Args:
            level: Filter by level
            user_id: Filter by assigned user

        Returns:
            List of pending escalations
        """
        requests = [
            r for r in self._requests.values()
            if r.status in {TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.ESCALATED}
        ]

        if level:
            requests = [r for r in requests if r.current_level == level]

        if user_id:
            requests = [r for r in requests if r.assigned_to == user_id]

        return sorted(requests, key=lambda r: r.created_at)

    async def _monitor_loop(self):
        """Monitor for auto-escalation."""
        while self._running:
            now = datetime.utcnow()

            for request in list(self._requests.values()):
                if request.status not in {TaskStatus.PENDING, TaskStatus.ASSIGNED}:
                    continue

                # Check for timeout-based auto-escalation
                for rule in self._rules:
                    if rule.auto_escalate_after_minutes:
                        elapsed = (now - request.created_at).total_seconds() / 60
                        if elapsed > rule.auto_escalate_after_minutes:
                            if request.current_level != rule.max_escalation_level:
                                await self.escalate_further(request.id)
                                break

            await asyncio.sleep(60)

    async def start(self):
        """Start escalation manager."""
        if self._running:
            return

        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info(f"Escalation manager '{self.name}' started")

    async def stop(self):
        """Stop escalation manager."""
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass

        logger.info(f"Escalation manager '{self.name}' stopped")

    def get_status(self) -> Dict[str, Any]:
        """Get manager status."""
        pending = [r for r in self._requests.values() if r.status == TaskStatus.PENDING]
        assigned = [r for r in self._requests.values() if r.status == TaskStatus.ASSIGNED]
        resolved = [r for r in self._requests.values() if r.status == TaskStatus.COMPLETED]

        return {
            "name": self.name,
            "running": self._running,
            "total_requests": len(self._requests),
            "pending": len(pending),
            "assigned": len(assigned),
            "resolved": len(resolved),
            "rules": len(self._rules),
            "handlers": sum(len(h) for h in self._level_handlers.values()),
        }


# Global manager registry
_managers: Dict[str, EscalationManager] = {}


def get_escalation_manager(name: str = "default") -> EscalationManager:
    """Get or create an escalation manager.

    Args:
        name: Manager name

    Returns:
        EscalationManager instance
    """
    if name not in _managers:
        _managers[name] = EscalationManager(name)
    return _managers[name]
