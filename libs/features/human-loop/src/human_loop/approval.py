"""Approval workflow system."""

import asyncio
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set

import structlog
from pydantic import BaseModel, Field

from human_loop.models import (
    ApprovalRequest,
    TaskStatus,
    TaskPriority,
    HumanUser,
)

logger = structlog.get_logger(__name__)


class ApprovalRule(BaseModel):
    """Rule for when approval is required."""

    name: str = Field(..., description="Rule name")
    description: Optional[str] = Field(default=None)

    # Conditions
    action_types: List[str] = Field(default_factory=list, description="Action types requiring approval")
    min_risk_level: TaskPriority = Field(default=TaskPriority.HIGH)
    keywords: List[str] = Field(default_factory=list, description="Keywords triggering approval")

    # Approval requirements
    required_approvers: int = Field(default=1, ge=1)
    approver_roles: List[str] = Field(default_factory=list)
    timeout_hours: float = Field(default=24.0, gt=0)

    # Behavior
    auto_reject_on_timeout: bool = Field(default=False)
    notify_on_create: bool = Field(default=True)

    def matches(
        self,
        action_type: str,
        risk_level: TaskPriority,
        content: Optional[str] = None,
    ) -> bool:
        """Check if rule matches action.

        Args:
            action_type: Type of action
            risk_level: Risk level
            content: Action content for keyword matching

        Returns:
            True if rule matches
        """
        # Check action type
        if self.action_types and action_type not in self.action_types:
            return False

        # Check risk level
        priority_order = {
            TaskPriority.LOW: 0,
            TaskPriority.MEDIUM: 1,
            TaskPriority.HIGH: 2,
            TaskPriority.URGENT: 3,
            TaskPriority.CRITICAL: 4,
        }
        if priority_order[risk_level] < priority_order[self.min_risk_level]:
            return False

        # Check keywords
        if self.keywords and content:
            content_lower = content.lower()
            if not any(kw.lower() in content_lower for kw in self.keywords):
                return False

        return True


class ApprovalWorkflow:
    """Manages approval workflows."""

    def __init__(self, name: str = "default"):
        """Initialize workflow.

        Args:
            name: Workflow name
        """
        self.name = name
        self._requests: Dict[str, ApprovalRequest] = {}
        self._rules: List[ApprovalRule] = []
        self._users: Dict[str, HumanUser] = {}
        self._pending_callbacks: Dict[str, asyncio.Future] = {}
        self._listeners: Dict[str, List[Callable]] = {}

    def add_rule(self, rule: ApprovalRule):
        """Add an approval rule.

        Args:
            rule: Rule to add
        """
        self._rules.append(rule)
        logger.info(f"Added approval rule: {rule.name}")

    def register_user(self, user: HumanUser):
        """Register a user as potential approver.

        Args:
            user: User to register
        """
        self._users[user.id] = user

    def on(self, event: str, callback: Callable):
        """Register event listener.

        Args:
            event: Event name
            callback: Callback function
        """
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

    def requires_approval(
        self,
        action_type: str,
        risk_level: TaskPriority = TaskPriority.MEDIUM,
        content: Optional[str] = None,
    ) -> Optional[ApprovalRule]:
        """Check if action requires approval.

        Args:
            action_type: Type of action
            risk_level: Risk level
            content: Content for keyword matching

        Returns:
            Matching rule or None
        """
        for rule in self._rules:
            if rule.matches(action_type, risk_level, content):
                return rule
        return None

    async def request_approval(
        self,
        action_type: str,
        title: str,
        description: Optional[str] = None,
        action_details: Optional[Dict[str, Any]] = None,
        risk_level: TaskPriority = TaskPriority.MEDIUM,
        required_approvers: int = 1,
        approver_roles: Optional[List[str]] = None,
        specific_approvers: Optional[List[str]] = None,
        timeout_hours: float = 24.0,
        requester_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Create an approval request.

        Args:
            action_type: Type of action
            title: Request title
            description: Request description
            action_details: Details of action
            risk_level: Risk level
            required_approvers: Number of approvers needed
            approver_roles: Roles that can approve
            specific_approvers: Specific user IDs that can approve
            timeout_hours: Timeout in hours
            requester_id: ID of requester
            metadata: Additional metadata

        Returns:
            Created request
        """
        # Check if rule overrides settings
        rule = self.requires_approval(action_type, risk_level)
        if rule:
            required_approvers = rule.required_approvers
            approver_roles = rule.approver_roles or approver_roles
            timeout_hours = rule.timeout_hours

        request = ApprovalRequest(
            title=title,
            description=description,
            action_type=action_type,
            action_details=action_details or {},
            risk_level=risk_level,
            required_approvers=required_approvers,
            approver_roles=approver_roles or [],
            specific_approvers=specific_approvers or [],
            expires_at=datetime.utcnow() + timedelta(hours=timeout_hours),
            requester_id=requester_id,
            metadata=metadata or {},
        )

        self._requests[request.id] = request

        logger.info(
            "Approval request created",
            request_id=request.id,
            action_type=action_type,
            required_approvers=required_approvers,
        )

        await self._emit("request_created", request)
        return request

    async def request_approval_and_wait(
        self,
        action_type: str,
        title: str,
        timeout: float = 3600.0,
        **kwargs,
    ) -> ApprovalRequest:
        """Request approval and wait for result.

        Args:
            action_type: Type of action
            title: Request title
            timeout: Wait timeout in seconds
            **kwargs: Additional arguments for request_approval

        Returns:
            Completed request

        Raises:
            asyncio.TimeoutError: If timeout exceeded
        """
        request = await self.request_approval(action_type, title, **kwargs)

        # Create future to wait for result
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_callbacks[request.id] = future

        try:
            await asyncio.wait_for(future, timeout=timeout)
            return self._requests[request.id]
        except asyncio.TimeoutError:
            # Mark as expired
            request.status = TaskStatus.EXPIRED
            raise

    async def approve(
        self,
        request_id: str,
        user_id: str,
        comment: Optional[str] = None,
    ) -> bool:
        """Approve a request.

        Args:
            request_id: Request ID
            user_id: Approver user ID
            comment: Optional comment

        Returns:
            True if approval recorded
        """
        request = self._requests.get(request_id)
        if not request:
            return False

        if request.status not in {TaskStatus.PENDING, TaskStatus.ASSIGNED}:
            return False

        # Validate approver
        user = self._users.get(user_id)
        if request.specific_approvers and user_id not in request.specific_approvers:
            logger.warning(f"User {user_id} not in specific approvers")
            return False

        if request.approver_roles and user:
            if not any(role in user.roles for role in request.approver_roles):
                logger.warning(f"User {user_id} missing required role")
                return False

        # Check for duplicate approval
        if any(a["user_id"] == user_id for a in request.approvals):
            logger.warning(f"User {user_id} already approved")
            return False

        # Record approval
        request.approvals.append({
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat(),
            "comment": comment,
        })

        logger.info(
            "Approval recorded",
            request_id=request_id,
            user_id=user_id,
            approval_count=len(request.approvals),
        )

        # Check if fully approved
        if request.is_approved:
            request.status = TaskStatus.APPROVED
            await self._emit("request_approved", request)

            # Resolve pending future
            if request_id in self._pending_callbacks:
                future = self._pending_callbacks.pop(request_id)
                if not future.done():
                    future.set_result(True)

        await self._emit("approval_added", {"request": request, "user_id": user_id})
        return True

    async def reject(
        self,
        request_id: str,
        user_id: str,
        reason: str,
        comment: Optional[str] = None,
    ) -> bool:
        """Reject a request.

        Args:
            request_id: Request ID
            user_id: Rejector user ID
            reason: Rejection reason
            comment: Optional comment

        Returns:
            True if rejection recorded
        """
        request = self._requests.get(request_id)
        if not request:
            return False

        if request.status not in {TaskStatus.PENDING, TaskStatus.ASSIGNED}:
            return False

        # Record rejection
        request.rejections.append({
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat(),
            "reason": reason,
            "comment": comment,
        })

        request.status = TaskStatus.REJECTED

        logger.info(
            "Request rejected",
            request_id=request_id,
            user_id=user_id,
            reason=reason,
        )

        await self._emit("request_rejected", request)

        # Resolve pending future with rejection
        if request_id in self._pending_callbacks:
            future = self._pending_callbacks.pop(request_id)
            if not future.done():
                future.set_result(False)

        return True

    async def get_request(self, request_id: str) -> Optional[ApprovalRequest]:
        """Get a request by ID."""
        return self._requests.get(request_id)

    async def get_pending_requests(
        self,
        user_id: Optional[str] = None,
        action_type: Optional[str] = None,
    ) -> List[ApprovalRequest]:
        """Get pending requests.

        Args:
            user_id: Filter by eligible approver
            action_type: Filter by action type

        Returns:
            List of pending requests
        """
        requests = [
            r for r in self._requests.values()
            if r.status == TaskStatus.PENDING
        ]

        if action_type:
            requests = [r for r in requests if r.action_type == action_type]

        if user_id:
            user = self._users.get(user_id)
            filtered = []
            for r in requests:
                # Check specific approvers
                if r.specific_approvers:
                    if user_id in r.specific_approvers:
                        filtered.append(r)
                    continue

                # Check roles
                if r.approver_roles and user:
                    if any(role in user.roles for role in r.approver_roles):
                        filtered.append(r)
                    continue

                # No restrictions
                if not r.specific_approvers and not r.approver_roles:
                    filtered.append(r)

            requests = filtered

        return sorted(requests, key=lambda r: r.created_at)

    async def cancel_request(self, request_id: str, reason: str = "") -> bool:
        """Cancel a request.

        Args:
            request_id: Request ID
            reason: Cancellation reason

        Returns:
            True if cancelled
        """
        request = self._requests.get(request_id)
        if not request:
            return False

        request.status = TaskStatus.CANCELLED
        request.metadata["cancel_reason"] = reason

        # Resolve pending future
        if request_id in self._pending_callbacks:
            future = self._pending_callbacks.pop(request_id)
            if not future.done():
                future.set_exception(asyncio.CancelledError())

        await self._emit("request_cancelled", request)
        return True

    def get_status(self) -> Dict[str, Any]:
        """Get workflow status."""
        pending = [r for r in self._requests.values() if r.status == TaskStatus.PENDING]
        approved = [r for r in self._requests.values() if r.status == TaskStatus.APPROVED]
        rejected = [r for r in self._requests.values() if r.status == TaskStatus.REJECTED]

        return {
            "name": self.name,
            "total_requests": len(self._requests),
            "pending": len(pending),
            "approved": len(approved),
            "rejected": len(rejected),
            "rules": len(self._rules),
            "users": len(self._users),
        }


def approval_required(
    action_type: str,
    title: str,
    risk_level: TaskPriority = TaskPriority.HIGH,
    workflow_name: str = "default",
    timeout: float = 3600.0,
):
    """Decorator to require approval before function execution.

    Args:
        action_type: Type of action
        title: Approval request title
        risk_level: Risk level
        workflow_name: Workflow to use
        timeout: Approval timeout in seconds

    Returns:
        Decorated function
    """
    from functools import wraps

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            workflow = get_approval_workflow(workflow_name)

            request = await workflow.request_approval_and_wait(
                action_type=action_type,
                title=title,
                risk_level=risk_level,
                action_details={"args": str(args), "kwargs": str(kwargs)},
                timeout=timeout,
            )

            if request.status != TaskStatus.APPROVED:
                raise PermissionError(f"Approval denied for {action_type}")

            return await func(*args, **kwargs) if asyncio.iscoroutinefunction(func) else func(*args, **kwargs)

        return wrapper

    return decorator


# Global workflow registry
_workflows: Dict[str, ApprovalWorkflow] = {}


def get_approval_workflow(name: str = "default") -> ApprovalWorkflow:
    """Get or create an approval workflow.

    Args:
        name: Workflow name

    Returns:
        ApprovalWorkflow instance
    """
    if name not in _workflows:
        _workflows[name] = ApprovalWorkflow(name)
    return _workflows[name]
