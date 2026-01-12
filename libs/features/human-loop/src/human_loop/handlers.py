"""Integration handlers for Human-in-the-Loop with AI agents."""

import asyncio
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union

import structlog
from pydantic import BaseModel, Field

from human_loop.models import (
    HumanTask,
    TaskType,
    TaskStatus,
    TaskPriority,
    TaskContext,
    HumanFeedback,
    FeedbackType,
    EscalationLevel,
)
from human_loop.queue import TaskQueue, get_task_queue
from human_loop.approval import ApprovalWorkflow, get_approval_workflow
from human_loop.escalation import EscalationManager, get_escalation_manager
from human_loop.feedback import FeedbackCollector, get_feedback_collector

logger = structlog.get_logger(__name__)


class HITLConfig(BaseModel):
    """Configuration for HITL handler."""

    # Escalation settings
    auto_escalate_low_confidence: bool = Field(default=True)
    confidence_threshold: float = Field(default=0.5, ge=0, le=1)

    # Review settings
    require_review_for_sensitive: bool = Field(default=True)
    sensitive_keywords: List[str] = Field(
        default_factory=lambda: [
            "delete",
            "remove",
            "modify",
            "personal",
            "private",
            "password",
            "secret",
        ]
    )

    # Feedback settings
    collect_feedback: bool = Field(default=True)
    feedback_sample_rate: float = Field(default=1.0, ge=0, le=1)

    # Timeout settings
    default_timeout: float = Field(default=3600.0, gt=0)

    # Queue settings
    queue_name: str = Field(default="default")
    workflow_name: str = Field(default="default")


class AgentInteraction(BaseModel):
    """Record of an agent interaction."""

    id: str
    user_input: str
    agent_output: str
    confidence: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    context: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HITLHandler:
    """Handler for integrating Human-in-the-Loop with AI agents."""

    def __init__(
        self,
        config: Optional[HITLConfig] = None,
        queue: Optional[TaskQueue] = None,
        workflow: Optional[ApprovalWorkflow] = None,
        escalation_manager: Optional[EscalationManager] = None,
        feedback_collector: Optional[FeedbackCollector] = None,
    ):
        """Initialize HITL handler.

        Args:
            config: Configuration
            queue: Task queue
            workflow: Approval workflow
            escalation_manager: Escalation manager
            feedback_collector: Feedback collector
        """
        self.config = config or HITLConfig()
        self.queue = queue or get_task_queue(self.config.queue_name)
        self.workflow = workflow or get_approval_workflow(self.config.workflow_name)
        self.escalation = escalation_manager or get_escalation_manager()
        self.feedback = feedback_collector or get_feedback_collector()

        self._listeners: Dict[str, List[Callable]] = {}
        self._interaction_history: List[AgentInteraction] = []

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

    def should_escalate(
        self,
        user_input: str,
        agent_output: str,
        confidence: float,
    ) -> bool:
        """Check if interaction should be escalated.

        Args:
            user_input: User input
            agent_output: Agent output
            confidence: Agent confidence

        Returns:
            True if should escalate
        """
        # Check confidence threshold
        if self.config.auto_escalate_low_confidence:
            if confidence < self.config.confidence_threshold:
                return True

        # Check for sensitive content
        if self.config.require_review_for_sensitive:
            content = (user_input + " " + agent_output).lower()
            if any(kw in content for kw in self.config.sensitive_keywords):
                return True

        return False

    def should_review(
        self,
        user_input: str,
        agent_output: str,
        confidence: float,
    ) -> bool:
        """Check if interaction should be reviewed.

        Args:
            user_input: User input
            agent_output: Agent output
            confidence: Agent confidence

        Returns:
            True if should review
        """
        return self.should_escalate(user_input, agent_output, confidence)

    async def process_interaction(
        self,
        interaction_id: str,
        user_input: str,
        agent_output: str,
        confidence: float,
        context: Optional[Dict[str, Any]] = None,
        require_review: Optional[bool] = None,
        require_approval: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Process an agent interaction with HITL.

        Args:
            interaction_id: Unique interaction ID
            user_input: User input
            agent_output: Agent output
            confidence: Agent confidence score
            context: Additional context
            require_review: Force review
            require_approval: Force approval

        Returns:
            Processing result
        """
        interaction = AgentInteraction(
            id=interaction_id,
            user_input=user_input,
            agent_output=agent_output,
            confidence=confidence,
            context=context or {},
        )
        self._interaction_history.append(interaction)

        result = {
            "interaction_id": interaction_id,
            "escalated": False,
            "reviewed": False,
            "approved": None,
            "feedback_requested": False,
            "modified_output": None,
        }

        # Check for escalation
        should_escalate = require_review or self.should_escalate(user_input, agent_output, confidence)

        if should_escalate:
            task_context = TaskContext(
                original_input=user_input,
                ai_output=agent_output,
                ai_confidence=confidence,
                metadata=context or {},
            )

            # Escalate
            escalation = await self.escalation.escalate_from_ai(
                ai_output=agent_output,
                original_input=user_input,
                confidence=confidence,
                reason=f"Low confidence ({confidence:.2f}) or sensitive content",
            )
            result["escalated"] = True
            result["escalation_id"] = escalation.id

            await self._emit("interaction_escalated", {
                "interaction": interaction,
                "escalation": escalation,
            })

        # Check for approval requirement
        if require_approval:
            request = await self.workflow.request_approval(
                action_type="agent_response",
                title=f"Review agent response",
                description=f"User: {user_input[:100]}...\n\nAgent: {agent_output[:200]}...",
                action_details={
                    "interaction_id": interaction_id,
                    "user_input": user_input,
                    "agent_output": agent_output,
                    "confidence": confidence,
                },
                risk_level=TaskPriority.MEDIUM if confidence > 0.5 else TaskPriority.HIGH,
            )
            result["approval_request_id"] = request.id

        # Request feedback if configured
        if self.config.collect_feedback:
            import random
            if random.random() < self.config.feedback_sample_rate:
                result["feedback_requested"] = True
                result["feedback_target"] = {
                    "type": "interaction",
                    "id": interaction_id,
                }

        return result

    async def request_human_review(
        self,
        interaction_id: str,
        user_input: str,
        agent_output: str,
        confidence: float,
        wait_for_result: bool = True,
        timeout: Optional[float] = None,
    ) -> Optional[HumanTask]:
        """Request human review of an interaction.

        Args:
            interaction_id: Interaction ID
            user_input: User input
            agent_output: Agent output
            confidence: Agent confidence
            wait_for_result: Wait for review completion
            timeout: Timeout in seconds

        Returns:
            Completed task or None
        """
        context = TaskContext(
            original_input=user_input,
            ai_output=agent_output,
            ai_confidence=confidence,
            request_id=interaction_id,
        )

        task = await self.queue.create_task(
            task_type=TaskType.REVIEW,
            title=f"Review AI Response",
            description=f"Please review the AI response for accuracy and appropriateness.",
            instructions="""
1. Read the user's original input
2. Review the AI's response
3. Check for accuracy, helpfulness, and appropriateness
4. Approve if correct, or provide corrections
            """.strip(),
            context=context,
            priority=TaskPriority.HIGH if confidence < 0.5 else TaskPriority.MEDIUM,
            timeout_seconds=timeout or self.config.default_timeout,
            tags=["review", "ai-response", interaction_id],
        )

        if not wait_for_result:
            return task

        # Wait for completion
        while True:
            updated_task = await self.queue.get_task(task.id)
            if updated_task and updated_task.status in {
                TaskStatus.COMPLETED,
                TaskStatus.APPROVED,
                TaskStatus.REJECTED,
                TaskStatus.EXPIRED,
                TaskStatus.CANCELLED,
            }:
                return updated_task

            await asyncio.sleep(1)

    async def submit_feedback(
        self,
        interaction_id: str,
        user_id: str,
        rating: Optional[float] = None,
        thumbs_up: Optional[bool] = None,
        comment: Optional[str] = None,
        correction: Optional[str] = None,
    ) -> HumanFeedback:
        """Submit feedback for an interaction.

        Args:
            interaction_id: Interaction ID
            user_id: User submitting feedback
            rating: Rating (0-5)
            thumbs_up: Thumbs up/down
            comment: Comment
            correction: Corrected output

        Returns:
            Created feedback
        """
        if rating is not None:
            return await self.feedback.submit_rating(
                user_id=user_id,
                target_type="interaction",
                target_id=interaction_id,
                rating=rating,
                comment=comment,
            )
        elif thumbs_up is not None:
            return await self.feedback.submit_thumbs(
                user_id=user_id,
                target_type="interaction",
                target_id=interaction_id,
                thumbs_up=thumbs_up,
                comment=comment,
            )
        elif correction:
            return await self.feedback.submit_correction(
                user_id=user_id,
                target_type="interaction",
                target_id=interaction_id,
                correction=correction,
                comment=comment,
            )
        else:
            raise ValueError("Must provide rating, thumbs_up, or correction")

    async def get_interaction_feedback(
        self,
        interaction_id: str,
    ) -> Dict[str, Any]:
        """Get feedback summary for an interaction.

        Args:
            interaction_id: Interaction ID

        Returns:
            Feedback summary
        """
        return (await self.feedback.aggregate_feedback(
            "interaction",
            interaction_id,
        )).model_dump()

    def get_status(self) -> Dict[str, Any]:
        """Get handler status."""
        return {
            "config": self.config.model_dump(),
            "queue_status": self.queue.get_status(),
            "escalation_status": self.escalation.get_status(),
            "feedback_status": self.feedback.get_status(),
            "interaction_count": len(self._interaction_history),
        }


class AgentWrapper:
    """Wrapper to add HITL capabilities to an agent."""

    def __init__(
        self,
        agent: Any,
        hitl_handler: Optional[HITLHandler] = None,
        generate_method: str = "generate",
        confidence_key: str = "confidence",
    ):
        """Initialize wrapper.

        Args:
            agent: Agent to wrap
            hitl_handler: HITL handler
            generate_method: Method name for generation
            confidence_key: Key for confidence in response
        """
        self.agent = agent
        self.hitl = hitl_handler or HITLHandler()
        self.generate_method = generate_method
        self.confidence_key = confidence_key
        self._call_count = 0

    async def generate(
        self,
        user_input: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate response with HITL.

        Args:
            user_input: User input
            **kwargs: Additional arguments for agent

        Returns:
            Response with HITL metadata
        """
        import uuid

        interaction_id = str(uuid.uuid4())
        self._call_count += 1

        # Call underlying agent
        method = getattr(self.agent, self.generate_method)
        if asyncio.iscoroutinefunction(method):
            agent_response = await method(user_input, **kwargs)
        else:
            agent_response = method(user_input, **kwargs)

        # Extract output and confidence
        if isinstance(agent_response, dict):
            output = agent_response.get("output", agent_response.get("content", str(agent_response)))
            confidence = agent_response.get(self.confidence_key, 0.5)
        else:
            output = str(agent_response)
            confidence = 0.5

        # Process through HITL
        hitl_result = await self.hitl.process_interaction(
            interaction_id=interaction_id,
            user_input=user_input,
            agent_output=output,
            confidence=confidence,
            context=kwargs,
        )

        return {
            "interaction_id": interaction_id,
            "output": output,
            "confidence": confidence,
            "hitl": hitl_result,
            "original_response": agent_response,
        }

    def __getattr__(self, name: str) -> Any:
        """Proxy other methods to the wrapped agent."""
        return getattr(self.agent, name)


def with_hitl(
    handler: Optional[HITLHandler] = None,
    auto_escalate: bool = True,
    collect_feedback: bool = True,
):
    """Decorator to add HITL to an async function.

    Args:
        handler: HITL handler to use
        auto_escalate: Auto-escalate low confidence
        collect_feedback: Collect feedback

    Returns:
        Decorated function
    """
    from functools import wraps

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            import uuid

            hitl = handler or HITLHandler()
            interaction_id = str(uuid.uuid4())

            # Get user input from args/kwargs
            user_input = kwargs.get("user_input") or kwargs.get("input") or (args[0] if args else "")

            # Call function
            result = await func(*args, **kwargs) if asyncio.iscoroutinefunction(func) else func(*args, **kwargs)

            # Extract output and confidence
            if isinstance(result, dict):
                output = result.get("output", result.get("content", str(result)))
                confidence = result.get("confidence", 0.5)
            else:
                output = str(result)
                confidence = 0.5

            # Process through HITL
            if auto_escalate or collect_feedback:
                hitl_result = await hitl.process_interaction(
                    interaction_id=interaction_id,
                    user_input=str(user_input),
                    agent_output=output,
                    confidence=confidence,
                )

                if isinstance(result, dict):
                    result["hitl"] = hitl_result
                else:
                    result = {"output": result, "hitl": hitl_result}

            return result

        return wrapper

    return decorator


# Global handler
_default_handler: Optional[HITLHandler] = None


def get_hitl_handler(config: Optional[HITLConfig] = None) -> HITLHandler:
    """Get or create the default HITL handler.

    Args:
        config: Configuration

    Returns:
        HITLHandler instance
    """
    global _default_handler
    if _default_handler is None:
        _default_handler = HITLHandler(config)
    return _default_handler


def reset_default_handler() -> None:
    """Reset the global default handler for test isolation."""
    global _default_handler
    _default_handler = None
