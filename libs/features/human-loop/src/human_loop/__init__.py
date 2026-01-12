"""Human-in-the-Loop - Approval workflows, review queues, escalation, and feedback."""

from human_loop.models import (
    # Enums
    TaskPriority,
    TaskStatus,
    TaskType,
    DecisionType,
    EscalationLevel,
    FeedbackType,
    # Models
    HumanUser,
    TaskContext,
    DecisionOption,
    HumanTask,
    HumanDecision,
    HumanFeedback,
    ApprovalRequest,
    EscalationRequest,
    ReviewResult,
)

from human_loop.queue import (
    TaskQueue,
    get_task_queue,
)

from human_loop.approval import (
    ApprovalRule,
    ApprovalWorkflow,
    get_approval_workflow,
    approval_required,
)

from human_loop.escalation import (
    EscalationRule,
    EscalationPath,
    EscalationManager,
    get_escalation_manager,
)

from human_loop.feedback import (
    FeedbackAggregation,
    FeedbackCollector,
    get_feedback_collector,
)

from human_loop.gates import (
    GateConfig,
    GateResult,
    DecisionGate,
    ConfirmationGate,
    MultiChoiceGate,
    ReviewGate,
    GateRegistry,
    get_gate_registry,
    register_gate,
    human_decision,
    require_confirmation,
    sensitive_operation,
)

from human_loop.handlers import (
    HITLConfig,
    AgentInteraction,
    HITLHandler,
    AgentWrapper,
    with_hitl,
    get_hitl_handler,
)

__all__ = [
    # Enums
    "TaskPriority",
    "TaskStatus",
    "TaskType",
    "DecisionType",
    "EscalationLevel",
    "FeedbackType",
    # Models
    "HumanUser",
    "TaskContext",
    "DecisionOption",
    "HumanTask",
    "HumanDecision",
    "HumanFeedback",
    "ApprovalRequest",
    "EscalationRequest",
    "ReviewResult",
    # Queue
    "TaskQueue",
    "get_task_queue",
    # Approval
    "ApprovalRule",
    "ApprovalWorkflow",
    "get_approval_workflow",
    "approval_required",
    # Escalation
    "EscalationRule",
    "EscalationPath",
    "EscalationManager",
    "get_escalation_manager",
    # Feedback
    "FeedbackAggregation",
    "FeedbackCollector",
    "get_feedback_collector",
    # Gates
    "GateConfig",
    "GateResult",
    "DecisionGate",
    "ConfirmationGate",
    "MultiChoiceGate",
    "ReviewGate",
    "GateRegistry",
    "get_gate_registry",
    "register_gate",
    "human_decision",
    "require_confirmation",
    "sensitive_operation",
    # Handlers
    "HITLConfig",
    "AgentInteraction",
    "HITLHandler",
    "AgentWrapper",
    "with_hitl",
    "get_hitl_handler",
]

__version__ = "0.1.0"
