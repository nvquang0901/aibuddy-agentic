"""Models for Human-in-the-Loop system."""

import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class TaskPriority(str, Enum):
    """Task priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"
    CRITICAL = "critical"


class TaskStatus(str, Enum):
    """Task status."""

    PENDING = "pending"  # Waiting for human
    ASSIGNED = "assigned"  # Assigned to someone
    IN_PROGRESS = "in_progress"  # Being worked on
    COMPLETED = "completed"  # Human completed task
    APPROVED = "approved"  # Approved by human
    REJECTED = "rejected"  # Rejected by human
    EXPIRED = "expired"  # Timed out
    CANCELLED = "cancelled"  # Cancelled
    ESCALATED = "escalated"  # Escalated to higher level


class TaskType(str, Enum):
    """Types of human tasks."""

    REVIEW = "review"  # Review AI output
    APPROVAL = "approval"  # Approve action
    DECISION = "decision"  # Make decision
    CORRECTION = "correction"  # Correct AI output
    LABELING = "labeling"  # Label data
    VERIFICATION = "verification"  # Verify information
    ESCALATION = "escalation"  # Handle escalated issue
    FEEDBACK = "feedback"  # Provide feedback
    CUSTOM = "custom"  # Custom task type


class DecisionType(str, Enum):
    """Types of decisions."""

    BINARY = "binary"  # Yes/No
    MULTIPLE_CHOICE = "multiple_choice"  # Select from options
    FREE_TEXT = "free_text"  # Free text input
    RATING = "rating"  # Numeric rating
    RANKING = "ranking"  # Rank options
    CLASSIFICATION = "classification"  # Classify into category


class EscalationLevel(str, Enum):
    """Escalation levels."""

    L1 = "l1"  # First line support
    L2 = "l2"  # Second line support
    L3 = "l3"  # Expert/specialist
    MANAGER = "manager"  # Management
    EXECUTIVE = "executive"  # Executive level


class FeedbackType(str, Enum):
    """Types of feedback."""

    RATING = "rating"  # Numeric rating
    THUMBS = "thumbs"  # Thumbs up/down
    CORRECTION = "correction"  # Corrected output
    COMMENT = "comment"  # Text comment
    CATEGORY = "category"  # Categorized feedback
    DETAILED = "detailed"  # Multi-field feedback


class HumanUser(BaseModel):
    """Human user information."""

    id: str = Field(..., description="User identifier")
    name: Optional[str] = Field(default=None, description="User name")
    email: Optional[str] = Field(default=None, description="User email")
    roles: List[str] = Field(default_factory=list, description="User roles")
    skills: List[str] = Field(default_factory=list, description="User skills")
    escalation_level: EscalationLevel = Field(
        default=EscalationLevel.L1,
        description="User's escalation level",
    )
    max_concurrent_tasks: int = Field(default=10, description="Max concurrent tasks")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TaskContext(BaseModel):
    """Context for a human task."""

    # Original request
    original_input: Optional[str] = Field(default=None, description="Original user input")
    ai_output: Optional[str] = Field(default=None, description="AI generated output")

    # Related data
    conversation_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)
    request_id: Optional[str] = Field(default=None)

    # Additional context
    related_tasks: List[str] = Field(default_factory=list)
    attachments: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # AI reasoning
    ai_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    ai_reasoning: Optional[str] = Field(default=None)
    suggested_action: Optional[str] = Field(default=None)


class DecisionOption(BaseModel):
    """Option for decision tasks."""

    id: str = Field(..., description="Option identifier")
    label: str = Field(..., description="Display label")
    description: Optional[str] = Field(default=None)
    value: Any = Field(default=None, description="Option value")
    is_default: bool = Field(default=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HumanTask(BaseModel):
    """A task requiring human action."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_type: TaskType = Field(..., description="Type of task")
    title: str = Field(..., description="Task title")
    description: Optional[str] = Field(default=None, description="Detailed description")
    instructions: Optional[str] = Field(default=None, description="Instructions for human")

    # Status and assignment
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    priority: TaskPriority = Field(default=TaskPriority.MEDIUM)
    assigned_to: Optional[str] = Field(default=None, description="Assigned user ID")
    assigned_at: Optional[datetime] = Field(default=None)

    # Context
    context: TaskContext = Field(default_factory=TaskContext)

    # Decision configuration
    decision_type: Optional[DecisionType] = Field(default=None)
    options: List[DecisionOption] = Field(default_factory=list)
    allow_multiple: bool = Field(default=False)
    require_comment: bool = Field(default=False)

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    due_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)
    timeout_seconds: Optional[float] = Field(default=None)

    # Escalation
    escalation_level: EscalationLevel = Field(default=EscalationLevel.L1)
    escalated_from: Optional[str] = Field(default=None, description="Previous task ID")
    escalation_count: int = Field(default=0)

    # Result
    result: Optional[Dict[str, Any]] = Field(default=None)
    human_comment: Optional[str] = Field(default=None)

    # Metadata
    source: Optional[str] = Field(default=None, description="Source system")
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_overdue(self) -> bool:
        """Check if task is overdue."""
        if self.due_at and self.status not in {
            TaskStatus.COMPLETED,
            TaskStatus.APPROVED,
            TaskStatus.REJECTED,
            TaskStatus.CANCELLED,
        }:
            return datetime.utcnow() > self.due_at
        return False

    @property
    def is_expired(self) -> bool:
        """Check if task has expired."""
        if self.timeout_seconds and self.status == TaskStatus.PENDING:
            elapsed = (datetime.utcnow() - self.created_at).total_seconds()
            return elapsed > self.timeout_seconds
        return False

    @property
    def wait_time_seconds(self) -> float:
        """Get time waiting for human."""
        if self.completed_at:
            return (self.completed_at - self.created_at).total_seconds()
        return (datetime.utcnow() - self.created_at).total_seconds()


class HumanDecision(BaseModel):
    """Decision made by a human."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str = Field(..., description="Related task ID")
    user_id: str = Field(..., description="User who made decision")

    # Decision details
    decision_type: DecisionType = Field(...)
    selected_options: List[str] = Field(default_factory=list)
    value: Optional[Any] = Field(default=None)
    comment: Optional[str] = Field(default=None)

    # Confidence
    confidence: Optional[float] = Field(default=None, ge=0, le=1)

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)
    time_taken_seconds: Optional[float] = Field(default=None)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HumanFeedback(BaseModel):
    """Feedback from a human."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = Field(..., description="User providing feedback")
    feedback_type: FeedbackType = Field(...)

    # Target
    target_type: str = Field(..., description="What is being rated (response, task, etc.)")
    target_id: str = Field(..., description="ID of target")

    # Feedback content
    rating: Optional[float] = Field(default=None, ge=0, le=5)
    thumbs_up: Optional[bool] = Field(default=None)
    comment: Optional[str] = Field(default=None)
    correction: Optional[str] = Field(default=None)
    categories: List[str] = Field(default_factory=list)

    # Detailed feedback fields
    accuracy_rating: Optional[float] = Field(default=None, ge=0, le=5)
    helpfulness_rating: Optional[float] = Field(default=None, ge=0, le=5)
    clarity_rating: Optional[float] = Field(default=None, ge=0, le=5)
    improvement_suggestions: Optional[str] = Field(default=None)

    # Context
    context: Dict[str, Any] = Field(default_factory=dict)

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ApprovalRequest(BaseModel):
    """Request for human approval."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field(..., description="Approval request title")
    description: Optional[str] = Field(default=None)

    # What needs approval
    action_type: str = Field(..., description="Type of action requiring approval")
    action_details: Dict[str, Any] = Field(default_factory=dict)
    risk_level: TaskPriority = Field(default=TaskPriority.MEDIUM)

    # Approval chain
    required_approvers: int = Field(default=1, ge=1)
    approver_roles: List[str] = Field(default_factory=list)
    specific_approvers: List[str] = Field(default_factory=list)

    # Current state
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    approvals: List[Dict[str, Any]] = Field(default_factory=list)
    rejections: List[Dict[str, Any]] = Field(default_factory=list)

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = Field(default=None)

    # Metadata
    requester_id: Optional[str] = Field(default=None)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def approval_count(self) -> int:
        """Get number of approvals."""
        return len(self.approvals)

    @property
    def is_approved(self) -> bool:
        """Check if fully approved."""
        return self.approval_count >= self.required_approvers

    @property
    def is_rejected(self) -> bool:
        """Check if rejected."""
        return len(self.rejections) > 0


class EscalationRequest(BaseModel):
    """Request for escalation to human."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    reason: str = Field(..., description="Reason for escalation")
    description: Optional[str] = Field(default=None)

    # Source
    source_task_id: Optional[str] = Field(default=None)
    source_type: str = Field(default="ai", description="What triggered escalation")

    # Escalation details
    current_level: EscalationLevel = Field(default=EscalationLevel.L1)
    target_level: EscalationLevel = Field(default=EscalationLevel.L2)
    escalation_path: List[str] = Field(default_factory=list)

    # Context
    context: TaskContext = Field(default_factory=TaskContext)

    # Urgency
    priority: TaskPriority = Field(default=TaskPriority.HIGH)

    # Status
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    assigned_to: Optional[str] = Field(default=None)

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime] = Field(default=None)

    # Result
    resolution: Optional[str] = Field(default=None)
    resolved_by: Optional[str] = Field(default=None)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ReviewResult(BaseModel):
    """Result of a human review."""

    task_id: str = Field(...)
    reviewer_id: str = Field(...)
    status: TaskStatus = Field(...)

    # Review outcome
    approved: bool = Field(default=False)
    corrections: Optional[str] = Field(default=None)
    feedback: Optional[str] = Field(default=None)

    # Ratings
    quality_score: Optional[float] = Field(default=None, ge=0, le=5)
    accuracy_score: Optional[float] = Field(default=None, ge=0, le=5)

    # Timing
    reviewed_at: datetime = Field(default_factory=datetime.utcnow)
    review_duration_seconds: Optional[float] = Field(default=None)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
