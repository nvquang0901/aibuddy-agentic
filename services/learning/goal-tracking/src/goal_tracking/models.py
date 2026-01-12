"""Data models for Goal Tracking Service."""

from datetime import datetime, date
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================

class GoalStatus(str, Enum):
    """Status of a goal."""
    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    ABANDONED = "abandoned"
    EXPIRED = "expired"


class GoalPriority(str, Enum):
    """Priority level of a goal."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class GoalCategory(str, Enum):
    """Category of learning goal."""
    SKILL = "skill"
    KNOWLEDGE = "knowledge"
    CERTIFICATION = "certification"
    PROJECT = "project"
    HABIT = "habit"
    CUSTOM = "custom"


class MilestoneStatus(str, Enum):
    """Status of a milestone."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class ProgressType(str, Enum):
    """Type of progress entry."""
    SESSION = "session"  # Learning session completed
    MILESTONE = "milestone"  # Milestone achieved
    MANUAL = "manual"  # Manual progress update
    ASSESSMENT = "assessment"  # Quiz/test score
    ACTIVITY = "activity"  # General activity


class NotificationType(str, Enum):
    """Type of notification."""
    REMINDER = "reminder"
    MILESTONE_ACHIEVED = "milestone_achieved"
    GOAL_COMPLETED = "goal_completed"
    STREAK_WARNING = "streak_warning"
    STREAK_BROKEN = "streak_broken"
    PROGRESS_UPDATE = "progress_update"
    DEADLINE_APPROACHING = "deadline_approaching"


class ReminderFrequency(str, Enum):
    """Frequency of reminders."""
    DAILY = "daily"
    WEEKLY = "weekly"
    CUSTOM = "custom"


# =============================================================================
# Milestone Models
# =============================================================================

class Milestone(BaseModel):
    """A milestone within a goal."""

    id: Optional[str] = None
    title: str = Field(..., description="Milestone title")
    description: Optional[str] = None

    # Progress
    target_value: float = Field(default=100, description="Target value to achieve")
    current_value: float = Field(default=0, description="Current progress value")
    unit: str = Field(default="percent", description="Unit of measurement")

    # Status
    status: MilestoneStatus = Field(default=MilestoneStatus.PENDING)
    order: int = Field(default=0, description="Order in the goal")

    # Dates
    target_date: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    # Rewards
    reward_points: int = Field(default=0, description="Points earned on completion")
    badge_id: Optional[str] = None

    @property
    def progress_percentage(self) -> float:
        """Calculate progress percentage."""
        if self.target_value <= 0:
            return 0
        return min(100, (self.current_value / self.target_value) * 100)

    @property
    def is_complete(self) -> bool:
        """Check if milestone is complete."""
        return self.status == MilestoneStatus.COMPLETED


# =============================================================================
# Goal Models
# =============================================================================

class Goal(BaseModel):
    """A learning goal."""

    id: Optional[str] = None
    user_id: str = Field(..., description="User who owns this goal")

    # Basic info
    title: str = Field(..., description="Goal title")
    description: Optional[str] = None
    category: GoalCategory = Field(default=GoalCategory.SKILL)
    tags: List[str] = Field(default_factory=list)

    # Status and priority
    status: GoalStatus = Field(default=GoalStatus.DRAFT)
    priority: GoalPriority = Field(default=GoalPriority.MEDIUM)

    # Progress tracking
    target_value: float = Field(default=100, description="Target completion value")
    current_value: float = Field(default=0, description="Current progress value")
    unit: str = Field(default="percent", description="Unit of measurement")

    # Milestones
    milestones: List[Milestone] = Field(default_factory=list)

    # Dates
    start_date: Optional[datetime] = None
    target_date: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    # Reminders
    reminder_enabled: bool = Field(default=True)
    reminder_frequency: ReminderFrequency = Field(default=ReminderFrequency.DAILY)
    reminder_time: Optional[str] = Field(None, description="Time in HH:MM format")
    reminder_days: List[int] = Field(default_factory=list, description="Days of week (0=Mon)")

    # Gamification
    total_points: int = Field(default=0, description="Total points earned")
    streak_days: int = Field(default=0, description="Current streak in days")
    longest_streak: int = Field(default=0, description="Longest streak achieved")
    last_activity_date: Optional[date] = None

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def progress_percentage(self) -> float:
        """Calculate overall progress percentage."""
        if self.target_value <= 0:
            return 0
        return min(100, (self.current_value / self.target_value) * 100)

    @property
    def is_complete(self) -> bool:
        """Check if goal is complete."""
        return self.status == GoalStatus.COMPLETED

    @property
    def is_active(self) -> bool:
        """Check if goal is active."""
        return self.status == GoalStatus.ACTIVE

    @property
    def days_remaining(self) -> Optional[int]:
        """Calculate days remaining until target date."""
        if not self.target_date:
            return None
        delta = self.target_date - datetime.utcnow()
        return max(0, delta.days)

    @property
    def milestones_completed(self) -> int:
        """Count completed milestones."""
        return sum(1 for m in self.milestones if m.is_complete)


# =============================================================================
# Progress Models
# =============================================================================

class ProgressEntry(BaseModel):
    """A single progress entry."""

    id: Optional[str] = None
    goal_id: str = Field(..., description="Associated goal ID")
    user_id: str = Field(..., description="User ID")

    # Progress data
    progress_type: ProgressType = Field(default=ProgressType.SESSION)
    value: float = Field(..., description="Progress value")
    previous_value: float = Field(default=0, description="Previous value before this entry")
    unit: str = Field(default="percent")

    # Context
    milestone_id: Optional[str] = None
    session_id: Optional[str] = None
    source: str = Field(default="manual", description="Source of progress (tutor, manual, etc.)")

    # Details
    title: Optional[str] = None
    description: Optional[str] = None
    duration_minutes: Optional[int] = None

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def value_change(self) -> float:
        """Calculate value change."""
        return self.value - self.previous_value


class DailyProgress(BaseModel):
    """Aggregated daily progress."""

    date: date
    user_id: str
    goal_id: Optional[str] = None

    # Aggregated values
    total_sessions: int = 0
    total_duration_minutes: int = 0
    total_progress_value: float = 0
    milestones_completed: int = 0

    # Activity
    activities: List[str] = Field(default_factory=list)


# =============================================================================
# Analytics Models
# =============================================================================

class GoalAnalytics(BaseModel):
    """Analytics for a single goal."""

    goal_id: str
    user_id: str

    # Progress stats
    total_progress: float = 0
    average_daily_progress: float = 0
    best_daily_progress: float = 0

    # Time stats
    total_time_minutes: int = 0
    average_session_minutes: float = 0
    total_sessions: int = 0

    # Milestones
    milestones_total: int = 0
    milestones_completed: int = 0
    milestones_on_track: int = 0

    # Streaks
    current_streak: int = 0
    longest_streak: int = 0
    total_active_days: int = 0

    # Projections
    estimated_completion_date: Optional[datetime] = None
    on_track: bool = True
    days_ahead_behind: int = 0

    # Period
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None


class UserAnalytics(BaseModel):
    """Analytics for a user across all goals."""

    user_id: str

    # Goals overview
    total_goals: int = 0
    active_goals: int = 0
    completed_goals: int = 0
    completion_rate: float = 0

    # Progress
    total_progress_points: int = 0
    total_time_minutes: int = 0
    total_sessions: int = 0

    # Streaks
    current_streak: int = 0
    longest_streak: int = 0

    # Activity
    active_days_this_week: int = 0
    active_days_this_month: int = 0

    # Top categories
    top_categories: Dict[str, int] = Field(default_factory=dict)

    # Recent activity
    last_activity_date: Optional[date] = None

    # Period
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None


class StreakInfo(BaseModel):
    """Streak information."""

    user_id: str
    current_streak: int = 0
    longest_streak: int = 0
    last_activity_date: Optional[date] = None
    streak_start_date: Optional[date] = None
    is_at_risk: bool = False  # If user hasn't logged activity today
    hours_until_break: Optional[int] = None


# =============================================================================
# Notification Models
# =============================================================================

class Notification(BaseModel):
    """A notification to send to user."""

    id: Optional[str] = None
    user_id: str
    notification_type: NotificationType

    # Content
    title: str
    message: str
    action_url: Optional[str] = None

    # Related entities
    goal_id: Optional[str] = None
    milestone_id: Optional[str] = None

    # Status
    sent: bool = False
    read: bool = False
    sent_at: Optional[datetime] = None
    read_at: Optional[datetime] = None

    # Scheduling
    scheduled_for: Optional[datetime] = None

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


# =============================================================================
# Event Models (for Kafka)
# =============================================================================

class GoalEvent(BaseModel):
    """Event for goal changes."""

    event_id: str
    event_type: str  # created, updated, completed, abandoned
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    user_id: str
    goal_id: str
    goal_title: str

    details: Dict[str, Any] = Field(default_factory=dict)


class ProgressEvent(BaseModel):
    """Event for progress updates."""

    event_id: str
    event_type: str = "progress"
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    user_id: str
    goal_id: str
    progress_entry: ProgressEntry

    # Context
    new_total_progress: float = 0
    milestone_achieved: Optional[str] = None
    goal_completed: bool = False


class NotificationEvent(BaseModel):
    """Event for sending notifications."""

    event_id: str
    event_type: str = "notification"
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    notification: Notification


# =============================================================================
# API Request/Response Models
# =============================================================================

class CreateGoalRequest(BaseModel):
    """Request to create a goal."""

    title: str
    description: Optional[str] = None
    category: GoalCategory = GoalCategory.SKILL
    tags: List[str] = Field(default_factory=list)
    priority: GoalPriority = GoalPriority.MEDIUM

    target_value: float = 100
    unit: str = "percent"

    target_date: Optional[datetime] = None
    start_date: Optional[datetime] = None

    milestones: List[Milestone] = Field(default_factory=list)

    reminder_enabled: bool = True
    reminder_frequency: ReminderFrequency = ReminderFrequency.DAILY
    reminder_time: Optional[str] = None


class UpdateGoalRequest(BaseModel):
    """Request to update a goal."""

    title: Optional[str] = None
    description: Optional[str] = None
    category: Optional[GoalCategory] = None
    tags: Optional[List[str]] = None
    priority: Optional[GoalPriority] = None
    status: Optional[GoalStatus] = None

    target_value: Optional[float] = None
    target_date: Optional[datetime] = None

    reminder_enabled: Optional[bool] = None
    reminder_frequency: Optional[ReminderFrequency] = None
    reminder_time: Optional[str] = None


class RecordProgressRequest(BaseModel):
    """Request to record progress."""

    goal_id: str
    value: float
    progress_type: ProgressType = ProgressType.MANUAL

    milestone_id: Optional[str] = None
    session_id: Optional[str] = None
    source: str = "manual"

    title: Optional[str] = None
    description: Optional[str] = None
    duration_minutes: Optional[int] = None

    metadata: Dict[str, Any] = Field(default_factory=dict)


class GoalResponse(BaseModel):
    """Response with goal data."""

    goal: Goal
    analytics: Optional[GoalAnalytics] = None


class GoalListResponse(BaseModel):
    """Response with list of goals."""

    goals: List[Goal]
    total: int
    active: int
    completed: int


class ProgressResponse(BaseModel):
    """Response after recording progress."""

    progress_entry: ProgressEntry
    goal: Goal
    milestone_achieved: Optional[Milestone] = None
    goal_completed: bool = False
    streak_updated: bool = False
    new_streak: int = 0


class AnalyticsResponse(BaseModel):
    """Response with analytics data."""

    user_analytics: Optional[UserAnalytics] = None
    goal_analytics: Optional[GoalAnalytics] = None
    streak_info: Optional[StreakInfo] = None
    daily_progress: List[DailyProgress] = Field(default_factory=list)
