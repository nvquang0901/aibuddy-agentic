"""
Core Data Models for Prioritization System

Defines all enums, base models, and data structures used across
the prioritization package.
"""

from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field


# ============================================================
# Enums
# ============================================================


class PriorityLevel(str, Enum):
    """Standard priority levels."""

    LOWEST = "lowest"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    HIGHEST = "highest"
    CRITICAL = "critical"

    @property
    def numeric_value(self) -> int:
        """Get numeric value for comparison."""
        values = {
            "lowest": 0,
            "low": 20,
            "medium": 40,
            "high": 60,
            "highest": 80,
            "critical": 100,
        }
        return values[self.value]

    @classmethod
    def from_score(cls, score: float) -> "PriorityLevel":
        """Convert numeric score (0-100) to priority level."""
        if score >= 90:
            return cls.CRITICAL
        elif score >= 70:
            return cls.HIGHEST
        elif score >= 50:
            return cls.HIGH
        elif score >= 30:
            return cls.MEDIUM
        elif score >= 10:
            return cls.LOW
        return cls.LOWEST


class ScoringFactor(str, Enum):
    """Factors used in priority scoring."""

    URGENCY = "urgency"
    IMPACT = "impact"
    EFFORT = "effort"
    COST = "cost"
    RISK = "risk"
    VALUE = "value"
    DEPENDENCIES = "dependencies"
    AGE = "age"
    DEADLINE = "deadline"
    USER_PRIORITY = "user_priority"
    SYSTEM_LOAD = "system_load"
    RESOURCE_AVAILABILITY = "resource_availability"
    CUSTOM = "custom"


class AdjustmentTrigger(str, Enum):
    """Triggers for dynamic priority adjustment."""

    TIME_BASED = "time_based"
    DEADLINE_PROXIMITY = "deadline_proximity"
    RESOURCE_CHANGE = "resource_change"
    LOAD_CHANGE = "load_change"
    DEPENDENCY_RESOLVED = "dependency_resolved"
    ESCALATION = "escalation"
    MANUAL = "manual"
    SLA_WARNING = "sla_warning"


class ScheduleType(str, Enum):
    """Types of scheduling."""

    IMMEDIATE = "immediate"
    SCHEDULED = "scheduled"
    RECURRING = "recurring"
    WINDOW = "window"
    DEADLINE = "deadline"


class ConflictType(str, Enum):
    """Types of priority conflicts."""

    RESOURCE_CONTENTION = "resource_contention"
    DEADLINE_OVERLAP = "deadline_overlap"
    DEPENDENCY_CONFLICT = "dependency_conflict"
    CAPACITY_EXCEEDED = "capacity_exceeded"
    PRIORITY_TIE = "priority_tie"


class ResolutionStrategy(str, Enum):
    """Strategies for conflict resolution."""

    HIGHEST_PRIORITY = "highest_priority"
    EARLIEST_DEADLINE = "earliest_deadline"
    SHORTEST_FIRST = "shortest_first"
    LONGEST_FIRST = "longest_first"
    ROUND_ROBIN = "round_robin"
    WEIGHTED_FAIR = "weighted_fair"
    NEGOTIATION = "negotiation"
    PREEMPTION = "preemption"


class QueuePolicy(str, Enum):
    """Queue scheduling policies."""

    FIFO = "fifo"
    LIFO = "lifo"
    PRIORITY = "priority"
    WEIGHTED_FAIR = "weighted_fair"
    DEADLINE = "deadline"
    DEFICIT_ROUND_ROBIN = "deficit_round_robin"


class SLAStatus(str, Enum):
    """SLA compliance status."""

    COMPLIANT = "compliant"
    WARNING = "warning"
    VIOLATED = "violated"
    AT_RISK = "at_risk"


# ============================================================
# Scoring Models
# ============================================================


class FactorWeight(BaseModel):
    """Weight configuration for a scoring factor."""

    factor: ScoringFactor
    weight: float = Field(ge=0.0, le=1.0, default=0.5)
    enabled: bool = True
    custom_scorer: str | None = None  # Name of custom scoring function


class ScoringConfig(BaseModel):
    """Configuration for priority scoring."""

    weights: list[FactorWeight] = Field(default_factory=list)
    normalize: bool = True
    min_score: float = 0.0
    max_score: float = 100.0
    default_score: float = 50.0


class FactorScore(BaseModel):
    """Score for a single factor."""

    factor: ScoringFactor
    raw_value: float
    weighted_value: float
    weight: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class PriorityScore(BaseModel):
    """Complete priority score result."""

    item_id: str
    total_score: float
    level: PriorityLevel
    factor_scores: list[FactorScore] = Field(default_factory=list)
    computed_at: datetime = Field(default_factory=datetime.now)
    valid_until: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Adjustment Models
# ============================================================


class AdjustmentRule(BaseModel):
    """Rule for dynamic priority adjustment."""

    rule_id: str
    name: str
    trigger: AdjustmentTrigger
    condition: str  # Expression to evaluate
    adjustment: float  # Score adjustment (-100 to +100)
    max_adjustment: float = 50.0
    cooldown_seconds: int = 60
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgeBoostConfig(BaseModel):
    """Configuration for age-based priority boosting."""

    enabled: bool = True
    boost_per_minute: float = 0.1
    max_boost: float = 30.0
    start_after_minutes: int = 5


class DeadlineConfig(BaseModel):
    """Configuration for deadline-based priority adjustment."""

    enabled: bool = True
    warning_threshold_minutes: int = 60
    critical_threshold_minutes: int = 15
    warning_boost: float = 20.0
    critical_boost: float = 50.0
    overdue_boost: float = 100.0


class AdjustmentResult(BaseModel):
    """Result of a priority adjustment."""

    item_id: str
    original_score: float
    adjusted_score: float
    adjustments: list[dict[str, Any]] = Field(default_factory=list)
    triggered_rules: list[str] = Field(default_factory=list)
    adjusted_at: datetime = Field(default_factory=datetime.now)


# ============================================================
# Scheduler Models
# ============================================================


class TimeWindow(BaseModel):
    """Time window for scheduling."""

    start: datetime
    end: datetime
    priority_multiplier: float = 1.0
    max_items: int | None = None
    allowed_priorities: list[PriorityLevel] | None = None

    @property
    def duration(self) -> timedelta:
        """Get window duration."""
        return self.end - self.start

    def contains(self, dt: datetime) -> bool:
        """Check if datetime is within window."""
        return self.start <= dt <= self.end


class ScheduleSlot(BaseModel):
    """A scheduled time slot."""

    slot_id: str
    item_id: str
    window: TimeWindow
    scheduled_at: datetime = Field(default_factory=datetime.now)
    executed_at: datetime | None = None
    completed_at: datetime | None = None
    status: str = "scheduled"


class SLADefinition(BaseModel):
    """Service Level Agreement definition."""

    sla_id: str
    name: str
    priority_level: PriorityLevel
    max_wait_time: timedelta
    max_execution_time: timedelta | None = None
    target_completion_rate: float = 0.95
    warning_threshold: float = 0.8  # % of max_wait_time
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScheduledItem(BaseModel):
    """Item scheduled for execution."""

    item_id: str
    priority_score: float
    priority_level: PriorityLevel
    created_at: datetime = Field(default_factory=datetime.now)
    deadline: datetime | None = None
    estimated_duration: timedelta | None = None
    sla_id: str | None = None
    scheduled_slot: ScheduleSlot | None = None
    dependencies: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Queue Models
# ============================================================


class QueueConfig(BaseModel):
    """Configuration for fair queue."""

    policy: QueuePolicy = QueuePolicy.WEIGHTED_FAIR
    max_size: int | None = None
    enable_aging: bool = True
    aging_boost_per_second: float = 0.01
    starvation_threshold_seconds: int = 300
    starvation_boost: float = 25.0
    preemption_enabled: bool = False
    preemption_threshold: float = 90.0  # Score threshold for preemption


class QueueItem(BaseModel):
    """Item in a priority queue."""

    item_id: str
    priority_score: float
    priority_level: PriorityLevel
    enqueued_at: datetime = Field(default_factory=datetime.now)
    last_boosted_at: datetime | None = None
    boost_count: int = 0
    effective_score: float | None = None
    weight: float = 1.0
    payload: dict[str, Any] = Field(default_factory=dict)

    def calculate_effective_score(self, aging_boost_per_second: float = 0.01) -> float:
        """Calculate effective score including aging."""
        age_seconds = (datetime.now() - self.enqueued_at).total_seconds()
        aging_boost = age_seconds * aging_boost_per_second
        return self.priority_score + aging_boost


class QueueStats(BaseModel):
    """Statistics for a queue."""

    queue_id: str
    total_items: int = 0
    items_by_priority: dict[str, int] = Field(default_factory=dict)
    avg_wait_time_seconds: float = 0.0
    max_wait_time_seconds: float = 0.0
    throughput_per_minute: float = 0.0
    starvation_count: int = 0
    preemption_count: int = 0
    computed_at: datetime = Field(default_factory=datetime.now)


# ============================================================
# Conflict & Arbitration Models
# ============================================================


class Conflict(BaseModel):
    """Represents a priority conflict."""

    conflict_id: str
    conflict_type: ConflictType
    item_ids: list[str]
    resource_id: str | None = None
    detected_at: datetime = Field(default_factory=datetime.now)
    severity: float = 0.5  # 0-1
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class NegotiationOffer(BaseModel):
    """Offer in priority negotiation."""

    offer_id: str
    conflict_id: str
    item_id: str
    proposed_priority: float
    proposed_delay: timedelta | None = None
    compensation: dict[str, Any] | None = None
    accepted: bool | None = None


class ResolutionResult(BaseModel):
    """Result of conflict resolution."""

    conflict_id: str
    strategy_used: ResolutionStrategy
    winner_id: str | None = None
    new_priorities: dict[str, float] = Field(default_factory=dict)
    delayed_items: list[str] = Field(default_factory=list)
    preempted_items: list[str] = Field(default_factory=list)
    resolved_at: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Analytics Models
# ============================================================


class SLAMetrics(BaseModel):
    """SLA compliance metrics."""

    sla_id: str
    period_start: datetime
    period_end: datetime
    total_items: int = 0
    compliant_items: int = 0
    violated_items: int = 0
    avg_wait_time: timedelta = Field(default_factory=lambda: timedelta())
    avg_execution_time: timedelta = Field(default_factory=lambda: timedelta())
    compliance_rate: float = 0.0
    status: SLAStatus = SLAStatus.COMPLIANT


class PriorityMetrics(BaseModel):
    """Metrics for priority level performance."""

    priority_level: PriorityLevel
    period_start: datetime
    period_end: datetime
    total_items: int = 0
    completed_items: int = 0
    avg_score: float = 0.0
    avg_wait_time_seconds: float = 0.0
    avg_processing_time_seconds: float = 0.0
    throughput_per_hour: float = 0.0
    starvation_incidents: int = 0


class AnalyticsReport(BaseModel):
    """Comprehensive analytics report."""

    report_id: str
    period_start: datetime
    period_end: datetime
    generated_at: datetime = Field(default_factory=datetime.now)
    sla_metrics: list[SLAMetrics] = Field(default_factory=list)
    priority_metrics: list[PriorityMetrics] = Field(default_factory=list)
    total_processed: int = 0
    total_conflicts: int = 0
    total_preemptions: int = 0
    avg_priority_score: float = 0.0
    score_distribution: dict[str, int] = Field(default_factory=dict)
    recommendations: list[str] = Field(default_factory=list)


# ============================================================
# Event Models
# ============================================================


class PriorityEvent(BaseModel):
    """Event in the prioritization system."""

    event_id: str
    event_type: str
    item_id: str | None = None
    timestamp: datetime = Field(default_factory=datetime.now)
    old_value: Any = None
    new_value: Any = None
    triggered_by: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EventHandler(BaseModel):
    """Handler configuration for priority events."""

    handler_id: str
    event_types: list[str]
    callback_name: str
    enabled: bool = True
    async_execution: bool = True
