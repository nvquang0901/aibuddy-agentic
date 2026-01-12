"""
Prioritization Package

Unified prioritization system providing multi-factor scoring,
dynamic adjustment, fair queuing, conflict resolution, and analytics.
"""

# Models
from .models import (
    # Enums
    PriorityLevel,
    ScoringFactor,
    AdjustmentTrigger,
    ScheduleType,
    ConflictType,
    ResolutionStrategy,
    QueuePolicy,
    SLAStatus,
    # Scoring Models
    FactorWeight,
    ScoringConfig,
    FactorScore,
    PriorityScore,
    # Adjustment Models
    AdjustmentRule,
    AgeBoostConfig,
    DeadlineConfig,
    AdjustmentResult,
    # Scheduler Models
    TimeWindow,
    ScheduleSlot,
    SLADefinition,
    ScheduledItem,
    # Queue Models
    QueueConfig,
    QueueItem,
    QueueStats,
    # Conflict Models
    Conflict,
    NegotiationOffer,
    ResolutionResult,
    # Analytics Models
    SLAMetrics,
    PriorityMetrics,
    AnalyticsReport,
    # Event Models
    PriorityEvent,
    EventHandler,
)

# Priority Scorer
from .scorer import (
    # Factor Scorers
    FactorScorer,
    UrgencyScorer,
    ImpactScorer,
    EffortScorer,
    CostScorer,
    RiskScorer,
    ValueScorer,
    DependencyScorer,
    AgeScorer,
    DeadlineScorer,
    UserPriorityScorer,
    SystemLoadScorer,
    ResourceAvailabilityScorer,
    # Engine
    ScoringEngine,
    # High-level API
    PriorityScorer,
    # Builder
    ScoringConfigBuilder,
    # Functions
    get_priority_scorer,
    score_priority,
    rank_by_priority,
)

# Dynamic Adjuster
from .adjuster import (
    # Strategies
    AdjustmentStrategy,
    AgeBoostStrategy,
    DeadlineProximityStrategy,
    ResourceAvailabilityStrategy,
    SystemLoadStrategy,
    DependencyStrategy,
    EscalationStrategy,
    SLAWarningStrategy,
    # Rule Engine
    RuleEngine,
    # Main Adjuster
    DynamicAdjuster,
    BackgroundAdjuster,
    # Builder
    AdjustmentRuleBuilder,
    # Predefined Rules
    create_vip_customer_rule,
    create_high_value_rule,
    create_retry_boost_rule,
    create_stale_item_rule,
    # Functions
    get_dynamic_adjuster,
    get_background_adjuster,
    adjust_priority,
    create_adjustment_rule,
)

# Priority Scheduler
from .scheduler import (
    # SLA Manager
    SLAManager,
    # Time Window Manager
    TimeWindowManager,
    # Scheduling Strategies
    SchedulingStrategy,
    PriorityFirstStrategy,
    DeadlineFirstStrategy,
    ShortestFirstStrategy,
    HybridStrategy,
    # Main Scheduler
    PriorityScheduler,
    SchedulerService,
    # Predefined SLAs
    create_critical_sla,
    create_high_sla,
    create_medium_sla,
    create_low_sla,
    register_default_slas,
    # Functions
    get_priority_scheduler,
    submit_item,
    schedule_next,
)

# Fair Queue
from .fair_queue import (
    # Base Queue
    BaseQueue,
    FIFOQueue,
    LIFOQueue,
    PriorityQueue,
    DeadlineQueue,
    # Weighted Fair Queue
    PriorityBucket,
    WeightedFairQueue,
    DeficitRoundRobinQueue,
    # Manager
    FairQueueManager,
    MultiQueueManager,
    # Processor
    QueueProcessor,
    # Functions
    get_fair_queue,
    get_multi_queue_manager,
    enqueue_item,
    dequeue_item,
)

# Priority Arbiter
from .arbiter import (
    # Conflict Detection
    ConflictDetector,
    # Resolution Strategies
    ResolutionStrategyHandler,
    HighestPriorityStrategy,
    EarliestDeadlineStrategy,
    ShortestFirstStrategy,
    LongestFirstStrategy,
    RoundRobinStrategy,
    WeightedFairStrategy,
    PreemptionStrategy,
    # Negotiation
    NegotiationManager,
    # Main Arbiter
    PriorityArbiter,
    # Policy
    ConflictPolicy,
    PolicyBasedArbiter,
    # Functions
    get_priority_arbiter,
    detect_conflicts,
    resolve_conflict,
    resolve_all_conflicts,
)

# Priority Analytics
from .analytics import (
    # Data Collection
    ItemRecord,
    DataCollector,
    # Analyzers
    SLAAnalyzer,
    PriorityAnalyzer,
    # Report Generator
    ReportGenerator,
    # Dashboard
    DashboardMetrics,
    # Effectiveness
    EffectivenessCalculator,
    # Functions
    get_data_collector,
    get_report_generator,
    record_item_created,
    record_item_completed,
    generate_analytics_report,
)

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # === Models ===
    # Enums
    "PriorityLevel",
    "ScoringFactor",
    "AdjustmentTrigger",
    "ScheduleType",
    "ConflictType",
    "ResolutionStrategy",
    "QueuePolicy",
    "SLAStatus",
    # Scoring Models
    "FactorWeight",
    "ScoringConfig",
    "FactorScore",
    "PriorityScore",
    # Adjustment Models
    "AdjustmentRule",
    "AgeBoostConfig",
    "DeadlineConfig",
    "AdjustmentResult",
    # Scheduler Models
    "TimeWindow",
    "ScheduleSlot",
    "SLADefinition",
    "ScheduledItem",
    # Queue Models
    "QueueConfig",
    "QueueItem",
    "QueueStats",
    # Conflict Models
    "Conflict",
    "NegotiationOffer",
    "ResolutionResult",
    # Analytics Models
    "SLAMetrics",
    "PriorityMetrics",
    "AnalyticsReport",
    # Event Models
    "PriorityEvent",
    "EventHandler",
    # === Priority Scorer ===
    "FactorScorer",
    "UrgencyScorer",
    "ImpactScorer",
    "EffortScorer",
    "CostScorer",
    "RiskScorer",
    "ValueScorer",
    "DependencyScorer",
    "AgeScorer",
    "DeadlineScorer",
    "UserPriorityScorer",
    "SystemLoadScorer",
    "ResourceAvailabilityScorer",
    "ScoringEngine",
    "PriorityScorer",
    "ScoringConfigBuilder",
    "get_priority_scorer",
    "score_priority",
    "rank_by_priority",
    # === Dynamic Adjuster ===
    "AdjustmentStrategy",
    "AgeBoostStrategy",
    "DeadlineProximityStrategy",
    "ResourceAvailabilityStrategy",
    "SystemLoadStrategy",
    "DependencyStrategy",
    "EscalationStrategy",
    "SLAWarningStrategy",
    "RuleEngine",
    "DynamicAdjuster",
    "BackgroundAdjuster",
    "AdjustmentRuleBuilder",
    "create_vip_customer_rule",
    "create_high_value_rule",
    "create_retry_boost_rule",
    "create_stale_item_rule",
    "get_dynamic_adjuster",
    "get_background_adjuster",
    "adjust_priority",
    "create_adjustment_rule",
    # === Priority Scheduler ===
    "SLAManager",
    "TimeWindowManager",
    "SchedulingStrategy",
    "PriorityFirstStrategy",
    "DeadlineFirstStrategy",
    "ShortestFirstStrategy",
    "HybridStrategy",
    "PriorityScheduler",
    "SchedulerService",
    "create_critical_sla",
    "create_high_sla",
    "create_medium_sla",
    "create_low_sla",
    "register_default_slas",
    "get_priority_scheduler",
    "submit_item",
    "schedule_next",
    # === Fair Queue ===
    "BaseQueue",
    "FIFOQueue",
    "LIFOQueue",
    "PriorityQueue",
    "DeadlineQueue",
    "PriorityBucket",
    "WeightedFairQueue",
    "DeficitRoundRobinQueue",
    "FairQueueManager",
    "MultiQueueManager",
    "QueueProcessor",
    "get_fair_queue",
    "get_multi_queue_manager",
    "enqueue_item",
    "dequeue_item",
    # === Priority Arbiter ===
    "ConflictDetector",
    "ResolutionStrategyHandler",
    "HighestPriorityStrategy",
    "EarliestDeadlineStrategy",
    "ShortestFirstStrategy",
    "LongestFirstStrategy",
    "RoundRobinStrategy",
    "WeightedFairStrategy",
    "PreemptionStrategy",
    "NegotiationManager",
    "PriorityArbiter",
    "ConflictPolicy",
    "PolicyBasedArbiter",
    "get_priority_arbiter",
    "detect_conflicts",
    "resolve_conflict",
    "resolve_all_conflicts",
    # === Priority Analytics ===
    "ItemRecord",
    "DataCollector",
    "SLAAnalyzer",
    "PriorityAnalyzer",
    "ReportGenerator",
    "DashboardMetrics",
    "EffectivenessCalculator",
    "get_data_collector",
    "get_report_generator",
    "record_item_created",
    "record_item_completed",
    "generate_analytics_report",
]
