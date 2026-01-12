"""Data models for Learning and Adaptation Service."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================

class FeedbackType(str, Enum):
    """Types of feedback."""
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    RATING = "rating"
    CORRECTION = "correction"
    PREFERENCE = "preference"
    IMPLICIT = "implicit"  # Inferred from behavior


class FeedbackSource(str, Enum):
    """Source of feedback."""
    USER = "user"
    SYSTEM = "system"
    AUTOMATED = "automated"


class PatternType(str, Enum):
    """Types of learned patterns."""
    RESPONSE_STYLE = "response_style"
    TOPIC_PREFERENCE = "topic_preference"
    INTERACTION_PATTERN = "interaction_pattern"
    ERROR_PATTERN = "error_pattern"
    SUCCESS_PATTERN = "success_pattern"


class AdaptationType(str, Enum):
    """Types of adaptations."""
    PROMPT_MODIFICATION = "prompt_modification"
    RESPONSE_STYLE = "response_style"
    CONTEXT_ENRICHMENT = "context_enrichment"
    TOOL_PREFERENCE = "tool_preference"
    TONE_ADJUSTMENT = "tone_adjustment"


# =============================================================================
# Feedback Models
# =============================================================================

class Feedback(BaseModel):
    """User feedback on an interaction."""

    id: Optional[str] = None
    session_id: str = Field(..., description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    message_id: str = Field(..., description="Message being rated")

    feedback_type: FeedbackType = Field(..., description="Type of feedback")
    source: FeedbackSource = Field(default=FeedbackSource.USER)

    # Feedback values
    rating: Optional[float] = Field(None, ge=0, le=5, description="Rating 0-5")
    is_positive: Optional[bool] = Field(None, description="Positive/negative signal")
    correction: Optional[str] = Field(None, description="User's correction text")
    preferred_response: Optional[str] = Field(None, description="What user preferred")

    # Context
    original_query: Optional[str] = Field(None, description="Original user query")
    original_response: Optional[str] = Field(None, description="Original AI response")
    agent_id: Optional[str] = Field(None, description="Agent that generated response")

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)

    created_at: datetime = Field(default_factory=datetime.utcnow)


class FeedbackStats(BaseModel):
    """Aggregated feedback statistics."""

    total_feedback: int = 0
    positive_count: int = 0
    negative_count: int = 0
    average_rating: Optional[float] = None
    correction_count: int = 0

    # By agent
    agent_stats: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # By topic/category
    topic_stats: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # Time-based
    daily_trend: List[Dict[str, Any]] = Field(default_factory=list)

    updated_at: datetime = Field(default_factory=datetime.utcnow)


# =============================================================================
# Learning Pattern Models
# =============================================================================

class LearningPattern(BaseModel):
    """A learned pattern from feedback and interactions."""

    id: Optional[str] = None
    pattern_type: PatternType = Field(..., description="Type of pattern")

    # Pattern identification
    name: str = Field(..., description="Pattern name/identifier")
    description: str = Field(..., description="Human-readable description")

    # Pattern data
    pattern_data: Dict[str, Any] = Field(default_factory=dict)

    # Conditions when this pattern applies
    conditions: Dict[str, Any] = Field(
        default_factory=dict,
        description="Conditions for pattern activation"
    )

    # Statistical info
    confidence: float = Field(default=0.0, ge=0, le=1, description="Confidence score")
    sample_count: int = Field(default=0, description="Number of samples")
    success_rate: float = Field(default=0.0, ge=0, le=1)

    # Scope
    user_id: Optional[str] = Field(None, description="User-specific or None for global")
    agent_id: Optional[str] = Field(None, description="Agent-specific or None for all")

    # Metadata
    is_active: bool = Field(default=True)
    version: int = Field(default=1)

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class PatternMatch(BaseModel):
    """Result of pattern matching."""

    pattern: LearningPattern
    match_score: float = Field(..., ge=0, le=1)
    matched_conditions: List[str] = Field(default_factory=list)


# =============================================================================
# Adaptation Models
# =============================================================================

class Adaptation(BaseModel):
    """An adaptation to apply to prompts/responses."""

    id: Optional[str] = None
    adaptation_type: AdaptationType = Field(..., description="Type of adaptation")

    # Adaptation content
    name: str = Field(..., description="Adaptation name")
    description: str = Field(..., description="What this adaptation does")

    # The actual adaptation
    prompt_prefix: Optional[str] = Field(None, description="Text to prepend to prompt")
    prompt_suffix: Optional[str] = Field(None, description="Text to append to prompt")
    system_instruction: Optional[str] = Field(None, description="System instruction to add")
    context_additions: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional context to inject"
    )

    # When to apply
    trigger_conditions: Dict[str, Any] = Field(
        default_factory=dict,
        description="Conditions that trigger this adaptation"
    )

    # Source pattern
    source_pattern_id: Optional[str] = Field(None, description="Pattern that generated this")

    # Priority and control
    priority: int = Field(default=0, description="Higher = applied first")
    is_active: bool = Field(default=True)

    # Scope
    user_id: Optional[str] = None
    agent_id: Optional[str] = None

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class AdaptationResult(BaseModel):
    """Result of applying adaptations."""

    original_prompt: str
    adapted_prompt: str
    applied_adaptations: List[str] = Field(default_factory=list)
    context_enrichments: Dict[str, Any] = Field(default_factory=dict)
    system_instructions: List[str] = Field(default_factory=list)


# =============================================================================
# Event Models (for Kafka)
# =============================================================================

class InteractionEvent(BaseModel):
    """Event representing an interaction for learning."""

    event_id: str
    event_type: str = "interaction"
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    session_id: str
    user_id: Optional[str] = None
    conversation_id: str

    # Interaction data
    query: str
    response: str
    agent_id: str

    # Outcome
    response_time_ms: Optional[int] = None
    tool_calls: List[str] = Field(default_factory=list)

    # Context
    context: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FeedbackEvent(BaseModel):
    """Event for feedback submission."""

    event_id: str
    event_type: str = "feedback"
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    feedback: Feedback


class AdaptationEvent(BaseModel):
    """Event when adaptation is applied or updated."""

    event_id: str
    event_type: str = "adaptation"
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    adaptation_id: str
    action: str  # "applied", "created", "updated", "deactivated"

    details: Dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# API Request/Response Models
# =============================================================================

class SubmitFeedbackRequest(BaseModel):
    """Request to submit feedback."""

    session_id: str
    conversation_id: str
    message_id: str

    feedback_type: FeedbackType
    rating: Optional[float] = None
    is_positive: Optional[bool] = None
    correction: Optional[str] = None

    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    original_query: Optional[str] = None
    original_response: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SubmitFeedbackResponse(BaseModel):
    """Response after submitting feedback."""

    feedback_id: str
    status: str = "received"
    message: str = "Feedback recorded successfully"


class GetAdaptationsRequest(BaseModel):
    """Request to get applicable adaptations."""

    prompt: str
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    session_id: Optional[str] = None
    context: Dict[str, Any] = Field(default_factory=dict)


class GetAdaptationsResponse(BaseModel):
    """Response with applicable adaptations."""

    result: AdaptationResult
    patterns_matched: int = 0
    adaptations_applied: int = 0


class LearningStatusResponse(BaseModel):
    """Status of the learning system."""

    total_feedback: int = 0
    total_patterns: int = 0
    total_adaptations: int = 0

    active_patterns: int = 0
    active_adaptations: int = 0

    last_learning_run: Optional[datetime] = None
    next_learning_run: Optional[datetime] = None

    feedback_stats: Optional[FeedbackStats] = None
