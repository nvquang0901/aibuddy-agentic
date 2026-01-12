"""
Analytics Models
Data models for analytics events and aggregations
"""
from datetime import datetime
from datetime import date as DateType
from typing import Optional, List, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field


class EventType(str, Enum):
    """Types of trackable analytics events"""
    CHAT = "chat"                   # Chat interaction
    CHAT_STREAM = "chat_stream"     # Streaming chat
    QUIZ = "quiz"                   # Quiz interaction
    TTS = "tts"                     # Text-to-speech usage
    STT = "stt"                     # Speech-to-text usage
    MULTIMODAL = "multimodal"       # Multimodal upload
    ERROR = "error"                 # Error occurred
    SESSION_START = "session_start" # Session started
    SESSION_END = "session_end"     # Session ended


class AnalyticsEvent(BaseModel):
    """Individual analytics event"""
    id: str = Field(default="", description="Event ID (auto-generated)")
    event_type: EventType = Field(..., description="Type of event")
    user_id: str = Field(default="", description="User identifier")
    session_id: str = Field(default="", description="Session identifier")
    subject: str = Field(default="", description="Subject code")
    grade: str = Field(default="", description="Grade level")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Performance metrics
    latency_ms: Optional[float] = Field(default=None, description="Request latency")
    token_count: Optional[int] = Field(default=None, description="Token count")
    error_message: Optional[str] = Field(default=None, description="Error message if failed")


class DailyStats(BaseModel):
    """Aggregated daily statistics"""
    date: DateType = Field(..., description="Date of statistics")
    total_events: int = Field(default=0)
    unique_users: int = Field(default=0)
    unique_sessions: int = Field(default=0)

    # Event counts by type
    chat_count: int = Field(default=0)
    quiz_count: int = Field(default=0)
    tts_count: int = Field(default=0)
    stt_count: int = Field(default=0)
    error_count: int = Field(default=0)

    # Performance metrics
    avg_latency_ms: float = Field(default=0)
    total_tokens: int = Field(default=0)

    # Subject breakdown
    subjects: Dict[str, int] = Field(default_factory=dict)


class WeeklyStats(BaseModel):
    """Aggregated weekly statistics"""
    week_start: DateType = Field(..., description="Start of week (Monday)")
    week_end: DateType = Field(..., description="End of week (Sunday)")
    daily_stats: List[DailyStats] = Field(default_factory=list)

    # Aggregated totals
    total_events: int = Field(default=0)
    unique_users: int = Field(default=0)
    unique_sessions: int = Field(default=0)

    # Event counts
    chat_count: int = Field(default=0)
    quiz_count: int = Field(default=0)
    tts_count: int = Field(default=0)
    stt_count: int = Field(default=0)

    # Trends
    user_growth: float = Field(default=0, description="User growth percentage")
    event_growth: float = Field(default=0, description="Event growth percentage")


class UsageMetrics(BaseModel):
    """Overall usage metrics"""
    period_start: datetime
    period_end: datetime

    # Totals
    total_events: int = Field(default=0)
    total_users: int = Field(default=0)
    total_sessions: int = Field(default=0)
    total_questions: int = Field(default=0)
    total_quizzes: int = Field(default=0)

    # Averages
    avg_events_per_user: float = Field(default=0)
    avg_sessions_per_user: float = Field(default=0)
    avg_questions_per_session: float = Field(default=0)

    # Performance
    avg_latency_ms: float = Field(default=0)
    error_rate: float = Field(default=0)
    uptime_percent: float = Field(default=100)


class SubjectBreakdown(BaseModel):
    """Usage breakdown by subject"""
    subject: str
    display_name: str
    event_count: int = Field(default=0)
    user_count: int = Field(default=0)
    quiz_count: int = Field(default=0)
    avg_quiz_score: float = Field(default=0)
    percentage: float = Field(default=0, description="Percentage of total")


class TopicStats(BaseModel):
    """Statistics for a topic"""
    topic: str
    subject: str
    query_count: int = Field(default=0)
    user_count: int = Field(default=0)
    last_queried: Optional[datetime] = None


class QuizPerformance(BaseModel):
    """Quiz performance statistics"""
    total_quizzes: int = Field(default=0)
    total_questions: int = Field(default=0)
    avg_score: float = Field(default=0)
    pass_rate: float = Field(default=0, description="Percentage scoring >= 60%")

    # Score distribution
    score_distribution: Dict[str, int] = Field(
        default_factory=lambda: {
            "0-20": 0,
            "21-40": 0,
            "41-60": 0,
            "61-80": 0,
            "81-100": 0,
        }
    )

    # By subject
    by_subject: Dict[str, float] = Field(default_factory=dict)


class OverviewCard(BaseModel):
    """Dashboard overview card data"""
    title: str
    value: str
    change: Optional[float] = None  # Percentage change
    change_label: Optional[str] = None
    trend: Optional[str] = None  # "up", "down", "stable"


class DashboardOverview(BaseModel):
    """Complete dashboard overview"""
    cards: List[OverviewCard] = Field(default_factory=list)
    daily_chart: List[Dict[str, Any]] = Field(default_factory=list)
    subject_chart: List[Dict[str, Any]] = Field(default_factory=list)
    recent_activity: List[Dict[str, Any]] = Field(default_factory=list)
