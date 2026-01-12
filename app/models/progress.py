"""
Progress Models
Data models for learning progress tracking
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field


class ActivityType(str, Enum):
    """Types of trackable activities"""
    QUESTION = "question"           # Asked a question
    QUIZ_START = "quiz_start"       # Started a quiz
    QUIZ_COMPLETE = "quiz_complete" # Completed a quiz
    HINT_USED = "hint_used"         # Used a hint
    TTS_USED = "tts_used"           # Used text-to-speech
    STT_USED = "stt_used"           # Used speech-to-text
    SESSION_START = "session_start" # Started a session
    SESSION_END = "session_end"     # Ended a session
    TOPIC_VIEWED = "topic_viewed"   # Viewed a topic


class QuizAttempt(BaseModel):
    """Individual quiz attempt record"""
    quiz_id: str = Field(..., description="Unique quiz identifier")
    topic: str = Field(..., description="Quiz topic")
    subject: str = Field(default="", description="Subject code")
    score: float = Field(..., ge=0, le=100, description="Score percentage")
    questions_total: int = Field(..., ge=1, description="Total questions")
    questions_correct: int = Field(..., ge=0, description="Correct answers")
    time_taken_seconds: int = Field(default=0, ge=0, description="Time taken")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SessionProgress(BaseModel):
    """Progress within a single session"""
    session_id: str = Field(..., description="Unique session identifier")
    user_id: str = Field(..., description="User identifier")
    started_at: datetime = Field(default_factory=datetime.utcnow)
    ended_at: Optional[datetime] = Field(default=None)
    subject: str = Field(default="", description="Primary subject")
    grade: str = Field(default="", description="Grade level")
    questions_count: int = Field(default=0, ge=0)
    quiz_attempts: List[QuizAttempt] = Field(default_factory=list)
    hints_used: int = Field(default=0, ge=0)
    topics: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_minutes(self) -> float:
        """Calculate session duration in minutes"""
        if self.ended_at:
            delta = self.ended_at - self.started_at
            return delta.total_seconds() / 60
        return 0

    @property
    def avg_quiz_score(self) -> float:
        """Calculate average quiz score for session"""
        if not self.quiz_attempts:
            return 0
        return sum(q.score for q in self.quiz_attempts) / len(self.quiz_attempts)


class LearningProgress(BaseModel):
    """Overall learning progress for a user"""
    user_id: str = Field(..., description="User identifier")
    subject: str = Field(default="", description="Subject (empty for overall)")
    total_sessions: int = Field(default=0, ge=0)
    total_questions: int = Field(default=0, ge=0)
    total_quizzes: int = Field(default=0, ge=0)
    avg_quiz_score: float = Field(default=0, ge=0, le=100)
    topics_covered: List[str] = Field(default_factory=list)
    total_time_minutes: float = Field(default=0, ge=0)
    total_hints_used: int = Field(default=0, ge=0)
    last_activity: Optional[datetime] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    # Detailed breakdown
    sessions: List[SessionProgress] = Field(default_factory=list)
    quiz_history: List[QuizAttempt] = Field(default_factory=list)

    # Computed stats
    @property
    def unique_topics_count(self) -> int:
        """Number of unique topics covered"""
        return len(set(self.topics_covered))

    @property
    def questions_per_session(self) -> float:
        """Average questions per session"""
        if self.total_sessions == 0:
            return 0
        return self.total_questions / self.total_sessions

    @property
    def avg_session_duration(self) -> float:
        """Average session duration in minutes"""
        if self.total_sessions == 0:
            return 0
        return self.total_time_minutes / self.total_sessions

    def to_report_dict(self) -> Dict[str, Any]:
        """Convert to report-friendly dictionary"""
        return {
            "user_id": self.user_id,
            "subject": self.subject or "Tổng hợp",
            "summary": {
                "total_sessions": self.total_sessions,
                "total_questions": self.total_questions,
                "total_quizzes": self.total_quizzes,
                "total_time_hours": round(self.total_time_minutes / 60, 1),
            },
            "performance": {
                "avg_quiz_score": round(self.avg_quiz_score, 1),
                "topics_covered": self.unique_topics_count,
                "questions_per_session": round(self.questions_per_session, 1),
            },
            "recent_activity": {
                "last_activity": self.last_activity.isoformat() if self.last_activity else None,
                "recent_topics": self.topics_covered[-5:] if self.topics_covered else [],
            }
        }


class TrackActivityRequest(BaseModel):
    """Request to track an activity"""
    user_id: str = Field(..., description="User identifier")
    session_id: str = Field(..., description="Session identifier")
    activity_type: ActivityType = Field(..., description="Type of activity")
    subject: str = Field(default="", description="Subject code")
    grade: str = Field(default="", description="Grade level")
    data: Dict[str, Any] = Field(default_factory=dict, description="Activity-specific data")


class ProgressReport(BaseModel):
    """Generated progress report"""
    user_id: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None

    overall: LearningProgress
    by_subject: Dict[str, LearningProgress] = Field(default_factory=dict)

    strengths: List[str] = Field(default_factory=list)
    areas_to_improve: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class SubjectStats(BaseModel):
    """Statistics for a specific subject"""
    subject: str
    display_name: str
    questions: int = 0
    quizzes: int = 0
    avg_score: float = 0
    time_minutes: float = 0
    topics: List[str] = Field(default_factory=list)


# Subject display names
SUBJECT_DISPLAY_NAMES = {
    "math": "Toán học",
    "physics": "Vật lý",
    "chemistry": "Hóa học",
    "biology": "Sinh học",
    "history": "Lịch sử",
    "geography": "Địa lý",
    "literature": "Ngữ văn",
    "english": "Tiếng Anh",
}


def get_subject_display_name(subject: str) -> str:
    """Get display name for subject code"""
    return SUBJECT_DISPLAY_NAMES.get(subject, subject.title())
