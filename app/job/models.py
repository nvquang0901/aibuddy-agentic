"""
Job Models
Data models for job queue
"""
from enum import Enum
from typing import Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field
import uuid


class JobStatus(str, Enum):
    """Job status values"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    """Job type values"""
    CHAT = "chat"
    TTS = "tts"
    STT = "stt"
    QUIZ = "quiz"
    SEARCH = "search"
    STREAM = "stream"


class JobPriority(int, Enum):
    """Job priority levels (lower = higher priority)"""
    HIGH = 1
    NORMAL = 5
    LOW = 10


class Job(BaseModel):
    """
    Job model representing a queued task.

    Attributes:
        id: Unique job identifier
        type: Job type (chat, tts, stt, quiz)
        payload: Job data/parameters
        status: Current job status
        priority: Job priority (lower = higher)
        created_at: Job creation timestamp
        started_at: Job processing start timestamp
        completed_at: Job completion timestamp
        retry_count: Number of retry attempts
        error: Error message if failed
        result: Job result if completed
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: str = Field(..., description="Job type")
    payload: Dict[str, Any] = Field(default_factory=dict, description="Job payload")
    status: str = Field(default=JobStatus.PENDING.value, description="Job status")
    priority: int = Field(default=JobPriority.NORMAL.value, description="Job priority")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)
    retry_count: int = Field(default=0)
    error: Optional[str] = Field(default=None)
    result: Optional[Dict[str, Any]] = Field(default=None)
    user_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for Redis storage"""
        data = self.model_dump()
        # Convert datetime to ISO format
        if data["created_at"]:
            data["created_at"] = data["created_at"].isoformat()
        if data["started_at"]:
            data["started_at"] = data["started_at"].isoformat()
        if data["completed_at"]:
            data["completed_at"] = data["completed_at"].isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Job":
        """Create Job from dictionary"""
        # Convert ISO strings back to datetime
        if data.get("created_at") and isinstance(data["created_at"], str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        if data.get("started_at") and isinstance(data["started_at"], str):
            data["started_at"] = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at") and isinstance(data["completed_at"], str):
            data["completed_at"] = datetime.fromisoformat(data["completed_at"])
        return cls(**data)

    def is_retriable(self, max_retries: int = 3) -> bool:
        """Check if job can be retried"""
        return self.retry_count < max_retries and self.status != JobStatus.CANCELLED.value


class JobResult(BaseModel):
    """
    Job result model.

    Attributes:
        job_id: Job identifier
        status: Final job status
        result: Job output data
        error: Error message if failed
        execution_time_ms: Execution time in milliseconds
    """

    job_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    execution_time_ms: Optional[float] = None


class JobStats(BaseModel):
    """
    Job queue statistics.

    Attributes:
        pending: Number of pending jobs
        running: Number of running jobs
        completed: Number of completed jobs
        failed: Number of failed jobs
        dead_letter: Number of jobs in dead letter queue
    """

    pending: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    dead_letter: int = 0
