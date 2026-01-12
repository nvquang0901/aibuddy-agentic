"""
Common Pydantic models for AI Buddy subject agents.

These models provide a consistent API interface across all agents,
reducing code duplication and ensuring API compatibility.

Validation uses "loose mode" - logs warnings and applies defaults
rather than rejecting invalid input outright.
"""

import json
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
import structlog

logger = structlog.get_logger(__name__)

# Constants for validation
MAX_QUERY_LENGTH = 10000
MAX_SESSION_ID_LENGTH = 128
MAX_METADATA_SIZE = 50000  # 50KB
SESSION_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')


class BaseQueryRequest(BaseModel):
    """Base request model for query endpoint with loose validation.

    All subject agents should extend this model with subject-specific fields.

    Validation behavior (loose mode):
    - Invalid values trigger warnings and use defaults
    - Only critical issues (empty query) raise errors
    - Metadata size is limited to prevent abuse

    Example:
        class SDQueryRequest(BaseQueryRequest):
            age_group: Optional[str] = Field(default=None)
            topic_category: Optional[str] = Field(default=None)
    """

    query: str = Field(..., description="User query")
    messages: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Conversation history"
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for conversation continuity"
    )
    user_id: Optional[str] = Field(
        default=None,
        description="User ID for personalization"
    )
    kb_id: Optional[int] = Field(
        default=None,
        description="Knowledge base ID to search"
    )
    grade: Optional[int] = Field(
        default=12,
        description="Student grade level (1-12)"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata from orchestrator"
    )
    hints_given: Optional[int] = Field(
        default=0,
        description="Number of hints already given in this session"
    )
    max_hints: Optional[int] = Field(
        default=None,
        description="Maximum hints allowed (overrides default)"
    )

    @field_validator('query')
    @classmethod
    def validate_query(cls, v: str) -> str:
        """Validate and normalize query string.

        - Strips whitespace
        - Warns if too long (truncates)
        - Empty query is critical error
        """
        if v is None:
            raise ValueError("Query is required")

        # Strip whitespace
        v = v.strip()

        if not v:
            raise ValueError("Query cannot be empty")

        # Warn and truncate if too long
        if len(v) > MAX_QUERY_LENGTH:
            logger.warning(
                "query_too_long",
                original_length=len(v),
                max_length=MAX_QUERY_LENGTH,
            )
            v = v[:MAX_QUERY_LENGTH]

        return v

    @field_validator('session_id')
    @classmethod
    def validate_session_id(cls, v: Optional[str]) -> Optional[str]:
        """Validate session ID format (loose mode).

        - Allows alphanumeric, underscore, hyphen
        - Warns and returns None if invalid format
        """
        if v is None:
            return v

        v = v.strip()

        if not v:
            return None

        # Length check
        if len(v) > MAX_SESSION_ID_LENGTH:
            logger.warning(
                "session_id_too_long",
                length=len(v),
                max_length=MAX_SESSION_ID_LENGTH,
            )
            v = v[:MAX_SESSION_ID_LENGTH]

        # Format check (loose - just warn)
        if not SESSION_ID_PATTERN.match(v):
            logger.warning(
                "session_id_invalid_format",
                session_id=v[:50],  # Truncate for logging
            )
            # Still return it - just warn

        return v

    @field_validator('grade')
    @classmethod
    def validate_grade(cls, v: Optional[int]) -> Optional[int]:
        """Validate grade is within 1-12 range (loose mode).

        - Warns and defaults to 12 if out of range
        """
        if v is None:
            return 12

        if not isinstance(v, int):
            try:
                v = int(v)
            except (ValueError, TypeError):
                logger.warning(
                    "grade_invalid_type",
                    value=str(v)[:50],
                )
                return 12

        if v < 1 or v > 12:
            logger.warning(
                "grade_out_of_range",
                value=v,
                valid_range="1-12",
            )
            return 12

        return v

    @field_validator('hints_given')
    @classmethod
    def validate_hints_given(cls, v: Optional[int]) -> int:
        """Validate hints_given is non-negative (loose mode)."""
        if v is None:
            return 0

        if not isinstance(v, int):
            try:
                v = int(v)
            except (ValueError, TypeError):
                logger.warning("hints_given_invalid_type", value=str(v)[:50])
                return 0

        if v < 0:
            logger.warning("hints_given_negative", value=v)
            return 0

        return v

    @model_validator(mode='after')
    def validate_metadata_size(self) -> 'BaseQueryRequest':
        """Validate metadata size to prevent abuse.

        - Warns and clears metadata if too large
        """
        if self.metadata:
            try:
                metadata_str = json.dumps(self.metadata)
                if len(metadata_str) > MAX_METADATA_SIZE:
                    logger.warning(
                        "metadata_too_large",
                        size=len(metadata_str),
                        max_size=MAX_METADATA_SIZE,
                    )
                    # Keep essential fields only
                    essential_keys = ['class_num', 'grade', 'session_id', 'user_id']
                    self.metadata = {
                        k: v for k, v in self.metadata.items()
                        if k in essential_keys
                    }
            except (TypeError, ValueError) as e:
                logger.warning(
                    "metadata_serialization_error",
                    error=str(e),
                )
                self.metadata = {}

        return self


class BaseQueryResponse(BaseModel):
    """Base response model for query endpoint.

    All subject agents should extend this model with subject-specific fields.

    Example:
        class SDQueryResponse(BaseQueryResponse):
            topic_category: Optional[str] = Field(default=None)
            sensitivity_level: Optional[str] = Field(default=None)
    """

    response: str = Field(..., description="Agent response text")
    subject: str = Field(..., description="Subject code (sd, ttnt, vhnt, htlt, block)")
    intent: Optional[str] = Field(
        default=None,
        description="Detected user intent"
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Intent detection confidence score"
    )
    hints_given: Optional[int] = Field(
        default=None,
        description="Updated hints count after this response"
    )
    iterations: Optional[int] = Field(
        default=None,
        description="Number of ReAct iterations used"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional response metadata (tokens, latency, etc.)"
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint.

    Used by orchestrator and load balancers to check agent health.
    """

    status: str = Field(
        default="healthy",
        description="Health status (healthy, degraded, unhealthy)"
    )
    service: str = Field(..., description="Service name (e.g., agent-sd)")
    version: str = Field(default="0.1.0", description="Service version")


class MetadataResponse(BaseModel):
    """Response model for metadata endpoint.

    Used by Orchestrator for agent discovery and routing decisions.
    """

    name: str = Field(..., description="Agent display name")
    version: str = Field(default="0.1.0", description="Agent version")
    description: str = Field(..., description="Agent description for routing")
    capabilities: List[str] = Field(
        default_factory=list,
        description="List of agent capabilities for routing"
    )
    tools: List[str] = Field(
        default_factory=list,
        description="Available MCP tools"
    )


class InfoResponse(BaseModel):
    """Response model for info endpoint.

    Provides detailed information about the agent's features.
    """

    service: str = Field(..., description="Service name")
    subject: str = Field(..., description="Subject code")
    subject_name: str = Field(..., description="Human-readable subject name")
    version: str = Field(default="0.1.0", description="Service version")
    features: List[str] = Field(
        default_factory=list,
        description="List of supported features"
    )


class ErrorResponse(BaseModel):
    """Standard error response model."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(
        default=None,
        description="Detailed error information"
    )
    code: Optional[str] = Field(
        default=None,
        description="Error code for client handling"
    )
