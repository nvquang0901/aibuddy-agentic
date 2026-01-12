"""Data models for Guardrails system."""

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class GuardrailAction(str, Enum):
    """Action to take when guardrail is triggered."""

    ALLOW = "allow"  # Allow content through
    BLOCK = "block"  # Block content entirely
    WARN = "warn"  # Allow but log warning
    REDACT = "redact"  # Redact sensitive parts
    MODIFY = "modify"  # Modify content
    REVIEW = "review"  # Queue for human review


class Severity(str, Enum):
    """Severity levels for violations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PIIType(str, Enum):
    """Types of PII (Personally Identifiable Information)."""

    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"  # Social Security Number
    CREDIT_CARD = "credit_card"
    BANK_ACCOUNT = "bank_account"
    IP_ADDRESS = "ip_address"
    ADDRESS = "address"
    NAME = "name"
    DATE_OF_BIRTH = "date_of_birth"
    PASSPORT = "passport"
    DRIVER_LICENSE = "driver_license"
    NATIONAL_ID = "national_id"
    MEDICAL_RECORD = "medical_record"
    BIOMETRIC = "biometric"
    PASSWORD = "password"
    API_KEY = "api_key"
    CUSTOM = "custom"


class ToxicityCategory(str, Enum):
    """Categories of toxic content."""

    HATE_SPEECH = "hate_speech"
    HARASSMENT = "harassment"
    VIOLENCE = "violence"
    SEXUAL_CONTENT = "sexual_content"
    SELF_HARM = "self_harm"
    ILLEGAL_ACTIVITY = "illegal_activity"
    PROFANITY = "profanity"
    DISCRIMINATION = "discrimination"
    MISINFORMATION = "misinformation"
    SPAM = "spam"
    MALWARE = "malware"
    PHISHING = "phishing"


class ContentCategory(str, Enum):
    """Content moderation categories."""

    SAFE = "safe"
    SENSITIVE = "sensitive"
    ADULT = "adult"
    VIOLENT = "violent"
    HATEFUL = "hateful"
    DECEPTIVE = "deceptive"
    ILLEGAL = "illegal"
    MEDICAL = "medical"
    FINANCIAL = "financial"
    POLITICAL = "political"


class PIIMatch(BaseModel):
    """A detected PII match."""

    pii_type: PIIType
    value: str = Field(..., description="The matched PII value")
    masked_value: str = Field(..., description="Masked/redacted value")
    start: int = Field(..., description="Start position in text")
    end: int = Field(..., description="End position in text")
    confidence: float = Field(..., ge=0, le=1)
    context: Optional[str] = Field(default=None, description="Surrounding context")


class PIIDetectionResult(BaseModel):
    """Result of PII detection."""

    has_pii: bool = False
    matches: List[PIIMatch] = Field(default_factory=list)
    redacted_text: Optional[str] = None
    pii_types_found: List[PIIType] = Field(default_factory=list)
    total_matches: int = 0
    detection_time_ms: float = 0.0


class ToxicityScore(BaseModel):
    """Toxicity score for a category."""

    category: ToxicityCategory
    score: float = Field(..., ge=0, le=1)
    flagged: bool = False
    threshold: float = Field(default=0.5)


class ToxicityResult(BaseModel):
    """Result of toxicity analysis."""

    is_toxic: bool = False
    overall_score: float = Field(default=0.0, ge=0, le=1)
    scores: List[ToxicityScore] = Field(default_factory=list)
    flagged_categories: List[ToxicityCategory] = Field(default_factory=list)
    severity: Severity = Severity.LOW
    explanation: Optional[str] = None
    analysis_time_ms: float = 0.0


class ModerationResult(BaseModel):
    """Result of content moderation."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Overall verdict
    approved: bool = True
    action: GuardrailAction = GuardrailAction.ALLOW

    # Category scores
    categories: Dict[ContentCategory, float] = Field(default_factory=dict)
    flagged_categories: List[ContentCategory] = Field(default_factory=list)

    # Combined results
    pii_result: Optional[PIIDetectionResult] = None
    toxicity_result: Optional[ToxicityResult] = None

    # Metadata
    severity: Severity = Severity.LOW
    reasons: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    modified_content: Optional[str] = None

    # Timing
    moderation_time_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SchemaValidationError(BaseModel):
    """A schema validation error."""

    path: str = Field(..., description="JSON path to error")
    message: str
    value: Any = None
    expected: Optional[str] = None
    error_type: str = "validation_error"


class SchemaValidationResult(BaseModel):
    """Result of schema validation."""

    valid: bool = True
    errors: List[SchemaValidationError] = Field(default_factory=list)
    warnings: List[SchemaValidationError] = Field(default_factory=list)
    coerced_value: Optional[Any] = None
    validation_time_ms: float = 0.0


class RateLimitWindow(BaseModel):
    """Rate limit window configuration."""

    window_seconds: float = Field(default=60.0, gt=0)
    max_tokens: int = Field(default=100000, gt=0)
    max_requests: int = Field(default=100, gt=0)


class RateLimitStatus(BaseModel):
    """Current rate limit status."""

    allowed: bool = True
    tokens_used: int = 0
    tokens_remaining: int = 0
    requests_used: int = 0
    requests_remaining: int = 0
    reset_at: datetime = Field(default_factory=datetime.utcnow)
    wait_seconds: float = 0.0
    window: RateLimitWindow = Field(default_factory=RateLimitWindow)


class GuardrailViolation(BaseModel):
    """A guardrail violation."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    guardrail_name: str
    violation_type: str
    severity: Severity
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)
    action_taken: GuardrailAction
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class GuardrailResult(BaseModel):
    """Combined result from all guardrails."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Overall status
    passed: bool = True
    action: GuardrailAction = GuardrailAction.ALLOW

    # Individual results
    pii: Optional[PIIDetectionResult] = None
    toxicity: Optional[ToxicityResult] = None
    moderation: Optional[ModerationResult] = None
    schema_validation: Optional[SchemaValidationResult] = None
    rate_limit: Optional[RateLimitStatus] = None

    # Violations
    violations: List[GuardrailViolation] = Field(default_factory=list)

    # Output
    original_content: str = ""
    modified_content: Optional[str] = None

    # Metadata
    guardrails_applied: List[str] = Field(default_factory=list)
    processing_time_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @property
    def has_violations(self) -> bool:
        """Check if any violations occurred."""
        return len(self.violations) > 0

    @property
    def highest_severity(self) -> Severity:
        """Get highest severity from violations."""
        if not self.violations:
            return Severity.LOW
        severity_order = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
        max_idx = max(severity_order.index(v.severity) for v in self.violations)
        return severity_order[max_idx]


class GuardrailConfig(BaseModel):
    """Configuration for guardrails."""

    # Enable/disable individual guardrails
    enable_pii_detection: bool = Field(default=True)
    enable_toxicity_filter: bool = Field(default=True)
    enable_content_moderation: bool = Field(default=True)
    enable_schema_validation: bool = Field(default=True)
    enable_rate_limiting: bool = Field(default=True)

    # PII settings
    pii_types_to_detect: List[PIIType] = Field(
        default_factory=lambda: list(PIIType)
    )
    pii_action: GuardrailAction = Field(default=GuardrailAction.REDACT)
    pii_confidence_threshold: float = Field(default=0.8, ge=0, le=1)

    # Toxicity settings
    toxicity_threshold: float = Field(default=0.7, ge=0, le=1)
    toxicity_categories: List[ToxicityCategory] = Field(
        default_factory=lambda: list(ToxicityCategory)
    )
    toxicity_action: GuardrailAction = Field(default=GuardrailAction.BLOCK)

    # Moderation settings
    moderation_provider: str = Field(default="local")  # local, openai, perspective
    moderation_action: GuardrailAction = Field(default=GuardrailAction.BLOCK)

    # Rate limiting settings
    rate_limit_window: RateLimitWindow = Field(default_factory=RateLimitWindow)
    rate_limit_action: GuardrailAction = Field(default=GuardrailAction.BLOCK)

    # General settings
    fail_open: bool = Field(default=False, description="Allow on guardrail errors")
    log_violations: bool = Field(default=True)
    collect_metrics: bool = Field(default=True)
