"""Comprehensive error types and categorization for resilience patterns."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Type
from pydantic import BaseModel, Field


class ErrorSeverity(str, Enum):
    """Error severity levels."""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ErrorCategory(str, Enum):
    """Error categories for classification."""

    # Transient errors - can be retried
    TRANSIENT = "transient"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    OVERLOADED = "overloaded"
    CONNECTION = "connection"

    # Permanent errors - should not retry
    VALIDATION = "validation"
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"

    # System errors
    INTERNAL = "internal"
    CONFIGURATION = "configuration"
    DEPENDENCY = "dependency"
    RESOURCE_EXHAUSTED = "resource_exhausted"

    # Business errors
    BUSINESS_RULE = "business_rule"
    DATA_INTEGRITY = "data_integrity"

    # Unknown
    UNKNOWN = "unknown"


class RecoveryAction(str, Enum):
    """Suggested recovery actions."""

    RETRY = "retry"
    RETRY_WITH_BACKOFF = "retry_with_backoff"
    CIRCUIT_BREAK = "circuit_break"
    FALLBACK = "fallback"
    ESCALATE = "escalate"
    LOG_AND_CONTINUE = "log_and_continue"
    FAIL_FAST = "fail_fast"
    QUEUE_FOR_RETRY = "queue_for_retry"
    MANUAL_INTERVENTION = "manual_intervention"


class ErrorContext(BaseModel):
    """Context information for an error."""

    service: Optional[str] = Field(default=None, description="Service name")
    operation: Optional[str] = Field(default=None, description="Operation being performed")
    resource: Optional[str] = Field(default=None, description="Resource involved")
    request_id: Optional[str] = Field(default=None, description="Request/correlation ID")
    user_id: Optional[str] = Field(default=None, description="User ID if applicable")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    stack_trace: Optional[str] = Field(default=None)


class ErrorRecord(BaseModel):
    """Record of an error occurrence."""

    error_id: str = Field(..., description="Unique error identifier")
    error_type: str = Field(..., description="Error class name")
    message: str = Field(..., description="Error message")
    category: ErrorCategory = Field(default=ErrorCategory.UNKNOWN)
    severity: ErrorSeverity = Field(default=ErrorSeverity.ERROR)
    retryable: bool = Field(default=False)
    suggested_action: RecoveryAction = Field(default=RecoveryAction.FAIL_FAST)
    context: ErrorContext = Field(default_factory=ErrorContext)
    original_error: Optional[str] = Field(default=None)
    retry_count: int = Field(default=0)
    first_occurrence: datetime = Field(default_factory=datetime.utcnow)
    last_occurrence: datetime = Field(default_factory=datetime.utcnow)
    occurrence_count: int = Field(default=1)


class ResilienceError(Exception):
    """Base exception for resilience errors."""

    category: ErrorCategory = ErrorCategory.UNKNOWN
    severity: ErrorSeverity = ErrorSeverity.ERROR
    retryable: bool = False
    suggested_action: RecoveryAction = RecoveryAction.FAIL_FAST

    def __init__(
        self,
        message: str,
        cause: Optional[Exception] = None,
        context: Optional[ErrorContext] = None,
        **kwargs,
    ):
        super().__init__(message)
        self.message = message
        self.cause = cause
        self.context = context or ErrorContext()
        self.metadata = kwargs

    def to_record(self, error_id: str) -> ErrorRecord:
        """Convert to error record."""
        import traceback

        return ErrorRecord(
            error_id=error_id,
            error_type=self.__class__.__name__,
            message=self.message,
            category=self.category,
            severity=self.severity,
            retryable=self.retryable,
            suggested_action=self.suggested_action,
            context=self.context,
            original_error=str(self.cause) if self.cause else None,
        )


# Transient Errors (Retryable)


class TransientError(ResilienceError):
    """Temporary error that may succeed on retry."""

    category = ErrorCategory.TRANSIENT
    retryable = True
    suggested_action = RecoveryAction.RETRY_WITH_BACKOFF


class TimeoutError(TransientError):
    """Operation timed out."""

    category = ErrorCategory.TIMEOUT
    severity = ErrorSeverity.WARNING


class RateLimitedError(TransientError):
    """Rate limit exceeded."""

    category = ErrorCategory.RATE_LIMITED

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class ServiceOverloadedError(TransientError):
    """Service is overloaded."""

    category = ErrorCategory.OVERLOADED
    suggested_action = RecoveryAction.CIRCUIT_BREAK


class ConnectionError(TransientError):
    """Connection failed."""

    category = ErrorCategory.CONNECTION


# Permanent Errors (Non-Retryable)


class PermanentError(ResilienceError):
    """Permanent error that should not be retried."""

    retryable = False
    suggested_action = RecoveryAction.FAIL_FAST


class ValidationError(PermanentError):
    """Input validation failed."""

    category = ErrorCategory.VALIDATION
    severity = ErrorSeverity.WARNING

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.field = field
        self.value = value


class AuthenticationError(PermanentError):
    """Authentication failed."""

    category = ErrorCategory.AUTHENTICATION
    severity = ErrorSeverity.WARNING
    suggested_action = RecoveryAction.FAIL_FAST


class AuthorizationError(PermanentError):
    """Authorization denied."""

    category = ErrorCategory.AUTHORIZATION
    severity = ErrorSeverity.WARNING


class NotFoundError(PermanentError):
    """Resource not found."""

    category = ErrorCategory.NOT_FOUND
    severity = ErrorSeverity.WARNING

    def __init__(
        self,
        message: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.resource_type = resource_type
        self.resource_id = resource_id


class ConflictError(PermanentError):
    """Resource conflict."""

    category = ErrorCategory.CONFLICT


# System Errors


class SystemError(ResilienceError):
    """Internal system error."""

    category = ErrorCategory.INTERNAL
    severity = ErrorSeverity.ERROR
    suggested_action = RecoveryAction.ESCALATE


class ConfigurationError(SystemError):
    """Configuration error."""

    category = ErrorCategory.CONFIGURATION
    suggested_action = RecoveryAction.MANUAL_INTERVENTION


class DependencyError(SystemError):
    """Dependency failure."""

    category = ErrorCategory.DEPENDENCY
    retryable = True
    suggested_action = RecoveryAction.CIRCUIT_BREAK

    def __init__(
        self,
        message: str,
        dependency_name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.dependency_name = dependency_name


class ResourceExhaustedError(SystemError):
    """Resource exhausted (memory, connections, etc.)."""

    category = ErrorCategory.RESOURCE_EXHAUSTED
    severity = ErrorSeverity.CRITICAL
    suggested_action = RecoveryAction.CIRCUIT_BREAK


# Circuit Breaker Errors


class CircuitBreakerError(ResilienceError):
    """Circuit breaker is open."""

    category = ErrorCategory.DEPENDENCY
    severity = ErrorSeverity.WARNING
    retryable = False
    suggested_action = RecoveryAction.FALLBACK

    def __init__(
        self,
        message: str = "Circuit breaker is open",
        circuit_name: Optional[str] = None,
        reset_time: Optional[datetime] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.circuit_name = circuit_name
        self.reset_time = reset_time


# Bulkhead Errors


class BulkheadError(ResilienceError):
    """Bulkhead limit reached."""

    category = ErrorCategory.RESOURCE_EXHAUSTED
    severity = ErrorSeverity.WARNING
    retryable = True
    suggested_action = RecoveryAction.QUEUE_FOR_RETRY

    def __init__(
        self,
        message: str = "Bulkhead limit reached",
        bulkhead_name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.bulkhead_name = bulkhead_name


# Error Classification


class ErrorClassifier:
    """Classify exceptions into error categories."""

    # Patterns for classification
    TRANSIENT_PATTERNS = [
        "timeout",
        "timed out",
        "connection reset",
        "connection refused",
        "temporarily unavailable",
        "try again",
        "retry",
    ]

    RATE_LIMIT_PATTERNS = [
        "rate limit",
        "too many requests",
        "throttl",
        "quota exceeded",
        "429",
    ]

    OVERLOAD_PATTERNS = [
        "overload",
        "503",
        "service unavailable",
        "capacity",
        "busy",
    ]

    AUTH_PATTERNS = [
        "401",
        "unauthorized",
        "authentication",
        "invalid token",
        "expired token",
    ]

    AUTHZ_PATTERNS = [
        "403",
        "forbidden",
        "permission denied",
        "access denied",
    ]

    NOT_FOUND_PATTERNS = [
        "404",
        "not found",
        "does not exist",
        "no such",
    ]

    @classmethod
    def classify(cls, error: Exception) -> ErrorCategory:
        """Classify an exception.

        Args:
            error: Exception to classify

        Returns:
            ErrorCategory
        """
        if isinstance(error, ResilienceError):
            return error.category

        error_str = str(error).lower()
        error_type = type(error).__name__.lower()

        # Check patterns
        for pattern in cls.RATE_LIMIT_PATTERNS:
            if pattern in error_str or pattern in error_type:
                return ErrorCategory.RATE_LIMITED

        for pattern in cls.OVERLOAD_PATTERNS:
            if pattern in error_str:
                return ErrorCategory.OVERLOADED

        for pattern in cls.TRANSIENT_PATTERNS:
            if pattern in error_str:
                return ErrorCategory.TRANSIENT

        for pattern in cls.AUTH_PATTERNS:
            if pattern in error_str:
                return ErrorCategory.AUTHENTICATION

        for pattern in cls.AUTHZ_PATTERNS:
            if pattern in error_str:
                return ErrorCategory.AUTHORIZATION

        for pattern in cls.NOT_FOUND_PATTERNS:
            if pattern in error_str:
                return ErrorCategory.NOT_FOUND

        # Check exception type
        if "timeout" in error_type:
            return ErrorCategory.TIMEOUT
        if "connection" in error_type:
            return ErrorCategory.CONNECTION
        if "validation" in error_type:
            return ErrorCategory.VALIDATION

        return ErrorCategory.UNKNOWN

    @classmethod
    def is_retryable(cls, error: Exception) -> bool:
        """Check if an error is retryable.

        Args:
            error: Exception to check

        Returns:
            True if retryable
        """
        if isinstance(error, ResilienceError):
            return error.retryable

        category = cls.classify(error)
        return category in {
            ErrorCategory.TRANSIENT,
            ErrorCategory.TIMEOUT,
            ErrorCategory.RATE_LIMITED,
            ErrorCategory.OVERLOADED,
            ErrorCategory.CONNECTION,
        }

    @classmethod
    def get_suggested_action(cls, error: Exception) -> RecoveryAction:
        """Get suggested recovery action.

        Args:
            error: Exception

        Returns:
            RecoveryAction
        """
        if isinstance(error, ResilienceError):
            return error.suggested_action

        category = cls.classify(error)

        action_map = {
            ErrorCategory.TRANSIENT: RecoveryAction.RETRY_WITH_BACKOFF,
            ErrorCategory.TIMEOUT: RecoveryAction.RETRY_WITH_BACKOFF,
            ErrorCategory.RATE_LIMITED: RecoveryAction.RETRY_WITH_BACKOFF,
            ErrorCategory.OVERLOADED: RecoveryAction.CIRCUIT_BREAK,
            ErrorCategory.CONNECTION: RecoveryAction.RETRY_WITH_BACKOFF,
            ErrorCategory.VALIDATION: RecoveryAction.FAIL_FAST,
            ErrorCategory.AUTHENTICATION: RecoveryAction.FAIL_FAST,
            ErrorCategory.AUTHORIZATION: RecoveryAction.FAIL_FAST,
            ErrorCategory.NOT_FOUND: RecoveryAction.FAIL_FAST,
            ErrorCategory.INTERNAL: RecoveryAction.ESCALATE,
            ErrorCategory.CONFIGURATION: RecoveryAction.MANUAL_INTERVENTION,
            ErrorCategory.DEPENDENCY: RecoveryAction.CIRCUIT_BREAK,
            ErrorCategory.RESOURCE_EXHAUSTED: RecoveryAction.CIRCUIT_BREAK,
        }

        return action_map.get(category, RecoveryAction.FAIL_FAST)

    @classmethod
    def wrap(
        cls,
        error: Exception,
        context: Optional[ErrorContext] = None,
    ) -> ResilienceError:
        """Wrap a standard exception in a ResilienceError.

        Args:
            error: Exception to wrap
            context: Error context

        Returns:
            Appropriate ResilienceError subclass
        """
        if isinstance(error, ResilienceError):
            if context:
                error.context = context
            return error

        category = cls.classify(error)

        error_class_map: Dict[ErrorCategory, Type[ResilienceError]] = {
            ErrorCategory.TRANSIENT: TransientError,
            ErrorCategory.TIMEOUT: TimeoutError,
            ErrorCategory.RATE_LIMITED: RateLimitedError,
            ErrorCategory.OVERLOADED: ServiceOverloadedError,
            ErrorCategory.CONNECTION: ConnectionError,
            ErrorCategory.VALIDATION: ValidationError,
            ErrorCategory.AUTHENTICATION: AuthenticationError,
            ErrorCategory.AUTHORIZATION: AuthorizationError,
            ErrorCategory.NOT_FOUND: NotFoundError,
            ErrorCategory.INTERNAL: SystemError,
            ErrorCategory.CONFIGURATION: ConfigurationError,
            ErrorCategory.DEPENDENCY: DependencyError,
            ErrorCategory.RESOURCE_EXHAUSTED: ResourceExhaustedError,
        }

        error_class = error_class_map.get(category, ResilienceError)
        return error_class(str(error), cause=error, context=context)
