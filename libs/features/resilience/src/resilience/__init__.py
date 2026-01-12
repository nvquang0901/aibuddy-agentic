"""Resilience Package - Exception Handling & Recovery.

Comprehensive error handling with circuit breakers, retries, bulkheads,
fallbacks, health monitoring, and dead letter queues.

Example usage:
    from resilience import resilient, circuit_breaker, retry, bulkhead, fallback

    # Combined resilience decorator
    @resilient(
        circuit_breaker=True,
        retry=True,
        retry_max=3,
        fallback_value="default",
    )
    async def call_external_service():
        ...

    # Individual decorators
    @circuit_breaker(name="api", failure_threshold=5)
    @retry(max_retries=3, strategy=BackoffStrategy.EXPONENTIAL)
    @bulkhead(max_concurrent=10)
    async def another_service():
        ...

    # Fluent builder
    @build_resilience()
        .with_circuit_breaker(failure_threshold=5)
        .with_retry(max_retries=3)
        .with_fallback(value="default")
        .build()
    async def fluent_example():
        ...
"""

# Errors
from resilience.errors import (
    # Enums
    ErrorSeverity,
    ErrorCategory,
    RecoveryAction,
    # Models
    ErrorContext,
    ErrorRecord,
    # Base exceptions
    ResilienceError,
    # Transient errors
    TransientError,
    TimeoutError,
    RateLimitedError,
    ServiceOverloadedError,
    ConnectionError,
    # Permanent errors
    PermanentError,
    ValidationError,
    AuthenticationError,
    AuthorizationError,
    NotFoundError,
    ConflictError,
    # System errors
    SystemError,
    ConfigurationError,
    DependencyError,
    ResourceExhaustedError,
    # Pattern errors
    CircuitBreakerError,
    BulkheadError,
    # Classifier
    ErrorClassifier,
)

# Circuit Breaker
from resilience.circuit_breaker import (
    CircuitState,
    CircuitBreakerConfig,
    CircuitMetrics,
    CircuitBreaker,
    CircuitBreakerRegistry,
    get_circuit_breaker,
    circuit_breaker,
)

# Retry
from resilience.retry import (
    BackoffStrategy,
    RetryConfig,
    RetryMetrics,
    RetryContext,
    RetryHandler,
    BackoffCalculator,
    ConstantBackoff,
    LinearBackoff,
    ExponentialBackoff,
    FibonacciBackoff,
    DecorrelatedJitterBackoff,
    get_backoff_calculator,
    retry,
    retry_async,
)

# Bulkhead
from resilience.bulkhead import (
    BulkheadType,
    BulkheadConfig,
    BulkheadMetrics,
    Bulkhead,
    AdaptiveBulkhead,
    BulkheadRegistry,
    get_bulkhead,
    bulkhead,
)

# Fallback
from resilience.fallback import (
    FallbackStrategy,
    FallbackConfig,
    CachedValue,
    FallbackCache,
    FallbackMetrics,
    FallbackHandler,
    GracefulDegradation,
    fallback,
    with_fallback,
    cache_fallback,
)

# Health
from resilience.health import (
    HealthStatus,
    CheckResult,
    HealthCheckConfig,
    HealthCheck,
    RecoveryAction as HealthRecoveryAction,
    RecoveryManager,
    HealthMonitor,
    get_health_monitor,
)

# Dead Letter Queue
from resilience.dead_letter import (
    DeadLetterStatus,
    DeadLetterEntry,
    DeadLetterConfig,
    DeadLetterMetrics,
    DeadLetterQueue,
    get_dead_letter_queue,
)

# Decorators
from resilience.decorators import (
    resilient,
    with_circuit_breaker_and_retry,
    with_bulkhead_and_fallback,
    timeout,
    ResilienceBuilder,
    build_resilience,
)

__version__ = "0.1.0"

__all__ = [
    # Errors
    "ErrorSeverity",
    "ErrorCategory",
    "RecoveryAction",
    "ErrorContext",
    "ErrorRecord",
    "ResilienceError",
    "TransientError",
    "TimeoutError",
    "RateLimitedError",
    "ServiceOverloadedError",
    "ConnectionError",
    "PermanentError",
    "ValidationError",
    "AuthenticationError",
    "AuthorizationError",
    "NotFoundError",
    "ConflictError",
    "SystemError",
    "ConfigurationError",
    "DependencyError",
    "ResourceExhaustedError",
    "CircuitBreakerError",
    "BulkheadError",
    "ErrorClassifier",
    # Circuit Breaker
    "CircuitState",
    "CircuitBreakerConfig",
    "CircuitMetrics",
    "CircuitBreaker",
    "CircuitBreakerRegistry",
    "get_circuit_breaker",
    "circuit_breaker",
    # Retry
    "BackoffStrategy",
    "RetryConfig",
    "RetryMetrics",
    "RetryContext",
    "RetryHandler",
    "BackoffCalculator",
    "ConstantBackoff",
    "LinearBackoff",
    "ExponentialBackoff",
    "FibonacciBackoff",
    "DecorrelatedJitterBackoff",
    "get_backoff_calculator",
    "retry",
    "retry_async",
    # Bulkhead
    "BulkheadType",
    "BulkheadConfig",
    "BulkheadMetrics",
    "Bulkhead",
    "AdaptiveBulkhead",
    "BulkheadRegistry",
    "get_bulkhead",
    "bulkhead",
    # Fallback
    "FallbackStrategy",
    "FallbackConfig",
    "CachedValue",
    "FallbackCache",
    "FallbackMetrics",
    "FallbackHandler",
    "GracefulDegradation",
    "fallback",
    "with_fallback",
    "cache_fallback",
    # Health
    "HealthStatus",
    "CheckResult",
    "HealthCheckConfig",
    "HealthCheck",
    "HealthRecoveryAction",
    "RecoveryManager",
    "HealthMonitor",
    "get_health_monitor",
    # Dead Letter Queue
    "DeadLetterStatus",
    "DeadLetterEntry",
    "DeadLetterConfig",
    "DeadLetterMetrics",
    "DeadLetterQueue",
    "get_dead_letter_queue",
    # Decorators
    "resilient",
    "with_circuit_breaker_and_retry",
    "with_bulkhead_and_fallback",
    "timeout",
    "ResilienceBuilder",
    "build_resilience",
]
