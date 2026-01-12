"""Advanced retry strategies with multiple backoff algorithms."""

import asyncio
import random
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Set, Type, TypeVar, Union

import structlog
from pydantic import BaseModel, Field

from resilience.errors import (
    ErrorClassifier,
    ErrorCategory,
    RateLimitedError,
    ResilienceError,
    TransientError,
)

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class BackoffStrategy(str, Enum):
    """Backoff strategy types."""

    CONSTANT = "constant"
    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    FIBONACCI = "fibonacci"
    DECORRELATED_JITTER = "decorrelated_jitter"


class RetryConfig(BaseModel):
    """Retry configuration."""

    # Retry limits
    max_retries: int = Field(default=3, ge=0, description="Maximum retry attempts")
    max_duration: Optional[float] = Field(
        default=None,
        description="Maximum total duration in seconds",
    )

    # Backoff settings
    strategy: BackoffStrategy = Field(
        default=BackoffStrategy.EXPONENTIAL,
        description="Backoff strategy",
    )
    base_delay: float = Field(
        default=1.0,
        ge=0,
        description="Base delay in seconds",
    )
    max_delay: float = Field(
        default=60.0,
        ge=0,
        description="Maximum delay in seconds",
    )
    exponential_base: float = Field(
        default=2.0,
        ge=1.0,
        description="Exponential base for exponential backoff",
    )

    # Jitter
    jitter: bool = Field(default=True, description="Add random jitter")
    jitter_factor: float = Field(
        default=0.5,
        ge=0,
        le=1.0,
        description="Jitter factor (0-1)",
    )

    # Error handling
    retryable_exceptions: List[str] = Field(
        default_factory=list,
        description="Exception types to retry",
    )
    non_retryable_exceptions: List[str] = Field(
        default_factory=list,
        description="Exception types to not retry",
    )
    retry_on_categories: List[ErrorCategory] = Field(
        default_factory=lambda: [
            ErrorCategory.TRANSIENT,
            ErrorCategory.TIMEOUT,
            ErrorCategory.RATE_LIMITED,
            ErrorCategory.OVERLOADED,
            ErrorCategory.CONNECTION,
        ],
        description="Error categories to retry",
    )

    # Retry budget
    retry_budget_enabled: bool = Field(
        default=False,
        description="Enable retry budget",
    )
    retry_budget_percent: float = Field(
        default=20.0,
        ge=0,
        le=100,
        description="Retry budget as percentage of successful calls",
    )
    retry_budget_window: float = Field(
        default=60.0,
        gt=0,
        description="Retry budget window in seconds",
    )


class RetryMetrics(BaseModel):
    """Metrics for retry operations."""

    total_attempts: int = 0
    successful_attempts: int = 0
    failed_attempts: int = 0
    retries_exhausted: int = 0
    total_delay_seconds: float = 0.0
    last_attempt_time: Optional[datetime] = None

    # For retry budget
    recent_calls: List[Dict[str, Any]] = Field(default_factory=list)

    def record_attempt(self, success: bool, delay: float = 0.0):
        """Record an attempt."""
        self.total_attempts += 1
        self.last_attempt_time = datetime.utcnow()
        self.total_delay_seconds += delay

        if success:
            self.successful_attempts += 1
        else:
            self.failed_attempts += 1

        self.recent_calls.append({
            "success": success,
            "is_retry": delay > 0,
            "timestamp": datetime.utcnow(),
        })

    def record_exhausted(self):
        """Record when retries are exhausted."""
        self.retries_exhausted += 1

    def get_retry_ratio(self, window_seconds: float) -> float:
        """Get ratio of retries to successful calls in window.

        Args:
            window_seconds: Window duration

        Returns:
            Retry ratio
        """
        cutoff = datetime.utcnow() - timedelta(seconds=window_seconds)
        recent = [c for c in self.recent_calls if c["timestamp"] > cutoff]

        if not recent:
            return 0.0

        successes = sum(1 for c in recent if c["success"] and not c["is_retry"])
        retries = sum(1 for c in recent if c["is_retry"])

        if successes == 0:
            return float("inf") if retries > 0 else 0.0

        return retries / successes * 100

    def trim_window(self, window_seconds: float):
        """Trim old entries from window."""
        cutoff = datetime.utcnow() - timedelta(seconds=window_seconds)
        self.recent_calls = [c for c in self.recent_calls if c["timestamp"] > cutoff]


class BackoffCalculator(ABC):
    """Abstract base for backoff calculators."""

    @abstractmethod
    def calculate(self, attempt: int, config: RetryConfig) -> float:
        """Calculate delay for attempt.

        Args:
            attempt: Attempt number (0-based)
            config: Retry configuration

        Returns:
            Delay in seconds
        """
        pass


class ConstantBackoff(BackoffCalculator):
    """Constant delay backoff."""

    def calculate(self, attempt: int, config: RetryConfig) -> float:
        return config.base_delay


class LinearBackoff(BackoffCalculator):
    """Linear increase backoff."""

    def calculate(self, attempt: int, config: RetryConfig) -> float:
        return min(config.base_delay * (attempt + 1), config.max_delay)


class ExponentialBackoff(BackoffCalculator):
    """Exponential backoff."""

    def calculate(self, attempt: int, config: RetryConfig) -> float:
        delay = config.base_delay * (config.exponential_base ** attempt)
        return min(delay, config.max_delay)


class FibonacciBackoff(BackoffCalculator):
    """Fibonacci sequence backoff."""

    def calculate(self, attempt: int, config: RetryConfig) -> float:
        def fib(n: int) -> int:
            if n <= 1:
                return n
            a, b = 0, 1
            for _ in range(n):
                a, b = b, a + b
            return a

        delay = config.base_delay * fib(attempt + 2)
        return min(delay, config.max_delay)


class DecorrelatedJitterBackoff(BackoffCalculator):
    """AWS-style decorrelated jitter backoff."""

    def __init__(self):
        self._prev_delay = 0.0

    def calculate(self, attempt: int, config: RetryConfig) -> float:
        if attempt == 0:
            self._prev_delay = config.base_delay
        else:
            self._prev_delay = random.uniform(
                config.base_delay,
                self._prev_delay * 3,
            )
        return min(self._prev_delay, config.max_delay)


def get_backoff_calculator(strategy: BackoffStrategy) -> BackoffCalculator:
    """Get backoff calculator for strategy.

    Args:
        strategy: Backoff strategy

    Returns:
        BackoffCalculator instance
    """
    calculators = {
        BackoffStrategy.CONSTANT: ConstantBackoff,
        BackoffStrategy.LINEAR: LinearBackoff,
        BackoffStrategy.EXPONENTIAL: ExponentialBackoff,
        BackoffStrategy.FIBONACCI: FibonacciBackoff,
        BackoffStrategy.DECORRELATED_JITTER: DecorrelatedJitterBackoff,
    }
    return calculators[strategy]()


class RetryContext:
    """Context for a retry operation."""

    def __init__(self, config: RetryConfig):
        self.config = config
        self.attempt = 0
        self.start_time = time.time()
        self.last_error: Optional[Exception] = None
        self.errors: List[Exception] = []
        self.delays: List[float] = []

    @property
    def elapsed(self) -> float:
        """Get elapsed time."""
        return time.time() - self.start_time

    @property
    def remaining_time(self) -> Optional[float]:
        """Get remaining time if max_duration is set."""
        if self.config.max_duration is None:
            return None
        return max(0, self.config.max_duration - self.elapsed)

    @property
    def can_retry(self) -> bool:
        """Check if more retries are allowed."""
        if self.attempt >= self.config.max_retries:
            return False

        if self.config.max_duration and self.elapsed >= self.config.max_duration:
            return False

        return True


class RetryHandler:
    """Handle retries with configurable strategies."""

    def __init__(self, config: Optional[RetryConfig] = None):
        """Initialize retry handler.

        Args:
            config: Retry configuration
        """
        self.config = config or RetryConfig()
        self._metrics = RetryMetrics()
        self._backoff = get_backoff_calculator(self.config.strategy)

    @property
    def metrics(self) -> RetryMetrics:
        """Get metrics."""
        return self._metrics

    def _should_retry(self, error: Exception, context: RetryContext) -> bool:
        """Check if error should trigger retry.

        Args:
            error: Exception that occurred
            context: Retry context

        Returns:
            True if should retry
        """
        if not context.can_retry:
            return False

        error_type = type(error).__name__

        # Check non-retryable list
        for pattern in self.config.non_retryable_exceptions:
            if pattern in error_type:
                return False

        # Check retryable list
        if self.config.retryable_exceptions:
            for pattern in self.config.retryable_exceptions:
                if pattern in error_type:
                    return True
            return False

        # Check by error category
        if isinstance(error, ResilienceError):
            return error.category in self.config.retry_on_categories

        # Use classifier
        category = ErrorClassifier.classify(error)
        return category in self.config.retry_on_categories

    def _check_retry_budget(self) -> bool:
        """Check if retry budget allows retry.

        Returns:
            True if retry is allowed
        """
        if not self.config.retry_budget_enabled:
            return True

        self._metrics.trim_window(self.config.retry_budget_window)
        ratio = self._metrics.get_retry_ratio(self.config.retry_budget_window)
        return ratio < self.config.retry_budget_percent

    def _calculate_delay(self, attempt: int) -> float:
        """Calculate delay for attempt.

        Args:
            attempt: Attempt number

        Returns:
            Delay in seconds
        """
        delay = self._backoff.calculate(attempt, self.config)

        # Apply jitter
        if self.config.jitter and self.config.strategy != BackoffStrategy.DECORRELATED_JITTER:
            jitter_range = delay * self.config.jitter_factor
            delay = delay + random.uniform(-jitter_range, jitter_range)
            delay = max(0, delay)

        return min(delay, self.config.max_delay)

    async def execute(
        self,
        func: Callable[..., T],
        *args,
        on_retry: Optional[Callable] = None,
        **kwargs,
    ) -> T:
        """Execute function with retry logic.

        Args:
            func: Function to execute
            *args: Arguments
            on_retry: Callback on retry (error, attempt, delay)
            **kwargs: Keyword arguments

        Returns:
            Function result

        Raises:
            Last exception if retries exhausted
        """
        context = RetryContext(self.config)

        while True:
            try:
                if asyncio.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = func(*args, **kwargs)

                self._metrics.record_attempt(
                    success=True,
                    delay=sum(context.delays),
                )
                return result

            except Exception as e:
                context.last_error = e
                context.errors.append(e)
                self._metrics.record_attempt(success=False)

                should_retry = (
                    self._should_retry(e, context)
                    and self._check_retry_budget()
                )

                if not should_retry:
                    self._metrics.record_exhausted()
                    raise

                # Calculate delay
                delay = self._calculate_delay(context.attempt)

                # Handle rate limit retry-after
                if isinstance(e, RateLimitedError) and e.retry_after:
                    delay = max(delay, e.retry_after)

                # Respect max duration
                if context.remaining_time is not None:
                    delay = min(delay, context.remaining_time)

                context.delays.append(delay)
                context.attempt += 1

                logger.warning(
                    "Retrying after error",
                    attempt=context.attempt,
                    max_retries=self.config.max_retries,
                    delay=delay,
                    error=str(e),
                )

                # Call retry callback
                if on_retry:
                    try:
                        if asyncio.iscoroutinefunction(on_retry):
                            await on_retry(e, context.attempt, delay)
                        else:
                            on_retry(e, context.attempt, delay)
                    except Exception as callback_error:
                        logger.warning("Retry callback error", error=str(callback_error))

                await asyncio.sleep(delay)


def retry(
    max_retries: int = 3,
    strategy: BackoffStrategy = BackoffStrategy.EXPONENTIAL,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    on_retry: Optional[Callable] = None,
    **config_kwargs,
):
    """Decorator to add retry logic to a function.

    Args:
        max_retries: Maximum retry attempts
        strategy: Backoff strategy
        base_delay: Base delay in seconds
        max_delay: Maximum delay in seconds
        jitter: Add random jitter
        on_retry: Callback on retry
        **config_kwargs: Additional config options

    Returns:
        Decorated function
    """
    config = RetryConfig(
        max_retries=max_retries,
        strategy=strategy,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
        **config_kwargs,
    )
    handler = RetryHandler(config)

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            return await handler.execute(func, *args, on_retry=on_retry, **kwargs)

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.get_event_loop().run_until_complete(
                handler.execute(func, *args, on_retry=on_retry, **kwargs)
            )

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


async def retry_async(
    func: Callable[..., T],
    *args,
    config: Optional[RetryConfig] = None,
    on_retry: Optional[Callable] = None,
    **kwargs,
) -> T:
    """Execute async function with retry.

    Args:
        func: Async function to execute
        *args: Arguments
        config: Retry configuration
        on_retry: Callback on retry
        **kwargs: Keyword arguments

    Returns:
        Function result
    """
    handler = RetryHandler(config)
    return await handler.execute(func, *args, on_retry=on_retry, **kwargs)
