"""Circuit Breaker pattern implementation."""

import asyncio
import time
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union
from functools import wraps

import structlog
from pydantic import BaseModel, Field

from resilience.errors import (
    CircuitBreakerError,
    ErrorClassifier,
    ErrorCategory,
    ResilienceError,
)

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class CircuitState(str, Enum):
    """Circuit breaker states."""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreakerConfig(BaseModel):
    """Circuit breaker configuration."""

    # Failure thresholds
    failure_threshold: int = Field(
        default=5,
        ge=1,
        description="Number of failures before opening",
    )
    failure_rate_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Failure rate (0-1) before opening",
    )
    minimum_calls: int = Field(
        default=10,
        ge=1,
        description="Minimum calls before evaluating failure rate",
    )

    # Timing
    reset_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Seconds to wait before half-open",
    )
    half_open_max_calls: int = Field(
        default=3,
        ge=1,
        description="Max calls in half-open state",
    )

    # Success thresholds
    success_threshold: int = Field(
        default=2,
        ge=1,
        description="Successes in half-open to close",
    )

    # Sliding window
    sliding_window_size: int = Field(
        default=100,
        ge=1,
        description="Size of sliding window for metrics",
    )
    sliding_window_type: str = Field(
        default="count",
        description="Window type: count or time",
    )
    sliding_window_duration: float = Field(
        default=60.0,
        gt=0,
        description="Duration in seconds for time-based window",
    )

    # Error handling
    record_exceptions: List[str] = Field(
        default_factory=list,
        description="Exception types to record as failures",
    )
    ignore_exceptions: List[str] = Field(
        default_factory=list,
        description="Exception types to ignore",
    )


class CircuitMetrics(BaseModel):
    """Metrics for circuit breaker."""

    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    rejected_calls: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None
    state_changes: int = 0

    # Sliding window data
    recent_results: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def failure_rate(self) -> float:
        """Calculate current failure rate."""
        total = self.successful_calls + self.failed_calls
        if total == 0:
            return 0.0
        return self.failed_calls / total

    def record_success(self):
        """Record a successful call."""
        self.total_calls += 1
        self.successful_calls += 1
        self.last_success_time = datetime.utcnow()
        self.recent_results.append({
            "success": True,
            "timestamp": datetime.utcnow(),
        })

    def record_failure(self):
        """Record a failed call."""
        self.total_calls += 1
        self.failed_calls += 1
        self.last_failure_time = datetime.utcnow()
        self.recent_results.append({
            "success": False,
            "timestamp": datetime.utcnow(),
        })

    def record_rejected(self):
        """Record a rejected call."""
        self.rejected_calls += 1

    def trim_window(self, window_size: int, window_duration: Optional[float] = None):
        """Trim sliding window.

        Args:
            window_size: Max window size
            window_duration: Max duration in seconds
        """
        # Trim by size
        if len(self.recent_results) > window_size:
            self.recent_results = self.recent_results[-window_size:]

        # Trim by time
        if window_duration:
            cutoff = datetime.utcnow() - timedelta(seconds=window_duration)
            self.recent_results = [
                r for r in self.recent_results
                if r["timestamp"] > cutoff
            ]

    def get_window_failure_rate(self) -> float:
        """Get failure rate in sliding window."""
        if not self.recent_results:
            return 0.0
        failures = sum(1 for r in self.recent_results if not r["success"])
        return failures / len(self.recent_results)

    def reset(self):
        """Reset metrics."""
        self.total_calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.rejected_calls = 0
        self.recent_results = []


class CircuitBreaker:
    """Circuit breaker implementation."""

    def __init__(
        self,
        name: str,
        config: Optional[CircuitBreakerConfig] = None,
    ):
        """Initialize circuit breaker.

        Args:
            name: Circuit breaker name
            config: Configuration
        """
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self._state = CircuitState.CLOSED
        self._state_changed_at = datetime.utcnow()
        self._metrics = CircuitMetrics()
        self._half_open_calls = 0
        self._half_open_successes = 0
        self._lock = asyncio.Lock()
        self._listeners: List[Callable] = []

    @property
    def state(self) -> CircuitState:
        """Get current state."""
        return self._state

    @property
    def metrics(self) -> CircuitMetrics:
        """Get current metrics."""
        return self._metrics

    @property
    def is_closed(self) -> bool:
        """Check if circuit is closed."""
        return self._state == CircuitState.CLOSED

    @property
    def is_open(self) -> bool:
        """Check if circuit is open."""
        return self._state == CircuitState.OPEN

    @property
    def is_half_open(self) -> bool:
        """Check if circuit is half-open."""
        return self._state == CircuitState.HALF_OPEN

    def add_listener(self, callback: Callable):
        """Add state change listener.

        Args:
            callback: Callback function(breaker, old_state, new_state)
        """
        self._listeners.append(callback)

    async def _notify_listeners(
        self,
        old_state: CircuitState,
        new_state: CircuitState,
    ):
        """Notify listeners of state change."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(self, old_state, new_state)
                else:
                    listener(self, old_state, new_state)
            except Exception as e:
                logger.warning(
                    "Circuit breaker listener error",
                    circuit=self.name,
                    error=str(e),
                )

    async def _transition_to(self, new_state: CircuitState):
        """Transition to a new state.

        Args:
            new_state: Target state
        """
        if self._state == new_state:
            return

        old_state = self._state
        self._state = new_state
        self._state_changed_at = datetime.utcnow()
        self._metrics.state_changes += 1

        if new_state == CircuitState.HALF_OPEN:
            self._half_open_calls = 0
            self._half_open_successes = 0

        logger.info(
            "Circuit breaker state change",
            circuit=self.name,
            old_state=old_state.value,
            new_state=new_state.value,
        )

        await self._notify_listeners(old_state, new_state)

    def _should_allow_call(self) -> bool:
        """Check if a call should be allowed.

        Returns:
            True if call should proceed
        """
        if self._state == CircuitState.CLOSED:
            return True

        if self._state == CircuitState.OPEN:
            # Check if timeout has passed
            elapsed = (datetime.utcnow() - self._state_changed_at).total_seconds()
            if elapsed >= self.config.reset_timeout:
                return True  # Will transition to half-open
            return False

        if self._state == CircuitState.HALF_OPEN:
            return self._half_open_calls < self.config.half_open_max_calls

        return False

    def _should_record_exception(self, error: Exception) -> bool:
        """Check if exception should be recorded as failure.

        Args:
            error: Exception to check

        Returns:
            True if should record
        """
        error_type = type(error).__name__

        # Check ignore list
        if self.config.ignore_exceptions:
            for pattern in self.config.ignore_exceptions:
                if pattern in error_type:
                    return False

        # Check record list
        if self.config.record_exceptions:
            for pattern in self.config.record_exceptions:
                if pattern in error_type:
                    return True
            return False

        # Default: record retryable errors
        return ErrorClassifier.is_retryable(error)

    async def _evaluate_state(self):
        """Evaluate and possibly change state based on metrics."""
        if self._state == CircuitState.CLOSED:
            # Check if should open
            self._metrics.trim_window(
                self.config.sliding_window_size,
                self.config.sliding_window_duration
                if self.config.sliding_window_type == "time"
                else None,
            )

            window_size = len(self._metrics.recent_results)
            if window_size >= self.config.minimum_calls:
                failure_rate = self._metrics.get_window_failure_rate()
                if failure_rate >= self.config.failure_rate_threshold:
                    await self._transition_to(CircuitState.OPEN)
                    return

            # Also check absolute failure count
            recent_failures = sum(
                1 for r in self._metrics.recent_results[-self.config.minimum_calls:]
                if not r["success"]
            )
            if recent_failures >= self.config.failure_threshold:
                await self._transition_to(CircuitState.OPEN)

        elif self._state == CircuitState.HALF_OPEN:
            if self._half_open_successes >= self.config.success_threshold:
                await self._transition_to(CircuitState.CLOSED)
                self._metrics.reset()

    async def execute(
        self,
        func: Callable[..., T],
        *args,
        **kwargs,
    ) -> T:
        """Execute a function with circuit breaker protection.

        Args:
            func: Function to execute
            *args: Arguments
            **kwargs: Keyword arguments

        Returns:
            Function result

        Raises:
            CircuitBreakerError: If circuit is open
        """
        async with self._lock:
            # Check state transition from OPEN to HALF_OPEN
            if self._state == CircuitState.OPEN:
                elapsed = (datetime.utcnow() - self._state_changed_at).total_seconds()
                if elapsed >= self.config.reset_timeout:
                    await self._transition_to(CircuitState.HALF_OPEN)

            if not self._should_allow_call():
                self._metrics.record_rejected()
                reset_time = self._state_changed_at + timedelta(
                    seconds=self.config.reset_timeout
                )
                raise CircuitBreakerError(
                    f"Circuit breaker '{self.name}' is open",
                    circuit_name=self.name,
                    reset_time=reset_time,
                )

            if self._state == CircuitState.HALF_OPEN:
                self._half_open_calls += 1

        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            async with self._lock:
                self._metrics.record_success()
                if self._state == CircuitState.HALF_OPEN:
                    self._half_open_successes += 1
                await self._evaluate_state()

            return result

        except Exception as e:
            async with self._lock:
                if self._should_record_exception(e):
                    self._metrics.record_failure()
                    if self._state == CircuitState.HALF_OPEN:
                        await self._transition_to(CircuitState.OPEN)
                    else:
                        await self._evaluate_state()
            raise

    async def reset(self):
        """Reset circuit breaker to closed state."""
        async with self._lock:
            await self._transition_to(CircuitState.CLOSED)
            self._metrics.reset()

    async def force_open(self):
        """Force circuit breaker to open state."""
        async with self._lock:
            await self._transition_to(CircuitState.OPEN)

    def get_status(self) -> Dict[str, Any]:
        """Get circuit breaker status.

        Returns:
            Status dict
        """
        return {
            "name": self.name,
            "state": self._state.value,
            "state_changed_at": self._state_changed_at.isoformat(),
            "metrics": {
                "total_calls": self._metrics.total_calls,
                "successful_calls": self._metrics.successful_calls,
                "failed_calls": self._metrics.failed_calls,
                "rejected_calls": self._metrics.rejected_calls,
                "failure_rate": self._metrics.failure_rate,
                "window_failure_rate": self._metrics.get_window_failure_rate(),
                "state_changes": self._metrics.state_changes,
            },
            "config": {
                "failure_threshold": self.config.failure_threshold,
                "failure_rate_threshold": self.config.failure_rate_threshold,
                "reset_timeout": self.config.reset_timeout,
            },
        }


class CircuitBreakerRegistry:
    """Registry for circuit breakers."""

    _instance: Optional["CircuitBreakerRegistry"] = None
    _breakers: Dict[str, CircuitBreaker]

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._breakers = {}
        return cls._instance

    def get_or_create(
        self,
        name: str,
        config: Optional[CircuitBreakerConfig] = None,
    ) -> CircuitBreaker:
        """Get or create a circuit breaker.

        Args:
            name: Circuit breaker name
            config: Configuration

        Returns:
            CircuitBreaker instance
        """
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(name, config)
        return self._breakers[name]

    def get(self, name: str) -> Optional[CircuitBreaker]:
        """Get a circuit breaker by name.

        Args:
            name: Circuit breaker name

        Returns:
            CircuitBreaker or None
        """
        return self._breakers.get(name)

    def list_all(self) -> List[str]:
        """List all circuit breaker names.

        Returns:
            List of names
        """
        return list(self._breakers.keys())

    def get_all_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all circuit breakers.

        Returns:
            Dict of name -> status
        """
        return {name: cb.get_status() for name, cb in self._breakers.items()}

    async def reset_all(self):
        """Reset all circuit breakers."""
        for breaker in self._breakers.values():
            await breaker.reset()


# Global registry
_registry = CircuitBreakerRegistry()


def get_circuit_breaker(
    name: str,
    config: Optional[CircuitBreakerConfig] = None,
) -> CircuitBreaker:
    """Get or create a circuit breaker.

    Args:
        name: Circuit breaker name
        config: Configuration

    Returns:
        CircuitBreaker instance
    """
    return _registry.get_or_create(name, config)


def circuit_breaker(
    name: Optional[str] = None,
    failure_threshold: int = 5,
    reset_timeout: float = 30.0,
    **config_kwargs,
):
    """Decorator to add circuit breaker to a function.

    Args:
        name: Circuit breaker name (defaults to function name)
        failure_threshold: Failures before opening
        reset_timeout: Seconds before half-open
        **config_kwargs: Additional config options

    Returns:
        Decorated function
    """
    config = CircuitBreakerConfig(
        failure_threshold=failure_threshold,
        reset_timeout=reset_timeout,
        **config_kwargs,
    )

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        breaker_name = name or f"{func.__module__}.{func.__name__}"
        breaker = get_circuit_breaker(breaker_name, config)

        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            return await breaker.execute(func, *args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.get_event_loop().run_until_complete(
                breaker.execute(func, *args, **kwargs)
            )

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
