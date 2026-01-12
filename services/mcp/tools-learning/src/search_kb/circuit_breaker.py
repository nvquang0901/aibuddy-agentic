"""
Circuit Breaker Pattern Implementation for Qdrant connections.

Prevents cascade failures by failing fast when the service is unavailable.
"""
import asyncio
import time
from enum import Enum
from typing import Callable, TypeVar, Optional, Any
from functools import wraps
import structlog

logger = structlog.get_logger(__name__)

T = TypeVar('T')


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation, requests pass through
    OPEN = "open"          # Failing fast, no requests pass through
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreakerError(Exception):
    """Raised when circuit breaker is open."""

    def __init__(self, message: str = "Circuit breaker is open", state: CircuitState = CircuitState.OPEN):
        self.message = message
        self.state = state
        super().__init__(self.message)


class CircuitBreaker:
    """
    Circuit Breaker implementation for protecting against cascade failures.

    States:
    - CLOSED: Normal operation. Requests pass through. Failures are counted.
    - OPEN: Circuit is open. Requests fail immediately without calling the service.
    - HALF_OPEN: Testing recovery. Limited requests allowed to test if service recovered.

    Transitions:
    - CLOSED -> OPEN: When failure count >= failure_threshold
    - OPEN -> HALF_OPEN: After recovery_timeout seconds
    - HALF_OPEN -> CLOSED: When a request succeeds
    - HALF_OPEN -> OPEN: When a request fails
    """

    def __init__(
        self,
        name: str = "default",
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 3,
        excluded_exceptions: Optional[tuple] = None
    ):
        """
        Initialize circuit breaker.

        Args:
            name: Name for logging/identification
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before attempting recovery
            half_open_max_calls: Max calls allowed in half-open state
            excluded_exceptions: Exceptions that don't count as failures
        """
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.excluded_exceptions = excluded_exceptions or ()

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = asyncio.Lock()

        logger.info(
            "circuit_breaker_initialized",
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout
        )

    @property
    def state(self) -> CircuitState:
        """Get current circuit state."""
        return self._state

    @property
    def failure_count(self) -> int:
        """Get current failure count."""
        return self._failure_count

    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset."""
        if self._last_failure_time is None:
            return False
        return time.time() - self._last_failure_time >= self.recovery_timeout

    async def _update_state(self):
        """Update circuit state based on conditions."""
        if self._state == CircuitState.OPEN and self._should_attempt_reset():
            self._state = CircuitState.HALF_OPEN
            self._half_open_calls = 0
            logger.info(
                "circuit_breaker_half_open",
                name=self.name,
                recovery_timeout=self.recovery_timeout
            )

    async def _record_success(self):
        """Record a successful call."""
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._half_open_calls = 0
                logger.info("circuit_breaker_closed", name=self.name)
            elif self._state == CircuitState.CLOSED:
                # Reset failure count on success in closed state
                self._failure_count = 0

    async def _record_failure(self, exception: Exception):
        """Record a failed call."""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == CircuitState.HALF_OPEN:
                # Any failure in half-open state opens the circuit
                self._state = CircuitState.OPEN
                logger.warning(
                    "circuit_breaker_reopened",
                    name=self.name,
                    error=str(exception)
                )
            elif self._state == CircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    self._state = CircuitState.OPEN
                    logger.warning(
                        "circuit_breaker_opened",
                        name=self.name,
                        failure_count=self._failure_count,
                        threshold=self.failure_threshold
                    )

    async def can_execute(self) -> bool:
        """Check if a call can be executed."""
        await self._update_state()

        if self._state == CircuitState.CLOSED:
            return True

        if self._state == CircuitState.OPEN:
            return False

        if self._state == CircuitState.HALF_OPEN:
            async with self._lock:
                if self._half_open_calls < self.half_open_max_calls:
                    self._half_open_calls += 1
                    return True
                return False

        return False

    async def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """
        Execute a function with circuit breaker protection.

        Args:
            func: Async function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Function result

        Raises:
            CircuitBreakerError: If circuit is open
            Exception: Original exception if call fails
        """
        if not await self.can_execute():
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is {self._state.value}",
                state=self._state
            )

        try:
            result = await func(*args, **kwargs)
            await self._record_success()
            return result
        except self.excluded_exceptions:
            # Don't count excluded exceptions as failures
            raise
        except Exception as e:
            await self._record_failure(e)
            raise

    def reset(self):
        """Manually reset the circuit breaker to closed state."""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time = None
        self._half_open_calls = 0
        logger.info("circuit_breaker_reset", name=self.name)

    def get_stats(self) -> dict:
        """Get circuit breaker statistics."""
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "failure_threshold": self.failure_threshold,
            "last_failure_time": self._last_failure_time,
            "recovery_timeout": self.recovery_timeout,
            "half_open_calls": self._half_open_calls,
        }


def circuit_breaker_protected(breaker: CircuitBreaker):
    """
    Decorator to protect an async function with a circuit breaker.

    Usage:
        breaker = CircuitBreaker("qdrant")

        @circuit_breaker_protected(breaker)
        async def search_qdrant(query: str):
            ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            return await breaker.call(func, *args, **kwargs)
        return wrapper
    return decorator


# Global circuit breaker instance for Qdrant
_qdrant_circuit_breaker: Optional[CircuitBreaker] = None


def get_qdrant_circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 30.0,
    half_open_max_calls: int = 3
) -> CircuitBreaker:
    """Get or create global Qdrant circuit breaker."""
    global _qdrant_circuit_breaker
    if _qdrant_circuit_breaker is None:
        _qdrant_circuit_breaker = CircuitBreaker(
            name="qdrant",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
            half_open_max_calls=half_open_max_calls
        )
    return _qdrant_circuit_breaker


def reset_qdrant_circuit_breaker() -> None:
    """Reset the global Qdrant circuit breaker for test isolation."""
    global _qdrant_circuit_breaker
    if _qdrant_circuit_breaker is not None:
        _qdrant_circuit_breaker.reset()
    _qdrant_circuit_breaker = None
