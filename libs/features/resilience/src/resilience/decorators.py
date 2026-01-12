"""Convenience decorators combining multiple resilience patterns."""

import asyncio
from functools import wraps
from typing import Any, Callable, List, Optional, TypeVar, Union

import structlog

from resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    get_circuit_breaker,
)
from resilience.retry import RetryConfig, RetryHandler, BackoffStrategy
from resilience.bulkhead import Bulkhead, BulkheadConfig, get_bulkhead
from resilience.fallback import FallbackHandler, FallbackConfig, FallbackStrategy
from resilience.errors import ErrorContext

logger = structlog.get_logger(__name__)

T = TypeVar("T")


def resilient(
    # Circuit breaker settings
    circuit_breaker: bool = True,
    cb_name: Optional[str] = None,
    cb_failure_threshold: int = 5,
    cb_reset_timeout: float = 30.0,
    # Retry settings
    retry: bool = True,
    retry_max: int = 3,
    retry_strategy: BackoffStrategy = BackoffStrategy.EXPONENTIAL,
    retry_base_delay: float = 1.0,
    retry_max_delay: float = 60.0,
    # Bulkhead settings
    bulkhead: bool = False,
    bh_name: Optional[str] = None,
    bh_max_concurrent: int = 10,
    bh_max_wait: float = 0.0,
    # Fallback settings
    fallback_value: Optional[Any] = None,
    fallback_func: Optional[Callable] = None,
    # General settings
    timeout: Optional[float] = None,
    on_error: Optional[Callable] = None,
    on_success: Optional[Callable] = None,
):
    """Combined resilience decorator.

    Applies multiple resilience patterns in order:
    1. Bulkhead (if enabled) - limits concurrency
    2. Circuit breaker (if enabled) - prevents cascading failures
    3. Retry (if enabled) - retries transient failures
    4. Timeout (if specified) - prevents hanging
    5. Fallback (if specified) - provides alternative value

    Args:
        circuit_breaker: Enable circuit breaker
        cb_name: Circuit breaker name
        cb_failure_threshold: Failures before opening
        cb_reset_timeout: Seconds before half-open

        retry: Enable retry
        retry_max: Max retry attempts
        retry_strategy: Backoff strategy
        retry_base_delay: Base delay between retries
        retry_max_delay: Max delay between retries

        bulkhead: Enable bulkhead
        bh_name: Bulkhead name
        bh_max_concurrent: Max concurrent executions
        bh_max_wait: Max wait time for permit

        fallback_value: Static fallback value
        fallback_func: Fallback function

        timeout: Timeout in seconds
        on_error: Error callback
        on_success: Success callback

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        # Create components
        func_name = f"{func.__module__}.{func.__name__}"

        cb: Optional[CircuitBreaker] = None
        if circuit_breaker:
            cb_config = CircuitBreakerConfig(
                failure_threshold=cb_failure_threshold,
                reset_timeout=cb_reset_timeout,
            )
            cb = get_circuit_breaker(cb_name or func_name, cb_config)

        retry_handler: Optional[RetryHandler] = None
        if retry:
            retry_config = RetryConfig(
                max_retries=retry_max,
                strategy=retry_strategy,
                base_delay=retry_base_delay,
                max_delay=retry_max_delay,
            )
            retry_handler = RetryHandler(retry_config)

        bh: Optional[Bulkhead] = None
        if bulkhead:
            bh_config = BulkheadConfig(
                max_concurrent=bh_max_concurrent,
                max_wait_duration=bh_max_wait,
            )
            bh = get_bulkhead(bh_name or func_name, bh_config)

        fallback_handler: Optional[FallbackHandler] = None
        if fallback_value is not None or fallback_func is not None:
            fb_config = FallbackConfig(
                strategy=FallbackStrategy.FUNCTION if fallback_func else FallbackStrategy.STATIC,
                static_value=fallback_value,
            )
            fallback_handler = FallbackHandler(fb_config, fallback_func=fallback_func)

        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            async def execute():
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                return func(*args, **kwargs)

            async def with_timeout(coro):
                if timeout:
                    return await asyncio.wait_for(coro, timeout=timeout)
                return await coro

            async def with_retry(coro_func):
                if retry_handler:
                    return await retry_handler.execute(coro_func)
                return await coro_func()

            async def with_circuit_breaker(coro_func):
                if cb:
                    return await cb.execute(coro_func)
                return await coro_func()

            async def with_bulkhead(coro_func):
                if bh:
                    return await bh.execute(coro_func)
                return await coro_func()

            try:
                # Build execution chain from inside out
                async def inner():
                    return await with_timeout(execute())

                async def with_retry_wrapper():
                    return await with_retry(inner)

                async def with_cb_wrapper():
                    return await with_circuit_breaker(with_retry_wrapper)

                result = await with_bulkhead(with_cb_wrapper)

                if on_success:
                    try:
                        if asyncio.iscoroutinefunction(on_success):
                            await on_success(result)
                        else:
                            on_success(result)
                    except Exception:
                        pass

                return result

            except Exception as e:
                if on_error:
                    try:
                        if asyncio.iscoroutinefunction(on_error):
                            await on_error(e)
                        else:
                            on_error(e)
                    except Exception:
                        pass

                # Try fallback
                if fallback_handler:
                    return await fallback_handler._get_fallback_value(func, e, args, kwargs)

                raise

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.get_event_loop().run_until_complete(
                async_wrapper(*args, **kwargs)
            )

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def with_circuit_breaker_and_retry(
    cb_name: Optional[str] = None,
    cb_failure_threshold: int = 5,
    cb_reset_timeout: float = 30.0,
    retry_max: int = 3,
    retry_base_delay: float = 1.0,
):
    """Decorator combining circuit breaker and retry.

    Args:
        cb_name: Circuit breaker name
        cb_failure_threshold: Failures before opening
        cb_reset_timeout: Seconds before half-open
        retry_max: Max retry attempts
        retry_base_delay: Base delay between retries

    Returns:
        Decorated function
    """
    return resilient(
        circuit_breaker=True,
        cb_name=cb_name,
        cb_failure_threshold=cb_failure_threshold,
        cb_reset_timeout=cb_reset_timeout,
        retry=True,
        retry_max=retry_max,
        retry_base_delay=retry_base_delay,
        bulkhead=False,
    )


def with_bulkhead_and_fallback(
    bh_name: Optional[str] = None,
    bh_max_concurrent: int = 10,
    fallback_value: Optional[Any] = None,
    fallback_func: Optional[Callable] = None,
):
    """Decorator combining bulkhead and fallback.

    Args:
        bh_name: Bulkhead name
        bh_max_concurrent: Max concurrent executions
        fallback_value: Static fallback value
        fallback_func: Fallback function

    Returns:
        Decorated function
    """
    return resilient(
        circuit_breaker=False,
        retry=False,
        bulkhead=True,
        bh_name=bh_name,
        bh_max_concurrent=bh_max_concurrent,
        fallback_value=fallback_value,
        fallback_func=fallback_func,
    )


def timeout(seconds: float):
    """Simple timeout decorator.

    Args:
        seconds: Timeout in seconds

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            if asyncio.iscoroutinefunction(func):
                return await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=seconds,
                )
            return await asyncio.wait_for(
                asyncio.to_thread(func, *args, **kwargs),
                timeout=seconds,
            )

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.get_event_loop().run_until_complete(
                async_wrapper(*args, **kwargs)
            )

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


class ResilienceBuilder:
    """Fluent builder for resilience configuration."""

    def __init__(self):
        """Initialize builder."""
        self._circuit_breaker = False
        self._cb_config: dict = {}
        self._retry = False
        self._retry_config: dict = {}
        self._bulkhead = False
        self._bh_config: dict = {}
        self._fallback_value = None
        self._fallback_func = None
        self._timeout = None
        self._on_error = None
        self._on_success = None

    def with_circuit_breaker(
        self,
        name: Optional[str] = None,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
    ) -> "ResilienceBuilder":
        """Add circuit breaker.

        Args:
            name: Circuit breaker name
            failure_threshold: Failures before opening
            reset_timeout: Seconds before half-open

        Returns:
            Self for chaining
        """
        self._circuit_breaker = True
        self._cb_config = {
            "cb_name": name,
            "cb_failure_threshold": failure_threshold,
            "cb_reset_timeout": reset_timeout,
        }
        return self

    def with_retry(
        self,
        max_retries: int = 3,
        strategy: BackoffStrategy = BackoffStrategy.EXPONENTIAL,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
    ) -> "ResilienceBuilder":
        """Add retry.

        Args:
            max_retries: Max retry attempts
            strategy: Backoff strategy
            base_delay: Base delay
            max_delay: Max delay

        Returns:
            Self for chaining
        """
        self._retry = True
        self._retry_config = {
            "retry_max": max_retries,
            "retry_strategy": strategy,
            "retry_base_delay": base_delay,
            "retry_max_delay": max_delay,
        }
        return self

    def with_bulkhead(
        self,
        name: Optional[str] = None,
        max_concurrent: int = 10,
        max_wait: float = 0.0,
    ) -> "ResilienceBuilder":
        """Add bulkhead.

        Args:
            name: Bulkhead name
            max_concurrent: Max concurrent executions
            max_wait: Max wait time

        Returns:
            Self for chaining
        """
        self._bulkhead = True
        self._bh_config = {
            "bh_name": name,
            "bh_max_concurrent": max_concurrent,
            "bh_max_wait": max_wait,
        }
        return self

    def with_fallback(
        self,
        value: Optional[Any] = None,
        func: Optional[Callable] = None,
    ) -> "ResilienceBuilder":
        """Add fallback.

        Args:
            value: Static fallback value
            func: Fallback function

        Returns:
            Self for chaining
        """
        self._fallback_value = value
        self._fallback_func = func
        return self

    def with_timeout(self, seconds: float) -> "ResilienceBuilder":
        """Add timeout.

        Args:
            seconds: Timeout in seconds

        Returns:
            Self for chaining
        """
        self._timeout = seconds
        return self

    def on_error(self, callback: Callable) -> "ResilienceBuilder":
        """Add error callback.

        Args:
            callback: Error callback

        Returns:
            Self for chaining
        """
        self._on_error = callback
        return self

    def on_success(self, callback: Callable) -> "ResilienceBuilder":
        """Add success callback.

        Args:
            callback: Success callback

        Returns:
            Self for chaining
        """
        self._on_success = callback
        return self

    def build(self):
        """Build decorator.

        Returns:
            Configured resilient decorator
        """
        return resilient(
            circuit_breaker=self._circuit_breaker,
            **self._cb_config,
            retry=self._retry,
            **self._retry_config,
            bulkhead=self._bulkhead,
            **self._bh_config,
            fallback_value=self._fallback_value,
            fallback_func=self._fallback_func,
            timeout=self._timeout,
            on_error=self._on_error,
            on_success=self._on_success,
        )


def build_resilience() -> ResilienceBuilder:
    """Create a resilience builder.

    Returns:
        ResilienceBuilder instance
    """
    return ResilienceBuilder()
