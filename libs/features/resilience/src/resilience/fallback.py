"""Fallback and graceful degradation patterns."""

import asyncio
from datetime import datetime
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar, Union

import structlog
from pydantic import BaseModel, Field

from resilience.errors import ErrorClassifier, ResilienceError

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class FallbackStrategy(str, Enum):
    """Fallback strategy types."""

    STATIC = "static"  # Return static value
    CACHE = "cache"  # Return cached value
    FUNCTION = "function"  # Call fallback function
    DEFAULT = "default"  # Return type default
    EXCEPTION = "exception"  # Raise different exception
    CHAIN = "chain"  # Try multiple fallbacks in order


class FallbackConfig(BaseModel):
    """Fallback configuration."""

    strategy: FallbackStrategy = Field(
        default=FallbackStrategy.STATIC,
        description="Fallback strategy",
    )
    static_value: Optional[Any] = Field(
        default=None,
        description="Static value for STATIC strategy",
    )
    cache_ttl: float = Field(
        default=300.0,
        gt=0,
        description="Cache TTL in seconds",
    )
    log_fallback: bool = Field(
        default=True,
        description="Log when fallback is used",
    )
    fallback_on_exceptions: List[str] = Field(
        default_factory=list,
        description="Exception types to fallback on (empty = all)",
    )


class CachedValue(BaseModel):
    """Cached value with metadata."""

    value: Any
    cached_at: datetime = Field(default_factory=datetime.utcnow)
    ttl: float
    key: str

    @property
    def is_valid(self) -> bool:
        """Check if cache is still valid."""
        elapsed = (datetime.utcnow() - self.cached_at).total_seconds()
        return elapsed < self.ttl


class FallbackCache:
    """Cache for fallback values."""

    def __init__(self, default_ttl: float = 300.0):
        """Initialize cache.

        Args:
            default_ttl: Default TTL in seconds
        """
        self._cache: Dict[str, CachedValue] = {}
        self._default_ttl = default_ttl

    def get(self, key: str) -> Optional[Any]:
        """Get cached value.

        Args:
            key: Cache key

        Returns:
            Cached value or None
        """
        cached = self._cache.get(key)
        if cached and cached.is_valid:
            return cached.value
        elif cached:
            del self._cache[key]
        return None

    def set(self, key: str, value: Any, ttl: Optional[float] = None):
        """Set cached value.

        Args:
            key: Cache key
            value: Value to cache
            ttl: TTL in seconds
        """
        self._cache[key] = CachedValue(
            value=value,
            key=key,
            ttl=ttl or self._default_ttl,
        )

    def invalidate(self, key: str):
        """Invalidate cache entry.

        Args:
            key: Cache key
        """
        self._cache.pop(key, None)

    def clear(self):
        """Clear all cache."""
        self._cache.clear()

    def cleanup(self):
        """Remove expired entries."""
        expired = [k for k, v in self._cache.items() if not v.is_valid]
        for key in expired:
            del self._cache[key]


class FallbackMetrics(BaseModel):
    """Metrics for fallback operations."""

    total_calls: int = 0
    successful_calls: int = 0
    fallback_calls: int = 0
    fallback_successes: int = 0
    fallback_failures: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    def record_success(self):
        """Record successful primary call."""
        self.total_calls += 1
        self.successful_calls += 1

    def record_fallback(self, success: bool):
        """Record fallback usage."""
        self.total_calls += 1
        self.fallback_calls += 1
        if success:
            self.fallback_successes += 1
        else:
            self.fallback_failures += 1

    def record_cache_hit(self):
        """Record cache hit."""
        self.cache_hits += 1

    def record_cache_miss(self):
        """Record cache miss."""
        self.cache_misses += 1


class FallbackHandler(Generic[T]):
    """Handle fallbacks with multiple strategies."""

    def __init__(
        self,
        config: Optional[FallbackConfig] = None,
        fallback_func: Optional[Callable[..., T]] = None,
        fallback_chain: Optional[List[Callable[..., T]]] = None,
    ):
        """Initialize fallback handler.

        Args:
            config: Fallback configuration
            fallback_func: Fallback function for FUNCTION strategy
            fallback_chain: Chain of fallback functions for CHAIN strategy
        """
        self.config = config or FallbackConfig()
        self._fallback_func = fallback_func
        self._fallback_chain = fallback_chain or []
        self._cache = FallbackCache(self.config.cache_ttl)
        self._metrics = FallbackMetrics()
        self._listeners: List[Callable] = []

    @property
    def metrics(self) -> FallbackMetrics:
        """Get metrics."""
        return self._metrics

    def add_listener(self, callback: Callable):
        """Add fallback event listener.

        Args:
            callback: Callback function(handler, event, data)
        """
        self._listeners.append(callback)

    async def _notify_listeners(self, event: str, data: Any = None):
        """Notify listeners of event."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(self, event, data)
                else:
                    listener(self, event, data)
            except Exception as e:
                logger.warning("Fallback listener error", error=str(e))

    def _should_fallback(self, error: Exception) -> bool:
        """Check if should use fallback for error.

        Args:
            error: Exception that occurred

        Returns:
            True if should fallback
        """
        if not self.config.fallback_on_exceptions:
            return True

        error_type = type(error).__name__
        for pattern in self.config.fallback_on_exceptions:
            if pattern in error_type:
                return True
        return False

    def _get_cache_key(self, func: Callable, args: tuple, kwargs: dict) -> str:
        """Generate cache key.

        Args:
            func: Function
            args: Arguments
            kwargs: Keyword arguments

        Returns:
            Cache key
        """
        func_name = f"{func.__module__}.{func.__name__}"
        args_key = str(args) + str(sorted(kwargs.items()))
        return f"{func_name}:{hash(args_key)}"

    async def _get_fallback_value(
        self,
        func: Callable[..., T],
        error: Exception,
        args: tuple,
        kwargs: dict,
    ) -> T:
        """Get fallback value based on strategy.

        Args:
            func: Original function
            error: Exception that occurred
            args: Original arguments
            kwargs: Original keyword arguments

        Returns:
            Fallback value
        """
        strategy = self.config.strategy

        if strategy == FallbackStrategy.STATIC:
            return self.config.static_value

        elif strategy == FallbackStrategy.CACHE:
            cache_key = self._get_cache_key(func, args, kwargs)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._metrics.record_cache_hit()
                return cached
            self._metrics.record_cache_miss()
            raise error  # Re-raise if no cache

        elif strategy == FallbackStrategy.FUNCTION:
            if not self._fallback_func:
                raise ValueError("No fallback function configured")

            if asyncio.iscoroutinefunction(self._fallback_func):
                return await self._fallback_func(*args, **kwargs)
            return self._fallback_func(*args, **kwargs)

        elif strategy == FallbackStrategy.DEFAULT:
            # Return None as default
            return None

        elif strategy == FallbackStrategy.CHAIN:
            return await self._execute_chain(error, args, kwargs)

        elif strategy == FallbackStrategy.EXCEPTION:
            # Transform to a different exception
            raise ResilienceError(
                f"Fallback triggered: {str(error)}",
                cause=error,
            )

        raise error

    async def _execute_chain(
        self,
        original_error: Exception,
        args: tuple,
        kwargs: dict,
    ) -> T:
        """Execute fallback chain.

        Args:
            original_error: Original exception
            args: Arguments
            kwargs: Keyword arguments

        Returns:
            First successful fallback result
        """
        last_error = original_error

        for fallback_func in self._fallback_chain:
            try:
                if asyncio.iscoroutinefunction(fallback_func):
                    return await fallback_func(*args, **kwargs)
                return fallback_func(*args, **kwargs)
            except Exception as e:
                last_error = e
                logger.debug(
                    "Fallback chain item failed",
                    func=fallback_func.__name__,
                    error=str(e),
                )
                continue

        raise last_error

    async def execute(
        self,
        func: Callable[..., T],
        *args,
        **kwargs,
    ) -> T:
        """Execute function with fallback.

        Args:
            func: Function to execute
            *args: Arguments
            **kwargs: Keyword arguments

        Returns:
            Function result or fallback value
        """
        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)

            # Cache successful result for CACHE strategy
            if self.config.strategy == FallbackStrategy.CACHE:
                cache_key = self._get_cache_key(func, args, kwargs)
                self._cache.set(cache_key, result)

            self._metrics.record_success()
            return result

        except Exception as e:
            if not self._should_fallback(e):
                raise

            if self.config.log_fallback:
                logger.warning(
                    "Using fallback",
                    strategy=self.config.strategy.value,
                    error=str(e),
                )

            await self._notify_listeners("fallback_triggered", {
                "error": e,
                "strategy": self.config.strategy,
            })

            try:
                result = await self._get_fallback_value(func, e, args, kwargs)
                self._metrics.record_fallback(success=True)
                return result
            except Exception as fallback_error:
                self._metrics.record_fallback(success=False)
                raise fallback_error


class GracefulDegradation:
    """Graceful degradation with multiple service levels."""

    def __init__(self, name: str):
        """Initialize graceful degradation.

        Args:
            name: Degradation handler name
        """
        self.name = name
        self._levels: Dict[int, Callable] = {}
        self._current_level = 0
        self._max_level = 0
        self._metrics: Dict[int, int] = {}

    def register_level(
        self,
        level: int,
        handler: Callable,
        description: str = "",
    ):
        """Register a service level.

        Args:
            level: Level number (0 = full service, higher = degraded)
            handler: Handler function for this level
            description: Level description
        """
        self._levels[level] = handler
        self._metrics[level] = 0
        self._max_level = max(self._max_level, level)

    def set_level(self, level: int):
        """Set current degradation level.

        Args:
            level: Level to set
        """
        if level not in self._levels and level != 0:
            raise ValueError(f"Unknown level: {level}")
        self._current_level = level
        logger.info(
            "Degradation level changed",
            name=self.name,
            level=level,
        )

    def increase_level(self):
        """Increase degradation level."""
        if self._current_level < self._max_level:
            self.set_level(self._current_level + 1)

    def decrease_level(self):
        """Decrease degradation level."""
        if self._current_level > 0:
            self.set_level(self._current_level - 1)

    async def execute(
        self,
        full_service_func: Callable[..., T],
        *args,
        **kwargs,
    ) -> T:
        """Execute with current degradation level.

        Args:
            full_service_func: Full service function (level 0)
            *args: Arguments
            **kwargs: Keyword arguments

        Returns:
            Result from appropriate level
        """
        if self._current_level == 0:
            if asyncio.iscoroutinefunction(full_service_func):
                return await full_service_func(*args, **kwargs)
            return full_service_func(*args, **kwargs)

        handler = self._levels.get(self._current_level)
        if not handler:
            raise ValueError(f"No handler for level {self._current_level}")

        self._metrics[self._current_level] = self._metrics.get(self._current_level, 0) + 1

        if asyncio.iscoroutinefunction(handler):
            return await handler(*args, **kwargs)
        return handler(*args, **kwargs)

    def get_status(self) -> Dict[str, Any]:
        """Get degradation status."""
        return {
            "name": self.name,
            "current_level": self._current_level,
            "max_level": self._max_level,
            "level_usage": self._metrics,
        }


def fallback(
    value: Optional[T] = None,
    func: Optional[Callable[..., T]] = None,
    strategy: FallbackStrategy = FallbackStrategy.STATIC,
    cache_ttl: float = 300.0,
    **config_kwargs,
):
    """Decorator to add fallback to a function.

    Args:
        value: Static fallback value
        func: Fallback function
        strategy: Fallback strategy
        cache_ttl: Cache TTL
        **config_kwargs: Additional config options

    Returns:
        Decorated function
    """
    config = FallbackConfig(
        strategy=strategy,
        static_value=value,
        cache_ttl=cache_ttl,
        **config_kwargs,
    )

    def decorator(original_func: Callable[..., T]) -> Callable[..., T]:
        handler = FallbackHandler(config, fallback_func=func)

        @wraps(original_func)
        async def async_wrapper(*args, **kwargs) -> T:
            return await handler.execute(original_func, *args, **kwargs)

        @wraps(original_func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.get_event_loop().run_until_complete(
                handler.execute(original_func, *args, **kwargs)
            )

        if asyncio.iscoroutinefunction(original_func):
            return async_wrapper
        return sync_wrapper

    return decorator


def with_fallback(
    fallback_func: Callable[..., T],
    **config_kwargs,
):
    """Decorator to use function-based fallback.

    Args:
        fallback_func: Fallback function
        **config_kwargs: Config options

    Returns:
        Decorated function
    """
    return fallback(
        func=fallback_func,
        strategy=FallbackStrategy.FUNCTION,
        **config_kwargs,
    )


def cache_fallback(cache_ttl: float = 300.0, **config_kwargs):
    """Decorator to use cache-based fallback.

    Args:
        cache_ttl: Cache TTL
        **config_kwargs: Config options

    Returns:
        Decorated function
    """
    return fallback(
        strategy=FallbackStrategy.CACHE,
        cache_ttl=cache_ttl,
        **config_kwargs,
    )
