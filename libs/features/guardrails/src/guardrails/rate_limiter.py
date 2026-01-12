"""Token and request rate limiting."""

import asyncio
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import structlog
from pydantic import BaseModel, Field

from guardrails.models import (
    RateLimitWindow,
    RateLimitStatus,
    GuardrailAction,
)

logger = structlog.get_logger(__name__)


class RateLimitConfig(BaseModel):
    """Rate limit configuration."""

    # Token limits
    tokens_per_minute: int = Field(default=100000, gt=0)
    tokens_per_hour: int = Field(default=1000000, gt=0)
    tokens_per_day: int = Field(default=10000000, gt=0)

    # Request limits
    requests_per_minute: int = Field(default=60, gt=0)
    requests_per_hour: int = Field(default=1000, gt=0)
    requests_per_day: int = Field(default=10000, gt=0)

    # Cost limits (USD)
    cost_per_minute: float = Field(default=1.0, gt=0)
    cost_per_hour: float = Field(default=10.0, gt=0)
    cost_per_day: float = Field(default=100.0, gt=0)

    # Burst settings
    burst_tokens: int = Field(default=10000, gt=0)
    burst_requests: int = Field(default=10, gt=0)

    # Behavior
    block_on_limit: bool = Field(default=True)
    queue_on_limit: bool = Field(default=False)
    max_queue_size: int = Field(default=100)
    max_wait_seconds: float = Field(default=60.0)


class UsageRecord(BaseModel):
    """Record of API usage."""

    timestamp: datetime
    tokens: int = 0
    cost: float = 0.0
    user_id: Optional[str] = None
    model: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SlidingWindowCounter:
    """Sliding window rate counter."""

    def __init__(self, window_seconds: float, max_value: int):
        """Initialize counter.

        Args:
            window_seconds: Window duration in seconds
            max_value: Maximum allowed value in window
        """
        self.window_seconds = window_seconds
        self.max_value = max_value
        self._records: List[Tuple[float, int]] = []
        self._lock = asyncio.Lock()

    async def add(self, value: int = 1) -> bool:
        """Add value to counter.

        Args:
            value: Value to add

        Returns:
            True if within limit
        """
        async with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds

            # Remove expired records
            self._records = [(t, v) for t, v in self._records if t > cutoff]

            # Calculate current total
            current_total = sum(v for _, v in self._records)

            # Check if adding would exceed limit
            if current_total + value > self.max_value:
                return False

            # Add record
            self._records.append((now, value))
            return True

    async def get_usage(self) -> Tuple[int, int]:
        """Get current usage.

        Returns:
            Tuple of (used, remaining)
        """
        async with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds
            self._records = [(t, v) for t, v in self._records if t > cutoff]
            used = sum(v for _, v in self._records)
            return used, max(0, self.max_value - used)

    async def reset(self):
        """Reset counter."""
        async with self._lock:
            self._records = []

    async def time_until_available(self, value: int = 1) -> float:
        """Get time until value can be added.

        Args:
            value: Value to add

        Returns:
            Seconds until available (0 if available now)
        """
        async with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds
            self._records = [(t, v) for t, v in self._records if t > cutoff]

            current_total = sum(v for _, v in self._records)
            if current_total + value <= self.max_value:
                return 0.0

            # Find when oldest records will expire to make room
            needed = current_total + value - self.max_value
            freed = 0
            wait_until = now

            for timestamp, record_value in self._records:
                freed += record_value
                wait_until = timestamp + self.window_seconds
                if freed >= needed:
                    break

            return max(0, wait_until - now)


class TokenBucket:
    """Token bucket rate limiter."""

    def __init__(
        self,
        capacity: int,
        refill_rate: float,
        refill_interval: float = 1.0,
    ):
        """Initialize token bucket.

        Args:
            capacity: Maximum tokens
            refill_rate: Tokens added per interval
            refill_interval: Refill interval in seconds
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.refill_interval = refill_interval
        self._tokens = float(capacity)
        self._last_refill = time.time()
        self._lock = asyncio.Lock()

    async def consume(self, tokens: int = 1) -> bool:
        """Try to consume tokens.

        Args:
            tokens: Number of tokens to consume

        Returns:
            True if successful
        """
        async with self._lock:
            self._refill()

            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    async def get_tokens(self) -> float:
        """Get current token count.

        Returns:
            Current tokens
        """
        async with self._lock:
            self._refill()
            return self._tokens

    def _refill(self):
        """Refill tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self._last_refill
        intervals = elapsed / self.refill_interval
        tokens_to_add = intervals * self.refill_rate
        self._tokens = min(self.capacity, self._tokens + tokens_to_add)
        self._last_refill = now

    async def wait_for_tokens(self, tokens: int, max_wait: float = 60.0) -> bool:
        """Wait for tokens to become available.

        Args:
            tokens: Number of tokens needed
            max_wait: Maximum wait time in seconds

        Returns:
            True if tokens acquired
        """
        start_time = time.time()

        while time.time() - start_time < max_wait:
            if await self.consume(tokens):
                return True
            await asyncio.sleep(0.1)

        return False


class RateLimiter:
    """Multi-dimensional rate limiter."""

    def __init__(
        self,
        config: Optional[RateLimitConfig] = None,
    ):
        """Initialize rate limiter.

        Args:
            config: Rate limit configuration
        """
        self.config = config or RateLimitConfig()

        # Per-user limits (sliding window)
        self._user_token_minute: Dict[str, SlidingWindowCounter] = {}
        self._user_token_hour: Dict[str, SlidingWindowCounter] = {}
        self._user_token_day: Dict[str, SlidingWindowCounter] = {}
        self._user_request_minute: Dict[str, SlidingWindowCounter] = {}
        self._user_request_hour: Dict[str, SlidingWindowCounter] = {}
        self._user_request_day: Dict[str, SlidingWindowCounter] = {}
        self._user_cost_minute: Dict[str, SlidingWindowCounter] = {}
        self._user_cost_hour: Dict[str, SlidingWindowCounter] = {}
        self._user_cost_day: Dict[str, SlidingWindowCounter] = {}

        # Global limits (token bucket for burst)
        self._global_token_bucket = TokenBucket(
            capacity=self.config.burst_tokens,
            refill_rate=self.config.tokens_per_minute / 60,
        )
        self._global_request_bucket = TokenBucket(
            capacity=self.config.burst_requests,
            refill_rate=self.config.requests_per_minute / 60,
        )

        # Usage history
        self._usage_history: List[UsageRecord] = []
        self._max_history = 10000

        # Request queue
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=self.config.max_queue_size)
        self._queue_processor_task: Optional[asyncio.Task] = None

    def _get_user_counters(self, user_id: str) -> Dict[str, SlidingWindowCounter]:
        """Get or create counters for user.

        Args:
            user_id: User ID

        Returns:
            Dict of counters
        """
        if user_id not in self._user_token_minute:
            self._user_token_minute[user_id] = SlidingWindowCounter(60, self.config.tokens_per_minute)
            self._user_token_hour[user_id] = SlidingWindowCounter(3600, self.config.tokens_per_hour)
            self._user_token_day[user_id] = SlidingWindowCounter(86400, self.config.tokens_per_day)
            self._user_request_minute[user_id] = SlidingWindowCounter(60, self.config.requests_per_minute)
            self._user_request_hour[user_id] = SlidingWindowCounter(3600, self.config.requests_per_hour)
            self._user_request_day[user_id] = SlidingWindowCounter(86400, self.config.requests_per_day)
            self._user_cost_minute[user_id] = SlidingWindowCounter(60, int(self.config.cost_per_minute * 1000))
            self._user_cost_hour[user_id] = SlidingWindowCounter(3600, int(self.config.cost_per_hour * 1000))
            self._user_cost_day[user_id] = SlidingWindowCounter(86400, int(self.config.cost_per_day * 1000))

        return {
            "token_minute": self._user_token_minute[user_id],
            "token_hour": self._user_token_hour[user_id],
            "token_day": self._user_token_day[user_id],
            "request_minute": self._user_request_minute[user_id],
            "request_hour": self._user_request_hour[user_id],
            "request_day": self._user_request_day[user_id],
            "cost_minute": self._user_cost_minute[user_id],
            "cost_hour": self._user_cost_hour[user_id],
            "cost_day": self._user_cost_day[user_id],
        }

    async def check_limit(
        self,
        tokens: int = 0,
        cost: float = 0.0,
        user_id: str = "default",
    ) -> RateLimitStatus:
        """Check if request is within limits.

        Args:
            tokens: Number of tokens
            cost: Estimated cost
            user_id: User ID

        Returns:
            RateLimitStatus
        """
        counters = self._get_user_counters(user_id)

        # Check all limits
        checks = []

        # Token limits
        if tokens > 0:
            token_used_min, token_rem_min = await counters["token_minute"].get_usage()
            token_used_hour, token_rem_hour = await counters["token_hour"].get_usage()
            token_used_day, token_rem_day = await counters["token_day"].get_usage()

            if tokens > token_rem_min:
                wait = await counters["token_minute"].time_until_available(tokens)
                return RateLimitStatus(
                    allowed=False,
                    tokens_used=token_used_min,
                    tokens_remaining=token_rem_min,
                    wait_seconds=wait,
                    window=RateLimitWindow(
                        window_seconds=60,
                        max_tokens=self.config.tokens_per_minute,
                    ),
                )

            if tokens > token_rem_hour:
                wait = await counters["token_hour"].time_until_available(tokens)
                return RateLimitStatus(
                    allowed=False,
                    tokens_used=token_used_hour,
                    tokens_remaining=token_rem_hour,
                    wait_seconds=wait,
                    window=RateLimitWindow(
                        window_seconds=3600,
                        max_tokens=self.config.tokens_per_hour,
                    ),
                )

        # Request limits
        req_used_min, req_rem_min = await counters["request_minute"].get_usage()
        if req_rem_min < 1:
            wait = await counters["request_minute"].time_until_available(1)
            return RateLimitStatus(
                allowed=False,
                requests_used=req_used_min,
                requests_remaining=req_rem_min,
                wait_seconds=wait,
                window=RateLimitWindow(
                    window_seconds=60,
                    max_requests=self.config.requests_per_minute,
                ),
            )

        # Cost limits
        if cost > 0:
            cost_int = int(cost * 1000)  # Convert to millicents
            cost_used_min, cost_rem_min = await counters["cost_minute"].get_usage()
            if cost_int > cost_rem_min:
                wait = await counters["cost_minute"].time_until_available(cost_int)
                return RateLimitStatus(
                    allowed=False,
                    wait_seconds=wait,
                    window=RateLimitWindow(window_seconds=60),
                )

        # Check global burst limits
        if tokens > 0:
            global_tokens = await self._global_token_bucket.get_tokens()
            if tokens > global_tokens:
                return RateLimitStatus(
                    allowed=False,
                    tokens_remaining=int(global_tokens),
                    wait_seconds=1.0,  # Wait for refill
                )

        return RateLimitStatus(
            allowed=True,
            tokens_remaining=token_rem_min if tokens > 0 else 0,
            requests_remaining=req_rem_min,
            reset_at=datetime.utcnow() + timedelta(seconds=60),
        )

    async def consume(
        self,
        tokens: int = 0,
        cost: float = 0.0,
        user_id: str = "default",
        model: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RateLimitStatus:
        """Consume rate limit quota.

        Args:
            tokens: Number of tokens used
            cost: Cost incurred
            user_id: User ID
            model: Model used
            metadata: Additional metadata

        Returns:
            RateLimitStatus
        """
        # Check limits first
        status = await self.check_limit(tokens, cost, user_id)
        if not status.allowed:
            return status

        counters = self._get_user_counters(user_id)

        # Consume from all counters
        if tokens > 0:
            await counters["token_minute"].add(tokens)
            await counters["token_hour"].add(tokens)
            await counters["token_day"].add(tokens)
            await self._global_token_bucket.consume(min(tokens, self.config.burst_tokens))

        await counters["request_minute"].add(1)
        await counters["request_hour"].add(1)
        await counters["request_day"].add(1)
        await self._global_request_bucket.consume(1)

        if cost > 0:
            cost_int = int(cost * 1000)
            await counters["cost_minute"].add(cost_int)
            await counters["cost_hour"].add(cost_int)
            await counters["cost_day"].add(cost_int)

        # Record usage
        record = UsageRecord(
            timestamp=datetime.utcnow(),
            tokens=tokens,
            cost=cost,
            user_id=user_id,
            model=model,
            metadata=metadata or {},
        )
        self._usage_history.append(record)
        if len(self._usage_history) > self._max_history:
            self._usage_history = self._usage_history[-self._max_history:]

        # Get updated status
        token_used, token_rem = await counters["token_minute"].get_usage()
        req_used, req_rem = await counters["request_minute"].get_usage()

        return RateLimitStatus(
            allowed=True,
            tokens_used=token_used,
            tokens_remaining=token_rem,
            requests_used=req_used,
            requests_remaining=req_rem,
            reset_at=datetime.utcnow() + timedelta(seconds=60),
        )

    async def wait_for_capacity(
        self,
        tokens: int = 0,
        cost: float = 0.0,
        user_id: str = "default",
        max_wait: Optional[float] = None,
    ) -> RateLimitStatus:
        """Wait until capacity is available.

        Args:
            tokens: Number of tokens needed
            cost: Estimated cost
            user_id: User ID
            max_wait: Maximum wait time (None = use config)

        Returns:
            RateLimitStatus after waiting
        """
        max_wait = max_wait or self.config.max_wait_seconds
        start_time = time.time()

        while time.time() - start_time < max_wait:
            status = await self.check_limit(tokens, cost, user_id)
            if status.allowed:
                return status

            # Wait and retry
            wait_time = min(status.wait_seconds, max_wait - (time.time() - start_time))
            if wait_time > 0:
                await asyncio.sleep(min(wait_time, 1.0))
            else:
                break

        return await self.check_limit(tokens, cost, user_id)

    async def reset_user(self, user_id: str):
        """Reset limits for a user.

        Args:
            user_id: User ID
        """
        counters = self._get_user_counters(user_id)
        for counter in counters.values():
            await counter.reset()

    def get_usage_summary(
        self,
        user_id: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Get usage summary.

        Args:
            user_id: Filter by user
            since: Filter by time

        Returns:
            Usage summary
        """
        records = self._usage_history

        if user_id:
            records = [r for r in records if r.user_id == user_id]

        if since:
            records = [r for r in records if r.timestamp >= since]

        total_tokens = sum(r.tokens for r in records)
        total_cost = sum(r.cost for r in records)
        total_requests = len(records)

        return {
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "total_requests": total_requests,
            "records": len(records),
            "period_start": records[0].timestamp if records else None,
            "period_end": records[-1].timestamp if records else None,
        }


class PerModelRateLimiter:
    """Rate limiter with per-model limits."""

    def __init__(
        self,
        default_config: Optional[RateLimitConfig] = None,
        model_configs: Optional[Dict[str, RateLimitConfig]] = None,
    ):
        """Initialize per-model rate limiter.

        Args:
            default_config: Default rate limit config
            model_configs: Per-model configurations
        """
        self.default_config = default_config or RateLimitConfig()
        self.model_configs = model_configs or {}
        self._limiters: Dict[str, RateLimiter] = {}

    def _get_limiter(self, model: str) -> RateLimiter:
        """Get rate limiter for model.

        Args:
            model: Model name

        Returns:
            RateLimiter
        """
        if model not in self._limiters:
            config = self.model_configs.get(model, self.default_config)
            self._limiters[model] = RateLimiter(config)
        return self._limiters[model]

    async def check_limit(
        self,
        model: str,
        tokens: int = 0,
        cost: float = 0.0,
        user_id: str = "default",
    ) -> RateLimitStatus:
        """Check limit for model.

        Args:
            model: Model name
            tokens: Number of tokens
            cost: Estimated cost
            user_id: User ID

        Returns:
            RateLimitStatus
        """
        limiter = self._get_limiter(model)
        return await limiter.check_limit(tokens, cost, user_id)

    async def consume(
        self,
        model: str,
        tokens: int = 0,
        cost: float = 0.0,
        user_id: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RateLimitStatus:
        """Consume quota for model.

        Args:
            model: Model name
            tokens: Number of tokens
            cost: Cost incurred
            user_id: User ID
            metadata: Additional metadata

        Returns:
            RateLimitStatus
        """
        limiter = self._get_limiter(model)
        return await limiter.consume(tokens, cost, user_id, model, metadata)


# Global rate limiter
_default_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter(config: Optional[RateLimitConfig] = None) -> RateLimiter:
    """Get or create the default rate limiter.

    Args:
        config: Rate limit configuration

    Returns:
        RateLimiter instance
    """
    global _default_rate_limiter
    if _default_rate_limiter is None:
        _default_rate_limiter = RateLimiter(config)
    return _default_rate_limiter


async def check_rate_limit(
    tokens: int = 0,
    cost: float = 0.0,
    user_id: str = "default",
) -> RateLimitStatus:
    """Convenience function to check rate limit.

    Args:
        tokens: Number of tokens
        cost: Estimated cost
        user_id: User ID

    Returns:
        RateLimitStatus
    """
    limiter = get_rate_limiter()
    return await limiter.check_limit(tokens, cost, user_id)


async def consume_rate_limit(
    tokens: int = 0,
    cost: float = 0.0,
    user_id: str = "default",
    model: Optional[str] = None,
) -> RateLimitStatus:
    """Convenience function to consume rate limit.

    Args:
        tokens: Number of tokens
        cost: Cost incurred
        user_id: User ID
        model: Model used

    Returns:
        RateLimitStatus
    """
    limiter = get_rate_limiter()
    return await limiter.consume(tokens, cost, user_id, model)


def reset_rate_limiter() -> None:
    """Reset the global rate limiter for test isolation."""
    global _default_rate_limiter
    _default_rate_limiter = None
