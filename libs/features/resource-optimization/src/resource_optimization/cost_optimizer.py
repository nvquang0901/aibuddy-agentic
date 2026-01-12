"""Cost Optimizer - Budget enforcement, cost-aware routing."""

import asyncio
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import structlog

from resource_optimization.models import (
    CostBudget,
    ProviderCost,
    CostRecord,
    CostSummary,
)

logger = structlog.get_logger(__name__)


# Default pricing table (per 1K tokens)
DEFAULT_PRICING: Dict[str, Dict[str, ProviderCost]] = {
    "openai": {
        "gpt-4o": ProviderCost(
            provider="openai",
            model="gpt-4o",
            input_cost_per_1k_tokens=0.005,
            output_cost_per_1k_tokens=0.015,
        ),
        "gpt-4o-mini": ProviderCost(
            provider="openai",
            model="gpt-4o-mini",
            input_cost_per_1k_tokens=0.00015,
            output_cost_per_1k_tokens=0.0006,
        ),
        "gpt-4-turbo": ProviderCost(
            provider="openai",
            model="gpt-4-turbo",
            input_cost_per_1k_tokens=0.01,
            output_cost_per_1k_tokens=0.03,
        ),
        "gpt-3.5-turbo": ProviderCost(
            provider="openai",
            model="gpt-3.5-turbo",
            input_cost_per_1k_tokens=0.0005,
            output_cost_per_1k_tokens=0.0015,
        ),
    },
    "anthropic": {
        "claude-3-5-sonnet-20241022": ProviderCost(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022",
            input_cost_per_1k_tokens=0.003,
            output_cost_per_1k_tokens=0.015,
        ),
        "claude-3-5-haiku-20241022": ProviderCost(
            provider="anthropic",
            model="claude-3-5-haiku-20241022",
            input_cost_per_1k_tokens=0.001,
            output_cost_per_1k_tokens=0.005,
        ),
        "claude-3-opus-20240229": ProviderCost(
            provider="anthropic",
            model="claude-3-opus-20240229",
            input_cost_per_1k_tokens=0.015,
            output_cost_per_1k_tokens=0.075,
        ),
    },
    "google": {
        "gemini-1.5-pro": ProviderCost(
            provider="google",
            model="gemini-1.5-pro",
            input_cost_per_1k_tokens=0.00125,
            output_cost_per_1k_tokens=0.005,
        ),
        "gemini-1.5-flash": ProviderCost(
            provider="google",
            model="gemini-1.5-flash",
            input_cost_per_1k_tokens=0.000075,
            output_cost_per_1k_tokens=0.0003,
        ),
    },
}


class CostTracker:
    """Tracks costs across providers and models."""

    def __init__(self, pricing: Optional[Dict[str, Dict[str, ProviderCost]]] = None):
        """Initialize cost tracker.

        Args:
            pricing: Pricing table
        """
        self._pricing = pricing or DEFAULT_PRICING
        self._records: List[CostRecord] = []
        self._max_records = 100000

        # Aggregated costs
        self._daily_costs: Dict[str, float] = defaultdict(float)
        self._weekly_costs: Dict[str, float] = defaultdict(float)
        self._monthly_costs: Dict[str, float] = defaultdict(float)

        # Listeners
        self._listeners: List[Callable] = []

    def get_pricing(self, provider: str, model: str) -> Optional[ProviderCost]:
        """Get pricing for provider/model.

        Args:
            provider: Provider name
            model: Model name

        Returns:
            ProviderCost or None
        """
        provider_pricing = self._pricing.get(provider.lower(), {})
        return provider_pricing.get(model)

    def set_pricing(self, cost: ProviderCost):
        """Set pricing for a model.

        Args:
            cost: ProviderCost configuration
        """
        if cost.provider not in self._pricing:
            self._pricing[cost.provider] = {}
        self._pricing[cost.provider][cost.model] = cost

    def calculate_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate cost for a request.

        Args:
            provider: Provider name
            model: Model name
            input_tokens: Input token count
            output_tokens: Output token count

        Returns:
            Cost in USD
        """
        pricing = self.get_pricing(provider, model)
        if not pricing:
            logger.warning(f"No pricing for {provider}/{model}")
            return 0.0

        input_cost = (input_tokens / 1000) * pricing.input_cost_per_1k_tokens
        output_cost = (output_tokens / 1000) * pricing.output_cost_per_1k_tokens
        return input_cost + output_cost + pricing.request_cost

    async def record(
        self,
        provider: str,
        model: str,
        operation: str,
        input_tokens: int,
        output_tokens: int,
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostRecord:
        """Record a cost.

        Args:
            provider: Provider name
            model: Model name
            operation: Operation type
            input_tokens: Input tokens
            output_tokens: Output tokens
            request_id: Request ID
            user_id: User ID
            metadata: Additional metadata

        Returns:
            CostRecord
        """
        cost = self.calculate_cost(provider, model, input_tokens, output_tokens)

        record = CostRecord(
            provider=provider,
            model=model,
            operation=operation,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            request_id=request_id,
            user_id=user_id,
            metadata=metadata or {},
        )

        self._records.append(record)
        if len(self._records) > self._max_records:
            self._records = self._records[-self._max_records:]

        # Update aggregations
        date_key = record.timestamp.strftime("%Y-%m-%d")
        week_key = record.timestamp.strftime("%Y-W%W")
        month_key = record.timestamp.strftime("%Y-%m")

        self._daily_costs[date_key] += cost
        self._weekly_costs[week_key] += cost
        self._monthly_costs[month_key] += cost

        # Notify listeners
        await self._notify_listeners(record)

        return record

    def get_summary(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> CostSummary:
        """Get cost summary for a period.

        Args:
            start_date: Start date
            end_date: End date
            provider: Filter by provider
            model: Filter by model
            user_id: Filter by user

        Returns:
            CostSummary
        """
        end_date = end_date or datetime.utcnow()
        start_date = start_date or (end_date - timedelta(days=30))

        records = [
            r for r in self._records
            if start_date <= r.timestamp <= end_date
        ]

        if provider:
            records = [r for r in records if r.provider == provider]
        if model:
            records = [r for r in records if r.model == model]
        if user_id:
            records = [r for r in records if r.user_id == user_id]

        summary = CostSummary(
            period_start=start_date,
            period_end=end_date,
            total_cost_usd=sum(r.cost_usd for r in records),
            total_requests=len(records),
            total_input_tokens=sum(r.input_tokens for r in records),
            total_output_tokens=sum(r.output_tokens for r in records),
        )

        # Group by provider
        for r in records:
            summary.by_provider[r.provider] = (
                summary.by_provider.get(r.provider, 0) + r.cost_usd
            )
            summary.by_model[r.model] = (
                summary.by_model.get(r.model, 0) + r.cost_usd
            )
            if r.user_id:
                summary.by_user[r.user_id] = (
                    summary.by_user.get(r.user_id, 0) + r.cost_usd
                )

        return summary

    def get_daily_cost(self, date: Optional[datetime] = None) -> float:
        """Get cost for a specific day.

        Args:
            date: Date (default: today)

        Returns:
            Cost in USD
        """
        date = date or datetime.utcnow()
        date_key = date.strftime("%Y-%m-%d")
        return self._daily_costs.get(date_key, 0.0)

    def get_weekly_cost(self, date: Optional[datetime] = None) -> float:
        """Get cost for a specific week.

        Args:
            date: Date in the week

        Returns:
            Cost in USD
        """
        date = date or datetime.utcnow()
        week_key = date.strftime("%Y-W%W")
        return self._weekly_costs.get(week_key, 0.0)

    def get_monthly_cost(self, date: Optional[datetime] = None) -> float:
        """Get cost for a specific month.

        Args:
            date: Date in the month

        Returns:
            Cost in USD
        """
        date = date or datetime.utcnow()
        month_key = date.strftime("%Y-%m")
        return self._monthly_costs.get(month_key, 0.0)

    def on_record(self, callback: Callable):
        """Register cost record listener.

        Args:
            callback: Callback function(record)
        """
        self._listeners.append(callback)

    async def _notify_listeners(self, record: CostRecord):
        """Notify cost listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(record)
                else:
                    listener(record)
            except Exception as e:
                logger.error(f"Cost listener error: {e}")


class BudgetManager:
    """Manages cost budgets and enforces limits."""

    def __init__(self, tracker: Optional[CostTracker] = None):
        """Initialize budget manager.

        Args:
            tracker: Cost tracker
        """
        self._tracker = tracker or CostTracker()
        self._budgets: Dict[str, CostBudget] = {}
        self._alert_callbacks: List[Callable] = []

        # Register with tracker
        self._tracker.on_record(self._on_cost_record)

    def add_budget(self, budget: CostBudget):
        """Add a budget.

        Args:
            budget: Budget configuration
        """
        self._budgets[budget.id] = budget
        logger.info(
            f"Budget added: {budget.name}",
            daily=budget.daily_limit_usd,
            weekly=budget.weekly_limit_usd,
            monthly=budget.monthly_limit_usd,
        )

    def remove_budget(self, budget_id: str):
        """Remove a budget.

        Args:
            budget_id: Budget ID
        """
        self._budgets.pop(budget_id, None)

    def get_budget(self, budget_id: str) -> Optional[CostBudget]:
        """Get a budget.

        Args:
            budget_id: Budget ID

        Returns:
            CostBudget or None
        """
        return self._budgets.get(budget_id)

    def get_budgets(self) -> List[CostBudget]:
        """Get all budgets.

        Returns:
            List of budgets
        """
        return list(self._budgets.values())

    async def check_budget(
        self,
        budget_id: str,
        additional_cost: float = 0.0,
    ) -> Tuple[bool, Optional[str]]:
        """Check if within budget.

        Args:
            budget_id: Budget ID
            additional_cost: Additional cost to check

        Returns:
            (is_allowed, reason)
        """
        budget = self._budgets.get(budget_id)
        if not budget:
            return True, None

        # Update current costs
        budget.current_daily_usd = self._tracker.get_daily_cost()
        budget.current_weekly_usd = self._tracker.get_weekly_cost()
        budget.current_monthly_usd = self._tracker.get_monthly_cost()

        # Check daily limit
        if budget.daily_limit_usd:
            if budget.current_daily_usd + additional_cost > budget.daily_limit_usd:
                if budget.hard_limit:
                    return False, f"Daily budget exceeded: ${budget.current_daily_usd:.2f} / ${budget.daily_limit_usd:.2f}"
                else:
                    await self._send_alert(budget, "daily", budget.current_daily_usd, budget.daily_limit_usd)

        # Check weekly limit
        if budget.weekly_limit_usd:
            if budget.current_weekly_usd + additional_cost > budget.weekly_limit_usd:
                if budget.hard_limit:
                    return False, f"Weekly budget exceeded: ${budget.current_weekly_usd:.2f} / ${budget.weekly_limit_usd:.2f}"
                else:
                    await self._send_alert(budget, "weekly", budget.current_weekly_usd, budget.weekly_limit_usd)

        # Check monthly limit
        if budget.monthly_limit_usd:
            if budget.current_monthly_usd + additional_cost > budget.monthly_limit_usd:
                if budget.hard_limit:
                    return False, f"Monthly budget exceeded: ${budget.current_monthly_usd:.2f} / ${budget.monthly_limit_usd:.2f}"
                else:
                    await self._send_alert(budget, "monthly", budget.current_monthly_usd, budget.monthly_limit_usd)

        return True, None

    async def _on_cost_record(self, record: CostRecord):
        """Handle new cost record.

        Args:
            record: Cost record
        """
        for budget in self._budgets.values():
            # Check alert thresholds
            await self._check_alert_threshold(budget)

    async def _check_alert_threshold(self, budget: CostBudget):
        """Check if alert threshold is reached.

        Args:
            budget: Budget to check
        """
        if budget.daily_limit_usd:
            daily = self._tracker.get_daily_cost()
            threshold = budget.daily_limit_usd * (budget.alert_threshold_percent / 100)
            if daily >= threshold:
                await self._send_alert(budget, "daily", daily, budget.daily_limit_usd)

        if budget.weekly_limit_usd:
            weekly = self._tracker.get_weekly_cost()
            threshold = budget.weekly_limit_usd * (budget.alert_threshold_percent / 100)
            if weekly >= threshold:
                await self._send_alert(budget, "weekly", weekly, budget.weekly_limit_usd)

        if budget.monthly_limit_usd:
            monthly = self._tracker.get_monthly_cost()
            threshold = budget.monthly_limit_usd * (budget.alert_threshold_percent / 100)
            if monthly >= threshold:
                await self._send_alert(budget, "monthly", monthly, budget.monthly_limit_usd)

    async def _send_alert(
        self,
        budget: CostBudget,
        period: str,
        current: float,
        limit: float,
    ):
        """Send budget alert.

        Args:
            budget: Budget
            period: Period type
            current: Current cost
            limit: Budget limit
        """
        percent = (current / limit) * 100
        message = f"Budget alert: {budget.name} {period} cost is {percent:.1f}% (${current:.2f} / ${limit:.2f})"

        logger.warning(message)

        for callback in self._alert_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(budget, period, current, limit)
                else:
                    callback(budget, period, current, limit)
            except Exception as e:
                logger.error(f"Budget alert callback error: {e}")

    def on_alert(self, callback: Callable):
        """Register budget alert callback.

        Args:
            callback: Callback function(budget, period, current, limit)
        """
        self._alert_callbacks.append(callback)


class CostAwareRouter:
    """Routes requests to providers based on cost optimization."""

    def __init__(
        self,
        tracker: Optional[CostTracker] = None,
        budget_manager: Optional[BudgetManager] = None,
    ):
        """Initialize cost-aware router.

        Args:
            tracker: Cost tracker
            budget_manager: Budget manager
        """
        self._tracker = tracker or CostTracker()
        self._budget = budget_manager or BudgetManager(self._tracker)

        # Provider priorities (lower = preferred)
        self._priorities: Dict[str, int] = {}

        # Provider availability
        self._available: Dict[str, bool] = defaultdict(lambda: True)

        # Quality scores (0-1)
        self._quality_scores: Dict[str, float] = {}

    def set_priority(self, provider: str, priority: int):
        """Set provider priority.

        Args:
            provider: Provider name
            priority: Priority (lower = preferred)
        """
        self._priorities[provider] = priority

    def set_available(self, provider: str, available: bool):
        """Set provider availability.

        Args:
            provider: Provider name
            available: Is available
        """
        self._available[provider] = available

    def set_quality_score(self, provider: str, model: str, score: float):
        """Set quality score for a model.

        Args:
            provider: Provider name
            model: Model name
            score: Quality score (0-1)
        """
        self._quality_scores[f"{provider}/{model}"] = score

    def get_cheapest_model(
        self,
        capability: str = "chat",
        min_quality: float = 0.0,
    ) -> Optional[Tuple[str, str, ProviderCost]]:
        """Get the cheapest available model.

        Args:
            capability: Required capability
            min_quality: Minimum quality score

        Returns:
            (provider, model, cost) or None
        """
        candidates = []

        for provider, models in self._tracker._pricing.items():
            if not self._available.get(provider, True):
                continue

            for model, cost in models.items():
                key = f"{provider}/{model}"
                quality = self._quality_scores.get(key, 0.5)

                if quality < min_quality:
                    continue

                # Calculate effective cost
                avg_cost = (cost.input_cost_per_1k_tokens + cost.output_cost_per_1k_tokens) / 2
                candidates.append((provider, model, cost, avg_cost))

        if not candidates:
            return None

        # Sort by cost
        candidates.sort(key=lambda x: x[3])
        return candidates[0][:3]

    def get_best_value_model(
        self,
        budget_per_request: float,
        min_quality: float = 0.5,
    ) -> Optional[Tuple[str, str, ProviderCost]]:
        """Get the best value model within budget.

        Args:
            budget_per_request: Max cost per request
            min_quality: Minimum quality score

        Returns:
            (provider, model, cost) or None
        """
        candidates = []

        for provider, models in self._tracker._pricing.items():
            if not self._available.get(provider, True):
                continue

            for model, cost in models.items():
                key = f"{provider}/{model}"
                quality = self._quality_scores.get(key, 0.5)

                if quality < min_quality:
                    continue

                # Estimate cost for average request (1K tokens)
                avg_cost = cost.input_cost_per_1k_tokens + cost.output_cost_per_1k_tokens
                if avg_cost > budget_per_request:
                    continue

                # Calculate value = quality / cost
                value = quality / avg_cost if avg_cost > 0 else 0
                candidates.append((provider, model, cost, value))

        if not candidates:
            return None

        # Sort by value (descending)
        candidates.sort(key=lambda x: x[3], reverse=True)
        return candidates[0][:3]

    async def select_model(
        self,
        budget_id: Optional[str] = None,
        estimated_input_tokens: int = 1000,
        estimated_output_tokens: int = 500,
        min_quality: float = 0.5,
        preferred_provider: Optional[str] = None,
    ) -> Optional[Tuple[str, str]]:
        """Select optimal model based on budget and requirements.

        Args:
            budget_id: Budget to check
            estimated_input_tokens: Estimated input tokens
            estimated_output_tokens: Estimated output tokens
            min_quality: Minimum quality score
            preferred_provider: Preferred provider

        Returns:
            (provider, model) or None
        """
        candidates = []

        for provider, models in self._tracker._pricing.items():
            if not self._available.get(provider, True):
                continue

            for model, cost in models.items():
                key = f"{provider}/{model}"
                quality = self._quality_scores.get(key, 0.5)

                if quality < min_quality:
                    continue

                # Calculate estimated cost
                estimated_cost = self._tracker.calculate_cost(
                    provider, model, estimated_input_tokens, estimated_output_tokens
                )

                # Check budget
                if budget_id:
                    allowed, _ = await self._budget.check_budget(budget_id, estimated_cost)
                    if not allowed:
                        continue

                # Calculate score
                priority = self._priorities.get(provider, 50)
                is_preferred = 1 if provider == preferred_provider else 0

                # Score: prefer quality, then preference, then lower priority, then lower cost
                score = (
                    quality * 100 +
                    is_preferred * 50 +
                    (100 - priority) +
                    (1 / (estimated_cost + 0.001))
                )

                candidates.append((provider, model, score))

        if not candidates:
            return None

        # Sort by score (descending)
        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates[0][:2]


class CostOptimizer:
    """High-level cost optimization interface."""

    def __init__(self):
        """Initialize cost optimizer."""
        self.tracker = CostTracker()
        self.budget_manager = BudgetManager(self.tracker)
        self.router = CostAwareRouter(self.tracker, self.budget_manager)

    async def record_usage(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        operation: str = "chat",
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> CostRecord:
        """Record usage and cost.

        Args:
            provider: Provider name
            model: Model name
            input_tokens: Input tokens
            output_tokens: Output tokens
            operation: Operation type
            request_id: Request ID
            user_id: User ID

        Returns:
            CostRecord
        """
        return await self.tracker.record(
            provider=provider,
            model=model,
            operation=operation,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            request_id=request_id,
            user_id=user_id,
        )

    def add_budget(
        self,
        name: str,
        daily_limit: Optional[float] = None,
        weekly_limit: Optional[float] = None,
        monthly_limit: Optional[float] = None,
        hard_limit: bool = False,
    ) -> CostBudget:
        """Add a budget.

        Args:
            name: Budget name
            daily_limit: Daily limit in USD
            weekly_limit: Weekly limit in USD
            monthly_limit: Monthly limit in USD
            hard_limit: Enforce hard limit

        Returns:
            CostBudget
        """
        budget = CostBudget(
            name=name,
            daily_limit_usd=daily_limit,
            weekly_limit_usd=weekly_limit,
            monthly_limit_usd=monthly_limit,
            hard_limit=hard_limit,
        )
        self.budget_manager.add_budget(budget)
        return budget

    async def select_model(
        self,
        budget_id: Optional[str] = None,
        min_quality: float = 0.5,
        estimated_tokens: int = 1500,
    ) -> Optional[Tuple[str, str]]:
        """Select optimal model.

        Args:
            budget_id: Budget ID
            min_quality: Minimum quality
            estimated_tokens: Estimated total tokens

        Returns:
            (provider, model) or None
        """
        return await self.router.select_model(
            budget_id=budget_id,
            estimated_input_tokens=int(estimated_tokens * 0.7),
            estimated_output_tokens=int(estimated_tokens * 0.3),
            min_quality=min_quality,
        )

    def get_cost_summary(
        self,
        days: int = 30,
    ) -> CostSummary:
        """Get cost summary.

        Args:
            days: Number of days

        Returns:
            CostSummary
        """
        return self.tracker.get_summary(
            start_date=datetime.utcnow() - timedelta(days=days),
        )


# Global cost optimizer
_default_optimizer: Optional[CostOptimizer] = None


def get_cost_optimizer() -> CostOptimizer:
    """Get the global cost optimizer.

    Returns:
        CostOptimizer instance
    """
    global _default_optimizer
    if _default_optimizer is None:
        _default_optimizer = CostOptimizer()
    return _default_optimizer


def reset_cost_optimizer() -> None:
    """Reset the global cost optimizer for test isolation."""
    global _default_optimizer
    _default_optimizer = None
