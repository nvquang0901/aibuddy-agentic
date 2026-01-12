"""LLM usage tracking and pricing."""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from collections import defaultdict


# Pricing per 1M tokens (USD)
PRICING = {
    # OpenAI
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    "gpt-4-turbo-preview": {"input": 10.0, "output": 30.0},
    "gpt-4o": {"input": 5.0, "output": 15.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "gpt-4": {"input": 30.0, "output": 60.0},
    "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},

    # Anthropic
    "claude-3-opus": {"input": 15.0, "output": 75.0},
    "claude-3-sonnet": {"input": 3.0, "output": 15.0},
    "claude-3-haiku": {"input": 0.25, "output": 1.25},
    "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},

    # Ollama (free local)
    "llama3:8b": {"input": 0.0, "output": 0.0},
    "llama3:70b": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
    "mixtral": {"input": 0.0, "output": 0.0},
}


class UsageRecord(BaseModel):
    """Single usage record."""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class UsageSummary(BaseModel):
    """Usage summary for a period."""
    period_start: datetime
    period_end: datetime
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    by_provider: Dict[str, Dict] = Field(default_factory=dict)
    by_model: Dict[str, Dict] = Field(default_factory=dict)


class UsageTracker:
    """Track LLM usage and costs."""

    def __init__(self):
        self._records: List[UsageRecord] = []
        self._by_provider: Dict[str, List[UsageRecord]] = defaultdict(list)
        self._by_model: Dict[str, List[UsageRecord]] = defaultdict(list)

    def record(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float = 0.0,
    ) -> UsageRecord:
        """Record a usage entry."""
        cost = self.calculate_cost(model, prompt_tokens, completion_tokens)

        record = UsageRecord(
            provider=provider,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
        )

        self._records.append(record)
        self._by_provider[provider].append(record)
        self._by_model[model].append(record)

        return record

    @staticmethod
    def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost for token usage."""
        # Try exact match first
        pricing = PRICING.get(model)

        # If not found, try to match by family
        if not pricing:
            for key in PRICING:
                if key in model.lower():
                    pricing = PRICING[key]
                    break

        if not pricing:
            return 0.0

        input_cost = (prompt_tokens / 1_000_000) * pricing.get("input", 0)
        output_cost = (completion_tokens / 1_000_000) * pricing.get("output", 0)
        return input_cost + output_cost

    def get_summary(
        self,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> UsageSummary:
        """Get usage summary for a period."""
        now = datetime.utcnow()
        since = since or (now - timedelta(days=30))
        until = until or now

        records = [
            r for r in self._records
            if since <= r.timestamp <= until
        ]

        if not records:
            return UsageSummary(period_start=since, period_end=until)

        # Aggregate by provider
        by_provider = defaultdict(lambda: {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        })

        # Aggregate by model
        by_model = defaultdict(lambda: {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        })

        total_latency = 0.0
        for r in records:
            by_provider[r.provider]["requests"] += 1
            by_provider[r.provider]["prompt_tokens"] += r.prompt_tokens
            by_provider[r.provider]["completion_tokens"] += r.completion_tokens
            by_provider[r.provider]["total_tokens"] += r.total_tokens
            by_provider[r.provider]["cost_usd"] += r.cost_usd

            by_model[r.model]["requests"] += 1
            by_model[r.model]["prompt_tokens"] += r.prompt_tokens
            by_model[r.model]["completion_tokens"] += r.completion_tokens
            by_model[r.model]["total_tokens"] += r.total_tokens
            by_model[r.model]["cost_usd"] += r.cost_usd

            total_latency += r.latency_ms

        return UsageSummary(
            period_start=since,
            period_end=until,
            total_requests=len(records),
            total_prompt_tokens=sum(r.prompt_tokens for r in records),
            total_completion_tokens=sum(r.completion_tokens for r in records),
            total_tokens=sum(r.total_tokens for r in records),
            total_cost_usd=sum(r.cost_usd for r in records),
            avg_latency_ms=total_latency / len(records) if records else 0.0,
            by_provider=dict(by_provider),
            by_model=dict(by_model),
        )

    def get_recent_records(self, limit: int = 100) -> List[UsageRecord]:
        """Get recent usage records."""
        return self._records[-limit:]

    def clear(self) -> None:
        """Clear all records."""
        self._records.clear()
        self._by_provider.clear()
        self._by_model.clear()
