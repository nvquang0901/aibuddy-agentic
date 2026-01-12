"""
Meta-Reasoning

Strategy selection, reasoning about reasoning, and adaptive
strategy switching based on problem characteristics.
"""

import random
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable

import structlog

from .models import (
    MetaDecision,
    MetaReasoningConfig,
    ProblemCharacteristics,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
    StrategyPerformance,
)

logger = structlog.get_logger()


# =============================================================================
# Problem Analyzer
# =============================================================================


class ProblemAnalyzer:
    """Analyze problem characteristics for strategy selection."""

    def __init__(self):
        self._keywords: dict[str, list[str]] = {
            "complexity_high": ["complex", "difficult", "challenging", "intricate"],
            "creativity": ["creative", "novel", "innovative", "design", "brainstorm"],
            "precision": ["exact", "precise", "accurate", "calculate", "compute"],
            "structure": ["pattern", "structure", "format", "template"],
            "time_sensitive": ["urgent", "quick", "fast", "immediately", "asap"],
            "explanation": ["explain", "why", "how", "describe", "justify"],
        }

    def analyze(self, problem: str) -> ProblemCharacteristics:
        """Analyze a problem and extract characteristics."""
        problem_lower = problem.lower()

        # Check keywords
        complexity = 0.5
        if any(kw in problem_lower for kw in self._keywords["complexity_high"]):
            complexity = 0.8
        if len(problem.split()) > 50:
            complexity = min(1.0, complexity + 0.2)

        requires_creativity = any(
            kw in problem_lower for kw in self._keywords["creativity"]
        )

        needs_precision = any(
            kw in problem_lower for kw in self._keywords["precision"]
        )

        has_known_structure = any(
            kw in problem_lower for kw in self._keywords["structure"]
        )

        time_sensitive = any(
            kw in problem_lower for kw in self._keywords["time_sensitive"]
        )

        requires_explanation = any(
            kw in problem_lower for kw in self._keywords["explanation"]
        )

        # Detect domain
        domain = self._detect_domain(problem_lower)

        return ProblemCharacteristics(
            complexity=complexity,
            requires_creativity=requires_creativity,
            has_known_structure=has_known_structure,
            needs_precision=needs_precision,
            time_sensitive=time_sensitive,
            requires_explanation=requires_explanation,
            domain=domain,
            features={
                "word_count": len(problem.split()),
                "has_question_mark": "?" in problem,
                "has_numbers": any(c.isdigit() for c in problem),
            },
        )

    def _detect_domain(self, problem: str) -> str | None:
        """Detect problem domain."""
        domain_keywords = {
            "math": ["calculate", "equation", "number", "sum", "multiply"],
            "logic": ["if", "then", "implies", "therefore", "conclude"],
            "code": ["function", "code", "program", "algorithm", "implement"],
            "science": ["experiment", "hypothesis", "observe", "theory"],
            "language": ["write", "describe", "explain", "summarize"],
        }

        for domain, keywords in domain_keywords.items():
            if any(kw in problem for kw in keywords):
                return domain

        return None


# =============================================================================
# Strategy Selector
# =============================================================================


class StrategySelector:
    """Select appropriate reasoning strategy based on problem characteristics."""

    def __init__(self, config: MetaReasoningConfig | None = None):
        self.config = config or MetaReasoningConfig()
        self._performance_history: dict[ReasoningStrategy, StrategyPerformance] = {}
        self._domain_strategies: dict[str, ReasoningStrategy] = {
            "math": ReasoningStrategy.CHAIN_OF_THOUGHT,
            "logic": ReasoningStrategy.DEDUCTIVE,
            "code": ReasoningStrategy.DECOMPOSITION,
            "science": ReasoningStrategy.CAUSAL,
        }

        # Initialize performance tracking
        for strategy in ReasoningStrategy:
            self._performance_history[strategy] = StrategyPerformance(
                strategy=strategy,
                success_rate=0.5,  # Prior
                avg_time=1.0,
                avg_quality=0.5,
                usage_count=0,
            )

    def select(
        self,
        characteristics: ProblemCharacteristics,
    ) -> MetaDecision:
        """Select the best strategy for given characteristics."""
        scores: dict[ReasoningStrategy, float] = {}

        for strategy in ReasoningStrategy:
            score = self._score_strategy(strategy, characteristics)
            scores[strategy] = score

        # Exploration vs exploitation
        if random.random() < self.config.exploration_rate:
            # Explore: random selection
            selected = random.choice(list(ReasoningStrategy))
            alternatives = sorted(
                scores.keys(),
                key=lambda s: -scores[s]
            )[:3]
        else:
            # Exploit: best strategy
            selected = max(scores.keys(), key=lambda s: scores[s])
            alternatives = sorted(
                [s for s in scores.keys() if s != selected],
                key=lambda s: -scores[s]
            )[:3]

        return MetaDecision(
            decision_id=str(uuid.uuid4()),
            selected_strategy=selected,
            alternatives=alternatives,
            confidence=scores[selected],
            rationale=self._get_rationale(selected, characteristics),
            problem_features=characteristics,
        )

    def _score_strategy(
        self,
        strategy: ReasoningStrategy,
        characteristics: ProblemCharacteristics,
    ) -> float:
        """Score a strategy for given characteristics."""
        score = 0.5  # Base score

        # Domain matching
        if characteristics.domain:
            preferred = self._domain_strategies.get(characteristics.domain)
            if preferred == strategy:
                score += 0.2

        # Characteristic matching
        if characteristics.requires_creativity:
            if strategy == ReasoningStrategy.TREE_OF_THOUGHTS:
                score += 0.2
            elif strategy == ReasoningStrategy.ANALOGICAL:
                score += 0.15

        if characteristics.complexity > 0.7:
            if strategy in [ReasoningStrategy.DECOMPOSITION, ReasoningStrategy.TREE_OF_THOUGHTS]:
                score += 0.2

        if characteristics.needs_precision:
            if strategy in [ReasoningStrategy.DEDUCTIVE, ReasoningStrategy.SELF_CONSISTENCY]:
                score += 0.2

        if characteristics.has_known_structure:
            if strategy in [ReasoningStrategy.DEDUCTIVE, ReasoningStrategy.INDUCTIVE]:
                score += 0.15

        if characteristics.time_sensitive:
            if strategy == ReasoningStrategy.DIRECT:
                score += 0.3
            if strategy == ReasoningStrategy.TREE_OF_THOUGHTS:
                score -= 0.2  # Too slow

        if characteristics.requires_explanation:
            if strategy in [ReasoningStrategy.CAUSAL, ReasoningStrategy.COUNTERFACTUAL]:
                score += 0.2

        # Historical performance
        perf = self._performance_history.get(strategy)
        if perf and perf.usage_count > 0:
            history_score = (
                perf.success_rate * 0.5 +
                perf.avg_quality * 0.3 +
                (1.0 / (1.0 + perf.avg_time)) * 0.2
            )
            score = (
                score * (1 - self.config.history_weight) +
                history_score * self.config.history_weight
            )

        return min(1.0, max(0.0, score))

    def _get_rationale(
        self,
        strategy: ReasoningStrategy,
        characteristics: ProblemCharacteristics,
    ) -> str:
        """Generate rationale for strategy selection."""
        reasons = []

        if characteristics.complexity > 0.7:
            reasons.append("high complexity requires systematic approach")

        if characteristics.requires_creativity:
            reasons.append("creativity needed for novel solutions")

        if characteristics.domain:
            reasons.append(f"domain '{characteristics.domain}' expertise")

        if not reasons:
            reasons.append("general-purpose reasoning appropriate")

        return f"Selected {strategy.value} because: {'; '.join(reasons)}"

    def update_performance(
        self,
        strategy: ReasoningStrategy,
        success: bool,
        quality: float,
        time_seconds: float,
    ) -> None:
        """Update performance metrics for a strategy."""
        if not self.config.enable_learning:
            return

        perf = self._performance_history[strategy]

        # Update running averages
        n = perf.usage_count + 1
        perf.success_rate = (
            (perf.success_rate * perf.usage_count + (1.0 if success else 0.0)) / n
        )
        perf.avg_quality = (perf.avg_quality * perf.usage_count + quality) / n
        perf.avg_time = (perf.avg_time * perf.usage_count + time_seconds) / n
        perf.usage_count = n
        perf.last_used = datetime.now()

        logger.debug(
            "strategy_performance_updated",
            strategy=strategy.value,
            success_rate=perf.success_rate,
            usage_count=n,
        )


# =============================================================================
# Strategy Executor
# =============================================================================


class StrategyExecutor:
    """Execute reasoning strategies."""

    def __init__(self):
        self._executors: dict[ReasoningStrategy, Callable[[str], ReasoningResult]] = {}

    def register(
        self,
        strategy: ReasoningStrategy,
        executor: Callable[[str], ReasoningResult],
    ) -> None:
        """Register an executor for a strategy."""
        self._executors[strategy] = executor

    async def execute(
        self,
        strategy: ReasoningStrategy,
        problem: str,
    ) -> ReasoningResult:
        """Execute a strategy on a problem."""
        executor = self._executors.get(strategy)

        if executor is None:
            # Default execution
            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=problem,
                solution=f"[{strategy.value}] Solution placeholder",
                strategy_used=strategy,
                confidence=0.5,
                reasoning_trace=[f"Applied {strategy.value} strategy"],
            )

        result = executor(problem)
        if hasattr(result, "__await__"):
            result = await result

        return result


# =============================================================================
# Meta-Reasoning Engine
# =============================================================================


class MetaReasoning:
    """
    Meta-reasoning engine.

    Reasons about which reasoning strategy to use and
    adapts based on problem characteristics and performance.
    """

    def __init__(
        self,
        config: MetaReasoningConfig | None = None,
    ):
        self.config = config or MetaReasoningConfig()
        self._analyzer = ProblemAnalyzer()
        self._selector = StrategySelector(self.config)
        self._executor = StrategyExecutor()
        self._events: list[ReasoningEvent] = []
        self._decision_history: list[MetaDecision] = []

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=None,  # Meta-level
            details=details or {},
        )
        self._events.append(event)
        logger.debug("meta_reasoning_event", event_type=event_type.value, **event.details)

    def register_strategy(
        self,
        strategy: ReasoningStrategy,
        executor: Callable[[str], ReasoningResult],
    ) -> None:
        """Register a strategy executor."""
        self._executor.register(strategy, executor)

    def analyze_problem(self, problem: str) -> ProblemCharacteristics:
        """Analyze problem characteristics."""
        return self._analyzer.analyze(problem)

    def select_strategy(
        self,
        problem: str,
        characteristics: ProblemCharacteristics | None = None,
    ) -> MetaDecision:
        """
        Select the best reasoning strategy for a problem.

        Args:
            problem: The problem to solve
            characteristics: Optional pre-computed characteristics

        Returns:
            MetaDecision with selected strategy
        """
        if characteristics is None:
            characteristics = self._analyzer.analyze(problem)

        decision = self._selector.select(characteristics)
        self._decision_history.append(decision)

        self._emit_event(
            ReasoningEventType.STRATEGY_CHANGED,
            {
                "selected": decision.selected_strategy.value,
                "confidence": decision.confidence,
                "alternatives": [s.value for s in decision.alternatives],
            }
        )

        return decision

    async def solve(
        self,
        problem: str,
        force_strategy: ReasoningStrategy | None = None,
    ) -> ReasoningResult:
        """
        Solve a problem using meta-reasoning.

        Args:
            problem: The problem to solve
            force_strategy: Optional strategy to force

        Returns:
            ReasoningResult from selected strategy
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"problem": problem[:100]})

        # Analyze problem
        characteristics = self._analyzer.analyze(problem)

        # Select strategy
        if force_strategy:
            decision = MetaDecision(
                decision_id=str(uuid.uuid4()),
                selected_strategy=force_strategy,
                confidence=1.0,
                rationale="Strategy forced by user",
            )
        else:
            decision = self.select_strategy(problem, characteristics)

        # Execute strategy
        try:
            result = await self._executor.execute(decision.selected_strategy, problem)

            # Update performance
            success = result.confidence > 0.5
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            self._selector.update_performance(
                decision.selected_strategy,
                success,
                result.confidence,
                duration,
            )

            self._emit_event(
                ReasoningEventType.COMPLETED,
                {
                    "strategy": decision.selected_strategy.value,
                    "success": success,
                    "confidence": result.confidence,
                }
            )

            # Add meta-information to result
            result.metadata["meta_decision"] = {
                "strategy": decision.selected_strategy.value,
                "alternatives": [s.value for s in decision.alternatives],
                "rationale": decision.rationale,
                "problem_complexity": characteristics.complexity,
            }

            return result

        except Exception as e:
            logger.error("strategy_execution_failed", error=str(e))

            self._selector.update_performance(
                decision.selected_strategy,
                success=False,
                quality=0.0,
                time_seconds=0.0,
            )

            # Try fallback
            if decision.alternatives:
                self._emit_event(
                    ReasoningEventType.BACKTRACK,
                    {"reason": str(e), "fallback": decision.alternatives[0].value}
                )
                return await self._executor.execute(decision.alternatives[0], problem)

            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=problem,
                solution=None,
                strategy_used=decision.selected_strategy,
                confidence=0.0,
                reasoning_trace=[f"Strategy failed: {str(e)}"],
                events=self._events,
            )

    def get_strategy_stats(self) -> dict[str, StrategyPerformance]:
        """Get performance statistics for all strategies."""
        return {
            strategy.value: perf
            for strategy, perf in self._selector._performance_history.items()
        }

    def get_decision_history(self) -> list[MetaDecision]:
        """Get history of strategy decisions."""
        return self._decision_history

    def recommend_strategy(
        self,
        problem: str,
    ) -> tuple[ReasoningStrategy, str]:
        """
        Recommend a strategy without executing.

        Args:
            problem: The problem to analyze

        Returns:
            Tuple of (recommended_strategy, rationale)
        """
        characteristics = self._analyzer.analyze(problem)
        decision = self._selector.select(characteristics)
        return decision.selected_strategy, decision.rationale


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: MetaReasoning | None = None


def get_meta_reasoning(
    config: MetaReasoningConfig | None = None,
) -> MetaReasoning:
    """Get or create MetaReasoning instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = MetaReasoning(config=config)

    return _default_engine


def recommend_strategy(problem: str) -> ReasoningStrategy:
    """
    Recommend a reasoning strategy for a problem.

    Args:
        problem: The problem to analyze

    Returns:
        Recommended strategy
    """
    engine = MetaReasoning()
    strategy, _ = engine.recommend_strategy(problem)
    return strategy


def analyze_problem_characteristics(problem: str) -> ProblemCharacteristics:
    """
    Analyze problem characteristics.

    Args:
        problem: The problem to analyze

    Returns:
        Problem characteristics
    """
    analyzer = ProblemAnalyzer()
    return analyzer.analyze(problem)
