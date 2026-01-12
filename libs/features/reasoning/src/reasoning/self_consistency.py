"""
Self-Consistency Reasoning

Multiple sampling with diverse reasoning paths and consensus voting.
Implements various voting methods including majority, weighted, plurality,
ranked choice, and Borda count.
"""

import asyncio
import random
import uuid
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Callable, Protocol

import structlog

from .models import (
    ConsensusResult,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningPath,
    ReasoningResult,
    ReasoningStrategy,
    SamplingStrategy,
    SelfConsistencyConfig,
    VotingMethod,
)

logger = structlog.get_logger()


# =============================================================================
# Protocols
# =============================================================================


class ReasoningGenerator(Protocol):
    """Protocol for generating reasoning paths."""

    async def generate(
        self,
        problem: str,
        temperature: float,
    ) -> tuple[list[str], str]:
        """Generate reasoning steps and final answer."""
        ...


class AnswerNormalizer(Protocol):
    """Protocol for normalizing answers for comparison."""

    def normalize(self, answer: str) -> str:
        """Normalize an answer for comparison."""
        ...


class AnswerClusterer(Protocol):
    """Protocol for clustering similar answers."""

    def cluster(self, answers: list[str]) -> dict[str, list[str]]:
        """Cluster similar answers together."""
        ...


# =============================================================================
# Default Implementations
# =============================================================================


class SimpleReasoningGenerator:
    """Simple reasoning generator."""

    def __init__(
        self,
        generate_fn: Callable[[str, float], tuple[list[str], str]] | None = None
    ):
        self._generate_fn = generate_fn

    async def generate(
        self,
        problem: str,
        temperature: float,
    ) -> tuple[list[str], str]:
        if self._generate_fn:
            result = self._generate_fn(problem, temperature)
            if asyncio.iscoroutine(result):
                return await result
            return result

        # Default: placeholder reasoning
        return (
            [f"Step 1: Analyze {problem[:30]}...", "Step 2: Apply logic", "Step 3: Conclude"],
            f"Answer for {problem[:20]}..."
        )


class SimpleAnswerNormalizer:
    """Simple answer normalizer."""

    def __init__(self, normalize_fn: Callable[[str], str] | None = None):
        self._normalize_fn = normalize_fn

    def normalize(self, answer: str) -> str:
        if self._normalize_fn:
            return self._normalize_fn(answer)

        # Default: lowercase, strip whitespace
        return answer.lower().strip()


class SemanticAnswerClusterer:
    """Cluster answers by semantic similarity."""

    def __init__(self, similarity_threshold: float = 0.8):
        self.similarity_threshold = similarity_threshold

    def _simple_similarity(self, a: str, b: str) -> float:
        """Simple word-based similarity."""
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def cluster(self, answers: list[str]) -> dict[str, list[str]]:
        """Cluster similar answers together."""
        if not answers:
            return {}

        clusters: dict[str, list[str]] = {}
        representatives: list[str] = []

        for answer in answers:
            found_cluster = False
            for rep in representatives:
                if self._simple_similarity(answer, rep) >= self.similarity_threshold:
                    clusters[rep].append(answer)
                    found_cluster = True
                    break

            if not found_cluster:
                representatives.append(answer)
                clusters[answer] = [answer]

        return clusters


# =============================================================================
# Voting Strategies
# =============================================================================


class VotingStrategyBase(ABC):
    """Base class for voting strategies."""

    @abstractmethod
    def vote(
        self,
        paths: list[ReasoningPath],
        normalizer: AnswerNormalizer | None = None,
    ) -> ConsensusResult:
        """Vote on the best answer."""
        pass


class MajorityVoting(VotingStrategyBase):
    """Simple majority voting."""

    def vote(
        self,
        paths: list[ReasoningPath],
        normalizer: AnswerNormalizer | None = None,
    ) -> ConsensusResult:
        if not paths:
            return ConsensusResult(
                winning_answer="",
                vote_count=0,
                total_votes=0,
                confidence=0.0,
                vote_distribution={},
                reasoning_paths=[],
            )

        normalizer = normalizer or SimpleAnswerNormalizer()
        vote_counts: Counter[str] = Counter()
        answer_mapping: dict[str, str] = {}  # normalized -> original

        for path in paths:
            normalized = normalizer.normalize(path.final_answer)
            vote_counts[normalized] += 1
            if normalized not in answer_mapping:
                answer_mapping[normalized] = path.final_answer

        if not vote_counts:
            return ConsensusResult(
                winning_answer="",
                vote_count=0,
                total_votes=len(paths),
                confidence=0.0,
                vote_distribution={},
                reasoning_paths=paths,
            )

        winner_normalized, winner_count = vote_counts.most_common(1)[0]
        total_votes = len(paths)

        return ConsensusResult(
            winning_answer=answer_mapping[winner_normalized],
            vote_count=winner_count,
            total_votes=total_votes,
            confidence=winner_count / total_votes,
            vote_distribution={answer_mapping.get(k, k): v for k, v in vote_counts.items()},
            reasoning_paths=paths,
        )


class WeightedVoting(VotingStrategyBase):
    """Weighted voting based on confidence scores."""

    def vote(
        self,
        paths: list[ReasoningPath],
        normalizer: AnswerNormalizer | None = None,
    ) -> ConsensusResult:
        if not paths:
            return ConsensusResult(
                winning_answer="",
                vote_count=0,
                total_votes=0,
                confidence=0.0,
                vote_distribution={},
                reasoning_paths=[],
            )

        normalizer = normalizer or SimpleAnswerNormalizer()
        weighted_scores: dict[str, float] = defaultdict(float)
        vote_counts: dict[str, int] = defaultdict(int)
        answer_mapping: dict[str, str] = {}

        for path in paths:
            normalized = normalizer.normalize(path.final_answer)
            weighted_scores[normalized] += path.confidence
            vote_counts[normalized] += 1
            if normalized not in answer_mapping:
                answer_mapping[normalized] = path.final_answer

        winner_normalized = max(weighted_scores.keys(), key=lambda k: weighted_scores[k])
        total_weight = sum(weighted_scores.values())

        return ConsensusResult(
            winning_answer=answer_mapping[winner_normalized],
            vote_count=vote_counts[winner_normalized],
            total_votes=len(paths),
            confidence=weighted_scores[winner_normalized] / total_weight if total_weight > 0 else 0,
            vote_distribution={answer_mapping.get(k, k): v for k, v in vote_counts.items()},
            reasoning_paths=paths,
        )


class PluralityVoting(VotingStrategyBase):
    """Plurality voting - winner takes all."""

    def vote(
        self,
        paths: list[ReasoningPath],
        normalizer: AnswerNormalizer | None = None,
    ) -> ConsensusResult:
        # Same as majority but without requiring >50%
        return MajorityVoting().vote(paths, normalizer)


class RankedChoiceVoting(VotingStrategyBase):
    """Ranked choice voting with elimination rounds."""

    def __init__(self, clusterer: AnswerClusterer | None = None):
        self.clusterer = clusterer or SemanticAnswerClusterer()

    def vote(
        self,
        paths: list[ReasoningPath],
        normalizer: AnswerNormalizer | None = None,
    ) -> ConsensusResult:
        if not paths:
            return ConsensusResult(
                winning_answer="",
                vote_count=0,
                total_votes=0,
                confidence=0.0,
                vote_distribution={},
                reasoning_paths=[],
            )

        normalizer = normalizer or SimpleAnswerNormalizer()

        # Group paths by answer with ranking (based on confidence)
        answer_paths: dict[str, list[ReasoningPath]] = defaultdict(list)
        answer_mapping: dict[str, str] = {}

        for path in paths:
            normalized = normalizer.normalize(path.final_answer)
            answer_paths[normalized].append(path)
            if normalized not in answer_mapping:
                answer_mapping[normalized] = path.final_answer

        # Sort paths within each group by confidence (rank)
        for normalized in answer_paths:
            answer_paths[normalized].sort(key=lambda p: -p.confidence)

        # Simulate ranked choice elimination
        active_answers = set(answer_paths.keys())
        total_votes = len(paths)

        while len(active_answers) > 1:
            # Count first-choice votes
            first_choice_counts: Counter[str] = Counter()
            for normalized in active_answers:
                first_choice_counts[normalized] = len(answer_paths[normalized])

            # Check for majority
            for ans, count in first_choice_counts.items():
                if count > total_votes / 2:
                    return ConsensusResult(
                        winning_answer=answer_mapping[ans],
                        vote_count=count,
                        total_votes=total_votes,
                        confidence=count / total_votes,
                        vote_distribution={answer_mapping.get(k, k): v for k, v in first_choice_counts.items()},
                        reasoning_paths=paths,
                    )

            # Eliminate lowest
            lowest = min(active_answers, key=lambda a: first_choice_counts[a])
            active_answers.remove(lowest)

            # Redistribute (simplified - just remove)

        # Return remaining answer
        winner = list(active_answers)[0] if active_answers else list(answer_paths.keys())[0]
        winner_count = len(answer_paths[winner])

        return ConsensusResult(
            winning_answer=answer_mapping[winner],
            vote_count=winner_count,
            total_votes=total_votes,
            confidence=winner_count / total_votes,
            vote_distribution={answer_mapping.get(k, k): len(v) for k, v in answer_paths.items()},
            reasoning_paths=paths,
        )


class BordaCountVoting(VotingStrategyBase):
    """Borda count voting based on ranking."""

    def vote(
        self,
        paths: list[ReasoningPath],
        normalizer: AnswerNormalizer | None = None,
    ) -> ConsensusResult:
        if not paths:
            return ConsensusResult(
                winning_answer="",
                vote_count=0,
                total_votes=0,
                confidence=0.0,
                vote_distribution={},
                reasoning_paths=[],
            )

        normalizer = normalizer or SimpleAnswerNormalizer()

        # Get unique answers
        answers = list(set(normalizer.normalize(p.final_answer) for p in paths))
        n_answers = len(answers)
        answer_mapping: dict[str, str] = {}

        for path in paths:
            normalized = normalizer.normalize(path.final_answer)
            if normalized not in answer_mapping:
                answer_mapping[normalized] = path.final_answer

        if n_answers == 1:
            return ConsensusResult(
                winning_answer=answer_mapping[answers[0]],
                vote_count=len(paths),
                total_votes=len(paths),
                confidence=1.0,
                vote_distribution={answer_mapping[answers[0]]: len(paths)},
                reasoning_paths=paths,
            )

        # Sort paths by confidence to get ranking
        sorted_paths = sorted(paths, key=lambda p: -p.confidence)

        # Assign Borda points
        borda_scores: dict[str, float] = defaultdict(float)
        vote_counts: dict[str, int] = defaultdict(int)

        for rank, path in enumerate(sorted_paths):
            normalized = normalizer.normalize(path.final_answer)
            # Points = n - rank - 1 (highest gets most points)
            points = max(0, n_answers - 1 - (rank % n_answers))
            borda_scores[normalized] += points
            vote_counts[normalized] += 1

        winner = max(borda_scores.keys(), key=lambda k: borda_scores[k])
        max_possible_score = sum(range(n_answers)) * len(paths) / n_answers

        return ConsensusResult(
            winning_answer=answer_mapping[winner],
            vote_count=vote_counts[winner],
            total_votes=len(paths),
            confidence=borda_scores[winner] / max_possible_score if max_possible_score > 0 else 0,
            vote_distribution={answer_mapping.get(k, k): v for k, v in vote_counts.items()},
            reasoning_paths=paths,
        )


# =============================================================================
# Sampling Strategies
# =============================================================================


class SamplingStrategyBase(ABC):
    """Base class for sampling strategies."""

    @abstractmethod
    def get_temperatures(self, num_samples: int, temp_range: tuple[float, float]) -> list[float]:
        """Get temperature values for sampling."""
        pass


class TemperatureSampling(SamplingStrategyBase):
    """Sample with varying temperatures."""

    def get_temperatures(self, num_samples: int, temp_range: tuple[float, float]) -> list[float]:
        if num_samples == 1:
            return [(temp_range[0] + temp_range[1]) / 2]

        step = (temp_range[1] - temp_range[0]) / (num_samples - 1)
        return [temp_range[0] + i * step for i in range(num_samples)]


class TopKSampling(SamplingStrategyBase):
    """Top-K style sampling with fixed temperature."""

    def __init__(self, base_temperature: float = 0.7):
        self.base_temperature = base_temperature

    def get_temperatures(self, num_samples: int, temp_range: tuple[float, float]) -> list[float]:
        return [self.base_temperature] * num_samples


class DiverseBeamSampling(SamplingStrategyBase):
    """Diverse beam sampling with alternating temperatures."""

    def get_temperatures(self, num_samples: int, temp_range: tuple[float, float]) -> list[float]:
        temps = []
        for i in range(num_samples):
            if i % 3 == 0:
                temps.append(temp_range[0])  # Low temp
            elif i % 3 == 1:
                temps.append((temp_range[0] + temp_range[1]) / 2)  # Mid temp
            else:
                temps.append(temp_range[1])  # High temp
        return temps


# =============================================================================
# Self-Consistency Engine
# =============================================================================


class SelfConsistency:
    """
    Self-Consistency reasoning engine.

    Generates multiple reasoning paths with diverse sampling and
    uses voting to select the most consistent answer.
    """

    def __init__(
        self,
        config: SelfConsistencyConfig | None = None,
        generator: ReasoningGenerator | None = None,
        normalizer: AnswerNormalizer | None = None,
        clusterer: AnswerClusterer | None = None,
    ):
        self.config = config or SelfConsistencyConfig()
        self.generator = generator or SimpleReasoningGenerator()
        self.normalizer = normalizer or SimpleAnswerNormalizer()
        self.clusterer = clusterer or SemanticAnswerClusterer()
        self._events: list[ReasoningEvent] = []

    def _create_voting_strategy(self) -> VotingStrategyBase:
        """Create voting strategy based on config."""
        match self.config.voting_method:
            case VotingMethod.MAJORITY:
                return MajorityVoting()
            case VotingMethod.WEIGHTED:
                return WeightedVoting()
            case VotingMethod.PLURALITY:
                return PluralityVoting()
            case VotingMethod.RANKED_CHOICE:
                return RankedChoiceVoting(self.clusterer)
            case VotingMethod.BORDA_COUNT:
                return BordaCountVoting()
            case _:
                return MajorityVoting()

    def _create_sampling_strategy(self) -> SamplingStrategyBase:
        """Create sampling strategy based on config."""
        match self.config.sampling_strategy:
            case SamplingStrategy.TEMPERATURE:
                return TemperatureSampling()
            case SamplingStrategy.TOP_K:
                return TopKSampling()
            case SamplingStrategy.DIVERSE_BEAM:
                return DiverseBeamSampling()
            case _:
                return TemperatureSampling()

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.SELF_CONSISTENCY,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    async def solve(
        self,
        problem: str,
        num_samples: int | None = None,
    ) -> ReasoningResult:
        """
        Solve a problem using self-consistency.

        Args:
            problem: The problem to solve
            num_samples: Number of reasoning paths to generate

        Returns:
            ReasoningResult with consensus answer
        """
        start_time = datetime.now()
        self._events = []

        num_samples = num_samples or self.config.num_samples
        self._emit_event(ReasoningEventType.STARTED, {"problem": problem[:100], "num_samples": num_samples})

        # Get temperatures for sampling
        sampling_strategy = self._create_sampling_strategy()
        temperatures = sampling_strategy.get_temperatures(num_samples, self.config.temperature_range)

        # Generate reasoning paths
        paths: list[ReasoningPath] = []

        for i, temp in enumerate(temperatures):
            try:
                steps, answer = await self.generator.generate(problem, temp)

                path = ReasoningPath(
                    path_id=str(uuid.uuid4()),
                    reasoning_steps=steps,
                    final_answer=answer,
                    confidence=1.0 - (temp - self.config.temperature_range[0]) / (
                        self.config.temperature_range[1] - self.config.temperature_range[0] + 0.01
                    ),  # Lower temp = higher confidence
                    temperature=temp,
                )
                paths.append(path)

                self._emit_event(
                    ReasoningEventType.STEP_COMPLETED,
                    {"sample": i + 1, "temperature": temp, "answer": answer[:50]}
                )

            except Exception as e:
                logger.warning("sampling_failed", sample=i, error=str(e))

        if not paths:
            end_time = datetime.now()
            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=problem,
                solution=None,
                strategy_used=ReasoningStrategy.SELF_CONSISTENCY,
                confidence=0.0,
                reasoning_trace=[],
                metadata={"error": "No paths generated"},
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        # Vote on answers
        voting_strategy = self._create_voting_strategy()
        consensus = voting_strategy.vote(paths, self.normalizer)

        self._emit_event(
            ReasoningEventType.SOLUTION_FOUND,
            {
                "winning_answer": consensus.winning_answer[:50],
                "vote_count": consensus.vote_count,
                "total_votes": consensus.total_votes,
                "confidence": consensus.confidence,
            }
        )

        # Check agreement threshold
        if consensus.confidence < self.config.min_agreement_threshold:
            logger.warning(
                "low_agreement",
                confidence=consensus.confidence,
                threshold=self.config.min_agreement_threshold
            )

        # Get best reasoning trace for winning answer
        best_path = None
        for path in paths:
            normalized = self.normalizer.normalize(path.final_answer)
            winner_normalized = self.normalizer.normalize(consensus.winning_answer)
            if normalized == winner_normalized:
                if best_path is None or path.confidence > best_path.confidence:
                    best_path = path

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {"paths_generated": len(paths)})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=problem,
            solution=consensus.winning_answer,
            strategy_used=ReasoningStrategy.SELF_CONSISTENCY,
            confidence=consensus.confidence,
            reasoning_trace=best_path.reasoning_steps if best_path else [],
            events=self._events,
            metadata={
                "num_samples": len(paths),
                "vote_distribution": consensus.vote_distribution,
                "voting_method": self.config.voting_method.value,
                "agreement_ratio": consensus.vote_count / consensus.total_votes,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    async def solve_parallel(
        self,
        problem: str,
        num_samples: int | None = None,
    ) -> ReasoningResult:
        """
        Solve with parallel sampling for efficiency.

        Args:
            problem: The problem to solve
            num_samples: Number of reasoning paths

        Returns:
            ReasoningResult with consensus answer
        """
        start_time = datetime.now()
        self._events = []

        num_samples = num_samples or self.config.num_samples
        self._emit_event(ReasoningEventType.STARTED, {"problem": problem[:100], "parallel": True})

        sampling_strategy = self._create_sampling_strategy()
        temperatures = sampling_strategy.get_temperatures(num_samples, self.config.temperature_range)

        # Generate in parallel
        async def generate_path(temp: float, index: int) -> ReasoningPath | None:
            try:
                steps, answer = await self.generator.generate(problem, temp)
                return ReasoningPath(
                    path_id=str(uuid.uuid4()),
                    reasoning_steps=steps,
                    final_answer=answer,
                    confidence=1.0 - (temp - self.config.temperature_range[0]) / (
                        self.config.temperature_range[1] - self.config.temperature_range[0] + 0.01
                    ),
                    temperature=temp,
                    metadata={"sample_index": index},
                )
            except Exception as e:
                logger.warning("parallel_sampling_failed", index=index, error=str(e))
                return None

        tasks = [generate_path(temp, i) for i, temp in enumerate(temperatures)]
        results = await asyncio.gather(*tasks)
        paths = [p for p in results if p is not None]

        if not paths:
            end_time = datetime.now()
            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=problem,
                solution=None,
                strategy_used=ReasoningStrategy.SELF_CONSISTENCY,
                confidence=0.0,
                reasoning_trace=[],
                metadata={"error": "No paths generated"},
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        # Vote
        voting_strategy = self._create_voting_strategy()
        consensus = voting_strategy.vote(paths, self.normalizer)

        # Find best trace
        best_path = max(
            (p for p in paths if self.normalizer.normalize(p.final_answer) ==
             self.normalizer.normalize(consensus.winning_answer)),
            key=lambda p: p.confidence,
            default=paths[0]
        )

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {"paths_generated": len(paths)})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=problem,
            solution=consensus.winning_answer,
            strategy_used=ReasoningStrategy.SELF_CONSISTENCY,
            confidence=consensus.confidence,
            reasoning_trace=best_path.reasoning_steps,
            events=self._events,
            metadata={
                "num_samples": len(paths),
                "parallel": True,
                "vote_distribution": consensus.vote_distribution,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def analyze_diversity(self, paths: list[ReasoningPath]) -> dict[str, Any]:
        """Analyze diversity of reasoning paths."""
        if not paths:
            return {"unique_answers": 0, "entropy": 0, "clusters": {}}

        # Count unique answers
        normalized_answers = [self.normalizer.normalize(p.final_answer) for p in paths]
        unique_answers = len(set(normalized_answers))

        # Calculate entropy
        counts = Counter(normalized_answers)
        total = len(normalized_answers)
        entropy = 0.0
        for count in counts.values():
            p = count / total
            if p > 0:
                entropy -= p * (p if p == 1 else (1 / p))

        # Cluster answers
        clusters = self.clusterer.cluster([p.final_answer for p in paths])

        return {
            "unique_answers": unique_answers,
            "entropy": entropy,
            "answer_distribution": dict(counts),
            "clusters": {k: len(v) for k, v in clusters.items()},
            "diversity_score": unique_answers / len(paths) if paths else 0,
        }


# =============================================================================
# Factory Functions
# =============================================================================


_default_sc: SelfConsistency | None = None


def get_self_consistency(
    config: SelfConsistencyConfig | None = None,
    generator: ReasoningGenerator | None = None,
) -> SelfConsistency:
    """Get or create Self-Consistency instance."""
    global _default_sc

    if _default_sc is None or config is not None:
        _default_sc = SelfConsistency(config=config, generator=generator)

    return _default_sc


async def solve_with_consistency(
    problem: str,
    num_samples: int = 5,
    voting_method: VotingMethod = VotingMethod.MAJORITY,
    generator: ReasoningGenerator | None = None,
) -> ReasoningResult:
    """Solve a problem using self-consistency."""
    config = SelfConsistencyConfig(
        num_samples=num_samples,
        voting_method=voting_method,
    )
    sc = SelfConsistency(config=config, generator=generator)
    return await sc.solve(problem)


def create_consistency_with_llm(
    llm_generate: Callable[[str, float], tuple[list[str], str]],
    config: SelfConsistencyConfig | None = None,
) -> SelfConsistency:
    """
    Create Self-Consistency with LLM-based generator.

    Args:
        llm_generate: Function that takes (problem, temperature) and returns (steps, answer)
        config: Optional configuration
    """
    generator = SimpleReasoningGenerator(llm_generate)
    return SelfConsistency(config=config, generator=generator)
