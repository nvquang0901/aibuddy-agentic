"""
Analogical Reasoning

Case-based reasoning with analogy transfer, case retrieval,
adaptation, and learning from solved cases.
"""

import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Protocol

import structlog

from .models import (
    Analogy,
    AnalogyConfig,
    Case,
    CaseSimilarityMetric,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
)

logger = structlog.get_logger()


# =============================================================================
# Protocols
# =============================================================================


class SimilarityCalculator(Protocol):
    """Protocol for calculating similarity between cases."""

    def calculate(self, case1: Case, case2: Case) -> float:
        """Calculate similarity score (0-1)."""
        ...


class SolutionAdapter(Protocol):
    """Protocol for adapting solutions."""

    def adapt(
        self,
        source_case: Case,
        target_problem: str,
        mappings: dict[str, str],
    ) -> str:
        """Adapt source solution to target problem."""
        ...


class FeatureExtractor(Protocol):
    """Protocol for extracting features from problems."""

    def extract(self, problem: str) -> dict[str, Any]:
        """Extract features from a problem description."""
        ...


# =============================================================================
# Similarity Calculators
# =============================================================================


class CosineSimilarity:
    """Cosine similarity based on feature vectors."""

    def calculate(self, case1: Case, case2: Case) -> float:
        features1 = case1.features
        features2 = case2.features

        if not features1 or not features2:
            return 0.0

        # Get common keys
        all_keys = set(features1.keys()) | set(features2.keys())
        if not all_keys:
            return 0.0

        # Create vectors
        vec1 = [float(features1.get(k, 0)) for k in all_keys]
        vec2 = [float(features2.get(k, 0)) for k in all_keys]

        # Calculate cosine similarity
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)


class JaccardSimilarity:
    """Jaccard similarity based on set overlap."""

    def calculate(self, case1: Case, case2: Case) -> float:
        # Use feature keys as sets
        set1 = set(case1.features.keys())
        set2 = set(case2.features.keys())

        if not set1 and not set2:
            return 0.0

        intersection = set1 & set2
        union = set1 | set2

        return len(intersection) / len(union) if union else 0.0


class SemanticSimilarity:
    """Semantic similarity based on text comparison."""

    def __init__(self, embedding_fn: Callable[[str], list[float]] | None = None):
        self._embedding_fn = embedding_fn

    def _simple_embedding(self, text: str) -> dict[str, float]:
        """Simple word frequency embedding."""
        words = text.lower().split()
        freq: dict[str, float] = defaultdict(float)
        for word in words:
            freq[word] += 1
        # Normalize
        total = sum(freq.values())
        return {k: v / total for k, v in freq.items()}

    def calculate(self, case1: Case, case2: Case) -> float:
        if self._embedding_fn:
            emb1 = self._embedding_fn(case1.problem)
            emb2 = self._embedding_fn(case2.problem)

            # Cosine similarity
            dot = sum(a * b for a, b in zip(emb1, emb2))
            norm1 = sum(a * a for a in emb1) ** 0.5
            norm2 = sum(b * b for b in emb2) ** 0.5

            if norm1 == 0 or norm2 == 0:
                return 0.0
            return dot / (norm1 * norm2)

        # Fallback to simple word overlap
        freq1 = self._simple_embedding(case1.problem)
        freq2 = self._simple_embedding(case2.problem)

        all_words = set(freq1.keys()) | set(freq2.keys())
        if not all_words:
            return 0.0

        dot = sum(freq1.get(w, 0) * freq2.get(w, 0) for w in all_words)
        norm1 = sum(v * v for v in freq1.values()) ** 0.5
        norm2 = sum(v * v for v in freq2.values()) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot / (norm1 * norm2)


class StructuralSimilarity:
    """Structural similarity based on problem structure."""

    def calculate(self, case1: Case, case2: Case) -> float:
        # Compare context structure
        ctx1 = case1.context
        ctx2 = case2.context

        if not ctx1 and not ctx2:
            return 1.0
        if not ctx1 or not ctx2:
            return 0.0

        # Compare keys
        keys1 = set(ctx1.keys())
        keys2 = set(ctx2.keys())

        key_similarity = len(keys1 & keys2) / len(keys1 | keys2) if keys1 | keys2 else 0

        # Compare value types
        type_matches = 0
        common_keys = keys1 & keys2
        for key in common_keys:
            if type(ctx1[key]) == type(ctx2[key]):
                type_matches += 1

        type_similarity = type_matches / len(common_keys) if common_keys else 0

        return (key_similarity + type_similarity) / 2


# =============================================================================
# Solution Adapters
# =============================================================================


class DirectAdapter:
    """Direct solution transfer with simple substitution."""

    def adapt(
        self,
        source_case: Case,
        target_problem: str,
        mappings: dict[str, str],
    ) -> str:
        solution = source_case.solution

        # Apply mappings
        for source_term, target_term in mappings.items():
            solution = solution.replace(source_term, target_term)

        return solution


class TemplateAdapter:
    """Template-based adaptation."""

    def __init__(self, templates: dict[str, str] | None = None):
        self.templates = templates or {}

    def adapt(
        self,
        source_case: Case,
        target_problem: str,
        mappings: dict[str, str],
    ) -> str:
        # Try to find a template
        solution_type = source_case.context.get("solution_type", "default")
        template = self.templates.get(solution_type)

        if template:
            # Fill template with mappings
            adapted = template
            for key, value in mappings.items():
                adapted = adapted.replace(f"{{{key}}}", value)
            return adapted

        # Fall back to direct adaptation
        return DirectAdapter().adapt(source_case, target_problem, mappings)


class LLMAdapter:
    """LLM-based solution adaptation."""

    def __init__(self, adapt_fn: Callable[[Case, str, dict[str, str]], str] | None = None):
        self._adapt_fn = adapt_fn

    def adapt(
        self,
        source_case: Case,
        target_problem: str,
        mappings: dict[str, str],
    ) -> str:
        if self._adapt_fn:
            return self._adapt_fn(source_case, target_problem, mappings)

        # Default: direct transfer with context
        return f"Adapted from case {source_case.case_id}: {source_case.solution}"


# =============================================================================
# Feature Extractors
# =============================================================================


class SimpleFeatureExtractor:
    """Simple keyword-based feature extractor."""

    def __init__(self, keywords: list[str] | None = None):
        self.keywords = keywords or [
            "problem", "task", "goal", "input", "output",
            "constraint", "requirement", "data", "algorithm",
        ]

    def extract(self, problem: str) -> dict[str, Any]:
        problem_lower = problem.lower()
        features: dict[str, Any] = {}

        # Check for keywords
        for keyword in self.keywords:
            if keyword in problem_lower:
                features[f"has_{keyword}"] = 1.0

        # Basic text features
        features["length"] = len(problem)
        features["word_count"] = len(problem.split())
        features["has_numbers"] = 1.0 if any(c.isdigit() for c in problem) else 0.0

        return features


class PatternFeatureExtractor:
    """Pattern-based feature extractor."""

    def __init__(self, patterns: dict[str, str] | None = None):
        self.patterns = patterns or {}

    def extract(self, problem: str) -> dict[str, Any]:
        import re

        features: dict[str, Any] = {}

        for name, pattern in self.patterns.items():
            matches = re.findall(pattern, problem, re.IGNORECASE)
            features[f"pattern_{name}"] = len(matches)

        return features


# =============================================================================
# Case Library
# =============================================================================


class CaseLibrary:
    """Storage and retrieval of cases."""

    def __init__(
        self,
        similarity_calculator: SimilarityCalculator | None = None,
        feature_extractor: FeatureExtractor | None = None,
    ):
        self._cases: dict[str, Case] = {}
        self._indices: dict[str, list[str]] = defaultdict(list)  # feature -> case_ids
        self.similarity = similarity_calculator or SemanticSimilarity()
        self.feature_extractor = feature_extractor or SimpleFeatureExtractor()

    def add_case(self, case: Case) -> None:
        """Add a case to the library."""
        self._cases[case.case_id] = case

        # Index by features
        for feature in case.features.keys():
            self._indices[feature].append(case.case_id)

        logger.debug("case_added", case_id=case.case_id)

    def remove_case(self, case_id: str) -> bool:
        """Remove a case from the library."""
        if case_id not in self._cases:
            return False

        case = self._cases.pop(case_id)

        # Remove from indices
        for feature in case.features.keys():
            if case_id in self._indices[feature]:
                self._indices[feature].remove(case_id)

        return True

    def get_case(self, case_id: str) -> Case | None:
        """Get a case by ID."""
        return self._cases.get(case_id)

    def create_case_from_problem(
        self,
        problem: str,
        solution: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> Case:
        """Create a new case from a problem."""
        features = self.feature_extractor.extract(problem)

        return Case(
            case_id=str(uuid.uuid4()),
            problem=problem,
            solution=solution or "",
            context=context or {},
            features=features,
        )

    def retrieve(
        self,
        query_case: Case,
        k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[tuple[Case, float]]:
        """Retrieve k most similar cases."""
        similarities: list[tuple[Case, float]] = []

        for case in self._cases.values():
            if case.case_id == query_case.case_id:
                continue

            sim = self.similarity.calculate(query_case, case)
            if sim >= min_similarity:
                similarities.append((case, sim))

        # Sort by similarity descending
        similarities.sort(key=lambda x: -x[1])

        return similarities[:k]

    def retrieve_by_features(
        self,
        features: dict[str, Any],
        k: int = 5,
    ) -> list[Case]:
        """Retrieve cases matching features."""
        # Find candidate case IDs
        candidate_ids: set[str] = set()
        for feature in features.keys():
            candidate_ids.update(self._indices.get(feature, []))

        if not candidate_ids:
            return []

        # Score by feature overlap
        scored: list[tuple[str, int]] = []
        for case_id in candidate_ids:
            case = self._cases[case_id]
            overlap = len(set(features.keys()) & set(case.features.keys()))
            scored.append((case_id, overlap))

        scored.sort(key=lambda x: -x[1])

        return [self._cases[cid] for cid, _ in scored[:k]]

    def size(self) -> int:
        """Get number of cases in library."""
        return len(self._cases)


# =============================================================================
# Analogy Finder
# =============================================================================


class AnalogyFinder:
    """Find and create analogies between problems."""

    def __init__(
        self,
        library: CaseLibrary,
        config: AnalogyConfig | None = None,
    ):
        self.library = library
        self.config = config or AnalogyConfig()

    def find_mappings(
        self,
        source: Case,
        target_problem: str,
    ) -> dict[str, str]:
        """Find mappings between source case and target problem."""
        mappings: dict[str, str] = {}

        # Extract entities from source and target
        source_words = set(source.problem.lower().split())
        target_words = set(target_problem.lower().split())

        # Find corresponding terms (simple heuristic)
        source_unique = source_words - target_words
        target_unique = target_words - source_words

        # Map by position (simplified)
        source_list = sorted(list(source_unique))
        target_list = sorted(list(target_unique))

        for i, src in enumerate(source_list):
            if i < len(target_list):
                mappings[src] = target_list[i]

        return mappings

    def create_analogy(
        self,
        source: Case,
        target_problem: str,
        similarity: float,
    ) -> Analogy:
        """Create an analogy from source to target."""
        mappings = self.find_mappings(source, target_problem)

        return Analogy(
            analogy_id=str(uuid.uuid4()),
            source_case=source,
            target_problem=target_problem,
            mappings=mappings,
            similarity_score=similarity,
        )

    def find_analogies(
        self,
        target_problem: str,
        context: dict[str, Any] | None = None,
    ) -> list[Analogy]:
        """Find analogies for a target problem."""
        # Create query case
        query = self.library.create_case_from_problem(target_problem, context=context)

        # Retrieve similar cases
        similar = self.library.retrieve(
            query,
            k=self.config.max_candidates,
            min_similarity=self.config.min_similarity,
        )

        # Create analogies
        analogies = []
        for source, similarity in similar:
            analogy = self.create_analogy(source, target_problem, similarity)
            analogies.append(analogy)

        return analogies


# =============================================================================
# Analogical Reasoning Engine
# =============================================================================


class AnalogicalReasoning:
    """
    Analogical reasoning engine.

    Uses case-based reasoning to solve problems by finding
    similar past cases and adapting their solutions.
    """

    def __init__(
        self,
        config: AnalogyConfig | None = None,
        library: CaseLibrary | None = None,
        adapter: SolutionAdapter | None = None,
    ):
        self.config = config or AnalogyConfig()
        self.library = library or CaseLibrary(
            similarity_calculator=self._create_similarity_calculator()
        )
        self.adapter = adapter or DirectAdapter()
        self.analogy_finder = AnalogyFinder(self.library, self.config)
        self._events: list[ReasoningEvent] = []

    def _create_similarity_calculator(self) -> SimilarityCalculator:
        """Create similarity calculator based on config."""
        match self.config.similarity_metric:
            case CaseSimilarityMetric.COSINE:
                return CosineSimilarity()
            case CaseSimilarityMetric.JACCARD:
                return JaccardSimilarity()
            case CaseSimilarityMetric.SEMANTIC:
                return SemanticSimilarity()
            case CaseSimilarityMetric.STRUCTURAL:
                return StructuralSimilarity()
            case _:
                return SemanticSimilarity()

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.ANALOGICAL,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    def add_case(
        self,
        problem: str,
        solution: str,
        context: dict[str, Any] | None = None,
        outcome: str | None = None,
        success_score: float = 1.0,
    ) -> Case:
        """Add a solved case to the library."""
        case = self.library.create_case_from_problem(problem, solution, context)
        case.outcome = outcome
        case.success_score = success_score

        self.library.add_case(case)
        return case

    def solve(
        self,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> ReasoningResult:
        """
        Solve a problem using analogical reasoning.

        Args:
            problem: The problem to solve
            context: Optional context information

        Returns:
            ReasoningResult with adapted solution
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"problem": problem[:100]})

        # Find analogies
        analogies = self.analogy_finder.find_analogies(problem, context)

        if not analogies:
            end_time = datetime.now()
            self._emit_event(ReasoningEventType.FAILED, {"reason": "No analogies found"})

            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=problem,
                solution=None,
                strategy_used=ReasoningStrategy.ANALOGICAL,
                confidence=0.0,
                reasoning_trace=["No similar cases found in library"],
                events=self._events,
                metadata={"library_size": self.library.size()},
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        self._emit_event(
            ReasoningEventType.STEP_COMPLETED,
            {"action": "found_analogies", "count": len(analogies)}
        )

        # Use best analogy
        best_analogy = analogies[0]

        # Adapt solution
        if self.config.adaptation_enabled:
            adapted_solution = self.adapter.adapt(
                best_analogy.source_case,
                problem,
                best_analogy.mappings,
            )
            best_analogy.transferred_solution = adapted_solution
        else:
            adapted_solution = best_analogy.source_case.solution
            best_analogy.transferred_solution = adapted_solution

        # Calculate confidence
        confidence = best_analogy.similarity_score * best_analogy.source_case.success_score

        best_analogy.confidence = confidence

        self._emit_event(
            ReasoningEventType.SOLUTION_FOUND,
            {
                "source_case": best_analogy.source_case.case_id,
                "similarity": best_analogy.similarity_score,
                "confidence": confidence,
            }
        )

        # Update source case usage
        best_analogy.source_case.usage_count += 1

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {})

        # Build reasoning trace
        trace = [
            f"Found {len(analogies)} similar cases",
            f"Best match: case {best_analogy.source_case.case_id}",
            f"Similarity: {best_analogy.similarity_score:.2f}",
            f"Mappings: {best_analogy.mappings}",
            f"Adapted solution from: {best_analogy.source_case.problem[:50]}...",
        ]

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=problem,
            solution=adapted_solution,
            strategy_used=ReasoningStrategy.ANALOGICAL,
            confidence=confidence,
            reasoning_trace=trace,
            events=self._events,
            metadata={
                "source_case_id": best_analogy.source_case.case_id,
                "similarity": best_analogy.similarity_score,
                "mappings": best_analogy.mappings,
                "alternatives": len(analogies) - 1,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def learn_from_outcome(
        self,
        problem: str,
        solution: str,
        success: bool,
        context: dict[str, Any] | None = None,
    ) -> Case | None:
        """Learn from a problem-solving outcome."""
        if not self.config.learning_enabled:
            return None

        success_score = 1.0 if success else 0.0
        case = self.add_case(
            problem=problem,
            solution=solution,
            context=context,
            outcome="success" if success else "failure",
            success_score=success_score,
        )

        logger.info(
            "learned_case",
            case_id=case.case_id,
            success=success,
            library_size=self.library.size(),
        )

        return case

    def get_library_stats(self) -> dict[str, Any]:
        """Get statistics about the case library."""
        cases = list(self.library._cases.values())

        if not cases:
            return {
                "total_cases": 0,
                "avg_success_score": 0.0,
                "most_used": None,
            }

        return {
            "total_cases": len(cases),
            "avg_success_score": sum(c.success_score for c in cases) / len(cases),
            "most_used": max(cases, key=lambda c: c.usage_count).case_id if cases else None,
            "total_usage": sum(c.usage_count for c in cases),
        }


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: AnalogicalReasoning | None = None


def get_analogical_reasoning(
    config: AnalogyConfig | None = None,
    library: CaseLibrary | None = None,
) -> AnalogicalReasoning:
    """Get or create AnalogicalReasoning instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = AnalogicalReasoning(config=config, library=library)

    return _default_engine


def solve_by_analogy(
    problem: str,
    cases: list[tuple[str, str]] | None = None,
    config: AnalogyConfig | None = None,
) -> ReasoningResult:
    """
    Solve a problem using analogical reasoning.

    Args:
        problem: The problem to solve
        cases: Optional list of (problem, solution) tuples to seed library
        config: Optional configuration
    """
    engine = AnalogicalReasoning(config=config)

    # Seed library with cases
    if cases:
        for case_problem, case_solution in cases:
            engine.add_case(case_problem, case_solution)

    return engine.solve(problem)


def create_analogical_with_embeddings(
    embedding_fn: Callable[[str], list[float]],
    adapt_fn: Callable[[Case, str, dict[str, str]], str] | None = None,
    config: AnalogyConfig | None = None,
) -> AnalogicalReasoning:
    """
    Create AnalogicalReasoning with custom embeddings.

    Args:
        embedding_fn: Function that takes text and returns embedding vector
        adapt_fn: Optional function for solution adaptation
        config: Optional configuration
    """
    similarity = SemanticSimilarity(embedding_fn)
    library = CaseLibrary(similarity_calculator=similarity)
    adapter = LLMAdapter(adapt_fn) if adapt_fn else DirectAdapter()

    return AnalogicalReasoning(
        config=config,
        library=library,
        adapter=adapter,
    )
