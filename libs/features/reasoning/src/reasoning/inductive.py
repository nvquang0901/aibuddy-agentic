"""
Inductive Reasoning

Rule learning from examples, pattern generalization,
and inductive inference.
"""

import uuid
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

import structlog

from .models import (
    Example,
    Generalization,
    InducedRule,
    InductiveConfig,
    PatternType,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
)

logger = structlog.get_logger()


# =============================================================================
# Example Store
# =============================================================================


class ExampleStore:
    """Store and manage examples for inductive learning."""

    def __init__(self):
        self._examples: dict[str, Example] = {}
        self._by_label: dict[Any, list[str]] = defaultdict(list)
        self._feature_index: dict[str, dict[Any, list[str]]] = defaultdict(lambda: defaultdict(list))

    def add(self, example: Example) -> None:
        """Add an example."""
        self._examples[example.example_id] = example

        if example.label is not None:
            self._by_label[example.label].append(example.example_id)

        for feature, value in example.features.items():
            self._feature_index[feature][value].append(example.example_id)

    def get(self, example_id: str) -> Example | None:
        """Get an example by ID."""
        return self._examples.get(example_id)

    def get_by_label(self, label: Any) -> list[Example]:
        """Get examples with a specific label."""
        return [self._examples[eid] for eid in self._by_label.get(label, [])]

    def get_positive(self) -> list[Example]:
        """Get positive examples."""
        return [e for e in self._examples.values() if e.is_positive]

    def get_negative(self) -> list[Example]:
        """Get negative examples."""
        return [e for e in self._examples.values() if not e.is_positive]

    def get_all(self) -> list[Example]:
        """Get all examples."""
        return list(self._examples.values())

    def count(self) -> int:
        """Get number of examples."""
        return len(self._examples)

    def get_labels(self) -> set[Any]:
        """Get all unique labels."""
        return set(self._by_label.keys())

    def get_feature_values(self, feature: str) -> set[Any]:
        """Get all values for a feature."""
        return set(self._feature_index[feature].keys())


# =============================================================================
# Rule Learners
# =============================================================================


class RuleLearner(ABC):
    """Base class for rule learning algorithms."""

    @abstractmethod
    def learn(
        self,
        examples: list[Example],
        config: InductiveConfig,
    ) -> list[InducedRule]:
        """Learn rules from examples."""
        pass


class AssociationRuleLearner(RuleLearner):
    """Learn association rules (if X then Y)."""

    def learn(
        self,
        examples: list[Example],
        config: InductiveConfig,
    ) -> list[InducedRule]:
        if not examples:
            return []

        # Count feature co-occurrences
        feature_counts: Counter[tuple[str, Any]] = Counter()
        pair_counts: Counter[tuple[tuple[str, Any], tuple[str, Any]]] = Counter()
        total = len(examples)

        for example in examples:
            items = list(example.features.items())
            for item in items:
                feature_counts[item] += 1
            for i, item1 in enumerate(items):
                for item2 in items[i + 1:]:
                    pair_counts[(item1, item2)] += 1
                    pair_counts[(item2, item1)] += 1

        # Generate rules
        rules: list[InducedRule] = []

        for (antecedent, consequent), pair_count in pair_counts.items():
            antecedent_count = feature_counts[antecedent]
            if antecedent_count == 0:
                continue

            support = pair_count / total
            confidence = pair_count / antecedent_count

            if support >= config.min_support and confidence >= config.min_confidence:
                # Calculate lift
                consequent_support = feature_counts[consequent] / total
                lift = confidence / consequent_support if consequent_support > 0 else 1.0

                rule = InducedRule(
                    rule_id=str(uuid.uuid4()),
                    conditions=[{antecedent[0]: antecedent[1]}],
                    conclusion={consequent[0]: consequent[1]},
                    support=support,
                    confidence=confidence,
                    lift=lift,
                    examples_covered=pair_count,
                )
                rules.append(rule)

        # Sort by confidence
        rules.sort(key=lambda r: -r.confidence)

        return rules[:config.max_rule_length * 10]


class DecisionRuleLearner(RuleLearner):
    """Learn classification rules using covering algorithm."""

    def learn(
        self,
        examples: list[Example],
        config: InductiveConfig,
    ) -> list[InducedRule]:
        if not examples:
            return []

        rules: list[InducedRule] = []
        labels = set(e.label for e in examples if e.label is not None)

        for target_label in labels:
            label_rules = self._learn_rules_for_label(
                examples, target_label, config
            )
            rules.extend(label_rules)

        return rules

    def _learn_rules_for_label(
        self,
        examples: list[Example],
        target_label: Any,
        config: InductiveConfig,
    ) -> list[InducedRule]:
        rules = []
        uncovered = [e for e in examples if e.label == target_label]

        while uncovered and len(rules) < config.max_rule_length:
            # Find best condition
            best_rule = self._find_best_rule(examples, uncovered, target_label, config)
            if best_rule is None:
                break

            rules.append(best_rule)

            # Remove covered examples
            covered = self._get_covered(uncovered, best_rule.conditions)
            uncovered = [e for e in uncovered if e not in covered]

        return rules

    def _find_best_rule(
        self,
        all_examples: list[Example],
        positive: list[Example],
        target_label: Any,
        config: InductiveConfig,
    ) -> InducedRule | None:
        best_rule = None
        best_score = -1

        # Get all features
        all_features: set[str] = set()
        for e in all_examples:
            all_features.update(e.features.keys())

        # Try each feature-value pair
        for feature in all_features:
            values = set(e.features.get(feature) for e in all_examples)
            for value in values:
                if value is None:
                    continue

                conditions = [{feature: value}]
                covered_pos = self._get_covered(positive, conditions)
                covered_all = self._get_covered(all_examples, conditions)

                if not covered_all:
                    continue

                confidence = len(covered_pos) / len(covered_all)
                support = len(covered_all) / len(all_examples)

                if confidence >= config.min_confidence and support >= config.min_support:
                    score = confidence * len(covered_pos)
                    if score > best_score:
                        best_score = score
                        best_rule = InducedRule(
                            rule_id=str(uuid.uuid4()),
                            conditions=conditions,
                            conclusion=target_label,
                            support=support,
                            confidence=confidence,
                            examples_covered=len(covered_pos),
                        )

        return best_rule

    def _get_covered(
        self,
        examples: list[Example],
        conditions: list[dict[str, Any]],
    ) -> list[Example]:
        """Get examples covered by conditions."""
        covered = []
        for example in examples:
            matches = True
            for condition in conditions:
                for feature, value in condition.items():
                    if example.features.get(feature) != value:
                        matches = False
                        break
                if not matches:
                    break
            if matches:
                covered.append(example)
        return covered


class SequenceRuleLearner(RuleLearner):
    """Learn sequential patterns."""

    def learn(
        self,
        examples: list[Example],
        config: InductiveConfig,
    ) -> list[InducedRule]:
        if not examples:
            return []

        # Extract sequences from examples
        sequences = []
        for example in examples:
            if "sequence" in example.features:
                sequences.append(example.features["sequence"])

        if not sequences:
            return []

        # Find frequent subsequences
        rules = self._find_frequent_sequences(sequences, config)

        return rules

    def _find_frequent_sequences(
        self,
        sequences: list[list[Any]],
        config: InductiveConfig,
    ) -> list[InducedRule]:
        rules = []
        total = len(sequences)

        # Count 2-grams
        bigram_counts: Counter[tuple[Any, Any]] = Counter()
        for seq in sequences:
            for i in range(len(seq) - 1):
                bigram_counts[(seq[i], seq[i + 1])] += 1

        # Create rules from frequent bigrams
        for (a, b), count in bigram_counts.items():
            support = count / total
            if support >= config.min_support:
                # Calculate confidence (P(b|a))
                a_count = sum(1 for seq in sequences if a in seq)
                confidence = count / a_count if a_count > 0 else 0

                if confidence >= config.min_confidence:
                    rule = InducedRule(
                        rule_id=str(uuid.uuid4()),
                        conditions=[{"prev": a}],
                        conclusion={"next": b},
                        support=support,
                        confidence=confidence,
                        examples_covered=count,
                    )
                    rules.append(rule)

        return rules


# =============================================================================
# Generalizer
# =============================================================================


class Generalizer:
    """Generalize from specific examples."""

    def generalize(
        self,
        examples: list[Example],
        abstraction_level: int = 1,
    ) -> list[Generalization]:
        if not examples:
            return []

        generalizations = []

        # Find common features
        common_features = self._find_common_features(examples)

        if common_features:
            pattern = self._create_pattern(common_features)
            gen = Generalization(
                gen_id=str(uuid.uuid4()),
                specific_examples=examples,
                general_pattern=pattern,
                abstraction_level=abstraction_level,
                confidence=len(common_features) / self._max_features(examples),
            )
            generalizations.append(gen)

        # Try to create more abstract generalizations
        if abstraction_level < 3 and len(examples) > 2:
            # Split examples and generalize each half
            mid = len(examples) // 2
            sub_gens = self.generalize(examples[:mid], abstraction_level + 1)
            sub_gens.extend(self.generalize(examples[mid:], abstraction_level + 1))

            # Find common pattern across sub-generalizations
            if len(sub_gens) >= 2:
                merged = self._merge_generalizations(sub_gens)
                if merged:
                    generalizations.append(merged)

        return generalizations

    def _find_common_features(
        self,
        examples: list[Example],
    ) -> dict[str, Any]:
        """Find features common to all examples."""
        if not examples:
            return {}

        common = dict(examples[0].features)

        for example in examples[1:]:
            to_remove = []
            for feature, value in common.items():
                if example.features.get(feature) != value:
                    to_remove.append(feature)
            for feature in to_remove:
                del common[feature]

        return common

    def _max_features(self, examples: list[Example]) -> int:
        """Get maximum number of features across examples."""
        return max((len(e.features) for e in examples), default=1)

    def _create_pattern(self, features: dict[str, Any]) -> str:
        """Create a pattern description from features."""
        parts = [f"{k}={v}" for k, v in sorted(features.items())]
        return " AND ".join(parts)

    def _merge_generalizations(
        self,
        generalizations: list[Generalization],
    ) -> Generalization | None:
        """Merge multiple generalizations into one."""
        if len(generalizations) < 2:
            return None

        # Find common pattern elements
        all_examples = []
        patterns = []

        for gen in generalizations:
            all_examples.extend(gen.specific_examples)
            patterns.append(set(gen.general_pattern.split(" AND ")))

        common_pattern = patterns[0]
        for p in patterns[1:]:
            common_pattern &= p

        if not common_pattern:
            return None

        return Generalization(
            gen_id=str(uuid.uuid4()),
            specific_examples=all_examples,
            general_pattern=" AND ".join(sorted(common_pattern)),
            abstraction_level=max(g.abstraction_level for g in generalizations) + 1,
            confidence=len(common_pattern) / max(len(p) for p in patterns),
        )


# =============================================================================
# Inductive Reasoning Engine
# =============================================================================


class InductiveReasoning:
    """
    Inductive reasoning engine.

    Learns rules and patterns from examples using various
    inductive learning algorithms.
    """

    def __init__(
        self,
        config: InductiveConfig | None = None,
        store: ExampleStore | None = None,
    ):
        self.config = config or InductiveConfig()
        self.store = store or ExampleStore()
        self._learners: dict[PatternType, RuleLearner] = {
            PatternType.ASSOCIATION: AssociationRuleLearner(),
            PatternType.CLASSIFICATION: DecisionRuleLearner(),
            PatternType.SEQUENCE: SequenceRuleLearner(),
        }
        self._generalizer = Generalizer()
        self._learned_rules: list[InducedRule] = []
        self._events: list[ReasoningEvent] = []

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.INDUCTIVE,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    def add_example(
        self,
        features: dict[str, Any],
        label: Any = None,
        is_positive: bool = True,
        weight: float = 1.0,
    ) -> Example:
        """Add an example for learning."""
        example = Example(
            example_id=str(uuid.uuid4()),
            features=features,
            label=label,
            is_positive=is_positive,
            weight=weight,
        )
        self.store.add(example)
        return example

    def learn_rules(
        self,
        pattern_type: PatternType | None = None,
    ) -> list[InducedRule]:
        """
        Learn rules from stored examples.

        Args:
            pattern_type: Type of pattern to learn (uses config default if None)

        Returns:
            List of learned rules
        """
        pattern_type = pattern_type or self.config.pattern_type
        examples = self.store.get_all()

        if not examples:
            return []

        learner = self._learners.get(pattern_type)
        if not learner:
            logger.warning("unknown_pattern_type", pattern_type=pattern_type)
            return []

        rules = learner.learn(examples, self.config)
        self._learned_rules.extend(rules)

        return rules

    def generalize(
        self,
        examples: list[Example] | None = None,
    ) -> list[Generalization]:
        """
        Generalize from examples.

        Args:
            examples: Examples to generalize (uses all if None)

        Returns:
            List of generalizations
        """
        if examples is None:
            examples = self.store.get_all()

        if not self.config.enable_generalization:
            return []

        return self._generalizer.generalize(examples)

    def predict(
        self,
        features: dict[str, Any],
    ) -> list[tuple[Any, float]]:
        """
        Predict using learned rules.

        Args:
            features: Features to predict from

        Returns:
            List of (prediction, confidence) tuples
        """
        predictions: list[tuple[Any, float]] = []

        for rule in self._learned_rules:
            # Check if rule conditions match
            matches = True
            for condition in rule.conditions:
                for feat, value in condition.items():
                    if features.get(feat) != value:
                        matches = False
                        break
                if not matches:
                    break

            if matches:
                predictions.append((rule.conclusion, rule.confidence))

        # Sort by confidence
        predictions.sort(key=lambda x: -x[1])

        return predictions

    def solve(
        self,
        query_features: dict[str, Any],
        training_examples: list[tuple[dict[str, Any], Any]] | None = None,
    ) -> ReasoningResult:
        """
        Solve an inductive reasoning problem.

        Args:
            query_features: Features to predict
            training_examples: Optional (features, label) tuples for training

        Returns:
            ReasoningResult with prediction
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"features": list(query_features.keys())})

        # Add training examples if provided
        if training_examples:
            for features, label in training_examples:
                self.add_example(features, label)

        # Learn rules if needed
        if not self._learned_rules:
            rules = self.learn_rules()
            self._emit_event(
                ReasoningEventType.STEP_COMPLETED,
                {"action": "learn_rules", "rules_learned": len(rules)}
            )

        # Make prediction
        predictions = self.predict(query_features)

        if predictions:
            best_prediction, confidence = predictions[0]
            self._emit_event(
                ReasoningEventType.SOLUTION_FOUND,
                {"prediction": str(best_prediction), "confidence": confidence}
            )
        else:
            best_prediction = None
            confidence = 0.0
            self._emit_event(ReasoningEventType.FAILED, {"reason": "No matching rules"})

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {})

        # Build reasoning trace
        trace = [f"Learned {len(self._learned_rules)} rules from {self.store.count()} examples"]
        for pred, conf in predictions[:3]:
            trace.append(f"  Prediction: {pred} (confidence: {conf:.2f})")

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=f"Predict from features: {list(query_features.keys())}",
            solution=best_prediction,
            strategy_used=ReasoningStrategy.INDUCTIVE,
            confidence=confidence,
            reasoning_trace=trace,
            events=self._events,
            metadata={
                "rules_used": len([r for r in self._learned_rules if any(
                    all(query_features.get(f) == v for f, v in c.items())
                    for c in r.conditions
                )]),
                "total_rules": len(self._learned_rules),
                "examples": self.store.count(),
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def explain_prediction(
        self,
        features: dict[str, Any],
    ) -> list[str]:
        """Explain a prediction."""
        explanations = []
        predictions = self.predict(features)

        if not predictions:
            return ["No rules matched the given features"]

        for prediction, confidence in predictions[:3]:
            explanations.append(f"Prediction: {prediction} (confidence: {confidence:.2f})")

            # Find matching rules
            for rule in self._learned_rules:
                if rule.conclusion == prediction:
                    matches = all(
                        features.get(f) == v
                        for c in rule.conditions
                        for f, v in c.items()
                    )
                    if matches:
                        conditions_str = " AND ".join(
                            f"{f}={v}"
                            for c in rule.conditions
                            for f, v in c.items()
                        )
                        explanations.append(
                            f"  Rule: IF {conditions_str} THEN {prediction} "
                            f"(support: {rule.support:.2f}, confidence: {rule.confidence:.2f})"
                        )

        return explanations

    def get_rules(self) -> list[InducedRule]:
        """Get all learned rules."""
        return self._learned_rules

    def clear_rules(self) -> None:
        """Clear learned rules."""
        self._learned_rules.clear()


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: InductiveReasoning | None = None


def get_inductive_reasoning(
    config: InductiveConfig | None = None,
) -> InductiveReasoning:
    """Get or create InductiveReasoning instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = InductiveReasoning(config=config)

    return _default_engine


def learn_rules_from_examples(
    examples: list[tuple[dict[str, Any], Any]],
    pattern_type: PatternType = PatternType.ASSOCIATION,
    min_confidence: float = 0.7,
) -> list[InducedRule]:
    """
    Learn rules from examples.

    Args:
        examples: List of (features, label) tuples
        pattern_type: Type of pattern to learn
        min_confidence: Minimum confidence threshold
    """
    config = InductiveConfig(
        pattern_type=pattern_type,
        min_confidence=min_confidence,
    )
    engine = InductiveReasoning(config=config)

    for features, label in examples:
        engine.add_example(features, label)

    return engine.learn_rules(pattern_type)


def classify_by_rules(
    features: dict[str, Any],
    training_data: list[tuple[dict[str, Any], Any]],
) -> Any:
    """
    Classify using induced rules.

    Args:
        features: Features to classify
        training_data: Training examples as (features, label) tuples

    Returns:
        Predicted label
    """
    config = InductiveConfig(pattern_type=PatternType.CLASSIFICATION)
    engine = InductiveReasoning(config=config)

    for train_features, label in training_data:
        engine.add_example(train_features, label)

    engine.learn_rules(PatternType.CLASSIFICATION)
    predictions = engine.predict(features)

    return predictions[0][0] if predictions else None
