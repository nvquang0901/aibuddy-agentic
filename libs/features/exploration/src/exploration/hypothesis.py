"""
Hypothesis Engine Module

Hypothesis generation, experiment design, and result analysis.
"""

import asyncio
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import structlog

from .models import (
    Evidence,
    EvidenceType,
    ExperimentDesign,
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
)

logger = structlog.get_logger()


# ============================================================
# Hypothesis Generation
# ============================================================


class HypothesisGenerator(ABC):
    """Abstract base class for hypothesis generators."""

    @abstractmethod
    def generate(
        self,
        observations: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[Hypothesis]:
        """Generate hypotheses from observations."""
        pass


class PatternBasedGenerator(HypothesisGenerator):
    """Generates hypotheses based on observed patterns."""

    def __init__(self, min_support: float = 0.3):
        self.min_support = min_support

    def generate(
        self,
        observations: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[Hypothesis]:
        """Generate hypotheses from patterns in observations."""
        if not observations:
            return []

        hypotheses = []

        # Find frequent attribute combinations
        attribute_counts: dict[tuple, int] = defaultdict(int)
        for obs in observations:
            for key, value in obs.items():
                if isinstance(value, (str, int, float, bool)):
                    attribute_counts[(key, value)] += 1

        n = len(observations)
        frequent_attrs = [
            (key, value, count / n)
            for (key, value), count in attribute_counts.items()
            if count / n >= self.min_support
        ]

        # Generate hypotheses for frequent patterns
        for key, value, support in frequent_attrs:
            hypothesis = Hypothesis(
                hypothesis_id=str(uuid4()),
                statement=f"When {key}={value}, a specific outcome is likely",
                description=f"Based on {int(support * 100)}% of observations having {key}={value}",
                prior_probability=support,
            )
            hypotheses.append(hypothesis)

        # Generate correlation hypotheses
        correlations = self._find_correlations(observations)
        for (key1, key2), correlation in correlations:
            if abs(correlation) > 0.5:
                direction = "positive" if correlation > 0 else "negative"
                hypothesis = Hypothesis(
                    hypothesis_id=str(uuid4()),
                    statement=f"There is a {direction} relationship between {key1} and {key2}",
                    description=f"Correlation coefficient: {correlation:.2f}",
                    prior_probability=0.5,
                    metadata={"correlation": correlation},
                )
                hypotheses.append(hypothesis)

        logger.info("hypotheses_generated", count=len(hypotheses))
        return hypotheses

    def _find_correlations(
        self,
        observations: list[dict[str, Any]],
    ) -> list[tuple[tuple[str, str], float]]:
        """Find correlations between numeric attributes."""
        # Extract numeric attributes
        numeric_keys = set()
        for obs in observations:
            for key, value in obs.items():
                if isinstance(value, (int, float)):
                    numeric_keys.add(key)

        correlations = []
        numeric_keys = list(numeric_keys)

        for i, key1 in enumerate(numeric_keys):
            for key2 in numeric_keys[i + 1:]:
                values1 = [obs.get(key1) for obs in observations if key1 in obs and key2 in obs]
                values2 = [obs.get(key2) for obs in observations if key1 in obs and key2 in obs]

                if len(values1) > 2:
                    correlation = np.corrcoef(values1, values2)[0, 1]
                    if not np.isnan(correlation):
                        correlations.append(((key1, key2), correlation))

        return correlations


class AnomalyBasedGenerator(HypothesisGenerator):
    """Generates hypotheses based on anomalies."""

    def __init__(self, z_threshold: float = 2.0):
        self.z_threshold = z_threshold

    def generate(
        self,
        observations: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[Hypothesis]:
        """Generate hypotheses from anomalous observations."""
        if not observations:
            return []

        hypotheses = []

        # Find anomalous values
        for key in observations[0].keys():
            values = [obs.get(key) for obs in observations if isinstance(obs.get(key), (int, float))]
            if len(values) < 3:
                continue

            mean = np.mean(values)
            std = np.std(values)
            if std == 0:
                continue

            for i, obs in enumerate(observations):
                value = obs.get(key)
                if isinstance(value, (int, float)):
                    z_score = abs(value - mean) / std
                    if z_score > self.z_threshold:
                        hypothesis = Hypothesis(
                            hypothesis_id=str(uuid4()),
                            statement=f"Observation {i} has anomalous {key} value due to special condition",
                            description=f"Value {value} has z-score {z_score:.2f}",
                            prior_probability=0.3,
                            metadata={"observation_index": i, "z_score": z_score},
                        )
                        hypotheses.append(hypothesis)

        return hypotheses


class ComparativeGenerator(HypothesisGenerator):
    """Generates hypotheses by comparing groups."""

    def generate(
        self,
        observations: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[Hypothesis]:
        """Generate hypotheses comparing different groups."""
        if not observations:
            return []

        context = context or {}
        group_key = context.get("group_key")
        if not group_key:
            return []

        hypotheses = []

        # Group observations
        groups: dict[Any, list[dict]] = defaultdict(list)
        for obs in observations:
            group_value = obs.get(group_key)
            if group_value is not None:
                groups[group_value].append(obs)

        if len(groups) < 2:
            return []

        # Compare groups on numeric attributes
        group_names = list(groups.keys())
        for i, group1_name in enumerate(group_names):
            for group2_name in group_names[i + 1:]:
                group1 = groups[group1_name]
                group2 = groups[group2_name]

                for key in group1[0].keys():
                    if key == group_key:
                        continue

                    values1 = [obs.get(key) for obs in group1 if isinstance(obs.get(key), (int, float))]
                    values2 = [obs.get(key) for obs in group2 if isinstance(obs.get(key), (int, float))]

                    if len(values1) > 1 and len(values2) > 1:
                        mean1, mean2 = np.mean(values1), np.mean(values2)
                        if mean1 != mean2:
                            diff_pct = abs(mean1 - mean2) / max(abs(mean1), abs(mean2), 1) * 100

                            if diff_pct > 10:
                                hypothesis = Hypothesis(
                                    hypothesis_id=str(uuid4()),
                                    statement=f"Group '{group1_name}' differs from '{group2_name}' in {key}",
                                    description=f"Mean difference: {abs(mean1 - mean2):.2f} ({diff_pct:.1f}%)",
                                    prior_probability=0.5,
                                    metadata={
                                        "group1": group1_name,
                                        "group2": group2_name,
                                        "attribute": key,
                                    },
                                )
                                hypotheses.append(hypothesis)

        return hypotheses


# ============================================================
# Experiment Design
# ============================================================


class ExperimentDesigner:
    """Designs experiments to test hypotheses."""

    def design(
        self,
        hypothesis: Hypothesis,
        available_metrics: list[str] | None = None,
        constraints: dict[str, Any] | None = None,
    ) -> ExperimentDesign:
        """Design an experiment for a hypothesis."""
        constraints = constraints or {}
        available_metrics = available_metrics or ["outcome"]

        # Parse hypothesis for variables
        variables = self._extract_variables(hypothesis)

        # Determine sample size (simplified power analysis)
        effect_size = constraints.get("expected_effect_size", 0.5)
        alpha = constraints.get("alpha", 0.05)
        power = constraints.get("power", 0.8)
        sample_size = self._calculate_sample_size(effect_size, alpha, power)

        # Create experiment design
        experiment = ExperimentDesign(
            experiment_id=str(uuid4()),
            hypothesis_id=hypothesis.hypothesis_id,
            name=f"Experiment for: {hypothesis.statement[:50]}...",
            description=f"Testing hypothesis: {hypothesis.statement}",
            variables=variables,
            control_group={"condition": "control"},
            treatment_groups=[{"condition": "treatment"}],
            metrics=available_metrics,
            sample_size=sample_size,
            duration=constraints.get("duration", 3600),  # 1 hour default
        )

        logger.info(
            "experiment_designed",
            experiment_id=experiment.experiment_id,
            hypothesis_id=hypothesis.hypothesis_id,
        )

        return experiment

    def _extract_variables(self, hypothesis: Hypothesis) -> dict[str, Any]:
        """Extract variables from hypothesis statement."""
        variables = {
            "independent": [],
            "dependent": [],
            "control": [],
        }

        # Simple pattern matching (in practice, use NLP)
        statement = hypothesis.statement.lower()

        if "when" in statement:
            # Independent variable likely after "when"
            parts = statement.split("when")
            if len(parts) > 1:
                variables["independent"].append(parts[1].split(",")[0].strip())

        if "then" in statement or "outcome" in statement:
            variables["dependent"].append("outcome")

        return variables

    def _calculate_sample_size(
        self,
        effect_size: float,
        alpha: float,
        power: float,
    ) -> int:
        """Calculate required sample size (simplified)."""
        # Simplified formula for two-group comparison
        # In practice, use scipy.stats.power
        z_alpha = 1.96 if alpha == 0.05 else 2.58  # Approximation
        z_beta = 0.84 if power == 0.8 else 1.28

        n = 2 * ((z_alpha + z_beta) / effect_size) ** 2
        return max(10, int(n))


# ============================================================
# Experiment Executor
# ============================================================


class ExperimentExecutor:
    """Executes experiments."""

    def __init__(self):
        self._running_experiments: dict[str, ExperimentDesign] = {}
        self._results: dict[str, list[dict[str, Any]]] = defaultdict(list)

    async def run_experiment(
        self,
        experiment: ExperimentDesign,
        data_collector: Callable[[], dict[str, Any]],
        condition_applier: Callable[[dict[str, Any]], None] | None = None,
    ) -> ExperimentResult:
        """Run an experiment asynchronously."""
        experiment.status = ExperimentStatus.RUNNING
        self._running_experiments[experiment.experiment_id] = experiment

        logger.info("experiment_started", experiment_id=experiment.experiment_id)

        try:
            # Collect control data
            control_data = []
            treatment_data = []

            samples_per_group = (experiment.sample_size or 100) // 2

            # Control group
            for _ in range(samples_per_group):
                if condition_applier:
                    condition_applier(experiment.control_group or {})
                data = data_collector()
                control_data.append(data)
                await asyncio.sleep(0.01)  # Simulate time between samples

            # Treatment group
            for treatment in experiment.treatment_groups:
                for _ in range(samples_per_group):
                    if condition_applier:
                        condition_applier(treatment)
                    data = data_collector()
                    treatment_data.append(data)
                    await asyncio.sleep(0.01)

            # Analyze results
            result = self._analyze_results(
                experiment,
                control_data,
                treatment_data,
            )

            experiment.status = ExperimentStatus.COMPLETED

        except Exception as e:
            logger.error("experiment_failed", experiment_id=experiment.experiment_id, error=str(e))
            experiment.status = ExperimentStatus.FAILED
            result = ExperimentResult(
                result_id=str(uuid4()),
                experiment_id=experiment.experiment_id,
                hypothesis_id=experiment.hypothesis_id,
                success=False,
                conclusion=f"Experiment failed: {str(e)}",
            )

        finally:
            self._running_experiments.pop(experiment.experiment_id, None)

        return result

    def _analyze_results(
        self,
        experiment: ExperimentDesign,
        control_data: list[dict[str, Any]],
        treatment_data: list[dict[str, Any]],
    ) -> ExperimentResult:
        """Analyze experiment results."""
        metrics_results = {}
        p_value = None
        effect_size = None

        for metric in experiment.metrics:
            control_values = [d.get(metric) for d in control_data if metric in d]
            treatment_values = [d.get(metric) for d in treatment_data if metric in d]

            # Filter numeric values
            control_values = [v for v in control_values if isinstance(v, (int, float))]
            treatment_values = [v for v in treatment_values if isinstance(v, (int, float))]

            if control_values and treatment_values:
                control_mean = np.mean(control_values)
                treatment_mean = np.mean(treatment_values)
                metrics_results[f"{metric}_control_mean"] = control_mean
                metrics_results[f"{metric}_treatment_mean"] = treatment_mean

                # Calculate t-test (simplified)
                p_value = self._calculate_p_value(control_values, treatment_values)

                # Calculate effect size (Cohen's d)
                pooled_std = np.sqrt(
                    (np.var(control_values) + np.var(treatment_values)) / 2
                )
                if pooled_std > 0:
                    effect_size = (treatment_mean - control_mean) / pooled_std

        # Determine success
        success = p_value is not None and p_value < 0.05

        # Generate conclusion
        if success:
            conclusion = "The hypothesis is supported. Treatment shows significant effect."
        elif p_value is not None:
            conclusion = f"No significant effect detected (p={p_value:.3f})."
        else:
            conclusion = "Insufficient data for analysis."

        # Generate recommendations
        recommendations = []
        if p_value is not None and p_value < 0.1 and p_value >= 0.05:
            recommendations.append("Consider increasing sample size for clearer results.")
        if effect_size is not None and abs(effect_size) < 0.2:
            recommendations.append("Effect size is small; practical significance may be limited.")

        return ExperimentResult(
            result_id=str(uuid4()),
            experiment_id=experiment.experiment_id,
            hypothesis_id=experiment.hypothesis_id,
            success=success,
            p_value=p_value,
            effect_size=effect_size,
            metrics_results=metrics_results,
            conclusion=conclusion,
            recommendations=recommendations,
        )

    def _calculate_p_value(
        self,
        group1: list[float],
        group2: list[float],
    ) -> float:
        """Calculate p-value using Welch's t-test."""
        n1, n2 = len(group1), len(group2)
        if n1 < 2 or n2 < 2:
            return 1.0

        mean1, mean2 = np.mean(group1), np.mean(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

        se = np.sqrt(var1 / n1 + var2 / n2)
        if se == 0:
            return 1.0

        t_stat = (mean1 - mean2) / se

        # Approximate p-value (two-tailed)
        # In practice, use scipy.stats.t.sf
        df = min(n1, n2) - 1
        p_value = 2 * (1 - self._t_cdf(abs(t_stat), df))

        return max(0, min(1, p_value))

    def _t_cdf(self, t: float, df: int) -> float:
        """Approximate t-distribution CDF."""
        # Approximation using normal distribution for large df
        if df > 30:
            return 0.5 * (1 + np.tanh(t * 0.7))

        # Simple approximation for smaller df
        x = t / np.sqrt(df)
        return 0.5 * (1 + np.tanh(x * (1 + 0.2 / df)))


# ============================================================
# Evidence Manager
# ============================================================


class EvidenceManager:
    """Manages evidence for hypotheses."""

    def __init__(self):
        self._evidence: dict[str, list[Evidence]] = defaultdict(list)

    def add_evidence(
        self,
        hypothesis_id: str,
        evidence_type: EvidenceType,
        description: str,
        strength: float = 0.5,
        source: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> Evidence:
        """Add evidence for a hypothesis."""
        evidence = Evidence(
            evidence_id=str(uuid4()),
            hypothesis_id=hypothesis_id,
            evidence_type=evidence_type,
            description=description,
            strength=strength,
            source=source,
            data=data or {},
        )

        self._evidence[hypothesis_id].append(evidence)

        logger.debug(
            "evidence_added",
            hypothesis_id=hypothesis_id,
            evidence_type=evidence_type.value,
        )

        return evidence

    def get_evidence(
        self,
        hypothesis_id: str,
        evidence_type: EvidenceType | None = None,
    ) -> list[Evidence]:
        """Get evidence for a hypothesis."""
        evidence = self._evidence.get(hypothesis_id, [])
        if evidence_type:
            evidence = [e for e in evidence if e.evidence_type == evidence_type]
        return evidence

    def calculate_posterior(
        self,
        hypothesis: Hypothesis,
    ) -> float:
        """Calculate posterior probability using Bayesian update."""
        evidence_list = self._evidence.get(hypothesis.hypothesis_id, [])
        if not evidence_list:
            return hypothesis.prior_probability

        # Simplified Bayesian update
        posterior = hypothesis.prior_probability

        for evidence in evidence_list:
            if evidence.evidence_type == EvidenceType.SUPPORTING:
                # Increase probability
                likelihood = 0.5 + evidence.strength * 0.5
            elif evidence.evidence_type == EvidenceType.CONTRADICTING:
                # Decrease probability
                likelihood = 0.5 - evidence.strength * 0.5
            else:
                continue

            # Bayes update (simplified)
            prior = posterior
            posterior = (likelihood * prior) / (
                likelihood * prior + (1 - likelihood) * (1 - prior)
            )

        return posterior

    def evaluate_hypothesis(
        self,
        hypothesis: Hypothesis,
        threshold: float = 0.7,
    ) -> HypothesisStatus:
        """Evaluate hypothesis status based on evidence."""
        posterior = self.calculate_posterior(hypothesis)
        hypothesis.posterior_probability = posterior

        supporting = self.get_evidence(hypothesis.hypothesis_id, EvidenceType.SUPPORTING)
        contradicting = self.get_evidence(hypothesis.hypothesis_id, EvidenceType.CONTRADICTING)

        hypothesis.supporting_evidence = [e.evidence_id for e in supporting]
        hypothesis.contradicting_evidence = [e.evidence_id for e in contradicting]

        if posterior >= threshold:
            return HypothesisStatus.CONFIRMED
        elif posterior <= (1 - threshold):
            return HypothesisStatus.REJECTED
        elif len(supporting) + len(contradicting) > 0:
            return HypothesisStatus.INCONCLUSIVE
        else:
            return HypothesisStatus.PROPOSED


# ============================================================
# Hypothesis Engine
# ============================================================


class HypothesisEngine:
    """Main engine for hypothesis management."""

    def __init__(self):
        self._hypotheses: dict[str, Hypothesis] = {}
        self._generators: list[HypothesisGenerator] = [
            PatternBasedGenerator(),
            AnomalyBasedGenerator(),
            ComparativeGenerator(),
        ]
        self.designer = ExperimentDesigner()
        self.executor = ExperimentExecutor()
        self.evidence_manager = EvidenceManager()

    def add_generator(self, generator: HypothesisGenerator) -> None:
        """Add a hypothesis generator."""
        self._generators.append(generator)

    def generate_hypotheses(
        self,
        observations: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[Hypothesis]:
        """Generate hypotheses from observations."""
        all_hypotheses = []

        for generator in self._generators:
            hypotheses = generator.generate(observations, context)
            all_hypotheses.extend(hypotheses)

        # Store hypotheses
        for hypothesis in all_hypotheses:
            self._hypotheses[hypothesis.hypothesis_id] = hypothesis

        return all_hypotheses

    def get_hypothesis(self, hypothesis_id: str) -> Hypothesis | None:
        """Get a hypothesis by ID."""
        return self._hypotheses.get(hypothesis_id)

    def add_hypothesis(self, hypothesis: Hypothesis) -> None:
        """Add a hypothesis."""
        self._hypotheses[hypothesis.hypothesis_id] = hypothesis

    def design_experiment(
        self,
        hypothesis_id: str,
        **kwargs,
    ) -> ExperimentDesign | None:
        """Design an experiment for a hypothesis."""
        hypothesis = self._hypotheses.get(hypothesis_id)
        if not hypothesis:
            return None

        return self.designer.design(hypothesis, **kwargs)

    async def run_experiment(
        self,
        experiment: ExperimentDesign,
        data_collector: Callable[[], dict[str, Any]],
        condition_applier: Callable[[dict[str, Any]], None] | None = None,
    ) -> ExperimentResult:
        """Run an experiment."""
        result = await self.executor.run_experiment(
            experiment,
            data_collector,
            condition_applier,
        )

        # Update hypothesis based on result
        hypothesis = self._hypotheses.get(result.hypothesis_id)
        if hypothesis:
            if result.success:
                self.evidence_manager.add_evidence(
                    hypothesis.hypothesis_id,
                    EvidenceType.SUPPORTING,
                    result.conclusion or "Experiment supported hypothesis",
                    strength=0.8,
                    source=f"Experiment {result.experiment_id}",
                    data=result.metrics_results,
                )
            else:
                self.evidence_manager.add_evidence(
                    hypothesis.hypothesis_id,
                    EvidenceType.CONTRADICTING,
                    result.conclusion or "Experiment did not support hypothesis",
                    strength=0.6,
                    source=f"Experiment {result.experiment_id}",
                    data=result.metrics_results,
                )

            hypothesis.status = self.evidence_manager.evaluate_hypothesis(hypothesis)
            hypothesis.tested_at = datetime.now()

        return result

    def add_evidence(
        self,
        hypothesis_id: str,
        evidence_type: EvidenceType,
        description: str,
        strength: float = 0.5,
    ) -> Evidence | None:
        """Add evidence for a hypothesis."""
        if hypothesis_id not in self._hypotheses:
            return None

        return self.evidence_manager.add_evidence(
            hypothesis_id,
            evidence_type,
            description,
            strength,
        )

    def evaluate_hypothesis(self, hypothesis_id: str) -> HypothesisStatus | None:
        """Evaluate a hypothesis based on evidence."""
        hypothesis = self._hypotheses.get(hypothesis_id)
        if not hypothesis:
            return None

        status = self.evidence_manager.evaluate_hypothesis(hypothesis)
        hypothesis.status = status
        return status

    def get_all_hypotheses(
        self,
        status: HypothesisStatus | None = None,
    ) -> list[Hypothesis]:
        """Get all hypotheses, optionally filtered by status."""
        hypotheses = list(self._hypotheses.values())
        if status:
            hypotheses = [h for h in hypotheses if h.status == status]
        return hypotheses

    def get_hypothesis_summary(self) -> dict[str, Any]:
        """Get summary of all hypotheses."""
        hypotheses = list(self._hypotheses.values())

        status_counts = defaultdict(int)
        for h in hypotheses:
            status_counts[h.status.value] += 1

        return {
            "total": len(hypotheses),
            "by_status": dict(status_counts),
            "avg_confidence": np.mean([h.confidence for h in hypotheses]) if hypotheses else 0,
            "tested": len([h for h in hypotheses if h.tested_at]),
        }


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_engine: HypothesisEngine | None = None


def get_hypothesis_engine() -> HypothesisEngine:
    """Get the default hypothesis engine."""
    global _default_engine
    if _default_engine is None:
        _default_engine = HypothesisEngine()
    return _default_engine


def generate_hypotheses(
    observations: list[dict[str, Any]],
) -> list[Hypothesis]:
    """Generate hypotheses from observations."""
    return get_hypothesis_engine().generate_hypotheses(observations)


def create_hypothesis(
    statement: str,
    description: str | None = None,
    prior_probability: float = 0.5,
) -> Hypothesis:
    """Create and register a hypothesis."""
    hypothesis = Hypothesis(
        hypothesis_id=str(uuid4()),
        statement=statement,
        description=description,
        prior_probability=prior_probability,
    )
    get_hypothesis_engine().add_hypothesis(hypothesis)
    return hypothesis


def add_evidence(
    hypothesis_id: str,
    evidence_type: EvidenceType,
    description: str,
    strength: float = 0.5,
) -> Evidence | None:
    """Add evidence for a hypothesis."""
    return get_hypothesis_engine().add_evidence(
        hypothesis_id,
        evidence_type,
        description,
        strength,
    )
