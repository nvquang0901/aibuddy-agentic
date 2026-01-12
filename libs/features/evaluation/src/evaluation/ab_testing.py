"""A/B Testing - Experiment tracking, variant assignment, significance testing."""

import asyncio
import hashlib
import random
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import structlog
import numpy as np

from evaluation.models import (
    ExperimentStatus,
    VariantType,
    SignificanceLevel,
    Variant,
    ExperimentConfig,
    ExperimentResult,
)

logger = structlog.get_logger(__name__)


# ============== Statistical Functions ==============

def calculate_mean(values: List[float]) -> float:
    """Calculate mean of values."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def calculate_std(values: List[float]) -> float:
    """Calculate standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = calculate_mean(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return np.sqrt(variance)


def calculate_standard_error(values: List[float]) -> float:
    """Calculate standard error of the mean."""
    if len(values) < 2:
        return 0.0
    return calculate_std(values) / np.sqrt(len(values))


def welch_t_test(
    group1: List[float],
    group2: List[float],
) -> Tuple[float, float]:
    """Perform Welch's t-test for two groups.

    Args:
        group1: First group values
        group2: Second group values

    Returns:
        (t_statistic, p_value)
    """
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0

    mean1, mean2 = calculate_mean(group1), calculate_mean(group2)
    var1, var2 = calculate_std(group1) ** 2, calculate_std(group2) ** 2

    # Welch's t-statistic
    se = np.sqrt(var1/n1 + var2/n2)
    if se == 0:
        return 0.0, 1.0

    t_stat = (mean1 - mean2) / se

    # Welch-Satterthwaite degrees of freedom
    df_num = (var1/n1 + var2/n2) ** 2
    df_denom = (var1/n1)**2/(n1-1) + (var2/n2)**2/(n2-1)
    df = df_num / df_denom if df_denom > 0 else 1

    # Approximate p-value using normal distribution for large df
    try:
        from scipy import stats
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df))
    except ImportError:
        # Fallback approximation
        p_value = 2 * (1 - _normal_cdf(abs(t_stat)))

    return float(t_stat), float(p_value)


def _normal_cdf(x: float) -> float:
    """Approximate normal CDF."""
    return 0.5 * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))


def calculate_confidence_interval(
    values: List[float],
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Calculate confidence interval.

    Args:
        values: Sample values
        confidence: Confidence level

    Returns:
        (lower, upper) bounds
    """
    if len(values) < 2:
        return (0.0, 0.0)

    mean = calculate_mean(values)
    se = calculate_standard_error(values)

    # Z-score for confidence level
    z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_scores.get(confidence, 1.96)

    margin = z * se
    return (mean - margin, mean + margin)


def get_significance_level(p_value: float) -> SignificanceLevel:
    """Convert p-value to significance level.

    Args:
        p_value: P-value

    Returns:
        SignificanceLevel
    """
    if p_value < 0.001:
        return SignificanceLevel.VERY_HIGH
    elif p_value < 0.01:
        return SignificanceLevel.HIGH
    elif p_value < 0.05:
        return SignificanceLevel.MEDIUM
    elif p_value < 0.1:
        return SignificanceLevel.LOW
    else:
        return SignificanceLevel.NOT_SIGNIFICANT


# ============== Variant Assignment ==============

class VariantAssigner:
    """Assigns users/requests to variants."""

    def __init__(self, seed: int = 42):
        """Initialize variant assigner.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        random.seed(seed)

    def assign_by_hash(
        self,
        user_id: str,
        variants: List[Variant],
    ) -> Variant:
        """Assign variant using consistent hashing.

        Args:
            user_id: User identifier
            variants: Available variants

        Returns:
            Assigned variant
        """
        if not variants:
            raise ValueError("No variants available")

        # Create consistent hash
        hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        normalized = (hash_value % 10000) / 100.0  # 0-100

        # Assign based on traffic percentage
        cumulative = 0.0
        for variant in variants:
            cumulative += variant.traffic_percentage
            if normalized < cumulative:
                return variant

        return variants[-1]

    def assign_random(
        self,
        variants: List[Variant],
    ) -> Variant:
        """Randomly assign variant.

        Args:
            variants: Available variants

        Returns:
            Assigned variant
        """
        if not variants:
            raise ValueError("No variants available")

        weights = [v.traffic_percentage for v in variants]
        return random.choices(variants, weights=weights, k=1)[0]

    def assign_weighted(
        self,
        variants: List[Variant],
        weights: Optional[Dict[str, float]] = None,
    ) -> Variant:
        """Assign variant with custom weights.

        Args:
            variants: Available variants
            weights: Custom weights by variant ID

        Returns:
            Assigned variant
        """
        if not variants:
            raise ValueError("No variants available")

        if weights:
            w = [weights.get(v.id, v.traffic_percentage) for v in variants]
        else:
            w = [v.traffic_percentage for v in variants]

        return random.choices(variants, weights=w, k=1)[0]


# ============== Experiment Manager ==============

class ExperimentManager:
    """Manages A/B experiments."""

    def __init__(self):
        """Initialize experiment manager."""
        self._experiments: Dict[str, ExperimentConfig] = {}
        self._observations: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._assignments: Dict[str, Dict[str, str]] = defaultdict(dict)  # exp_id -> user_id -> variant_id

        self.assigner = VariantAssigner()
        self._listeners: List[Callable] = []

    def create_experiment(
        self,
        name: str,
        description: str = "",
        control_config: Optional[Dict[str, Any]] = None,
        treatment_config: Optional[Dict[str, Any]] = None,
        traffic_split: float = 50.0,
        **kwargs,
    ) -> ExperimentConfig:
        """Create a new experiment.

        Args:
            name: Experiment name
            description: Description
            control_config: Control variant config
            treatment_config: Treatment variant config
            traffic_split: Traffic % for treatment
            **kwargs: Additional config

        Returns:
            ExperimentConfig
        """
        control = Variant(
            name="Control",
            variant_type=VariantType.CONTROL,
            config=control_config or {},
            traffic_percentage=100.0 - traffic_split,
        )

        treatment = Variant(
            name="Treatment",
            variant_type=VariantType.TREATMENT,
            config=treatment_config or {},
            traffic_percentage=traffic_split,
        )

        experiment = ExperimentConfig(
            name=name,
            description=description,
            variants=[control, treatment],
            **kwargs,
        )

        self._experiments[experiment.id] = experiment

        logger.info(
            f"Experiment created: {name}",
            experiment_id=experiment.id,
            variants=[v.name for v in experiment.variants],
        )

        return experiment

    def start_experiment(self, experiment_id: str):
        """Start an experiment.

        Args:
            experiment_id: Experiment ID
        """
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment not found: {experiment_id}")

        experiment = self._experiments[experiment_id]
        experiment.started_at = datetime.utcnow()

        logger.info(f"Experiment started: {experiment.name}")

    def stop_experiment(self, experiment_id: str):
        """Stop an experiment.

        Args:
            experiment_id: Experiment ID
        """
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment not found: {experiment_id}")

        experiment = self._experiments[experiment_id]
        experiment.ended_at = datetime.utcnow()

        logger.info(f"Experiment stopped: {experiment.name}")

    def get_variant(
        self,
        experiment_id: str,
        user_id: str,
    ) -> Variant:
        """Get variant for a user.

        Args:
            experiment_id: Experiment ID
            user_id: User identifier

        Returns:
            Assigned variant
        """
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment not found: {experiment_id}")

        experiment = self._experiments[experiment_id]

        # Check existing assignment
        if user_id in self._assignments[experiment_id]:
            variant_id = self._assignments[experiment_id][user_id]
            for variant in experiment.variants:
                if variant.id == variant_id:
                    return variant

        # New assignment
        variant = self.assigner.assign_by_hash(user_id, experiment.variants)
        self._assignments[experiment_id][user_id] = variant.id

        return variant

    def record_observation(
        self,
        experiment_id: str,
        variant_id: str,
        metric_name: str,
        value: float,
    ):
        """Record an observation.

        Args:
            experiment_id: Experiment ID
            variant_id: Variant ID
            metric_name: Metric name
            value: Observed value
        """
        key = f"{variant_id}:{metric_name}"
        self._observations[experiment_id][key].append(value)

        # Update variant sample count
        if experiment_id in self._experiments:
            for variant in self._experiments[experiment_id].variants:
                if variant.id == variant_id:
                    variant.sample_count += 1
                    break

    def record_metric(
        self,
        experiment_id: str,
        user_id: str,
        metric_name: str,
        value: float,
    ):
        """Record a metric for a user.

        Args:
            experiment_id: Experiment ID
            user_id: User ID
            metric_name: Metric name
            value: Metric value
        """
        variant = self.get_variant(experiment_id, user_id)
        self.record_observation(experiment_id, variant.id, metric_name, value)

    def get_results(
        self,
        experiment_id: str,
        metric_name: Optional[str] = None,
    ) -> ExperimentResult:
        """Get experiment results.

        Args:
            experiment_id: Experiment ID
            metric_name: Specific metric (None = primary)

        Returns:
            ExperimentResult
        """
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment not found: {experiment_id}")

        experiment = self._experiments[experiment_id]
        metric = metric_name or experiment.primary_metric

        result = ExperimentResult(
            experiment_id=experiment_id,
            status=self._get_experiment_status(experiment),
        )

        # Collect observations per variant
        variant_values: Dict[str, List[float]] = {}
        for variant in experiment.variants:
            key = f"{variant.id}:{metric}"
            values = self._observations[experiment_id].get(key, [])
            variant_values[variant.id] = values
            result.samples_per_variant[variant.id] = len(values)
            result.total_samples += len(values)

            # Calculate metrics
            if values:
                result.metrics_by_variant[variant.id] = {
                    "mean": calculate_mean(values),
                    "std": calculate_std(values),
                    "count": len(values),
                    "min": min(values),
                    "max": max(values),
                }

        # Statistical analysis
        if len(experiment.variants) == 2:
            result = self._analyze_two_variants(result, experiment, variant_values)

        return result

    def _analyze_two_variants(
        self,
        result: ExperimentResult,
        experiment: ExperimentConfig,
        variant_values: Dict[str, List[float]],
    ) -> ExperimentResult:
        """Analyze results for two-variant experiment.

        Args:
            result: Result to update
            experiment: Experiment config
            variant_values: Values per variant

        Returns:
            Updated result
        """
        control = None
        treatment = None

        for variant in experiment.variants:
            if variant.variant_type == VariantType.CONTROL:
                control = variant
            else:
                treatment = variant

        if not control or not treatment:
            return result

        control_values = variant_values.get(control.id, [])
        treatment_values = variant_values.get(treatment.id, [])

        if len(control_values) >= experiment.min_sample_size and \
           len(treatment_values) >= experiment.min_sample_size:

            # Run t-test
            t_stat, p_value = welch_t_test(treatment_values, control_values)
            result.p_value = p_value
            result.significance_level = get_significance_level(p_value)

            # Calculate lift
            control_mean = calculate_mean(control_values)
            treatment_mean = calculate_mean(treatment_values)

            result.absolute_lift = treatment_mean - control_mean
            if control_mean != 0:
                result.relative_lift = (treatment_mean - control_mean) / control_mean

            # Confidence interval for difference
            result.confidence_interval = calculate_confidence_interval(
                [t - c for t, c in zip(treatment_values[:len(control_values)], control_values)],
                experiment.confidence_level,
            )

            # Determine winner
            if result.significance_level in [SignificanceLevel.HIGH, SignificanceLevel.VERY_HIGH]:
                if treatment_mean > control_mean:
                    result.winner = treatment.id
                else:
                    result.winner = control.id

        return result

    def _get_experiment_status(self, experiment: ExperimentConfig) -> ExperimentStatus:
        """Get experiment status.

        Args:
            experiment: Experiment config

        Returns:
            ExperimentStatus
        """
        if experiment.ended_at:
            return ExperimentStatus.COMPLETED
        elif experiment.started_at:
            return ExperimentStatus.RUNNING
        else:
            return ExperimentStatus.DRAFT

    def get_experiment(self, experiment_id: str) -> Optional[ExperimentConfig]:
        """Get experiment by ID.

        Args:
            experiment_id: Experiment ID

        Returns:
            ExperimentConfig or None
        """
        return self._experiments.get(experiment_id)

    def list_experiments(
        self,
        status: Optional[ExperimentStatus] = None,
    ) -> List[ExperimentConfig]:
        """List experiments.

        Args:
            status: Filter by status

        Returns:
            List of experiments
        """
        experiments = list(self._experiments.values())

        if status:
            experiments = [
                e for e in experiments
                if self._get_experiment_status(e) == status
            ]

        return experiments

    def delete_experiment(self, experiment_id: str):
        """Delete an experiment.

        Args:
            experiment_id: Experiment ID
        """
        self._experiments.pop(experiment_id, None)
        self._observations.pop(experiment_id, None)
        self._assignments.pop(experiment_id, None)


# ============== Multi-Armed Bandit ==============

class MultiArmedBandit:
    """Multi-armed bandit for adaptive traffic allocation."""

    def __init__(
        self,
        variants: List[Variant],
        exploration_rate: float = 0.1,
    ):
        """Initialize MAB.

        Args:
            variants: Available variants
            exploration_rate: Epsilon for exploration
        """
        self.variants = variants
        self.exploration_rate = exploration_rate

        self._rewards: Dict[str, List[float]] = {v.id: [] for v in variants}
        self._pulls: Dict[str, int] = {v.id: 0 for v in variants}

    def select_variant(self) -> Variant:
        """Select variant using epsilon-greedy.

        Returns:
            Selected variant
        """
        # Explore with probability epsilon
        if random.random() < self.exploration_rate:
            return random.choice(self.variants)

        # Exploit: choose best performing
        best_variant = None
        best_mean = -float('inf')

        for variant in self.variants:
            if self._pulls[variant.id] == 0:
                # Try untried variants
                return variant

            mean_reward = calculate_mean(self._rewards[variant.id])
            if mean_reward > best_mean:
                best_mean = mean_reward
                best_variant = variant

        return best_variant or self.variants[0]

    def record_reward(self, variant_id: str, reward: float):
        """Record reward for variant.

        Args:
            variant_id: Variant ID
            reward: Reward value
        """
        self._rewards[variant_id].append(reward)
        self._pulls[variant_id] += 1

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get statistics for all variants.

        Returns:
            Stats per variant
        """
        stats = {}
        for variant in self.variants:
            rewards = self._rewards[variant.id]
            stats[variant.id] = {
                "pulls": self._pulls[variant.id],
                "mean_reward": calculate_mean(rewards) if rewards else 0.0,
                "total_reward": sum(rewards),
            }
        return stats


class ThompsonSamplingBandit:
    """Thompson Sampling for Bayesian optimization."""

    def __init__(self, variants: List[Variant]):
        """Initialize Thompson Sampling.

        Args:
            variants: Available variants
        """
        self.variants = variants

        # Beta distribution parameters (successes, failures)
        self._alpha: Dict[str, float] = {v.id: 1.0 for v in variants}
        self._beta: Dict[str, float] = {v.id: 1.0 for v in variants}

    def select_variant(self) -> Variant:
        """Select variant using Thompson Sampling.

        Returns:
            Selected variant
        """
        best_variant = None
        best_sample = -float('inf')

        for variant in self.variants:
            # Sample from Beta distribution
            sample = np.random.beta(
                self._alpha[variant.id],
                self._beta[variant.id],
            )
            if sample > best_sample:
                best_sample = sample
                best_variant = variant

        return best_variant or self.variants[0]

    def record_outcome(self, variant_id: str, success: bool):
        """Record binary outcome.

        Args:
            variant_id: Variant ID
            success: Whether outcome was successful
        """
        if success:
            self._alpha[variant_id] += 1
        else:
            self._beta[variant_id] += 1

    def get_probabilities(self) -> Dict[str, float]:
        """Get win probabilities for each variant.

        Returns:
            Probability per variant
        """
        probs = {}
        for variant in self.variants:
            alpha = self._alpha[variant.id]
            beta = self._beta[variant.id]
            probs[variant.id] = alpha / (alpha + beta)
        return probs


# ============== Global Functions ==============

_default_manager: Optional[ExperimentManager] = None


def get_experiment_manager() -> ExperimentManager:
    """Get the global experiment manager.

    Returns:
        ExperimentManager instance
    """
    global _default_manager
    if _default_manager is None:
        _default_manager = ExperimentManager()
    return _default_manager


def create_experiment(
    name: str,
    control_config: Optional[Dict[str, Any]] = None,
    treatment_config: Optional[Dict[str, Any]] = None,
    traffic_split: float = 50.0,
    **kwargs,
) -> ExperimentConfig:
    """Create a new experiment.

    Args:
        name: Experiment name
        control_config: Control config
        treatment_config: Treatment config
        traffic_split: Traffic % for treatment
        **kwargs: Additional config

    Returns:
        ExperimentConfig
    """
    manager = get_experiment_manager()
    return manager.create_experiment(
        name=name,
        control_config=control_config,
        treatment_config=treatment_config,
        traffic_split=traffic_split,
        **kwargs,
    )


def get_variant(experiment_id: str, user_id: str) -> Variant:
    """Get variant for user.

    Args:
        experiment_id: Experiment ID
        user_id: User ID

    Returns:
        Variant
    """
    manager = get_experiment_manager()
    return manager.get_variant(experiment_id, user_id)


def record_metric(
    experiment_id: str,
    user_id: str,
    metric_name: str,
    value: float,
):
    """Record a metric.

    Args:
        experiment_id: Experiment ID
        user_id: User ID
        metric_name: Metric name
        value: Metric value
    """
    manager = get_experiment_manager()
    manager.record_metric(experiment_id, user_id, metric_name, value)


def get_experiment_results(experiment_id: str) -> ExperimentResult:
    """Get experiment results.

    Args:
        experiment_id: Experiment ID

    Returns:
        ExperimentResult
    """
    manager = get_experiment_manager()
    return manager.get_results(experiment_id)


def reset_default_manager() -> None:
    """Reset the global default manager for test isolation."""
    global _default_manager
    _default_manager = None
