"""Model Comparator - Side-by-side evaluation, performance matrix."""

import asyncio
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import structlog
import numpy as np

from evaluation.models import (
    ModelInfo,
    ComparisonResult,
    BenchmarkRun,
    TestCase,
    EvaluationResult,
)
from evaluation.pipeline import EvaluationPipeline, ModelRunner, get_evaluation_pipeline
from evaluation.benchmark import BenchmarkRunner, get_benchmark_runner

logger = structlog.get_logger(__name__)


# ============== Model Registry ==============

class ModelRegistry:
    """Registry for tracking models."""

    def __init__(self):
        """Initialize model registry."""
        self._models: Dict[str, ModelInfo] = {}
        self._runners: Dict[str, ModelRunner] = {}

    def register(
        self,
        model_id: str,
        name: str,
        provider: str,
        runner: Optional[ModelRunner] = None,
        **kwargs,
    ) -> ModelInfo:
        """Register a model.

        Args:
            model_id: Model identifier
            name: Model name
            provider: Provider name
            runner: Model runner
            **kwargs: Additional model info

        Returns:
            ModelInfo
        """
        model = ModelInfo(
            id=model_id,
            name=name,
            provider=provider,
            **kwargs,
        )
        self._models[model_id] = model

        if runner:
            self._runners[model_id] = runner

        logger.info(f"Registered model: {name}", model_id=model_id)
        return model

    def get(self, model_id: str) -> Optional[ModelInfo]:
        """Get model by ID.

        Args:
            model_id: Model ID

        Returns:
            ModelInfo or None
        """
        return self._models.get(model_id)

    def get_runner(self, model_id: str) -> Optional[ModelRunner]:
        """Get runner for model.

        Args:
            model_id: Model ID

        Returns:
            ModelRunner or None
        """
        return self._runners.get(model_id)

    def list(self, provider: Optional[str] = None) -> List[ModelInfo]:
        """List models.

        Args:
            provider: Filter by provider

        Returns:
            List of models
        """
        models = list(self._models.values())

        if provider:
            models = [m for m in models if m.provider == provider]

        return models

    def remove(self, model_id: str):
        """Remove a model.

        Args:
            model_id: Model ID
        """
        self._models.pop(model_id, None)
        self._runners.pop(model_id, None)


# ============== Model Comparator ==============

class ModelComparator:
    """Compares multiple models."""

    def __init__(
        self,
        pipeline: Optional[EvaluationPipeline] = None,
        benchmark_runner: Optional[BenchmarkRunner] = None,
        model_registry: Optional[ModelRegistry] = None,
    ):
        """Initialize model comparator.

        Args:
            pipeline: Evaluation pipeline
            benchmark_runner: Benchmark runner
            model_registry: Model registry
        """
        self.pipeline = pipeline or get_evaluation_pipeline()
        self.benchmark_runner = benchmark_runner or get_benchmark_runner()
        self.model_registry = model_registry or ModelRegistry()

        self._comparisons: List[ComparisonResult] = []

    async def compare_on_test_cases(
        self,
        model_ids: List[str],
        test_cases: List[TestCase],
    ) -> ComparisonResult:
        """Compare models on specific test cases.

        Args:
            model_ids: List of model IDs
            test_cases: Test cases to evaluate

        Returns:
            ComparisonResult
        """
        # Get model info
        models = []
        for model_id in model_ids:
            model = self.model_registry.get(model_id)
            if model:
                models.append(model)

        result = ComparisonResult(models=models)

        # Run evaluations for each model
        for model_id in model_ids:
            runner = self.model_registry.get_runner(model_id)
            if not runner:
                logger.warning(f"No runner for model: {model_id}")
                continue

            self.pipeline.set_model_runner(runner)
            scores_sum: Dict[str, float] = {}
            scores_count: Dict[str, int] = {}

            for case in test_cases:
                eval_result = await self.pipeline.evaluate_single(case, model_id)

                for key, value in eval_result.scores.items():
                    if isinstance(value, (int, float)):
                        scores_sum[key] = scores_sum.get(key, 0) + value
                        scores_count[key] = scores_count.get(key, 0) + 1

            # Average scores
            avg_scores = {
                key: scores_sum[key] / scores_count[key]
                for key in scores_sum
            }
            result.scores_by_model[model_id] = avg_scores

        # Calculate rankings
        result = self._calculate_rankings(result)

        self._comparisons.append(result)
        return result

    async def compare_on_benchmark(
        self,
        model_ids: List[str],
        benchmark_id: str,
    ) -> ComparisonResult:
        """Compare models on a benchmark.

        Args:
            model_ids: List of model IDs
            benchmark_id: Benchmark ID

        Returns:
            ComparisonResult
        """
        models = []
        runs: Dict[str, BenchmarkRun] = {}

        for model_id in model_ids:
            model = self.model_registry.get(model_id)
            if model:
                models.append(model)

            runner = self.model_registry.get_runner(model_id)
            if runner:
                run = await self.benchmark_runner.run(benchmark_id, runner, model_id)
                runs[model_id] = run

        result = ComparisonResult(
            models=models,
            benchmark_id=benchmark_id,
        )

        # Extract scores from runs
        for model_id, run in runs.items():
            result.scores_by_model[model_id] = run.scores.copy()
            result.scores_by_model[model_id]["overall_score"] = run.overall_score
            result.scores_by_model[model_id]["pass_rate"] = (
                run.passed_cases / run.total_cases if run.total_cases > 0 else 0
            )

        # Calculate rankings
        result = self._calculate_rankings(result)

        # Calculate costs
        result = self._calculate_costs(result)

        self._comparisons.append(result)
        return result

    def _calculate_rankings(self, result: ComparisonResult) -> ComparisonResult:
        """Calculate model rankings.

        Args:
            result: Comparison result to update

        Returns:
            Updated result
        """
        if not result.scores_by_model:
            return result

        # Get all metrics
        all_metrics = set()
        for scores in result.scores_by_model.values():
            all_metrics.update(scores.keys())

        # Overall ranking by average score
        overall_scores = {}
        for model_id, scores in result.scores_by_model.items():
            if scores:
                overall_scores[model_id] = sum(scores.values()) / len(scores)

        result.overall_ranking = sorted(
            overall_scores.keys(),
            key=lambda x: overall_scores[x],
            reverse=True,
        )

        # Ranking by each metric
        for metric in all_metrics:
            metric_scores = {
                model_id: scores.get(metric, 0)
                for model_id, scores in result.scores_by_model.items()
            }
            result.ranking_by_metric[metric] = sorted(
                metric_scores.keys(),
                key=lambda x: metric_scores[x],
                reverse=True,
            )

        # Determine winner
        if result.overall_ranking:
            result.winner = result.overall_ranking[0]

            # Find winning metrics
            for metric, ranking in result.ranking_by_metric.items():
                if ranking and ranking[0] == result.winner:
                    result.winning_metrics.append(metric)

        return result

    def _calculate_costs(self, result: ComparisonResult) -> ComparisonResult:
        """Calculate cost analysis.

        Args:
            result: Comparison result to update

        Returns:
            Updated result
        """
        for model in result.models:
            # Estimate cost per 1K tokens
            avg_cost = (model.input_cost_per_1k + model.output_cost_per_1k) / 2
            result.cost_by_model[model.id] = avg_cost

            # Cost efficiency = score per dollar
            if model.id in result.scores_by_model:
                overall = result.scores_by_model[model.id].get("overall_score", 0)
                if avg_cost > 0:
                    result.cost_efficiency[model.id] = overall / avg_cost
                else:
                    result.cost_efficiency[model.id] = overall * 1000

        return result

    def get_performance_matrix(
        self,
        model_ids: List[str],
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Get performance matrix for models.

        Args:
            model_ids: Model IDs
            metrics: Metrics to include

        Returns:
            Matrix as nested dict
        """
        matrix = {}

        # Find latest comparison with these models
        for comparison in reversed(self._comparisons):
            model_set = {m.id for m in comparison.models}
            if all(m in model_set for m in model_ids):
                for model_id in model_ids:
                    scores = comparison.scores_by_model.get(model_id, {})
                    if metrics:
                        scores = {k: v for k, v in scores.items() if k in metrics}
                    matrix[model_id] = scores
                break

        return matrix

    def get_best_model(
        self,
        metric: str = "overall_score",
        max_cost: Optional[float] = None,
    ) -> Optional[str]:
        """Get the best model based on criteria.

        Args:
            metric: Metric to optimize
            max_cost: Maximum cost constraint

        Returns:
            Best model ID or None
        """
        if not self._comparisons:
            return None

        # Use latest comparison
        comparison = self._comparisons[-1]

        candidates = []
        for model_id, scores in comparison.scores_by_model.items():
            cost = comparison.cost_by_model.get(model_id, 0)

            if max_cost is not None and cost > max_cost:
                continue

            score = scores.get(metric, 0)
            candidates.append((model_id, score))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    def generate_comparison_report(
        self,
        comparison: ComparisonResult,
    ) -> Dict[str, Any]:
        """Generate comparison report.

        Args:
            comparison: Comparison result

        Returns:
            Report dict
        """
        report = {
            "summary": {
                "models_compared": len(comparison.models),
                "winner": comparison.winner,
                "winning_metrics": comparison.winning_metrics,
            },
            "rankings": {
                "overall": comparison.overall_ranking,
                "by_metric": comparison.ranking_by_metric,
            },
            "scores": comparison.scores_by_model,
            "cost_analysis": {
                "cost_by_model": comparison.cost_by_model,
                "cost_efficiency": comparison.cost_efficiency,
            },
            "models": [
                {
                    "id": m.id,
                    "name": m.name,
                    "provider": m.provider,
                }
                for m in comparison.models
            ],
        }

        return report


# ============== Side-by-Side Evaluator ==============

class SideBySideEvaluator:
    """Side-by-side comparison of model outputs."""

    def __init__(self, pipeline: Optional[EvaluationPipeline] = None):
        """Initialize side-by-side evaluator.

        Args:
            pipeline: Evaluation pipeline
        """
        self.pipeline = pipeline or get_evaluation_pipeline()

    async def evaluate_pair(
        self,
        input_text: str,
        output_a: str,
        output_b: str,
        model_a_id: str = "model_a",
        model_b_id: str = "model_b",
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate a pair of outputs.

        Args:
            input_text: Input text
            output_a: First model output
            output_b: Second model output
            model_a_id: First model ID
            model_b_id: Second model ID
            reference_text: Reference text

        Returns:
            Comparison results
        """
        case = TestCase(input_text=input_text, expected_output=reference_text)

        result_a = await self.pipeline.evaluate_single(case, model_a_id, output_a)
        result_b = await self.pipeline.evaluate_single(case, model_b_id, output_b)

        # Determine winner for each metric
        metric_winners = {}
        for key in set(result_a.scores.keys()) | set(result_b.scores.keys()):
            score_a = result_a.scores.get(key, 0)
            score_b = result_b.scores.get(key, 0)

            if score_a > score_b:
                metric_winners[key] = model_a_id
            elif score_b > score_a:
                metric_winners[key] = model_b_id
            else:
                metric_winners[key] = "tie"

        # Overall winner
        total_a = sum(result_a.scores.values())
        total_b = sum(result_b.scores.values())

        if total_a > total_b:
            overall_winner = model_a_id
        elif total_b > total_a:
            overall_winner = model_b_id
        else:
            overall_winner = "tie"

        return {
            "input": input_text,
            "outputs": {
                model_a_id: output_a,
                model_b_id: output_b,
            },
            "scores": {
                model_a_id: result_a.scores,
                model_b_id: result_b.scores,
            },
            "metric_winners": metric_winners,
            "overall_winner": overall_winner,
            "margin": abs(total_a - total_b),
        }

    async def evaluate_batch(
        self,
        comparisons: List[Dict[str, str]],
        model_a_id: str = "model_a",
        model_b_id: str = "model_b",
    ) -> Dict[str, Any]:
        """Evaluate a batch of comparisons.

        Args:
            comparisons: List of {input, output_a, output_b, reference?}
            model_a_id: First model ID
            model_b_id: Second model ID

        Returns:
            Aggregated results
        """
        results = []

        for comp in comparisons:
            result = await self.evaluate_pair(
                input_text=comp["input"],
                output_a=comp["output_a"],
                output_b=comp["output_b"],
                model_a_id=model_a_id,
                model_b_id=model_b_id,
                reference_text=comp.get("reference"),
            )
            results.append(result)

        # Aggregate
        wins = {model_a_id: 0, model_b_id: 0, "tie": 0}
        for r in results:
            wins[r["overall_winner"]] += 1

        return {
            "total_comparisons": len(results),
            "wins": wins,
            "win_rate": {
                model_a_id: wins[model_a_id] / len(results) if results else 0,
                model_b_id: wins[model_b_id] / len(results) if results else 0,
            },
            "detailed_results": results,
        }


# ============== Cost-Quality Analyzer ==============

class CostQualityAnalyzer:
    """Analyzes cost vs quality trade-offs."""

    def __init__(self, comparator: Optional[ModelComparator] = None):
        """Initialize analyzer.

        Args:
            comparator: Model comparator
        """
        self.comparator = comparator or ModelComparator()

    def analyze_pareto_frontier(
        self,
        comparison: ComparisonResult,
        quality_metric: str = "overall_score",
    ) -> List[str]:
        """Find models on the Pareto frontier.

        Args:
            comparison: Comparison result
            quality_metric: Quality metric name

        Returns:
            List of model IDs on frontier
        """
        points = []
        for model_id, scores in comparison.scores_by_model.items():
            quality = scores.get(quality_metric, 0)
            cost = comparison.cost_by_model.get(model_id, 0)
            points.append((model_id, cost, quality))

        # Find Pareto optimal points (minimize cost, maximize quality)
        pareto = []
        for model_id, cost, quality in points:
            is_dominated = False
            for other_id, other_cost, other_quality in points:
                if other_id != model_id:
                    # Other dominates if better on both dimensions
                    if other_cost <= cost and other_quality >= quality:
                        if other_cost < cost or other_quality > quality:
                            is_dominated = True
                            break

            if not is_dominated:
                pareto.append(model_id)

        return pareto

    def recommend_model(
        self,
        comparison: ComparisonResult,
        budget: Optional[float] = None,
        min_quality: Optional[float] = None,
        quality_metric: str = "overall_score",
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Recommend a model based on constraints.

        Args:
            comparison: Comparison result
            budget: Maximum cost
            min_quality: Minimum quality score
            quality_metric: Quality metric name

        Returns:
            (model_id, recommendation_details) or None
        """
        candidates = []

        for model_id, scores in comparison.scores_by_model.items():
            quality = scores.get(quality_metric, 0)
            cost = comparison.cost_by_model.get(model_id, 0)

            # Apply constraints
            if budget is not None and cost > budget:
                continue
            if min_quality is not None and quality < min_quality:
                continue

            efficiency = quality / cost if cost > 0 else quality * 1000
            candidates.append({
                "model_id": model_id,
                "quality": quality,
                "cost": cost,
                "efficiency": efficiency,
            })

        if not candidates:
            return None

        # Sort by efficiency
        candidates.sort(key=lambda x: x["efficiency"], reverse=True)
        best = candidates[0]

        return best["model_id"], {
            "quality": best["quality"],
            "cost": best["cost"],
            "efficiency": best["efficiency"],
            "reason": f"Best cost-efficiency ({best['efficiency']:.2f}) within constraints",
        }


# ============== Global Functions ==============

_default_comparator: Optional[ModelComparator] = None
_default_registry: Optional[ModelRegistry] = None


def get_model_comparator() -> ModelComparator:
    """Get the global model comparator.

    Returns:
        ModelComparator instance
    """
    global _default_comparator
    if _default_comparator is None:
        _default_comparator = ModelComparator()
    return _default_comparator


def get_model_registry() -> ModelRegistry:
    """Get the global model registry.

    Returns:
        ModelRegistry instance
    """
    global _default_registry
    if _default_registry is None:
        _default_registry = ModelRegistry()
    return _default_registry


def register_model(
    model_id: str,
    name: str,
    provider: str,
    runner: Optional[ModelRunner] = None,
    **kwargs,
) -> ModelInfo:
    """Register a model.

    Args:
        model_id: Model ID
        name: Model name
        provider: Provider name
        runner: Model runner
        **kwargs: Additional info

    Returns:
        ModelInfo
    """
    registry = get_model_registry()
    return registry.register(model_id, name, provider, runner, **kwargs)


async def compare_models(
    model_ids: List[str],
    test_cases: List[TestCase],
) -> ComparisonResult:
    """Compare models on test cases.

    Args:
        model_ids: Model IDs
        test_cases: Test cases

    Returns:
        ComparisonResult
    """
    comparator = get_model_comparator()
    return await comparator.compare_on_test_cases(model_ids, test_cases)


def reset_default_comparator() -> None:
    """Reset the global default comparator for test isolation."""
    global _default_comparator
    _default_comparator = None


def reset_default_registry() -> None:
    """Reset the global default registry for test isolation."""
    global _default_registry
    _default_registry = None
