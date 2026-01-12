"""Evaluation Pipeline - Batch evaluation, test case management."""

import asyncio
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Type

import structlog

from evaluation.models import (
    EvaluationStatus,
    TestCase,
    TestSuite,
    EvaluationTask,
    EvaluationResult,
    QualityResult,
    HallucinationResult,
)
from evaluation.quality import QualityEvaluator, get_quality_evaluator
from evaluation.hallucination import HallucinationDetector, get_hallucination_detector

logger = structlog.get_logger(__name__)


# ============== Evaluator Interface ==============

class Evaluator(ABC):
    """Abstract base class for evaluators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Evaluator name."""
        pass

    @abstractmethod
    async def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate input/output pair.

        Args:
            input_text: Input text
            output_text: Output text
            reference_text: Reference answer
            context: Additional context

        Returns:
            Evaluation results dict
        """
        pass


class QualityScoreEvaluator(Evaluator):
    """Evaluator using quality metrics."""

    def __init__(self):
        self._evaluator = get_quality_evaluator()

    @property
    def name(self) -> str:
        return "quality"

    async def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        result = self._evaluator.evaluate(input_text, output_text, reference_text)
        return {
            "overall_score": result.overall_score,
            "bleu_score": result.bleu_score,
            "rouge_scores": result.rouge_scores,
            "semantic_similarity": result.semantic_similarity,
            "dimension_scores": {s.dimension.value: s.score for s in result.scores},
        }


class HallucinationEvaluator(Evaluator):
    """Evaluator for hallucination detection."""

    def __init__(self):
        self._detector = get_hallucination_detector()

    @property
    def name(self) -> str:
        return "hallucination"

    async def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        source_texts = context.get("source_texts", []) if context else []
        if reference_text:
            source_texts.append(reference_text)

        result = self._detector.detect(output_text, source_texts, input_text)
        return {
            "hallucination_score": result.hallucination_score,
            "grounding_score": result.grounding_score,
            "has_factual_errors": result.has_factual_errors,
            "has_contradictions": result.has_contradictions,
            "hallucination_count": len(result.hallucination_spans),
        }


class ExactMatchEvaluator(Evaluator):
    """Evaluator for exact match scoring."""

    @property
    def name(self) -> str:
        return "exact_match"

    async def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not reference_text:
            return {"exact_match": 0.0, "normalized_match": 0.0}

        # Exact match
        exact = 1.0 if output_text.strip() == reference_text.strip() else 0.0

        # Normalized match (lowercase, whitespace)
        out_norm = " ".join(output_text.lower().split())
        ref_norm = " ".join(reference_text.lower().split())
        normalized = 1.0 if out_norm == ref_norm else 0.0

        return {
            "exact_match": exact,
            "normalized_match": normalized,
        }


class LengthEvaluator(Evaluator):
    """Evaluator for response length."""

    @property
    def name(self) -> str:
        return "length"

    async def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        words = len(output_text.split())
        chars = len(output_text)
        sentences = len([s for s in output_text.split('.') if s.strip()])

        result = {
            "word_count": words,
            "char_count": chars,
            "sentence_count": sentences,
        }

        if reference_text:
            ref_words = len(reference_text.split())
            result["length_ratio"] = words / ref_words if ref_words > 0 else 0.0

        return result


class CustomEvaluator(Evaluator):
    """Custom evaluator using user-defined function."""

    def __init__(
        self,
        name: str,
        eval_func: Callable,
    ):
        """Initialize custom evaluator.

        Args:
            name: Evaluator name
            eval_func: Evaluation function
        """
        self._name = name
        self._eval_func = eval_func

    @property
    def name(self) -> str:
        return self._name

    async def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if asyncio.iscoroutinefunction(self._eval_func):
            return await self._eval_func(input_text, output_text, reference_text, context)
        return self._eval_func(input_text, output_text, reference_text, context)


# ============== Model Runner ==============

class ModelRunner(ABC):
    """Abstract interface for running models."""

    @abstractmethod
    async def run(
        self,
        input_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run model on input.

        Args:
            input_text: Input text
            context: Additional context

        Returns:
            Model output
        """
        pass


class MockModelRunner(ModelRunner):
    """Mock model runner for testing."""

    def __init__(self, responses: Optional[Dict[str, str]] = None):
        """Initialize mock runner.

        Args:
            responses: Predefined responses
        """
        self.responses = responses or {}

    async def run(
        self,
        input_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        if input_text in self.responses:
            return self.responses[input_text]
        return f"Mock response for: {input_text[:50]}"


class CallableModelRunner(ModelRunner):
    """Model runner using a callable."""

    def __init__(self, func: Callable):
        """Initialize callable runner.

        Args:
            func: Function to call model
        """
        self._func = func

    async def run(
        self,
        input_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        if asyncio.iscoroutinefunction(self._func):
            return await self._func(input_text, context)
        return self._func(input_text, context)


# ============== Test Suite Manager ==============

class TestSuiteManager:
    """Manages test suites and cases."""

    def __init__(self):
        """Initialize test suite manager."""
        self._suites: Dict[str, TestSuite] = {}

    def create_suite(
        self,
        name: str,
        description: str = "",
        **kwargs,
    ) -> TestSuite:
        """Create a new test suite.

        Args:
            name: Suite name
            description: Description
            **kwargs: Additional config

        Returns:
            TestSuite
        """
        suite = TestSuite(name=name, description=description, **kwargs)
        self._suites[suite.id] = suite
        return suite

    def add_test_case(
        self,
        suite_id: str,
        input_text: str,
        expected_output: Optional[str] = None,
        name: str = "",
        **kwargs,
    ) -> TestCase:
        """Add test case to suite.

        Args:
            suite_id: Suite ID
            input_text: Input text
            expected_output: Expected output
            name: Test case name
            **kwargs: Additional config

        Returns:
            TestCase
        """
        if suite_id not in self._suites:
            raise ValueError(f"Suite not found: {suite_id}")

        case = TestCase(
            input_text=input_text,
            expected_output=expected_output,
            name=name,
            **kwargs,
        )

        self._suites[suite_id].test_cases.append(case)
        return case

    def get_suite(self, suite_id: str) -> Optional[TestSuite]:
        """Get suite by ID.

        Args:
            suite_id: Suite ID

        Returns:
            TestSuite or None
        """
        return self._suites.get(suite_id)

    def list_suites(self) -> List[TestSuite]:
        """List all suites.

        Returns:
            List of suites
        """
        return list(self._suites.values())

    def delete_suite(self, suite_id: str):
        """Delete a suite.

        Args:
            suite_id: Suite ID
        """
        self._suites.pop(suite_id, None)

    def import_suite(self, data: Dict[str, Any]) -> TestSuite:
        """Import suite from dict.

        Args:
            data: Suite data

        Returns:
            TestSuite
        """
        suite = TestSuite(**data)
        self._suites[suite.id] = suite
        return suite

    def export_suite(self, suite_id: str) -> Dict[str, Any]:
        """Export suite to dict.

        Args:
            suite_id: Suite ID

        Returns:
            Suite data dict
        """
        suite = self._suites.get(suite_id)
        if not suite:
            raise ValueError(f"Suite not found: {suite_id}")
        return suite.model_dump()


# ============== Evaluation Pipeline ==============

class EvaluationPipeline:
    """Pipeline for running evaluations."""

    def __init__(
        self,
        evaluators: Optional[List[Evaluator]] = None,
        model_runner: Optional[ModelRunner] = None,
        max_concurrent: int = 10,
        timeout_seconds: float = 60.0,
    ):
        """Initialize evaluation pipeline.

        Args:
            evaluators: List of evaluators
            model_runner: Model runner
            max_concurrent: Max concurrent evaluations
            timeout_seconds: Timeout per evaluation
        """
        self.evaluators = evaluators or [
            QualityScoreEvaluator(),
            HallucinationEvaluator(),
            ExactMatchEvaluator(),
            LengthEvaluator(),
        ]
        self.model_runner = model_runner
        self.max_concurrent = max_concurrent
        self.timeout_seconds = timeout_seconds

        self._results: Dict[str, List[EvaluationResult]] = {}
        self._listeners: List[Callable] = []

    def add_evaluator(self, evaluator: Evaluator):
        """Add an evaluator.

        Args:
            evaluator: Evaluator to add
        """
        self.evaluators.append(evaluator)

    def set_model_runner(self, runner: ModelRunner):
        """Set model runner.

        Args:
            runner: Model runner
        """
        self.model_runner = runner

    async def evaluate_single(
        self,
        test_case: TestCase,
        model_id: str = "default",
        output_text: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate a single test case.

        Args:
            test_case: Test case to evaluate
            model_id: Model identifier
            output_text: Pre-generated output (optional)

        Returns:
            EvaluationResult
        """
        start_time = time.perf_counter()

        # Generate output if not provided
        if output_text is None:
            if self.model_runner is None:
                raise ValueError("No model runner configured")

            try:
                output_text = await asyncio.wait_for(
                    self.model_runner.run(
                        test_case.input_text,
                        {"context": test_case.context},
                    ),
                    timeout=self.timeout_seconds,
                )
            except asyncio.TimeoutError:
                return EvaluationResult(
                    task_id="",
                    test_case_id=test_case.id,
                    model_id=model_id,
                    input_text=test_case.input_text,
                    output_text="",
                    passed=False,
                    error="Timeout",
                )
            except Exception as e:
                return EvaluationResult(
                    task_id="",
                    test_case_id=test_case.id,
                    model_id=model_id,
                    input_text=test_case.input_text,
                    output_text="",
                    passed=False,
                    error=str(e),
                )

        # Run all evaluators
        all_scores: Dict[str, float] = {}
        context = {
            "context": test_case.context,
            "ground_truth_facts": test_case.ground_truth_facts,
        }

        for evaluator in self.evaluators:
            try:
                scores = await evaluator.evaluate(
                    test_case.input_text,
                    output_text,
                    test_case.expected_output,
                    context,
                )
                for key, value in scores.items():
                    if isinstance(value, (int, float)):
                        all_scores[f"{evaluator.name}_{key}"] = value
            except Exception as e:
                logger.error(f"Evaluator {evaluator.name} failed: {e}")

        latency = (time.perf_counter() - start_time) * 1000

        return EvaluationResult(
            task_id="",
            test_case_id=test_case.id,
            model_id=model_id,
            input_text=test_case.input_text,
            output_text=output_text,
            scores=all_scores,
            passed=True,
            latency_ms=latency,
        )

    async def evaluate_suite(
        self,
        suite: TestSuite,
        model_id: str = "default",
        parallel: bool = True,
    ) -> List[EvaluationResult]:
        """Evaluate all test cases in a suite.

        Args:
            suite: Test suite
            model_id: Model identifier
            parallel: Run in parallel

        Returns:
            List of results
        """
        if parallel:
            semaphore = asyncio.Semaphore(self.max_concurrent)

            async def eval_with_semaphore(case: TestCase) -> EvaluationResult:
                async with semaphore:
                    return await self.evaluate_single(case, model_id)

            tasks = [eval_with_semaphore(case) for case in suite.test_cases]
            results = await asyncio.gather(*tasks)
        else:
            results = []
            for case in suite.test_cases:
                result = await self.evaluate_single(case, model_id)
                results.append(result)

        # Store results
        self._results[suite.id] = results

        return results

    async def run_task(self, task: EvaluationTask) -> List[EvaluationResult]:
        """Run an evaluation task.

        Args:
            task: Evaluation task

        Returns:
            List of results
        """
        task.status = EvaluationStatus.RUNNING
        task.started_at = datetime.utcnow()

        all_results = []

        try:
            total_cases = len(task.test_cases)

            for i, case in enumerate(task.test_cases):
                for model_id in task.model_ids or ["default"]:
                    result = await self.evaluate_single(case, model_id)
                    result.task_id = task.id
                    all_results.append(result)

                    # Notify listeners
                    await self._notify_listeners(result)

                task.progress = (i + 1) / total_cases

            task.status = EvaluationStatus.COMPLETED
        except Exception as e:
            task.status = EvaluationStatus.FAILED
            logger.error(f"Task failed: {e}")

        task.completed_at = datetime.utcnow()
        return all_results

    def get_results(self, suite_id: str) -> List[EvaluationResult]:
        """Get results for a suite.

        Args:
            suite_id: Suite ID

        Returns:
            List of results
        """
        return self._results.get(suite_id, [])

    def get_summary(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Get summary of results.

        Args:
            results: List of results

        Returns:
            Summary dict
        """
        if not results:
            return {}

        total = len(results)
        passed = sum(1 for r in results if r.passed)

        # Aggregate scores
        score_sums: Dict[str, float] = {}
        score_counts: Dict[str, int] = {}

        for result in results:
            for key, value in result.scores.items():
                score_sums[key] = score_sums.get(key, 0) + value
                score_counts[key] = score_counts.get(key, 0) + 1

        avg_scores = {
            key: score_sums[key] / score_counts[key]
            for key in score_sums
        }

        # Latency stats
        latencies = [r.latency_ms for r in results if r.latency_ms > 0]

        return {
            "total_cases": total,
            "passed_cases": passed,
            "failed_cases": total - passed,
            "pass_rate": passed / total if total > 0 else 0.0,
            "avg_scores": avg_scores,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
            "min_latency_ms": min(latencies) if latencies else 0.0,
            "max_latency_ms": max(latencies) if latencies else 0.0,
        }

    def on_result(self, callback: Callable):
        """Register result listener.

        Args:
            callback: Callback function(result)
        """
        self._listeners.append(callback)

    async def _notify_listeners(self, result: EvaluationResult):
        """Notify listeners of new result."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(result)
                else:
                    listener(result)
            except Exception as e:
                logger.error(f"Listener error: {e}")


# ============== Global Functions ==============

_default_pipeline: Optional[EvaluationPipeline] = None
_default_suite_manager: Optional[TestSuiteManager] = None


def get_evaluation_pipeline() -> EvaluationPipeline:
    """Get the global evaluation pipeline.

    Returns:
        EvaluationPipeline instance
    """
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = EvaluationPipeline()
    return _default_pipeline


def get_suite_manager() -> TestSuiteManager:
    """Get the global test suite manager.

    Returns:
        TestSuiteManager instance
    """
    global _default_suite_manager
    if _default_suite_manager is None:
        _default_suite_manager = TestSuiteManager()
    return _default_suite_manager


def reset_evaluation_pipeline() -> None:
    """Reset the global evaluation pipeline for test isolation."""
    global _default_pipeline, _default_suite_manager
    _default_pipeline = None
    _default_suite_manager = None


async def evaluate_text(
    input_text: str,
    output_text: str,
    reference_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a single input/output pair.

    Args:
        input_text: Input text
        output_text: Output text
        reference_text: Reference text

    Returns:
        Evaluation scores
    """
    pipeline = get_evaluation_pipeline()
    case = TestCase(input_text=input_text, expected_output=reference_text)
    result = await pipeline.evaluate_single(case, output_text=output_text)
    return result.scores
