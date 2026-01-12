"""
RAG Evaluation Module using RAGAS-inspired metrics.

Provides metrics for evaluating RAG pipeline quality:
- Faithfulness: Is the answer grounded in the retrieved context?
- Answer Relevancy: Is the answer relevant to the question?
- Context Precision: Are the relevant documents ranked higher?
- Context Recall: Are all relevant documents retrieved?

Reference: https://docs.ragas.io/
"""
import asyncio
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from enum import Enum
import structlog

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from .config import SearchKBConfig, get_config

logger = structlog.get_logger(__name__)


class EvaluationMetric(Enum):
    """Available evaluation metrics."""
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXT_PRECISION = "context_precision"
    CONTEXT_RECALL = "context_recall"


@dataclass
class EvaluationSample:
    """A single sample for RAG evaluation."""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: Optional[str] = None  # Required for context_recall
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Result of evaluating a single sample."""
    sample: EvaluationSample
    scores: Dict[str, float] = field(default_factory=dict)
    explanations: Dict[str, str] = field(default_factory=dict)

    @property
    def overall_score(self) -> float:
        """Calculate weighted average of all scores."""
        if not self.scores:
            return 0.0
        return sum(self.scores.values()) / len(self.scores)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.sample.question,
            "answer": self.sample.answer,
            "contexts_count": len(self.sample.contexts),
            "scores": self.scores,
            "overall_score": self.overall_score,
            "explanations": self.explanations,
        }


@dataclass
class EvaluationReport:
    """Aggregated evaluation report for multiple samples."""
    results: List[EvaluationResult]
    metrics_enabled: List[str]

    @property
    def average_scores(self) -> Dict[str, float]:
        """Calculate average score for each metric."""
        if not self.results:
            return {}

        averages = {}
        for metric in self.metrics_enabled:
            scores = [r.scores.get(metric, 0) for r in self.results if metric in r.scores]
            if scores:
                averages[metric] = sum(scores) / len(scores)
        return averages

    @property
    def overall_score(self) -> float:
        """Calculate overall average score."""
        avg_scores = self.average_scores
        if not avg_scores:
            return 0.0
        return sum(avg_scores.values()) / len(avg_scores)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_samples": len(self.results),
            "metrics_enabled": self.metrics_enabled,
            "average_scores": self.average_scores,
            "overall_score": self.overall_score,
            "results": [r.to_dict() for r in self.results],
        }


class RAGEvaluator:
    """
    RAG Pipeline Evaluator using RAGAS-inspired metrics.

    Supports evaluation with or without LLM:
    - With LLM: Full RAGAS metrics (faithfulness, answer relevancy, etc.)
    - Without LLM: Heuristic-based metrics (lexical overlap, context coverage)
    """

    # Prompts for LLM-based evaluation
    FAITHFULNESS_PROMPT = """Given the following context and answer, evaluate if the answer is faithful to the context.
A faithful answer only contains information that can be directly inferred from the context.

Context:
{context}

Answer:
{answer}

Rate the faithfulness from 0 to 1 where:
- 1.0: Completely faithful, all claims are supported by context
- 0.5: Partially faithful, some claims are not supported
- 0.0: Not faithful, contains claims not in context

Respond with ONLY a number between 0 and 1."""

    RELEVANCY_PROMPT = """Given the following question and answer, evaluate how relevant the answer is to the question.

Question:
{question}

Answer:
{answer}

Rate the relevancy from 0 to 1 where:
- 1.0: Perfectly relevant, directly answers the question
- 0.5: Partially relevant, addresses some aspects
- 0.0: Not relevant, does not address the question

Respond with ONLY a number between 0 and 1."""

    CONTEXT_PRECISION_PROMPT = """Given the question and contexts, evaluate if the relevant contexts are ranked higher.

Question:
{question}

Contexts (in order):
{contexts}

For each context, determine if it's relevant to answering the question.
Calculate precision as: (relevant contexts in top positions) / (total contexts)

Respond with ONLY a number between 0 and 1 representing the precision score."""

    def __init__(
        self,
        config: Optional[SearchKBConfig] = None,
        llm_client: Optional[Any] = None,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize RAG Evaluator.

        Args:
            config: SearchKBConfig instance
            llm_client: OpenAI client for LLM-based evaluation
            model: Model to use for LLM evaluation
        """
        self.config = config or get_config()
        self._llm_client = llm_client
        self._model = model
        self._use_llm = llm_client is not None

    async def evaluate_sample(
        self,
        sample: EvaluationSample,
        metrics: Optional[List[EvaluationMetric]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single sample.

        Args:
            sample: EvaluationSample to evaluate
            metrics: List of metrics to compute (default: all applicable)

        Returns:
            EvaluationResult with scores and explanations
        """
        if metrics is None:
            metrics = [
                EvaluationMetric.FAITHFULNESS,
                EvaluationMetric.ANSWER_RELEVANCY,
                EvaluationMetric.CONTEXT_PRECISION,
            ]
            if sample.ground_truth:
                metrics.append(EvaluationMetric.CONTEXT_RECALL)

        result = EvaluationResult(sample=sample)

        for metric in metrics:
            try:
                if self._use_llm:
                    score, explanation = await self._evaluate_with_llm(sample, metric)
                else:
                    score, explanation = self._evaluate_heuristic(sample, metric)

                result.scores[metric.value] = score
                result.explanations[metric.value] = explanation

            except Exception as e:
                logger.error(
                    "evaluation_failed",
                    metric=metric.value,
                    error=str(e)
                )
                result.scores[metric.value] = 0.0
                result.explanations[metric.value] = f"Error: {str(e)}"

        return result

    async def evaluate_batch(
        self,
        samples: List[EvaluationSample],
        metrics: Optional[List[EvaluationMetric]] = None
    ) -> EvaluationReport:
        """
        Evaluate multiple samples.

        Args:
            samples: List of EvaluationSamples
            metrics: Metrics to compute

        Returns:
            EvaluationReport with aggregated results
        """
        if not samples:
            return EvaluationReport(results=[], metrics_enabled=[])

        # Evaluate all samples concurrently
        tasks = [self.evaluate_sample(s, metrics) for s in samples]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out exceptions
        valid_results = [r for r in results if isinstance(r, EvaluationResult)]

        metrics_enabled = [m.value for m in (metrics or [
            EvaluationMetric.FAITHFULNESS,
            EvaluationMetric.ANSWER_RELEVANCY,
            EvaluationMetric.CONTEXT_PRECISION,
        ])]

        report = EvaluationReport(
            results=valid_results,
            metrics_enabled=metrics_enabled
        )

        logger.info(
            "batch_evaluation_complete",
            num_samples=len(samples),
            successful=len(valid_results),
            overall_score=report.overall_score
        )

        return report

    async def _evaluate_with_llm(
        self,
        sample: EvaluationSample,
        metric: EvaluationMetric
    ) -> tuple[float, str]:
        """Evaluate using LLM."""
        if not self._llm_client:
            return self._evaluate_heuristic(sample, metric)

        try:
            if metric == EvaluationMetric.FAITHFULNESS:
                prompt = self.FAITHFULNESS_PROMPT.format(
                    context="\n".join(sample.contexts),
                    answer=sample.answer
                )
            elif metric == EvaluationMetric.ANSWER_RELEVANCY:
                prompt = self.RELEVANCY_PROMPT.format(
                    question=sample.question,
                    answer=sample.answer
                )
            elif metric == EvaluationMetric.CONTEXT_PRECISION:
                contexts_str = "\n".join([
                    f"{i+1}. {ctx[:200]}..." if len(ctx) > 200 else f"{i+1}. {ctx}"
                    for i, ctx in enumerate(sample.contexts)
                ])
                prompt = self.CONTEXT_PRECISION_PROMPT.format(
                    question=sample.question,
                    contexts=contexts_str
                )
            elif metric == EvaluationMetric.CONTEXT_RECALL:
                # Context recall requires ground truth comparison
                return self._evaluate_context_recall(sample)
            else:
                return 0.0, "Unknown metric"

            response = await self._llm_client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0
            )

            score_text = response.choices[0].message.content.strip()
            score = float(score_text)
            score = max(0.0, min(1.0, score))  # Clamp to [0, 1]

            return score, f"LLM evaluation: {score:.2f}"

        except Exception as e:
            logger.warning(f"LLM evaluation failed: {e}, falling back to heuristic")
            return self._evaluate_heuristic(sample, metric)

    def _evaluate_heuristic(
        self,
        sample: EvaluationSample,
        metric: EvaluationMetric
    ) -> tuple[float, str]:
        """Evaluate using heuristic methods (no LLM required)."""
        if metric == EvaluationMetric.FAITHFULNESS:
            return self._heuristic_faithfulness(sample)
        elif metric == EvaluationMetric.ANSWER_RELEVANCY:
            return self._heuristic_relevancy(sample)
        elif metric == EvaluationMetric.CONTEXT_PRECISION:
            return self._heuristic_context_precision(sample)
        elif metric == EvaluationMetric.CONTEXT_RECALL:
            return self._evaluate_context_recall(sample)
        else:
            return 0.0, "Unknown metric"

    def _heuristic_faithfulness(self, sample: EvaluationSample) -> tuple[float, str]:
        """
        Heuristic faithfulness: measure answer overlap with context.
        """
        if not sample.contexts or not sample.answer:
            return 0.0, "No context or answer"

        answer_words = set(sample.answer.lower().split())
        context_words = set()
        for ctx in sample.contexts:
            context_words.update(ctx.lower().split())

        if not answer_words:
            return 0.0, "Empty answer"

        overlap = len(answer_words & context_words) / len(answer_words)
        return overlap, f"Word overlap: {overlap:.2%}"

    def _heuristic_relevancy(self, sample: EvaluationSample) -> tuple[float, str]:
        """
        Heuristic relevancy: measure question-answer word overlap.
        """
        if not sample.question or not sample.answer:
            return 0.0, "No question or answer"

        question_words = set(sample.question.lower().split())
        answer_words = set(sample.answer.lower().split())

        # Remove common stop words
        stop_words = {"là", "và", "của", "cho", "trong", "có", "được", "với",
                      "the", "a", "an", "is", "are", "was", "were", "be", "been",
                      "what", "how", "why", "when", "where", "which", "who"}

        question_words -= stop_words
        answer_words -= stop_words

        if not question_words:
            return 0.5, "No significant question words"

        overlap = len(question_words & answer_words) / len(question_words)
        # Boost score if answer is longer (more detailed)
        length_bonus = min(0.2, len(sample.answer) / 500)
        score = min(1.0, overlap + length_bonus)

        return score, f"Relevancy: {overlap:.2%} + length bonus"

    def _heuristic_context_precision(self, sample: EvaluationSample) -> tuple[float, str]:
        """
        Heuristic context precision: check if top contexts are more relevant.
        """
        if not sample.contexts or not sample.question:
            return 0.0, "No context or question"

        question_words = set(sample.question.lower().split())

        # Calculate relevance score for each context
        relevance_scores = []
        for ctx in sample.contexts:
            ctx_words = set(ctx.lower().split())
            overlap = len(question_words & ctx_words)
            relevance_scores.append(overlap)

        # Check if scores are decreasing (precision at k)
        if len(relevance_scores) < 2:
            return 1.0 if relevance_scores[0] > 0 else 0.0, "Single context"

        # Calculate average precision
        relevant_at_k = []
        relevant_count = 0
        for i, score in enumerate(relevance_scores):
            is_relevant = score > len(question_words) * 0.1  # At least 10% overlap
            if is_relevant:
                relevant_count += 1
                relevant_at_k.append(relevant_count / (i + 1))

        if not relevant_at_k:
            return 0.0, "No relevant contexts found"

        avg_precision = sum(relevant_at_k) / len(sample.contexts)
        return avg_precision, f"Average precision: {avg_precision:.2%}"

    def _evaluate_context_recall(self, sample: EvaluationSample) -> tuple[float, str]:
        """
        Evaluate context recall against ground truth.
        """
        if not sample.ground_truth:
            return 0.0, "No ground truth provided"

        ground_truth_words = set(sample.ground_truth.lower().split())

        if not ground_truth_words:
            return 0.0, "Empty ground truth"

        # Check how much of ground truth is covered by contexts
        context_words = set()
        for ctx in sample.contexts:
            context_words.update(ctx.lower().split())

        recall = len(ground_truth_words & context_words) / len(ground_truth_words)
        return recall, f"Context recall: {recall:.2%}"


# Convenience function for quick evaluation
async def evaluate_rag_response(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
    llm_client: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Quick evaluation of a single RAG response.

    Args:
        question: User question
        answer: Generated answer
        contexts: Retrieved contexts
        ground_truth: Optional ground truth answer
        llm_client: Optional OpenAI client for LLM-based evaluation

    Returns:
        Dict with evaluation scores
    """
    sample = EvaluationSample(
        question=question,
        answer=answer,
        contexts=contexts,
        ground_truth=ground_truth
    )

    evaluator = RAGEvaluator(llm_client=llm_client)
    result = await evaluator.evaluate_sample(sample)

    return result.to_dict()


# Global evaluator instance
_evaluator: Optional[RAGEvaluator] = None


def get_evaluator(llm_client: Optional[Any] = None) -> RAGEvaluator:
    """Get or create global RAGEvaluator instance."""
    global _evaluator
    if _evaluator is None:
        _evaluator = RAGEvaluator(llm_client=llm_client)
    return _evaluator
