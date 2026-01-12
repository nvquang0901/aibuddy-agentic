"""Quality Evaluator - BLEU/ROUGE/semantic similarity, relevance scoring."""

import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import structlog
import numpy as np

from evaluation.models import (
    QualityDimension,
    QualityScore,
    QualityResult,
    RelevanceScore,
)

logger = structlog.get_logger(__name__)


# ============== Text Processing Utilities ==============

def tokenize(text: str) -> List[str]:
    """Simple tokenization.

    Args:
        text: Input text

    Returns:
        List of tokens
    """
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Get n-grams from tokens.

    Args:
        tokens: List of tokens
        n: N-gram size

    Returns:
        List of n-grams
    """
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def sentence_split(text: str) -> List[str]:
    """Split text into sentences.

    Args:
        text: Input text

    Returns:
        List of sentences
    """
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]


# ============== BLEU Score Implementation ==============

class BLEUCalculator:
    """BLEU score calculation."""

    def __init__(
        self,
        max_n: int = 4,
        weights: Optional[List[float]] = None,
        smoothing: bool = True,
    ):
        """Initialize BLEU calculator.

        Args:
            max_n: Maximum n-gram size
            weights: Weights for each n-gram level
            smoothing: Apply smoothing for zero counts
        """
        self.max_n = max_n
        self.weights = weights or [1.0/max_n] * max_n
        self.smoothing = smoothing

    def _modified_precision(
        self,
        candidate: List[str],
        references: List[List[str]],
        n: int,
    ) -> float:
        """Calculate modified n-gram precision.

        Args:
            candidate: Candidate tokens
            references: Reference token lists
            n: N-gram size

        Returns:
            Modified precision
        """
        candidate_ngrams = get_ngrams(candidate, n)
        if not candidate_ngrams:
            return 0.0

        candidate_counts = Counter(candidate_ngrams)

        # Get max counts from references
        max_ref_counts: Dict[Tuple, int] = {}
        for ref in references:
            ref_ngrams = get_ngrams(ref, n)
            ref_counts = Counter(ref_ngrams)
            for ngram, count in ref_counts.items():
                max_ref_counts[ngram] = max(max_ref_counts.get(ngram, 0), count)

        # Clip candidate counts
        clipped_counts = 0
        total_counts = 0
        for ngram, count in candidate_counts.items():
            clipped_counts += min(count, max_ref_counts.get(ngram, 0))
            total_counts += count

        if total_counts == 0:
            return 0.0

        return clipped_counts / total_counts

    def _brevity_penalty(
        self,
        candidate: List[str],
        references: List[List[str]],
    ) -> float:
        """Calculate brevity penalty.

        Args:
            candidate: Candidate tokens
            references: Reference token lists

        Returns:
            Brevity penalty
        """
        c = len(candidate)
        if c == 0:
            return 0.0

        # Find closest reference length
        ref_lens = [len(ref) for ref in references]
        closest_ref_len = min(ref_lens, key=lambda r: (abs(r - c), r))

        if c >= closest_ref_len:
            return 1.0
        else:
            return np.exp(1 - closest_ref_len / c)

    def calculate(
        self,
        candidate: str,
        references: List[str],
    ) -> float:
        """Calculate BLEU score.

        Args:
            candidate: Candidate text
            references: Reference texts

        Returns:
            BLEU score (0-1)
        """
        candidate_tokens = tokenize(candidate)
        reference_tokens = [tokenize(ref) for ref in references]

        if not candidate_tokens or not reference_tokens:
            return 0.0

        # Calculate n-gram precisions
        precisions = []
        for n in range(1, self.max_n + 1):
            p = self._modified_precision(candidate_tokens, reference_tokens, n)

            # Apply smoothing
            if self.smoothing and p == 0:
                p = 1 / (len(candidate_tokens) + 1)

            precisions.append(p)

        # Geometric mean of precisions
        if any(p == 0 for p in precisions):
            return 0.0

        log_precisions = [w * np.log(p) for w, p in zip(self.weights, precisions)]
        geo_mean = np.exp(sum(log_precisions))

        # Apply brevity penalty
        bp = self._brevity_penalty(candidate_tokens, reference_tokens)

        return bp * geo_mean


# ============== ROUGE Score Implementation ==============

class ROUGECalculator:
    """ROUGE score calculation."""

    def calculate_rouge_n(
        self,
        candidate: str,
        reference: str,
        n: int = 1,
    ) -> Dict[str, float]:
        """Calculate ROUGE-N scores.

        Args:
            candidate: Candidate text
            reference: Reference text
            n: N-gram size

        Returns:
            Dict with precision, recall, f1
        """
        candidate_tokens = tokenize(candidate)
        reference_tokens = tokenize(reference)

        candidate_ngrams = Counter(get_ngrams(candidate_tokens, n))
        reference_ngrams = Counter(get_ngrams(reference_tokens, n))

        # Count overlaps
        overlap = 0
        for ngram, count in candidate_ngrams.items():
            overlap += min(count, reference_ngrams.get(ngram, 0))

        # Calculate metrics
        candidate_total = sum(candidate_ngrams.values())
        reference_total = sum(reference_ngrams.values())

        precision = overlap / candidate_total if candidate_total > 0 else 0.0
        recall = overlap / reference_total if reference_total > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def calculate_rouge_l(
        self,
        candidate: str,
        reference: str,
    ) -> Dict[str, float]:
        """Calculate ROUGE-L (Longest Common Subsequence).

        Args:
            candidate: Candidate text
            reference: Reference text

        Returns:
            Dict with precision, recall, f1
        """
        candidate_tokens = tokenize(candidate)
        reference_tokens = tokenize(reference)

        if not candidate_tokens or not reference_tokens:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        # LCS using dynamic programming
        m, n = len(candidate_tokens), len(reference_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if candidate_tokens[i-1] == reference_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])

        lcs_length = dp[m][n]

        precision = lcs_length / m if m > 0 else 0.0
        recall = lcs_length / n if n > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def calculate(
        self,
        candidate: str,
        reference: str,
    ) -> Dict[str, float]:
        """Calculate all ROUGE scores.

        Args:
            candidate: Candidate text
            reference: Reference text

        Returns:
            Dict with all ROUGE scores
        """
        rouge1 = self.calculate_rouge_n(candidate, reference, 1)
        rouge2 = self.calculate_rouge_n(candidate, reference, 2)
        rougel = self.calculate_rouge_l(candidate, reference)

        return {
            "rouge1_precision": rouge1["precision"],
            "rouge1_recall": rouge1["recall"],
            "rouge1_f1": rouge1["f1"],
            "rouge2_precision": rouge2["precision"],
            "rouge2_recall": rouge2["recall"],
            "rouge2_f1": rouge2["f1"],
            "rougeL_precision": rougel["precision"],
            "rougeL_recall": rougel["recall"],
            "rougeL_f1": rougel["f1"],
        }


# ============== Semantic Similarity ==============

class SemanticSimilarityCalculator:
    """Semantic similarity using embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize semantic similarity calculator.

        Args:
            model_name: Sentence transformer model name
        """
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        """Lazy load the model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                logger.warning("sentence-transformers not installed")
                return None
        return self._model

    def calculate(
        self,
        text1: str,
        text2: str,
    ) -> float:
        """Calculate semantic similarity.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (0-1)
        """
        model = self._get_model()
        if model is None:
            # Fallback to simple word overlap
            return self._simple_similarity(text1, text2)

        embeddings = model.encode([text1, text2])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(max(0, min(1, (similarity + 1) / 2)))

    def _simple_similarity(self, text1: str, text2: str) -> float:
        """Simple word overlap similarity as fallback."""
        tokens1 = set(tokenize(text1))
        tokens2 = set(tokenize(text2))

        if not tokens1 or not tokens2:
            return 0.0

        intersection = tokens1 & tokens2
        union = tokens1 | tokens2

        return len(intersection) / len(union)

    def calculate_batch(
        self,
        texts1: List[str],
        texts2: List[str],
    ) -> List[float]:
        """Calculate similarities for batch.

        Args:
            texts1: First text list
            texts2: Second text list

        Returns:
            List of similarity scores
        """
        model = self._get_model()
        if model is None:
            return [self._simple_similarity(t1, t2) for t1, t2 in zip(texts1, texts2)]

        embeddings1 = model.encode(texts1)
        embeddings2 = model.encode(texts2)

        similarities = []
        for e1, e2 in zip(embeddings1, embeddings2):
            sim = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))
            similarities.append(float(max(0, min(1, (sim + 1) / 2))))

        return similarities


# ============== Quality Evaluator ==============

class QualityEvaluator:
    """Comprehensive quality evaluation."""

    def __init__(
        self,
        use_semantic: bool = True,
        semantic_model: str = "all-MiniLM-L6-v2",
    ):
        """Initialize quality evaluator.

        Args:
            use_semantic: Use semantic similarity
            semantic_model: Semantic model name
        """
        self.bleu = BLEUCalculator()
        self.rouge = ROUGECalculator()
        self.semantic = SemanticSimilarityCalculator(semantic_model) if use_semantic else None

        # Dimension evaluators
        self._evaluators: Dict[QualityDimension, Callable] = {
            QualityDimension.RELEVANCE: self._evaluate_relevance,
            QualityDimension.COHERENCE: self._evaluate_coherence,
            QualityDimension.FLUENCY: self._evaluate_fluency,
            QualityDimension.COMPLETENESS: self._evaluate_completeness,
            QualityDimension.CONCISENESS: self._evaluate_conciseness,
        }

    def evaluate(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str] = None,
        dimensions: Optional[List[QualityDimension]] = None,
        model_id: Optional[str] = None,
    ) -> QualityResult:
        """Evaluate output quality.

        Args:
            input_text: Input/query text
            output_text: Generated output
            reference_text: Reference answer (optional)
            dimensions: Dimensions to evaluate
            model_id: Model identifier

        Returns:
            QualityResult
        """
        dimensions = dimensions or list(QualityDimension)

        result = QualityResult(
            input_text=input_text,
            output_text=output_text,
            reference_text=reference_text,
            model_id=model_id,
        )

        # Calculate NLP metrics if reference provided
        if reference_text:
            result.bleu_score = self.bleu.calculate(output_text, [reference_text])
            result.rouge_scores = self.rouge.calculate(output_text, reference_text)

            if self.semantic:
                result.semantic_similarity = self.semantic.calculate(
                    output_text, reference_text
                )

        # Evaluate each dimension
        for dim in dimensions:
            if dim in self._evaluators:
                score = self._evaluators[dim](input_text, output_text, reference_text)
                result.scores.append(score)

        # Calculate overall score
        if result.scores:
            result.overall_score = sum(s.score for s in result.scores) / len(result.scores)

        return result

    def _evaluate_relevance(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str],
    ) -> QualityScore:
        """Evaluate relevance to input."""
        # Use semantic similarity if available
        if self.semantic:
            score = self.semantic.calculate(input_text, output_text)
        else:
            # Fallback to word overlap
            input_tokens = set(tokenize(input_text))
            output_tokens = set(tokenize(output_text))
            if not input_tokens:
                score = 0.0
            else:
                overlap = len(input_tokens & output_tokens)
                score = min(1.0, overlap / len(input_tokens))

        return QualityScore(
            dimension=QualityDimension.RELEVANCE,
            score=score,
            explanation="Measures how relevant the output is to the input query",
        )

    def _evaluate_coherence(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str],
    ) -> QualityScore:
        """Evaluate text coherence."""
        sentences = sentence_split(output_text)

        if len(sentences) <= 1:
            score = 1.0
        else:
            # Check sentence-to-sentence coherence
            coherence_scores = []
            for i in range(len(sentences) - 1):
                if self.semantic:
                    sim = self.semantic.calculate(sentences[i], sentences[i+1])
                else:
                    tokens1 = set(tokenize(sentences[i]))
                    tokens2 = set(tokenize(sentences[i+1]))
                    if tokens1 and tokens2:
                        sim = len(tokens1 & tokens2) / max(len(tokens1), len(tokens2))
                    else:
                        sim = 0.5
                coherence_scores.append(sim)

            score = sum(coherence_scores) / len(coherence_scores) if coherence_scores else 1.0

        return QualityScore(
            dimension=QualityDimension.COHERENCE,
            score=score,
            explanation="Measures logical flow and consistency between sentences",
        )

    def _evaluate_fluency(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str],
    ) -> QualityScore:
        """Evaluate text fluency."""
        tokens = tokenize(output_text)
        sentences = sentence_split(output_text)

        if not tokens:
            return QualityScore(
                dimension=QualityDimension.FLUENCY,
                score=0.0,
            )

        # Check for fluency indicators
        score = 1.0

        # Penalize very short or very long sentences
        for sent in sentences:
            sent_tokens = tokenize(sent)
            if len(sent_tokens) < 3:
                score -= 0.1
            elif len(sent_tokens) > 50:
                score -= 0.1

        # Check for repeated words (sign of poor fluency)
        word_counts = Counter(tokens)
        repeated = sum(1 for w, c in word_counts.items() if c > 3 and len(w) > 3)
        score -= repeated * 0.05

        score = max(0.0, min(1.0, score))

        return QualityScore(
            dimension=QualityDimension.FLUENCY,
            score=score,
            explanation="Measures grammatical correctness and natural flow",
        )

    def _evaluate_completeness(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str],
    ) -> QualityScore:
        """Evaluate answer completeness."""
        if reference_text:
            # Compare to reference
            ref_tokens = set(tokenize(reference_text))
            out_tokens = set(tokenize(output_text))

            if not ref_tokens:
                score = 1.0
            else:
                coverage = len(ref_tokens & out_tokens) / len(ref_tokens)
                score = min(1.0, coverage)
        else:
            # Heuristic: longer responses tend to be more complete
            out_tokens = tokenize(output_text)
            if len(out_tokens) < 10:
                score = 0.5
            elif len(out_tokens) < 50:
                score = 0.7
            elif len(out_tokens) < 200:
                score = 0.9
            else:
                score = 1.0

        return QualityScore(
            dimension=QualityDimension.COMPLETENESS,
            score=score,
            explanation="Measures how completely the output addresses the input",
        )

    def _evaluate_conciseness(
        self,
        input_text: str,
        output_text: str,
        reference_text: Optional[str],
    ) -> QualityScore:
        """Evaluate conciseness."""
        out_tokens = tokenize(output_text)

        if reference_text:
            ref_tokens = tokenize(reference_text)
            ratio = len(out_tokens) / len(ref_tokens) if ref_tokens else 1.0

            # Penalize if much longer or shorter than reference
            if ratio > 2.0:
                score = max(0.0, 1.0 - (ratio - 2.0) * 0.2)
            elif ratio < 0.5:
                score = max(0.0, ratio * 2)
            else:
                score = 1.0
        else:
            # Heuristic based on length
            if len(out_tokens) > 500:
                score = 0.5
            elif len(out_tokens) > 200:
                score = 0.7
            else:
                score = 1.0

        return QualityScore(
            dimension=QualityDimension.CONCISENESS,
            score=score,
            explanation="Measures whether the output is appropriately concise",
        )


# ============== Relevance Evaluator ==============

class RelevanceEvaluator:
    """Specialized relevance evaluation."""

    def __init__(self, semantic_model: str = "all-MiniLM-L6-v2"):
        """Initialize relevance evaluator.

        Args:
            semantic_model: Semantic model name
        """
        self.semantic = SemanticSimilarityCalculator(semantic_model)

    def evaluate(
        self,
        query: str,
        response: str,
        context: Optional[str] = None,
    ) -> RelevanceScore:
        """Evaluate response relevance.

        Args:
            query: User query
            response: Generated response
            context: Additional context

        Returns:
            RelevanceScore
        """
        # Query coverage - how much of the query is addressed
        query_tokens = set(tokenize(query))
        response_tokens = set(tokenize(response))
        query_coverage = len(query_tokens & response_tokens) / len(query_tokens) if query_tokens else 0.0

        # Semantic match
        semantic_match = self.semantic.calculate(query, response)

        # Topic match - using key terms
        topic_match = self._calculate_topic_match(query, response)

        # Overall score
        overall_score = (query_coverage * 0.3 + semantic_match * 0.5 + topic_match * 0.2)

        return RelevanceScore(
            query=query,
            response=response,
            score=overall_score,
            query_coverage=query_coverage,
            topic_match=topic_match,
            semantic_match=semantic_match,
        )

    def _calculate_topic_match(self, query: str, response: str) -> float:
        """Calculate topic alignment."""
        # Extract key terms (nouns, important words)
        query_tokens = tokenize(query)
        response_tokens = tokenize(response)

        # Filter to longer words (likely more meaningful)
        query_key = set(t for t in query_tokens if len(t) > 4)
        response_key = set(t for t in response_tokens if len(t) > 4)

        if not query_key:
            return 1.0

        overlap = len(query_key & response_key)
        return min(1.0, overlap / len(query_key))


# ============== Global Functions ==============

def calculate_bleu(
    candidate: str,
    references: List[str],
    max_n: int = 4,
) -> float:
    """Calculate BLEU score.

    Args:
        candidate: Candidate text
        references: Reference texts
        max_n: Maximum n-gram size

    Returns:
        BLEU score
    """
    calculator = BLEUCalculator(max_n=max_n)
    return calculator.calculate(candidate, references)


def calculate_rouge(
    candidate: str,
    reference: str,
) -> Dict[str, float]:
    """Calculate ROUGE scores.

    Args:
        candidate: Candidate text
        reference: Reference text

    Returns:
        Dict of ROUGE scores
    """
    calculator = ROUGECalculator()
    return calculator.calculate(candidate, reference)


def calculate_semantic_similarity(
    text1: str,
    text2: str,
) -> float:
    """Calculate semantic similarity.

    Args:
        text1: First text
        text2: Second text

    Returns:
        Similarity score
    """
    calculator = SemanticSimilarityCalculator()
    return calculator.calculate(text1, text2)


# Global evaluator
_default_evaluator: Optional[QualityEvaluator] = None


def get_quality_evaluator() -> QualityEvaluator:
    """Get the global quality evaluator.

    Returns:
        QualityEvaluator instance
    """
    global _default_evaluator
    if _default_evaluator is None:
        _default_evaluator = QualityEvaluator()
    return _default_evaluator


def evaluate_quality(
    input_text: str,
    output_text: str,
    reference_text: Optional[str] = None,
) -> QualityResult:
    """Evaluate output quality.

    Args:
        input_text: Input text
        output_text: Output text
        reference_text: Reference text

    Returns:
        QualityResult
    """
    evaluator = get_quality_evaluator()
    return evaluator.evaluate(input_text, output_text, reference_text)


def reset_default_evaluator() -> None:
    """Reset the global default evaluator for test isolation."""
    global _default_evaluator
    _default_evaluator = None
