"""Hallucination Detector - Fact-checking, grounding, contradiction detection."""

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import structlog
import numpy as np

from evaluation.models import (
    HallucinationType,
    GroundingStatus,
    HallucinationSpan,
    GroundingCheck,
    HallucinationResult,
)
from evaluation.quality import tokenize, sentence_split, SemanticSimilarityCalculator

logger = structlog.get_logger(__name__)


# ============== Claim Extraction ==============

class ClaimExtractor:
    """Extracts factual claims from text."""

    # Patterns for identifying claims
    CLAIM_PATTERNS = [
        r'(?:is|are|was|were|will be)\s+(?:a|an|the)?\s*(\w+)',
        r'(?:has|have|had)\s+(\w+)',
        r'(\d+(?:\.\d+)?)\s*(?:%|percent|dollars?|years?|months?|days?)',
        r'(?:in|on|at)\s+(\d{4})',
        r'(?:founded|established|created|born|died)\s+(?:in|on)?\s*(\d{4})',
    ]

    def extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text.

        Args:
            text: Input text

        Returns:
            List of claims
        """
        sentences = sentence_split(text)
        claims = []

        for sentence in sentences:
            # Each sentence is a potential claim
            sentence = sentence.strip()
            if len(sentence) > 10:  # Filter very short sentences
                claims.append(sentence)

        return claims

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract named entities from text.

        Args:
            text: Input text

        Returns:
            List of entity dicts
        """
        entities = []

        # Simple pattern-based entity extraction
        # Numbers
        numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)
        for num in numbers:
            entities.append({
                "text": num,
                "type": "NUMBER",
                "start": text.find(num),
            })

        # Dates
        dates = re.findall(r'\b(\d{4})\b', text)
        for date in dates:
            entities.append({
                "text": date,
                "type": "DATE",
                "start": text.find(date),
            })

        # Capitalized words (potential names/places)
        names = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', text)
        for name in names:
            if len(name) > 2:
                entities.append({
                    "text": name,
                    "type": "ENTITY",
                    "start": text.find(name),
                })

        return entities


# ============== Grounding Checker ==============

class GroundingChecker:
    """Checks if claims are grounded in source text."""

    def __init__(self, similarity_threshold: float = 0.7):
        """Initialize grounding checker.

        Args:
            similarity_threshold: Threshold for grounding
        """
        self.similarity_threshold = similarity_threshold
        self.semantic = SemanticSimilarityCalculator()

    def check_grounding(
        self,
        claim: str,
        source_texts: List[str],
    ) -> GroundingCheck:
        """Check if a claim is grounded in sources.

        Args:
            claim: Claim to check
            source_texts: Source texts

        Returns:
            GroundingCheck result
        """
        if not source_texts:
            return GroundingCheck(
                claim=claim,
                status=GroundingStatus.UNKNOWN,
                confidence=0.0,
            )

        supporting = []
        contradicting = []
        max_similarity = 0.0

        for source in source_texts:
            # Split source into sentences
            source_sentences = sentence_split(source)

            for sentence in source_sentences:
                similarity = self.semantic.calculate(claim, sentence)

                if similarity > max_similarity:
                    max_similarity = similarity

                if similarity > self.similarity_threshold:
                    supporting.append(sentence)
                elif self._is_contradiction(claim, sentence):
                    contradicting.append(sentence)

        # Determine grounding status
        if contradicting:
            status = GroundingStatus.UNGROUNDED
            confidence = 0.8
        elif supporting:
            if max_similarity > 0.9:
                status = GroundingStatus.GROUNDED
                confidence = max_similarity
            else:
                status = GroundingStatus.PARTIALLY_GROUNDED
                confidence = max_similarity
        else:
            status = GroundingStatus.UNGROUNDED
            confidence = 1.0 - max_similarity

        return GroundingCheck(
            claim=claim,
            source_text=source_texts[0] if source_texts else None,
            status=status,
            confidence=confidence,
            supporting_evidence=supporting[:3],
            contradicting_evidence=contradicting[:3],
        )

    def _is_contradiction(self, claim: str, source: str) -> bool:
        """Check if source contradicts claim.

        Args:
            claim: Claim text
            source: Source text

        Returns:
            True if contradiction detected
        """
        # Simple negation detection
        negation_words = ["not", "no", "never", "neither", "none", "nobody", "nothing"]

        claim_tokens = set(tokenize(claim))
        source_tokens = set(tokenize(source))

        # Check for negation asymmetry
        claim_has_neg = any(n in claim_tokens for n in negation_words)
        source_has_neg = any(n in source_tokens for n in negation_words)

        # If similar content but different negation, likely contradiction
        if claim_has_neg != source_has_neg:
            # Check if core content is similar
            claim_core = claim_tokens - set(negation_words)
            source_core = source_tokens - set(negation_words)

            overlap = len(claim_core & source_core) / max(len(claim_core), 1)
            if overlap > 0.5:
                return True

        return False


# ============== Contradiction Detector ==============

class ContradictionDetector:
    """Detects contradictions within text."""

    def __init__(self):
        """Initialize contradiction detector."""
        self.semantic = SemanticSimilarityCalculator()

    def detect_internal_contradictions(
        self,
        text: str,
    ) -> List[Tuple[str, str, float]]:
        """Detect contradictions within the text.

        Args:
            text: Text to analyze

        Returns:
            List of (sentence1, sentence2, confidence) tuples
        """
        sentences = sentence_split(text)
        contradictions = []

        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                if self._are_contradictory(sentences[i], sentences[j]):
                    confidence = self._calculate_contradiction_confidence(
                        sentences[i], sentences[j]
                    )
                    contradictions.append((sentences[i], sentences[j], confidence))

        return contradictions

    def _are_contradictory(self, sent1: str, sent2: str) -> bool:
        """Check if two sentences are contradictory.

        Args:
            sent1: First sentence
            sent2: Second sentence

        Returns:
            True if contradictory
        """
        # Check for numerical contradictions
        nums1 = re.findall(r'\b(\d+(?:\.\d+)?)\b', sent1)
        nums2 = re.findall(r'\b(\d+(?:\.\d+)?)\b', sent2)

        # If both have numbers about similar topics, check if numbers differ
        if nums1 and nums2:
            # Check if sentences are about similar topic
            similarity = self.semantic.calculate(sent1, sent2)
            if similarity > 0.5:
                # Different numbers about same topic
                if set(nums1) != set(nums2):
                    return True

        # Check negation pattern
        negations = ["not", "no", "never", "don't", "doesn't", "didn't", "won't", "can't"]
        tokens1 = tokenize(sent1)
        tokens2 = tokenize(sent2)

        neg1 = any(n in tokens1 for n in negations)
        neg2 = any(n in tokens2 for n in negations)

        if neg1 != neg2:
            # Remove negations and check similarity
            clean1 = [t for t in tokens1 if t not in negations]
            clean2 = [t for t in tokens2 if t not in negations]

            overlap = len(set(clean1) & set(clean2)) / max(len(set(clean1 + clean2)), 1)
            if overlap > 0.5:
                return True

        return False

    def _calculate_contradiction_confidence(
        self,
        sent1: str,
        sent2: str,
    ) -> float:
        """Calculate contradiction confidence.

        Args:
            sent1: First sentence
            sent2: Second sentence

        Returns:
            Confidence score
        """
        # Higher semantic similarity + different assertions = higher confidence
        similarity = self.semantic.calculate(sent1, sent2)
        return min(1.0, similarity + 0.3)


# ============== Fact Checker ==============

class FactChecker:
    """Checks factual accuracy using knowledge base."""

    def __init__(self):
        """Initialize fact checker."""
        # In production, this would connect to a knowledge base
        self._known_facts: Dict[str, Any] = {}

    def add_fact(self, subject: str, predicate: str, obj: str):
        """Add a known fact.

        Args:
            subject: Subject entity
            predicate: Relationship
            obj: Object/value
        """
        key = f"{subject.lower()}:{predicate.lower()}"
        self._known_facts[key] = obj.lower()

    def check_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
    ) -> Tuple[bool, float]:
        """Check if a fact is accurate.

        Args:
            subject: Subject entity
            predicate: Relationship
            obj: Claimed object/value

        Returns:
            (is_accurate, confidence)
        """
        key = f"{subject.lower()}:{predicate.lower()}"

        if key not in self._known_facts:
            return True, 0.0  # Unknown, assume true with low confidence

        known_value = self._known_facts[key]
        if known_value == obj.lower():
            return True, 1.0
        else:
            return False, 0.9

    def check_numerical_claim(
        self,
        text: str,
        known_value: float,
        tolerance: float = 0.1,
    ) -> Tuple[bool, float]:
        """Check if a numerical claim is accurate.

        Args:
            text: Text containing number
            known_value: Known correct value
            tolerance: Acceptable tolerance

        Returns:
            (is_accurate, confidence)
        """
        numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)

        for num_str in numbers:
            num = float(num_str)
            relative_error = abs(num - known_value) / max(known_value, 1)

            if relative_error <= tolerance:
                return True, 1.0 - relative_error

        return False, 0.8


# ============== Hallucination Detector ==============

class HallucinationDetector:
    """Comprehensive hallucination detection."""

    def __init__(
        self,
        grounding_threshold: float = 0.7,
        hallucination_threshold: float = 0.5,
    ):
        """Initialize hallucination detector.

        Args:
            grounding_threshold: Threshold for grounding
            hallucination_threshold: Threshold for hallucination
        """
        self.grounding_threshold = grounding_threshold
        self.hallucination_threshold = hallucination_threshold

        self.claim_extractor = ClaimExtractor()
        self.grounding_checker = GroundingChecker(grounding_threshold)
        self.contradiction_detector = ContradictionDetector()
        self.fact_checker = FactChecker()
        self.semantic = SemanticSimilarityCalculator()

    def detect(
        self,
        output_text: str,
        source_texts: Optional[List[str]] = None,
        input_text: Optional[str] = None,
    ) -> HallucinationResult:
        """Detect hallucinations in output.

        Args:
            output_text: Generated output
            source_texts: Source/reference texts
            input_text: Original input

        Returns:
            HallucinationResult
        """
        source_texts = source_texts or []

        result = HallucinationResult(
            input_text=input_text or "",
            output_text=output_text,
            source_texts=source_texts,
        )

        # Extract claims
        claims = self.claim_extractor.extract_claims(output_text)

        # Check grounding for each claim
        ungrounded_count = 0
        for claim in claims:
            if source_texts:
                grounding = self.grounding_checker.check_grounding(claim, source_texts)
                result.grounding_checks.append(grounding)

                if grounding.status == GroundingStatus.UNGROUNDED:
                    ungrounded_count += 1
                    span = self._find_span(output_text, claim)
                    result.hallucination_spans.append(
                        HallucinationSpan(
                            text=claim,
                            start_idx=span[0],
                            end_idx=span[1],
                            hallucination_type=HallucinationType.EXTRINSIC,
                            confidence=grounding.confidence,
                            explanation="Claim not found in source texts",
                        )
                    )

        # Check for internal contradictions
        contradictions = self.contradiction_detector.detect_internal_contradictions(output_text)
        for sent1, sent2, confidence in contradictions:
            result.has_contradictions = True
            span = self._find_span(output_text, sent2)
            result.hallucination_spans.append(
                HallucinationSpan(
                    text=sent2,
                    start_idx=span[0],
                    end_idx=span[1],
                    hallucination_type=HallucinationType.CONTRADICTION,
                    confidence=confidence,
                    explanation=f"Contradicts: {sent1[:50]}...",
                )
            )

        # Check for fabricated entities
        fabrications = self._detect_fabrications(output_text, source_texts)
        for fab in fabrications:
            result.has_fabrications = True
            result.hallucination_spans.append(fab)

        # Calculate scores
        if claims:
            result.grounding_score = 1.0 - (ungrounded_count / len(claims))
        else:
            result.grounding_score = 1.0

        if result.hallucination_spans:
            result.hallucination_score = len(result.hallucination_spans) / max(len(claims), 1)
        else:
            result.hallucination_score = 0.0

        result.has_factual_errors = result.hallucination_score > self.hallucination_threshold

        return result

    def _find_span(self, text: str, substring: str) -> Tuple[int, int]:
        """Find span of substring in text.

        Args:
            text: Full text
            substring: Substring to find

        Returns:
            (start, end) indices
        """
        idx = text.find(substring)
        if idx >= 0:
            return (idx, idx + len(substring))
        return (0, len(substring))

    def _detect_fabrications(
        self,
        text: str,
        source_texts: List[str],
    ) -> List[HallucinationSpan]:
        """Detect fabricated entities.

        Args:
            text: Output text
            source_texts: Source texts

        Returns:
            List of fabrication spans
        """
        fabrications = []

        # Extract entities from output
        entities = self.claim_extractor.extract_entities(text)

        # Combine all source text
        all_sources = " ".join(source_texts).lower()

        for entity in entities:
            entity_text = entity["text"]

            # Check if entity appears in sources
            if entity_text.lower() not in all_sources:
                # Potential fabrication
                if entity["type"] == "ENTITY" and len(entity_text) > 5:
                    fabrications.append(
                        HallucinationSpan(
                            text=entity_text,
                            start_idx=entity.get("start", 0),
                            end_idx=entity.get("start", 0) + len(entity_text),
                            hallucination_type=HallucinationType.FABRICATION,
                            confidence=0.7,
                            explanation=f"Entity '{entity_text}' not found in sources",
                        )
                    )

        return fabrications

    def detect_with_reference(
        self,
        output_text: str,
        reference_text: str,
    ) -> HallucinationResult:
        """Detect hallucinations using reference answer.

        Args:
            output_text: Generated output
            reference_text: Reference/ground truth

        Returns:
            HallucinationResult
        """
        return self.detect(output_text, source_texts=[reference_text])


# ============== NLI-based Hallucination Detector ==============

class NLIHallucinationDetector:
    """Hallucination detection using Natural Language Inference."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small"):
        """Initialize NLI detector.

        Args:
            model_name: NLI model name
        """
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        """Lazy load NLI model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except ImportError:
                logger.warning("sentence-transformers not installed")
                return None
        return self._model

    def check_entailment(
        self,
        premise: str,
        hypothesis: str,
    ) -> Dict[str, float]:
        """Check entailment between premise and hypothesis.

        Args:
            premise: Source/premise text
            hypothesis: Claim/hypothesis text

        Returns:
            Dict with entailment, neutral, contradiction scores
        """
        model = self._get_model()
        if model is None:
            # Fallback to simple similarity
            semantic = SemanticSimilarityCalculator()
            sim = semantic.calculate(premise, hypothesis)
            return {
                "entailment": sim,
                "neutral": 1 - sim,
                "contradiction": 0.0,
            }

        scores = model.predict([(premise, hypothesis)])[0]

        # Model outputs: [contradiction, entailment, neutral]
        if len(scores) == 3:
            return {
                "contradiction": float(scores[0]),
                "entailment": float(scores[1]),
                "neutral": float(scores[2]),
            }
        else:
            return {
                "entailment": float(scores[0]) if scores[0] > 0.5 else 0.0,
                "contradiction": float(1 - scores[0]) if scores[0] < 0.5 else 0.0,
                "neutral": 0.0,
            }

    def detect(
        self,
        output_text: str,
        source_text: str,
    ) -> HallucinationResult:
        """Detect hallucinations using NLI.

        Args:
            output_text: Generated output
            source_text: Source text

        Returns:
            HallucinationResult
        """
        result = HallucinationResult(
            input_text="",
            output_text=output_text,
            source_texts=[source_text],
        )

        sentences = sentence_split(output_text)
        contradiction_count = 0

        for sentence in sentences:
            scores = self.check_entailment(source_text, sentence)

            if scores["contradiction"] > 0.5:
                contradiction_count += 1
                result.has_contradictions = True
                result.hallucination_spans.append(
                    HallucinationSpan(
                        text=sentence,
                        start_idx=output_text.find(sentence),
                        end_idx=output_text.find(sentence) + len(sentence),
                        hallucination_type=HallucinationType.CONTRADICTION,
                        confidence=scores["contradiction"],
                        explanation="NLI detected contradiction with source",
                    )
                )
            elif scores["entailment"] < 0.3 and scores["neutral"] > 0.5:
                result.hallucination_spans.append(
                    HallucinationSpan(
                        text=sentence,
                        start_idx=output_text.find(sentence),
                        end_idx=output_text.find(sentence) + len(sentence),
                        hallucination_type=HallucinationType.EXTRINSIC,
                        confidence=scores["neutral"],
                        explanation="NLI: claim not entailed by source",
                    )
                )

        if sentences:
            result.hallucination_score = len(result.hallucination_spans) / len(sentences)
            result.grounding_score = 1.0 - (contradiction_count / len(sentences))

        return result


# ============== Global Functions ==============

_default_detector: Optional[HallucinationDetector] = None


def get_hallucination_detector() -> HallucinationDetector:
    """Get the global hallucination detector.

    Returns:
        HallucinationDetector instance
    """
    global _default_detector
    if _default_detector is None:
        _default_detector = HallucinationDetector()
    return _default_detector


def detect_hallucinations(
    output_text: str,
    source_texts: Optional[List[str]] = None,
    input_text: Optional[str] = None,
) -> HallucinationResult:
    """Detect hallucinations in output.

    Args:
        output_text: Generated output
        source_texts: Source texts
        input_text: Original input

    Returns:
        HallucinationResult
    """
    detector = get_hallucination_detector()
    return detector.detect(output_text, source_texts, input_text)


def check_grounding(
    claim: str,
    source_texts: List[str],
) -> GroundingCheck:
    """Check if a claim is grounded.

    Args:
        claim: Claim to check
        source_texts: Source texts

    Returns:
        GroundingCheck
    """
    checker = GroundingChecker()
    return checker.check_grounding(claim, source_texts)


def reset_default_detector() -> None:
    """Reset the global default detector for test isolation."""
    global _default_detector
    _default_detector = None
