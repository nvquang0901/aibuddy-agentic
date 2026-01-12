"""Normalization pipeline orchestrator."""

import time
import logging
from typing import Optional

from agent_tutor.normalization.config import NormalizationConfig
from agent_tutor.normalization.models import NormalizedQuery, NormalizationMetadata
from agent_tutor.normalization.cleaners import TextCleaner, SecurityValidator
from agent_tutor.normalization.detectors import LanguageDetector, IntentClassifier
from agent_tutor.normalization.extractors import EntityExtractor

logger = logging.getLogger(__name__)


class NormalizationPipeline:
    """Orchestrate the normalization process."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        """Initialize pipeline.

        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizationConfig()

        # Initialize components
        self._text_cleaner = TextCleaner(self.config)
        self._security_validator = SecurityValidator(self.config)
        self._language_detector = LanguageDetector(self.config)
        self._intent_classifier = IntentClassifier(self.config)
        self._entity_extractor = EntityExtractor(self.config)

    def normalize(self, text: str) -> NormalizedQuery:
        """Run full normalization pipeline.

        Args:
            text: Raw input text

        Returns:
            NormalizedQuery with all processing results
        """
        start_time = time.time()
        warnings = []

        # 1. Security validation (FIRST)
        security_result = self._security_validator.validate(text)

        if not security_result.is_safe:
            processing_time = (time.time() - start_time) * 1000
            return NormalizedQuery(
                original_text=text,
                cleaned_text="",
                metadata=NormalizationMetadata(
                    processing_time_ms=processing_time,
                    input_length=len(text),
                    output_length=0,
                    blocked=True,
                    block_reason=f"Security: {', '.join(security_result.pattern_types)}",
                ),
            )

        if security_result.detected_patterns:
            warnings.append(
                f"Suspicious patterns detected: {security_result.severity}"
            )

        # 2. Text cleaning
        cleaned_text = self._text_cleaner.clean_and_truncate(text)

        if len(text) > self.config.max_input_length:
            warnings.append(f"Input truncated from {len(text)} to {self.config.max_input_length}")

        # 3. Language detection
        language_result = self._language_detector.detect(cleaned_text)

        if not language_result.is_supported:
            warnings.append(f"Unsupported language: {language_result.language_code}")

        # 4. Intent classification
        intent_result = self._intent_classifier.classify(
            cleaned_text,
            language=language_result.language_code,
        )

        # 5. Entity extraction
        entities = self._entity_extractor.extract(cleaned_text)

        # Build result
        processing_time = (time.time() - start_time) * 1000

        return NormalizedQuery(
            original_text=text,
            cleaned_text=cleaned_text,
            language=language_result.language_code,
            language_confidence=language_result.confidence,
            intent=intent_result.intent,
            intent_confidence=intent_result.confidence,
            entities=entities,
            metadata=NormalizationMetadata(
                processing_time_ms=processing_time,
                input_length=len(text),
                output_length=len(cleaned_text),
                warnings=warnings,
                blocked=False,
            ),
        )

    def clean_only(self, text: str) -> str:
        """Only clean text without full normalization.

        Args:
            text: Raw input text

        Returns:
            Cleaned text
        """
        return self._text_cleaner.clean_and_truncate(text)

    def validate_only(self, text: str) -> bool:
        """Only validate text security.

        Args:
            text: Raw input text

        Returns:
            True if safe
        """
        result = self._security_validator.validate(text)
        return result.is_safe
