"""Language detection."""

import logging
from typing import Optional, List

from langdetect import detect_langs, LangDetectException

from agent_tutor.normalization.models import LanguageResult
from agent_tutor.normalization.config import NormalizationConfig

logger = logging.getLogger(__name__)


class LanguageDetector:
    """Detect language of input text."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        """Initialize detector.

        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizationConfig()

    def detect(self, text: str) -> LanguageResult:
        """Detect language of text.

        Args:
            text: Input text

        Returns:
            LanguageResult with detected language
        """
        if not text or len(text.strip()) < 3:
            return LanguageResult(
                language_code=self.config.fallback_language,
                confidence=0.0,
                is_supported=True,
            )

        try:
            # Get language probabilities
            results = detect_langs(text)

            if not results:
                return self._fallback_result()

            # Get top result
            top = results[0]
            language_code = top.lang
            confidence = top.prob

            # Check if supported
            is_supported = language_code in self.config.supported_languages

            # Use fallback if confidence too low
            if confidence < self.config.language_confidence_threshold:
                logger.debug(
                    f"Low confidence ({confidence:.2f}) for '{language_code}', "
                    f"using fallback '{self.config.fallback_language}'"
                )
                return LanguageResult(
                    language_code=self.config.fallback_language,
                    confidence=confidence,
                    is_supported=True,
                )

            # Use fallback if not supported
            if not is_supported:
                logger.debug(
                    f"Language '{language_code}' not supported, "
                    f"using fallback '{self.config.fallback_language}'"
                )
                return LanguageResult(
                    language_code=self.config.fallback_language,
                    confidence=confidence,
                    is_supported=False,
                )

            return LanguageResult(
                language_code=language_code,
                confidence=confidence,
                is_supported=True,
            )

        except LangDetectException as e:
            logger.warning(f"Language detection failed: {e}")
            return self._fallback_result()

        except Exception as e:
            logger.error(f"Language detection error: {e}")
            return self._fallback_result()

    def _fallback_result(self) -> LanguageResult:
        """Get fallback result."""
        return LanguageResult(
            language_code=self.config.fallback_language,
            confidence=0.0,
            is_supported=True,
        )

    def detect_multiple(self, text: str, top_n: int = 3) -> List[LanguageResult]:
        """Detect multiple possible languages.

        Args:
            text: Input text
            top_n: Number of top results to return

        Returns:
            List of LanguageResult
        """
        if not text or len(text.strip()) < 3:
            return [self._fallback_result()]

        try:
            results = detect_langs(text)

            return [
                LanguageResult(
                    language_code=r.lang,
                    confidence=r.prob,
                    is_supported=r.lang in self.config.supported_languages,
                )
                for r in results[:top_n]
            ]

        except Exception as e:
            logger.error(f"Language detection error: {e}")
            return [self._fallback_result()]
