"""
Keyword-based Intent Detector
Deterministic intent detection using keyword matching
"""
import structlog
from typing import Optional

from ..models import IntentResult, Intent
from .keywords import (
    QUIZ_CREATION_KEYWORDS,
    QUIZ_EVALUATION_KEYWORDS,
    CHITCHAT_KEYWORDS,
    HINT_KEYWORDS,
)

logger = structlog.get_logger(__name__)


class KeywordIntentDetector:
    """
    Keyword-based intent detector.

    100% deterministic - same input always produces same output.
    Fast and low cost, but may miss nuanced intents.
    """

    def __init__(
        self,
        quiz_creation_keywords: Optional[set] = None,
        quiz_evaluation_keywords: Optional[set] = None,
        chitchat_keywords: Optional[set] = None,
        hint_keywords: Optional[set] = None,
    ):
        """
        Initialize with custom or default keywords.

        Args:
            quiz_creation_keywords: Custom quiz creation keywords
            quiz_evaluation_keywords: Custom quiz evaluation keywords
            chitchat_keywords: Custom chitchat keywords
            hint_keywords: Custom hint keywords
        """
        self.quiz_creation_keywords = quiz_creation_keywords or QUIZ_CREATION_KEYWORDS
        self.quiz_evaluation_keywords = quiz_evaluation_keywords or QUIZ_EVALUATION_KEYWORDS
        self.chitchat_keywords = chitchat_keywords or CHITCHAT_KEYWORDS
        self.hint_keywords = hint_keywords or HINT_KEYWORDS

    def detect(self, query: str) -> IntentResult:
        """
        Detect intent from query using keyword matching.

        Args:
            query: User query text

        Returns:
            IntentResult with detected intent and confidence
        """
        query_lower = query.lower()

        # Check for quiz creation (highest priority for explicit requests)
        match = self._find_keyword_match(query_lower, self.quiz_creation_keywords)
        if match:
            logger.info("intent_detected", intent=Intent.QUIZ_CREATION, keyword=match, method="keyword")
            return IntentResult(
                intent=Intent.QUIZ_CREATION,
                confidence=0.95,
                method="keyword",
                metadata={"matched_keyword": match}
            )

        # Check for quiz evaluation
        match = self._find_keyword_match(query_lower, self.quiz_evaluation_keywords)
        if match:
            logger.info("intent_detected", intent=Intent.QUIZ_EVALUATION, keyword=match, method="keyword")
            return IntentResult(
                intent=Intent.QUIZ_EVALUATION,
                confidence=0.95,
                method="keyword",
                metadata={"matched_keyword": match}
            )

        # Check for chitchat
        match = self._find_keyword_match(query_lower, self.chitchat_keywords)
        if match:
            logger.info("intent_detected", intent=Intent.CHITCHAT, keyword=match, method="keyword")
            return IntentResult(
                intent=Intent.CHITCHAT,
                confidence=0.9,
                method="keyword",
                metadata={"matched_keyword": match}
            )

        # Check for hint request (but still classify as question_answering)
        is_hint_request = self._find_keyword_match(query_lower, self.hint_keywords)

        # Default to question answering
        logger.info(
            "intent_detected",
            intent=Intent.QUESTION_ANSWERING,
            method="keyword",
            is_hint_request=bool(is_hint_request)
        )

        return IntentResult(
            intent=Intent.QUESTION_ANSWERING,
            confidence=0.7,  # Lower confidence for default
            method="keyword",
            metadata={
                "is_hint_request": bool(is_hint_request),
                "matched_keyword": is_hint_request,
                "is_default": not bool(is_hint_request)
            }
        )

    def _find_keyword_match(self, query_lower: str, keywords: set) -> Optional[str]:
        """
        Find first matching keyword in query.

        Args:
            query_lower: Lowercase query text
            keywords: Set of keywords to match

        Returns:
            Matched keyword or None
        """
        for keyword in keywords:
            if keyword in query_lower:
                return keyword
        return None

    def is_hint_request(self, query: str) -> bool:
        """Check if query is a hint request."""
        query_lower = query.lower()
        return self._find_keyword_match(query_lower, self.hint_keywords) is not None


# Convenience function
def detect_intent_keyword(query: str) -> IntentResult:
    """Detect intent using keyword matching."""
    return KeywordIntentDetector().detect(query)
