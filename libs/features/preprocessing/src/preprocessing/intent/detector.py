"""
Hybrid Intent Detector
Combines keyword and LLM-based intent detection
"""
import structlog
from typing import Optional, Any, Protocol

from ..models import IntentResult, Intent
from .keyword import KeywordIntentDetector

logger = structlog.get_logger(__name__)


class LLMClient(Protocol):
    """Protocol for LLM client."""
    async def classify_intent(self, query: str, context: dict) -> IntentResult:
        """Classify intent using LLM."""
        ...


class HybridIntentDetector:
    """
    Hybrid intent detector supporting multiple modes.

    Modes:
    - keyword: Pure keyword matching (deterministic)
    - llm: Full LLM-based detection
    - hybrid: Keyword first, LLM fallback if low confidence
    - keyword_verify: Keyword + LLM verification
    """

    def __init__(
        self,
        mode: str = "hybrid",
        confidence_threshold: float = 0.8,
        llm_client: Optional[Any] = None,
        keyword_detector: Optional[KeywordIntentDetector] = None,
    ):
        """
        Initialize hybrid detector.

        Args:
            mode: Detection mode (keyword, llm, hybrid, keyword_verify)
            confidence_threshold: Threshold for LLM fallback in hybrid mode
            llm_client: Optional LLM client for LLM modes
            keyword_detector: Optional custom keyword detector
        """
        self.mode = mode
        self.confidence_threshold = confidence_threshold
        self.llm_client = llm_client
        self.keyword_detector = keyword_detector or KeywordIntentDetector()

    async def detect(self, query: str, context: Optional[dict] = None) -> IntentResult:
        """
        Detect intent based on configured mode.

        Args:
            query: User query text
            context: Optional context for LLM detection

        Returns:
            IntentResult with detected intent
        """
        context = context or {}

        if self.mode == "keyword":
            return self._detect_keyword(query)

        elif self.mode == "llm":
            return await self._detect_llm(query, context)

        elif self.mode == "hybrid":
            return await self._detect_hybrid(query, context)

        elif self.mode == "keyword_verify":
            return await self._detect_keyword_verify(query, context)

        else:
            logger.warning("unknown_intent_mode", mode=self.mode, fallback="keyword")
            return self._detect_keyword(query)

    def _detect_keyword(self, query: str) -> IntentResult:
        """Detect using keyword matching only."""
        return self.keyword_detector.detect(query)

    async def _detect_llm(self, query: str, context: dict) -> IntentResult:
        """Detect using LLM only."""
        if not self.llm_client:
            logger.warning("llm_client_not_configured", fallback="keyword")
            return self._detect_keyword(query)

        try:
            return await self.llm_client.classify_intent(query, context)
        except Exception as e:
            logger.error("llm_intent_detection_failed", error=str(e), fallback="keyword")
            return self._detect_keyword(query)

    async def _detect_hybrid(self, query: str, context: dict) -> IntentResult:
        """
        Hybrid detection: keyword first, LLM fallback if low confidence.
        """
        # First try keyword
        keyword_result = self._detect_keyword(query)

        # If high confidence, use keyword result
        if keyword_result.confidence >= self.confidence_threshold:
            logger.debug(
                "hybrid_using_keyword",
                intent=keyword_result.intent,
                confidence=keyword_result.confidence
            )
            return keyword_result

        # Low confidence - try LLM if available
        if self.llm_client:
            try:
                llm_result = await self.llm_client.classify_intent(query, context)
                llm_result.method = "hybrid"
                llm_result.metadata["keyword_intent"] = keyword_result.intent
                llm_result.metadata["keyword_confidence"] = keyword_result.confidence
                logger.debug(
                    "hybrid_using_llm",
                    intent=llm_result.intent,
                    confidence=llm_result.confidence
                )
                return llm_result
            except Exception as e:
                logger.error("llm_fallback_failed", error=str(e))

        # Return keyword result as fallback
        keyword_result.method = "hybrid"
        return keyword_result

    async def _detect_keyword_verify(self, query: str, context: dict) -> IntentResult:
        """
        Keyword detection with LLM verification.
        """
        # First get keyword result
        keyword_result = self._detect_keyword(query)

        # Verify with LLM if available
        if self.llm_client:
            try:
                # Ask LLM to verify the keyword detection
                verification_context = {
                    **context,
                    "proposed_intent": keyword_result.intent,
                    "proposed_confidence": keyword_result.confidence,
                }
                llm_result = await self.llm_client.classify_intent(query, verification_context)

                # If LLM agrees, boost confidence
                if llm_result.intent == keyword_result.intent:
                    keyword_result.confidence = min(1.0, keyword_result.confidence + 0.1)
                    keyword_result.metadata["llm_verified"] = True
                else:
                    # LLM disagrees - use LLM result but note the discrepancy
                    llm_result.metadata["keyword_intent"] = keyword_result.intent
                    llm_result.metadata["verification_disagreement"] = True
                    return llm_result

            except Exception as e:
                logger.error("llm_verification_failed", error=str(e))

        keyword_result.method = "keyword_verify"
        return keyword_result

    def is_hint_request(self, query: str) -> bool:
        """Check if query is a hint request."""
        return self.keyword_detector.is_hint_request(query)
