"""
Preprocessing Pipeline
Orchestrates all preprocessing steps
"""
import structlog
from typing import Dict, Any, Optional

from .models import PreprocessedState, Intent
from .normalizer import InputNormalizer
from .intent.detector import HybridIntentDetector
from .kb.prefetcher import KBPrefetcher
from .context import ContextComposer

logger = structlog.get_logger(__name__)


class PreprocessingPipeline:
    """
    Main preprocessing pipeline.

    Orchestrates:
    1. Input normalization
    2. Intent detection
    3. KB prefetching
    4. Context composition
    """

    def __init__(
        self,
        # Mode configurations
        intent_detection_mode: str = "hybrid",
        intent_confidence_threshold: float = 0.8,
        kb_search_strategy: str = "prefetch_plus_llm",
        kb_max_additional_searches: int = 2,
        # Clients
        mcp_client: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        # Defaults
        default_kb_id: int = 12,
        default_max_hints: int = 3,
    ):
        """
        Initialize preprocessing pipeline.

        Args:
            intent_detection_mode: Intent detection mode
            intent_confidence_threshold: Confidence threshold for hybrid mode
            kb_search_strategy: KB search strategy
            kb_max_additional_searches: Max additional KB searches
            mcp_client: MCP client for KB search
            llm_client: LLM client for LLM-based intent detection
            default_kb_id: Default knowledge base ID
            default_max_hints: Default maximum hints
        """
        self.normalizer = InputNormalizer()

        self.intent_detector = HybridIntentDetector(
            mode=intent_detection_mode,
            confidence_threshold=intent_confidence_threshold,
            llm_client=llm_client,
        )

        self.kb_prefetcher = KBPrefetcher(
            strategy=kb_search_strategy,
            mcp_client=mcp_client,
            max_additional_searches=kb_max_additional_searches,
            default_kb_id=default_kb_id,
        )

        self.context_composer = ContextComposer()

        self.default_max_hints = default_max_hints

    async def process(self, input_data: Dict[str, Any]) -> PreprocessedState:
        """
        Run full preprocessing pipeline.

        Args:
            input_data: Raw input containing query and metadata

        Returns:
            PreprocessedState ready for ReAct loop
        """
        # Extract input fields
        query = input_data.get("query", "")
        subject = input_data.get("subject", "")
        grade = input_data.get("grade", 12)
        kb_id = input_data.get("kb_id", None)
        hints_given = input_data.get("hints_given", 0)
        max_hints = input_data.get("max_hints", self.default_max_hints)
        session_id = input_data.get("session_id", "")
        metadata = input_data.get("metadata", {})

        logger.info("preprocessing_start", query=query[:50] if query else "")

        # Step 1: Normalize input
        normalized_query = self.normalizer.normalize(query)
        logger.debug("input_normalized", original_length=len(query), normalized_length=len(normalized_query))

        # Step 2: Detect intent
        intent_result = await self.intent_detector.detect(
            normalized_query,
            context={"subject": subject, "grade": grade}
        )
        logger.info(
            "intent_detected",
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            method=intent_result.method,
        )

        # Check if this is a hint request
        is_hint_request = self.intent_detector.is_hint_request(normalized_query)

        # Step 3: Prefetch KB
        kb_result = await self.kb_prefetcher.prefetch(
            query=normalized_query,
            intent=intent_result.intent,
            subject=subject,
            kb_id=kb_id,
        )
        logger.info(
            "kb_prefetch_complete",
            results_count=len(kb_result.results),
            remaining_searches=kb_result.remaining_searches,
        )

        # Step 4: Compose context
        kb_context = self.context_composer.compose(
            kb_results=kb_result.results,
            intent=intent_result.intent,
            hints_given=hints_given,
            max_hints=max_hints,
            subject=subject,
            grade=grade,
        )

        # Build preprocessed state
        state: PreprocessedState = {
            # Original input
            "original_query": query,
            "normalized_query": normalized_query,

            # Intent detection
            "intent": intent_result.intent,
            "intent_confidence": intent_result.confidence,
            "intent_method": intent_result.method,

            # KB prefetch
            "kb_results": kb_result.results,
            "kb_context": kb_context,
            "kb_search_remaining": kb_result.remaining_searches,

            # Hint tracking
            "hints_given": hints_given,
            "max_hints": max_hints,
            "is_hint_request": is_hint_request,

            # Metadata
            "subject": subject,
            "grade": grade,
            "session_id": session_id,
            "metadata": {
                **metadata,
                "intent_metadata": intent_result.metadata,
            },
        }

        logger.info("preprocessing_complete", intent=intent_result.intent)
        return state

    async def process_simple(self, query: str) -> PreprocessedState:
        """
        Simple processing with just a query.

        Args:
            query: User query

        Returns:
            PreprocessedState
        """
        return await self.process({"query": query})
