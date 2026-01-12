"""
KB Prefetcher
Prefetches knowledge base content before ReAct loop
"""
import structlog
from typing import Optional, Any, Protocol, List, Dict

from ..models import KBPrefetchResult, Intent

logger = structlog.get_logger(__name__)


class MCPClient(Protocol):
    """Protocol for MCP client."""
    async def kb_search(
        self,
        query: str,
        kb_id: int,
        top_k: int = 5,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search knowledge base."""
        ...


class KBPrefetcher:
    """
    KB Prefetcher supporting multiple strategies.

    Strategies:
    - always: Always prefetch KB
    - intent_based: Prefetch only for learning intents
    - llm_decides: No prefetch (LLM will call tool)
    - prefetch_plus_llm: Prefetch + track remaining searches
    """

    def __init__(
        self,
        strategy: str = "prefetch_plus_llm",
        mcp_client: Optional[Any] = None,
        max_additional_searches: int = 2,
        default_kb_id: int = 12,
        default_top_k: int = 5,
    ):
        """
        Initialize prefetcher.

        Args:
            strategy: Prefetch strategy
            mcp_client: MCP client for KB search
            max_additional_searches: Max additional searches in ReAct loop
            default_kb_id: Default knowledge base ID
            default_top_k: Default number of results
        """
        self.strategy = strategy
        self.mcp_client = mcp_client
        self.max_additional_searches = max_additional_searches
        self.default_kb_id = default_kb_id
        self.default_top_k = default_top_k

    async def prefetch(
        self,
        query: str,
        intent: str,
        subject: Optional[str] = None,
        kb_id: Optional[int] = None,
    ) -> KBPrefetchResult:
        """
        Prefetch KB results based on strategy.

        Args:
            query: Search query
            intent: Detected intent
            subject: Subject code for filtering
            kb_id: Knowledge base ID

        Returns:
            KBPrefetchResult with results and remaining searches
        """
        kb_id = kb_id or self.default_kb_id

        if self.strategy == "always":
            return await self._prefetch_always(query, subject, kb_id)

        elif self.strategy == "intent_based":
            return await self._prefetch_intent_based(query, intent, subject, kb_id)

        elif self.strategy == "llm_decides":
            return self._no_prefetch()

        elif self.strategy == "prefetch_plus_llm":
            return await self._prefetch_plus_llm(query, intent, subject, kb_id)

        else:
            logger.warning("unknown_kb_strategy", strategy=self.strategy, fallback="always")
            return await self._prefetch_always(query, subject, kb_id)

    async def _prefetch_always(
        self,
        query: str,
        subject: Optional[str],
        kb_id: int,
    ) -> KBPrefetchResult:
        """Always prefetch KB results."""
        results = await self._search(query, subject, kb_id)
        return KBPrefetchResult(
            results=results,
            search_count=1,
            remaining_searches=0,  # No additional searches allowed
            query_used=query,
        )

    async def _prefetch_intent_based(
        self,
        query: str,
        intent: str,
        subject: Optional[str],
        kb_id: int,
    ) -> KBPrefetchResult:
        """Prefetch only for learning intents."""
        if intent in Intent.learning_intents():
            results = await self._search(query, subject, kb_id)
            return KBPrefetchResult(
                results=results,
                search_count=1,
                remaining_searches=0,
                query_used=query,
            )
        else:
            return self._no_prefetch()

    def _no_prefetch(self) -> KBPrefetchResult:
        """Return empty result (LLM decides)."""
        return KBPrefetchResult(
            results=[],
            search_count=0,
            remaining_searches=self.max_additional_searches,
            query_used="",
        )

    async def _prefetch_plus_llm(
        self,
        query: str,
        intent: str,
        subject: Optional[str],
        kb_id: int,
    ) -> KBPrefetchResult:
        """Prefetch + allow additional searches in ReAct loop."""
        # Only prefetch for learning intents
        if intent in Intent.learning_intents():
            results = await self._search(query, subject, kb_id)
            return KBPrefetchResult(
                results=results,
                search_count=1,
                remaining_searches=self.max_additional_searches,
                query_used=query,
            )
        else:
            return KBPrefetchResult(
                results=[],
                search_count=0,
                remaining_searches=self.max_additional_searches,
                query_used="",
            )

    async def _search(
        self,
        query: str,
        subject: Optional[str],
        kb_id: int,
    ) -> List[Dict[str, Any]]:
        """Execute KB search."""
        if not self.mcp_client:
            logger.warning("mcp_client_not_configured")
            return []

        try:
            results = await self.mcp_client.kb_search(
                query=query,
                kb_id=kb_id,
                top_k=self.default_top_k,
                subject=subject,
            )
            logger.info(
                "kb_prefetch_complete",
                query=query[:50],
                results_count=len(results),
                subject=subject,
            )
            return results
        except Exception as e:
            logger.error("kb_prefetch_failed", error=str(e))
            return []
