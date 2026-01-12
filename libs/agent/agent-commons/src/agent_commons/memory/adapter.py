"""Agent Memory Adapter - Provides agent-compatible interface to MemoryManager.

This adapter bridges the gap between what subject agents expect and what
MemoryManager provides, enabling seamless integration without modifying
the core MemoryManager implementation.
"""

import logging
from typing import Any, Dict, List, Optional

from agent_commons.memory.manager import MemoryManager
from agent_commons.memory.base import MemoryConfig, MemoryStore

logger = logging.getLogger(__name__)


class AgentMemoryAdapter:
    """Adapter that wraps MemoryManager with agent-expected interface.

    Provides the API expected by AgentContext.memory:
    - cache_kb_results(query, results)
    - get_cached_kb_results(query, limit)
    - save_observation(tool_name, result, query)
    - start_react_episode(query, intent)
    - end_react_episode(outcome, iterations)
    - add_user_message(content)
    - add_assistant_message(content)
    - format_memory_context(query)
    - get_conversation_history(limit)

    Example:
        adapter = AgentMemoryAdapter(
            session_id="session-123",
            agent_id="sd",
        )
        await adapter.start()

        # Use agent-expected interface
        await adapter.add_user_message("Hello")
        adapter.start_react_episode("What is photosynthesis?", "question")
        await adapter.cache_kb_results("photosynthesis", [...])
        adapter.end_react_episode("success", 3)
    """

    def __init__(
        self,
        session_id: str = "",
        agent_id: str = "",
        config: Optional[MemoryConfig] = None,
        store: Optional[MemoryStore] = None,
        embedding_fn: Optional[callable] = None,
    ):
        """Initialize adapter.

        Args:
            session_id: Session identifier
            agent_id: Agent identifier (sd, ttnt, etc.)
            config: Memory configuration
            store: Optional persistent storage
            embedding_fn: Optional embedding function for semantic search
        """
        self.session_id = session_id
        self.agent_id = agent_id

        self._manager = MemoryManager(
            config=config,
            agent_id=agent_id,
            session_id=session_id,
            store=store,
            embedding_fn=embedding_fn,
        )

        self._kb_cache: Dict[str, List[Dict[str, Any]]] = {}

    async def start(self) -> None:
        """Start the memory adapter."""
        await self._manager.start()
        logger.info(f"AgentMemoryAdapter started (agent={self.agent_id}, session={self.session_id})")

    async def stop(self) -> None:
        """Stop the memory adapter."""
        await self._manager.stop()
        logger.info("AgentMemoryAdapter stopped")

    # ============================================
    # Conversation Methods
    # ============================================

    async def add_message(self, role: str, content: str) -> None:
        """Add message to conversation memory."""
        await self._manager.add_message(role, content)

    async def add_user_message(self, content: str) -> None:
        """Add user message to conversation memory."""
        await self._manager.add_message("user", content)

    async def add_assistant_message(self, content: str) -> None:
        """Add assistant message to conversation memory."""
        await self._manager.add_message("assistant", content)

    async def get_conversation_history(self, limit: int = 10) -> List[Dict[str, str]]:
        """Get conversation history."""
        return await self._manager.get_conversation(limit=limit)

    # ============================================
    # Episode Methods (ReAct-specific interface)
    # ============================================

    def start_react_episode(self, query: str, intent: Optional[str] = None) -> None:
        """Start a ReAct episode.

        Args:
            query: User query that initiated the episode
            intent: Detected intent (optional)
        """
        self._manager.start_episode(
            goal=query,
            intent=intent or "unknown",
            episode_type="react",
            agent_id=self.agent_id,
        )

    def end_react_episode(self, outcome: str = "success", iterations: int = 0) -> None:
        """End the current ReAct episode.

        Args:
            outcome: Episode outcome (success/failure)
            iterations: Number of ReAct iterations
        """
        summary = f"Completed in {iterations} iterations"
        self._manager.end_episode(outcome=outcome, summary=summary)

    def start_episode(self, goal: str, context: Optional[Dict[str, Any]] = None) -> None:
        """Start an episode (alternative interface).

        Args:
            goal: Episode goal
            context: Episode context metadata
        """
        metadata = context or {}
        self._manager.start_episode(goal=goal, **metadata)

    def end_episode(self, outcome: str = "success", metadata: Optional[Dict[str, Any]] = None) -> None:
        """End episode (alternative interface).

        Args:
            outcome: Episode outcome
            metadata: Additional metadata (e.g., iterations)
        """
        meta = metadata or {}
        iterations = meta.get("iterations", 0)
        summary = f"Completed with {iterations} iterations" if iterations else None
        self._manager.end_episode(outcome=outcome, summary=summary)

    # ============================================
    # KB Caching Methods
    # ============================================

    async def cache_kb_results(self, query: str, results: List[Dict[str, Any]]) -> None:
        """Cache KB search results in semantic memory.

        Args:
            query: The search query
            results: List of KB search results
        """
        try:
            # Store in local cache for quick retrieval
            self._kb_cache[query.lower()] = results

            # Also store each result as a semantic fact for similarity search
            for result in results[:5]:  # Limit to top 5
                content = result.get("content", str(result))
                tags = ["kb_cache", self.agent_id, query[:50]]
                await self._manager.add_fact(content, tags=tags, importance=0.6)

            logger.debug(f"Cached {len(results)} KB results for query: {query[:50]}...")
        except Exception as e:
            logger.warning(f"Failed to cache KB results: {e}")

    async def get_cached_kb_results(
        self,
        query: str,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """Get cached KB results.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of cached results
        """
        # First check local cache for exact match
        cached = self._kb_cache.get(query.lower(), [])
        if cached:
            return cached[:limit]

        # Fall back to semantic search
        try:
            results = await self._manager.semantic_search(query, limit=limit)
            return [
                {
                    "content": str(item.content),
                    "similarity_score": item.metadata.get("similarity", 0),
                    "source": "semantic_cache",
                }
                for item in results
            ]
        except Exception as e:
            logger.warning(f"Failed to get cached KB results: {e}")
            return []

    # ============================================
    # Observation Methods
    # ============================================

    async def save_observation(
        self,
        tool_name: str,
        result: Any,
        query: str = "",
    ) -> None:
        """Save a tool observation to episodic memory.

        Args:
            tool_name: Name of the tool
            result: Tool result
            query: Associated query
        """
        try:
            observation = {
                "tool": tool_name,
                "result": result,
                "query": query,
            }
            self._manager.record_observation(str(observation))
            logger.debug(f"Saved observation for tool: {tool_name}")
        except Exception as e:
            logger.warning(f"Failed to save observation: {e}")

    # ============================================
    # Context Formatting
    # ============================================

    async def format_memory_context(self, query: str = "") -> str:
        """Format memory context for LLM prompt.

        Args:
            query: Current query for relevance (optional)

        Returns:
            Formatted context string
        """
        return await self._manager.format_context_for_llm(
            include_long_term=True,
            include_episodic=True,
        )

    async def format_context_for_llm(self, query: str = "") -> str:
        """Alias for format_memory_context."""
        return await self.format_memory_context(query)

    async def build_context_for_reasoning(self, query: str) -> Dict[str, Any]:
        """Build context dict for reasoning.

        Args:
            query: Current query

        Returns:
            Context dictionary
        """
        return await self._manager.build_context(
            include_conversation=True,
            include_working=True,
            include_long_term=True,
            include_episodic=True,
            include_semantic=True,
            semantic_query=query,
        )

    # ============================================
    # Pass-through to underlying manager
    # ============================================

    @property
    def working(self):
        """Access working memory."""
        return self._manager.working

    def set_variable(self, key: str, value: Any) -> None:
        """Set a working memory variable."""
        self._manager.set_variable(key, value)

    def get_variable(self, key: str, default: Any = None) -> Any:
        """Get a working memory variable."""
        return self._manager.get_variable(key, default)

    async def get_statistics(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return await self._manager.get_statistics()
