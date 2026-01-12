"""Memory Manager - Unified interface for all memory types.

Provides a single interface to manage all memory systems with:
- Unified remember/recall API
- Automatic memory type selection
- Context building for LLM
- Memory consolidation between types
- Cleanup and statistics
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
    MemoryStore,
)
from agent_commons.memory.short_term import ShortTermMemory
from agent_commons.memory.working import WorkingMemory
from agent_commons.memory.long_term import LongTermMemory
from agent_commons.memory.episodic import EpisodicMemory
from agent_commons.memory.semantic import SemanticMemory

logger = logging.getLogger(__name__)


class MemoryManager:
    """Unified memory management for agents.

    Provides a single interface to manage all 5 memory types:
    - SHORT_TERM: Conversation context, recent messages
    - WORKING: Current task state, variables, scratchpad
    - LONG_TERM: Persistent knowledge with tags and categories
    - EPISODIC: Past events, sessions, episodes
    - SEMANTIC: Facts and embeddings for similarity search

    Features:
    - Unified remember/recall API
    - Automatic cleanup and statistics
    - Context building for LLM
    - Memory consolidation between types

    Example:
        manager = MemoryManager(
            session_id="session-123",
            agent_id="agent-sd",
        )

        # Start manager
        await manager.start()

        # Add conversation
        await manager.add_message("user", "Hello!")
        await manager.add_message("assistant", "Hi there!")

        # Set working variables
        manager.set_variable("topic", "photosynthesis")

        # Store long-term knowledge
        await manager.store_knowledge("Python is a programming language", tags=["python"])

        # Record episode
        manager.start_episode("user_interaction")
        manager.record_action("Answered user question")
        manager.end_episode(outcome="success")

        # Get context for LLM
        context = await manager.build_context()

        # Stop manager
        await manager.stop()
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
        store: Optional[MemoryStore] = None,
        embedding_fn: Optional[callable] = None,
    ):
        """Initialize memory manager.

        Args:
            config: Memory configuration
            agent_id: Agent identifier
            session_id: Current session ID
            store: Optional persistent storage backend
            embedding_fn: Optional function for generating embeddings
        """
        self.config = config or MemoryConfig()
        self.agent_id = agent_id
        self.session_id = session_id

        # Initialize all 5 memory systems
        self.short_term = ShortTermMemory(
            config=self.config,
            session_id=session_id,
        )

        self.working = WorkingMemory(
            config=self.config,
            agent_id=agent_id,
        )

        self.long_term = LongTermMemory(
            config=self.config,
            store=store,
            agent_id=agent_id,
        )

        self.episodic = EpisodicMemory(
            config=self.config,
            store=store,
            agent_id=agent_id,
        )

        self.semantic = SemanticMemory(
            config=self.config,
            embedding_client=embedding_fn,
            agent_id=agent_id,
        )

        self._cleanup_task: Optional[asyncio.Task] = None
        self._started = False

    async def start(self) -> None:
        """Start memory manager and background tasks."""
        if self._started:
            return

        logger.info(f"Starting MemoryManager (session={self.session_id})")

        # Load long-term memories from persistent storage
        await self.long_term.load_from_store()

        # Start cleanup task
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        self._started = True

        logger.info("MemoryManager started")

    async def stop(self) -> None:
        """Stop memory manager and cleanup."""
        if not self._started:
            return

        logger.info("Stopping MemoryManager")

        # Stop cleanup task
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        # Consolidate important memories before shutdown
        try:
            consolidated = await self.consolidate_to_long_term()
            if consolidated:
                logger.info(f"Consolidated {len(consolidated)} memories on shutdown")
        except Exception as e:
            logger.warning(f"Failed to consolidate on shutdown: {e}")

        self._started = False
        logger.info("MemoryManager stopped")

    async def _cleanup_loop(self) -> None:
        """Periodic cleanup of expired memories."""
        while True:
            await asyncio.sleep(self.config.cleanup_interval)
            await self.cleanup()

    async def cleanup(self) -> Dict[str, int]:
        """Clean up expired memories.

        Returns:
            Dict with cleanup counts per memory type
        """
        counts = {
            "short_term": await self.short_term.cleanup_expired(),
            "working": await self.working.cleanup_expired(),
            "long_term": await self.long_term.cleanup_expired(),
            "episodic": await self.episodic.cleanup_expired(),
            "semantic": await self.semantic.cleanup_expired(),
        }
        logger.debug(f"Memory cleanup: {counts}")
        return counts

    # ============================================
    # Unified Memory Interface
    # ============================================

    async def remember(
        self,
        content: Any,
        memory_type: MemoryType = MemoryType.SHORT_TERM,
        importance: float = 0.5,
        **kwargs,
    ) -> MemoryItem:
        """Store a memory item.

        Args:
            content: Content to store
            memory_type: Type of memory
            importance: Importance score (0-1)
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        memory = self._get_memory(memory_type)
        return await memory.store(content, importance=importance, **kwargs)

    async def recall(
        self,
        query: Optional[str] = None,
        memory_types: Optional[List[MemoryType]] = None,
        limit: int = 10,
        **kwargs,
    ) -> List[MemoryItem]:
        """Recall memories from specified types.

        Args:
            query: Search query
            memory_types: Types to search (default: short_term, working, long_term)
            limit: Maximum results

        Returns:
            List of MemoryItems
        """
        if not memory_types:
            memory_types = [
                MemoryType.SHORT_TERM,
                MemoryType.WORKING,
                MemoryType.LONG_TERM,
            ]

        all_items = []
        for mtype in memory_types:
            memory = self._get_memory(mtype)
            items = await memory.retrieve(query=query, limit=limit, **kwargs)
            all_items.extend(items)

        # Sort by importance and recency
        all_items.sort(
            key=lambda x: (x.importance, x.accessed_at),
            reverse=True,
        )

        return all_items[:limit]

    async def forget(
        self,
        item_id: str,
        memory_type: Optional[MemoryType] = None,
    ) -> bool:
        """Forget a memory item.

        Args:
            item_id: ID of item to forget
            memory_type: Type to search (or all if None)

        Returns:
            True if forgotten
        """
        if memory_type:
            memory = self._get_memory(memory_type)
            return await memory.forget(item_id)

        # Try all memory types
        for mtype in MemoryType:
            memory = self._get_memory(mtype)
            if await memory.forget(item_id):
                return True

        return False

    def _get_memory(self, memory_type: MemoryType) -> Memory:
        """Get memory instance by type."""
        memory_map = {
            MemoryType.SHORT_TERM: self.short_term,
            MemoryType.WORKING: self.working,
            MemoryType.LONG_TERM: self.long_term,
            MemoryType.EPISODIC: self.episodic,
            MemoryType.SEMANTIC: self.semantic,
        }
        return memory_map.get(memory_type, self.short_term)

    # ============================================
    # Convenience Methods - Conversation
    # ============================================

    async def add_message(
        self,
        role: str,
        content: str,
        **kwargs,
    ) -> MemoryItem:
        """Add a conversation message."""
        return await self.short_term.add_message(role, content, **kwargs)

    async def get_conversation(
        self,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Get conversation history."""
        return await self.short_term.get_conversation_history(limit=limit)

    # ============================================
    # Convenience Methods - Variables
    # ============================================

    def set_variable(self, key: str, value: Any) -> None:
        """Set a working memory variable."""
        self.working.set(key, value)

    def get_variable(self, key: str, default: Any = None) -> Any:
        """Get a working memory variable."""
        return self.working.get(key, default)

    def delete_variable(self, key: str) -> bool:
        """Delete a working memory variable."""
        return self.working.delete(key)

    # ============================================
    # Convenience Methods - Tasks
    # ============================================

    def start_task(self, goal: str, steps: Optional[List[str]] = None, **kwargs):
        """Start a new task."""
        return self.working.start_task(goal, steps=steps, **kwargs)

    def complete_task(self, result: Any = None):
        """Complete current task."""
        return self.working.complete_task(result)

    def fail_task(self, error: str):
        """Mark task as failed."""
        return self.working.fail_task(error)

    def push_task(self, goal: str, steps: Optional[List[str]] = None, **kwargs):
        """Push a nested subtask."""
        return self.working.push_task(goal, steps=steps, **kwargs)

    # ============================================
    # Convenience Methods - Long Term Knowledge
    # ============================================

    async def store_knowledge(
        self,
        content: Any,
        tags: Optional[List[str]] = None,
        category: Optional[str] = None,
        importance: float = 0.5,
        **kwargs,
    ) -> MemoryItem:
        """Store long-term knowledge.

        Args:
            content: Knowledge content
            tags: Tags for indexing
            category: Category for organization
            importance: Importance score

        Returns:
            The stored MemoryItem
        """
        return await self.long_term.store(
            content=content,
            tags=tags,
            category=category,
            importance=importance,
            **kwargs,
        )

    async def search_knowledge(
        self,
        query: Optional[str] = None,
        tags: Optional[List[str]] = None,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> List[MemoryItem]:
        """Search long-term knowledge.

        Args:
            query: Text search query
            tags: Filter by tags
            category: Filter by category
            limit: Maximum results

        Returns:
            List of MemoryItems
        """
        return await self.long_term.retrieve(
            query=query,
            tags=tags,
            category=category,
            limit=limit,
        )

    async def consolidate_to_long_term(
        self,
        min_importance: float = 0.7,
    ) -> List[MemoryItem]:
        """Consolidate important short-term memories to long-term.

        Args:
            min_importance: Minimum importance threshold

        Returns:
            List of consolidated items
        """
        short_term_items = await self.short_term.retrieve(limit=100)
        return await self.long_term.consolidate(
            short_term_items,
            min_importance=min_importance,
        )

    async def remember_important(
        self,
        content: Any,
        tags: Optional[List[str]] = None,
        category: Optional[str] = None,
        **kwargs,
    ) -> MemoryItem:
        """Store important information in long-term memory.

        Convenience method that stores with high importance (0.8).

        Args:
            content: Content to store
            tags: Tags for indexing
            category: Category for organization
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.long_term.store(
            content=content,
            tags=tags,
            category=category,
            importance=0.8,
            **kwargs,
        )

    # ============================================
    # Convenience Methods - Episodic Memory
    # ============================================

    def start_episode(self, goal: str, **metadata):
        """Start a new episode.

        Args:
            goal: Episode goal/title
            **metadata: Additional metadata (intent, episode_type, agent_id, etc.)
        """
        return self.episodic.start_episode(title=goal, metadata=metadata)

    def end_episode(self, outcome: Optional[str] = None, summary: Optional[str] = None):
        """End current episode."""
        return self.episodic.end_episode(outcome=outcome, summary=summary)

    def record_action(self, action: str, **kwargs):
        """Record an action in current episode."""
        return self.episodic.record_action(action, **kwargs)

    def record_observation(self, observation: str, **kwargs):
        """Record an observation in current episode."""
        return self.episodic.record_observation(observation, **kwargs)

    async def find_similar_episodes(
        self,
        goal: str,
        limit: int = 5,
    ) -> List:
        """Find similar past episodes."""
        return await self.episodic.find_similar_episodes(goal, limit=limit)

    async def record_event(
        self,
        event_type: str,
        content: Any,
        **kwargs,
    ) -> MemoryItem:
        """Record an episodic event.

        Args:
            event_type: Type of event (action, observation, decision, etc.)
            content: Event content
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.episodic.store(
            content=content,
            metadata={"event_type": event_type, **kwargs},
        )

    # ============================================
    # Convenience Methods - Semantic Memory
    # ============================================

    async def add_fact(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        importance: float = 0.5,
    ) -> MemoryItem:
        """Add a semantic fact."""
        return await self.semantic.add_fact(content, tags=tags, importance=importance)

    async def semantic_search(
        self,
        query: str,
        limit: int = 10,
    ) -> List[MemoryItem]:
        """Search semantic memory by similarity.

        Args:
            query: Search query (will be embedded)
            limit: Maximum results

        Returns:
            List of similar MemoryItems
        """
        return await self.semantic.semantic_search(query, limit=limit)

    async def find_related(
        self,
        content: str,
        limit: int = 5,
    ) -> List[MemoryItem]:
        """Find semantically related memories."""
        return await self.semantic.find_related(content, limit=limit)

    async def query_facts(
        self,
        query: str,
        limit: int = 5,
    ) -> List[MemoryItem]:
        """Query semantic facts.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of matching facts
        """
        return await self.semantic.query_facts(query, limit=limit)

    # ============================================
    # Context Building
    # ============================================

    async def build_context(
        self,
        include_conversation: bool = True,
        include_working: bool = True,
        include_long_term: bool = False,
        include_episodic: bool = False,
        include_semantic: bool = False,
        conversation_limit: int = 10,
        knowledge_limit: int = 5,
        episode_limit: int = 3,
        semantic_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build context for LLM from memories.

        Args:
            include_conversation: Include conversation history
            include_working: Include working memory state
            include_long_term: Include relevant long-term knowledge
            include_episodic: Include recent episodes
            include_semantic: Include semantic search results
            conversation_limit: Max messages to include
            knowledge_limit: Max knowledge items to include
            episode_limit: Max episodes to include
            semantic_query: Query for semantic search

        Returns:
            Context dict
        """
        context = {
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id,
            "agent_id": self.agent_id,
        }

        if include_conversation:
            messages = await self.get_conversation(limit=conversation_limit)
            context["conversation"] = messages

        if include_working:
            context["working_memory"] = self.working.snapshot()

        if include_long_term:
            knowledge = await self.long_term.retrieve(limit=knowledge_limit)
            context["long_term_knowledge"] = [
                {"content": item.content, "tags": item.tags}
                for item in knowledge
            ]

        if include_episodic:
            episodes = await self.episodic.get_episodes(limit=episode_limit)
            context["recent_episodes"] = [ep.to_dict() for ep in episodes]

        if include_semantic and semantic_query:
            related = await self.semantic.semantic_search(semantic_query, limit=5)
            context["semantic_matches"] = [
                {"content": item.content, "similarity": item.metadata.get("similarity", 0)}
                for item in related
            ]

        return context

    async def format_context_for_llm(
        self,
        include_long_term: bool = False,
        include_episodic: bool = False,
    ) -> str:
        """Format context as string for LLM.

        Args:
            include_long_term: Include long-term knowledge summary
            include_episodic: Include recent episode summary

        Returns:
            Formatted context string
        """
        ctx = await self.build_context(
            include_long_term=include_long_term,
            include_episodic=include_episodic,
        )
        parts = []

        # Working memory
        if "working_memory" in ctx:
            wm = ctx["working_memory"]

            # Task stack
            if wm.get("task_stack"):
                for i, task in enumerate(wm["task_stack"]):
                    indent = "  " * i
                    parts.append(
                        f"{indent}Task: {task['goal']} "
                        f"(Step {task['current_step']}/{task['total_steps']})"
                    )
            elif wm.get("current_task"):
                task = wm["current_task"]
                parts.append(
                    f"Current Task: {task['goal']} "
                    f"(Step {task['current_step']}/{task['total_steps']})"
                )

            # Variables (limited)
            if wm.get("variables"):
                vars_str = ", ".join(
                    f"{k}={v}" for k, v in list(wm["variables"].items())[:5]
                )
                parts.append(f"Variables: {vars_str}")

            # Scratchpad (last 3) - now handles dict format
            if wm.get("scratchpad"):
                scratchpad = wm["scratchpad"][-3:]
                thoughts = []
                for entry in scratchpad:
                    if isinstance(entry, dict):
                        thoughts.append(entry.get("thought", str(entry)))
                    else:
                        thoughts.append(str(entry))
                parts.append(f"Recent thoughts: {'; '.join(thoughts)}")

        # Long-term knowledge
        if ctx.get("long_term_knowledge"):
            knowledge_items = [k["content"][:100] for k in ctx["long_term_knowledge"][:3]]
            parts.append(f"Relevant knowledge: {'; '.join(knowledge_items)}")

        # Recent episodes
        if ctx.get("recent_episodes"):
            episodes = [
                f"{ep['title']} ({ep.get('outcome', 'unknown')})"
                for ep in ctx["recent_episodes"][:2]
            ]
            parts.append(f"Recent episodes: {'; '.join(episodes)}")

        return "\n".join(parts) if parts else ""

    # ============================================
    # Statistics
    # ============================================

    async def get_statistics(self) -> Dict[str, Any]:
        """Get memory statistics for all memory types.

        Returns:
            Statistics dict with counts and details per type
        """
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "short_term": {
                "count": await self.short_term.count(),
                "token_estimate": await self.short_term.get_token_count(),
            },
            "working": {
                "count": await self.working.count(),
                "variables": len(self.working.get_all_variables()),
                "task_active": self.working.current_task is not None,
                "task_depth": self.working.task_depth,
                "scratchpad_entries": len(self.working.get_scratchpad()),
            },
            "long_term": {
                "count": await self.long_term.count(),
                "categories": await self.long_term.get_categories(),
                "tags": len(await self.long_term.get_tags()),
            },
            "episodic": {
                "count": await self.episodic.count(),
                "episode_active": self.episodic.current_episode is not None,
                "completed_episodes": len(self.episodic._episodes),
            },
            "semantic": {
                "count": await self.semantic.count(),
                "has_embedding_client": self.semantic.embedding_client is not None,
            },
        }

    async def clear_all(self) -> Dict[str, int]:
        """Clear all memories across all types.

        Returns:
            Dict with cleared counts per type
        """
        return {
            "short_term": await self.short_term.clear(),
            "working": await self.working.clear(),
            "long_term": await self.long_term.clear(),
            "episodic": await self.episodic.clear(),
            "semantic": await self.semantic.clear(),
        }

    # ============================================
    # Snapshot and Restore
    # ============================================

    async def snapshot(self) -> Dict[str, Any]:
        """Create a complete snapshot of all memory state.

        Returns:
            Snapshot dict that can be used for restore
        """
        return {
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "working": self.working.snapshot(),
            "episodic": {
                "current_episode": (
                    self.episodic.current_episode.to_dict()
                    if self.episodic.current_episode else None
                ),
            },
        }

    async def restore_working(self, snapshot: Dict[str, Any]) -> bool:
        """Restore working memory from a snapshot.

        Args:
            snapshot: Snapshot from snapshot() method

        Returns:
            True if restored successfully
        """
        if "working" in snapshot:
            return self.working.restore(snapshot["working"])
        return False
