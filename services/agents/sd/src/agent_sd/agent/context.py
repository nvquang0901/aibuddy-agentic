"""Agent context for dependency injection with Memory, Preprocessing, and KnowledgeGraph integration."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Import centralized protocols from agent-commons
from agent_commons.core.protocols import (
    LLMCoreProtocol,
    MCPClientProtocol,
    GuardrailChainProtocol,
    MemoryManagerProtocol,
    PreprocessorProtocol,
    KnowledgeGraphProtocol,
)
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_sd.context")


@dataclass
class AgentContext:
    """Context object holding all agent dependencies.

    This replaces global module-level variables and enables:
    - Proper dependency injection
    - Thread-safe operation
    - Multiple agent instances with different configs
    - Easier testing with mock dependencies

    Integration components (Phase 1-4):
    - memory: AgentMemoryManager for conversation and fact caching
    - preprocessor: AgentPreprocessor for intent detection and KB prefetch
    - knowledge_graph: AgentKnowledgeGraph for entity relationships
    """

    # Core dependencies
    llm_core: Optional[LLMCoreProtocol] = None
    mcp_client: Optional[MCPClientProtocol] = None
    guardrail_chain: Optional[GuardrailChainProtocol] = None
    config: Optional[Any] = None  # SDAgentConfig

    # Integration components (Phase 1-4)
    memory: Optional[Any] = None  # AgentMemoryManager
    preprocessor: Optional[Any] = None  # AgentPreprocessor
    knowledge_graph: Optional[Any] = None  # AgentKnowledgeGraph

    # Agent identification
    agent_id: str = "sd"
    session_id: str = ""
    subject: str = "sd"

    def validate(self) -> None:
        """Validate that required dependencies are set.

        Raises:
            ValueError: If required dependencies are missing
        """
        if self.llm_core is None:
            raise ValueError("LLM core is required but not configured")

    @property
    def is_ready(self) -> bool:
        """Check if context has minimum required dependencies."""
        return self.llm_core is not None

    # ============================================
    # Phase 1-2: Memory Integration
    # ============================================

    @property
    def has_memory(self) -> bool:
        """Check if memory manager is available."""
        return self.memory is not None

    async def cache_kb_results(self, query: str, results: List[Dict[str, Any]]) -> None:
        """Cache KB search results in semantic memory.

        Args:
            query: The search query
            results: List of KB search results
        """
        if not self.has_memory:
            return

        try:
            await self.memory.cache_kb_results(query, results)
            logger.debug(f"Cached {len(results)} KB results for query")
        except Exception as e:
            logger.warning(f"Failed to cache KB results: {e}")

    def start_episode(self, query: str, intent: str = "") -> None:
        """Start a new episode in episodic memory.

        Args:
            query: The user query
            intent: Detected intent
        """
        if not self.has_memory:
            return

        try:
            self.memory.start_episode(
                goal=query,
                context={"intent": intent, "subject": self.subject},
            )
        except Exception as e:
            logger.warning(f"Failed to start episode: {e}")

    def end_episode(self, outcome: str = "success", iterations: int = 0) -> None:
        """End the current episode.

        Args:
            outcome: Episode outcome (success/failure)
            iterations: Number of ReAct iterations
        """
        if not self.has_memory:
            return

        try:
            self.memory.end_episode(
                outcome=outcome,
                metadata={"iterations": iterations},
            )
        except Exception as e:
            logger.warning(f"Failed to end episode: {e}")

    async def add_user_message(self, content: str) -> None:
        """Add user message to conversation memory.

        Args:
            content: Message content
        """
        if not self.has_memory:
            return

        try:
            await self.memory.add_message("user", content)
        except Exception as e:
            logger.warning(f"Failed to add user message: {e}")

    async def add_assistant_message(self, content: str) -> None:
        """Add assistant message to conversation memory.

        Args:
            content: Message content
        """
        if not self.has_memory:
            return

        try:
            await self.memory.add_message("assistant", content)
        except Exception as e:
            logger.warning(f"Failed to add assistant message: {e}")

    async def format_context_for_llm(self, query: str = "") -> str:
        """Format memory context for LLM prompt.

        Args:
            query: Current query for relevance filtering

        Returns:
            Formatted context string
        """
        if not self.has_memory:
            return ""

        try:
            return await self.memory.format_context_for_llm(query)
        except Exception as e:
            logger.warning(f"Failed to format memory context: {e}")
            return ""

    # ============================================
    # Phase 3: Preprocessing Integration
    # ============================================

    @property
    def has_preprocessor(self) -> bool:
        """Check if preprocessor is available."""
        return self.preprocessor is not None

    async def preprocess_query(
        self,
        query: str,
        kb_id: int = 40,
        grade: int = 12,
    ) -> Dict[str, Any]:
        """Run preprocessing pipeline on query.

        Args:
            query: User query
            kb_id: Knowledge base ID (default 40 for SD)
            grade: Student grade level

        Returns:
            Dict with normalized_query, intent, kb_results, kb_context
        """
        if not self.has_preprocessor:
            return {
                "normalized_query": query,
                "intent": "question_answering",
                "intent_confidence": 0.0,
                "kb_results": [],
                "kb_context": "",
            }

        try:
            return await self.preprocessor.preprocess(
                query=query,
                kb_id=kb_id,
                grade=grade,
                session_id=self.session_id,
            )
        except Exception as e:
            logger.warning(f"Preprocessing failed: {e}")
            return {
                "normalized_query": query,
                "intent": "question_answering",
                "intent_confidence": 0.0,
                "kb_results": [],
                "kb_context": "",
            }

    # ============================================
    # Phase 4: Knowledge Graph Integration
    # ============================================

    @property
    def has_knowledge_graph(self) -> bool:
        """Check if knowledge graph is available."""
        return self.knowledge_graph is not None

    def get_kg_context(self, query: str) -> str:
        """Get relevant context from knowledge graph.

        Args:
            query: Query to find related entities/concepts

        Returns:
            Formatted context string from KG
        """
        if not self.has_knowledge_graph:
            return ""

        try:
            return self.knowledge_graph.get_context(query)
        except Exception as e:
            logger.warning(f"Failed to get KG context: {e}")
            return ""

    def add_kg_entity(self, entity_type: str, entity_id: str, properties: Dict[str, Any]) -> None:
        """Add entity to knowledge graph.

        Args:
            entity_type: Type of entity (topic, concept, skill)
            entity_id: Unique entity identifier
            properties: Entity properties
        """
        if not self.has_knowledge_graph:
            return

        try:
            self.knowledge_graph.add_entity(entity_type, entity_id, properties)
        except Exception as e:
            logger.warning(f"Failed to add KG entity: {e}")

    def add_kg_relationship(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add relationship to knowledge graph.

        Args:
            source_id: Source entity ID
            target_id: Target entity ID
            relationship_type: Type of relationship
            properties: Optional relationship properties
        """
        if not self.has_knowledge_graph:
            return

        try:
            self.knowledge_graph.add_relationship(
                source_id, target_id, relationship_type, properties or {}
            )
        except Exception as e:
            logger.warning(f"Failed to add KG relationship: {e}")
