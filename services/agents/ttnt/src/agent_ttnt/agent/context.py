"""Agent context for dependency injection with integrated Memory, Preprocessing, and KnowledgeGraph."""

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

logger = AgentLogger("agent_ttnt.context")

# Try to import integration components
try:
    from integration import (
        AgentMemoryManager,
        AgentPreprocessor,
        AgentKnowledgeGraph,
        MemoryIntegrationConfig,
        PreprocessorConfig,
        KnowledgeGraphConfig,
    )
    INTEGRATION_AVAILABLE = True
except ImportError:
    INTEGRATION_AVAILABLE = False
    logger.warning("Integration package not available - using basic context")


@dataclass
class AgentContext:
    """Context object holding all agent dependencies.

    This replaces global module-level variables and enables:
    - Proper dependency injection
    - Thread-safe operation
    - Multiple agent instances with different configs
    - Easier testing with mock dependencies

    Now includes:
    - Memory management (conversation, facts, episodes)
    - Input preprocessing (normalization, intent detection)
    - Knowledge graph enrichment
    """

    # Core dependencies
    llm_core: Optional[LLMCoreProtocol] = None
    mcp_client: Optional[MCPClientProtocol] = None
    guardrail_chain: Optional[GuardrailChainProtocol] = None
    config: Optional[Any] = None  # TTNTAgentConfig

    # Integration components (Phase 1-4)
    memory: Optional[Any] = None  # AgentMemoryManager
    preprocessor: Optional[Any] = None  # AgentPreprocessor
    knowledge_graph: Optional[Any] = None  # AgentKnowledgeGraph

    # Session info
    agent_id: str = "ttnt"
    session_id: str = ""
    subject: str = "ttnt"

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

    @property
    def has_memory(self) -> bool:
        """Check if memory is available."""
        return self.memory is not None

    @property
    def has_preprocessor(self) -> bool:
        """Check if preprocessor is available."""
        return self.preprocessor is not None

    @property
    def has_knowledge_graph(self) -> bool:
        """Check if knowledge graph is available."""
        return self.knowledge_graph is not None

    # ============================================
    # Memory Operations
    # ============================================

    async def cache_kb_results(self, query: str, results: List[Dict[str, Any]]):
        """Cache KB search results in memory."""
        if self.memory:
            await self.memory.cache_kb_results(query, results)
            # Also populate knowledge graph
            if self.knowledge_graph:
                self.knowledge_graph.populate_from_kb_results(results)

    async def get_cached_kb_results(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Get cached KB results from memory."""
        if not self.memory:
            return []
        cached = await self.memory.get_cached_kb_results(query, limit=limit)
        return [
            {"content": str(item.content), "score": item.metadata.get("similarity_score", 0), "source": "cache"}
            for item in cached
        ]

    async def save_observation(self, tool_name: str, result: Any, query: str = ""):
        """Save tool observation to memory."""
        if self.memory:
            await self.memory.save_observation(tool_name, result, query)

    def start_episode(self, query: str, intent: str = None):
        """Start a ReAct episode."""
        if self.memory:
            self.memory.start_react_episode(query, intent)

    def end_episode(self, outcome: str = "success", iterations: int = 0):
        """End current ReAct episode."""
        if self.memory:
            self.memory.end_react_episode(outcome, iterations)

    async def get_conversation_history(self, limit: int = 10) -> List[Dict[str, str]]:
        """Get conversation history from memory."""
        if not self.memory:
            return []
        return await self.memory.get_conversation_history(limit=limit)

    async def add_user_message(self, content: str):
        """Add user message to memory."""
        if self.memory:
            await self.memory.add_user_message(content)

    async def add_assistant_message(self, content: str):
        """Add assistant message to memory."""
        if self.memory:
            await self.memory.add_assistant_message(content)

    # ============================================
    # Preprocessing Operations
    # ============================================

    async def preprocess(
        self,
        query: str,
        grade: int = 12,
        kb_id: int = None,
        hints_given: int = 0,
        max_hints: int = None,
    ) -> Dict[str, Any]:
        """Preprocess input query."""
        if self.preprocessor:
            return await self.preprocessor.process(
                query=query,
                subject=self.subject,
                grade=grade,
                kb_id=kb_id,
                hints_given=hints_given,
                max_hints=max_hints,
                session_id=self.session_id,
            )
        # Fallback
        return {
            "original_query": query,
            "normalized_query": query.strip(),
            "intent": "general",
            "intent_confidence": 0.5,
            "kb_results": [],
            "kb_search_remaining": 2,
        }

    # ============================================
    # Knowledge Graph Operations
    # ============================================

    def get_kg_context(self, query: str) -> str:
        """Get knowledge graph context for query."""
        if not self.knowledge_graph:
            return ""
        return self.knowledge_graph.format_context_for_prompt(query)

    def enrich_with_knowledge(self, query: str) -> Dict[str, Any]:
        """Get knowledge graph enrichment."""
        if not self.knowledge_graph:
            return {}
        return self.knowledge_graph.enrich_context(query)

    # ============================================
    # Context Building
    # ============================================

    async def build_reasoning_context(self, query: str) -> Dict[str, Any]:
        """Build full context for reasoning."""
        context = {}

        # Memory context
        if self.memory:
            context["memory"] = await self.memory.build_context_for_reasoning(query)

        # Knowledge graph context
        if self.knowledge_graph:
            context["knowledge_graph"] = self.enrich_with_knowledge(query)

        return context

    async def format_context_for_llm(self, query: str) -> str:
        """Format all context as string for LLM prompt."""
        parts = []

        if self.memory:
            memory_str = await self.memory.format_memory_context(query)
            if memory_str:
                parts.append(memory_str)

        if self.knowledge_graph:
            kg_str = self.get_kg_context(query)
            if kg_str:
                parts.append(kg_str)

        return "\n\n".join(parts) if parts else ""
