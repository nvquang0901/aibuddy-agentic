"""Protocol definitions for agent communication.

Provides type-safe interfaces for agent components using Python Protocols:
- AgentProtocol: Interface for agents
- OrchestratorProtocol: Interface for orchestrators
- LLMProtocol: Interface for LLM clients (orchestrator use)
- LLMCoreProtocol: Interface for LLM Core client (agent use)
- MCPClientProtocol: Interface for MCP clients
- GuardrailChainProtocol: Interface for guardrail chains
- MemoryManagerProtocol: Interface for memory managers
- PreprocessorProtocol: Interface for preprocessors
- KnowledgeGraphProtocol: Interface for knowledge graphs
- DatabaseProtocol: Interface for database connections
- EmbeddingProtocol: Interface for embedding models
"""

from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class AgentProtocol(Protocol):
    """Protocol that all agents must implement.

    Use this protocol for type checking agent instances.

    Example:
        def register_agent(agent: AgentProtocol):
            assert isinstance(agent, AgentProtocol)
            # ...
    """

    @property
    def name(self) -> str:
        """Agent name."""
        ...

    async def initialize(self) -> None:
        """Initialize the agent."""
        ...

    async def shutdown(self) -> None:
        """Shutdown the agent."""
        ...

    def get_system_prompt(self) -> str:
        """Get system prompt."""
        ...

    def get_available_tools(self) -> List[str]:
        """Get available tools."""
        ...

    async def process(
        self,
        message: str,
        context: Optional[dict] = None,
        session_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Process a message."""
        ...

    async def can_handle(
        self,
        message: str,
        context: Optional[dict] = None,
    ) -> float:
        """Check if agent can handle message (0.0 to 1.0)."""
        ...


@runtime_checkable
class OrchestratorProtocol(Protocol):
    """Protocol for orchestrators that manage multiple agents."""

    async def register_agent(self, name: str, url: str) -> None:
        """Register an agent by name and URL."""
        ...

    async def unregister_agent(self, name: str) -> bool:
        """Unregister an agent."""
        ...

    async def route(
        self,
        message: str,
        context: Optional[dict] = None,
    ) -> str:
        """Route message to best agent, return agent name."""
        ...

    async def process(
        self,
        message: str,
        session_id: str,
        context: Optional[dict] = None,
    ) -> AsyncIterator[str]:
        """Process message with appropriate agent."""
        ...


@runtime_checkable
class LLMProtocol(Protocol):
    """Protocol for LLM instances (orchestrator use).

    This is used by orchestrators for general LLM communication.
    For agent-specific use, see LLMCoreProtocol.
    """

    async def generate(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[dict]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """Generate response from messages.

        Args:
            max_tokens: Maximum tokens to generate (None = use config default)

        Returns object with 'content' attribute and optionally 'tool_calls'.
        """
        ...

    async def stream(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[dict]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """Stream response chunks.

        Args:
            max_tokens: Maximum tokens to generate (None = use config default)
        """
        ...


@runtime_checkable
class LLMCoreProtocol(Protocol):
    """Protocol for LLM Core client (agent use).

    This is used by agents for ReAct loop communication with LLM Core service.
    Provides simplified interface compared to LLMProtocol.
    """

    async def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 1024,
    ) -> Any:
        """Send chat request to LLM.

        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens in response

        Returns:
            Response object with content and metadata
        """
        ...


@runtime_checkable
class MCPClientProtocol(Protocol):
    """Protocol for MCP (Model Context Protocol) client.

    Includes both standard MCP methods and agent-specific convenience methods.
    """

    # Standard MCP methods
    async def list_tools(self) -> List[dict]:
        """List available tools.

        Returns list of tool definitions with 'name', 'description', 'parameters'.
        """
        ...

    async def call_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
    ) -> Any:
        """Call a tool by name with arguments."""
        ...

    async def list_resources(self) -> List[dict]:
        """List available resources."""
        ...

    async def read_resource(self, uri: str) -> Any:
        """Read a resource by URI."""
        ...

    # Agent-specific convenience methods
    async def kb_search(self, query: str) -> Any:
        """Search knowledge base.

        Args:
            query: Search query string

        Returns:
            Search results from knowledge base
        """
        ...

    def list_all_tools(self) -> List[dict]:
        """List all available tools (sync version).

        Returns:
            List of tool definitions
        """
        ...

    def get_tool_descriptions(self) -> str:
        """Get formatted tool descriptions for LLM prompt.

        Returns:
            Formatted string with tool names and descriptions
        """
        ...


@runtime_checkable
class DatabaseProtocol(Protocol):
    """Protocol for database connections."""

    async def save_conversation(
        self,
        session_id: str,
        messages: List[dict],
    ) -> None:
        """Save conversation history."""
        ...

    async def load_conversation(
        self,
        session_id: str,
    ) -> List[dict]:
        """Load conversation history."""
        ...

    async def save_memory(
        self,
        item_id: str,
        content: Any,
        metadata: Optional[dict] = None,
    ) -> None:
        """Save a memory item."""
        ...

    async def load_memory(
        self,
        item_id: str,
    ) -> Optional[Any]:
        """Load a memory item."""
        ...


@runtime_checkable
class EmbeddingProtocol(Protocol):
    """Protocol for embedding models."""

    async def embed(self, text: str) -> List[float]:
        """Get embedding for text."""
        ...

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        ...

    @property
    def dimension(self) -> int:
        """Embedding dimension."""
        ...


# =============================================================================
# Agent Integration Protocols
# =============================================================================


@runtime_checkable
class GuardrailChainProtocol(Protocol):
    """Protocol for guardrail chain.

    Validates actions before execution to ensure safety and compliance.
    """

    async def check(self, state: Dict[str, Any], action: Dict[str, Any]) -> Any:
        """Check if action is allowed.

        Args:
            state: Current agent state
            action: Proposed action to validate

        Returns:
            Validation result with allowed/blocked status
        """
        ...


@runtime_checkable
class MemoryManagerProtocol(Protocol):
    """Protocol for agent memory management.

    Handles conversation history, fact caching, and episodic memory.
    """

    async def cache_kb_results(self, query: str, results: List[Dict[str, Any]]) -> None:
        """Cache KB search results in semantic memory.

        Args:
            query: The search query
            results: List of KB search results
        """
        ...

    async def get_cached_kb_results(
        self, query: str, limit: int = 3
    ) -> List[Dict[str, Any]]:
        """Get cached KB results from memory.

        Args:
            query: Query to search for similar cached results
            limit: Maximum number of results to return

        Returns:
            List of cached results
        """
        ...

    async def add_message(self, role: str, content: str) -> None:
        """Add message to conversation memory.

        Args:
            role: Message role ('user' or 'assistant')
            content: Message content
        """
        ...

    async def get_conversation_history(self, limit: int = 10) -> List[Dict[str, str]]:
        """Get conversation history.

        Args:
            limit: Maximum number of messages to return

        Returns:
            List of message dicts with 'role' and 'content'
        """
        ...

    def start_episode(self, goal: str, context: Optional[Dict[str, Any]] = None) -> None:
        """Start a new episode in episodic memory.

        Args:
            goal: Episode goal
            context: Optional context metadata
        """
        ...

    def end_episode(
        self, outcome: str = "success", metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """End current episode.

        Args:
            outcome: Episode outcome (success/failure)
            metadata: Optional metadata
        """
        ...

    async def format_context_for_llm(self, query: str = "") -> str:
        """Format memory context for LLM prompt.

        Args:
            query: Current query for relevance filtering

        Returns:
            Formatted context string
        """
        ...


@runtime_checkable
class PreprocessorProtocol(Protocol):
    """Protocol for input preprocessing.

    Handles query normalization, intent detection, and KB prefetching.
    """

    async def preprocess(
        self,
        query: str,
        kb_id: int = 10,
        grade: int = 12,
        session_id: str = "",
    ) -> Dict[str, Any]:
        """Run preprocessing pipeline on query.

        Args:
            query: User query
            kb_id: Knowledge base ID
            grade: Student grade level
            session_id: Session identifier

        Returns:
            Dict with normalized_query, intent, kb_results, kb_context
        """
        ...


@runtime_checkable
class KnowledgeGraphProtocol(Protocol):
    """Protocol for knowledge graph operations.

    Handles entity relationships and context enrichment.
    """

    def get_context(self, query: str) -> str:
        """Get relevant context from knowledge graph.

        Args:
            query: Query to find related entities/concepts

        Returns:
            Formatted context string from KG
        """
        ...

    def add_entity(
        self, entity_type: str, entity_id: str, properties: Dict[str, Any]
    ) -> None:
        """Add entity to knowledge graph.

        Args:
            entity_type: Type of entity (topic, concept, skill)
            entity_id: Unique entity identifier
            properties: Entity properties
        """
        ...

    def add_relationship(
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
        ...

    def populate_from_kb_results(self, results: List[Dict[str, Any]]) -> None:
        """Populate knowledge graph from KB search results.

        Args:
            results: KB search results to extract entities from
        """
        ...

    def format_context_for_prompt(self, query: str) -> str:
        """Format KG context for LLM prompt.

        Args:
            query: Query for context relevance

        Returns:
            Formatted context string
        """
        ...

    def enrich_context(self, query: str) -> Dict[str, Any]:
        """Get knowledge graph enrichment data.

        Args:
            query: Query to enrich

        Returns:
            Dict with related entities, concepts, relationships
        """
        ...
