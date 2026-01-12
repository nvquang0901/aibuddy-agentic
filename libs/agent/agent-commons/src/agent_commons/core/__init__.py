"""Core Agent Components.

Provides the fundamental agent building blocks:
- BaseAgent: Base class for all agents
- AgentConfig: Agent configuration
- AgentCapability: Agent capability definitions
- AgentState: Agent execution state
- AgentLoop: ReAct execution loop
- Protocols: Type-safe interfaces
- Parallel Tools: Parallel tool execution
- Context: Context management with truncation and summarization
"""

from agent_commons.core.base import (
    BaseAgent,
    AgentConfig,
    AgentCapability,
    AgentMetadata,
)
from agent_commons.core.state import (
    AgentState,
    Message,
    MessageRole,
    ToolCall,
    ThinkingStep,
)
from agent_commons.core.loop import AgentLoop
from agent_commons.core.adaptation import (
    AdaptationClient,
    AdaptationResult,
    get_adaptation_client,
    reset_adaptation_client,
)
from agent_commons.core.protocols import (
    # Core protocols
    AgentProtocol,
    OrchestratorProtocol,
    LLMProtocol,
    LLMCoreProtocol,
    MCPClientProtocol,
    DatabaseProtocol,
    EmbeddingProtocol,
    # Agent integration protocols
    GuardrailChainProtocol,
    MemoryManagerProtocol,
    PreprocessorProtocol,
    KnowledgeGraphProtocol,
)
from agent_commons.core.tools import (
    ToolCallRequest,
    ToolResult,
    ExecutionStrategy,
    ParallelToolExecutor,
    DependencyGraph,
    SmartToolExecutor,
)
from agent_commons.core.context import (
    ContextConfig,
    ContextManager,
    TokenCounter,
    SlidingWindow,
    ConversationSummarizer,
    ContextSummaryManager,
    HistoryTruncator,
)

__all__ = [
    # Base
    "BaseAgent",
    "AgentConfig",
    "AgentCapability",
    "AgentMetadata",
    # State
    "AgentState",
    "Message",
    "MessageRole",
    "ToolCall",
    "ThinkingStep",
    # Loop
    "AgentLoop",
    # Adaptation
    "AdaptationClient",
    "AdaptationResult",
    "get_adaptation_client",
    "reset_adaptation_client",
    # Core Protocols
    "AgentProtocol",
    "OrchestratorProtocol",
    "LLMProtocol",
    "LLMCoreProtocol",
    "MCPClientProtocol",
    "DatabaseProtocol",
    "EmbeddingProtocol",
    # Agent Integration Protocols
    "GuardrailChainProtocol",
    "MemoryManagerProtocol",
    "PreprocessorProtocol",
    "KnowledgeGraphProtocol",
    # Tools
    "ToolCallRequest",
    "ToolResult",
    "ExecutionStrategy",
    "ParallelToolExecutor",
    "DependencyGraph",
    "SmartToolExecutor",
    # Context
    "ContextConfig",
    "ContextManager",
    "TokenCounter",
    "SlidingWindow",
    "ConversationSummarizer",
    "ContextSummaryManager",
    "HistoryTruncator",
]
