"""
Agent Commons - Shared utilities for AI Buddy agents.

This package provides common functionality used across all agents
to reduce code duplication and ensure consistency.

Submodules:
    - core: Agent base classes, state, loop, protocols, parallel tools
    - http: FastAPI app factory, lifespan, middleware, models, streaming
    - react: ReAct pattern parser and state
    - utils: Config, logging, text utilities
    - domain: Domain-specific (education) QA bank and intent detection
    - memory: Memory management (5 types)
    - prompts: Standardized prompt factories with llm-core integration
"""

# =============================================================================
# HTTP/FastAPI (from http/)
# =============================================================================
from agent_commons.http import (
    # Models
    BaseQueryRequest,
    BaseQueryResponse,
    HealthResponse,
    MetadataResponse,
    InfoResponse,
    ErrorResponse,
    # Middleware
    HealthCheckFilter,
    setup_health_check_filter,
    LatencyTracker,
    # Lifespan
    create_agent_lifespan,
    AgentDependencies,
    get_dependencies,
    # App Factory
    create_agent_app,
    add_custom_endpoint,
    get_user_friendly_error,
    # Streaming
    StreamMetrics,
    TokenBuffer,
    StreamingResponse,
    stream_with_metrics,
    buffered_stream,
)

# =============================================================================
# Utils (from utils/)
# =============================================================================
from agent_commons.utils import (
    # Config
    BaseAgentConfig,
    get_base_config,
    # Logging
    configure_logging,
    get_logger,
    bind_context,
    clear_context,
    LogContext,
    log_request,
    log_response,
    log_error,
    log_tool_call,
    log_llm_call,
    # Text
    normalize_text,
    normalize_query,
    remove_special_chars,
    clean_response,
    format_code_blocks,
    truncate_text,
    post_process_response,
    strip_markdown,
    extract_code_blocks,
    count_words,
    estimate_tokens,
    truncate_to_word_limit,
)

# =============================================================================
# ReAct Pattern (from react/)
# =============================================================================
from agent_commons.react import (
    # Models
    AgentAction,
    AgentObservation,
    # Result
    BaseAgentResult,
    # Parser
    parse_react_output,
    build_scratchpad,
    # State
    BaseLoopState,
    create_base_state,
    # Nodes
    base_execute_node,
    base_observe_node,
    base_respond_node,
    # Helpers
    should_use_direct_answer,
    detect_politics_topic,
    build_conversation_context,
    extract_kb_context,
)

# =============================================================================
# Exceptions
# =============================================================================
from agent_commons.exceptions import (
    AgentError,
    ToolExecutionError,
    GuardrailBlockedError,
    MaxIterationsError,
    KBSearchError,
    LLMError,
    ConfigurationError,
    ContextNotFoundError,
    MemoryOperationError,
    ToolLoadError,
    MCPConnectionError,
    ValidationError,
)

# =============================================================================
# Domain-Specific (from domain/)
# =============================================================================
from agent_commons.domain import (
    # QA Bank
    search_qa_bank,
    dynamic_threshold_qa_bank,
    generate_reference,
    parse_qa_bank_result,
    get_qa_bank_answer,
    format_qa_bank_response,
    QABankResult,
    SUBJECT_NAME_MAP,
    EXCLUDED_QA_TYPES,
    # Intent
    Intent,
    detect_intent,
    is_hint_request,
    is_chitchat,
    requires_kb_search,
    get_intent_metadata,
    IntentDetector,
    QUIZ_CREATION_KEYWORDS,
    QUIZ_EVALUATION_KEYWORDS,
    CHITCHAT_KEYWORDS,
    HINT_KEYWORDS,
)

# =============================================================================
# QA Bank Utilities (from qa_bank/)
# =============================================================================
from agent_commons.qa_bank import (
    check_qa_bank_relevance,
)

# =============================================================================
# Memory System (from memory/)
# =============================================================================
from agent_commons.memory import (
    # Base
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
    MemoryStore,
    MongoMemoryStore,
    # Memory types
    ShortTermMemory,
    WorkingMemory,
    TaskState,
    LongTermMemory,
    EpisodicMemory,
    Episode,
    SemanticMemory,
    # Redis-backed
    RedisShortTermMemory,
    RedisChatStore,
    RedisChatStoreConfig,
    ChatMessage,
    get_redis_chat_store,
    # Manager
    MemoryManager,
)

# =============================================================================
# Prompts (from prompts/)
# =============================================================================
from agent_commons.prompts import (
    # Base
    BasePromptFactory,
    PromptConfig,
    BuiltPrompt,
    # ReAct
    REACT_FORMAT_PROMPT,
    REACT_FORMAT_PROMPT_VI,
    build_scratchpad,
    build_full_react_prompt,
    format_tool_descriptions,
    # Factories
    TTNTPromptFactory,
    VHNTPromptFactory,
    BlockPromptFactory,
    HTLTPromptFactory,
    SDPromptFactory,
    # Registry
    FACTORY_REGISTRY,
    get_factory,
    create_factory,
)

# =============================================================================
# Core Agent Components (from core/)
# =============================================================================
from agent_commons.core import (
    # Agent Base
    BaseAgent,
    AgentConfig,
    AgentCapability,
    AgentMetadata,
    # Agent State
    AgentState,
    Message,
    MessageRole,
    ToolCall,
    ThinkingStep,
    # Agent Loop
    AgentLoop,
    # Protocols
    AgentProtocol,
    OrchestratorProtocol,
    LLMProtocol,
    MCPClientProtocol,
    DatabaseProtocol,
    EmbeddingProtocol,
    # Parallel Tools
    ToolCallRequest,
    ToolResult,
    ExecutionStrategy,
    ParallelToolExecutor,
    DependencyGraph,
    SmartToolExecutor,
    # Context Management
    ContextConfig,
    ContextManager,
    TokenCounter,
    SlidingWindow,
    ConversationSummarizer,
    ContextSummaryManager,
    HistoryTruncator,
)

__all__ = [
    # HTTP - Models
    "BaseQueryRequest",
    "BaseQueryResponse",
    "HealthResponse",
    "MetadataResponse",
    "InfoResponse",
    "ErrorResponse",
    # HTTP - Middleware
    "HealthCheckFilter",
    "setup_health_check_filter",
    "LatencyTracker",
    # HTTP - Lifespan
    "create_agent_lifespan",
    "AgentDependencies",
    "get_dependencies",
    # HTTP - App Factory
    "create_agent_app",
    "add_custom_endpoint",
    "get_user_friendly_error",
    # HTTP - Streaming
    "StreamMetrics",
    "TokenBuffer",
    "StreamingResponse",
    "stream_with_metrics",
    "buffered_stream",
    # Utils - Config
    "BaseAgentConfig",
    "get_base_config",
    # Utils - Logging
    "configure_logging",
    "get_logger",
    "bind_context",
    "clear_context",
    "LogContext",
    "log_request",
    "log_response",
    "log_error",
    "log_tool_call",
    "log_llm_call",
    # Utils - Text
    "normalize_text",
    "normalize_query",
    "remove_special_chars",
    "clean_response",
    "format_code_blocks",
    "truncate_text",
    "post_process_response",
    "strip_markdown",
    "extract_code_blocks",
    "count_words",
    "estimate_tokens",
    "truncate_to_word_limit",
    # ReAct - Models
    "AgentAction",
    "AgentObservation",
    # ReAct - Result
    "BaseAgentResult",
    # ReAct - Parser
    "parse_react_output",
    "build_scratchpad",
    # ReAct - State
    "BaseLoopState",
    "create_base_state",
    # ReAct - Nodes
    "base_execute_node",
    "base_observe_node",
    "base_respond_node",
    # ReAct - Helpers
    "should_use_direct_answer",
    "detect_politics_topic",
    "build_conversation_context",
    "extract_kb_context",
    # Exceptions
    "AgentError",
    "ToolExecutionError",
    "GuardrailBlockedError",
    "MaxIterationsError",
    "KBSearchError",
    "LLMError",
    "ConfigurationError",
    "ContextNotFoundError",
    "MemoryOperationError",
    "ToolLoadError",
    "MCPConnectionError",
    "ValidationError",
    # Domain - QA Bank
    "search_qa_bank",
    "dynamic_threshold_qa_bank",
    "generate_reference",
    "parse_qa_bank_result",
    "get_qa_bank_answer",
    "format_qa_bank_response",
    "QABankResult",
    "SUBJECT_NAME_MAP",
    "EXCLUDED_QA_TYPES",
    # QA Bank Utilities
    "check_qa_bank_relevance",
    # Domain - Intent
    "Intent",
    "detect_intent",
    "is_hint_request",
    "is_chitchat",
    "requires_kb_search",
    "get_intent_metadata",
    "IntentDetector",
    "QUIZ_CREATION_KEYWORDS",
    "QUIZ_EVALUATION_KEYWORDS",
    "CHITCHAT_KEYWORDS",
    "HINT_KEYWORDS",
    # Memory - Base
    "Memory",
    "MemoryItem",
    "MemoryType",
    "MemoryConfig",
    "MemoryStore",
    "MongoMemoryStore",
    # Memory - Types
    "ShortTermMemory",
    "WorkingMemory",
    "TaskState",
    "LongTermMemory",
    "EpisodicMemory",
    "Episode",
    "SemanticMemory",
    # Memory - Redis
    "RedisShortTermMemory",
    "RedisChatStore",
    "RedisChatStoreConfig",
    "ChatMessage",
    "get_redis_chat_store",
    # Memory - Manager
    "MemoryManager",
    # Core - Agent Base
    "BaseAgent",
    "AgentConfig",
    "AgentCapability",
    "AgentMetadata",
    # Core - Agent State
    "AgentState",
    "Message",
    "MessageRole",
    "ToolCall",
    "ThinkingStep",
    # Core - Agent Loop
    "AgentLoop",
    # Core - Protocols
    "AgentProtocol",
    "OrchestratorProtocol",
    "LLMProtocol",
    "MCPClientProtocol",
    "DatabaseProtocol",
    "EmbeddingProtocol",
    # Core - Parallel Tools
    "ToolCallRequest",
    "ToolResult",
    "ExecutionStrategy",
    "ParallelToolExecutor",
    "DependencyGraph",
    "SmartToolExecutor",
    # Core - Context Management
    "ContextConfig",
    "ContextManager",
    "TokenCounter",
    "SlidingWindow",
    "ConversationSummarizer",
    "ContextSummaryManager",
    "HistoryTruncator",
    # Prompts - Base
    "BasePromptFactory",
    "PromptConfig",
    "BuiltPrompt",
    # Prompts - ReAct
    "REACT_FORMAT_PROMPT",
    "REACT_FORMAT_PROMPT_VI",
    "build_scratchpad",
    "build_full_react_prompt",
    "format_tool_descriptions",
    # Prompts - Factories
    "TTNTPromptFactory",
    "VHNTPromptFactory",
    "BlockPromptFactory",
    "HTLTPromptFactory",
    "SDPromptFactory",
    # Prompts - Registry
    "FACTORY_REGISTRY",
    "get_factory",
    "create_factory",
]

__version__ = "0.5.0"
