"""
Common state definitions for AI Buddy subject agents.

Provides base TypedDict classes for agent loop state management.
State is decomposed into logical groups for better maintainability:

- SessionState: Required session/query fields
- IntentState: Intent detection results
- KBState: Knowledge base search results
- ReActLoopState: ReAct loop iteration tracking
- ToolState: Available tools information
- HintState: Hint tracking for guided learning
- OutputState: Final output and completion status
- MetricsState: Performance metrics
- BaseLoopState: Composite of all states
"""

from typing import Any, Dict, List, Optional, TypedDict, TYPE_CHECKING

if TYPE_CHECKING:
    from agent_commons.core.protocols import (
        LLMCoreProtocol,
        MCPClientProtocol,
        MemoryManagerProtocol,
        PreprocessorProtocol,
        KnowledgeGraphProtocol,
    )


# =============================================================================
# Decomposed State Groups
# =============================================================================


class SessionState(TypedDict):
    """Required session fields.

    These fields are mandatory for every agent invocation.
    """

    session_id: str
    query: str


class QueryState(TypedDict, total=False):
    """Query processing state."""

    normalized_query: str
    grade: int
    user_id: str


class IntentState(TypedDict, total=False):
    """Intent detection state."""

    intent: str
    intent_confidence: float


class KBState(TypedDict, total=False):
    """Knowledge base state."""

    kb_id: int
    kb_results: List[Dict[str, Any]]
    kb_context: str


class ReActLoopState(TypedDict, total=False):
    """ReAct loop iteration state."""

    current_iteration: int
    max_iterations: int
    thoughts: List[str]
    actions: List[Dict[str, Any]]
    observations: List[Dict[str, Any]]


class ToolState(TypedDict, total=False):
    """Tool availability state."""

    available_tools: List[Dict[str, Any]]
    tool_descriptions: str


class HintState(TypedDict, total=False):
    """Hint tracking state for guided learning."""

    hints_given: int
    max_hints: int


class OutputState(TypedDict, total=False):
    """Output and completion state."""

    final_answer: Optional[str]
    is_complete: bool
    error: Optional[str]


class MetricsState(TypedDict, total=False):
    """Performance metrics state."""

    total_tokens: int
    latency_reason_ms: float
    latency_observe_ms: float
    latency_execute_ms: float
    latency_llm_ms: float


class ContextState(TypedDict, total=False):
    """Agent context state.

    Holds injected dependencies (LLM, MCP, memory, etc).
    """

    context: Any  # AgentContext with llm_core, mcp_client, etc.
    metadata: Dict[str, Any]


# =============================================================================
# Composite State
# =============================================================================


class BaseLoopState(
    SessionState,
    QueryState,
    IntentState,
    KBState,
    ReActLoopState,
    ToolState,
    HintState,
    OutputState,
    MetricsState,
    ContextState,
    total=False,
):
    """Base state for ReAct agent loops.

    Composite of all state groups. All subject agents should extend this
    with subject-specific fields.

    State Groups:
        - SessionState: session_id, query (required)
        - QueryState: normalized_query, grade, user_id
        - IntentState: intent, intent_confidence
        - KBState: kb_id, kb_results, kb_context
        - ReActLoopState: iterations, thoughts, actions, observations
        - ToolState: available_tools, tool_descriptions
        - HintState: hints_given, max_hints
        - OutputState: final_answer, is_complete, error
        - MetricsState: tokens, latencies
        - ContextState: context, metadata

    Example:
        class SDLoopState(BaseLoopState):
            age_group: str
            topic_category: str
            sensitivity_level: str
    """

    pass


def create_base_state(
    query: str,
    session_id: str = "",
    grade: int = 12,
    kb_id: int = 10,
    max_iterations: int = 10,
    max_hints: int = 3,
    **kwargs,
) -> BaseLoopState:
    """Create initial base state for agent loop.

    Args:
        query: User query
        session_id: Session identifier
        grade: Student grade level
        kb_id: Knowledge base ID
        max_iterations: Maximum ReAct iterations
        max_hints: Maximum hints allowed
        **kwargs: Additional state fields

    Returns:
        Initialized BaseLoopState
    """
    return BaseLoopState(
        # Context
        context=kwargs.get("context"),
        # Session
        session_id=session_id,
        user_id=kwargs.get("user_id", ""),
        # Query
        query=query,
        normalized_query=query,
        grade=grade,
        # Intent
        intent="question_answering",
        intent_confidence=0.0,
        # KB
        kb_id=kb_id,
        kb_results=[],
        kb_context="",
        # ReAct
        current_iteration=0,
        max_iterations=max_iterations,
        thoughts=[],
        actions=[],
        observations=[],
        # Tools
        available_tools=[],
        tool_descriptions="",
        # Hints
        hints_given=kwargs.get("hints_given", 0),
        max_hints=max_hints,
        # Output
        final_answer=None,
        is_complete=False,
        error=None,
        # Metrics
        total_tokens=0,
        latency_reason_ms=0.0,
        latency_observe_ms=0.0,
        latency_execute_ms=0.0,
        latency_llm_ms=0.0,
        # Metadata
        metadata=kwargs.get("metadata", {}),
    )


def merge_state_updates(
    state: BaseLoopState,
    updates: Dict[str, Any],
) -> BaseLoopState:
    """Merge updates into existing state.

    Args:
        state: Current state
        updates: Fields to update

    Returns:
        Updated state
    """
    result = dict(state)
    result.update(updates)
    return BaseLoopState(**result)
