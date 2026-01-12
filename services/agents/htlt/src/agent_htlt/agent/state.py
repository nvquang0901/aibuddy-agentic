"""HTLT Agent state definitions.

Uses shared models from agent-commons.
"""

from typing import Optional, List, Any, TypedDict, Dict

# Import shared models from agent-commons
from agent_commons.react import AgentAction, AgentObservation

# Re-export for backwards compatibility
__all__ = ["AgentAction", "AgentObservation", "HTLTLoopState", "create_initial_state"]


class HTLTLoopState(TypedDict, total=False):
    """State for HTLT agent loop (LangGraph compatible).

    HTLT-specific state for KB-only mode.
    Simplified compared to full ReAct loop.
    """
    # Agent context (dependency injection)
    context: Any  # AgentContext - using Any to avoid TypedDict issues with dataclass

    # Session info
    session_id: str
    conversation_id: str

    # Input
    normalized_query: str
    original_query: str

    # Iteration tracking (minimal for KB-only)
    current_iteration: int
    max_iterations: int

    # KB-only mode components (no full ReAct loop)
    thoughts: List[str]  # Minimal thoughts
    actions: List[dict]  # Usually just kb_search
    observations: List[dict]  # KB results

    # Tool info
    available_tools: List[dict]
    tool_descriptions: str

    # Preprocessing results
    intent: str
    intent_confidence: float
    kb_results: List[dict]
    kb_context: str
    kb_search_remaining: int

    # HTLT-specific fields
    subject: str  # "htlt"
    kb_only_mode: bool  # Always True for HTLT
    content_type: Optional[str]  # "history", "geography", "both"
    time_period: Optional[str]  # e.g., "1945-1975", "modern", "ancient"
    has_timeline_content: bool  # Whether response contains timeline
    grade: int

    # QA Bank fields
    qa_bank_results: List[dict]  # Results from QA bank search
    qa_bank_score: float  # Best match score
    qa_bank_used: bool  # Whether QA bank result was used for response
    qa_bank_reference: Optional[str]  # Generated reference citation
    qa_bank_from_orchestrator: bool  # Whether QA bank result came from orchestrator
    qa_bank_answer: str  # Answer from QA bank (for orchestrator results)
    qa_bank_metadata: Dict[str, Any]  # Additional QA bank metadata

    # Output
    final_answer: Optional[str]
    is_complete: bool

    # Metadata
    error: Optional[str]
    total_tokens: int

    # Per-step latency tracking (ms)
    latency_qa_bank_ms: float
    latency_reason_ms: float
    latency_execute_ms: float
    latency_observe_ms: float
    latency_respond_ms: float
    latency_kb_search_ms: float
    latency_llm_ms: float
    metadata: Dict[str, Any]


def create_initial_state(
    session_id: str,
    query: str,
    context: Optional[Any] = None,  # AgentContext
    conversation_id: Optional[str] = None,
    max_iterations: int = 1,
    tool_descriptions: str = "",
    available_tools: Optional[List[dict]] = None,
    # Preprocessing results
    intent: str = "question_answering",
    intent_confidence: float = 0.0,
    kb_results: Optional[List[dict]] = None,
    kb_context: str = "",
    kb_search_remaining: int = 1,
    # HTLT-specific
    grade: int = 12,
    metadata: Optional[Dict[str, Any]] = None,
) -> HTLTLoopState:
    """Create initial HTLT agent state.

    Args:
        session_id: Session identifier
        query: Normalized query
        context: AgentContext with dependencies (llm_core, mcp_client, etc.)
        conversation_id: Conversation identifier
        max_iterations: Maximum iterations (1 for KB-only)
        tool_descriptions: Formatted tool descriptions
        available_tools: List of tool definitions
        intent: Detected intent
        intent_confidence: Intent confidence score
        kb_results: Prefetched KB results
        kb_context: Formatted KB context
        kb_search_remaining: Remaining KB searches allowed
        grade: Student grade level
        metadata: Additional metadata

    Returns:
        Initial HTLTLoopState
    """
    return HTLTLoopState(
        # Agent context
        context=context,

        # Session
        session_id=session_id,
        conversation_id=conversation_id or session_id,

        # Input
        normalized_query=query,
        original_query=query,

        # Iteration
        current_iteration=0,
        max_iterations=max_iterations,

        # KB-only components
        thoughts=[],
        actions=[],
        observations=[],

        # Tools
        available_tools=available_tools or [],
        tool_descriptions=tool_descriptions,

        # Preprocessing
        intent=intent,
        intent_confidence=intent_confidence,
        kb_results=kb_results or [],
        kb_context=kb_context,
        kb_search_remaining=kb_search_remaining,

        # HTLT-specific
        subject="htlt",
        kb_only_mode=True,
        content_type=None,
        time_period=None,
        has_timeline_content=False,
        grade=grade,

        # QA Bank
        qa_bank_results=[],
        qa_bank_score=0.0,
        qa_bank_used=False,
        qa_bank_reference=None,

        # Output
        final_answer=None,
        is_complete=False,
        error=None,
        total_tokens=0,

        # Per-step latency (initialized to 0)
        latency_qa_bank_ms=0.0,
        latency_reason_ms=0.0,
        latency_execute_ms=0.0,
        latency_observe_ms=0.0,
        latency_respond_ms=0.0,
        latency_kb_search_ms=0.0,
        latency_llm_ms=0.0,
        metadata=metadata or {},
    )
