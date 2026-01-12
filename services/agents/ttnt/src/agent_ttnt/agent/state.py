"""TTNT Agent state definitions.

Uses shared models from agent-commons.
"""

from typing import Optional, List, Any, TypedDict, Dict, TYPE_CHECKING

# Import shared models from agent-commons
from agent_commons.react import AgentAction, AgentObservation

if TYPE_CHECKING:
    from agent_ttnt.agent.context import AgentContext

# Re-export for backwards compatibility
__all__ = ["AgentAction", "AgentObservation", "TTNTLoopState", "create_initial_state"]


class TTNTLoopState(TypedDict, total=False):
    """State for TTNT agent loop (LangGraph compatible).

    Extends base AgentLoopState with TTNT-specific fields.
    """
    # Agent context (dependency injection)
    context: Any  # AgentContext - using Any to avoid TypedDict issues with dataclass

    # Session info
    session_id: str
    conversation_id: str

    # Input
    normalized_query: str
    original_query: str

    # Iteration tracking
    current_iteration: int
    max_iterations: int

    # ReAct components
    thoughts: List[str]
    actions: List[dict]  # List of AgentAction dicts
    observations: List[dict]  # List of AgentObservation dicts

    # Tool info
    available_tools: List[dict]
    tool_descriptions: str

    # Preprocessing results
    intent: str
    intent_confidence: float
    kb_results: List[dict]
    kb_context: str
    kb_search_remaining: int

    # TTNT-specific fields
    subject: str  # "ttnt"
    subject_area: str  # math, informatics, physics
    code_language_detected: Optional[str]  # python, sql, javascript
    has_math_content: bool
    grade: int

    # QA Bank fields
    qa_bank_results: List[dict]  # Results from QA bank search
    qa_bank_score: float  # Best match score
    qa_bank_used: bool  # Whether QA bank result was used for response
    qa_bank_reference: Optional[str]  # Generated reference citation
    qa_bank_from_orchestrator: bool  # Whether QA bank result came from orchestrator
    qa_bank_answer: str  # Answer from QA bank (for orchestrator results)
    qa_bank_metadata: Dict[str, Any]  # Additional QA bank metadata

    # Hint tracking
    hints_given: int
    max_hints: int
    metadata: Dict[str, Any]  # Contains is_hint_request

    # Output
    final_answer: Optional[str]
    is_complete: bool

    # Metadata
    error: Optional[str]
    total_tokens: int

    # Per-step latency tracking (ms)
    latency_reason_ms: float
    latency_execute_ms: float
    latency_observe_ms: float
    latency_respond_ms: float
    latency_kb_search_ms: float
    latency_llm_ms: float


def create_initial_state(
    session_id: str,
    query: str,
    context: Optional[Any] = None,  # AgentContext
    conversation_id: Optional[str] = None,
    max_iterations: int = 10,
    tool_descriptions: str = "",
    available_tools: Optional[List[dict]] = None,
    # Preprocessing results
    intent: str = "question_answering",
    intent_confidence: float = 0.0,
    kb_results: Optional[List[dict]] = None,
    kb_context: str = "",
    kb_search_remaining: int = 2,
    # TTNT-specific
    grade: int = 12,
    hints_given: int = 0,
    max_hints: int = 3,
    metadata: Optional[Dict[str, Any]] = None,
) -> TTNTLoopState:
    """Create initial TTNT agent state.

    Args:
        session_id: Session identifier
        query: Normalized query
        context: AgentContext with dependencies (llm_core, mcp_client, etc.)
        conversation_id: Conversation identifier
        max_iterations: Maximum iterations
        tool_descriptions: Formatted tool descriptions
        available_tools: List of tool definitions
        intent: Detected intent
        intent_confidence: Intent confidence score
        kb_results: Prefetched KB results
        kb_context: Formatted KB context
        kb_search_remaining: Remaining KB searches allowed
        grade: Student grade level
        hints_given: Number of hints already given
        max_hints: Maximum hints allowed
        metadata: Additional metadata

    Returns:
        Initial TTNTLoopState
    """
    return TTNTLoopState(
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

        # ReAct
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

        # TTNT-specific
        subject="ttnt",
        subject_area="",
        code_language_detected=None,
        has_math_content=False,
        grade=grade,

        # QA Bank
        qa_bank_results=[],
        qa_bank_score=0.0,
        qa_bank_used=False,
        qa_bank_reference=None,

        # Hints
        hints_given=hints_given,
        max_hints=max_hints,
        metadata=metadata or {},

        # Output
        final_answer=None,
        is_complete=False,
        error=None,
        total_tokens=0,

        # Per-step latency (initialized to 0)
        latency_reason_ms=0.0,
        latency_execute_ms=0.0,
        latency_observe_ms=0.0,
        latency_respond_ms=0.0,
        latency_kb_search_ms=0.0,
        latency_llm_ms=0.0,
    )
