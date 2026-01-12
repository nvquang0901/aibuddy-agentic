"""SD Agent state definitions.

Uses shared models from agent-commons.
"""

from typing import Optional, List, Any, TypedDict, Dict, TYPE_CHECKING

# Import shared models from agent-commons
from agent_commons.react import AgentAction, AgentObservation

if TYPE_CHECKING:
    from agent_sd.agent.context import AgentContext

# Re-export for backwards compatibility
__all__ = ["AgentAction", "AgentObservation", "SDLoopState", "create_initial_state"]


class SDLoopState(TypedDict, total=False):
    """State for SD agent loop (LangGraph compatible).

    Extends base AgentLoopState with SD-specific fields.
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

    # SD-specific fields
    subject: str  # "sd"
    topic_category: str  # safety, social, emotional
    scenario_type: str  # question, scenario, roleplay
    age_group: str  # 6-8, 9-11, 12-14, 15-17
    sensitivity_level: str  # low, medium, high
    grade: int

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

    # QA Bank results
    qa_bank_results: List[dict]
    qa_bank_score: float
    qa_bank_used: bool
    qa_bank_reference: Optional[str]
    qa_bank_from_orchestrator: bool  # Whether QA bank result came from orchestrator
    qa_bank_answer: str  # Answer from QA bank (for orchestrator results)
    qa_bank_metadata: Dict[str, Any]  # Additional QA bank metadata

    # Per-step latency tracking (ms)
    latency_reason_ms: float
    latency_execute_ms: float
    latency_observe_ms: float
    latency_respond_ms: float
    latency_kb_search_ms: float
    latency_llm_ms: float
    latency_qa_bank_ms: float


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
    # SD-specific
    grade: int = 12,
    age_group: Optional[str] = None,
    topic_category: str = "",
    scenario_type: str = "question",
    sensitivity_level: str = "medium",
    hints_given: int = 0,
    max_hints: int = 3,
    metadata: Optional[Dict[str, Any]] = None,
) -> SDLoopState:
    """Create initial SD agent state.

    Args:
        session_id: Session identifier
        query: Normalized query
        context: AgentContext with dependencies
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
        age_group: Age group (6-8, 9-11, 12-14, 15-17)
        topic_category: Topic category (safety, social, emotional)
        scenario_type: Scenario type (question, scenario, roleplay)
        sensitivity_level: Sensitivity level (low, medium, high)
        hints_given: Number of hints already given
        max_hints: Maximum hints allowed
        metadata: Additional metadata

    Returns:
        Initial SDLoopState
    """
    # Determine age group from grade if not provided
    if age_group is None:
        if grade <= 5:
            age_group = "6-8"
        elif grade <= 8:
            age_group = "9-11"
        elif grade <= 11:
            age_group = "12-14"
        else:
            age_group = "15-17"

    return SDLoopState(
        # Context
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

        # SD-specific
        subject="sd",
        topic_category=topic_category,
        scenario_type=scenario_type,
        age_group=age_group,
        sensitivity_level=sensitivity_level,
        grade=grade,

        # Hints
        hints_given=hints_given,
        max_hints=max_hints,
        metadata=metadata or {},

        # Output
        final_answer=None,
        is_complete=False,
        error=None,
        total_tokens=0,

        # QA Bank (initialized to empty)
        qa_bank_results=[],
        qa_bank_score=0.0,
        qa_bank_used=False,
        qa_bank_reference=None,

        # Per-step latency (initialized to 0)
        latency_reason_ms=0.0,
        latency_execute_ms=0.0,
        latency_observe_ms=0.0,
        latency_respond_ms=0.0,
        latency_kb_search_ms=0.0,
        latency_llm_ms=0.0,
        latency_qa_bank_ms=0.0,
    )
