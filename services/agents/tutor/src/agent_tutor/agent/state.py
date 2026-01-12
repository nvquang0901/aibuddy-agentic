"""Agent state definitions."""

from typing import Optional, List, Any, TypedDict, TYPE_CHECKING
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from agent_tutor.agent.context import AgentContext


class AgentAction(BaseModel):
    """Action to be executed."""
    tool_name: str
    tool_input: dict = Field(default_factory=dict)
    raw_output: str = ""


class AgentObservation(BaseModel):
    """Observation from tool execution."""
    tool_name: str
    result: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0


class AgentLoopState(TypedDict, total=False):
    """State for agent loop (LangGraph compatible)."""
    # Agent context (dependency injection)
    context: Any  # AgentContext - using Any to avoid TypedDict issues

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

    # Output
    final_answer: Optional[str]
    is_complete: bool

    # Metadata
    error: Optional[str]
    total_tokens: int


def create_initial_state(
    session_id: str,
    conversation_id: str,
    query: str,
    context: Optional[Any] = None,  # AgentContext
    max_iterations: int = 10,
    tool_descriptions: str = "",
    available_tools: Optional[List[dict]] = None,
) -> AgentLoopState:
    """Create initial agent state.

    Args:
        session_id: Session identifier
        conversation_id: Conversation identifier
        query: Normalized query
        context: AgentContext with dependencies (llm_core, mcp_client, etc.)
        max_iterations: Maximum iterations
        tool_descriptions: Formatted tool descriptions
        available_tools: List of tool definitions

    Returns:
        Initial AgentLoopState
    """
    return AgentLoopState(
        context=context,
        session_id=session_id,
        conversation_id=conversation_id,
        normalized_query=query,
        original_query=query,
        current_iteration=0,
        max_iterations=max_iterations,
        thoughts=[],
        actions=[],
        observations=[],
        available_tools=available_tools or [],
        tool_descriptions=tool_descriptions,
        final_answer=None,
        is_complete=False,
        error=None,
        total_tokens=0,
    )
