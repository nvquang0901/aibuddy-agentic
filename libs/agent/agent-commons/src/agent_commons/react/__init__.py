"""ReAct Pattern Utilities.

Provides ReAct (Reasoning + Acting) pattern support:
- Models: AgentAction, AgentObservation
- Result: BaseAgentResult
- Parser: parse_react_output, build_scratchpad
- State: BaseLoopState (composite) + decomposed state groups
- Nodes: base_execute_node, base_observe_node, base_respond_node
- Helpers: should_use_direct_answer, detect_politics_topic, etc.
"""

from agent_commons.react.models import AgentAction, AgentObservation
from agent_commons.react.result import BaseAgentResult
from agent_commons.react.parser import parse_react_output, build_scratchpad
from agent_commons.react.state import (
    # Decomposed state groups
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
    # Composite state
    BaseLoopState,
    # Factory functions
    create_base_state,
    merge_state_updates,
)
from agent_commons.react.nodes import (
    base_execute_node,
    base_observe_node,
    base_respond_node,
    should_use_direct_answer,
    detect_politics_topic,
    build_conversation_context,
    extract_kb_context,
)

__all__ = [
    # Models
    "AgentAction",
    "AgentObservation",
    # Result
    "BaseAgentResult",
    # Parser
    "parse_react_output",
    "build_scratchpad",
    # State - Decomposed Groups
    "SessionState",
    "QueryState",
    "IntentState",
    "KBState",
    "ReActLoopState",
    "ToolState",
    "HintState",
    "OutputState",
    "MetricsState",
    "ContextState",
    # State - Composite
    "BaseLoopState",
    "create_base_state",
    "merge_state_updates",
    # Nodes
    "base_execute_node",
    "base_observe_node",
    "base_respond_node",
    # Helpers
    "should_use_direct_answer",
    "detect_politics_topic",
    "build_conversation_context",
    "extract_kb_context",
]
