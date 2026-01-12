"""LangGraph state machine definition."""

from typing import Literal

from langgraph.graph import StateGraph, END

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.state import AgentLoopState
from agent_tutor.agent.nodes import reason_node, execute_node, observe_node, respond_node

logger = AgentLogger("agent_tutor.graph")


def should_continue(state: AgentLoopState) -> Literal["execute", "respond"]:
    """Determine next step based on state.

    Args:
        state: Current agent state

    Returns:
        Next node name
    """
    # Check if complete
    if state.get("is_complete"):
        return "respond"

    # Check if has final answer
    if state.get("final_answer"):
        return "respond"

    # Check max iterations
    current = state.get("current_iteration", 0)
    max_iter = state.get("max_iterations", 10)
    if current >= max_iter:
        logger.warning("Max iterations reached, routing to respond")
        return "respond"

    # Check if has action to execute
    actions = state.get("actions", [])
    thoughts = state.get("thoughts", [])

    # If we have more actions than observations, execute the pending action
    observations = state.get("observations", [])
    if len(actions) > len(observations):
        return "execute"

    # Check if error occurred
    if state.get("error"):
        return "respond"

    # Default to respond (shouldn't normally reach here)
    return "respond"


def create_agent_graph() -> StateGraph:
    """Create the agent graph.

    Returns:
        Compiled StateGraph
    """
    # Create graph
    graph = StateGraph(AgentLoopState)

    # Add nodes
    graph.add_node("reason", reason_node)
    graph.add_node("execute", execute_node)
    graph.add_node("observe", observe_node)
    graph.add_node("respond", respond_node)

    # Set entry point
    graph.set_entry_point("reason")

    # Add conditional edge from reason
    graph.add_conditional_edges(
        "reason",
        should_continue,
        {
            "execute": "execute",
            "respond": "respond",
        }
    )

    # Add edge from execute to observe
    graph.add_edge("execute", "observe")

    # Add edge from observe back to reason (loop)
    graph.add_edge("observe", "reason")

    # Add edge from respond to END
    graph.add_edge("respond", END)

    return graph


def compile_agent_graph():
    """Create and compile the agent graph.

    Returns:
        Compiled graph ready for execution
    """
    graph = create_agent_graph()
    return graph.compile()


# Pre-compiled graph instance
_compiled_graph = None


def get_agent_graph():
    """Get compiled agent graph (singleton).

    Returns:
        Compiled graph
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_agent_graph()
    return _compiled_graph
