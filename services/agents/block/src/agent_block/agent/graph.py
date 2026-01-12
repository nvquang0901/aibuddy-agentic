"""LangGraph state machine definition for Block agent."""

from typing import Literal

from langgraph.graph import StateGraph, END

from agent_block.agent.state import BlockLoopState
from agent_block.agent.nodes import (
    reason_node,
    execute_node,
    observe_node,
    respond_node,
)
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_block.graph")


def should_continue(state: BlockLoopState) -> Literal["execute", "respond"]:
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
    observations = state.get("observations", [])

    # If we have more actions than observations, execute the pending action
    if len(actions) > len(observations):
        return "execute"

    # Check if error occurred
    if state.get("error"):
        return "respond"

    # Default to respond (shouldn't normally reach here)
    return "respond"


def create_block_graph() -> StateGraph:
    """Create the Block agent graph.

    Returns:
        StateGraph (not compiled)
    """
    # Create graph
    graph = StateGraph(BlockLoopState)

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


def compile_block_graph():
    """Create and compile the Block agent graph.

    Returns:
        Compiled graph ready for execution
    """
    graph = create_block_graph()
    return graph.compile()


# Pre-compiled graph instance
_compiled_graph = None


def get_block_graph():
    """Get compiled Block agent graph (singleton).

    Returns:
        Compiled graph
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_block_graph()
    return _compiled_graph
