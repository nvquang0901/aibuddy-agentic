"""LangGraph state machine definition for SD agent."""

from typing import Literal

from langgraph.graph import StateGraph, END

from agent_sd.agent.state import SDLoopState
from agent_sd.agent.nodes import (
    reason_node,
    execute_node,
    observe_node,
    respond_node,
    qa_bank_node,
)
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_sd.graph")


def should_skip_to_respond(state: SDLoopState) -> Literal["reason", "respond"]:
    """Determine if QA bank result is good enough to skip KB search.

    If QA bank has high-scoring match, go directly to respond.
    Otherwise, continue with reason node for KB search.

    Args:
        state: Current agent state

    Returns:
        Next node name
    """
    # Check if QA bank found a good match
    qa_bank_used = state.get("qa_bank_used", False)

    if qa_bank_used:
        # Priority 1: QA Bank result from orchestrator (uses qa_bank_answer)
        qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
        if qa_bank_from_orchestrator:
            qa_bank_answer = state.get("qa_bank_answer", "")
            if qa_bank_answer:
                logger.info("[QA BANK ROUTING] Using QA bank answer from orchestrator, skipping KB search")
                return "respond"

        # Priority 2: QA Bank result from agent's own search (uses qa_bank_results)
        qa_results = state.get("qa_bank_results", [])
        if qa_results:
            best_result = qa_results[0]
            # Get answer from QA bank result
            answer = best_result.get("metadata", {}).get("answer", "")
            if not answer:
                answer = best_result.get("content", "")

            if answer:
                logger.info("[QA BANK ROUTING] Using QA bank answer from agent search, skipping KB search")
                return "respond"

    # No good QA bank result, continue with reason/KB search
    logger.info("[QA BANK ROUTING] No QA bank match, continuing to reason")
    return "reason"


def should_continue(state: SDLoopState) -> Literal["execute", "respond"]:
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


def create_sd_graph() -> StateGraph:
    """Create the SD agent graph.

    Graph flow (like HTLT - KB-only mode, no loop):
    1. qa_bank: Search QA bank first for quick answers
    2. If QA bank match found -> respond directly
    3. If no match -> reason -> execute -> observe -> respond

    Returns:
        StateGraph (not compiled)
    """
    # Create graph
    graph = StateGraph(SDLoopState)

    # Add nodes
    graph.add_node("qa_bank", qa_bank_node)
    graph.add_node("reason", reason_node)
    graph.add_node("execute", execute_node)
    graph.add_node("observe", observe_node)
    graph.add_node("respond", respond_node)

    # Set entry point to QA bank (search QA first)
    graph.set_entry_point("qa_bank")

    # Add conditional edge from qa_bank
    # If QA bank has good match -> respond
    # Otherwise -> reason (KB search)
    graph.add_conditional_edges(
        "qa_bank",
        should_skip_to_respond,
        {
            "reason": "reason",
            "respond": "respond",
        }
    )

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

    # KB-only mode: observe goes directly to respond (no loop back, like HTLT)
    graph.add_edge("observe", "respond")

    # Add edge from respond to END
    graph.add_edge("respond", END)

    return graph


def compile_sd_graph():
    """Create and compile the SD agent graph.

    Returns:
        Compiled graph ready for execution
    """
    graph = create_sd_graph()
    return graph.compile()


# Pre-compiled graph instance
_compiled_graph = None


def get_sd_graph():
    """Get compiled SD agent graph (singleton).

    Returns:
        Compiled graph
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_sd_graph()
    return _compiled_graph
