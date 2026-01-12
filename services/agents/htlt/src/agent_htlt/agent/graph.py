"""LangGraph state machine definition for HTLT agent (KB-only mode)."""

from typing import Literal

from langgraph.graph import StateGraph, END

from agent_htlt.agent.state import HTLTLoopState
from agent_htlt.agent.nodes import (
    reason_node,
    execute_node,
    observe_node,
    respond_node,
    qa_bank_node,
)
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.graph")


def should_skip_to_respond(state: HTLTLoopState) -> Literal["reason", "respond"]:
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
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    qa_bank_answer = state.get("qa_bank_answer", "")

    # Debug logging
    print(f"[QA BANK ROUTING DEBUG] qa_bank_used={qa_bank_used}, from_orchestrator={qa_bank_from_orchestrator}, answer_len={len(qa_bank_answer) if qa_bank_answer else 0}")

    if qa_bank_used:
        # Priority 1: QA Bank result from orchestrator (uses qa_bank_answer)
        if qa_bank_from_orchestrator:
            if qa_bank_answer:
                logger.info("[QA BANK ROUTING] Using QA bank answer from orchestrator, skipping KB search")
                print("[QA BANK ROUTING] Using QA bank answer from orchestrator, skipping KB search")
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
                print("[QA BANK ROUTING] Using QA bank answer from agent search, skipping KB search")
                return "respond"

    # No good QA bank result, continue with reason/KB search
    logger.info("[QA BANK ROUTING] No QA bank match, continuing to reason")
    print(f"[QA BANK ROUTING] No QA bank match, continuing to reason")
    return "reason"


def should_continue(state: HTLTLoopState) -> Literal["execute", "respond"]:
    """Determine next step based on state.

    KB-only mode: simplified routing, usually goes straight to respond.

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

    # Check max iterations (should be 1 for KB-only)
    current = state.get("current_iteration", 0)
    max_iter = state.get("max_iterations", 1)
    if current >= max_iter:
        logger.debug("Max iterations reached (KB-only mode), routing to respond")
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

    # Default to respond (KB-only mode)
    return "respond"


def create_htlt_graph() -> StateGraph:
    """Create the HTLT agent graph (KB-only mode).

    Graph flow:
    1. qa_bank: Search QA bank first for quick answers
    2. If QA bank match found -> respond directly
    3. If no match -> reason -> execute -> observe -> respond

    Returns:
        StateGraph (not compiled)
    """
    # Create graph
    graph = StateGraph(HTLTLoopState)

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

    # KB-only mode: observe goes directly to respond (no loop back)
    graph.add_edge("observe", "respond")

    # Add edge from respond to END
    graph.add_edge("respond", END)

    return graph


def compile_htlt_graph():
    """Create and compile the HTLT agent graph.

    Returns:
        Compiled graph ready for execution
    """
    graph = create_htlt_graph()
    return graph.compile()


# Pre-compiled graph instance
_compiled_graph = None


def get_htlt_graph():
    """Get compiled HTLT agent graph (singleton).

    Returns:
        Compiled graph
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_htlt_graph()
    return _compiled_graph
