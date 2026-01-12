"""QA Bank node for HTLT agent.

Uses shared QA bank logic from agent-commons library.
"""

from typing import Any, Dict, Optional

from agent_htlt.agent.state import HTLTLoopState
from agent_htlt.agent.context import AgentContext
from agent_htlt.config import get_config

# Import shared QA bank functions from agent-commons
from agent_commons import search_qa_bank
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.nodes.qa_bank")


async def qa_bank_node(state: HTLTLoopState) -> Dict[str, Any]:
    """QA Bank node: Search QA bank for matching Q&A pairs.

    This node runs before KB search to find pre-answered questions.
    If a match is found with score >= threshold, it can be used directly.

    Priority:
    1. Use QA Bank result from orchestrator (if provided)
    2. Skip search if orchestrator already searched same collection
    3. Search own collection

    Uses shared logic from agent-base library.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with QA bank results
    """
    logger.debug("=" * 40)
    logger.info("[QA BANK NODE] Starting...")

    # Get config
    config = get_config()
    metadata = state.get("metadata", {})

    logger.info(f"[QA BANK NODE] metadata keys: {list(metadata.keys())}")

    # Priority 1: Check if orchestrator passed QA Bank result
    qa_bank_result = metadata.get("qa_bank_result")
    logger.info(f"[QA BANK NODE] qa_bank_result from orchestrator: {qa_bank_result is not None}")
    if qa_bank_result:
        answer = qa_bank_result.get("answer", "")
        reference = qa_bank_result.get("reference")
        logger.info(f"[QA BANK NODE] Using QA Bank result from orchestrator - answer_len={len(answer)}, has_ref={reference is not None}")
        return {
            "qa_bank_used": True,
            "qa_bank_from_orchestrator": True,
            "qa_bank_answer": qa_bank_result.get("answer", ""),
            "qa_bank_reference": qa_bank_result.get("reference"),
            "qa_bank_score": qa_bank_result.get("score", 0.0),
            "qa_bank_metadata": qa_bank_result.get("metadata", {}),
        }

    # Check if QA bank is enabled
    if not config.qa_bank_enabled:
        logger.debug("[QA BANK NODE] QA bank disabled, skipping")
        return {}

    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    if context is None or context.mcp_client is None:
        logger.debug("[QA BANK NODE] MCP client not configured, skipping")
        return {}

    # Priority 2: Skip if orchestrator already searched same collection
    orchestrator_searched = metadata.get("orchestrator_qa_bank_searched", False)
    orchestrator_collection = metadata.get("orchestrator_qa_bank_collection", "")

    if orchestrator_searched and orchestrator_collection == config.qa_bank_collection:
        logger.debug(
            f"[QA BANK NODE] Skipping - orchestrator already searched collection: {orchestrator_collection}"
        )
        return {}

    query = state.get("normalized_query") or ""
    if not query:
        logger.debug("[QA BANK NODE] No query, skipping")
        return {}

    # Use shared search_qa_bank function
    result = await search_qa_bank(
        query=query,
        collection=config.qa_bank_collection,
        mcp_client=context.mcp_client,
        top_k=config.qa_bank_top_k,
        threshold=config.qa_bank_threshold,
    )

    logger.debug(f"[QA BANK NODE] Complete in {result.get('latency_qa_bank_ms', 0):.2f}ms")
    logger.debug(f"  - qa_bank_used: {result.get('qa_bank_used', False)}")
    logger.debug(f"  - best_score: {result.get('qa_bank_score', 0):.3f}")

    return dict(result)
