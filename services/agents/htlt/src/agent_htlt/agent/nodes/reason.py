"""Reason node for HTLT agent (KB-only mode) with Memory and KG integration."""

import re
import time
from typing import Any, Dict, Optional

from agent_htlt.agent.state import HTLTLoopState
from agent_htlt.agent.context import AgentContext

# Use standardized prompt factory from agent-commons
from agent_commons.prompts import HTLTPromptFactory
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.nodes.reason")

# Initialize prompt factory (singleton-like usage)
_prompt_factory: Optional[HTLTPromptFactory] = None


def get_prompt_factory() -> HTLTPromptFactory:
    """Get or create the HTLT prompt factory."""
    global _prompt_factory
    if _prompt_factory is None:
        _prompt_factory = HTLTPromptFactory()
    return _prompt_factory


async def reason_node(state: HTLTLoopState) -> Dict[str, Any]:
    """Reason node: Analyze KB context and prepare response (KB-only mode).

    In KB-only mode, this node doesn't do full ReAct reasoning.
    Instead, it analyzes the KB context and decides if we have enough info.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with thought and decision
    """
    start_time = time.time()

    logger.debug("=" * 40)
    logger.debug("[REASON NODE] Starting...")

    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    if context is None or context.llm_core is None:
        logger.debug("[REASON NODE] ERROR: LLM core not configured in context")
        return {
            "error": "LLM not configured",
            "is_complete": True,
        }

    try:
        # Get state info (handle None values)
        query = state.get("normalized_query") or ""
        kb_context = state.get("kb_context") or ""
        kb_results = state.get("kb_results") or []
        grade = state.get("grade") or 12

        logger.debug("[REASON NODE] Input state:")
        logger.debug(f"  - query: {query}")
        logger.debug(f"  - kb_context: {len(kb_context)} chars")
        logger.debug(f"  - kb_results: {len(kb_results)} items")
        logger.debug(f"  - grade: {grade}")
        logger.debug(f"  - current_iteration: {state.get('current_iteration', 0)}")
        if kb_context:
            logger.debug(f"  - kb_context preview: {kb_context[:300]}...")

        # ============================================
        # Politics/Sensitive Content Detection (like aibuddy-ai)
        # ============================================
        factory = get_prompt_factory()
        is_politics = factory.is_politics_content(query)
        if is_politics:
            logger.debug("[REASON NODE] Detected politics/sensitive content in query")

        # Get current iteration to check if KB search has been attempted
        current_iteration = state.get("current_iteration", 0)
        observations = state.get("observations", [])

        # Check for KB content in observations (from tool calls)
        # This is important because kb_search tool results go to observations
        has_kb_content_in_observations = False
        for obs in observations:
            obs_result = obs.get("result", "")
            if obs_result and isinstance(obs_result, str) and len(obs_result) > 100:
                has_kb_content_in_observations = True
                break

        # Check for missing KB content on politics topics → return refusal
        # IMPORTANT: Only refuse AFTER KB search has been attempted AND no content found
        # - iteration > 0 means at least one action was taken
        # - kb_results populated means preprocessing found results
        # - kb_context has content means we have context
        # - observations has content means tool calls found something
        kb_search_attempted = current_iteration > 0 or len(kb_results) > 0
        has_any_kb_content = bool(kb_context.strip()) or has_kb_content_in_observations or len(kb_results) > 0

        if is_politics and kb_search_attempted and not has_any_kb_content:
            logger.debug("[REASON NODE] Politics query with no KB content after search - returning refusal")
            reason_time_ms = (time.time() - start_time) * 1000
            return {
                "final_answer": factory.POLITICS_REFUSAL_MESSAGE,
                "is_complete": True,
                "thoughts": ["Không tìm thấy nội dung trong KB cho câu hỏi nhạy cảm"],
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
            }

        # ============================================
        # Phase 1-2: Get memory context
        # ============================================
        memory_context = ""
        if context.has_memory:
            try:
                memory_context = await context.format_context_for_llm(query)
                if memory_context:
                    logger.debug(f"Memory: Added {len(memory_context)} chars to context")
            except Exception as mem_error:
                logger.warning(f"Failed to get memory context: {mem_error}")

        # ============================================
        # Phase 4: Get knowledge graph context
        # ============================================
        kg_context = ""
        if context.has_knowledge_graph:
            try:
                kg_context = context.get_kg_context(query)
                if kg_context:
                    logger.debug(f"KG: Added {len(kg_context)} chars to context")
            except Exception as kg_error:
                logger.warning(f"Failed to get KG context: {kg_error}")

        # Detect content type (history/geography)
        content_type = _detect_content_type(query)

        # Detect time period if history
        time_period = None
        if content_type in ["history", "both"]:
            time_period = _detect_time_period(query)

        # Simple thought with enriched context
        thought = f"Analyzing query about {content_type}"
        if time_period:
            thought += f" (period: {time_period})"
        if memory_context:
            thought += " [memory context available]"
        if kg_context:
            thought += " [knowledge graph context available]"

        thoughts = list(state.get("thoughts", []))
        thoughts.append(thought)

        # KB-only mode: if we have KB context, go straight to respond
        # Otherwise, might need one KB search
        reason_time_ms = (time.time() - start_time) * 1000

        if kb_context or kb_results:
            # We have context, can respond
            logger.debug("[REASON NODE] Decision: HAS KB CONTEXT -> go to respond")
            logger.debug(f"  - content_type: {content_type}")
            logger.debug(f"  - time_period: {time_period}")
            logger.debug(f"  - reason_time_ms: {reason_time_ms:.2f}")
            return {
                "thoughts": thoughts,
                "content_type": content_type,
                "time_period": time_period,
                "is_complete": False,  # Will go to respond via graph
                "current_iteration": state.get("current_iteration", 0) + 1,
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
            }
        else:
            # Need KB search - create action
            # Note: Don't increment current_iteration here - it will be done after observe
            # This prevents max_iterations check from skipping execute/observe
            logger.debug("[REASON NODE] Decision: NO KB CONTEXT -> need kb_search")
            logger.debug(f"  - creating kb_search action for: {query[:50]}...")
            actions = list(state.get("actions", []))
            actions.append({
                "tool_name": "kb_search",
                "tool_input": {"query": query},
                "raw_output": "",
            })
            return {
                "thoughts": thoughts,
                "actions": actions,
                "content_type": content_type,
                "time_period": time_period,
                # Don't increment iteration yet - let execute/observe run first
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
            }

    except Exception as e:
        logger.debug(f"[REASON NODE] ERROR: {e}")
        reason_time_ms = (time.time() - start_time) * 1000
        return {
            "error": str(e),
            "is_complete": True,
            "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
        }


def _detect_content_type(query: str) -> str:
    """Detect if query is about history, geography, or both.

    Args:
        query: User query

    Returns:
        "history", "geography", or "both"
    """
    query_lower = query.lower()

    history_keywords = [
        "lịch sử", "history", "sự kiện", "chiến tranh", "cách mạng",
        "thời kỳ", "thế kỷ", "năm", "triều đại", "vua", "chúa",
        "thời", "kháng chiến", "độc lập", "thống nhất"
    ]

    geography_keywords = [
        "địa lý", "geography", "bản đồ", "vùng", "miền", "tỉnh",
        "thành phố", "sông", "núi", "biển", "đảo", "khí hậu",
        "địa hình", "tài nguyên", "dân số"
    ]

    has_history = any(kw in query_lower for kw in history_keywords)
    has_geography = any(kw in query_lower for kw in geography_keywords)

    if has_history and has_geography:
        return "both"
    elif has_history:
        return "history"
    elif has_geography:
        return "geography"
    else:
        return "history"  # Default to history


def _detect_time_period(query: str) -> str:
    """Detect time period mentioned in query.

    Args:
        query: User query

    Returns:
        Time period string or "general"
    """
    query_lower = query.lower()

    # Check for specific years
    year_match = re.search(r'\b(1\d{3}|20\d{2})\b', query)
    if year_match:
        return year_match.group(1)

    # Check for year ranges
    range_match = re.search(r'\b(1\d{3}|20\d{2})\s*-\s*(1\d{3}|20\d{2})\b', query)
    if range_match:
        return f"{range_match.group(1)}-{range_match.group(2)}"

    # Check for named periods
    period_keywords = {
        "cổ đại": "ancient",
        "trung đại": "medieval",
        "cận đại": "early_modern",
        "hiện đại": "modern",
        "đương đại": "contemporary",
        "thời pháp thuộc": "french_colonial",
        "kháng chiến": "resistance",
        "chiến tranh": "wartime",
    }

    for keyword, period in period_keywords.items():
        if keyword in query_lower:
            return period

    return "general"
