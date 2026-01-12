"""Reason node for SD agent (KB-only mode, like HTLT) with Memory and KG integration."""

import time
from typing import Any, Dict, Optional

from agent_sd.agent.state import SDLoopState
from agent_sd.agent.context import AgentContext

# Use standardized prompt factory from agent-commons
from agent_commons.prompts import SDPromptFactory
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_sd.nodes.reason")

# Initialize prompt factory (singleton-like usage)
_prompt_factory: Optional[SDPromptFactory] = None


def get_prompt_factory() -> SDPromptFactory:
    """Get or create the SD prompt factory."""
    global _prompt_factory
    if _prompt_factory is None:
        _prompt_factory = SDPromptFactory()
    return _prompt_factory


async def reason_node(state: SDLoopState) -> Dict[str, Any]:
    """Reason node: Analyze KB context and prepare response (KB-only mode, like HTLT).

    In KB-only mode, this node doesn't do full ReAct reasoning or call LLM.
    Instead, it analyzes the KB context and decides if we have enough info.
    LLM call happens in respond node.
    """
    start_time = time.time()

    logger.debug("=" * 40)
    logger.debug("[REASON NODE] Starting (KB-only mode)...")

    context: Optional[AgentContext] = state.get("context")
    if context is None or context.llm_core is None:
        logger.debug("[REASON NODE] ERROR: LLM core not configured in context")
        return {"error": "LLM not configured", "is_complete": True}

    try:
        query = state.get("normalized_query") or ""
        kb_context = state.get("kb_context") or ""
        kb_results = state.get("kb_results") or []
        age_group = state.get("age_group") or "12-14"

        logger.debug(f"[REASON NODE] query: {query}, kb_context: {len(kb_context)} chars")

        # Politics detection using factory
        factory = get_prompt_factory()
        is_politics = factory.is_politics_content(query)
        current_iteration = state.get("current_iteration", 0)
        observations = state.get("observations", [])

        has_kb_content_in_observations = False
        for obs in observations:
            obs_result = obs.get("result", "")
            if obs_result and isinstance(obs_result, str) and len(obs_result) > 100:
                has_kb_content_in_observations = True
                break

        kb_search_attempted = current_iteration > 0 or len(kb_results) > 0
        has_any_kb_content = bool(kb_context.strip()) or has_kb_content_in_observations or len(kb_results) > 0

        if is_politics and kb_search_attempted and not has_any_kb_content:
            reason_time_ms = (time.time() - start_time) * 1000
            return {
                "final_answer": factory.POLITICS_REFUSAL_MESSAGE,
                "is_complete": True,
                "thoughts": ["Không tìm thấy nội dung trong KB cho câu hỏi nhạy cảm"],
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
            }

        # Get memory context
        memory_context = ""
        if context.has_memory:
            try:
                memory_context = await context.format_context_for_llm(query)
            except Exception as mem_error:
                logger.warning(f"Failed to get memory context: {mem_error}")

        # Get KG context
        kg_context = ""
        if context.has_knowledge_graph:
            try:
                kg_context = context.get_kg_context(query)
            except Exception as kg_error:
                logger.warning(f"Failed to get KG context: {kg_error}")

        topic_category = _detect_topic_category(query)
        thought = f"Analyzing query about {topic_category}"
        if memory_context:
            thought += " [memory context available]"
        if kg_context:
            thought += " [knowledge graph context available]"

        thoughts = list(state.get("thoughts", []))
        thoughts.append(thought)

        reason_time_ms = (time.time() - start_time) * 1000

        if kb_context or kb_results:
            logger.debug("[REASON NODE] Decision: HAS KB CONTEXT -> go to respond")
            return {
                "thoughts": thoughts,
                "topic_category": topic_category,
                "is_complete": False,
                "current_iteration": state.get("current_iteration", 0) + 1,
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
            }
        else:
            logger.debug("[REASON NODE] Decision: NO KB CONTEXT -> need kb_search")
            actions = list(state.get("actions", []))
            actions.append({
                "tool_name": "kb_search",
                "tool_input": {"query": query},
                "raw_output": "",
            })
            return {
                "thoughts": thoughts,
                "actions": actions,
                "topic_category": topic_category,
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


def _detect_topic_category(query: str) -> str:
    """Detect topic category from query."""
    query_lower = query.lower()

    safety_keywords = ["an toan", "nguy hiem", "tai nan", "chay", "duoi nuoc",
                       "bao luc", "xam hai", "lam dung", "bat coc", "emergency"]
    emotional_keywords = ["buon", "lo lang", "so", "gian", "stress", "cang thang",
                          "tu tin", "cam xuc", "tam ly", "depression", "anxiety"]
    social_keywords = ["ban be", "gia dinh", "quan he", "giao tiep", "xa hoi",
                       "bat nat", "bullying", "conflict", "relationship"]

    if any(kw in query_lower for kw in safety_keywords):
        return "safety"
    elif any(kw in query_lower for kw in emotional_keywords):
        return "emotional"
    elif any(kw in query_lower for kw in social_keywords):
        return "social"
    else:
        return "general"
