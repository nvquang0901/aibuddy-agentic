"""Respond node - Generate final response.

Supports streaming for true end-to-end token streaming.
"""

from typing import Dict, Any, Optional, AsyncGenerator, List

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.state import AgentLoopState
from agent_tutor.agent.context import AgentContext
from agent_tutor.agent.fallback import FallbackHandler

logger = AgentLogger("agent_tutor.nodes.respond")

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20

# Tutor-specific fallback message
TUTOR_FALLBACK_MESSAGE = (
    "Xin lỗi, tôi không thể tìm được câu trả lời cho câu hỏi của bạn. "
    "Bạn có thể diễn đạt lại hoặc hỏi câu hỏi cụ thể hơn không?"
)

# System prompt for response generation
TUTOR_SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập thân thiện dành cho học sinh.

## Hướng dẫn:
- Trả lời câu hỏi một cách tự nhiên, thân thiện và dễ hiểu
- Sử dụng ngôn ngữ phù hợp với học sinh
- Giải thích rõ ràng, đầy đủ
- Trả lời bằng tiếng Việt

## Ngữ cảnh từ các công cụ:
{tool_context}

## Câu hỏi của học sinh: {query}"""

# Default fallback handler for when context is not available
_default_fallback_handler = FallbackHandler()


async def respond_node(state: AgentLoopState) -> Dict[str, Any]:
    """Generate final response.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with final answer
    """
    # Get fallback handler from context or use default
    context: Optional[AgentContext] = state.get("context")
    fallback_handler = (context.fallback_handler if context and context.fallback_handler
                        else _default_fallback_handler)

    # If we already have a final answer, return it
    if state.get("final_answer"):
        logger.info("Returning final answer")
        return {
            "is_complete": True,
        }

    # Check if we need fallback
    if fallback_handler.should_fallback(state):
        # Try to create response from partial progress
        response = fallback_handler.create_partial_response(state)
        logger.info("Generated fallback response")
        return {
            "final_answer": response,
            "is_complete": True,
        }

    # Check for error
    if state.get("error"):
        response = fallback_handler.get_fallback_response(
            state, reason="llm_error"
        )
        return {
            "final_answer": response,
            "is_complete": True,
        }

    # Shouldn't reach here normally
    logger.warning("Respond node called without final answer or fallback condition")
    return {
        "final_answer": TUTOR_FALLBACK_MESSAGE,
        "is_complete": True,
    }


def _extract_tool_context(state: AgentLoopState) -> str:
    """Extract context from tool observations.

    Args:
        state: Current agent state

    Returns:
        Formatted tool context string
    """
    observations = state.get("observations", [])
    if not observations:
        return "Không có ngữ cảnh từ công cụ."

    parts = []
    for obs in observations:
        tool_name = obs.get("tool_name", "unknown")
        result = obs.get("result")
        error = obs.get("error")

        if error:
            continue

        if result:
            if isinstance(result, str) and len(result) > 50:
                parts.append(f"[{tool_name}]: {result[:1000]}")
            elif isinstance(result, dict):
                content = result.get("content", result.get("text", str(result)))
                if content:
                    parts.append(f"[{tool_name}]: {content[:1000]}")
            elif isinstance(result, list):
                for item in result[:3]:
                    if isinstance(item, dict):
                        content = item.get("content", item.get("text", ""))
                        if content:
                            parts.append(f"[{tool_name}]: {content[:500]}")
                    elif isinstance(item, str) and item:
                        parts.append(f"[{tool_name}]: {item[:500]}")

    return "\n\n".join(parts) if parts else "Không có ngữ cảnh từ công cụ."


async def _generate_response_stream(
    state: AgentLoopState,
    context: Optional[AgentContext],
) -> AsyncGenerator[str, None]:
    """Stream response tokens from LLM.

    Args:
        state: Current agent state
        context: Agent context with LLM

    Yields:
        Response tokens as strings
    """
    query = state.get("normalized_query") or state.get("original_query", "")
    tool_context = _extract_tool_context(state)

    llm_core = context.llm_core if context else None

    if not llm_core:
        yield TUTOR_FALLBACK_MESSAGE
        return

    try:
        from llm_core import Message

        system_prompt = TUTOR_SYSTEM_PROMPT.format(
            tool_context=tool_context,
            query=query,
        )

        messages: List[Message] = []
        messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=query))

        logger.debug(f"[RESPOND NODE STREAM] Streaming LLM response...")

        async for token in llm_core.stream_chat(messages=messages, max_tokens=1024):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE STREAM] LLM streaming failed: {e}")
        yield TUTOR_FALLBACK_MESSAGE


async def respond_node_stream(state: AgentLoopState) -> AsyncGenerator[str, None]:
    """Streaming respond node: Stream final response tokens.

    Unlike respond_node which returns full response, this yields tokens
    as they're generated from LLM for true end-to-end streaming.

    Args:
        state: Current agent state

    Yields:
        Response tokens as strings
    """
    context: Optional[AgentContext] = state.get("context")
    fallback_handler = (context.fallback_handler if context and context.fallback_handler
                        else _default_fallback_handler)

    logger.info("[RESPOND NODE STREAM] Starting streaming response")

    # Priority 0: If we already have a final answer from ReAct loop, use it
    existing_answer = state.get("final_answer", "")
    if existing_answer and len(existing_answer) > 50:
        logger.info(f"[RESPOND NODE STREAM] Using existing final_answer: {len(existing_answer)} chars")
        yield existing_answer
        return

    # Check if we need fallback
    if fallback_handler.should_fallback(state):
        response = fallback_handler.create_partial_response(state)
        if response:
            yield response
            return

    # Check for error
    if state.get("error"):
        response = fallback_handler.get_fallback_response(
            state, reason="llm_error"
        )
        yield response
        return

    # Generate response from tool context with streaming
    async for token in _generate_response_stream(state, context):
        yield token
