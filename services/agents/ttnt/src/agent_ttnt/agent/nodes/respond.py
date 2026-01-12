"""Respond node for TTNT agent ReAct loop.

Uses shared base_respond_node from agent-commons with TTNT-specific formatters.
Supports LLM processing of QA Bank answers (like aibuddy-ai).
Includes streaming support for true end-to-end token streaming.
"""

from typing import Any, AsyncGenerator, Dict, List, Callable, Optional

from agent_commons.http.middleware import AgentLogger
# Import shared respond node from agent-commons
from agent_commons.react.nodes import base_respond_node

from agent_ttnt.agent.state import TTNTLoopState
from agent_ttnt.agent.context import AgentContext
from agent_ttnt.formatting.code_blocks import format_code_blocks_smart
from agent_ttnt.formatting.math_notation import format_math_notation

logger = AgentLogger("agent_ttnt.nodes.respond")

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20

# TTNT-specific fallback message
TTNT_FALLBACK_MESSAGE = (
    "Xin lỗi, tôi không thể tìm được câu trả lời cho câu hỏi của bạn. "
    "Bạn có thể diễn đạt lại hoặc hỏi câu hỏi cụ thể hơn không?"
)

# QA Bank LLM prompt template (like aibuddy-ai)
QA_BANK_PROMPT_TEMPLATE = """Dựa trên thông tin sau đây, hãy trả lời câu hỏi của học sinh một cách tự nhiên, thân thiện và dễ hiểu.

Thông tin tham khảo:
{qa_bank_answer}

Câu hỏi của học sinh: {query}

Hãy trả lời bằng tiếng Việt, giữ nguyên các thông tin quan trọng từ nguồn tham khảo nhưng diễn đạt lại cho tự nhiên hơn."""

# System prompt template for KB-based response
TTNT_KB_SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập thân thiện cho học sinh về Trí tuệ nhân tạo (AI/ML).

## Thông tin tham khảo:
{kb_context}

## Hướng dẫn:
- Trả lời câu hỏi dựa trên thông tin tham khảo
- Sử dụng ngôn ngữ phù hợp với học sinh
- Giải thích rõ ràng, dễ hiểu các khái niệm AI/ML
- Format code đúng cách nếu có
- Trả lời bằng tiếng Việt"""


async def _process_qa_bank_with_llm_stream(
    qa_bank_answer: str,
    query: str,
    context: AgentContext,
) -> AsyncGenerator[str, None]:
    """Stream QA Bank answer processing through LLM.

    Args:
        qa_bank_answer: Raw QA Bank answer
        query: Original user query
        context: Agent context with LLM

    Yields:
        LLM-processed tokens
    """
    if not context or not context.llm_core:
        logger.debug("[RESPOND NODE] No LLM available, yielding raw QA Bank answer")
        yield qa_bank_answer
        return

    try:
        from llm_core import Message

        prompt = QA_BANK_PROMPT_TEMPLATE.format(
            qa_bank_answer=qa_bank_answer,
            query=query,
        )

        messages = [Message(role="user", content=prompt)]

        logger.debug("[RESPOND NODE] Streaming QA Bank answer through LLM...")

        async for token in context.llm_core.stream_chat(messages=messages):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM streaming failed: {e}, yielding raw answer")
        yield qa_bank_answer


async def _generate_kb_response_stream(
    query: str,
    kb_context: str,
    context: AgentContext,
    conversation_history: List[Dict[str, str]],
) -> AsyncGenerator[str, None]:
    """Stream KB response tokens from LLM.

    Args:
        query: User query
        kb_context: Knowledge base context
        context: Agent context with LLM
        conversation_history: Previous conversation messages

    Yields:
        Response tokens as they're generated
    """
    if not context or not context.llm_core:
        logger.warning("[RESPOND NODE] No LLM available for KB response streaming")
        return

    try:
        from llm_core import Message

        # Build system prompt with KB context
        system_prompt = TTNT_KB_SYSTEM_PROMPT.format(
            kb_context=kb_context or "Không có ngữ cảnh từ KB."
        )

        # Build messages array
        messages: List[Message] = []
        messages.append(Message(role="system", content=system_prompt))

        # Add conversation history
        for hist_msg in conversation_history[-MAX_HISTORY_MESSAGES:]:
            role = hist_msg.get("role", "user")
            content = hist_msg.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append(Message(role=role, content=content))

        # Add current query
        messages.append(Message(role="user", content=query))

        logger.debug(f"[RESPOND NODE] Streaming LLM with {len(messages)} messages")

        # Stream from LLM
        async for token in context.llm_core.stream_chat(messages=messages, max_tokens=1024):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM streaming failed: {e}")
        return


async def _process_qa_bank_with_llm(
    qa_bank_answer: str,
    query: str,
    context: AgentContext,
) -> str:
    """Process QA Bank answer through LLM for natural response (like aibuddy-ai).

    Args:
        qa_bank_answer: Raw QA Bank answer
        query: Original user query
        context: Agent context with LLM

    Returns:
        LLM-processed answer
    """
    if not context or not context.llm_core:
        logger.debug("[RESPOND NODE] No LLM available, returning raw QA Bank answer")
        return qa_bank_answer

    try:
        prompt = QA_BANK_PROMPT_TEMPLATE.format(
            qa_bank_answer=qa_bank_answer,
            query=query,
        )

        # Build messages list for LLM (generate expects list of dict)
        messages = [
            {"role": "user", "content": prompt}
        ]

        logger.debug("[RESPOND NODE] Processing QA Bank answer through LLM...")
        response = await context.llm_core.generate(messages)

        if response and response.content:
            logger.debug(f"[RESPOND NODE] LLM processed QA Bank answer: {len(response.content)} chars")
            return response.content
        else:
            return qa_bank_answer

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM processing failed: {e}, using raw answer")
        return qa_bank_answer


def _extract_qa_bank_answer(state: Dict[str, Any]) -> Optional[str]:
    """Extract answer from QA bank results if available.

    TTNT-specific logic for handling QA bank answers.

    Args:
        state: Current agent state

    Returns:
        QA bank answer string if available, None otherwise
    """
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_results = state.get("qa_bank_results", [])
    qa_bank_reference = state.get("qa_bank_reference")
    qa_bank_score = state.get("qa_bank_score", 0.0)

    logger.debug(f"[RESPOND NODE] qa_bank_used: {qa_bank_used}, score: {qa_bank_score:.3f}")

    if not qa_bank_used or not qa_bank_results:
        return None

    # Use QA bank answer
    logger.debug("[RESPOND NODE] Using QA bank answer...")
    best_result = qa_bank_results[0]
    metadata = best_result.get("metadata", {})

    # Try to get answer from metadata first, then content
    answer = metadata.get("answer", "")
    if not answer:
        answer = best_result.get("content", "")

    logger.debug(f"[RESPOND NODE] QA bank answer: {len(answer)} chars")

    # Add reference citation if available
    if answer and qa_bank_reference:
        answer = f"{answer}\n\n{qa_bank_reference}"
        logger.debug("[RESPOND NODE] Added reference citation")

    return answer if answer else None


def _get_ttnt_formatters(context: Optional[AgentContext]) -> List[Callable[[str], str]]:
    """Get TTNT-specific formatters based on config.

    Args:
        context: Agent context with config

    Returns:
        List of formatter functions to apply
    """
    formatters: List[Callable[[str], str]] = []
    config = context.config if context else None

    # Apply code formatting if enabled
    if config is None or config.code_formatting_enabled:
        formatters.append(format_code_blocks_smart)

    # Apply math notation formatting if enabled
    if config is None or config.math_notation_enabled:
        formatters.append(format_math_notation)

    return formatters


async def respond_node(state: TTNTLoopState) -> Dict[str, Any]:
    """Respond node: Generate final response with TTNT-specific formatting.

    Uses shared base_respond_node from agent-commons with TTNT formatters.
    Includes TTNT-specific QA bank answer handling.
    Processes QA Bank answers through LLM (like aibuddy-ai).

    Args:
        state: Current agent state

    Returns:
        State updates with formatted final_answer
    """
    state_dict = dict(state)
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    context: Optional[AgentContext] = state.get("context")

    # Get conversation history and metadata for relevance checking
    metadata = state.get("metadata", {})
    conversation_history: List[Dict[str, str]] = []
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])

    # Check for QA Bank answer from orchestrator (needs LLM processing)
    if qa_bank_from_orchestrator and not state_dict.get("final_answer"):
        qa_bank_answer = state.get("qa_bank_answer", "")
        qa_bank_reference = state.get("qa_bank_reference")
        query = state.get("normalized_query") or state.get("query", "")

        if qa_bank_answer:
            # Check relevance before using QA Bank answer
            from agent_commons.qa_bank.relevance import check_qa_bank_relevance

            is_relevant = await check_qa_bank_relevance(
                qa_bank_answer=qa_bank_answer,
                query=query,
                conversation_history=conversation_history,
                llm_core=context.llm_core if context else None,
            )

            if is_relevant:
                logger.debug("[RESPOND NODE] QA Bank answer is relevant, processing through LLM...")

                # Process through LLM (like aibuddy-ai)
                processed_answer = await _process_qa_bank_with_llm(
                    qa_bank_answer=qa_bank_answer,
                    query=query,
                    context=context,
                )

                # Add reference after LLM processing
                if processed_answer and qa_bank_reference:
                    processed_answer = f"{processed_answer}\n\n{qa_bank_reference}"

                state_dict["final_answer"] = processed_answer
                logger.debug("[RESPOND NODE] Set final_answer from LLM-processed QA Bank")
            else:
                # Skip QA Bank, let normal flow handle with full context
                logger.info("[RESPOND NODE] QA Bank answer not relevant to conversation context, skipping")
                state_dict["qa_bank_used"] = False
                state_dict["qa_bank_from_orchestrator"] = False

    # Fallback: Check QA bank results from agent's own search
    if not state_dict.get("final_answer"):
        qa_bank_answer = _extract_qa_bank_answer(state_dict)
        if qa_bank_answer:
            state_dict["final_answer"] = qa_bank_answer

    # Get TTNT-specific formatters
    formatters = _get_ttnt_formatters(context)

    # Use shared respond node with TTNT formatters
    result = await base_respond_node(
        state=state_dict,
        formatters=formatters,
        fallback_message=TTNT_FALLBACK_MESSAGE,
    )

    # Add TTNT-specific tracking
    result["qa_bank_used"] = qa_bank_used
    result["qa_bank_from_orchestrator"] = qa_bank_from_orchestrator

    return result


async def respond_node_stream(state: TTNTLoopState) -> AsyncGenerator[str, None]:
    """Streaming respond node: Stream final response tokens.

    Unlike respond_node which returns full response, this yields tokens
    as they're generated from LLM for true end-to-end streaming.

    Args:
        state: Current agent state

    Yields:
        Response tokens as strings
    """
    state_dict = dict(state)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    context: Optional[AgentContext] = state.get("context")
    query = state.get("normalized_query") or state.get("query", "")
    kb_context = state.get("kb_context", "")

    logger.info("[RESPOND NODE STREAM] Starting streaming response")

    # Priority 0: Check if final_answer was already set by reason_node
    # This handles Direct Answer Mode and ReAct Final Answer
    final_answer = state.get("final_answer", "")
    if final_answer:
        logger.info(f"[RESPOND NODE STREAM] Using final_answer from state: {len(final_answer)} chars")
        # Apply TTNT-specific formatters
        formatters = _get_ttnt_formatters(context)
        formatted_answer = final_answer
        for formatter in formatters:
            try:
                formatted_answer = formatter(formatted_answer)
            except Exception as e:
                logger.warning(f"[RESPOND NODE STREAM] Formatter error: {e}")
        yield formatted_answer
        return

    # Get conversation history from metadata
    conversation_history: List[Dict[str, str]] = []
    metadata = state.get("metadata", {})
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])

    # Case 1: QA Bank answer from orchestrator - check relevance first
    if qa_bank_from_orchestrator:
        qa_bank_answer = state.get("qa_bank_answer", "")
        qa_bank_reference = state.get("qa_bank_reference")

        if qa_bank_answer:
            # Check relevance before using QA Bank answer
            from agent_commons.qa_bank.relevance import check_qa_bank_relevance

            is_relevant = await check_qa_bank_relevance(
                qa_bank_answer=qa_bank_answer,
                query=query,
                conversation_history=conversation_history,
                llm_core=context.llm_core if context else None,
            )

            if is_relevant:
                logger.info("[RESPOND NODE STREAM] QA Bank answer is relevant, streaming through LLM...")

                async for token in _process_qa_bank_with_llm_stream(
                    qa_bank_answer=qa_bank_answer,
                    query=query,
                    context=context,
                ):
                    yield token

                # Stream reference as final token
                if qa_bank_reference:
                    yield f"\n\n{qa_bank_reference}"

                return
            else:
                # Skip QA Bank, fall through to KB response or fallback
                logger.info("[RESPOND NODE STREAM] QA Bank answer not relevant to context, skipping")

    # Case 2: QA bank results from agent's own search
    qa_bank_answer = _extract_qa_bank_answer(state_dict)
    if qa_bank_answer:
        # For pre-existing QA bank answers, yield directly
        yield qa_bank_answer
        return

    # Case 3: Extract kb_context from observations if not set
    if not kb_context:
        observations = state.get("observations", [])
        for obs in observations:
            if obs.get("tool_name") == "kb_search" and obs.get("result"):
                result = obs["result"]
                if isinstance(result, list):
                    parts = []
                    for item in result[:3]:
                        if isinstance(item, dict):
                            content = item.get("content", item.get("text", ""))
                            if content:
                                parts.append(content)
                        elif isinstance(item, str) and item:
                            parts.append(item)
                    if parts:
                        kb_context = "\n\n".join(parts)
                elif isinstance(result, str) and len(result) > 50:
                    kb_context = result
                break

    # Case 4: Generate KB response with streaming
    if kb_context:
        logger.info("[RESPOND NODE STREAM] Streaming KB response...")

        async for token in _generate_kb_response_stream(
            query=query,
            kb_context=kb_context,
            context=context,
            conversation_history=conversation_history,
        ):
            yield token

        return

    # Fallback: Yield fallback message
    logger.warning("[RESPOND NODE STREAM] No content to stream, using fallback")
    yield TTNT_FALLBACK_MESSAGE
