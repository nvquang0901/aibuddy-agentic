"""Respond node for SD agent ReAct loop.

Uses shared base_respond_node from agent-commons with SD-specific sensitivity filtering.
Supports LLM processing of QA Bank answers (like aibuddy-ai).
Includes streaming support for true end-to-end token streaming.
"""

from typing import Any, AsyncGenerator, Dict, List, Callable, Optional

# Import shared respond node from agent-commons
from agent_commons.react.nodes import base_respond_node
from agent_commons.http.middleware import AgentLogger

from agent_sd.agent.state import SDLoopState
from agent_sd.agent.context import AgentContext

logger = AgentLogger("agent_sd.nodes.respond")

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20

# SD-specific fallback message (KB-only behavior)
SD_FALLBACK_MESSAGE = (
    "Xin lỗi, tôi chỉ có thể trả lời các câu hỏi dựa trên cơ sở tri thức về Sống đẹp theo gương Bác Hồ. "
    "Tôi không tìm thấy thông tin liên quan cho câu hỏi của bạn. "
    "Bạn có thể hỏi về các chủ đề khác trong phạm vi này không?"
)

# QA Bank LLM prompt template (like aibuddy-ai)
QA_BANK_PROMPT_TEMPLATE = """Dựa trên thông tin sau đây, hãy trả lời câu hỏi của học sinh một cách tự nhiên, thân thiện và dễ hiểu.

Thông tin tham khảo:
{qa_bank_answer}

Câu hỏi của học sinh: {query}

Hãy trả lời bằng tiếng Việt, giữ nguyên các thông tin quan trọng từ nguồn tham khảo nhưng diễn đạt lại cho tự nhiên hơn."""

# Store state reference for sensitivity filter closure
_current_state: Dict[str, Any] = {}

# System prompt template for KB-based response
SD_KB_SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập thân thiện cho học sinh về chủ đề Sống đẹp theo gương Bác Hồ.

## Ngữ cảnh từ cơ sở tri thức:
{kb_context}

## NGUYÊN TẮC TRẢ LỜI:
1. Nếu ngữ cảnh ở trên chứa thông tin liên quan đến câu hỏi, HÃY TRẢ LỜI dựa trên thông tin đó
2. Sử dụng thông tin từ ngữ cảnh để trả lời, diễn đạt tự nhiên và dễ hiểu
3. CHỈ từ chối khi ngữ cảnh hoàn toàn KHÔNG liên quan đến chủ đề câu hỏi
4. Trả lời hoàn toàn bằng tiếng Việt, phù hợp với học sinh"""

# System prompt for topic-related questions without KB context
SD_NO_KB_SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập thân thiện cho học sinh về chủ đề Sống đẹp theo gương Bác Hồ.

## NGUYÊN TẮC TRẢ LỜI:
1. Câu hỏi này liên quan đến Bác Hồ (Hồ Chí Minh) - hãy trả lời dựa trên kiến thức của bạn
2. Trả lời ngắn gọn, chính xác, phù hợp với học sinh
3. Nếu câu hỏi KHÔNG liên quan đến Bác Hồ hoặc chủ đề "Sống đẹp theo gương Bác Hồ", từ chối lịch sự
4. Trả lời hoàn toàn bằng tiếng Việt

## Lưu ý:
- Tên đầy đủ của Bác Hồ là Hồ Chí Minh (sinh ngày 19/5/1890, mất ngày 2/9/1969)
- Tên khai sinh: Nguyễn Sinh Cung, sau đổi thành Nguyễn Tất Thành
- Các bí danh khác: Nguyễn Ái Quốc, Lý Thụy, Vương...
- Bác Hồ là vị lãnh tụ vĩ đại của dân tộc Việt Nam"""


def _is_bac_ho_related(query: str) -> bool:
    """Check if query is related to Bác Hồ topic.

    Args:
        query: User query

    Returns:
        True if related to Bác Hồ
    """
    query_lower = query.lower()
    bac_ho_keywords = [
        "bác hồ", "bac ho", "hồ chí minh", "ho chi minh",
        "chủ tịch hồ", "chu tich ho", "nguyễn ái quốc", "nguyen ai quoc",
        "nguyễn sinh cung", "nguyen sinh cung", "nguyễn tất thành", "nguyen tat thanh",
        "sống đẹp", "song dep", "gương bác", "guong bac",
        "tư tưởng hồ chí minh", "tu tuong ho chi minh",
        "đạo đức bác hồ", "dao duc bac ho",
    ]
    return any(kw in query_lower for kw in bac_ho_keywords)


async def _generate_kb_response(
    query: str,
    kb_context: str,
    context: AgentContext,
    conversation_history: List[Dict[str, str]],
) -> Optional[str]:
    """Generate response from KB context using LLM with conversation history.

    Like HTLT respond.py, this builds messages with:
    - System prompt with KB context
    - Conversation history
    - Current query

    Args:
        query: User query
        kb_context: Knowledge base context
        context: Agent context with LLM
        conversation_history: Previous conversation messages

    Returns:
        Generated response or None if failed
    """
    if not context or not context.llm_core:
        logger.warning("[RESPOND NODE] No LLM available for KB response")
        return None

    try:
        from llm_core import Message

        # Build system prompt with KB context
        system_prompt = SD_KB_SYSTEM_PROMPT.format(
            kb_context=kb_context or "Không có ngữ cảnh từ KB."
        )

        # Build messages array (like HTLT/VHNT)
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

        logger.debug(f"[RESPOND NODE] Calling LLM with {len(messages)} messages")

        # Call LLM
        response = await context.llm_core.chat(
            messages=messages,
            max_tokens=1024,
        )

        if response and response.content:
            logger.debug(f"[RESPOND NODE] LLM response: {len(response.content)} chars")
            return response.content

        return None

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM call failed: {e}")
        return None


async def _generate_kb_response_stream(
    query: str,
    kb_context: str,
    context: AgentContext,
    conversation_history: List[Dict[str, str]],
) -> AsyncGenerator[str, None]:
    """Stream KB response tokens from LLM.

    Like _generate_kb_response but yields tokens as they're generated.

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
        system_prompt = SD_KB_SYSTEM_PROMPT.format(
            kb_context=kb_context or "Không có ngữ cảnh từ KB."
        )

        # Build messages array (like HTLT/VHNT)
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


async def _generate_no_kb_response(
    query: str,
    context: AgentContext,
    conversation_history: List[Dict[str, str]],
) -> Optional[str]:
    """Generate response for topic-related questions without KB context.

    Used when KB search returns no results but query is related to Bác Hồ.

    Args:
        query: User query
        context: Agent context with LLM
        conversation_history: Previous conversation messages

    Returns:
        Generated response or None if failed
    """
    if not context or not context.llm_core:
        logger.warning("[RESPOND NODE] No LLM available for no-KB response")
        return None

    try:
        from llm_core import Message

        # Use the no-KB prompt
        system_prompt = SD_NO_KB_SYSTEM_PROMPT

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

        logger.debug(f"[RESPOND NODE] Calling LLM (no KB) with {len(messages)} messages")

        response = await context.llm_core.chat(
            messages=messages,
            max_tokens=512,  # Shorter for simple factual answers
        )

        if response and response.content:
            logger.debug(f"[RESPOND NODE] LLM no-KB response: {len(response.content)} chars")
            return response.content

        return None

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM no-KB call failed: {e}")
        return None


async def _generate_no_kb_response_stream(
    query: str,
    context: AgentContext,
    conversation_history: List[Dict[str, str]],
) -> AsyncGenerator[str, None]:
    """Stream response for topic-related questions without KB context.

    Args:
        query: User query
        context: Agent context with LLM
        conversation_history: Previous conversation messages

    Yields:
        Response tokens as they're generated
    """
    if not context or not context.llm_core:
        logger.warning("[RESPOND NODE] No LLM available for no-KB streaming")
        return

    try:
        from llm_core import Message

        system_prompt = SD_NO_KB_SYSTEM_PROMPT

        messages: List[Message] = []
        messages.append(Message(role="system", content=system_prompt))

        for hist_msg in conversation_history[-MAX_HISTORY_MESSAGES:]:
            role = hist_msg.get("role", "user")
            content = hist_msg.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append(Message(role=role, content=content))

        messages.append(Message(role="user", content=query))

        logger.debug(f"[RESPOND NODE] Streaming LLM (no KB) with {len(messages)} messages")

        async for token in context.llm_core.stream_chat(messages=messages, max_tokens=512):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM no-KB streaming failed: {e}")
        return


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

    SD-specific logic for handling QA bank answers.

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


def _apply_sensitivity_filter(answer: str, state: Dict[str, Any]) -> str:
    """Apply sensitivity filtering to answer.

    Args:
        answer: Raw answer
        state: Current agent state

    Returns:
        Filtered answer
    """
    sensitivity_level = state.get("sensitivity_level", "medium")
    age_group = state.get("age_group", "12-14")

    # Add age-appropriate disclaimers for sensitive topics
    topic = state.get("topic_category", "")

    if topic == "safety" and sensitivity_level in ["medium", "high"]:
        if "6-8" in age_group or "9-11" in age_group:
            answer += "\n\n*Lưu ý: Nếu bạn gặp tình huống khẩn cấp, hãy nói ngay với người lớn đáng tin cậy.*"

    if topic == "emotional" and sensitivity_level == "high":
        answer += "\n\n*Lưu ý: Nếu bạn cảm thấy quá lo lắng hoặc buồn, hãy chia sẻ với bố mẹ, thầy cô hoặc người lớn đáng tin cậy.*"

    return answer


def _get_sd_formatters(context: Optional[AgentContext], state: Dict[str, Any]) -> List[Callable[[str], str]]:
    """Get SD-specific formatters based on config.

    Args:
        context: Agent context with config
        state: Current agent state for sensitivity filter

    Returns:
        List of formatter functions to apply
    """
    formatters: List[Callable[[str], str]] = []

    # Apply sensitivity filter if enabled
    if context is not None and context.config and context.config.enable_sensitivity_filter:
        # Create closure to capture state for sensitivity filter
        def sensitivity_filter(answer: str) -> str:
            return _apply_sensitivity_filter(answer, state)
        formatters.append(sensitivity_filter)

    return formatters


async def respond_node(state: SDLoopState) -> Dict[str, Any]:
    """Respond node: Generate final response with SD-specific formatting.

    Uses shared base_respond_node from agent-commons with SD formatters.
    Includes SD-specific QA bank and sensitivity filtering.
    Processes QA Bank answers through LLM (like aibuddy-ai).
    Generates KB response with conversation history (like HTLT).

    Args:
        state: Current agent state

    Returns:
        State updates with formatted final_answer
    """
    state_dict = dict(state)
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    context: Optional[AgentContext] = state.get("context")
    query = state.get("normalized_query") or state.get("query", "")
    kb_context = state.get("kb_context", "")

    logger.info(f"[RESPOND NODE] qa_bank_used={qa_bank_used}, qa_bank_from_orchestrator={qa_bank_from_orchestrator}")
    logger.info(f"[RESPOND NODE] state keys: {list(state.keys())}")

    # ============================================
    # Get conversation history from metadata (passed from orchestrator/request)
    # ============================================
    conversation_history: List[Dict[str, str]] = []
    metadata = state.get("metadata", {})
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])
        if conversation_history:
            logger.info(f"[RESPOND NODE] Got {len(conversation_history)} history messages from metadata")

    # Check for QA Bank answer from orchestrator (needs LLM processing)
    if qa_bank_from_orchestrator and not state_dict.get("final_answer"):
        qa_bank_answer = state.get("qa_bank_answer", "")
        qa_bank_reference = state.get("qa_bank_reference")

        logger.info(f"[RESPOND NODE] Processing orchestrator QA Bank: answer_len={len(qa_bank_answer)}, query={query[:30] if query else 'None'}...")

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
                logger.info("[RESPOND NODE] QA Bank answer is relevant, processing through LLM...")

                # Process through LLM (like aibuddy-ai)
                processed_answer = await _process_qa_bank_with_llm(
                    qa_bank_answer=qa_bank_answer,
                    query=query,
                    context=context,
                )

                logger.info(f"[RESPOND NODE] LLM processed answer_len={len(processed_answer) if processed_answer else 0}")

                # Add reference after LLM processing
                if processed_answer and qa_bank_reference:
                    processed_answer = f"{processed_answer}\n\n{qa_bank_reference}"

                state_dict["final_answer"] = processed_answer
                logger.info(f"[RESPOND NODE] Set final_answer from LLM-processed QA Bank: {len(processed_answer)} chars")
            else:
                logger.info("[RESPOND NODE] QA Bank answer not relevant to context, skipping")
                state_dict["qa_bank_used"] = False
                state_dict["qa_bank_from_orchestrator"] = False
    else:
        logger.info(f"[RESPOND NODE] Skipping orchestrator QA Bank processing: from_orchestrator={qa_bank_from_orchestrator}, has_final_answer={bool(state_dict.get('final_answer'))}")

    # Fallback: Check QA bank results from agent's own search
    if not state_dict.get("final_answer"):
        qa_bank_answer = _extract_qa_bank_answer(state_dict)
        if qa_bank_answer:
            state_dict["final_answer"] = qa_bank_answer

    # ============================================
    # Generate KB response with conversation history (like HTLT)
    # ============================================
    # First, try to extract kb_context from observations if not already set
    if not kb_context:
        observations = state.get("observations", [])
        for obs in observations:
            if obs.get("tool_name") == "kb_search" and obs.get("result"):
                result = obs["result"]
                if isinstance(result, list):
                    # Join content from list of results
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
                        logger.info(f"[RESPOND NODE] Extracted kb_context from observations: {len(kb_context)} chars")
                elif isinstance(result, str) and len(result) > 50:
                    kb_context = result
                    logger.info(f"[RESPOND NODE] Using string result as kb_context: {len(kb_context)} chars")
                break

    if not state_dict.get("final_answer") and kb_context:
        logger.info("[RESPOND NODE] No QA Bank answer, generating KB response with LLM...")

        kb_response = await _generate_kb_response(
            query=query,
            kb_context=kb_context,
            context=context,
            conversation_history=conversation_history,
        )

        if kb_response:
            state_dict["final_answer"] = kb_response
            logger.info(f"[RESPOND NODE] Set final_answer from KB response: {len(kb_response)} chars")

    # ============================================
    # Fallback: Use LLM for topic-related questions without KB
    # ============================================
    if not state_dict.get("final_answer") and not kb_context:
        # Check if query is related to Bác Hồ topic
        if _is_bac_ho_related(query):
            logger.info("[RESPOND NODE] No KB content but query is Bác Hồ related, using LLM...")

            no_kb_response = await _generate_no_kb_response(
                query=query,
                context=context,
                conversation_history=conversation_history,
            )

            if no_kb_response:
                state_dict["final_answer"] = no_kb_response
                logger.info(f"[RESPOND NODE] Set final_answer from no-KB LLM: {len(no_kb_response)} chars")

    # Get SD-specific formatters
    formatters = _get_sd_formatters(context, state_dict)

    # Use shared respond node with SD formatters
    result = await base_respond_node(
        state=state_dict,
        formatters=formatters,
        fallback_message=SD_FALLBACK_MESSAGE,
    )

    # Add SD-specific qa_bank_used tracking
    result["qa_bank_used"] = qa_bank_used
    result["qa_bank_from_orchestrator"] = qa_bank_from_orchestrator

    return result


async def respond_node_stream(state: SDLoopState) -> AsyncGenerator[str, None]:
    """Streaming respond node: Stream final response tokens.

    Unlike respond_node which returns full response, this yields tokens
    as they're generated from LLM for true end-to-end streaming.

    Args:
        state: Current agent state

    Yields:
        Response tokens as strings
    """
    state_dict = dict(state)
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    context: Optional[AgentContext] = state.get("context")
    query = state.get("normalized_query") or state.get("query", "")
    kb_context = state.get("kb_context", "")

    logger.info(f"[RESPOND NODE STREAM] Starting streaming response")

    # Priority 0: If respond_node already generated final_answer, use it directly
    # This ensures consistency between streaming and non-streaming responses
    existing_answer = state.get("final_answer", "")
    if existing_answer and len(existing_answer) > 50:
        logger.info(f"[RESPOND NODE STREAM] Using existing final_answer: {len(existing_answer)} chars")
        yield existing_answer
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
                logger.info("[RESPOND NODE STREAM] QA Bank answer not relevant to context, skipping")

    # Case 2: QA bank results from agent's own search
    qa_bank_answer = _extract_qa_bank_answer(state_dict)
    if qa_bank_answer:
        # For pre-existing QA bank answers, yield directly (already processed)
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

    # Case 5: No KB but query is related to Bác Hồ - use LLM
    if _is_bac_ho_related(query):
        logger.info("[RESPOND NODE STREAM] No KB content but query is Bác Hồ related, streaming LLM...")

        async for token in _generate_no_kb_response_stream(
            query=query,
            context=context,
            conversation_history=conversation_history,
        ):
            yield token

        return

    # Fallback: Yield fallback message
    logger.warning("[RESPOND NODE STREAM] No content to stream, using fallback")
    yield SD_FALLBACK_MESSAGE
