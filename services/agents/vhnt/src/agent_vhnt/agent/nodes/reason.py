"""Reason node for VHNT agent ReAct loop with Direct Answer mode."""

import re
import time
from typing import Any, Dict, List, Optional

from agent_vhnt.agent.state import VHNTLoopState
from agent_vhnt.agent.context import AgentContext

# Use standardized prompt factory from agent-commons
from agent_commons.prompts import (
    VHNTPromptFactory,
    PromptConfig,
    build_scratchpad,
    REACT_FORMAT_PROMPT,
)
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_vhnt.nodes.reason")

# Initialize prompt factory (singleton-like usage)
_prompt_factory: Optional[VHNTPromptFactory] = None


def get_prompt_factory() -> VHNTPromptFactory:
    """Get or create the VHNT prompt factory."""
    global _prompt_factory
    if _prompt_factory is None:
        _prompt_factory = VHNTPromptFactory()
    return _prompt_factory

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20


def parse_react_output(response: str) -> Dict[str, Any]:
    """Parse ReAct format output from LLM.

    Expected format:
    Thought: <reasoning>
    Action: <tool_name>
    Action Input: <input>

    OR

    Thought: <reasoning>
    Final Answer: <answer>

    Args:
        response: Raw LLM response

    Returns:
        Dict with thought, action, action_input, or final_answer
    """
    result = {
        "thought": "",
        "action": None,
        "action_input": None,
        "final_answer": None,
    }

    # Extract thought
    thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)", response, re.DOTALL)
    if thought_match:
        result["thought"] = thought_match.group(1).strip()

    # Check for final answer
    final_match = re.search(r"Final Answer:\s*(.+?)$", response, re.DOTALL)
    if final_match:
        result["final_answer"] = final_match.group(1).strip()
        return result

    # Extract action
    action_match = re.search(r"Action:\s*(\w+)", response)
    if action_match:
        result["action"] = action_match.group(1).strip()

    # Extract action input
    input_match = re.search(r"Action Input:\s*(.+?)(?=Thought:|Action:|$)", response, re.DOTALL)
    if input_match:
        result["action_input"] = input_match.group(1).strip()

    return result


async def reason_node(state: VHNTLoopState) -> Dict[str, Any]:
    """Reason node: Think about the query and decide next action.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with thought, action, or final_answer
    """
    start_time = time.time()

    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    if context is None or context.llm_core is None:
        logger.error("LLM core not configured in context")
        return {
            "error": "LLM not configured",
            "is_complete": True,
        }

    llm_core = context.llm_core

    try:
        # Build prompt
        query = state.get("normalized_query", "")
        kb_context = state.get("kb_context", "")
        grade = state.get("grade", 12)
        hints_given = state.get("hints_given", 0)
        max_hints = state.get("max_hints", 3)
        tool_descriptions = state.get("tool_descriptions", "")

        # Get prompt factory
        factory = get_prompt_factory()

        # ============================================
        # Politics/Sensitive Content Detection (like aibuddy-ai)
        # ============================================
        is_politics = factory.is_politics_content(query)
        if is_politics:
            logger.info("Detected politics/sensitive content in query")

        # Get current iteration to check if KB search has been attempted
        current_iteration = state.get("current_iteration", 0)
        kb_results = state.get("kb_results", [])
        observations = state.get("observations", [])

        # Check for KB content in observations (from ReAct tool calls)
        # This is important because kb_search tool results go to observations, not kb_context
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
        # - observations has content means ReAct found something
        kb_search_attempted = current_iteration > 0 or len(kb_results) > 0
        has_any_kb_content = bool(kb_context.strip()) or has_kb_content_in_observations or len(kb_results) > 0

        if is_politics and kb_search_attempted and not has_any_kb_content:
            logger.warning("Politics query with no KB content after search - returning refusal")
            reason_time_ms = (time.time() - start_time) * 1000
            return {
                "final_answer": factory.POLITICS_REFUSAL_MESSAGE,
                "is_complete": True,
                "thoughts": ["Không tìm thấy nội dung trong KB cho câu hỏi nhạy cảm"],
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
            }

        # ============================================
        # Phase 1-2: Get memory context (cached facts, conversation)
        # ============================================
        memory_context = ""
        conversation_history: List[Dict[str, str]] = []
        if context.has_memory:
            try:
                memory_context = await context.format_context_for_llm(query)
                if memory_context:
                    logger.debug(f"Memory: Added {len(memory_context)} chars to context")
                # Get conversation history
                if hasattr(context, 'get_conversation_history'):
                    conversation_history = await context.get_conversation_history(MAX_HISTORY_MESSAGES)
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

        # Combine contexts
        additional_context = ""
        if memory_context:
            additional_context += f"\n\n## Memory Context\n{memory_context}"
        if kg_context:
            additional_context += f"\n\n## Related Knowledge\n{kg_context}"

        from llm_core import Message

        # ============================================
        # Direct Answer Mode (like aibuddy-ai)
        # Skip ReAct when we have enough KB context on first iteration
        # ============================================
        current_iteration = state.get("current_iteration", 0)
        if kb_context and len(kb_context) > 200 and current_iteration == 0:
            logger.info("Direct Answer Mode: Sufficient KB context, skipping ReAct")

            # Build system prompt using factory
            config = PromptConfig(
                grade=grade,
                subject="vhnt",
                hints_given=hints_given,
                max_hints=max_hints,
                include_react=False,  # Direct answer mode
            )
            prompt_result = factory.build_system_prompt(
                config,
                kb_context,
                extra_context={"query": query} if is_politics else None,
            )
            system_prompt = prompt_result.content

            # Add additional context
            if additional_context:
                system_prompt += additional_context

            # Add instruction to answer directly
            system_prompt += """

## Hướng dẫn:
Dựa vào thông tin tham khảo ở trên, hãy trả lời câu hỏi của học sinh một cách trực tiếp và đầy đủ.
Trả lời bằng tiếng Việt, phù hợp với trình độ của học sinh."""

            # Build messages array (like aibuddy-ai)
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

            # Call LLM
            llm_start = time.time()
            chat_response = await llm_core.chat(
                messages=messages,
                max_tokens=1024,
            )
            llm_time_ms = (time.time() - llm_start) * 1000
            response = chat_response.content

            reason_time_ms = (time.time() - start_time) * 1000
            return {
                "final_answer": response,
                "is_complete": True,
                "thoughts": ["Direct Answer Mode: Trả lời trực tiếp từ KB context"],
                "total_tokens": state.get("total_tokens", 0) + len(response.split()),
                "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
                "latency_llm_ms": state.get("latency_llm_ms", 0.0) + llm_time_ms,
            }

        # ============================================
        # ReAct Mode (when not enough KB context)
        # ============================================
        # Build scratchpad from previous thoughts/actions/observations
        scratchpad = build_scratchpad(
            thoughts=state.get("thoughts", []),
            actions=state.get("actions", []),
            observations=state.get("observations", []),
        )

        # Build system prompt using factory
        config = PromptConfig(
            grade=grade,
            subject="vhnt",
            hints_given=hints_given,
            max_hints=max_hints,
            include_react=True,  # ReAct mode
        )
        prompt_result = factory.build_system_prompt(
            config,
            kb_context or "Không có ngữ cảnh từ KB.",
            extra_context={"query": query} if is_politics else None,
        )
        system_prompt = prompt_result.content

        # Add additional context and ReAct format
        if additional_context:
            system_prompt += additional_context
        system_prompt += f"\n\n{REACT_FORMAT_PROMPT}"

        # Add tool descriptions
        default_tools = "- kb_search: Search knowledge base\n- respond: Provide final answer"
        tools_text = tool_descriptions or default_tools
        system_prompt += f"\n\nAvailable Tools:\n{tools_text}"

        # Build messages array (like aibuddy-ai)
        messages: List[Message] = []
        messages.append(Message(role="system", content=system_prompt))

        # Add conversation history
        for hist_msg in conversation_history[-MAX_HISTORY_MESSAGES:]:
            role = hist_msg.get("role", "user")
            content = hist_msg.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append(Message(role=role, content=content))

        # Add current query with scratchpad
        user_content = f"{scratchpad}\n\nQuestion: {query}\n\nThought:"
        messages.append(Message(role="user", content=user_content))

        # Call LLM
        llm_start = time.time()
        chat_response = await llm_core.chat(
            messages=messages,
            max_tokens=1024,
        )
        llm_time_ms = (time.time() - llm_start) * 1000
        response = chat_response.content

        # Parse response
        parsed = parse_react_output(f"Thought:{response}")

        # Update state
        updates: Dict[str, Any] = {}

        # Add thought
        if parsed["thought"]:
            thoughts = list(state.get("thoughts", []))
            thoughts.append(parsed["thought"])
            updates["thoughts"] = thoughts

        # Check for final answer
        if parsed["final_answer"]:
            updates["final_answer"] = parsed["final_answer"]
            updates["is_complete"] = True
        elif parsed["action"]:
            # Add action
            actions = list(state.get("actions", []))
            actions.append({
                "tool_name": parsed["action"],
                "tool_input": {"query": parsed["action_input"]} if parsed["action_input"] else {},
                "raw_output": response,
            })
            updates["actions"] = actions

        # Track tokens
        updates["total_tokens"] = state.get("total_tokens", 0) + len(response.split())

        # Track iteration
        updates["current_iteration"] = current_iteration + 1

        # Track latency
        reason_time_ms = (time.time() - start_time) * 1000
        updates["latency_reason_ms"] = state.get("latency_reason_ms", 0.0) + reason_time_ms
        updates["latency_llm_ms"] = state.get("latency_llm_ms", 0.0) + llm_time_ms

        return updates

    except Exception as e:
        logger.error(f"Reason node error: {e}")
        reason_time_ms = (time.time() - start_time) * 1000
        return {
            "error": str(e),
            "is_complete": True,
            "latency_reason_ms": state.get("latency_reason_ms", 0.0) + reason_time_ms,
        }
