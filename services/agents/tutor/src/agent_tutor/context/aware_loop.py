"""Context-aware agent loop with automatic truncation and summarization.

This module provides a wrapper around AgentLoop that integrates
ContextManager for intelligent context management.
"""

import logging
from typing import AsyncIterator, Callable, List, Optional, Any

from agent_commons.core.base import BaseAgent
from agent_commons.core.state import AgentState, MessageRole, ToolCall
from agent_commons.core.adaptation import AdaptationClient
from agent_commons.core.context import ContextConfig, ContextManager, TokenCounter

logger = logging.getLogger(__name__)


class ContextAwareLoop:
    """Agent loop with integrated context management.

    Extends the standard AgentLoop pattern with:
    - Automatic token counting before LLM calls
    - Smart truncation when context exceeds limits
    - Conversation summarization to preserve context
    - Protected messages (system prompt, latest query)

    Example:
        loop = ContextAwareLoop(
            agent=tutor_agent,
            context_config=ContextConfig(max_context_tokens=20000),
        )

        async for chunk in loop.run("Hello!", session_id="123"):
            print(chunk, end="")
    """

    def __init__(
        self,
        agent: BaseAgent,
        context_config: Optional[ContextConfig] = None,
        on_thinking: Optional[Callable[[str], None]] = None,
        on_tool_call: Optional[Callable[[str, dict], None]] = None,
        on_tool_result: Optional[Callable[[str, str], None]] = None,
        on_truncation: Optional[Callable[[int, int], None]] = None,
        adaptation_client: Optional[AdaptationClient] = None,
    ):
        """Initialize context-aware loop.

        Args:
            agent: The agent to run
            context_config: Context management configuration
            on_thinking: Callback for thinking steps
            on_tool_call: Callback for tool calls (name, args)
            on_tool_result: Callback for tool results (name, result)
            on_truncation: Callback when truncation occurs (removed_count, remaining_tokens)
            adaptation_client: Client for Learning & Adaptation Service
        """
        self.agent = agent
        self.context_config = context_config or ContextConfig()
        self.on_thinking = on_thinking
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.on_truncation = on_truncation
        self.adaptation_client = adaptation_client

        # Initialize context manager with LLM for summarization
        self._context_manager = ContextManager(self.context_config)
        self._token_counter = TokenCounter(self.context_config.model_name)

        # Inject LLM into summarizer if available
        if agent.llm:
            self._context_manager._summary_manager._summarizer.llm_core = agent.llm

    async def run(
        self,
        message: str,
        session_id: str,
        context: Optional[dict] = None,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Run the agent loop with context management.

        Args:
            message: User message
            session_id: Session identifier
            context: Additional context
            history: Conversation history [{"role": "user"|"assistant", "content": "..."}]
            user_id: User identifier for personalization

        Yields:
            Response chunks
        """
        # Store for adaptation
        self._current_user_id = user_id
        self._current_session_id = session_id

        # Clear and rebuild context manager for this request
        self._context_manager.clear()

        # Get system prompt (may be adapted)
        system_prompt = await self._get_adapted_system_prompt()
        self._context_manager.set_system_prompt(system_prompt)

        # Add conversation history
        if history:
            await self._add_history_with_truncation(history)

        # Add current user message (protected)
        self._context_manager.add_user_message(message)

        # Log context stats
        stats = self._context_manager.get_stats()
        logger.info(
            f"Context initialized: {stats['message_count']} messages, "
            f"{stats['total_tokens']}/{stats['max_tokens']} tokens "
            f"({stats['utilization']:.1%} utilization)"
        )

        # Initialize agent state for tracking
        state = AgentState(
            session_id=session_id,
            agent_name=self.agent.name,
            max_iterations=self.agent.config.max_iterations,
            context=context or {},
        )

        # Run the loop
        while state.should_continue():
            state.iteration += 1
            logger.debug(f"Iteration {state.iteration}/{state.max_iterations}")

            try:
                # Get messages from context manager (with truncation applied)
                messages = self._context_manager.get_context_messages()

                # Check and truncate if needed before LLM call
                if self._context_manager.needs_truncation():
                    removed = await self._context_manager.truncate_with_summary()
                    if self.on_truncation:
                        self.on_truncation(removed, self._context_manager.get_context_tokens())
                    logger.info(f"Truncated {removed} messages before LLM call")
                    messages = self._context_manager.get_context_messages()

                # Reason step - get response from LLM
                async for chunk in self._reason(state, messages, stream=True):
                    yield chunk

                # Execute tools if needed
                if state.pending_tool_calls:
                    await self._execute_tools(state)
                else:
                    state.complete()

            except Exception as e:
                logger.error(f"Error in agent loop: {e}", exc_info=True)
                state.fail(str(e))
                yield f"\n\nError: {e}"
                break

        logger.info(f"Agent loop completed: {state.iteration} iterations")

    async def _add_history_with_truncation(self, history: List[dict]) -> None:
        """Add history messages with smart truncation.

        Args:
            history: Conversation history
        """
        # Calculate available tokens for history
        system_tokens = self._context_manager.get_context_tokens()
        max_history_tokens = int(
            self.context_config.max_context_tokens * 0.7  # Reserve 30% for new content
        ) - system_tokens

        if max_history_tokens <= 0:
            logger.warning("No token budget for history")
            return

        # Count tokens for all history messages
        history_tokens = []
        total_tokens = 0
        for msg in history:
            tokens = self._token_counter.count(msg.get("content", ""))
            history_tokens.append((msg, tokens))
            total_tokens += tokens

        # If history fits, add all
        if total_tokens <= max_history_tokens:
            for msg, _ in history_tokens:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    # Don't protect history messages, only current query
                    self._context_manager._window.add_message("user", content, protected=False)
                elif role == "assistant":
                    self._context_manager.add_assistant_message(content)
            return

        # Otherwise, keep recent messages within budget
        kept_messages = []
        current_tokens = 0

        for msg, tokens in reversed(history_tokens):
            if current_tokens + tokens <= max_history_tokens:
                kept_messages.insert(0, msg)
                current_tokens += tokens
            else:
                break

        # Summarize truncated history
        truncated_count = len(history) - len(kept_messages)
        if truncated_count > 0:
            truncated_messages = history[:truncated_count]
            summary = await self._context_manager._summary_manager.update_summary(
                [{"role": m.get("role"), "content": m.get("content")} for m in truncated_messages],
                None,
            )
            self._context_manager._window.set_summary(summary)
            logger.info(f"Summarized {truncated_count} old messages")

        # Add kept messages
        for msg in kept_messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                self._context_manager._window.add_message("user", content, protected=False)
            elif role == "assistant":
                self._context_manager.add_assistant_message(content)

    async def _reason(
        self,
        state: AgentState,
        messages: List[dict],
        stream: bool = False,
    ) -> AsyncIterator[str]:
        """Reason step - get next action from LLM.

        Args:
            state: Current agent state
            messages: Messages to send to LLM
            stream: If True, stream tokens
        """
        # Get available tools
        tools = await self._get_tool_definitions()

        # If tools available, check if LLM wants to use them
        if tools:
            response = await self.agent.llm.generate(
                messages=messages,
                tools=tools,
                temperature=self.agent.config.temperature,
                max_tokens=self.agent.config.max_tokens,
            )

            if hasattr(response, 'tool_calls') and response.tool_calls:
                # Agent wants to use tools
                state.pending_tool_calls = []
                openai_tool_calls = []

                for tc in response.tool_calls:
                    tool_call = ToolCall(
                        id=tc.id,
                        name=tc.name,
                        arguments=tc.arguments,
                    )
                    state.pending_tool_calls.append(tool_call)

                    import json
                    openai_tool_calls.append({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        }
                    })

                    if self.on_tool_call:
                        self.on_tool_call(tc.name, tc.arguments)

                # Add to context manager
                self._context_manager._window.add_message(
                    "assistant",
                    f"[Tool calls: {', '.join(tc.name for tc in state.pending_tool_calls)}]",
                    protected=False,
                )

                if self.on_thinking:
                    tool_names = ', '.join(tc.name for tc in state.pending_tool_calls)
                    self.on_thinking(f"Using tools: {tool_names}")
                return
            else:
                # No tool calls - stream the response
                if stream and hasattr(self.agent.llm, 'stream_chat'):
                    from llm_core import Message
                    msg_objects = [Message(role=m["role"], content=m["content"]) for m in messages]

                    full_response = ""
                    async for token in self.agent.llm.stream_chat(
                        messages=msg_objects,
                        temperature=self.agent.config.temperature,
                        max_tokens=self.agent.config.max_tokens,
                    ):
                        full_response += token
                        yield token

                    self._context_manager.add_assistant_message(full_response)
                else:
                    content = response.content if hasattr(response, 'content') else str(response)
                    self._context_manager.add_assistant_message(content)
                    yield content
        elif stream and hasattr(self.agent.llm, 'stream_chat'):
            # No tools, use streaming directly
            from llm_core import Message
            msg_objects = [Message(role=m["role"], content=m["content"]) for m in messages]

            full_response = ""
            async for token in self.agent.llm.stream_chat(
                messages=msg_objects,
                temperature=self.agent.config.temperature,
                max_tokens=self.agent.config.max_tokens,
            ):
                full_response += token
                yield token

            self._context_manager.add_assistant_message(full_response)
        else:
            # No streaming, no tools
            response = await self.agent.llm.generate(
                messages=messages,
                tools=None,
                temperature=self.agent.config.temperature,
                max_tokens=self.agent.config.max_tokens,
            )

            content = response.content if hasattr(response, 'content') else str(response)
            self._context_manager.add_assistant_message(content)
            yield content

    async def _execute_tools(self, state: AgentState) -> None:
        """Execute pending tool calls."""
        import time

        for tool_call in state.pending_tool_calls:
            start_time = time.time()
            try:
                logger.debug(f"Executing tool: {tool_call.name}")

                result = await self.agent.mcp_client.call_tool(
                    tool_call.name,
                    tool_call.arguments,
                )

                tool_call.result = str(result)
                tool_call.duration_ms = (time.time() - start_time) * 1000
                state.tool_calls.append(tool_call)

                # Add tool result to context
                self._context_manager.add_tool_message(tool_call.result, tool_call.name)

                if self.on_tool_result:
                    self.on_tool_result(tool_call.name, tool_call.result)

            except Exception as e:
                logger.error(f"Tool execution error: {e}")
                tool_call.error = str(e)
                tool_call.duration_ms = (time.time() - start_time) * 1000
                self._context_manager.add_tool_message(f"Error: {e}", tool_call.name)

        state.pending_tool_calls = []

    async def _get_tool_definitions(self) -> List[dict]:
        """Get tool definitions for LLM."""
        if not self.agent.mcp_client:
            return []

        try:
            allowed = self.agent.get_available_tools()
            all_tools = await self.agent.mcp_client.list_tools()

            if allowed:
                return [t for t in all_tools if t.get("name") in allowed]
            return all_tools
        except Exception as e:
            logger.error(f"Failed to get tools: {e}")
            return []

    async def _get_adapted_system_prompt(self) -> str:
        """Get system prompt with adaptations applied."""
        base_prompt = self.agent.get_system_prompt()

        if not self.adaptation_client:
            return base_prompt

        try:
            result = await self.adaptation_client.adapt(
                prompt=base_prompt,
                user_id=getattr(self, '_current_user_id', None),
                agent_id=self.agent.name,
                session_id=getattr(self, '_current_session_id', None),
                context={"capabilities": self.agent.capabilities},
            )

            if result and result.adapted_prompt:
                adapted = result.adapted_prompt
                if result.system_instructions:
                    adapted += "\n\n" + "\n".join(result.system_instructions)
                return adapted

        except Exception as e:
            logger.warning(f"Adaptation failed, using base prompt: {e}")

        return base_prompt

    def get_context_stats(self) -> dict:
        """Get current context statistics."""
        return self._context_manager.get_stats()
