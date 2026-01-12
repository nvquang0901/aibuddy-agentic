"""Agent execution loop.

Provides the ReAct pattern execution loop for agents with:
- AgentLoop: Manages reasoning and action cycles
- Callbacks for thinking, tool calls, and results
- Integration with Learning & Adaptation Service
"""

import logging
from typing import Any, AsyncIterator, Callable, List, Optional

from agent_commons.core.base import BaseAgent
from agent_commons.core.state import AgentState, MessageRole, ToolCall
from agent_commons.core.adaptation import AdaptationClient, AdaptationResult

logger = logging.getLogger(__name__)


class AgentLoop:
    """Manages the agent execution loop (ReAct pattern).

    Implements the Reason-Act cycle:
    1. Reason: Get next action from LLM
    2. Act: Execute tool calls if needed
    3. Observe: Add results to context
    4. Repeat until complete or max iterations

    Example:
        loop = AgentLoop(
            agent=my_agent,
            on_thinking=lambda t: print(f"Thinking: {t}"),
            on_tool_call=lambda n, a: print(f"Calling {n}"),
        )

        async for chunk in loop.run("Hello!", session_id="123"):
            print(chunk, end="")
    """

    def __init__(
        self,
        agent: BaseAgent,
        on_thinking: Optional[Callable[[str], None]] = None,
        on_tool_call: Optional[Callable[[str, dict], None]] = None,
        on_tool_result: Optional[Callable[[str, str], None]] = None,
        adaptation_client: Optional[AdaptationClient] = None,
    ):
        """Initialize agent loop.

        Args:
            agent: The agent to run
            on_thinking: Callback for thinking steps
            on_tool_call: Callback for tool calls (name, args)
            on_tool_result: Callback for tool results (name, result)
            adaptation_client: Client for Learning & Adaptation Service
        """
        self.agent = agent
        self.on_thinking = on_thinking
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.adaptation_client = adaptation_client

    async def run(
        self,
        message: str,
        session_id: str,
        context: Optional[dict] = None,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Run the agent loop.

        Args:
            message: User message
            session_id: Session identifier
            context: Additional context
            history: Conversation history [{"role": "user"|"assistant", "content": "..."}]
            user_id: User identifier for personalization

        Yields:
            Response chunks
        """
        # Store user_id for adaptation
        self._current_user_id = user_id
        self._current_session_id = session_id

        # Initialize state
        state = AgentState(
            session_id=session_id,
            agent_name=self.agent.name,
            max_iterations=self.agent.config.max_iterations,
            context=context or {},
        )

        # Get system prompt (may be adapted)
        system_prompt = await self._get_adapted_system_prompt()

        # Add system prompt
        state.add_system_message(system_prompt)

        # Add conversation history
        if history:
            for msg in history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    state.add_user_message(content)
                elif role == "assistant":
                    state.add_assistant_message(content)

        # Add current user message
        state.add_user_message(message)

        logger.info(f"Starting agent loop: {self.agent.name}, session: {session_id}")

        # Run the loop
        while state.should_continue():
            state.iteration += 1
            logger.debug(f"Iteration {state.iteration}/{state.max_iterations}")

            try:
                # Step 1: Reason - get next action from LLM
                # _reason() will decide whether to stream based on tool availability
                async for chunk in self._reason(state, stream=True):
                    yield chunk

                # Step 2: Execute tools if needed
                if state.pending_tool_calls:
                    await self._execute_tools(state)
                else:
                    # No more tools, we're done
                    state.complete()

            except Exception as e:
                logger.error(f"Error in agent loop: {e}", exc_info=True)
                state.fail(str(e))
                yield f"\n\nError: {e}"
                break

        logger.info(f"Agent loop completed: {state.iteration} iterations")

    async def run_stream(
        self,
        message: str,
        session_id: str,
        context: Optional[dict] = None,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Run the agent loop with true streaming for final response.

        Same as run() but explicitly enables streaming for the final response.
        Tokens are yielded as they're generated from the LLM.

        Args:
            message: User message
            session_id: Session identifier
            context: Additional context
            history: Conversation history [{"role": "user"|"assistant", "content": "..."}]
            user_id: User identifier for personalization

        Yields:
            Response tokens as they're generated
        """
        async for chunk in self.run(
            message=message,
            session_id=session_id,
            context=context,
            history=history,
            user_id=user_id,
        ):
            yield chunk

    async def _reason(self, state: AgentState, stream: bool = False) -> AsyncIterator[str]:
        """Reason step - get next action from LLM.

        Args:
            state: Current agent state
            stream: If True, stream tokens instead of returning full response
        """
        # Build messages for LLM
        messages = state.get_conversation_history()

        # Get available tools
        tools = await self._get_tool_definitions()

        # If tools available, first check if LLM wants to use them
        if tools:
            response = await self.agent.llm.generate(
                messages=messages,
                tools=tools,
                temperature=self.agent.config.temperature,
                max_tokens=self.agent.config.max_tokens,
            )

            if hasattr(response, 'tool_calls') and response.tool_calls:
                # Agent wants to use tools - process tool calls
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

                state.add_assistant_message_with_tool_calls(openai_tool_calls)

                if self.agent.config.thinking_enabled:
                    tool_names = ', '.join(tc.name for tc in state.pending_tool_calls)
                    thought = f"I need to use {len(state.pending_tool_calls)} tool(s): {tool_names}"
                    state.add_thinking_step(thought)
                    if self.on_thinking:
                        self.on_thinking(thought)
                return
            else:
                # No tool calls - stream the response if requested
                if stream and hasattr(self.agent.llm, 'stream_chat'):
                    # Re-generate with streaming (without tools for faster response)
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

                    state.add_assistant_message(full_response)
                else:
                    # Use the already-generated response
                    content = response.content if hasattr(response, 'content') else str(response)
                    state.add_assistant_message(content)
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

            state.add_assistant_message(full_response)
        else:
            # No streaming, no tools
            response = await self.agent.llm.generate(
                messages=messages,
                tools=None,
                temperature=self.agent.config.temperature,
                max_tokens=self.agent.config.max_tokens,
            )

            content = response.content if hasattr(response, 'content') else str(response)
            state.add_assistant_message(content)
            yield content

    async def _execute_tools(self, state: AgentState) -> None:
        """Execute pending tool calls."""
        import time

        for tool_call in state.pending_tool_calls:
            start_time = time.time()
            try:
                logger.debug(f"Executing tool: {tool_call.name}")

                # Call tool via MCP client (positional args)
                result = await self.agent.mcp_client.call_tool(
                    tool_call.name,
                    tool_call.arguments,
                )

                tool_call.result = str(result)
                tool_call.duration_ms = (time.time() - start_time) * 1000
                state.tool_calls.append(tool_call)

                # Add to conversation
                state.add_tool_result(tool_call.id, tool_call.result)

                if self.on_tool_result:
                    self.on_tool_result(tool_call.name, tool_call.result)

            except Exception as e:
                logger.error(f"Tool execution error: {e}")
                tool_call.error = str(e)
                tool_call.duration_ms = (time.time() - start_time) * 1000
                state.add_tool_result(tool_call.id, f"Error: {e}")

        # Clear pending
        state.pending_tool_calls = []

    async def _get_tool_definitions(self) -> List[dict]:
        """Get tool definitions for LLM."""
        if not self.agent.mcp_client:
            return []

        try:
            allowed = self.agent.get_available_tools()
            all_tools = await self.agent.mcp_client.list_tools()

            # Filter to allowed tools
            if allowed:
                return [t for t in all_tools if t.get("name") in allowed]
            return all_tools
        except Exception as e:
            logger.error(f"Failed to get tools: {e}")
            return []

    async def _get_adapted_system_prompt(self) -> str:
        """Get system prompt with adaptations applied.

        Calls Learning & Adaptation Service to get personalized
        adaptations based on user feedback and learned patterns.

        Returns:
            Adapted system prompt
        """
        base_prompt = self.agent.get_system_prompt()

        # Skip if no adaptation client
        if not self.adaptation_client:
            return base_prompt

        try:
            # Call adaptation service
            result = await self.adaptation_client.adapt(
                prompt=base_prompt,
                user_id=getattr(self, '_current_user_id', None),
                agent_id=self.agent.name,
                session_id=getattr(self, '_current_session_id', None),
                context={
                    "capabilities": self.agent.capabilities,
                },
            )

            if result and result.adapted_prompt:
                # Store adaptation result for later use
                self._last_adaptation = result

                # Combine adapted prompt with any system instructions
                adapted = result.adapted_prompt
                if result.system_instructions:
                    adapted += "\n\n" + "\n".join(result.system_instructions)

                logger.info(
                    f"Applied adaptations: {result.applied_adaptations}"
                )
                return adapted

        except Exception as e:
            logger.warning(f"Adaptation failed, using base prompt: {e}")

        return base_prompt
