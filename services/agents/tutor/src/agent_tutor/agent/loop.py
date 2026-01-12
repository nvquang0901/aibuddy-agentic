"""Agent loop main class.

Supports streaming for true end-to-end token streaming.
"""

import time
from typing import Optional, Any, AsyncGenerator

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.config import AgentLoopConfig
from agent_tutor.agent.state import AgentLoopState, create_initial_state
from agent_tutor.agent.graph import get_agent_graph
from agent_tutor.agent.context import AgentContext
from agent_tutor.agent.fallback import FallbackHandler

logger = AgentLogger("agent_tutor.loop")


class AgentLoopResult:
    """Result from agent loop execution."""

    def __init__(
        self,
        answer: str,
        iterations: int,
        total_tokens: int,
        execution_time_ms: float,
        thoughts: list,
        actions: list,
        observations: list,
        error: Optional[str] = None,
    ):
        self.answer = answer
        self.iterations = iterations
        self.total_tokens = total_tokens
        self.execution_time_ms = execution_time_ms
        self.thoughts = thoughts
        self.actions = actions
        self.observations = observations
        self.error = error

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.answer)


class AgentLoop:
    """Main agent loop orchestrator."""

    def __init__(
        self,
        llm_core,
        mcp_client,
        db_repo=None,
        config: Optional[AgentLoopConfig] = None,
    ):
        """Initialize agent loop.

        Args:
            llm_core: LLM core instance
            mcp_client: MCP client manager
            db_repo: Database repository (optional)
            config: Agent configuration
        """
        self.config = config or AgentLoopConfig()
        self.db_repo = db_repo

        # Create context with all dependencies (replaces global state)
        self.context = AgentContext(
            llm_core=llm_core,
            mcp_client=mcp_client,
            config=self.config,
            fallback_handler=FallbackHandler(self.config),
        )

        # Keep references for backwards compatibility
        self.llm_core = llm_core
        self.mcp_client = mcp_client

        # Get compiled graph
        self._graph = get_agent_graph()

    async def run(
        self,
        session_id: str,
        query: str,
        conversation_id: Optional[str] = None,
    ) -> AgentLoopResult:
        """Run agent loop for a query.

        Args:
            session_id: Session identifier
            query: User query (normalized)
            conversation_id: Conversation identifier

        Returns:
            AgentLoopResult with final answer
        """
        start_time = time.time()

        logger.info(f"Starting agent loop: session={session_id}")

        # Get tool descriptions
        tool_descriptions = ""
        available_tools = []
        try:
            tools = self.mcp_client.list_all_tools()
            available_tools = [t.model_dump() for t in tools]
            tool_descriptions = self.mcp_client.get_tool_descriptions()
        except Exception as e:
            logger.warning(f"Could not fetch tools: {e}")

        # Create initial state with context for dependency injection
        state = create_initial_state(
            session_id=session_id,
            conversation_id=conversation_id or session_id,
            query=query,
            context=self.context,  # Inject context with all dependencies
            max_iterations=self.config.max_iterations,
            tool_descriptions=tool_descriptions,
            available_tools=available_tools,
        )

        # Run graph
        try:
            final_state = await self._run_graph(state)
        except Exception as e:
            logger.error(f"Agent loop error: {e}")
            return AgentLoopResult(
                answer="",
                iterations=state.get("current_iteration", 0),
                total_tokens=state.get("total_tokens", 0),
                execution_time_ms=(time.time() - start_time) * 1000,
                thoughts=state.get("thoughts", []),
                actions=state.get("actions", []),
                observations=state.get("observations", []),
                error=str(e),
            )

        execution_time = (time.time() - start_time) * 1000

        logger.info(
            f"Agent loop complete: iterations={final_state.get('current_iteration', 0)}, "
            f"time={execution_time:.2f}ms"
        )

        return AgentLoopResult(
            answer=final_state.get("final_answer", ""),
            iterations=final_state.get("current_iteration", 0),
            total_tokens=final_state.get("total_tokens", 0),
            execution_time_ms=execution_time,
            thoughts=final_state.get("thoughts", []),
            actions=final_state.get("actions", []),
            observations=final_state.get("observations", []),
            error=final_state.get("error"),
        )

    async def _run_graph(self, initial_state: AgentLoopState) -> AgentLoopState:
        """Run the graph with initial state.

        Args:
            initial_state: Initial agent state

        Returns:
            Final state after graph execution
        """
        # Run graph asynchronously
        final_state = None

        async for state in self._graph.astream(initial_state):
            # Get the latest state from any node
            for node_name, node_state in state.items():
                if isinstance(node_state, dict):
                    # Merge updates into state
                    for key, value in node_state.items():
                        initial_state[key] = value
                final_state = initial_state

            # Log progress
            if self.config.enable_logging:
                iteration = initial_state.get("current_iteration", 0)
                logger.debug(f"Iteration {iteration} complete")

        return final_state or initial_state

    async def run_simple(self, query: str) -> str:
        """Simplified run for quick queries.

        Args:
            query: User query

        Returns:
            Answer string
        """
        result = await self.run(
            session_id="simple",
            query=query,
        )
        return result.answer

    async def run_stream(
        self,
        session_id: str,
        query: str,
        conversation_id: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens from Tutor agent.

        Runs the ReAct graph first, then streams the final response.

        Args:
            session_id: Session identifier
            query: User query (normalized)
            conversation_id: Conversation identifier

        Yields:
            Response tokens as strings
        """
        from agent_tutor.agent.nodes.respond import respond_node_stream

        start_time = time.time()
        logger.info(f"Starting Tutor agent streaming: session={session_id}")

        # Get tool descriptions
        tool_descriptions = ""
        available_tools = []
        try:
            tools = self.mcp_client.list_all_tools()
            if tools:
                available_tools = [t.model_dump() if hasattr(t, 'model_dump') else t for t in tools]
            tool_descriptions = self.mcp_client.get_tool_descriptions() or ""
        except Exception as e:
            logger.debug(f"Could not fetch tools: {e}")

        # Create initial state with context for dependency injection
        state = create_initial_state(
            session_id=session_id,
            conversation_id=conversation_id or session_id,
            query=query,
            context=self.context,
            max_iterations=self.config.max_iterations,
            tool_descriptions=tool_descriptions,
            available_tools=available_tools,
        )

        # Run graph to completion first (ReAct loop)
        try:
            final_state = await self._run_graph(state)
        except Exception as e:
            logger.error(f"Tutor agent stream graph error: {e}")
            yield f"Xin lỗi, đã có lỗi xảy ra: {str(e)}"
            return

        # Stream the final response
        token_count = 0
        async for token in respond_node_stream(final_state):
            token_count += 1
            yield token

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"Tutor agent streaming complete: tokens={token_count}, time={elapsed_ms:.2f}ms")
