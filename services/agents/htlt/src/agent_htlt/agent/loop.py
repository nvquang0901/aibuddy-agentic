"""HTLT Agent loop main class.

Uses shared BaseAgentResult from agent-commons.
"""

import time
from dataclasses import dataclass, field
from typing import AsyncGenerator, Optional, Any, Dict, List

from agent_htlt.config import HTLTAgentConfig, get_config
from agent_htlt.agent.state import HTLTLoopState, create_initial_state
from agent_htlt.agent.graph import get_htlt_graph
from agent_htlt.agent.context import AgentContext

# Use shared BaseAgentResult from agent-commons
from agent_commons.react import BaseAgentResult
from agent_commons import HistoryTruncator, ContextConfig
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.loop")


@dataclass
class HTLTAgentResult(BaseAgentResult):
    """HTLT-specific agent result with content_type and timeline tracking."""

    # HTLT-specific fields
    content_type: Optional[str] = None  # "history", "geography", "both"
    has_timeline_content: bool = False


class HTLTAgentLoop:
    """Main HTLT agent loop orchestrator with integrated Memory, Preprocessing, and KnowledgeGraph."""

    def __init__(
        self,
        llm_core,
        mcp_client,
        guardrail_chain=None,
        config: Optional[HTLTAgentConfig] = None,
        memory_manager=None,
        preprocessor=None,
        knowledge_graph=None,
    ):
        """Initialize HTLT agent loop.

        Args:
            llm_core: LLM core instance
            mcp_client: MCP client manager
            guardrail_chain: ActionGuardrailChain instance (optional)
            config: Agent configuration
            memory_manager: AgentMemoryManager instance (Phase 1-2)
            preprocessor: AgentPreprocessor instance (Phase 3)
            knowledge_graph: AgentKnowledgeGraph instance (Phase 4)
        """
        self.config = config or get_config()

        # Create context with all dependencies including integrations
        self.context = AgentContext(
            llm_core=llm_core,
            mcp_client=mcp_client,
            guardrail_chain=guardrail_chain,
            config=self.config,
            # Integration components (Phase 1-4)
            memory=memory_manager,
            preprocessor=preprocessor,
            knowledge_graph=knowledge_graph,
            agent_id="htlt",
            subject="htlt",
        )

        # Keep references for backwards compatibility
        self.llm_core = llm_core
        self.mcp_client = mcp_client
        self.guardrail_chain = guardrail_chain
        self.memory_manager = memory_manager
        self.preprocessor = preprocessor
        self.knowledge_graph = knowledge_graph

        # Get compiled graph
        self._graph = get_htlt_graph()

        # Initialize history truncator for context management
        self._history_truncator = HistoryTruncator(
            config=ContextConfig(),
            llm_core=llm_core,
        )

        logger.info(
            f"HTLTAgentLoop initialized - Memory: {memory_manager is not None}, "
            f"Preprocessor: {preprocessor is not None}, "
            f"KG: {knowledge_graph is not None}"
        )

    async def run(
        self,
        session_id: str,
        query: str,
        conversation_id: Optional[str] = None,
        # Preprocessing results
        intent: str = "question_answering",
        intent_confidence: float = 0.0,
        kb_results: Optional[List[dict]] = None,
        kb_context: str = "",
        # Context
        grade: int = 12,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> HTLTAgentResult:
        """Run HTLT agent loop for a query.

        Args:
            session_id: Session identifier
            query: User query (normalized)
            conversation_id: Conversation identifier
            intent: Detected intent
            intent_confidence: Intent confidence
            kb_results: Prefetched KB results
            kb_context: Formatted KB context
            grade: Student grade level
            metadata: Additional metadata

        Returns:
            HTLTAgentResult with final answer
        """
        start_time = time.time()

        logger.debug("=" * 50)
        logger.debug("[HTLT LOOP] Starting agent loop:")
        logger.debug(f"  - session_id: {session_id}")
        logger.debug(f"  - query: {query}")
        logger.debug(f"  - grade: {grade}")
        logger.debug(f"  - intent: {intent}")
        logger.debug(f"  - intent_confidence: {intent_confidence}")
        logger.debug(f"  - kb_results: {len(kb_results) if kb_results else 0} items")
        logger.debug(f"  - kb_context: {len(kb_context)} chars")
        logger.debug(f"  - metadata: {metadata}")
        logger.debug(f"  - has_memory: {self.context.has_memory if hasattr(self.context, 'has_memory') else 'N/A'}")
        logger.debug(f"  - has_preprocessor: {self.preprocessor is not None}")
        logger.debug(f"  - has_knowledge_graph: {self.knowledge_graph is not None}")
        logger.debug(f"  - llm_core: {self.llm_core is not None}")
        logger.debug(f"  - mcp_client: {self.mcp_client is not None}")

        # Update context with session info
        self.context.session_id = session_id

        # Update memory manager session_id
        if self.memory_manager:
            self.memory_manager.session_id = session_id

        # ============================================
        # Phase 1: Memory - Full integration
        # ============================================
        if self.context.has_memory:
            # 1.1 Start episodic memory tracking
            self.context.start_episode(query, intent)

            # 1.2 Load conversation history from orchestrator (ShortTermMemory)
            # Use HistoryTruncator for intelligent token-based truncation
            conversation_history = (metadata or {}).get("conversation_history", [])
            if conversation_history:
                truncated_history, summary = await self._history_truncator.truncate(
                    conversation_history,
                    max_messages=10,
                )
                for msg in truncated_history:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if role and content:
                        await self.context.memory.add_message(role, content)
                if summary:
                    # Add summary as context for truncated older messages
                    await self.context.memory.add_message(
                        "system",
                        f"[Previous conversation summary]\n{summary}"
                    )
                logger.debug(
                    f"Memory: Loaded {len(truncated_history)} messages "
                    f"(truncated from {len(conversation_history)})"
                )

            # 1.3 Add current user message (ShortTermMemory)
            await self.context.add_user_message(query)

            # 1.4 Cache KB results for semantic search (SemanticMemory)
            if kb_results:
                try:
                    await self.context.memory.cache_kb_results(query, kb_results)
                    logger.debug(f"SemanticMemory: Cached {len(kb_results)} KB results")
                except Exception as e:
                    logger.warning(f"Failed to cache KB results: {e}")

            # 1.5 Track working memory variables (WorkingMemory)
            try:
                self.context.memory.set_variable("current_query", query)
                self.context.memory.set_variable("intent", intent)
                self.context.memory.set_variable("grade", grade)
                self.context.memory.working.start_task(
                    goal=query[:100],
                    steps=["analyze", "search_kb", "reason", "respond"]
                )
                logger.debug("WorkingMemory: Variables and task initialized")
            except Exception as e:
                logger.warning(f"Failed to set working memory: {e}")

            logger.debug("Memory: Full initialization complete")

        # ============================================
        # Phase 4: Knowledge Graph - Enrich context
        # ============================================
        kg_context = ""
        if self.context.has_knowledge_graph:
            kg_context = self.context.get_kg_context(query)
            if kg_context:
                logger.debug(f"KG: Enriched context with {len(kg_context)} chars")

        # Get tool descriptions
        tool_descriptions = ""
        available_tools = []
        try:
            if self.mcp_client:
                tools = self.mcp_client.list_all_tools()
                if tools:
                    available_tools = [t.model_dump() if hasattr(t, 'model_dump') else t for t in tools]
                tool_descriptions = self.mcp_client.get_tool_descriptions() or ""
                logger.debug(f"[HTLT LOOP] Tools: {len(available_tools)} available")
        except Exception as e:
            logger.debug(f"[HTLT LOOP] Could not fetch tools: {e}")

        # Create initial state with context for dependency injection
        state = create_initial_state(
            session_id=session_id,
            query=query,
            context=self.context,  # Inject context with all dependencies
            conversation_id=conversation_id,
            max_iterations=self.config.max_iterations,
            tool_descriptions=tool_descriptions,
            available_tools=available_tools,
            intent=intent,
            intent_confidence=intent_confidence,
            kb_results=kb_results,
            kb_context=kb_context,
            kb_search_remaining=self.config.kb_max_additional_searches,
            grade=grade,
            metadata=metadata or {},
        )

        # Run graph
        try:
            final_state = await self._run_graph(state)
        except Exception as e:
            import traceback
            logger.debug(f"[HTLT LOOP] ERROR: {e}")
            logger.debug(f"[HTLT LOOP] Traceback:\n{traceback.format_exc()}")
            return HTLTAgentResult(
                answer="",
                iterations=state.get("current_iteration", 0),
                total_tokens=state.get("total_tokens", 0),
                execution_time_ms=(time.time() - start_time) * 1000,
                thoughts=state.get("thoughts", []),
                actions=state.get("actions", []),
                observations=state.get("observations", []),
                intent=intent,
                content_type=state.get("content_type"),
                has_timeline_content=state.get("has_timeline_content", False),
                error=str(e),
            )

        execution_time = (time.time() - start_time) * 1000

        logger.debug(
            f"[HTLT LOOP] Complete: iterations={final_state.get('current_iteration', 0)}, "
            f"time={execution_time:.2f}ms"
        )

        # ============================================
        # Phase 1: Memory - End episode and save response
        # ============================================
        final_answer = final_state.get("final_answer", "")
        if self.context.has_memory:
            # End episode (EpisodicMemory)
            outcome = "success" if final_answer else "failure"
            self.context.end_episode(
                outcome=outcome,
                iterations=final_state.get("current_iteration", 0),
            )

            # Save assistant response (ShortTermMemory)
            if final_answer:
                await self.context.add_assistant_message(final_answer)

            # Complete task (WorkingMemory)
            try:
                if outcome == "success":
                    self.context.memory.working.complete_task(result=final_answer[:200])
                else:
                    self.context.memory.working.fail_task(error="No answer generated")
                logger.debug(f"WorkingMemory: Task completed with {outcome}")
            except Exception as e:
                logger.warning(f"Failed to complete working memory task: {e}")

            # Consolidate important memories to long-term (LongTermMemory)
            try:
                if outcome == "success" and len(final_answer) > 100:
                    await self.context.memory._manager.store_knowledge(
                        content=f"Q: {query[:200]}\nA: {final_answer[:500]}",
                        tags=[intent, "htlt"],
                        category="qa_pairs",
                        importance=0.6,
                    )
                    logger.debug("LongTermMemory: Stored Q&A pair")
            except Exception as e:
                logger.debug(f"LongTermMemory not available or failed: {e}")

            logger.debug(f"Memory: Ended episode with outcome={outcome}")

        # Build latency breakdown
        latency_breakdown = {
            "qa_bank_ms": final_state.get("latency_qa_bank_ms", 0.0),
            "reason_ms": final_state.get("latency_reason_ms", 0.0),
            "execute_ms": final_state.get("latency_execute_ms", 0.0),
            "observe_ms": final_state.get("latency_observe_ms", 0.0),
            "respond_ms": final_state.get("latency_respond_ms", 0.0),
            "kb_search_ms": final_state.get("latency_kb_search_ms", 0.0),
            "llm_ms": final_state.get("latency_llm_ms", 0.0),
        }

        return HTLTAgentResult(
            answer=final_state.get("final_answer", ""),
            iterations=final_state.get("current_iteration", 0),
            total_tokens=final_state.get("total_tokens", 0),
            execution_time_ms=execution_time,
            thoughts=final_state.get("thoughts", []),
            actions=final_state.get("actions", []),
            observations=final_state.get("observations", []),
            intent=intent,
            content_type=final_state.get("content_type"),
            has_timeline_content=final_state.get("has_timeline_content", False),
            qa_bank_used=final_state.get("qa_bank_used", False),
            error=final_state.get("error"),
            latency_breakdown=latency_breakdown,
        )

    async def _run_graph(self, initial_state: HTLTLoopState) -> HTLTLoopState:
        """Run the graph with initial state.

        Args:
            initial_state: Initial agent state

        Returns:
            Final state after graph execution
        """
        final_state = dict(initial_state)

        async for state in self._graph.astream(initial_state):
            # Get the latest state from any node
            for node_name, node_state in state.items():
                if isinstance(node_state, dict):
                    # Merge updates into state
                    for key, value in node_state.items():
                        final_state[key] = value

            # Log progress
            if self.config.enable_logging:
                iteration = final_state.get("current_iteration", 0)
                logger.debug(f"Iteration {iteration} complete")

        return final_state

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
        intent: str = "question_answering",
        intent_confidence: float = 0.0,
        kb_results: Optional[List[dict]] = None,
        kb_context: str = "",
        grade: int = 12,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens from HTLT agent."""
        from agent_htlt.agent.nodes.respond import respond_node_stream

        start_time = time.time()
        logger.info(f"Starting HTLT agent streaming: session={session_id}")

        self.context.session_id = session_id

        tool_descriptions = ""
        available_tools = []
        try:
            if self.mcp_client:
                tools = self.mcp_client.list_all_tools()
                if tools:
                    available_tools = [t.model_dump() if hasattr(t, 'model_dump') else t for t in tools]
                tool_descriptions = self.mcp_client.get_tool_descriptions() or ""
        except Exception as e:
            logger.debug(f"Could not fetch tools: {e}")

        state = create_initial_state(
            session_id=session_id,
            query=query,
            context=self.context,
            conversation_id=conversation_id,
            max_iterations=self.config.max_iterations,
            tool_descriptions=tool_descriptions,
            available_tools=available_tools,
            intent=intent,
            intent_confidence=intent_confidence,
            kb_results=kb_results,
            kb_context=kb_context,
            kb_search_remaining=self.config.kb_max_additional_searches,
            grade=grade,
            metadata=metadata or {},
        )

        try:
            final_state = await self._run_graph(state)
        except Exception as e:
            logger.error(f"HTLT agent stream graph error: {e}")
            yield f"Xin lỗi, đã có lỗi xảy ra: {str(e)}"
            return

        token_count = 0
        async for token in respond_node_stream(final_state):
            token_count += 1
            yield token

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"HTLT agent streaming complete: tokens={token_count}, time={elapsed_ms:.2f}ms")
