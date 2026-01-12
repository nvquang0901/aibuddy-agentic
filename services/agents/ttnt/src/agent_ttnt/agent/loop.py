"""TTNT Agent loop main class.

Uses shared BaseAgentResult from agent-commons.
"""

import ast
import json
import time
from typing import AsyncGenerator, Optional, Any, Dict, List

from agent_ttnt.config import TTNTAgentConfig, get_config
from agent_ttnt.agent.state import TTNTLoopState, create_initial_state
from agent_ttnt.agent.graph import get_ttnt_graph
from agent_ttnt.agent.context import AgentContext

# Use shared BaseAgentResult from agent-commons
from agent_commons.react import BaseAgentResult
from agent_commons import HistoryTruncator, ContextConfig
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_ttnt.loop")

# Alias for backwards compatibility
TTNTAgentResult = BaseAgentResult


class TTNTAgentLoop:
    """Main TTNT agent loop orchestrator with integrated Memory, Preprocessing, and KnowledgeGraph."""

    def __init__(
        self,
        llm_core,
        mcp_client,
        guardrail_chain=None,
        config: Optional[TTNTAgentConfig] = None,
        memory_manager=None,
        preprocessor=None,
        knowledge_graph=None,
    ):
        """Initialize TTNT agent loop.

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
            agent_id="ttnt",
            subject="ttnt",
        )

        # Keep references for backwards compatibility
        self.llm_core = llm_core
        self.mcp_client = mcp_client
        self.guardrail_chain = guardrail_chain
        self.memory_manager = memory_manager
        self.preprocessor = preprocessor
        self.knowledge_graph = knowledge_graph

        # Get compiled graph
        self._graph = get_ttnt_graph()

        # Initialize history truncator for context management
        self._history_truncator = HistoryTruncator(
            config=ContextConfig(),
            llm_core=llm_core,
        )

        logger.info(
            f"TTNTAgentLoop initialized - Memory: {memory_manager is not None}, "
            f"Preprocessor: {preprocessor is not None}, "
            f"KG: {knowledge_graph is not None}"
        )

    def _format_kb_context(self, kb_results: List[dict]) -> str:
        """Format KB results into context string.

        Args:
            kb_results: List of KB search results

        Returns:
            Formatted context string
        """
        if not kb_results:
            return ""

        context_parts = ["Thông tin tham khảo từ sách:\n"]
        for i, result in enumerate(kb_results[:5], 1):  # Limit to 5 results
            if isinstance(result, dict):
                content = result.get("content", result.get("text", ""))
                metadata = result.get("metadata", {})
                source = metadata.get("source", "")
                lesson = metadata.get("lesson", "")
                kb_id = metadata.get("kb_id", "")

                if content:
                    header = f"\n--- Nguồn {i}"
                    if kb_id:
                        header += f" (Lớp {kb_id}"
                        if lesson:
                            header += f", {lesson}"
                        header += ")"
                    header += " ---\n"
                    context_parts.append(header)
                    context_parts.append(content[:1500])  # Limit content length
            elif isinstance(result, str):
                context_parts.append(f"\n--- Nguồn {i} ---\n{result[:1500]}")

        return "".join(context_parts)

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
        hints_given: int = 0,
        max_hints: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TTNTAgentResult:
        """Run TTNT agent loop for a query.

        Args:
            session_id: Session identifier
            query: User query (normalized)
            conversation_id: Conversation identifier
            intent: Detected intent
            intent_confidence: Intent confidence
            kb_results: Prefetched KB results
            kb_context: Formatted KB context
            grade: Student grade level
            hints_given: Number of hints already given
            max_hints: Maximum hints allowed
            metadata: Additional metadata

        Returns:
            TTNTAgentResult with final answer
        """
        start_time = time.time()

        logger.info(f"Starting TTNT agent loop: session={session_id}")

        # Update context with session info
        self.context.session_id = session_id

        # Update memory manager session_id
        if self.memory_manager:
            self.memory_manager.session_id = session_id

        # Determine max hints based on difficulty/config
        if max_hints is None:
            max_hints = self.config.default_max_hints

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
                # Start task tracking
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

        # ============================================
        # Auto KB Prefetch (if not already provided)
        # Skip if QA Bank result already provided by orchestrator
        # ============================================
        has_qa_bank_result = metadata and metadata.get("qa_bank_result")
        logger.debug(f"[DEBUG] mcp_client={self.mcp_client}, kb_results={kb_results}, has_qa_bank_result={has_qa_bank_result}")
        if not kb_results and not has_qa_bank_result and self.mcp_client:
            try:
                subject = "ttnt"
                logger.debug(f"[DEBUG] Auto KB prefetch starting: query='{query[:50]}...', subject={subject}, kb_id={grade}")
                logger.info(f"Auto KB prefetch: query='{query[:50]}...', subject={subject}, kb_id={grade}")
                result = await self.mcp_client.call_tool(
                    tool_name="kb_search",
                    arguments={
                        "query": query,
                        "subject": subject,
                        "kb_id": grade,
                        "top_k": 5,
                    },
                )
                logger.debug(f"[DEBUG] call_tool result type={type(result)}, result={result}")
                # Extract content from ToolResult
                if result and hasattr(result, 'content'):
                    content = result.content
                    # Handle string content (JSON or Python literal)
                    if isinstance(content, str):
                        parsed = None
                        # Try JSON first
                        try:
                            parsed = json.loads(content)
                            logger.debug("[DEBUG] Parsed as JSON")
                        except json.JSONDecodeError:
                            # Try Python literal (handles single quotes)
                            try:
                                parsed = ast.literal_eval(content)
                                logger.debug("[DEBUG] Parsed as Python literal")
                            except (ValueError, SyntaxError):
                                logger.debug("[DEBUG] Could not parse content string")

                        if parsed is not None:
                            kb_results = parsed if isinstance(parsed, list) else [parsed] if parsed else []
                            logger.debug(f"[DEBUG] Parsed string content: {len(kb_results)} items")
                        else:
                            kb_results = [content] if content else []
                            logger.debug(f"[DEBUG] Unparsed string content: {len(kb_results)} items")
                    elif isinstance(content, list):
                        kb_results = content
                        logger.debug(f"[DEBUG] List content: {len(kb_results)} items")
                    else:
                        kb_results = [content] if content else []
                        logger.debug(f"[DEBUG] Other content type: {len(kb_results)} items")
                elif result and isinstance(result, dict):
                    kb_results = result.get('content', [])
                    logger.debug(f"[DEBUG] Extracted from dict: {len(kb_results)} items")
                else:
                    kb_results = []
                    logger.debug("[DEBUG] No content extracted")

                if kb_results:
                    # Format KB context
                    kb_context = self._format_kb_context(kb_results)
                    logger.info(f"Auto KB prefetch: found {len(kb_results)} results")
            except Exception as e:
                logger.warning(f"Auto KB prefetch failed: {e}")
                kb_results = []
                kb_context = ""

        # Get tool descriptions
        tool_descriptions = ""
        available_tools = []
        try:
            if self.mcp_client:
                tools = self.mcp_client.list_all_tools()
                available_tools = [t.model_dump() if hasattr(t, 'model_dump') else t for t in tools]
                tool_descriptions = self.mcp_client.get_tool_descriptions()
        except Exception as e:
            logger.warning(f"Could not fetch tools: {e}")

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
            hints_given=hints_given,
            max_hints=max_hints,
            metadata=metadata or {},
        )

        # Run graph
        try:
            final_state = await self._run_graph(state)
        except Exception as e:
            logger.error(f"TTNT agent loop error: {e}")
            return TTNTAgentResult(
                answer="",
                iterations=state.get("current_iteration", 0),
                total_tokens=state.get("total_tokens", 0),
                execution_time_ms=(time.time() - start_time) * 1000,
                thoughts=state.get("thoughts", []),
                actions=state.get("actions", []),
                observations=state.get("observations", []),
                intent=intent,
                hints_given=state.get("hints_given", hints_given),
                error=str(e),
            )

        execution_time = (time.time() - start_time) * 1000

        logger.info(
            f"TTNT agent loop complete: iterations={final_state.get('current_iteration', 0)}, "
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
                        tags=[intent, "ttnt"],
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

        return TTNTAgentResult(
            answer=final_state.get("final_answer", ""),
            iterations=final_state.get("current_iteration", 0),
            total_tokens=final_state.get("total_tokens", 0),
            execution_time_ms=execution_time,
            thoughts=final_state.get("thoughts", []),
            actions=final_state.get("actions", []),
            observations=final_state.get("observations", []),
            intent=intent,
            hints_given=final_state.get("hints_given", hints_given),
            qa_bank_used=final_state.get("qa_bank_used", False),
            error=final_state.get("error"),
            latency_breakdown=latency_breakdown,
        )

    async def _run_graph(self, initial_state: TTNTLoopState) -> TTNTLoopState:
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
        hints_given: int = 0,
        max_hints: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens from TTNT agent.

        Like run() but yields tokens as they're generated instead of
        waiting for complete response. Enables true end-to-end streaming.

        Args:
            Same as run()

        Yields:
            Response tokens as strings
        """
        from agent_ttnt.agent.nodes.respond import respond_node_stream

        start_time = time.time()
        logger.info(f"Starting TTNT agent streaming: session={session_id}")

        # Update context with session info
        self.context.session_id = session_id

        # Determine max hints
        if max_hints is None:
            max_hints = self.config.default_max_hints

        # Get tool descriptions
        tool_descriptions = ""
        available_tools = []
        try:
            if self.mcp_client:
                tools = self.mcp_client.list_all_tools()
                available_tools = [t.model_dump() if hasattr(t, 'model_dump') else t for t in tools]
                tool_descriptions = self.mcp_client.get_tool_descriptions()
        except Exception as e:
            logger.warning(f"Could not fetch tools: {e}")

        # Create initial state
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
            hints_given=hints_given,
            max_hints=max_hints,
            metadata=metadata or {},
        )

        # Run graph to get state before respond node
        logger.debug("[STREAM] Running graph nodes before respond...")
        try:
            final_state = await self._run_graph(state)
        except Exception as e:
            logger.error(f"TTNT agent stream graph error: {e}")
            yield f"Xin lỗi, đã có lỗi xảy ra: {str(e)}"
            return

        # Stream response using respond_node_stream
        logger.debug("[STREAM] Starting token streaming from respond node...")
        token_count = 0
        async for token in respond_node_stream(final_state):
            token_count += 1
            yield token

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"TTNT agent streaming complete: tokens={token_count}, time={elapsed_ms:.2f}ms")
