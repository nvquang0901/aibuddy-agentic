"""Multi-Agent Orchestrator.

This is a facade class that delegates to specialized components:
- Router: Message routing
- ContentHandler: Content retrieval (theory, practice, scorm)
- QABankSearcher: QA Bank search
- AgentManager: Agent lifecycle
- ParallelExecutor, ReflectionExecutor, PlanningExecutor: Patterns
"""

import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from orchestrator.http import HTTPClientManager
from orchestrator.request_context import (
    set_request_context,
    get_request_id,
    get_request_elapsed_ms,
    clear_request_context,
    coordinator_logger as rlog,
)

# Request ID header name for tracing
REQUEST_ID_HEADER = "X-Request-ID"


def _build_request_headers() -> Dict[str, str]:
    """Build HTTP headers with request ID for tracing.

    Returns:
        Dict with X-Request-ID header if request context is set
    """
    headers = {}
    request_id = get_request_id()
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id
    return headers

# Import from new modules
from orchestrator.agents import AgentStatus, AgentManager, IAgentManager
from orchestrator.content import ContentHandler, IContentHandler
from orchestrator.qa_bank import (
    QABankSearcher,
    IQABankSearcher,
    extract_reference,
    # Re-export for backward compatibility
    QA_BANK_ENABLED,
    QA_BANK_BASE_THRESHOLD,
    QA_BANK_MIN_THRESHOLD,
    QA_BANK_MAX_THRESHOLD,
    QA_BANK_COLLECTION,
    QA_BANK_EXCLUDED_TYPES,
    QA_BANK_SUBJECT_MAP,
    is_math_question,
    contains_explicit_grade_or_lesson,
    dynamic_threshold,
)
from orchestrator.routing import (
    Router,
    IRouter,
    # Re-export for backward compatibility
    ROUTING_KEYWORDS,
    MUSIC_PATTERN,
    SCORM_PATTERN,
    BOOK_PATTERNS,
    QUIZ_ANSWER_PATTERN,
    SUMMARY_KEYWORDS,
    THEORY_KEYWORDS,
    PRACTICE_KEYWORDS,
    QUIZ_CREATION_KEYWORDS,
)

# Option A: Sliding window for history
try:
    from core import truncate_history, HistoryConfig
    HISTORY_AVAILABLE = True
except ImportError:
    HISTORY_AVAILABLE = False
    def truncate_history(
        history: List[Dict[str, Any]],
        max_messages: int = 20,
        config: Any = None
    ) -> List[Dict[str, Any]]:
        """Fallback truncate if core not available."""
        if not history:
            return []
        return history[-max_messages:] if len(history) > max_messages else history

# History configuration
MAX_HISTORY_MESSAGES = 20

from orchestrator.config import OrchestratorConfig, AgentEndpoint, get_default_config
from orchestrator.parallel import (
    ParallelExecutor,
    ParallelStrategy,
    ParallelResult,
    SubTask,
    TaskDecomposer,
)
from orchestrator.reflection import (
    ReflectionExecutor,
    ReflectionStrategy,
    ReflectionResult,
)
from orchestrator.planning import (
    PlanningExecutor,
    PlanningStrategy,
    PlanningResult,
    Plan,
    PlanStep,
)
from orchestrator.parsers import CommandParser, CommandParseResult
from orchestrator.classifiers import (
    QueryClassifier,
    QueryClassifyResult,
    IntentClassifier,
    IntentClassifyResult,
)

logger = logging.getLogger(__name__)


def _get_user_friendly_error(error: Exception) -> str:
    """Convert technical error to user-friendly message.

    Args:
        error: The original exception

    Returns:
        User-friendly error message in Vietnamese
    """
    error_str = str(error).lower()

    # OpenAI/LLM API errors
    if "error code: 400" in error_str or "invalid parameter" in error_str:
        return "Xin lỗi, có lỗi xảy ra khi xử lý yêu cầu. Vui lòng thử lại."

    if "error code: 401" in error_str or "unauthorized" in error_str or "invalid api key" in error_str:
        return "Xin lỗi, hệ thống đang gặp sự cố kết nối. Vui lòng thử lại sau."

    if "error code: 429" in error_str or "rate limit" in error_str:
        return "Hệ thống đang quá tải. Vui lòng đợi một chút và thử lại."

    if "error code: 500" in error_str or "error code: 502" in error_str or "error code: 503" in error_str:
        return "Hệ thống đang bảo trì. Vui lòng thử lại sau."

    if "timeout" in error_str or "timed out" in error_str:
        return "Yêu cầu mất quá nhiều thời gian. Vui lòng thử lại."

    if "connection" in error_str and ("refused" in error_str or "error" in error_str):
        return "Không thể kết nối đến hệ thống. Vui lòng thử lại sau."

    if "messages with role 'tool'" in error_str:
        return "Xin lỗi, có lỗi xảy ra khi xử lý hội thoại. Vui lòng bắt đầu cuộc trò chuyện mới."

    # Generic error
    return "Xin lỗi, có lỗi xảy ra. Vui lòng thử lại sau."


class Orchestrator:
    """Orchestrates multiple specialized agents.

    This is a facade class that delegates to specialized components
    for routing, content handling, QA bank search, and agent management.
    Supports dependency injection for testability.
    """

    # Re-export patterns for backward compatibility
    ROUTING_KEYWORDS = ROUTING_KEYWORDS
    MUSIC_PATTERN = MUSIC_PATTERN
    SCORM_PATTERN = SCORM_PATTERN
    BOOK_PATTERNS = BOOK_PATTERNS
    QUIZ_ANSWER_PATTERN = QUIZ_ANSWER_PATTERN
    SUMMARY_KEYWORDS = SUMMARY_KEYWORDS
    THEORY_KEYWORDS = THEORY_KEYWORDS
    PRACTICE_KEYWORDS = PRACTICE_KEYWORDS
    QUIZ_CREATION_KEYWORDS = QUIZ_CREATION_KEYWORDS

    def __init__(
        self,
        config: Optional[OrchestratorConfig] = None,
        llm: Any = None,
        # Dependency injection for testability
        router: Optional[IRouter] = None,
        content_handler: Optional[IContentHandler] = None,
        qa_searcher: Optional[IQABankSearcher] = None,
        agent_manager: Optional[IAgentManager] = None,
    ) -> None:
        """Initialize orchestrator.

        Args:
            config: Orchestrator configuration
            llm: LLM for intelligent routing (optional)
            router: Optional router instance (for testing)
            content_handler: Optional content handler (for testing)
            qa_searcher: Optional QA bank searcher (for testing)
            agent_manager: Optional agent manager (for testing)
        """
        self.config = config or get_default_config()
        self.llm = llm

        # Injected or lazily created components
        self._router = router
        self._content_handler = content_handler
        self._qa_searcher = qa_searcher
        self._agent_manager = agent_manager

        # Internal state
        self._client: Optional[httpx.AsyncClient] = None
        self._parallel_executor: Optional[ParallelExecutor] = None
        self._task_decomposer: Optional[TaskDecomposer] = None
        self._reflection_executor: Optional[ReflectionExecutor] = None
        self._planning_executor: Optional[PlanningExecutor] = None
        self._last_routing: Dict[str, Any] = {}
        self._last_response_type: str = "chat"

    @property
    def _agents(self) -> Dict[str, AgentStatus]:
        """Get agents dict for backward compatibility."""
        if self._agent_manager:
            return self._agent_manager.agents
        return {}

    async def start(self) -> None:
        """Start the orchestrator."""
        logger.info(f"Starting Orchestrator: {self.config.name}")

        # Use shared HTTP client with connection pooling
        if HTTPClientManager.is_pooling_enabled():
            self._client = await HTTPClientManager.get_client()
            logger.info("Using shared HTTP client with connection pooling")
        else:
            self._client = httpx.AsyncClient(timeout=30.0)
            logger.info("Using per-orchestrator HTTP client")

        # Initialize agent manager if not injected
        if not self._agent_manager:
            self._agent_manager = AgentManager(self._client, self.config)
            await self._agent_manager.register_all()
            await self._agent_manager.start_health_checks()

        # Initialize router if not injected
        if not self._router:
            self._router = Router(
                agent_manager=self._agent_manager,
                default_agent=self.config.default_agent,
                llm=self.llm,
            )

        # Initialize content handler if not injected
        if not self._content_handler:
            self._content_handler = ContentHandler()

        # Initialize QA bank searcher if not injected
        if not self._qa_searcher:
            self._qa_searcher = QABankSearcher()

        # Initialize parallel executor
        self._parallel_executor = ParallelExecutor(
            client=self._client,
            agents=self._agents,
            llm=self.llm,
        )

        # Initialize task decomposer
        agent_capabilities = {
            name: status.metadata.get("capabilities", [])
            for name, status in self._agents.items()
        }
        self._task_decomposer = TaskDecomposer(
            llm=self.llm,
            agent_capabilities=agent_capabilities,
        )

        # Initialize reflection executor
        self._reflection_executor = ReflectionExecutor(
            llm=self.llm,
            max_iterations=3,
            min_score=0.8,
        )

        # Initialize planning executor
        self._planning_executor = PlanningExecutor(
            llm=self.llm,
            client=self._client,
            agents=self._agents,
            max_react_iterations=10,
        )

        logger.info(f"Orchestrator started with {len(self._agents)} agents")

    async def stop(self) -> None:
        """Stop the orchestrator."""
        logger.info("Stopping Orchestrator")

        # Stop health checks
        if self._agent_manager:
            self._agent_manager.stop_health_checks()

        # Close HTTP client
        if self._client and not HTTPClientManager.is_pooling_enabled():
            await self._client.aclose()
            self._client = None
        elif HTTPClientManager.is_pooling_enabled():
            await HTTPClientManager.close()
            self._client = None

        logger.info("Orchestrator stopped")

    async def route(
        self,
        message: str,
        context: Optional[Dict] = None,
        has_images: bool = False,
    ) -> Tuple[str, float, Optional[Dict]]:
        """Route message to best agent.

        Delegates to Router component.

        Args:
            message: User message
            context: Additional context
            has_images: Whether message includes images

        Returns:
            Tuple of (agent_name, confidence, extracted_params)
        """
        return await self._router.route(message, context, has_images, history=None)

    async def process(
        self,
        message: str,
        session_id: str,
        context: Optional[Dict] = None,
        has_images: bool = False,
        history: Optional[List[Dict[str, str]]] = None,
        agent: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Process message with appropriate agent.

        Content handling (theory, practice, SCORM) is done here via MCP tools.
        If content is found, it's returned directly without going to agent.

        Args:
            message: User message
            session_id: Session ID
            context: Additional context
            has_images: Whether message includes images
            history: Conversation history
            agent: Pre-selected agent name (skip routing if provided)

        Yields:
            Response chunks
        """
        process_start = time.time()

        # Generate request ID for tracing
        request_id = set_request_context(
            session_id=session_id,
            message=message,
        )

        # Log process start with request ID
        rlog.info(
            "PROCESS START",
            message_preview=message[:80] if message else "",
            session_id=session_id,
            has_images=has_images,
            history_count=len(history) if history else 0,
            pre_selected_agent=agent,
        )

        # Reset response type for new request
        self._last_response_type = "chat"

        # PRIORITY 0: Check for pending content request (multi-turn flow)
        if self._content_handler and self._content_handler.has_pending_request(session_id):
            logger.info(f"Found pending content request for session {session_id}")
            try:
                pending_result = await self._content_handler.handle_pending_request(
                    session_id, message
                )
                if pending_result:
                    logger.info("Pending content request resolved")
                    self._last_response_type = "content"
                    yield json.dumps(pending_result, ensure_ascii=False)
                    return
                else:
                    logger.info("Pending request not resolved, continuing to routing")
            except Exception as e:
                logger.warning(f"Error handling pending request: {e}")

        # Use pre-selected agent or route to best agent
        if agent:
            agent_name = agent
            confidence = 1.0
            extracted_params = {}
            logger.info(f"Using pre-selected agent: {agent_name}")
            logger.debug("[DEBUG] Using pre-selected agent, skipping routing")
        else:
            logger.debug("[DEBUG] Starting routing...")
            route_start = time.time()
            agent_name, confidence, extracted_params = await self._router.route(
                message, context, has_images=has_images, history=history
            )
            route_duration_ms = (time.time() - route_start) * 1000
            logger.info(f"Routed to agent: {agent_name} (confidence: {confidence:.2f})")
            logger.debug(
                "[DEBUG] Routing complete",
                agent_name=agent_name,
                confidence=confidence,
                extracted_params=extracted_params,
                duration_ms=round(route_duration_ms, 2),
            )

        # Store routing info for retrieval
        self._last_routing = {
            "agent": agent_name,
            "confidence": confidence,
            "extracted_params": extracted_params,
        }

        # Merge extracted params into context
        if extracted_params:
            context = {**(context or {}), **extracted_params}

        # Content Handling via ContentHandler
        intent = extracted_params.get("intent", "") if extracted_params else ""
        # Get subject from context or extracted_params, but DON'T default to ttnt
        # Let MCP tool ask for clarification if subject is not specified
        default_subject = context.get("subject", "") if context else ""
        if not default_subject:
            default_subject = extracted_params.get("subject", "")

        # Priority 0.5: Exit intent - user wants to stop current action
        if intent == "exit":
            logger.info("Exit intent detected, returning friendly response")
            self._last_response_type = "exit"
            exit_response = {
                "reply": "Cảm ơn bạn đã học tập cùng AI Buddy!\n\nBạn có muốn:\n- Học bài khác?\n- Xem lại nội dung vừa học?\n- Hỏi AI Buddy câu hỏi gì đó?",
                "intent": "exit",
                "status": "completed",
            }
            yield json.dumps(exit_response, ensure_ascii=False)
            return

        # Priority 1-3: Theory/Practice/SCORM content (with session tracking)
        if intent in ("theory", "practice", "scorm"):
            try:
                content_result, is_clarification = await self._content_handler.handle_by_intent_with_session(
                    intent, message, session_id, default_subject if default_subject else None
                )
                if content_result:
                    if is_clarification:
                        logger.info(f"Content: {intent} needs clarification, stored pending")
                    else:
                        logger.info(f"Content: {intent} found, returning directly")
                    self._last_response_type = "content"
                    yield json.dumps(content_result, ensure_ascii=False)
                    return
            except Exception as e:
                logger.warning(f"{intent.title()} content handling error: {e}")

        # Priority 4: QA Bank search (aibuddy-ai logic)
        # Search QA Bank and route to sub-agent for LLM processing
        qa_bank_result_for_agent = None
        logger.info(f"[DEBUG] QA Bank search - has_images={has_images}, intent={intent}")

        # Skip QA Bank for greetings - they need friendly response, not educational content
        is_greeting = self._is_greeting_message(message)
        if is_greeting:
            logger.info("[DEBUG] Greeting detected - skipping QA Bank search")

        if not has_images and intent not in ("image", "command", "music") and not is_greeting:
            try:
                logger.info(f"[DEBUG] Searching QA Bank for: {message[:50]}...")
                qa_result = await self._qa_searcher.search(message, top_k=3)
                logger.info(f"[DEBUG] QA Bank raw result: {qa_result}")
                if qa_result:
                    above_threshold = qa_result.get("above_threshold", False)
                    dense_score = qa_result.get("dense_score", 0)
                    hybrid_score = qa_result.get("score", 0)

                    logger.info(
                        f"QA Bank result: dense={dense_score:.3f}, "
                        f"hybrid={hybrid_score:.3f}, above_threshold={above_threshold}"
                    )

                    # Check threshold before using QA Bank result
                    threshold = qa_result.get("threshold", 0.84)
                    answer = qa_result.get("answer", "")

                    logger.info(f"[DEBUG] QA Bank answer exists: {bool(answer)}, len={len(answer) if answer else 0}")

                    # Only use QA Bank if score >= threshold (fix for context relevance)
                    if answer and (above_threshold or hybrid_score >= threshold):
                        # Only extract reference if above threshold
                        reference = None
                        if above_threshold or hybrid_score >= threshold:
                            reference = extract_reference(qa_result, message)

                        logger.info(
                            f"QA Bank match found: score={hybrid_score:.3f}, "
                            f"above_threshold={above_threshold}, ref={reference}"
                        )
                        self._last_response_type = "qa_bank"
                        self._last_routing["qa_bank_used"] = True
                        self._last_routing["qa_bank_score"] = hybrid_score

                        # Pass QA Bank result to sub-agent for LLM processing (like aibuddy-ai)
                        qa_bank_result_for_agent = {
                            "answer": answer,
                            "reference": reference,
                            "score": hybrid_score,
                            "metadata": qa_result.get("metadata", {}),
                        }
                        logger.info(f"[DEBUG] qa_bank_result_for_agent created: answer_len={len(answer)}")

                        # Use subject from QA Bank to determine agent
                        qa_subject = qa_result.get("metadata", {}).get("subject", "")
                        logger.info(f"[DEBUG] QA Bank subject: '{qa_subject}', available agents: {list(self._agents.keys())}")
                        if qa_subject and qa_subject in self._agents:
                            agent_name = qa_subject
                            logger.info(f"QA Bank routing to subject agent: {agent_name}")
                        else:
                            logger.info(f"[DEBUG] Subject '{qa_subject}' not in agents, keeping agent_name={agent_name}")
                else:
                    logger.info("[DEBUG] QA Bank returned no result")
            except Exception as e:
                logger.warning(f"QA Bank search error: {e}", exc_info=True)

        # Route to agent (with QA Bank result if found)
        logger.info(f"[DEBUG] Routing to agent: {agent_name}, qa_bank_result_for_agent exists: {qa_bank_result_for_agent is not None}")
        logger.debug(
            "[DEBUG] Agent lookup",
            agent_name=agent_name,
            available_agents=list(self._agents.keys()),
        )
        agent_obj = self._agents.get(agent_name)
        if not agent_obj or not agent_obj.healthy:
            logger.warning(f"[DEBUG] Agent {agent_name} not available or unhealthy")
            logger.debug(
                "[DEBUG] Agent status",
                agent_exists=agent_obj is not None,
                agent_healthy=agent_obj.healthy if agent_obj else False,
            )
            yield f"Xin lỗi, hệ thống đang bận. Vui lòng thử lại sau."
            return

        # Call agent via /query endpoint
        try:
            # Build metadata with QA Bank info for sub-agent
            metadata = context.copy() if context else {}
            metadata["orchestrator_qa_bank_searched"] = True
            metadata["orchestrator_qa_bank_collection"] = QA_BANK_COLLECTION

            # Pass QA Bank result to sub-agent for LLM processing (like aibuddy-ai)
            if qa_bank_result_for_agent:
                metadata["qa_bank_result"] = qa_bank_result_for_agent
                logger.info(f"[DEBUG] Passing qa_bank_result to agent {agent_name}: answer_len={len(qa_bank_result_for_agent.get('answer', ''))}")

            payload = {
                "query": message,
                "session_id": session_id,
                "metadata": metadata,
            }
            logger.info(f"[DEBUG] Payload to agent: query={message[:30]}..., has_qa_bank_result={'qa_bank_result' in metadata}")

            # Apply sliding window to history
            if history:
                truncated_history = truncate_history(
                    history,
                    max_messages=MAX_HISTORY_MESSAGES
                )
                # Use "messages" field to match BaseQueryRequest schema
                payload["messages"] = truncated_history
                logger.debug(
                    f"History truncated: {len(history)} -> {len(truncated_history)} messages"
                )

            # Build headers with request ID for tracing
            headers = _build_request_headers()

            rlog.debug(
                "calling_agent",
                agent_name=agent_name,
                agent_url=agent_obj.url,
                payload_keys=list(payload.keys()),
            )
            agent_call_start = time.time()

            response = await self._client.post(
                f"{agent_obj.url}/query",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

            agent_call_duration_ms = (time.time() - agent_call_start) * 1000
            agent_response = data.get("response", data.get("answer", "No response"))

            rlog.debug(
                "agent_response_received",
                agent_name=agent_name,
                duration_ms=round(agent_call_duration_ms, 2),
                response_length=len(agent_response) if agent_response else 0,
            )

            # DEBUG: Log total process time
            total_process_ms = (time.time() - process_start) * 1000
            logger.debug(
                "[DEBUG] ========== ORCHESTRATOR PROCESS END ==========",
                total_duration_ms=round(total_process_ms, 2),
                response_type=self._last_response_type,
            )

            yield agent_response

        except Exception as e:
            logger.error(f"Error calling agent {agent_name}: {e}")
            logger.debug(
                "[DEBUG] Agent call error",
                agent_name=agent_name,
                error_type=type(e).__name__,
                error_message=str(e),
            )
            yield _get_user_friendly_error(e)

    async def process_stream(
        self,
        message: str,
        session_id: str,
        context: Optional[Dict] = None,
        has_images: bool = False,
        history: Optional[List[Dict[str, str]]] = None,
        agent: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Process message with streaming - yields token events from agent.

        Like process() but uses agent's /query/stream endpoint for true
        end-to-end token streaming. Reduces TTFB from ~3-6s to ~100ms.

        Args:
            message: User message
            session_id: Session ID
            context: Additional context
            has_images: Whether message includes images
            history: Conversation history
            agent: Pre-selected agent name

        Yields:
            Dict events: {"type": "token", "content": "...", "index": N}
                        {"type": "done", "tokens": N, "elapsed_ms": ...}
                        {"type": "error", "error": "..."}
        """
        import time
        process_start = time.time()

        logger.debug("[STREAM] Starting streaming process...")

        # Reset response type
        self._last_response_type = "chat"

        # PRIORITY 0: Check for pending content request (multi-turn flow)
        if self._content_handler and self._content_handler.has_pending_request(session_id):
            logger.info(f"[STREAM] Found pending content request for session {session_id}")
            try:
                pending_result = await self._content_handler.handle_pending_request(
                    session_id, message
                )
                if pending_result:
                    logger.info("[STREAM] Pending content request resolved")
                    self._last_response_type = "content"
                    yield {
                        "type": "content",
                        "content": json.dumps(pending_result, ensure_ascii=False),
                    }
                    yield {"type": "done", "tokens": 1, "elapsed_ms": (time.time() - process_start) * 1000}
                    return
                else:
                    logger.info("[STREAM] Pending request not resolved, continuing to routing")
            except Exception as e:
                logger.warning(f"[STREAM] Error handling pending request: {e}")

        # Route to agent
        if agent:
            agent_name = agent
            confidence = 1.0
            extracted_params = {}
        else:
            agent_name, confidence, extracted_params = await self._router.route(
                message, context, has_images=has_images, history=history
            )

        self._last_routing = {
            "agent": agent_name,
            "confidence": confidence,
            "extracted_params": extracted_params,
        }

        # Merge extracted params into context
        if extracted_params:
            context = {**(context or {}), **extracted_params}

        # Content handling (non-streaming, returns immediately if content found)
        intent = extracted_params.get("intent", "") if extracted_params else ""
        # Get subject from context or extracted_params, but DON'T default to ttnt
        # Let MCP tool ask for clarification if subject is not specified
        default_subject = context.get("subject", "") if context else ""
        if not default_subject:
            default_subject = extracted_params.get("subject", "")

        # Exit intent - user wants to stop current action
        if intent == "exit":
            logger.info("[STREAM] Exit intent detected, returning friendly response")
            self._last_response_type = "exit"
            exit_response = {
                "reply": "Cảm ơn bạn đã học tập cùng AI Buddy!\n\nBạn có muốn:\n- Học bài khác?\n- Xem lại nội dung vừa học?\n- Hỏi AI Buddy câu hỏi gì đó?",
                "intent": "exit",
                "status": "completed",
            }
            yield {
                "type": "content",
                "content": json.dumps(exit_response, ensure_ascii=False),
            }
            yield {"type": "done", "tokens": 1, "elapsed_ms": (time.time() - process_start) * 1000}
            return

        if intent in ("theory", "practice", "scorm"):
            try:
                content_result, is_clarification = await self._content_handler.handle_by_intent_with_session(
                    intent, message, session_id, default_subject if default_subject else None
                )
                if content_result:
                    if is_clarification:
                        logger.info(f"[STREAM] Content: {intent} needs clarification, stored pending")
                    else:
                        logger.info(f"[STREAM] Content: {intent} found")
                    self._last_response_type = "content"
                    yield {
                        "type": "content",
                        "content": json.dumps(content_result, ensure_ascii=False),
                    }
                    yield {"type": "done", "tokens": 1, "elapsed_ms": (time.time() - process_start) * 1000}
                    return
            except Exception as e:
                logger.warning(f"{intent.title()} content handling error: {e}")

        # QA Bank search
        qa_bank_result_for_agent = None
        # Skip QA Bank for greetings
        is_greeting = self._is_greeting_message(message)
        if not has_images and intent not in ("image", "command", "music") and not is_greeting:
            try:
                qa_result = await self._qa_searcher.search(message, top_k=3)
                if qa_result:
                    answer = qa_result.get("answer", "")
                    threshold = qa_result.get("threshold", 0.84)
                    above_threshold = qa_result.get("above_threshold", False)
                    hybrid_score = qa_result.get("score", 0)

                    # Only use QA Bank if score >= threshold (fix for context relevance)
                    if answer and (above_threshold or hybrid_score >= threshold):
                        reference = extract_reference(qa_result, message)

                        self._last_response_type = "qa_bank"
                        self._last_routing["qa_bank_used"] = True
                        self._last_routing["qa_bank_score"] = hybrid_score

                        qa_bank_result_for_agent = {
                            "answer": answer,
                            "reference": reference,
                            "score": hybrid_score,
                            "metadata": qa_result.get("metadata", {}),
                        }

                        qa_subject = qa_result.get("metadata", {}).get("subject", "")
                        if qa_subject and qa_subject in self._agents:
                            agent_name = qa_subject
            except Exception as e:
                logger.warning(f"QA Bank search error: {e}")

        # Get agent
        agent_obj = self._agents.get(agent_name)
        if not agent_obj or not agent_obj.healthy:
            yield {"type": "error", "error": "Xin lỗi, hệ thống đang bận. Vui lòng thử lại sau."}
            return

        # Build request payload
        metadata = context.copy() if context else {}
        metadata["orchestrator_qa_bank_searched"] = True
        metadata["orchestrator_qa_bank_collection"] = QA_BANK_COLLECTION

        if qa_bank_result_for_agent:
            metadata["qa_bank_result"] = qa_bank_result_for_agent

        payload = {
            "query": message,
            "session_id": session_id,
            "metadata": metadata,
        }

        if history:
            truncated_history = truncate_history(history, max_messages=MAX_HISTORY_MESSAGES)
            payload["messages"] = truncated_history

        # Build headers with request ID for tracing
        headers = _build_request_headers()

        # Call agent streaming endpoint
        stream_url = f"{agent_obj.url}/query/stream"
        rlog.info("calling_agent_stream", agent_name=agent_name, stream_url=stream_url)

        try:
            async with self._client.stream(
                "POST",
                stream_url,
                json=payload,
                headers=headers,
                timeout=60.0,
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        try:
                            event_data = json.loads(line[6:])
                            yield event_data

                            # Stop on done or error
                            if event_data.get("type") in ("done", "error"):
                                break
                        except json.JSONDecodeError:
                            continue

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Agent doesn't support streaming, fall back to non-streaming
                rlog.info("agent_stream_fallback", agent_name=agent_name, reason="404_not_supported")
                async for chunk in self.process(
                    message=message,
                    session_id=session_id,
                    context=context,
                    has_images=has_images,
                    history=history,
                    agent=agent_name,
                ):
                    yield {"type": "token", "content": chunk, "index": 0}
                yield {"type": "done", "tokens": 1, "elapsed_ms": (time.time() - process_start) * 1000}
            else:
                yield {"type": "error", "error": _get_user_friendly_error(e)}
        except Exception as e:
            logger.error(f"[STREAM] Error streaming from agent: {e}", exc_info=True)
            yield {"type": "error", "error": _get_user_friendly_error(e)}

    def get_agents(self) -> List[AgentStatus]:
        """Get all agents."""
        return list(self._agents.values())

    def get_healthy_agents(self) -> List[AgentStatus]:
        """Get healthy agents."""
        return [a for a in self._agents.values() if a.healthy]

    def get_last_routing(self) -> Dict[str, Any]:
        """Get last routing info from most recent process() call.

        Returns:
            Dict with 'agent', 'confidence', 'extracted_params', and 'response_type'
        """
        result = self._last_routing.copy()
        result["response_type"] = self._last_response_type
        return result

    def get_last_response_type(self) -> str:
        """Get response type from most recent process() call.

        Returns:
            "content" for MCP tools (theory/practice/scorm), "chat" for agent responses
        """
        return self._last_response_type

    # ============================================
    # PARALLEL PROCESSING METHODS
    # ============================================

    async def process_sectioning(
        self,
        message: str,
        session_id: str = "parallel",
        context: Optional[Dict] = None,
        subtasks: Optional[List[SubTask]] = None,
    ) -> ParallelResult:
        """Process using sectioning pattern - split task to multiple agents.

        Args:
            message: User message (will be decomposed if subtasks not provided)
            session_id: Session ID
            context: Additional context
            subtasks: Optional pre-defined subtasks

        Returns:
            ParallelResult with merged response
        """
        if not self._parallel_executor:
            raise RuntimeError("Orchestrator not started")

        if not subtasks:
            available = [a.name for a in self.get_healthy_agents()]
            subtasks = await self._task_decomposer.decompose(message, available)

        logger.info(f"Sectioning: {len(subtasks)} subtasks to execute")

        return await self._parallel_executor.execute_sectioning(
            subtasks=subtasks,
            session_id=session_id,
            merge=True,
        )

    async def process_voting(
        self,
        message: str,
        session_id: str = "parallel",
        context: Optional[Dict] = None,
        agent_names: Optional[List[str]] = None,
    ) -> ParallelResult:
        """Process using voting pattern - multiple agents answer, select best.

        Args:
            message: User message
            session_id: Session ID
            context: Additional context
            agent_names: Optional list of agents to query (default: all healthy)

        Returns:
            ParallelResult with selected best response
        """
        if not self._parallel_executor:
            raise RuntimeError("Orchestrator not started")

        if not agent_names:
            agent_names = [a.name for a in self.get_healthy_agents()]

        logger.info(f"Voting: querying {len(agent_names)} agents")

        return await self._parallel_executor.execute_voting(
            message=message,
            agent_names=agent_names,
            session_id=session_id,
            context=context,
        )

    async def process_fanout(
        self,
        message: str,
        session_id: str = "parallel",
        context: Optional[Dict] = None,
        agent_filter: Optional[List[str]] = None,
    ) -> ParallelResult:
        """Process using fanout pattern - broadcast to all, merge results.

        Args:
            message: User message
            session_id: Session ID
            context: Additional context
            agent_filter: Optional list of agents to include

        Returns:
            ParallelResult with merged response
        """
        if not self._parallel_executor:
            raise RuntimeError("Orchestrator not started")

        logger.info("Fanout: broadcasting to agents")

        return await self._parallel_executor.execute_fanout(
            message=message,
            session_id=session_id,
            context=context,
            agent_filter=agent_filter,
        )

    async def process_parallel(
        self,
        message: str,
        strategy: ParallelStrategy,
        session_id: str = "parallel",
        context: Optional[Dict] = None,
        **kwargs,
    ) -> ParallelResult:
        """Process using specified parallel strategy.

        Args:
            message: User message
            strategy: Parallel strategy to use
            session_id: Session ID
            context: Additional context
            **kwargs: Strategy-specific arguments

        Returns:
            ParallelResult
        """
        if strategy == ParallelStrategy.SECTIONING:
            return await self.process_sectioning(
                message=message,
                session_id=session_id,
                context=context,
                subtasks=kwargs.get("subtasks"),
            )
        elif strategy == ParallelStrategy.VOTING:
            return await self.process_voting(
                message=message,
                session_id=session_id,
                context=context,
                agent_names=kwargs.get("agent_names"),
            )
        elif strategy == ParallelStrategy.FANOUT:
            return await self.process_fanout(
                message=message,
                session_id=session_id,
                context=context,
                agent_filter=kwargs.get("agent_filter"),
            )

    # ============================================
    # REFLECTION METHODS
    # ============================================

    async def process_with_reflection(
        self,
        message: str,
        session_id: str = "default",
        context: Optional[Dict] = None,
        reflection_strategy: ReflectionStrategy = ReflectionStrategy.SELF,
        agent: Optional[str] = None,
        **kwargs,
    ) -> Tuple[str, ReflectionResult]:
        """Process message and apply reflection to improve response.

        Args:
            message: User message
            session_id: Session ID
            context: Additional context
            reflection_strategy: Reflection strategy to use
            agent: Pre-selected agent name (skip routing if provided)
            **kwargs: Strategy-specific arguments

        Returns:
            Tuple of (final_response, reflection_result)
        """
        response_text = ""
        async for chunk in self.process(message, session_id, context, agent=agent):
            response_text += chunk

        result = await self.reflect(
            query=message,
            response=response_text,
            strategy=reflection_strategy,
            context=context,
            **kwargs,
        )

        return result.final_response, result

    async def reflect(
        self,
        query: str,
        response: str,
        strategy: ReflectionStrategy = ReflectionStrategy.SELF,
        context: Optional[Dict] = None,
        **kwargs,
    ) -> ReflectionResult:
        """Apply reflection to a response.

        Args:
            query: Original query
            response: Response to reflect on
            strategy: Reflection strategy
            context: Additional context
            **kwargs: Strategy-specific arguments

        Returns:
            ReflectionResult
        """
        if not self._reflection_executor:
            raise RuntimeError("Orchestrator not started")

        logger.info(f"Reflecting with strategy: {strategy.value}")

        return await self._reflection_executor.reflect(
            query=query,
            response=response,
            strategy=strategy,
            context=context,
            **kwargs,
        )

    async def reflect_self(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> ReflectionResult:
        """Apply self-reflection pattern."""
        return await self.reflect(
            query=query,
            response=response,
            strategy=ReflectionStrategy.SELF,
            context=context,
        )

    async def reflect_critic(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
        domain: str = "general",
    ) -> ReflectionResult:
        """Apply critic agent pattern."""
        return await self.reflect(
            query=query,
            response=response,
            strategy=ReflectionStrategy.CRITIC,
            context=context,
            domain=domain,
        )

    async def reflect_iterative(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> ReflectionResult:
        """Apply iterative refinement pattern."""
        return await self.reflect(
            query=query,
            response=response,
            strategy=ReflectionStrategy.ITERATIVE,
            context=context,
        )

    # ============================================
    # PLANNING METHODS
    # ============================================

    async def plan_and_execute(
        self,
        goal: str,
        strategy: PlanningStrategy = PlanningStrategy.STATIC,
        context: Optional[Dict] = None,
    ) -> PlanningResult:
        """Create and execute a plan for a goal.

        Args:
            goal: The goal to achieve
            strategy: Planning strategy (static, dynamic, react)
            context: Additional context

        Returns:
            PlanningResult with executed plan
        """
        if not self._planning_executor:
            raise RuntimeError("Orchestrator not started")

        logger.info(f"Planning with strategy: {strategy.value}")

        return await self._planning_executor.plan_and_execute(
            goal=goal,
            strategy=strategy,
            context=context,
        )

    async def create_plan(
        self,
        goal: str,
        strategy: PlanningStrategy = PlanningStrategy.STATIC,
        context: Optional[Dict] = None,
    ) -> Plan:
        """Create a plan without executing it.

        Args:
            goal: The goal to achieve
            strategy: Planning strategy
            context: Additional context

        Returns:
            Plan object
        """
        if not self._planning_executor:
            raise RuntimeError("Orchestrator not started")

        return await self._planning_executor.create_plan_only(
            goal=goal,
            strategy=strategy,
            context=context,
        )

    async def execute_plan(self, plan: Plan) -> PlanningResult:
        """Execute an existing plan.

        Args:
            plan: The plan to execute

        Returns:
            PlanningResult
        """
        if not self._planning_executor:
            raise RuntimeError("Orchestrator not started")

        return await self._planning_executor.execute_existing_plan(plan)

    async def plan_static(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> PlanningResult:
        """Execute using static planning."""
        return await self.plan_and_execute(
            goal=goal,
            strategy=PlanningStrategy.STATIC,
            context=context,
        )

    async def plan_dynamic(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> PlanningResult:
        """Execute using dynamic planning."""
        return await self.plan_and_execute(
            goal=goal,
            strategy=PlanningStrategy.DYNAMIC,
            context=context,
        )

    async def plan_react(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> PlanningResult:
        """Execute using ReAct planning."""
        return await self.plan_and_execute(
            goal=goal,
            strategy=PlanningStrategy.REACT,
            context=context,
        )

    # ============================================
    # BACKWARD COMPATIBILITY METHODS
    # ============================================

    def _score_by_keywords(self, message: str) -> Dict[str, float]:
        """Score agents by keyword matching (backward compatibility)."""
        from orchestrator.routing.keywords import score_by_keywords
        return score_by_keywords(message, set(self._agents.keys()))

    def _detect_book(self, message: str) -> Optional[str]:
        """Detect book/subject from message (backward compatibility)."""
        for book, pattern in BOOK_PATTERNS.items():
            if pattern.search(message):
                return book
        return None

    def _is_summary_request(self, normalized_msg: str) -> bool:
        """Check if summary request (backward compatibility)."""
        return any(kw in normalized_msg for kw in SUMMARY_KEYWORDS)

    def _is_theory_request(self, normalized_msg: str) -> bool:
        """Check if theory request (backward compatibility)."""
        return any(kw in normalized_msg for kw in THEORY_KEYWORDS)

    def _is_practice_request(self, normalized_msg: str) -> bool:
        """Check if practice request (backward compatibility)."""
        return any(kw in normalized_msg for kw in PRACTICE_KEYWORDS)

    def _is_quiz_creation(self, normalized_msg: str) -> bool:
        """Check if quiz creation request (backward compatibility)."""
        return any(kw in normalized_msg for kw in QUIZ_CREATION_KEYWORDS)

    def _is_greeting_message(self, message: str) -> bool:
        """Check if message is a greeting.

        Greetings should skip QA Bank and get friendly LLM response.

        Args:
            message: User message

        Returns:
            True if greeting detected
        """
        import re
        normalized = message.lower().strip()

        # Greeting patterns
        greeting_patterns = [
            r'^(chào|xin chào|hello|hi|hey)\b',
            r'^(chào bạn|chào ai|chào buddy|xin chào bạn)\b',
            r'^(hi bạn|hello bạn|hey bạn)\b',
            r'^(ê|ơi|này)\b',
            r'^(good morning|good afternoon|good evening)\b',
        ]

        for pattern in greeting_patterns:
            if re.search(pattern, normalized):
                return True

        # Also check if entire message is just a greeting word
        greeting_words = [
            "chào", "xin chào", "hello", "hi", "hey",
            "chào bạn", "chào ai buddy", "xin chào bạn",
        ]
        if normalized in greeting_words:
            return True

        return False

    def _extract_quiz_answers(self, message: str) -> List[Dict]:
        """Extract quiz answers from 1-A 2-B pattern (backward compatibility)."""
        matches = QUIZ_ANSWER_PATTERN.findall(message)
        if len(matches) >= 2:
            return [{"question_num": int(m[0]), "answer": m[1].upper()} for m in matches]
        return []

    def _extract_scorm_params(self, groups: tuple) -> Tuple[int, int]:
        """Extract SCORM params (backward compatibility)."""
        if groups[0] and groups[1]:
            return int(groups[0]), int(groups[1])
        if groups[2] and groups[3]:
            return int(groups[2]), int(groups[3])
        if groups[4] and groups[5]:
            return int(groups[5]), int(groups[4])
        if groups[6] and groups[7]:
            return int(groups[7]), int(groups[6])
        return 10, 1
