"""
SSE (Server-Sent Events) Chat Streaming Endpoint
POST /api/chat/stream

Uses HTTP calls to orchestrator/agents instead of importing agents directly.
Supports stateful session management with Redis-backed history.
Persists sessions and messages to MongoDB for long-term storage.
Content handling (theory, practice, SCORM) is delegated to Orchestrator.
"""
import time
import json
import asyncio
import uuid
from typing import Optional, List, Dict, Any, AsyncGenerator
from contextvars import ContextVar
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import structlog
import httpx

# ============================================
# REQUEST ID FOR TRACING
# ============================================

# Context variable for request ID (thread-safe, async-safe)
_current_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
_request_start_time: ContextVar[Optional[float]] = ContextVar("request_start_time", default=None)

REQUEST_ID_HEADER = "X-Request-ID"


def generate_request_id() -> str:
    """Generate unique request ID: req_{timestamp_ms}_{short_uuid}"""
    timestamp_ms = int(time.time() * 1000)
    short_uuid = uuid.uuid4().hex[:8]
    return f"req_{timestamp_ms}_{short_uuid}"


def get_request_id() -> Optional[str]:
    """Get current request ID from context."""
    return _current_request_id.get()


def get_elapsed_ms() -> float:
    """Get elapsed time in ms since request started."""
    start = _request_start_time.get()
    if start:
        return (time.time() - start) * 1000
    return 0.0


def rlog(level: str, message: str, **kwargs):
    """Log with request ID prefix using structlog.

    Args:
        level: Log level (debug, info, warning, error)
        message: Log message
        **kwargs: Additional context for structlog
    """
    request_id = get_request_id()
    elapsed_ms = get_elapsed_ms()

    # Add request tracking to context
    if request_id:
        kwargs["request_id"] = request_id
        kwargs["elapsed_ms"] = round(elapsed_ms, 1)

    log_func = getattr(logger, level, logger.info)
    log_func(message, **kwargs)

from ..config import get_endpoints_config, get_performance_config
from ..http import HTTPClientManager
from ..services.session_service import get_session_service, _ensure_tool_pairs

# Background task tracking for graceful shutdown
_background_tasks: set = set()

# MongoDB database imports for persistent storage
try:
    from database.connection import get_database
    from database.repositories import SessionRepository, MessageRepository
    MONGODB_AVAILABLE = True
except ImportError:
    MONGODB_AVAILABLE = False
    SessionRepository = None
    MessageRepository = None

logger = structlog.get_logger(__name__)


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


# ============================================

router = APIRouter(prefix="/api/chat", tags=["chat"])


# Request/Response schemas
class ChatMessage(BaseModel):
    """Chat message schema"""
    role: str = Field(..., description="Message role: user or assistant")
    content: str = Field(..., description="Message content")


class ChatStreamRequest(BaseModel):
    """Request schema for streaming chat"""
    query: str = Field(..., description="User query")
    session_id: str = Field(default="", description="Session ID for conversation continuity")
    message_id: Optional[str] = Field(default=None, description="Client-generated message ID for idempotency")
    user_id: str = Field(default="", description="User ID")
    subject: str = Field(default="", description="Subject code (ttnt, vhnt, etc.)")
    history: List[ChatMessage] = Field(default_factory=list, description="Conversation history (optional if load_history=True)")
    load_history: bool = Field(default=True, description="Load history from server (stateful mode)")
    save_history: bool = Field(default=True, description="Save messages to server history")
    kb_id: Optional[int] = Field(default=None, description="Knowledge base ID")
    grade: Optional[int] = Field(default=None, description="Student grade level")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class TokenEvent(BaseModel):
    """Token streaming event"""
    content: str
    index: int


class DoneEvent(BaseModel):
    """Stream completion event"""
    total_tokens: int
    finish_reason: str
    latency_ms: float


class ErrorEvent(BaseModel):
    """Error event"""
    error: str
    message: str


class ContentEvent(BaseModel):
    """Content event for MCP tools (theory/practice/scorm)"""
    content_type: str  # "theory", "practice", "scorm"
    data: Dict[str, Any]  # Full JSON response from MCP tool


def format_sse_event(event_type: str, data: dict) -> str:
    """
    Format data as SSE event.

    Format: event: <type>\ndata: <json>\n\n

    Args:
        event_type: Event type (token, done, error)
        data: Event data dictionary

    Returns:
        Formatted SSE string
    """
    json_data = json.dumps(data, ensure_ascii=False)
    return f"event: {event_type}\ndata: {json_data}\n\n"


class OrchestratorResponse:
    """Response from orchestrator with type information."""

    def __init__(self, response: str, response_type: str = "chat"):
        self.response = response
        self.response_type = response_type  # "chat" or "content"


async def call_orchestrator(
    message: str,
    session_id: str,
    context: Dict[str, Any] = None,
    agent: str = None,
    history: List[Dict[str, str]] = None
) -> OrchestratorResponse:
    """
    Call orchestrator /chat endpoint.

    Args:
        message: User message
        session_id: Session ID
        context: Optional context
        agent: Optional specific agent
        history: Conversation history

    Returns:
        OrchestratorResponse with response text and response_type
    """
    from ..main import get_app_config
    config = get_endpoints_config()
    perf_config = get_performance_config()
    timeout = get_app_config().http_timeout_default

    payload = {
        "message": message,
        "session_id": session_id,
        "context": context or {},
    }
    if agent:
        payload["agent"] = agent
    if history:
        payload["history"] = history

    # Build headers with request ID for tracing
    request_id = get_request_id()
    headers = {}
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id

    rlog("debug",
        "call_orchestrator_start",
        orchestrator_url=config.orchestrator_url,
        message_preview=message[:100] if message else "",
        session_id=session_id,
        agent=agent,
        context_keys=list(context.keys()) if context else [],
        history_count=len(history) if history else 0,
    )
    call_start = time.time()

    # Use shared HTTP client with connection pooling (Task 1.1.3)
    if perf_config.feature_http_pooling_enabled:
        client = await HTTPClientManager.get_client()
        response = await client.post(
            f"{config.orchestrator_url}/chat",
            json=payload,
            headers=headers,
            timeout=timeout
        )
    else:
        # Legacy per-request client
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{config.orchestrator_url}/chat",
                json=payload,
                headers=headers
            )

    call_duration_ms = (time.time() - call_start) * 1000
    response.raise_for_status()
    data = response.json()

    response_text = data.get("response", "")
    response_type = data.get("response_type", "chat")

    rlog("debug",
        "call_orchestrator_end",
        duration_ms=round(call_duration_ms, 2),
        response_type=response_type,
        response_length=len(response_text),
        response_preview=response_text[:200] if response_text else "",
        routed_agent=data.get("agent", "unknown"),
        confidence=data.get("confidence", 0.0),
    )

    return OrchestratorResponse(
        response=response_text,
        response_type=response_type,
    )


async def call_orchestrator_stream(
    message: str,
    session_id: str,
    context: Dict[str, Any] = None,
    agent: str = None,
    history: List[Dict[str, str]] = None
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Call orchestrator /chat/stream endpoint for true streaming.

    Yields token events directly from agent's LLM streaming.
    Falls back to non-streaming if endpoint not available.

    Args:
        message: User message
        session_id: Session ID
        context: Optional context
        agent: Optional specific agent
        history: Conversation history

    Yields:
        Dict events: {"type": "token", "content": "...", "index": N}
                    {"type": "done", "tokens": N, "elapsed_ms": ...}
                    {"type": "error", "error": "..."}
                    {"type": "content", "content": "..."}  (for MCP content)
    """
    from ..main import get_app_config
    config = get_endpoints_config()
    perf_config = get_performance_config()

    payload = {
        "message": message,
        "session_id": session_id,
        "context": context or {},
    }
    if agent:
        payload["agent"] = agent
    if history:
        payload["history"] = history

    stream_url = f"{config.orchestrator_url}/chat/stream"

    # Build headers with request ID for tracing
    request_id = get_request_id()
    headers = {}
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id

    rlog("debug",
        "call_orchestrator_stream_start",
        stream_url=stream_url,
        message_preview=message[:100] if message else "",
    )

    try:
        # Use shared HTTP client with streaming
        if perf_config.feature_http_pooling_enabled:
            client = await HTTPClientManager.get_client()
        else:
            client = httpx.AsyncClient(timeout=60.0)

        async with client.stream(
            "POST",
            stream_url,
            json=payload,
            headers=headers,
            timeout=60.0,
        ) as response:
            if response.status_code == 404:
                # Endpoint not available, fall back to non-streaming
                rlog("info", "orchestrator_stream_fallback", reason="streaming_not_available")
                orch_resp = await call_orchestrator(message, session_id, context, agent, history)
                yield {"type": "token", "content": orch_resp.response, "index": 0}
                yield {"type": "done", "tokens": 1, "response_type": orch_resp.response_type}
                return

            response.raise_for_status()

            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    try:
                        event_data = json.loads(line[6:])
                        yield event_data

                        if event_data.get("type") in ("done", "error"):
                            return
                    except json.JSONDecodeError:
                        continue

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            # Fall back to non-streaming
            rlog("info", "orchestrator_stream_fallback", reason="404_status")
            orch_resp = await call_orchestrator(message, session_id, context, agent, history)
            yield {"type": "token", "content": orch_resp.response, "index": 0}
            yield {"type": "done", "tokens": 1, "response_type": orch_resp.response_type}
        else:
            yield {"type": "error", "error": _get_user_friendly_error(e)}
    except Exception as e:
        rlog("error", "orchestrator_stream_error", error=str(e))
        yield {"type": "error", "error": _get_user_friendly_error(e)}


async def call_agent_directly(
    subject: str,
    query: str,
    session_id: str,
    grade: int = None,
    history: List[Dict[str, str]] = None
) -> str:
    """
    Call agent directly via /query endpoint.

    Args:
        subject: Subject code (ttnt, vhnt, etc.)
        query: User query
        session_id: Session ID
        grade: Optional grade level
        history: Conversation history

    Returns:
        Response text
    """
    from ..main import get_app_config
    config = get_endpoints_config()
    perf_config = get_performance_config()
    agent_url = config.get_agent_url(subject)
    if not agent_url:
        raise ValueError(f"Unknown subject: {subject}")

    timeout = get_app_config().http_timeout_default
    payload = {
        "query": query,
        "session_id": session_id,
    }
    if grade:
        payload["grade"] = grade
    if history:
        payload["history"] = history

    # Build headers with request ID for tracing
    request_id = get_request_id()
    headers = {}
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id

    rlog("debug",
        "call_agent_directly_start",
        subject=subject,
        agent_url=agent_url,
        query_preview=query[:100] if query else "",
        session_id=session_id,
        grade=grade,
        history_count=len(history) if history else 0,
    )
    call_start = time.time()

    # Use shared HTTP client with connection pooling (Task 1.1.3)
    if perf_config.feature_http_pooling_enabled:
        client = await HTTPClientManager.get_client()
        response = await client.post(
            f"{agent_url}/query",
            json=payload,
            headers=headers,
            timeout=timeout
        )
    else:
        # Legacy per-request client
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{agent_url}/query",
                json=payload,
                headers=headers
            )

    call_duration_ms = (time.time() - call_start) * 1000
    response.raise_for_status()
    data = response.json()
    response_text = data.get("response", data.get("answer", ""))

    rlog("debug",
        "call_agent_directly_end",
        subject=subject,
        duration_ms=round(call_duration_ms, 2),
        response_length=len(response_text),
        response_preview=response_text[:200] if response_text else "",
    )

    return response_text


# Valid subject codes for inference
VALID_SUBJECTS = {"ttnt", "vhnt", "htlt", "sd", "block", "tutor"}


def infer_subject_from_session_id(session_id: str, provided_subject: str) -> str:
    """
    Infer subject from session_id if not provided.

    Args:
        session_id: Session ID (may contain subject code like "sd", "ttnt-xxx")
        provided_subject: Subject from request

    Returns:
        Subject code if found, otherwise empty string
    """
    # Use provided subject if available
    if provided_subject:
        return provided_subject

    if not session_id:
        return ""

    # Try exact match first (session_id is subject code itself)
    session_lower = session_id.lower()
    if session_lower in VALID_SUBJECTS:
        return session_lower

    # Try prefix match (session_id format: "subject-xxx" or "subject_xxx")
    for sep in ["-", "_"]:
        if sep in session_id:
            prefix = session_id.split(sep)[0].lower()
            if prefix in VALID_SUBJECTS:
                return prefix

    return ""


# ============================================
# Helper functions for event_generator
# ============================================

async def _get_mongo_repos():
    """Get MongoDB repositories if available."""
    if not MONGODB_AVAILABLE:
        return None, None
    try:
        db = await get_database()
        session_repo = SessionRepository(db)
        message_repo = MessageRepository(db)
        return session_repo, message_repo
    except Exception as e:
        logger.warning("mongodb_connection_failed", error=str(e))
        return None, None


async def _create_mongo_session(
    user_id: str,
    subject: Optional[str],
    title: Optional[str] = None,
    grade: Optional[int] = None,
) -> Optional[str]:
    """Create a new session in MongoDB and return session_id."""
    session_repo, _ = await _get_mongo_repos()
    if not session_repo:
        return None

    try:
        session = await session_repo.create_session(
            user_id=user_id,
            subject=subject,
            title=title,
            grade=grade,
        )
        logger.info(
            "mongo_session_created",
            session_id=session.id,
            user_id=user_id,
            subject=subject,
            grade=grade,
        )
        return session.id
    except Exception as e:
        logger.error("mongo_session_create_failed", error=str(e))
        return None


async def _save_message_to_mongo(
    session_id: str,
    message_id: Optional[str],
    user_id: str,
    role: str,
    content: str,
    tokens: int = 0,
) -> bool:
    """Save message to MongoDB with idempotency support.

    Returns True if save was successful, False otherwise.
    Uses write-through pattern - MongoDB is source of truth.
    """
    session_repo, message_repo = await _get_mongo_repos()
    if not message_repo or not session_repo:
        # MongoDB not available - consider as failure for write-through
        logger.warning(
            "mongo_repos_unavailable",
            session_id=session_id,
            role=role,
        )
        return False

    try:
        # Generate message_id if not provided
        if not message_id:
            message_id = str(uuid.uuid4())

        # Run both operations in PARALLEL to reduce latency
        # (each operation takes ~95ms network round-trip to remote MongoDB)
        message_task = message_repo.add_message_idempotent(
            session_id=session_id,
            message_id=message_id,
            user_id=user_id,
            role=role,
            content=content,
            tokens=tokens,
        )
        counter_task = session_repo.update_session_counters(
            session_id=session_id,
            role=role,
            content=content,
        )

        # Wait for both to complete
        results = await asyncio.gather(message_task, counter_task, return_exceptions=True)

        # Check results
        message_result = results[0]
        counter_result = results[1]

        if isinstance(message_result, Exception):
            raise message_result
        if isinstance(counter_result, Exception):
            logger.warning("session_counter_update_failed", error=str(counter_result))

        message, created = message_result

        logger.debug(
            "mongo_message_saved",
            session_id=session_id,
            message_id=message_id,
            role=role,
            created=created,
        )

        return True

    except Exception as e:
        logger.error("mongo_message_save_failed", error=str(e), session_id=session_id)
        return False


async def _update_session_title_from_message(
    session_id: str,
    message_content: str,
) -> Optional[str]:
    """Generate and update session title from first message content.

    Returns the generated title.
    """
    session_repo, _ = await _get_mongo_repos()
    if not session_repo:
        return None

    try:
        # Generate title from first 50 chars
        title = message_content[:50].strip()
        if len(message_content) > 50:
            title += "..."

        await session_repo.update_title_from_message(session_id, message_content)
        return title

    except Exception as e:
        logger.error("mongo_title_update_failed", error=str(e), session_id=session_id)
        return None


async def _load_history(
    request: ChatStreamRequest,
    session_service: Any,
) -> Optional[List[Dict[str, str]]]:
    """Load conversation history from Redis, MongoDB, or request."""
    # Try Redis first (fast cache)
    if request.load_history and request.session_id and session_service and session_service.is_available:
        server_history = await session_service.get_history(request.session_id)
        if server_history:
            logger.info(
                "history_loaded_from_redis",
                session_id=request.session_id,
                message_count=len(server_history),
            )
            return server_history

    # Try MongoDB (persistent storage) if Redis miss
    if request.load_history and request.session_id and MONGODB_AVAILABLE:
        _, message_repo = await _get_mongo_repos()
        if message_repo:
            try:
                messages = await message_repo.get_messages(request.session_id, limit=100)
                if messages:
                    mongo_history = [
                        {"role": msg.role, "content": msg.content}
                        for msg in messages
                    ]
                    # Filter orphaned tool messages (tool messages without tool_calls context)
                    # Since MongoDB only stores role/content, tool messages lose their context
                    mongo_history = _ensure_tool_pairs(mongo_history)
                    logger.info(
                        "history_loaded_from_mongodb",
                        session_id=request.session_id,
                        message_count=len(mongo_history),
                    )
                    return mongo_history
            except Exception as e:
                logger.warning("mongodb_history_load_failed", error=str(e))

    # Fall back to request history
    if request.history:
        history = [{"role": msg.role, "content": msg.content} for msg in request.history]
        return _ensure_tool_pairs(history)
    return None


async def _save_message(
    session_service: Any,
    session_id: str,
    role: str,
    content: str,
    user_id: str = "",
    subject: str = "",
) -> None:
    """Save message to session history."""
    if session_service and session_service.is_available and content:
        await session_service.add_message(
            session_id=session_id,
            role=role,
            content=content,
            user_id=user_id,
            subject=subject,
        )
        logger.debug("message_saved", session_id=session_id, role=role)


def _create_background_task(coro, task_name: str = "background_task"):
    """Create a background task with error handling and tracking.

    Args:
        coro: Coroutine to run in background
        task_name: Name for logging purposes

    Returns:
        The created task
    """
    task = asyncio.create_task(coro)
    _background_tasks.add(task)

    def _on_done(t):
        _background_tasks.discard(t)
        if t.cancelled():
            logger.debug(f"background_task_cancelled", task_name=task_name)
        elif t.exception():
            logger.error(
                "background_task_error",
                task_name=task_name,
                error=str(t.exception()),
            )
        else:
            logger.debug(f"background_task_completed", task_name=task_name)

    task.add_done_callback(_on_done)
    return task


async def _save_messages_background(
    session_id: str,
    message_id: str,
    user_id: str,
    role: str,
    content: str,
    tokens: int,
    session_service: Any,
    subject: str = "",
) -> None:
    """Save message to MongoDB and Redis in background.

    This is a fire-and-forget operation for non-blocking saves.
    Errors are logged but don't affect the main flow.
    """
    try:
        # MongoDB first (source of truth)
        mongo_success = await _save_message_to_mongo(
            session_id=session_id,
            message_id=message_id,
            user_id=user_id,
            role=role,
            content=content,
            tokens=tokens,
        )

        # Redis second (cache) - only if MongoDB succeeded
        if mongo_success and session_service and session_service.is_available:
            await _save_message(
                session_service, session_id, role, content, user_id, subject
            )

        logger.debug(
            "background_save_completed",
            session_id=session_id,
            role=role,
            mongo_success=mongo_success,
        )
    except Exception as e:
        logger.error(
            "background_save_failed",
            session_id=session_id,
            role=role,
            error=str(e),
        )


async def _call_with_fallback(
    request: ChatStreamRequest,
    effective_subject: str,
    history_dicts: Optional[List[Dict[str, str]]],
) -> tuple[str, str]:
    """Call orchestrator with fallback to direct agent call."""
    context = {
        "user_id": request.user_id,
        "kb_id": request.kb_id,
        "grade": request.grade,
        "subject": effective_subject or request.subject,
        **(request.metadata or {})
    }

    # DEBUG: Log fallback call start
    logger.debug(
        "[DEBUG] _call_with_fallback START",
        query_preview=request.query[:100] if request.query else "",
        effective_subject=effective_subject,
        context=context,
        history_count=len(history_dicts) if history_dicts else 0,
    )

    try:
        orch_response = await call_orchestrator(
            message=request.query,
            session_id=request.session_id or "default",
            context=context,
            agent=effective_subject if effective_subject else None,
            history=history_dicts
        )
        # DEBUG: Log successful orchestrator response
        logger.debug(
            "[DEBUG] _call_with_fallback SUCCESS via orchestrator",
            response_type=orch_response.response_type,
            response_length=len(orch_response.response),
        )
        return orch_response.response, orch_response.response_type
    except Exception as orch_error:
        logger.warning("orchestrator_failed", error=str(orch_error))
        # DEBUG: Log fallback attempt
        logger.debug(
            "[DEBUG] _call_with_fallback orchestrator FAILED, trying direct agent",
            error=str(orch_error),
            effective_subject=effective_subject,
        )

        if effective_subject:
            try:
                response = await call_agent_directly(
                    subject=effective_subject,
                    query=request.query,
                    session_id=request.session_id or "default",
                    grade=request.grade,
                    history=history_dicts
                )
                # DEBUG: Log successful direct agent call
                logger.debug(
                    "[DEBUG] _call_with_fallback SUCCESS via direct agent",
                    subject=effective_subject,
                    response_length=len(response),
                )
                return response, "chat"
            except Exception as agent_error:
                # DEBUG: Log direct agent failure
                logger.debug(
                    "[DEBUG] _call_with_fallback direct agent FAILED",
                    subject=effective_subject,
                    error=str(agent_error),
                )
                pass

        # DEBUG: Log final fallback
        logger.debug("[DEBUG] _call_with_fallback returning ERROR response")
        return f"Xin lỗi, hệ thống đang gặp sự cố. Vui lòng thử lại sau.", "chat"


def _detect_content_subtype(content_data: Dict[str, Any]) -> str:
    """Detect content subtype from MCP tool response."""
    mcp_type = content_data.get("type", "")

    if mcp_type == "btth":
        return "practice"
    elif mcp_type == "lt":
        return "theory"
    elif mcp_type == "scorm" or content_data.get("lms_data"):
        return "scorm"
    elif content_data.get("pdf_url"):
        pdf_url = content_data.get("pdf_url", "")
        if "/TH/" in pdf_url or "/th/" in pdf_url:
            return "practice"
        return "theory"
    return "unknown"


def _prepare_content_for_frontend(content_data: Dict[str, Any], content_subtype: str) -> Dict[str, Any]:
    """
    Prepare content data for frontend consumption.

    For practice content, flatten the nested structure:
    Backend returns: {"found": True, "data": {"lessons": [...]}, "type": "btth", "pdf_url": "..."}
    Frontend expects: {"lessons": [...], "pdf_url": "...", "page_number": 1}

    For other content types, return as-is.
    """
    if content_subtype == "practice" and content_data.get("found", False):
        # Flatten practice data for frontend
        lesson_data = content_data.get("data", {})
        return {
            **lesson_data,  # Contains "lessons" array
            "pdf_url": content_data.get("pdf_url"),
            "page_number": content_data.get("page_number", 1),
            "found": True,
        }
    return content_data


async def _emit_streaming_tokens(
    response_text: str,
    chunk_size: int = 50,
) -> AsyncGenerator[tuple[str, int, int], None]:
    """Emit streaming token events."""
    token_index = 0
    total_tokens = 0

    # Get configurable delay (Task 2.2.1)
    perf_config = get_performance_config()
    delay_ms = perf_config.sse_chunk_delay_ms if not perf_config.feature_fast_streaming_enabled else 0

    for i in range(0, len(response_text), chunk_size):
        chunk = response_text[i:i + chunk_size]
        yield format_sse_event("token", {"content": chunk, "index": token_index}), token_index, len(chunk.split())
        token_index += 1
        total_tokens += len(chunk.split())
        # Configurable delay - 0 by default for fast streaming (Task 2.2.1)
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000)


async def event_generator(
    request: ChatStreamRequest,
    session_created: bool = False,
    generated_title: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Generate SSE events for streaming response.

    Uses HTTP calls to orchestrator or agents directly.
    Supports stateful session management via SessionService.
    Persists messages to MongoDB for long-term storage.

    Args:
        request: Chat stream request
        session_created: Whether a new session was just created
        generated_title: Title generated from first message (for new sessions)

    Yields:
        SSE formatted events
    """
    start_time = time.time()
    total_tokens = 0
    finish_reason = "stop"
    user_message_id = request.message_id or str(uuid.uuid4())
    assistant_message_id = str(uuid.uuid4())

    # Infer subject from session_id if not provided
    effective_subject = infer_subject_from_session_id(request.session_id, request.subject)

    # DEBUG: Log event generator start
    logger.debug(
        "[DEBUG] event_generator START",
        session_id=request.session_id,
        session_created=session_created,
        message_id=user_message_id,
        query_preview=request.query[:100] if request.query else "",
        provided_subject=request.subject,
        effective_subject=effective_subject,
        user_id=request.user_id,
        kb_id=request.kb_id,
        grade=request.grade,
        load_history=request.load_history,
        save_history=request.save_history,
    )

    try:
        # Emit session event if new session was created
        if session_created:
            logger.debug("[DEBUG] Emitting session event", session_id=request.session_id, title=generated_title)
            yield format_sse_event("session", {
                "sessionId": request.session_id,
                "title": generated_title or "Cuộc trò chuyện mới",
                "created": True,
            })

        # Initialize session service for stateful mode
        session_service = None
        if request.load_history or request.save_history:
            session_service = await get_session_service()
            logger.debug(
                "[DEBUG] Session service initialized",
                is_available=session_service.is_available if session_service else False,
            )

        # Load history using helper function
        history_dicts = await _load_history(request, session_service)
        rlog("debug",
            "history_loaded",
            history_count=len(history_dicts) if history_dicts else 0,
        )

        rlog("info",
            "stream_started",
            session_id=request.session_id,
            subject=effective_subject or request.subject,
            query_length=len(request.query),
            history_count=len(history_dicts) if history_dicts else 0,
        )

        # Save user message in BACKGROUND (non-blocking) - don't wait before calling orchestrator
        if request.save_history and request.session_id:
            _create_background_task(
                _save_messages_background(
                    session_id=request.session_id,
                    message_id=user_message_id,
                    user_id=request.user_id,
                    role="user",
                    content=request.query,
                    tokens=0,
                    session_service=session_service,
                    subject=effective_subject or request.subject,
                ),
                task_name=f"save_user_message_{request.session_id}",
            )
            rlog("debug",
                "user_message_save_background",
                session_id=request.session_id,
            )

        # Check if true streaming is enabled
        perf_config = get_performance_config()
        use_true_streaming = perf_config.feature_true_streaming_enabled

        rlog("debug",
            "calling_orchestrator",
            use_true_streaming=use_true_streaming,
        )
        orch_start = time.time()

        token_index = 0
        response_text = ""  # Accumulated response for saving

        if use_true_streaming:
            # ============================================
            # TRUE STREAMING - tokens streamed directly from LLM
            # ============================================
            logger.debug("[DEBUG] Using TRUE streaming mode")

            context = {
                "user_id": request.user_id,
                "kb_id": request.kb_id,
                "grade": request.grade,
                "subject": effective_subject or request.subject,
                **(request.metadata or {})
            }

            async for event in call_orchestrator_stream(
                message=request.query,
                session_id=request.session_id or "default",
                context=context,
                agent=effective_subject if effective_subject else None,
                history=history_dicts,
            ):
                event_type = event.get("type", "")

                if event_type == "token":
                    # Forward token event
                    token_content = event.get("content", "")
                    response_text += token_content
                    yield format_sse_event("token", {
                        "content": token_content,
                        "index": event.get("index", token_index),
                    })
                    token_index += 1
                    total_tokens += len(token_content.split())

                elif event_type == "content":
                    # Content from MCP tools
                    response_text = event.get("content", "")
                    try:
                        content_data = json.loads(response_text)
                        content_subtype = _detect_content_subtype(content_data)
                        # Prepare data for frontend (flatten practice data)
                        frontend_data = _prepare_content_for_frontend(content_data, content_subtype)
                        yield format_sse_event("content", {
                            "content_type": content_subtype,
                            "data": frontend_data
                        })

                        # If content not found but has reply message, also emit as token for chat display
                        # This ensures the user sees the message in the chat box
                        reply_text = content_data.get("reply", "")
                        if not content_data.get("found", True) and reply_text:
                            # Emit reply as token event for frontend chat display
                            yield format_sse_event("token", {
                                "content": reply_text,
                                "index": 0,
                            })
                            response_text = reply_text  # Use reply for history saving
                            total_tokens = len(reply_text.split())
                        else:
                            total_tokens = 1
                    except json.JSONDecodeError:
                        yield format_sse_event("token", {
                            "content": response_text,
                            "index": 0,
                        })
                        total_tokens = len(response_text.split())

                elif event_type == "done":
                    # Done event from orchestrator - we'll send our own
                    break

                elif event_type == "error":
                    # Error from orchestrator - wrap with user-friendly message
                    raw_error = event.get("error", "Unknown error")
                    friendly_error = _get_user_friendly_error(Exception(raw_error))
                    yield format_sse_event("error", {
                        "error": friendly_error,
                        "code": "OrchestratorError",
                        "sessionId": request.session_id,
                    })
                    return

            orch_duration_ms = (time.time() - orch_start) * 1000
            logger.debug(
                "[DEBUG] TRUE streaming completed",
                tokens=token_index,
                response_length=len(response_text),
                duration_ms=round(orch_duration_ms, 2),
            )

        else:
            # ============================================
            # FAKE STREAMING - wait for full response, then chunk (legacy)
            # ============================================
            logger.debug("[DEBUG] Using FAKE streaming mode (legacy)")

            # Call orchestrator with fallback
            response_text, response_type = await _call_with_fallback(
                request, effective_subject, history_dicts
            )

            orch_duration_ms = (time.time() - orch_start) * 1000

            # DEBUG: Log response received
            logger.debug(
                "[DEBUG] Response received from orchestrator/agent",
                response_type=response_type,
                response_length=len(response_text) if response_text else 0,
                response_preview=response_text[:300] if response_text else "",
                duration_ms=round(orch_duration_ms, 2),
            )

            # SSE Event Emission based on response_type
            logger.debug(
                "[DEBUG] Starting SSE emission",
                response_type=response_type,
                has_response=bool(response_text),
            )

            if response_text:
                if response_type == "content":
                    # Content response from MCP tools (theory/practice/scorm)
                    try:
                        content_data = json.loads(response_text)
                        content_subtype = _detect_content_subtype(content_data)
                        # Prepare data for frontend (flatten practice data)
                        frontend_data = _prepare_content_for_frontend(content_data, content_subtype)
                        logger.debug(
                            "[DEBUG] Emitting content event",
                            content_subtype=content_subtype,
                        )
                        yield format_sse_event("content", {
                            "content_type": content_subtype,
                            "data": frontend_data
                        })

                        # If content not found but has reply message, also emit as token for chat display
                        # This ensures the user sees the message in the chat box
                        reply_text = content_data.get("reply", "")
                        if not content_data.get("found", True) and reply_text:
                            # Emit reply as token event for frontend chat display
                            yield format_sse_event("token", {
                                "content": reply_text,
                                "index": 0,
                            })
                            response_text = reply_text  # Use reply for history saving
                            total_tokens = len(reply_text.split())
                        else:
                            total_tokens = 1
                    except json.JSONDecodeError as e:
                        logger.debug(
                            "[DEBUG] Content JSON decode failed, falling back to chat",
                            error=str(e),
                        )
                        response_type = "chat"

                if response_type == "exit":
                    # Exit intent - extract reply and display as chat message
                    try:
                        exit_data = json.loads(response_text)
                        response_text = exit_data.get("reply", response_text)
                    except json.JSONDecodeError:
                        pass  # Use original response_text if not JSON
                    response_type = "chat"  # Treat as chat message

                if response_type in ("chat", "qa_bank"):
                    # Stream response in chunks
                    chunk_size = 50
                    extra_data = {"qa_bank": True} if response_type == "qa_bank" else {}
                    total_chunks = (len(response_text) + chunk_size - 1) // chunk_size

                    logger.debug(
                        "[DEBUG] Streaming chat response",
                        response_type=response_type,
                        total_length=len(response_text),
                        total_chunks=total_chunks,
                    )

                    delay_ms = perf_config.sse_chunk_delay_ms if not perf_config.feature_fast_streaming_enabled else 0

                    for i in range(0, len(response_text), chunk_size):
                        chunk = response_text[i:i + chunk_size]
                        yield format_sse_event("token", {
                            "content": chunk,
                            "index": token_index,
                            **extra_data
                        })
                        token_index += 1
                        total_tokens += len(chunk.split())
                        if delay_ms > 0:
                            await asyncio.sleep(delay_ms / 1000)
            else:
                logger.debug("[DEBUG] No response, emitting error message")
                yield format_sse_event("token", {
                    "content": "Không có phản hồi từ hệ thống.",
                    "index": 0
                })
                total_tokens = 5

        # Send done event
        latency_ms = (time.time() - start_time) * 1000
        logger.debug(
            "[DEBUG] Emitting done event",
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            latency_ms=round(latency_ms, 2),
        )
        yield format_sse_event("done", {
            "totalTokens": total_tokens,
            "finishReason": finish_reason,
            "latencyMs": round(latency_ms, 2),
            "sessionId": request.session_id,
            "messageId": assistant_message_id,
        })

        rlog("info",
            "stream_completed",
            session_id=request.session_id,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2)
        )

        # Save assistant message in BACKGROUND (after streaming is complete)
        # This ensures the done event is sent immediately without waiting for MongoDB
        if request.save_history and request.session_id and response_text:
            _create_background_task(
                _save_messages_background(
                    session_id=request.session_id,
                    message_id=assistant_message_id,
                    user_id=request.user_id,
                    role="assistant",
                    content=response_text,
                    tokens=total_tokens,
                    session_service=session_service,
                    subject=effective_subject or request.subject,
                ),
                task_name=f"save_assistant_message_{request.session_id}",
            )
            rlog("debug",
                "assistant_message_save_background",
                session_id=request.session_id,
            )

    except asyncio.CancelledError:
        # Client disconnected
        rlog("info", "stream_cancelled", session_id=request.session_id)
        finish_reason = "cancelled"
        yield format_sse_event("done", {
            "totalTokens": total_tokens,
            "finishReason": finish_reason,
            "latencyMs": (time.time() - start_time) * 1000,
            "sessionId": request.session_id,
            "messageId": assistant_message_id,
        })

    except Exception as e:
        rlog("error", "stream_error", error=str(e), session_id=request.session_id)
        yield format_sse_event("error", {
            "error": _get_user_friendly_error(e),
            "code": type(e).__name__,
            "sessionId": request.session_id,
        })


@router.post("/stream")
async def chat_stream(request: ChatStreamRequest, req: Request):
    """
    Stream chat response using Server-Sent Events.

    This endpoint streams the AI response token by token using SSE format.
    For MCP content tools (theory/practice/scorm), returns full JSON in single event.

    Session handling:
    - If session_id is empty/not provided: auto-generates a new session
    - If session_id is provided but doesn't exist: returns 404 error

    Event types:
    - session: Contains session_id (sent first when new session is created)
    - content: Full JSON from MCP tools (theory/practice/scorm) - single event
    - token: Contains response content chunk for streaming chat responses
    - done: Stream completed successfully (includes session_id)
    - error: An error occurred

    Headers:
    - Content-Type: text/event-stream
    - Cache-Control: no-cache
    - Connection: keep-alive
    - X-Request-ID: Unique request identifier for tracing

    Example events for streaming chat:
    ```
    event: session
    data: {"session_id": "abc123-def456"}

    event: token
    data: {"content": "Xin", "index": 0}

    event: token
    data: {"content": " chào!", "index": 1}

    event: done
    data: {"total_tokens": 2, "finish_reason": "stop", "latency_ms": 150.5, "session_id": "abc123-def456"}
    ```

    Example event for MCP content:
    ```
    event: content
    data: {"content_type": "theory", "data": {"found": true, "pdf_url": "...", "pages": [...]}}

    event: done
    data: {"total_tokens": 1, "finish_reason": "stop", "latency_ms": 250.0, "session_id": "abc123-def456"}
    ```
    """
    # ============================================
    # REQUEST ID TRACKING
    # ============================================
    request_id = generate_request_id()
    _current_request_id.set(request_id)
    _request_start_time.set(time.time())

    rlog("info", f"========== NEW REQUEST ==========")
    rlog("debug",
        "[DEBUG] ========== CHAT STREAM REQUEST ==========",
        query=request.query,
        query_length=len(request.query),
        session_id=request.session_id or "(empty)",
        user_id=request.user_id or "(empty)",
        subject=request.subject or "(empty)",
        kb_id=request.kb_id,
        grade=request.grade,
        history_count=len(request.history) if request.history else 0,
        load_history=request.load_history,
        save_history=request.save_history,
        metadata_keys=list(request.metadata.keys()) if request.metadata else [],
    )

    # Validate request
    if not request.query.strip():
        logger.debug("[DEBUG] Empty query, returning 400")
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Session handling
    session_service = await get_session_service()
    session_created = False
    rlog("debug",
        "session_service_status",
        is_available=session_service.is_available if session_service else False,
    )

    generated_title = None  # Title generated for new sessions

    if not request.session_id or not request.session_id.strip():
        # Case 1: No session_id provided - auto-generate new session
        effective_subject = infer_subject_from_session_id("", request.subject)

        # Generate title from first 50 chars of message
        generated_title = request.query[:50].strip()
        if len(request.query) > 50:
            generated_title += "..."

        # Create session in MongoDB first (for persistence)
        mongo_session_id = await _create_mongo_session(
            user_id=request.user_id,
            subject=effective_subject or request.subject,
            title=generated_title,
            grade=request.grade,
        )

        # Use MongoDB session_id if available, otherwise generate UUID
        new_session_id = mongo_session_id or str(uuid.uuid4())
        request.session_id = new_session_id
        session_created = True

        rlog("debug",
            "session_auto_generating",
            new_session_id=new_session_id,
            mongo_created=mongo_session_id is not None,
            title=generated_title,
        )

        # Also create in Redis for fast access
        if session_service.is_available:
            await session_service.get_or_create_session(
                session_id=new_session_id,
                user_id=request.user_id,
                subject=effective_subject or request.subject,
            )

        rlog("info",
            "session_auto_created",
            session_id=new_session_id,
            user_id=request.user_id,
            title=generated_title,
        )
    else:
        # Case 2: session_id provided - validate it exists
        rlog("debug",
            "session_validating",
            session_id=request.session_id,
        )
        exists_in_redis = False
        exists_in_mongo = False

        # Check Redis first (fast cache)
        if session_service.is_available:
            exists_in_redis = await session_service.session_exists(request.session_id)

        # If not in Redis, check MongoDB (persistent storage) as fallback
        if not exists_in_redis and MONGODB_AVAILABLE:
            session_repo, _ = await _get_mongo_repos()
            if session_repo:
                try:
                    mongo_session = await session_repo.get_session(request.session_id)
                    if mongo_session and mongo_session.status == "active":
                        exists_in_mongo = True
                        # Sync to Redis for subsequent requests
                        if session_service.is_available:
                            await session_service.get_or_create_session(
                                session_id=request.session_id,
                                user_id=mongo_session.user_id,
                                subject=mongo_session.subject,
                            )
                            rlog("info",
                                "session_synced_to_redis",
                                session_id=request.session_id,
                                user_id=mongo_session.user_id,
                            )
                except Exception as e:
                    rlog("warning", "mongodb_session_check_failed", error=str(e))

        if not exists_in_redis and not exists_in_mongo:
            rlog("warning",
                "session_not_found",
                session_id=request.session_id,
            )
            raise HTTPException(
                status_code=404,
                detail=f"Session '{request.session_id}' not found. Omit session_id to create a new session."
            )

    rlog("info",
        "chat_stream_request",
        session_id=request.session_id,
        subject=request.subject,
        user_id=request.user_id,
        session_created=session_created,
    )

    return StreamingResponse(
        event_generator(request, session_created=session_created, generated_title=generated_title),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
            "Access-Control-Allow-Origin": "*",
            REQUEST_ID_HEADER: request_id,  # Request ID for tracing
        }
    )


@router.get("/stream/health")
async def stream_health():
    """Health check for streaming endpoint"""
    return {
        "status": "healthy",
        "endpoint": "/api/chat/stream",
        "protocol": "SSE"
    }


# ============================================
# Session History Management Endpoints
# ============================================

class HistoryResponse(BaseModel):
    """Response schema for history endpoint"""
    session_id: str
    messages: List[Dict[str, str]]
    message_count: int


class SessionInfoResponse(BaseModel):
    """Response schema for session info"""
    session_id: str
    user_id: Optional[str]
    subject: Optional[str]
    message_count: int
    created_at: Optional[str]
    last_message_at: Optional[str]


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_chat_history(
    session_id: str,
    limit: Optional[int] = None,
):
    """
    Get conversation history for a session.

    Args:
        session_id: Session identifier
        limit: Maximum messages to return (default: all)

    Returns:
        HistoryResponse with messages
    """
    session_service = await get_session_service()

    if not session_service.is_available:
        raise HTTPException(
            status_code=503,
            detail="Session service unavailable"
        )

    messages = await session_service.get_history(session_id, limit=limit)

    return HistoryResponse(
        session_id=session_id,
        messages=messages,
        message_count=len(messages),
    )


@router.get("/session/{session_id}", response_model=SessionInfoResponse)
async def get_session_info(session_id: str):
    """
    Get session information.

    Args:
        session_id: Session identifier

    Returns:
        SessionInfoResponse
    """
    session_service = await get_session_service()

    if not session_service.is_available:
        raise HTTPException(
            status_code=503,
            detail="Session service unavailable"
        )

    info = await session_service.get_session_info(session_id)

    if not info:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found"
        )

    return SessionInfoResponse(
        session_id=info.session_id,
        user_id=info.user_id,
        subject=info.subject,
        message_count=info.message_count,
        created_at=info.created_at,
        last_message_at=info.last_message_at,
    )


@router.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    """
    Clear all messages in a session.

    Args:
        session_id: Session identifier

    Returns:
        Success message
    """
    session_service = await get_session_service()

    if not session_service.is_available:
        raise HTTPException(
            status_code=503,
            detail="Session service unavailable"
        )

    success = await session_service.clear_session(session_id)

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Failed to clear session"
        )

    return {
        "status": "success",
        "message": f"Session {session_id} cleared",
    }


@router.post("/history/{session_id}/extend")
async def extend_session_ttl(
    session_id: str,
    ttl: Optional[int] = None,
):
    """
    Extend session TTL.

    Args:
        session_id: Session identifier
        ttl: New TTL in seconds (default: use config)

    Returns:
        Success message
    """
    session_service = await get_session_service()

    if not session_service.is_available:
        raise HTTPException(
            status_code=503,
            detail="Session service unavailable"
        )

    success = await session_service.extend_session(session_id, ttl)

    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found"
        )

    return {
        "status": "success",
        "message": f"Session {session_id} TTL extended",
    }
