"""FastAPI application for Orchestrator."""

import asyncio
import logging
import time
import uuid
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager
from enum import Enum

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, Field

from orchestrator import __version__

# ============================================
# REQUEST ID MIDDLEWARE
# ============================================

REQUEST_ID_HEADER = "X-Request-ID"


def generate_request_id() -> str:
    """Generate unique request ID: req_{timestamp_ms}_{short_uuid}"""
    timestamp_ms = int(time.time() * 1000)
    short_uuid = uuid.uuid4().hex[:8]
    return f"req_{timestamp_ms}_{short_uuid}"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Middleware to propagate or create request ID for tracing.

    If X-Request-ID is present in incoming headers (from app/chat_stream.py),
    use that ID to maintain tracing across services. Otherwise generate a new one.
    """

    async def dispatch(self, request: Request, call_next):
        # Use existing request ID from header or generate new one
        request_id = request.headers.get(REQUEST_ID_HEADER)
        if not request_id:
            request_id = generate_request_id()

        start_time = time.time()

        # Store in request state for access in endpoints
        request.state.request_id = request_id
        request.state.start_time = start_time

        # Log request start with source indicator
        source = "propagated" if REQUEST_ID_HEADER in request.headers else "generated"
        logger.info(
            f"[{request_id}] REQUEST START ({source}) | "
            f"method={request.method} path={request.url.path} "
            f"client={request.client.host if request.client else 'unknown'}"
        )

        # Process request
        response = await call_next(request)

        # Calculate elapsed time
        elapsed_ms = (time.time() - start_time) * 1000

        # Add request ID to response header
        response.headers[REQUEST_ID_HEADER] = request_id

        # Log request end
        logger.info(
            f"[{request_id}] REQUEST END | "
            f"status={response.status_code} elapsed={elapsed_ms:.0f}ms"
        )

        return response


from orchestrator.coordinator import Orchestrator
from orchestrator.config import get_default_config, AgentEndpoint, get_agent_endpoints, OrchestratorConfig
from orchestrator.parallel import ParallelStrategy, SubTask
from orchestrator.reflection import ReflectionStrategy
from orchestrator.planning import PlanningStrategy, Plan, PlanStep, StepStatus

logging.basicConfig(level=logging.INFO)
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


class HealthCheckFilter(logging.Filter):
    """Filter out health check endpoint logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True


# Filter out health check logs from uvicorn access logs
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

# Global orchestrator instance (initialized in lifespan)
_orchestrator: Optional[Orchestrator] = None
_orchestrator_lock: asyncio.Lock = asyncio.Lock()


def get_orchestrator() -> Orchestrator:
    """
    Dependency to get orchestrator instance.

    Raises HTTPException 503 if not initialized.

    Usage:
        @app.get("/endpoint")
        async def endpoint(orch: Orchestrator = Depends(get_orchestrator)):
            return await orch.process(...)
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Orchestrator not initialized"
        )
    return _orchestrator


async def reset_orchestrator() -> None:
    """
    Reset the orchestrator for test isolation.

    This stops the current orchestrator and resets the global state.
    """
    global _orchestrator
    async with _orchestrator_lock:
        if _orchestrator is not None:
            try:
                await _orchestrator.stop()
            except Exception:
                pass
            _orchestrator = None
            logger.debug("orchestrator_reset")


class ChatMessage(BaseModel):
    """Chat message for history."""

    role: str = Field(..., description="Message role: user or assistant")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat request."""

    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID")
    context: Optional[Dict[str, Any]] = Field(None, description="Context")
    agent: Optional[str] = Field(None, description="Force specific agent")
    history: Optional[List[ChatMessage]] = Field(None, description="Conversation history")


class ChatResponse(BaseModel):
    """Chat response."""

    response: str
    session_id: Optional[str] = None
    agent: str
    confidence: float
    response_type: str = "chat"  # "chat" for streaming, "content" for MCP tools (theory/practice/scorm)


class AgentInfo(BaseModel):
    """Agent information."""

    name: str
    url: str
    healthy: bool
    description: str = ""
    capabilities: List[str] = []


class HealthResponse(BaseModel):
    """Health response."""

    status: str
    version: str
    agents: Dict[str, bool]


class ParallelStrategyEnum(str, Enum):
    """Parallel execution strategies."""

    SECTIONING = "sectioning"
    VOTING = "voting"
    FANOUT = "fanout"


class SubTaskRequest(BaseModel):
    """Subtask for parallel execution."""

    agent_name: str
    message: str
    context: Optional[Dict[str, Any]] = None


class ParallelRequest(BaseModel):
    """Parallel processing request."""

    message: str = Field(..., description="User message")
    strategy: ParallelStrategyEnum = Field(..., description="Parallel strategy")
    session_id: Optional[str] = Field(None, description="Session ID")
    context: Optional[Dict[str, Any]] = Field(None, description="Context")
    # Strategy-specific options
    subtasks: Optional[List[SubTaskRequest]] = Field(None, description="Subtasks for sectioning")
    agent_names: Optional[List[str]] = Field(None, description="Agents for voting")
    agent_filter: Optional[List[str]] = Field(None, description="Agents for fanout")


class AgentResponseInfo(BaseModel):
    """Agent response info in parallel result."""

    agent_name: str
    response: str
    success: bool
    error: Optional[str] = None
    confidence: float = 1.0


class ParallelResponse(BaseModel):
    """Parallel processing response."""

    strategy: str
    responses: List[AgentResponseInfo]
    merged_response: Optional[str] = None
    selected_agent: Optional[str] = None
    execution_time: float = 0.0


# ============================================
# REFLECTION MODELS
# ============================================

class ReflectionStrategyEnum(str, Enum):
    """Reflection strategies."""

    SELF = "self"
    CRITIC = "critic"
    ITERATIVE = "iterative"


class CritiqueInfo(BaseModel):
    """Critique information."""

    score: float
    issues: List[str] = []
    suggestions: List[str] = []
    is_acceptable: bool = False
    reasoning: str = ""


class ReflectionRequest(BaseModel):
    """Reflection request."""

    query: str = Field(..., description="Original query")
    response: str = Field(..., description="Response to reflect on")
    strategy: ReflectionStrategyEnum = Field(
        default=ReflectionStrategyEnum.SELF,
        description="Reflection strategy"
    )
    context: Optional[Dict[str, Any]] = Field(None, description="Context")
    domain: Optional[str] = Field(None, description="Domain for critic (code, education, writing)")


class ReflectionResponse(BaseModel):
    """Reflection response."""

    original_response: str
    final_response: str
    critiques: List[CritiqueInfo]
    iterations: int
    improved: bool
    strategy: str


class ChatWithReflectionRequest(BaseModel):
    """Chat with reflection request."""

    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID")
    context: Optional[Dict[str, Any]] = Field(None, description="Context")
    agent: Optional[str] = Field(None, description="Force specific agent")
    reflection_strategy: ReflectionStrategyEnum = Field(
        default=ReflectionStrategyEnum.SELF,
        description="Reflection strategy"
    )
    domain: Optional[str] = Field(None, description="Domain for critic")


class ChatWithReflectionResponse(BaseModel):
    """Chat with reflection response."""

    response: str
    session_id: Optional[str] = None
    agent: str
    confidence: float
    reflection: ReflectionResponse


# ============================================
# PLANNING MODELS
# ============================================

class PlanningStrategyEnum(str, Enum):
    """Planning strategies."""

    STATIC = "static"
    DYNAMIC = "dynamic"
    REACT = "react"


class PlanStepInfo(BaseModel):
    """Plan step information."""

    id: str
    description: str
    agent: Optional[str] = None
    action: Optional[str] = None
    dependencies: List[str] = []
    status: str = "pending"
    result: Optional[str] = None
    error: Optional[str] = None
    can_parallelize: bool = False


class PlanInfo(BaseModel):
    """Plan information."""

    id: str
    goal: str
    steps: List[PlanStepInfo]
    strategy: str
    status: str


class PlanRequest(BaseModel):
    """Planning request."""

    goal: str = Field(..., description="Goal to achieve")
    strategy: PlanningStrategyEnum = Field(
        default=PlanningStrategyEnum.STATIC,
        description="Planning strategy"
    )
    context: Optional[Dict[str, Any]] = Field(None, description="Context")
    execute: bool = Field(default=True, description="Execute plan immediately")


class PlanningResponse(BaseModel):
    """Planning response."""

    plan: PlanInfo
    final_result: Optional[str] = None
    success: bool
    total_steps: int
    completed_steps: int
    failed_steps: int
    execution_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan."""
    global _orchestrator

    # Apply filter to uvicorn.access logger (must be done after uvicorn starts)
    logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

    logger.info("Starting Orchestrator...")

    # Build config from environment (already uses AgentEndpointsConfig internally)
    config = get_default_config()

    # Initialize LLM for routing (optional)
    llm = None
    try:
        from llm_core import LLMCore, get_llm_config

        llm_config = get_llm_config()
        if llm_config.api_key:
            llm = LLMCore(llm_config)
            await llm.initialize()
            logger.info(f"LLM routing enabled: {llm_config.provider}/{llm_config.model}")
    except Exception as e:
        logger.warning(f"LLM routing disabled: {e}")

    _orchestrator = Orchestrator(config, llm)
    await _orchestrator.start()

    logger.info("Orchestrator started")

    yield

    logger.info("Stopping Orchestrator...")
    if _orchestrator:
        await _orchestrator.stop()


app = FastAPI(
    title="Multi-Agent Orchestrator",
    description="Routes and coordinates specialized AI agents",
    version=__version__,
    lifespan=lifespan,
)

# Request ID middleware for tracing
app.add_middleware(RequestIDMiddleware)
logger.info("RequestIDMiddleware added for request tracing")

# CORS middleware - use configured origins from environment
_cors_config = OrchestratorConfig()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_config.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
logger.info(f"CORS configured with origins: {_cors_config.get_cors_origins()}")


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    agents = _orchestrator.get_agents()
    return HealthResponse(
        status="healthy" if any(a.healthy for a in agents) else "degraded",
        version=__version__,
        agents={a.name: a.healthy for a in agents},
    )


@app.get("/agents", response_model=List[AgentInfo])
async def list_agents():
    """List all agents."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    agents = _orchestrator.get_agents()
    return [
        AgentInfo(
            name=a.name,
            url=a.url,
            healthy=a.healthy,
            description=a.metadata.get("description", ""),
            capabilities=a.metadata.get("capabilities", []),
        )
        for a in agents
    ]


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request):
    """Process chat message."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    # Set request context for tracing (propagate from middleware)
    from orchestrator.request_context import set_request_context, clear_request_context
    request_id = getattr(http_request.state, "request_id", None)
    set_request_context(
        request_id=request_id,
        session_id=request.session_id,
        message=request.message,
    )

    try:
        # Convert history to list of dicts
        history_dicts = [
            {"role": msg.role, "content": msg.content}
            for msg in request.history
        ] if request.history else None

        # Collect response - process() handles routing internally
        # If request.agent is specified, it will be used directly (skip routing)
        # If not specified, process() will route automatically
        response_text = ""
        async for chunk in _orchestrator.process(
            message=request.message,
            session_id=request.session_id or "default",
            context=request.context,
            history=history_dicts,
            agent=request.agent,  # None = auto-route, specified = use directly
        ):
            response_text += chunk

        # Get actual routing info from process()
        routing_info = _orchestrator.get_last_routing()

        return ChatResponse(
            response=response_text,
            session_id=request.session_id,
            agent=routing_info.get("agent", "unknown"),
            confidence=routing_info.get("confidence", 0.0),
            response_type=routing_info.get("response_type", "chat"),
        )

    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))
    finally:
        clear_request_context()


@app.post("/route")
async def route_message(request: ChatRequest):
    """Route message to best agent (without executing)."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    agent_name, confidence, extracted_params = await _orchestrator.route(
        request.message,
        request.context,
    )

    return {
        "agent": agent_name,
        "confidence": confidence,
        "extracted_params": extracted_params,
    }


# ============================================
# STREAMING ENDPOINT - True End-to-End Streaming
# ============================================

import json


async def _stream_generator(request: ChatRequest, request_id: Optional[str] = None):
    """Generate SSE events from orchestrator stream.

    Yields Server-Sent Events with tokens as they're generated from agent LLM.
    """
    # Set request context for tracing
    from orchestrator.request_context import set_request_context, clear_request_context
    set_request_context(
        request_id=request_id,
        session_id=request.session_id,
        message=request.message,
    )

    try:
        # Convert history to list of dicts
        history_dicts = [
            {"role": msg.role, "content": msg.content}
            for msg in request.history
        ] if request.history else None

        async for event in _orchestrator.process_stream(
            message=request.message,
            session_id=request.session_id or "default",
            context=request.context,
            history=history_dicts,
            agent=request.agent,
        ):
            # Forward event as SSE
            event_json = json.dumps(event, ensure_ascii=False)
            yield f"data: {event_json}\n\n"

            # Stop on done or error
            if event.get("type") in ("done", "error"):
                break

    except Exception as e:
        logger.error(f"Stream error: {e}", exc_info=True)
        error_msg = _get_user_friendly_error(e)
        error_event = json.dumps({"type": "error", "error": error_msg}, ensure_ascii=False)
        yield f"data: {error_event}\n\n"
    finally:
        clear_request_context()


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest, http_request: Request):
    """Stream chat response using Server-Sent Events.

    Returns SSE stream with tokens as they're generated from agent's LLM.
    Reduces TTFB from ~3-6s (fake streaming) to ~100ms (true streaming).

    Event types:
    - token: {"type": "token", "content": "...", "index": N}
    - content: {"type": "content", "content": "..."}  (for MCP content)
    - done: {"type": "done", "tokens": N, "elapsed_ms": ...}
    - error: {"type": "error", "error": "..."}
    """
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    # Get request ID from middleware state
    request_id = getattr(http_request.state, "request_id", None)

    return StreamingResponse(
        _stream_generator(request, request_id=request_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            REQUEST_ID_HEADER: request_id or "",  # Include in response headers
        }
    )


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Multi-Agent Orchestrator",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "agents": "/agents",
        "parallel": "/chat/parallel",
        "reflection": "/chat/reflect",
        "planning": "/plan",
    }


# ============================================
# PARALLEL PROCESSING ENDPOINTS
# ============================================

@app.post("/chat/parallel", response_model=ParallelResponse)
async def chat_parallel(request: ParallelRequest):
    """Process message using parallel strategy.

    Strategies:
    - **sectioning**: Split task to multiple agents, merge results
    - **voting**: Multiple agents answer, select best
    - **fanout**: Broadcast to all agents, merge results
    """
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        # Convert subtasks if provided
        subtasks = None
        if request.subtasks:
            subtasks = [
                SubTask(
                    agent_name=st.agent_name,
                    message=st.message,
                    context=st.context,
                )
                for st in request.subtasks
            ]

        # Execute parallel strategy
        strategy = ParallelStrategy(request.strategy.value)
        result = await _orchestrator.process_parallel(
            message=request.message,
            strategy=strategy,
            session_id=request.session_id or "parallel",
            context=request.context,
            subtasks=subtasks,
            agent_names=request.agent_names,
            agent_filter=request.agent_filter,
        )

        # Convert to response
        return ParallelResponse(
            strategy=result.strategy.value,
            responses=[
                AgentResponseInfo(
                    agent_name=r.agent_name,
                    response=r.response,
                    success=r.success,
                    error=r.error,
                    confidence=r.confidence,
                )
                for r in result.responses
            ],
            merged_response=result.merged_response,
            selected_agent=result.selected_agent,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"Parallel processing error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/chat/sectioning", response_model=ParallelResponse)
async def chat_sectioning(request: ChatRequest):
    """Process using sectioning pattern - auto-decompose and distribute."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.process_sectioning(
            message=request.message,
            session_id=request.session_id or "sectioning",
            context=request.context,
        )

        return ParallelResponse(
            strategy=result.strategy.value,
            responses=[
                AgentResponseInfo(
                    agent_name=r.agent_name,
                    response=r.response,
                    success=r.success,
                    error=r.error,
                    confidence=r.confidence,
                )
                for r in result.responses
            ],
            merged_response=result.merged_response,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"Sectioning error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/chat/voting", response_model=ParallelResponse)
async def chat_voting(request: ChatRequest):
    """Process using voting pattern - multiple agents, select best."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.process_voting(
            message=request.message,
            session_id=request.session_id or "voting",
            context=request.context,
        )

        return ParallelResponse(
            strategy=result.strategy.value,
            responses=[
                AgentResponseInfo(
                    agent_name=r.agent_name,
                    response=r.response,
                    success=r.success,
                    error=r.error,
                    confidence=r.confidence,
                )
                for r in result.responses
            ],
            merged_response=result.merged_response,
            selected_agent=result.selected_agent,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"Voting error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/chat/fanout", response_model=ParallelResponse)
async def chat_fanout(request: ChatRequest):
    """Process using fanout pattern - broadcast to all, merge."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.process_fanout(
            message=request.message,
            session_id=request.session_id or "fanout",
            context=request.context,
        )

        return ParallelResponse(
            strategy=result.strategy.value,
            responses=[
                AgentResponseInfo(
                    agent_name=r.agent_name,
                    response=r.response,
                    success=r.success,
                    error=r.error,
                    confidence=r.confidence,
                )
                for r in result.responses
            ],
            merged_response=result.merged_response,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"Fanout error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


# ============================================
# REFLECTION ENDPOINTS
# ============================================

@app.post("/chat/reflect", response_model=ReflectionResponse)
async def reflect(request: ReflectionRequest):
    """Apply reflection to improve a response.

    Strategies:
    - **self**: Agent reviews and improves its own output
    - **critic**: Separate critic agent reviews and suggests improvements
    - **iterative**: Multiple rounds alternating self and critic
    """
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        strategy = ReflectionStrategy(request.strategy.value)
        result = await _orchestrator.reflect(
            query=request.query,
            response=request.response,
            strategy=strategy,
            context=request.context,
            domain=request.domain or "general",
        )

        return ReflectionResponse(
            original_response=result.original_response,
            final_response=result.final_response,
            critiques=[
                CritiqueInfo(
                    score=c.score,
                    issues=c.issues,
                    suggestions=c.suggestions,
                    is_acceptable=c.is_acceptable,
                    reasoning=c.reasoning,
                )
                for c in result.critiques
            ],
            iterations=result.iterations,
            improved=result.improved,
            strategy=result.strategy.value,
        )

    except Exception as e:
        logger.error(f"Reflection error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/chat/with-reflection", response_model=ChatWithReflectionResponse)
async def chat_with_reflection(request: ChatWithReflectionRequest):
    """Process chat message and apply reflection to improve response."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        # Process with reflection - routing handled internally
        strategy = ReflectionStrategy(request.reflection_strategy.value)
        final_response, reflection_result = await _orchestrator.process_with_reflection(
            message=request.message,
            session_id=request.session_id or "default",
            context=request.context,
            reflection_strategy=strategy,
            agent=request.agent,  # None = auto-route, specified = use directly
            domain=request.domain or "general",
        )

        # Get actual routing info from process()
        routing_info = _orchestrator.get_last_routing()

        return ChatWithReflectionResponse(
            response=final_response,
            session_id=request.session_id,
            agent=routing_info.get("agent", "unknown"),
            confidence=routing_info.get("confidence", 0.0),
            reflection=ReflectionResponse(
                original_response=reflection_result.original_response,
                final_response=reflection_result.final_response,
                critiques=[
                    CritiqueInfo(
                        score=c.score,
                        issues=c.issues,
                        suggestions=c.suggestions,
                        is_acceptable=c.is_acceptable,
                        reasoning=c.reasoning,
                    )
                    for c in reflection_result.critiques
                ],
                iterations=reflection_result.iterations,
                improved=reflection_result.improved,
                strategy=reflection_result.strategy.value,
            ),
        )

    except Exception as e:
        logger.error(f"Chat with reflection error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/chat/self-reflect", response_model=ReflectionResponse)
async def self_reflect(request: ReflectionRequest):
    """Apply self-reflection pattern."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.reflect_self(
            query=request.query,
            response=request.response,
            context=request.context,
        )

        return ReflectionResponse(
            original_response=result.original_response,
            final_response=result.final_response,
            critiques=[
                CritiqueInfo(
                    score=c.score,
                    issues=c.issues,
                    suggestions=c.suggestions,
                    is_acceptable=c.is_acceptable,
                    reasoning=c.reasoning,
                )
                for c in result.critiques
            ],
            iterations=result.iterations,
            improved=result.improved,
            strategy=result.strategy.value,
        )

    except Exception as e:
        logger.error(f"Self-reflection error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/chat/critic-reflect", response_model=ReflectionResponse)
async def critic_reflect(request: ReflectionRequest):
    """Apply critic agent pattern."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.reflect_critic(
            query=request.query,
            response=request.response,
            context=request.context,
            domain=request.domain or "general",
        )

        return ReflectionResponse(
            original_response=result.original_response,
            final_response=result.final_response,
            critiques=[
                CritiqueInfo(
                    score=c.score,
                    issues=c.issues,
                    suggestions=c.suggestions,
                    is_acceptable=c.is_acceptable,
                    reasoning=c.reasoning,
                )
                for c in result.critiques
            ],
            iterations=result.iterations,
            improved=result.improved,
            strategy=result.strategy.value,
        )

    except Exception as e:
        logger.error(f"Critic reflection error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


# ============================================
# PLANNING ENDPOINTS
# ============================================

def _plan_to_info(plan: Plan) -> PlanInfo:
    """Convert Plan to PlanInfo."""
    return PlanInfo(
        id=plan.id,
        goal=plan.goal,
        steps=[
            PlanStepInfo(
                id=s.id,
                description=s.description,
                agent=s.agent,
                action=s.action,
                dependencies=s.dependencies,
                status=s.status.value,
                result=s.result,
                error=s.error,
                can_parallelize=s.can_parallelize,
            )
            for s in plan.steps
        ],
        strategy=plan.strategy.value,
        status=plan.status,
    )


@app.post("/plan", response_model=PlanningResponse)
async def plan(request: PlanRequest):
    """Create and optionally execute a plan.

    Strategies:
    - **static**: Create complete plan upfront, then execute
    - **dynamic**: Adjust plan during execution based on results
    - **react**: Reason-Act-Observe loop for adaptive planning
    """
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        strategy = PlanningStrategy(request.strategy.value)

        if request.execute:
            # Create and execute
            result = await _orchestrator.plan_and_execute(
                goal=request.goal,
                strategy=strategy,
                context=request.context,
            )

            return PlanningResponse(
                plan=_plan_to_info(result.plan),
                final_result=result.final_result,
                success=result.success,
                total_steps=result.total_steps,
                completed_steps=result.completed_steps,
                failed_steps=result.failed_steps,
                execution_time=result.execution_time,
            )
        else:
            # Create only
            plan = await _orchestrator.create_plan(
                goal=request.goal,
                strategy=strategy,
                context=request.context,
            )

            return PlanningResponse(
                plan=_plan_to_info(plan),
                final_result=None,
                success=True,
                total_steps=len(plan.steps),
                completed_steps=0,
                failed_steps=0,
                execution_time=0.0,
            )

    except Exception as e:
        logger.error(f"Planning error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/plan/static", response_model=PlanningResponse)
async def plan_static(request: PlanRequest):
    """Execute using static planning strategy."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.plan_static(
            goal=request.goal,
            context=request.context,
        )

        return PlanningResponse(
            plan=_plan_to_info(result.plan),
            final_result=result.final_result,
            success=result.success,
            total_steps=result.total_steps,
            completed_steps=result.completed_steps,
            failed_steps=result.failed_steps,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"Static planning error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/plan/dynamic", response_model=PlanningResponse)
async def plan_dynamic(request: PlanRequest):
    """Execute using dynamic planning strategy."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.plan_dynamic(
            goal=request.goal,
            context=request.context,
        )

        return PlanningResponse(
            plan=_plan_to_info(result.plan),
            final_result=result.final_result,
            success=result.success,
            total_steps=result.total_steps,
            completed_steps=result.completed_steps,
            failed_steps=result.failed_steps,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"Dynamic planning error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


@app.post("/plan/react", response_model=PlanningResponse)
async def plan_react(request: PlanRequest):
    """Execute using ReAct planning strategy."""
    if not _orchestrator:
        raise HTTPException(503, "Hệ thống chưa được khởi tạo")

    try:
        result = await _orchestrator.plan_react(
            goal=request.goal,
            context=request.context,
        )

        return PlanningResponse(
            plan=_plan_to_info(result.plan),
            final_result=result.final_result,
            success=result.success,
            total_steps=result.total_steps,
            completed_steps=result.completed_steps,
            failed_steps=result.failed_steps,
            execution_time=result.execution_time,
        )

    except Exception as e:
        logger.error(f"ReAct planning error: {e}", exc_info=True)
        raise HTTPException(500, _get_user_friendly_error(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "orchestrator.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
