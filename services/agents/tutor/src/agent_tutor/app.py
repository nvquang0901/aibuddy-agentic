"""FastAPI application for AI Tutor Agent.

Updated to use agent-commons for logging utilities.
Includes streaming endpoint for true end-to-end token streaming.
"""

import json
import time
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent_commons import (
    configure_logging,
    get_logger,
    setup_health_check_filter,
    get_user_friendly_error,
)

from agent_tutor import __version__
from agent_tutor.tutor_agent import TutorAgent, TutorAgentConfig
from agent_tutor.config import settings

# Configure logging using agent-commons
configure_logging(service_name="agent-tutor")
setup_health_check_filter()

logger = get_logger(__name__)

# Global agent instance
_agent: Optional[TutorAgent] = None


# Request/Response models
class ChatRequest(BaseModel):
    """Chat request model."""

    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID")
    context: Optional[Dict[str, Any]] = Field(None, description="Additional context")


class ChatResponse(BaseModel):
    """Chat response model."""

    response: str = Field(..., description="Agent response")
    session_id: Optional[str] = Field(None, description="Session ID")
    agent: str = Field(default="tutor", description="Agent name")


class HistoryMessage(BaseModel):
    """Chat message for history."""

    role: str = Field(..., description="Message role: user or assistant")
    content: str = Field(..., description="Message content")


class QueryRequest(BaseModel):
    """Query request model (used by orchestrator)."""

    query: str = Field(..., description="User query")
    session_id: Optional[str] = Field(None, description="Session ID")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    grade: Optional[int] = Field(None, description="Student grade level")
    history: Optional[List[HistoryMessage]] = Field(None, description="Conversation history")
    messages: Optional[List[HistoryMessage]] = Field(None, description="Conversation history (from orchestrator)")

    def get_effective_history(self) -> Optional[List[HistoryMessage]]:
        """Get history from either 'history' or 'messages' field."""
        return self.messages or self.history


class QueryResponse(BaseModel):
    """Query response model."""

    response: str = Field(..., description="Agent response")
    answer: str = Field(..., description="Agent answer (alias for response)")
    session_id: Optional[str] = Field(None, description="Session ID")
    agent: str = Field(default="tutor", description="Agent name")


class MetadataResponse(BaseModel):
    """Agent metadata response."""

    name: str
    version: str
    description: str
    capabilities: list
    tools: list


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    agent: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _agent

    logger.info("Starting AI Tutor Agent...")

    # Initialize shared packages
    llm = None
    mcp_client = None
    database = None

    try:
        # Initialize LLM using centralized config
        from llm_core import LLMCore, get_llm_config

        llm_config = get_llm_config()
        llm = LLMCore(llm_config)
        await llm.initialize()
        logger.info(f"LLM Core initialized: {llm_config.provider}/{llm_config.model}")
    except Exception as e:
        logger.warning(f"Failed to initialize LLM: {e}")

    try:
        # Initialize MCP Client using mcp-utils (official MCP SDK 1.25.0)
        from mcp_utils import MCPClientManager, MCPManagerConfig, MCPClientConfig

        mcp_config = MCPManagerConfig()
        mcp_client = MCPClientManager(mcp_config)

        # Register MCP server (now using Streamable HTTP transport)
        if settings.mcp_server_url:
            client_config = MCPClientConfig(
                name="tools",
                transport_type="streamable-http",
                server_url=settings.mcp_server_url,
                request_timeout=30.0,
            )
            await mcp_client.register_server("tools", client_config)
            logger.info(f"MCP Client connected to: {settings.mcp_server_url}")
    except Exception as e:
        logger.warning(f"Failed to initialize MCP Client: {e}")

    try:
        # Initialize Database using centralized config
        from database import DatabaseConnection, get_db_config

        db_config = get_db_config()
        database = DatabaseConnection(db_config)
        await database.connect()
        logger.info(f"Database connected: {db_config.database_name}")
    except Exception as e:
        logger.warning(f"Failed to initialize Database: {e}")

    # Create agent config - use LLM config values
    try:
        from llm_core import get_llm_config as get_llm_cfg
        llm_cfg = get_llm_cfg()
        config = TutorAgentConfig(
            llm_provider=llm_cfg.provider,
            llm_model=llm_cfg.model,
        )
    except Exception:
        config = TutorAgentConfig()

    # Create agent
    _agent = TutorAgent(
        config=config,
        llm=llm,
        mcp_client=mcp_client,
        database=database,
    )

    await _agent.initialize()
    logger.info("AI Tutor Agent started successfully")

    yield

    # Cleanup
    logger.info("Shutting down AI Tutor Agent...")
    if _agent:
        await _agent.shutdown()
    logger.info("AI Tutor Agent shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="AI Tutor Agent",
    description="Specialized AI agent for teaching and tutoring",
    version=__version__,
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if _agent and _agent._initialized else "unhealthy",
        version=__version__,
        agent="tutor",
    )


@app.get("/metadata", response_model=MetadataResponse)
async def get_metadata():
    """Get agent metadata."""
    if not _agent:
        raise HTTPException(status_code=503, detail="Agent chưa được khởi tạo")

    meta = _agent.get_metadata()
    return MetadataResponse(
        name=meta.name,
        version=meta.version,
        description=meta.description,
        capabilities=[c.value for c in meta.capabilities],
        tools=meta.allowed_tools,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process chat message."""
    if not _agent:
        raise HTTPException(status_code=503, detail="Agent chưa được khởi tạo")

    try:
        # Collect response chunks
        response_text = ""
        async for chunk in _agent.process(
            message=request.message,
            context=request.context,
            session_id=request.session_id,
        ):
            response_text += chunk

        return ChatResponse(
            response=response_text,
            session_id=request.session_id,
            agent="tutor",
        )
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=get_user_friendly_error(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process query (used by orchestrator)."""
    logger.info("=" * 60)
    logger.info(f"[QUERY] Received request:")
    logger.info(f"  - query: {request.query[:100]}...")
    logger.info(f"  - session_id: {request.session_id}")
    logger.info(f"  - grade: {request.grade}")
    logger.info(f"  - metadata: {request.metadata}")
    effective_history = request.get_effective_history()
    logger.info(f"  - history: {len(effective_history) if effective_history else 0} messages")
    logger.info(f"  - messages field: {len(request.messages) if request.messages else 0}")

    if not _agent:
        logger.error("[QUERY] Agent not initialized!")
        raise HTTPException(status_code=503, detail="Agent chưa được khởi tạo")

    try:
        # Build context from metadata
        context = request.metadata or {}
        if request.grade:
            context["grade"] = request.grade

        logger.info(f"[QUERY] Built context: {context}")

        # Convert history to list of dicts (support both 'history' and 'messages' fields)
        history_dicts = [
            {"role": msg.role, "content": msg.content}
            for msg in effective_history
        ] if effective_history else None

        if history_dicts:
            logger.info(f"[QUERY] History: {history_dicts}")

        # Collect response chunks
        response_text = ""
        chunk_count = 0
        logger.info("[QUERY] Starting agent.process()...")

        async for chunk in _agent.process(
            message=request.query,
            context=context,
            session_id=request.session_id,
            history=history_dicts,
        ):
            chunk_count += 1
            response_text += chunk
            if chunk_count <= 5:
                logger.debug(f"[QUERY] Chunk {chunk_count}: {chunk[:50]}...")

        logger.info(f"[QUERY] Process complete - {chunk_count} chunks, {len(response_text)} chars")
        logger.info(f"[QUERY] Response preview: {response_text[:200]}...")
        logger.info("=" * 60)

        return QueryResponse(
            response=response_text,
            answer=response_text,
            session_id=request.session_id,
            agent="tutor",
        )
    except Exception as e:
        logger.error(f"[QUERY] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=get_user_friendly_error(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat response."""
    if not _agent:
        raise HTTPException(status_code=503, detail="Agent chưa được khởi tạo")

    async def generate():
        try:
            async for chunk in _agent.process(
                message=request.message,
                context=request.context,
                session_id=request.session_id,
            ):
                yield chunk
        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"\n\nError: {e}"

    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """Stream query response as Server-Sent Events (for orchestrator)."""
    if not _agent:
        raise HTTPException(status_code=503, detail="Agent chưa được khởi tạo")

    async def generate_sse():
        start_time = time.time()
        token_index = 0

        try:
            # Build context from metadata
            context = request.metadata or {}
            if request.grade:
                context["grade"] = request.grade

            # Convert history to list of dicts (support both 'history' and 'messages' fields)
            effective_history = request.get_effective_history()
            history_dicts = [
                {"role": msg.role, "content": msg.content}
                for msg in effective_history
            ] if effective_history else None

            logger.info(f"[STREAM] Starting streaming query for Tutor agent, history={len(history_dicts) if history_dicts else 0}")

            async for chunk in _agent.process(
                message=request.query,
                context=context,
                session_id=request.session_id,
                history=history_dicts,
            ):
                # Format as SSE event
                event_data = json.dumps({
                    "type": "token",
                    "content": chunk,
                    "index": token_index,
                }, ensure_ascii=False)
                yield f"data: {event_data}\n\n"
                token_index += 1

            # Send done event
            elapsed_ms = (time.time() - start_time) * 1000
            done_data = json.dumps({
                "type": "done",
                "tokens": token_index,
                "elapsed_ms": round(elapsed_ms, 2),
            }, ensure_ascii=False)
            yield f"data: {done_data}\n\n"

            logger.info(f"[STREAM] Completed: tokens={token_index}, time={elapsed_ms:.2f}ms")

        except Exception as e:
            logger.error(f"[STREAM] Error: {e}")
            error_data = json.dumps({
                "type": "error",
                "error": str(e),
            }, ensure_ascii=False)
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        generate_sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "AI Tutor Agent",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "metadata": "/metadata",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "agent_tutor.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
