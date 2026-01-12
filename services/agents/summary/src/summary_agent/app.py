"""FastAPI application for Summary Agent.

Updated to use agent-commons for logging utilities.
Routes through MCP Gateway for centralized tool access.
"""

import json
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import httpx

# MCP SDK import for proper session handling
try:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    MCP_SDK_AVAILABLE = True
except ImportError:
    MCP_SDK_AVAILABLE = False

from agent_commons import (
    configure_logging,
    get_logger,
    setup_health_check_filter,
    get_user_friendly_error,
)

from summary_agent import __version__
from summary_agent.extractor import QueryExtractor
from summary_agent.generator import SummaryGenerator
from summary_agent.config import settings

# Configure logging using agent-commons
configure_logging(service_name="agent-summary")
setup_health_check_filter()

logger = get_logger(__name__)


# Global instances
_extractor: Optional[QueryExtractor] = None
_generator: Optional[SummaryGenerator] = None
_http_client: Optional[httpx.AsyncClient] = None


# Request/Response models
class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., description="User query")
    session_id: Optional[str] = Field(None, description="Session ID")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    class_num: Optional[int] = Field(None, description="Class number (1-12)")


class QueryResponse(BaseModel):
    """Query response model."""
    response: str = Field(..., description="Summary response")
    answer: str = Field(..., description="Summary answer (alias)")
    session_id: Optional[str] = Field(None, description="Session ID")
    agent: str = Field(default="summary", description="Agent name")
    source: str = Field(default="unknown", description="Source of summary")


class MetadataResponse(BaseModel):
    """Agent metadata response."""
    name: str
    version: str
    description: str
    capabilities: List[str]
    tools: List[str]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    agent: str
    mcp_connected: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _extractor, _generator, _http_client

    logger.info("starting_summary_agent")

    # Initialize components using centralized config
    try:
        from llm_core import get_llm_config
        llm_config = get_llm_config()
        api_key = llm_config.openai_api_key
        model = llm_config.model
    except Exception:
        import os
        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    _extractor = QueryExtractor()
    _generator = SummaryGenerator(api_key=api_key, model=model)
    _http_client = httpx.AsyncClient(timeout=30.0)

    logger.info("summary_agent_started", model=model)

    yield

    # Cleanup
    logger.info("shutting_down_summary_agent")
    if _http_client:
        await _http_client.aclose()
    logger.info("summary_agent_shutdown_complete")


# Create FastAPI app
app = FastAPI(
    title="Summary Agent",
    description="Agent for providing lesson summaries",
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


def _get_mcp_gateway_url() -> str:
    """Get MCP Gateway URL from settings."""
    return settings.mcp_gateway_url


async def _call_mcp_tool(
    tool_name: str,
    arguments: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Call an MCP tool via MCP Gateway.

    Args:
        tool_name: Name of the MCP tool to call
        arguments: Tool arguments

    Returns:
        Parsed JSON result or None on error
    """
    if not MCP_SDK_AVAILABLE:
        logger.warning("MCP SDK not available")
        return None

    mcp_url = f"{_get_mcp_gateway_url()}/mcp"

    try:
        async with streamablehttp_client(mcp_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)

                # Extract content from MCP result
                if hasattr(result, 'content') and result.content:
                    for item in result.content:
                        if hasattr(item, 'text') and item.text:
                            try:
                                return json.loads(item.text)
                            except json.JSONDecodeError:
                                return {"text": item.text}

                return None
    except Exception as e:
        logger.error(f"MCP tool {tool_name} error", error=str(e))
        return None


async def call_mcp_search_summary(
    class_num: int,
    lesson_num: Optional[int],
    subject: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Call kb_search_summary via MCP Gateway."""
    result = await _call_mcp_tool("kb_search_summary", {
        "class_num": class_num,
        "lesson_num": lesson_num,
        "subject": subject or "tutor"
    })

    if result and isinstance(result, dict):
        # Handle different result formats
        if "results" in result:
            return result["results"]
        elif "content" in result:
            return [result]
    return []


async def call_mcp_search_knowledge(
    query: str,
    subject: str,
    kb_id: int,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """Call kb_search via MCP Gateway."""
    result = await _call_mcp_tool("kb_search", {
        "query": query,
        "subject": subject,
        "kb_id": kb_id,
        "top_k": top_k
    })

    if result and isinstance(result, dict):
        if "results" in result:
            return result["results"]
        elif isinstance(result, list):
            return result
    return []


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    mcp_connected = False

    try:
        mcp_url = _get_mcp_gateway_url()
        response = await _http_client.get(f"{mcp_url}/health")
        mcp_connected = response.status_code == 200
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        version=__version__,
        agent="summary",
        mcp_connected=mcp_connected
    )


@app.get("/metadata", response_model=MetadataResponse)
async def get_metadata():
    """Get agent metadata."""
    return MetadataResponse(
        name="Summary Agent",
        version=__version__,
        description="Agent for providing lesson summaries from knowledge base or LLM",
        capabilities=["summary", "lesson_overview"],
        tools=["kb_search_summary", "kb_search"]
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process query for lesson summary."""
    try:
        # Extract class and lesson from query (API sends "grade", router may send "class_num")
        context_class = request.class_num or 10
        if request.metadata:
            context_class = request.metadata.get("grade") or request.metadata.get("class_num", context_class)

        params = _extractor.extract_params(request.query, context_class)
        class_num = params["class_num"]
        lesson_num = params["lesson_num"]

        logger.info(
            "summary_query",
            query=request.query,
            class_num=class_num,
            lesson_num=lesson_num
        )

        # Try to get summary from knowledge base
        if lesson_num:
            summaries = await call_mcp_search_summary(
                class_num=class_num,
                lesson_num=lesson_num
            )

            if summaries:
                # Found in knowledge base
                summary_content = summaries[0].get("content", "")
                return QueryResponse(
                    response=summary_content,
                    answer=summary_content,
                    session_id=request.session_id,
                    agent="summary",
                    source="knowledge_base"
                )

        # Fallback: Generate with LLM
        if lesson_num and _generator.is_ready():
            # First get knowledge context
            subject = request.metadata.get("subject", "tutor") if request.metadata else "tutor"
            knowledge = await call_mcp_search_knowledge(
                query=request.query,
                subject=subject,
                kb_id=class_num,
                top_k=5
            )

            result = await _generator.generate_summary(
                query=request.query,
                knowledge_results=knowledge,
                class_num=class_num,
                lesson_num=lesson_num
            )

            if result["success"]:
                summary = result["summary"]
                return QueryResponse(
                    response=summary,
                    answer=summary,
                    session_id=request.session_id,
                    agent="summary",
                    source="llm"
                )

        # No summary found
        error_msg = f"Không tìm thấy tóm tắt cho Bài {lesson_num or '?'} Lớp {class_num}. Vui lòng thử lại với thông tin cụ thể hơn."
        return QueryResponse(
            response=error_msg,
            answer=error_msg,
            session_id=request.session_id,
            agent="summary",
            source="none"
        )

    except Exception as e:
        logger.error("summary_query_error", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=get_user_friendly_error(e))


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Summary Agent",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "metadata": "/metadata",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "summary_agent.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
