"""FastAPI application for Interactive Lesson Agent.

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

from interactive_lesson_agent import __version__
from interactive_lesson_agent.script_engine import ScriptEngine
from interactive_lesson_agent.progress_tracker import ProgressTracker, ProgressState
from interactive_lesson_agent.config import settings

# Configure logging using agent-commons
configure_logging(service_name="agent-interactive-lesson")
setup_health_check_filter()

logger = get_logger(__name__)


# Global instances
_script_engine: Optional[ScriptEngine] = None
_progress_tracker: Optional[ProgressTracker] = None
_http_client: Optional[httpx.AsyncClient] = None


# Request/Response models
class TaskData(BaseModel):
    """Task data from practice JSON."""
    lesson_number: Optional[str] = None
    task_number: Optional[int] = None
    interaction_index: Optional[int] = 0
    total_interactions: Optional[int] = 0


class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., description="User input")
    user_id: Optional[str] = Field("default", description="User ID")
    conversation_id: Optional[str] = Field("default", description="Conversation ID")
    session_id: Optional[str] = Field(None, description="Session ID")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    task_data: Optional[TaskData] = Field(None, description="Current task data")


class ProgressResponse(BaseModel):
    """Progress response."""
    interaction_index: int
    total_interactions: int
    is_complete: bool


class QueryResponse(BaseModel):
    """Query response model."""
    reply: str = Field(..., description="AI response")
    response: str = Field(..., description="AI response (alias)")
    answer: str = Field(..., description="AI answer (alias)")
    progress: Optional[ProgressResponse] = Field(None, description="Progress info")
    next_prompt: Optional[str] = Field(None, description="Next expected prompt")
    session_id: Optional[str] = Field(None, description="Session ID")
    agent: str = Field(default="interactive_lesson", description="Agent name")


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _script_engine, _progress_tracker, _http_client

    logger.info("starting_interactive_lesson_agent")

    # Initialize components
    _script_engine = ScriptEngine()
    _progress_tracker = ProgressTracker()
    _http_client = httpx.AsyncClient(timeout=30.0)

    logger.info("interactive_lesson_agent_started")

    yield

    # Cleanup
    logger.info("shutting_down_interactive_lesson_agent")
    if _http_client:
        await _http_client.aclose()
    logger.info("interactive_lesson_agent_shutdown_complete")


# Create FastAPI app
app = FastAPI(
    title="Interactive Lesson Agent",
    description="Agent for handling scripted interactive lessons",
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


async def call_get_practice_data(
    subject: str,
    class_num: int,
    lesson_num: int
) -> Optional[Dict[str, Any]]:
    """Call fetch_practice_data via MCP Gateway."""
    result = await _call_mcp_tool("fetch_practice_data", {
        "query": f"lop {class_num} bai {lesson_num}",
        "default_subject": subject
    })

    if result:
        # Handle different result formats
        if result.get("found") or result.get("data"):
            return result.get("data", result)
    return None


def get_interaction_from_practice(
    practice_data: Dict[str, Any],
    lesson_number: str,
    task_number: int,
    interaction_index: int
) -> Optional[Dict[str, Any]]:
    """Extract interaction from practice data."""
    try:
        lessons = practice_data.get("lessons", [])

        for lesson in lessons:
            if lesson.get("lesson_number") == lesson_number:
                tasks = lesson.get("tasks", [])
                for task in tasks:
                    if task.get("task_number") == task_number:
                        interactions = task.get("interactions", [])
                        if 0 <= interaction_index < len(interactions):
                            return interactions[interaction_index]
        return None
    except Exception:
        return None


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=__version__,
        agent="interactive_lesson"
    )


@app.get("/metadata", response_model=MetadataResponse)
async def get_metadata():
    """Get agent metadata."""
    return MetadataResponse(
        name="Interactive Lesson Agent",
        version=__version__,
        description="Agent for handling scripted interactive lessons with multiple interaction types",
        capabilities=["scripted_dialogue", "instructional", "media", "math", "multimodal"],
        tools=["get_practice_data", "vision_analyze"]
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process query for interactive lesson."""
    try:
        user_id = request.user_id or "default"
        conversation_id = request.conversation_id or "default"

        # Get current progress
        progress = _progress_tracker.get_progress(user_id, conversation_id)

        # Get task data from request or progress
        task_data = request.task_data
        if not task_data and progress.lesson_number:
            task_data = TaskData(
                lesson_number=progress.lesson_number,
                task_number=progress.task_number,
                interaction_index=progress.interaction_index,
                total_interactions=progress.total_interactions
            )

        if not task_data:
            return QueryResponse(
                reply="Vui lòng bắt đầu một bài thực hành cụ thể.",
                response="Vui lòng bắt đầu một bài thực hành cụ thể.",
                answer="Vui lòng bắt đầu một bài thực hành cụ thể.",
                session_id=request.session_id,
                agent="interactive_lesson"
            )

        # Get practice data (API sends "grade", router may send "class_num")
        subject = request.metadata.get("subject", "tutor") if request.metadata else "tutor"
        class_num = (request.metadata.get("grade") or request.metadata.get("class_num", 10)) if request.metadata else 10
        lesson_num = int(task_data.lesson_number.replace("Bài ", "")) if task_data.lesson_number else 1

        practice_data = await call_get_practice_data(subject, class_num, lesson_num)

        if not practice_data:
            return QueryResponse(
                reply=f"Không tìm thấy dữ liệu thực hành cho bài {lesson_num}.",
                response=f"Không tìm thấy dữ liệu thực hành cho bài {lesson_num}.",
                answer=f"Không tìm thấy dữ liệu thực hành cho bài {lesson_num}.",
                session_id=request.session_id,
                agent="interactive_lesson"
            )

        # Get current interaction
        interaction_index = task_data.interaction_index or progress.interaction_index
        interaction = get_interaction_from_practice(
            practice_data,
            task_data.lesson_number,
            task_data.task_number or 1,
            interaction_index
        )

        if not interaction:
            return QueryResponse(
                reply="Không tìm thấy bài tập tương tác.",
                response="Không tìm thấy bài tập tương tác.",
                answer="Không tìm thấy bài tập tương tác.",
                session_id=request.session_id,
                agent="interactive_lesson"
            )

        # Match user input
        matched, extracted_params = _script_engine.match_interaction(
            request.query,
            interaction
        )

        if matched:
            # Get AI response
            ai_response = _script_engine.get_response(interaction, extracted_params)

            # Update progress
            new_index = interaction_index + 1
            total = task_data.total_interactions or len(
                get_interaction_from_practice(practice_data, task_data.lesson_number, task_data.task_number or 1, 0) or []
            )

            # Calculate total from practice data
            try:
                for lesson in practice_data.get("lessons", []):
                    if lesson.get("lesson_number") == task_data.lesson_number:
                        for task in lesson.get("tasks", []):
                            if task.get("task_number") == (task_data.task_number or 1):
                                total = len(task.get("interactions", []))
                                break
            except Exception:
                pass

            progress = _progress_tracker.update_progress(user_id, conversation_id, new_index)
            progress.total_interactions = total

            # Get next prompt if not complete
            next_prompt = None
            if not progress.is_complete:
                next_interaction = get_interaction_from_practice(
                    practice_data,
                    task_data.lesson_number,
                    task_data.task_number or 1,
                    new_index
                )
                if next_interaction:
                    next_prompt = next_interaction.get("user_prompt", "")

            return QueryResponse(
                reply=ai_response,
                response=ai_response,
                answer=ai_response,
                progress=ProgressResponse(
                    interaction_index=new_index,
                    total_interactions=total,
                    is_complete=progress.is_complete
                ),
                next_prompt=next_prompt,
                session_id=request.session_id,
                agent="interactive_lesson"
            )
        else:
            # No match - provide hint
            expected = interaction.get("user_prompt", "")
            hint = f"Hãy thử nói: \"{expected}\""

            return QueryResponse(
                reply=hint,
                response=hint,
                answer=hint,
                progress=ProgressResponse(
                    interaction_index=interaction_index,
                    total_interactions=task_data.total_interactions or 0,
                    is_complete=False
                ),
                next_prompt=expected,
                session_id=request.session_id,
                agent="interactive_lesson"
            )

    except Exception as e:
        logger.error("interactive_lesson_query_error", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=get_user_friendly_error(e))


@app.post("/reset")
async def reset_progress(user_id: str = "default", conversation_id: str = "default"):
    """Reset progress for a session."""
    _progress_tracker.reset_progress(user_id, conversation_id)
    return {"status": "reset", "user_id": user_id, "conversation_id": conversation_id}


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Interactive Lesson Agent",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "metadata": "/metadata",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "interactive_lesson_agent.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
