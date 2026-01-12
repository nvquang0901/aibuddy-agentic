"""FastAPI application for HTLT agent using agent-commons.

Refactored to use agent-commons library for reduced code duplication.
Includes streaming endpoint for true end-to-end token streaming.
"""

import json
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent_commons import (
    create_agent_app,
    configure_logging,
    get_logger,
    setup_health_check_filter,
    get_user_friendly_error,
    BaseQueryRequest,
    BaseQueryResponse,
    AgentDependencies,
)
from agent_commons.http.lifespan import get_dependencies

from agent_htlt.config import get_config, HTLTAgentConfig
from agent_htlt.agent.loop import HTLTAgentLoop

# Configure logging
configure_logging(service_name="agent-htlt")
setup_health_check_filter()

logger = get_logger(__name__)


class HTLTQueryResponse(BaseQueryResponse):
    """Extended response model for HTLT with history/geography specific fields."""
    content_type: Optional[str] = Field(default=None, description="Content type (history/geography)")
    has_timeline: Optional[bool] = Field(default=False, description="Has timeline content")


def setup_htlt_loop(deps: AgentDependencies) -> HTLTAgentLoop:
    """Setup HTLT agent loop with dependencies."""
    return HTLTAgentLoop(
        llm_core=deps.llm_core,
        mcp_client=deps.mcp_manager,
        config=deps.config,
        memory_manager=deps.memory_manager,
        preprocessor=deps.preprocessor,
        knowledge_graph=deps.knowledge_graph,
    )


async def process_htlt_query(
    request: BaseQueryRequest,
    agent_loop: HTLTAgentLoop,
    config: HTLTAgentConfig,
) -> HTLTQueryResponse:
    """Process a query through the HTLT agent (KB-only mode)."""
    # Generate session ID if not provided
    session_id = request.session_id or f"session-{hash(request.query)}"

    # Extract metadata
    metadata = request.metadata or {}
    if request.messages:
        metadata["conversation_history"] = request.messages

    # Extract grade from metadata (API sends "grade", router may send "class_num")
    grade = None
    if request.metadata:
        grade = request.metadata.get("grade") or request.metadata.get("class_num")
    if not grade:
        grade = request.grade or 12

    # Run agent (KB-only mode)
    result = await agent_loop.run(
        session_id=session_id,
        query=request.query,
        grade=grade,
        metadata=metadata,
    )

    return HTLTQueryResponse(
        response=result.answer,
        subject="htlt",
        intent=result.intent,
        content_type=result.content_type,
        has_timeline=result.has_timeline_content,
        iterations=result.iterations,
        metadata={
            "total_tokens": result.total_tokens,
            "execution_time_ms": result.execution_time_ms,
            "kb_only_mode": True,
            "latency_breakdown": result.latency_breakdown,
        },
    )


# Create FastAPI app using factory
app = create_agent_app(
    agent_name="HTLT Agent",
    service_name="agent-htlt",
    subject_code="htlt",
    subject_name="Hành trình lí tưởng - Tuổi trẻ Việt Nam",
    description="Hành trình lí tưởng - Tuổi trẻ Việt Nam Subject Agent - Giáo dục lý tưởng, gương thanh niên tiêu biểu",
    get_config=get_config,
    setup_agent_loop=setup_htlt_loop,
    process_query=process_htlt_query,
    response_model=HTLTQueryResponse,
    version="0.1.0",
    features=[
        "KB-only mode (no full ReAct loop)",
        "History and Geography content",
        "Timeline formatting",
        "Date formatting",
        "Grade-adaptive responses",
        "Content type detection (history/geography)",
        "Time period detection",
    ],
    capabilities=[
        "teaching",
        "history_explanation",
        "geography_explanation",
        "timeline_formatting",
        "date_formatting",
        "kb_only_mode",
    ],
)


# ============================================
# SSE Streaming Endpoint for True End-to-End Streaming
# ============================================

async def stream_query_response(request: BaseQueryRequest, agent_loop: HTLTAgentLoop, config: HTLTAgentConfig):
    """Generator for SSE streaming response."""
    import time
    start_time = time.time()

    session_id = request.session_id or f"session-{hash(request.query)}"

    metadata = request.metadata or {}
    if request.messages:
        metadata["conversation_history"] = request.messages

    grade = None
    if request.metadata:
        grade = request.metadata.get("grade") or request.metadata.get("class_num")
    if not grade:
        grade = request.grade or 12

    logger.info(f"[STREAM] Starting streaming query: session={session_id}")

    token_index = 0
    try:
        async for token in agent_loop.run_stream(
            session_id=session_id,
            query=request.query,
            grade=grade,
            metadata=metadata,
        ):
            event_data = json.dumps({
                "type": "token",
                "content": token,
                "index": token_index,
            }, ensure_ascii=False)
            yield f"data: {event_data}\n\n"
            token_index += 1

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


@app.post("/query/stream")
async def query_stream(request: BaseQueryRequest, fastapi_request: Request):
    """Stream query response as Server-Sent Events."""
    try:
        deps = get_dependencies(fastapi_request.app)
        agent_loop = deps.agent_loop
        config = deps.config

        if agent_loop is None:
            raise HTTPException(
                status_code=503,
                detail="Agent chưa được khởi tạo. Vui lòng thử lại sau."
            )

        return StreamingResponse(
            stream_query_response(request, agent_loop, config),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stream query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=get_user_friendly_error(e))
