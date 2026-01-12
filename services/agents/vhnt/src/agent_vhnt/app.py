"""FastAPI application for VHNT agent using agent-commons.

Refactored to use agent-commons library for reduced code duplication.
~80 lines instead of ~415 lines.
Includes streaming endpoint for true end-to-end token streaming.
"""

import json
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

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

from agent_vhnt.config import get_config, VHNTAgentConfig
from agent_vhnt.agent.loop import VHNTAgentLoop

# Configure logging
configure_logging(service_name="agent-vhnt")
setup_health_check_filter()

logger = get_logger(__name__)


def setup_vhnt_loop(deps: AgentDependencies) -> VHNTAgentLoop:
    """Setup VHNT agent loop with dependencies."""
    return VHNTAgentLoop(
        llm_core=deps.llm_core,
        mcp_client=deps.mcp_manager,
        config=deps.config,
        memory_manager=deps.memory_manager,
        preprocessor=deps.preprocessor,
        knowledge_graph=deps.knowledge_graph,
    )


async def process_vhnt_query(
    request: BaseQueryRequest,
    agent_loop: VHNTAgentLoop,
    config: VHNTAgentConfig,
) -> BaseQueryResponse:
    """Process a query through the VHNT agent."""
    # Generate session ID if not provided
    session_id = request.session_id or f"session-{hash(request.query)}"

    # Extract metadata
    metadata = request.metadata or {}
    if request.messages:
        metadata["conversation_history"] = request.messages

    # Check if hint request
    query_lower = request.query.lower()
    is_hint = any(kw in query_lower for kw in ["gợi ý", "hint", "giúp đỡ", "help"])
    metadata["is_hint_request"] = is_hint

    # Extract grade from metadata (API sends "grade", router may send "class_num")
    grade = None
    if request.metadata:
        grade = request.metadata.get("grade") or request.metadata.get("class_num")
    if not grade:
        grade = request.grade or 12

    # Run agent
    result = await agent_loop.run(
        session_id=session_id,
        query=request.query,
        grade=grade,
        hints_given=request.hints_given or 0,
        max_hints=request.max_hints,
        metadata=metadata,
    )

    return BaseQueryResponse(
        response=result.answer,
        subject="vhnt",
        intent=result.intent,
        hints_given=result.hints_given,
        iterations=result.iterations,
        metadata={
            "total_tokens": result.total_tokens,
            "execution_time_ms": result.execution_time_ms,
            "latency_breakdown": result.latency_breakdown,
        },
    )


# Create FastAPI app using factory
app = create_agent_app(
    agent_name="VHNT Agent",
    service_name="agent-vhnt",
    subject_code="vhnt",
    subject_name="Văn học - Nghệ thuật",
    description="Giáo Dục Văn Hóa - Nghệ Thuật Subject Agent - Phân tích văn học, thơ ca, nghệ thuật",
    get_config=get_config,
    setup_agent_loop=setup_vhnt_loop,
    process_query=process_vhnt_query,
    version="0.1.0",
    features=[
        "ReAct pattern reasoning",
        "KB search integration",
        "Poetry formatting with verse preservation",
        "Citation formatting",
        "Hint policy enforcement",
        "Multi-step reasoning",
        "Literary analysis support",
    ],
    capabilities=[
        "teaching",
        "literary_analysis",
        "poetry_explanation",
        "art_appreciation",
        "citation_formatting",
        "hint_policy",
    ],
)


# ============================================
# SSE Streaming Endpoint for True End-to-End Streaming
# ============================================

async def stream_query_response(request: BaseQueryRequest, agent_loop: VHNTAgentLoop, config: VHNTAgentConfig):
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
            hints_given=request.hints_given or 0,
            max_hints=request.max_hints,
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
