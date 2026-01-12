"""FastAPI application for SD agent using agent-commons.

Refactored to use agent-commons library for reduced code duplication.
~100 lines instead of ~434 lines.
Includes streaming endpoint for true end-to-end token streaming.
"""

import json
from typing import Dict, List, Optional, Any

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import Field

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

from agent_sd.config import get_config, SDAgentConfig
from agent_sd.agent.loop import SDAgentLoop
from agent_sd.scenarios.detector import analyze_query

# Configure logging
configure_logging(service_name="agent-sd")
setup_health_check_filter()

logger = get_logger(__name__)


# SD-specific request/response models extending base models
class SDQueryRequest(BaseQueryRequest):
    """Request model for SD agent query endpoint."""

    age_group: Optional[str] = Field(default=None, description="Age group (6-8, 9-11, 12-14, 15-17)")


class SDQueryResponse(BaseQueryResponse):
    """Response model for SD agent query endpoint."""

    topic_category: Optional[str] = Field(default=None, description="Topic category")
    scenario_type: Optional[str] = Field(default=None, description="Scenario type")
    age_group: Optional[str] = Field(default=None, description="Age group")
    sensitivity_level: Optional[str] = Field(default=None, description="Sensitivity level")


def setup_sd_loop(deps: AgentDependencies) -> SDAgentLoop:
    """Setup SD agent loop with dependencies."""
    return SDAgentLoop(
        llm_core=deps.llm_core,
        mcp_client=deps.mcp_manager,
        config=deps.config,
        memory_manager=deps.memory_manager,
        preprocessor=deps.preprocessor,
        knowledge_graph=deps.knowledge_graph,
    )


async def process_sd_query(
    request: SDQueryRequest,
    agent_loop: SDAgentLoop,
    config: SDAgentConfig,
) -> SDQueryResponse:
    """Process a query through the SD agent."""
    import time
    start_time = time.time()

    # DEBUG: Log incoming request
    logger.debug(
        "[DEBUG] ========== SD AGENT QUERY START ==========",
        query_preview=request.query[:100] if request.query else "",
        query_length=len(request.query) if request.query else 0,
        session_id=request.session_id,
        grade=request.grade,
        age_group=request.age_group,
        metadata_keys=list(request.metadata.keys()) if request.metadata else [],
        has_qa_bank_result="qa_bank_result" in (request.metadata or {}),
    )

    # Generate session ID if not provided
    session_id = request.session_id or f"session-{hash(request.query)}"

    # Analyze query for scenario detection
    scenario_type, topic_category, sensitivity_level = analyze_query(request.query)
    logger.debug(
        "[DEBUG] Scenario analysis",
        scenario_type=scenario_type,
        topic_category=topic_category,
        sensitivity_level=sensitivity_level,
    )

    # Extract metadata
    metadata = request.metadata or {}
    if request.messages:
        metadata["conversation_history"] = request.messages

    # DEBUG: Log QA Bank result if present
    if "qa_bank_result" in metadata:
        qa_result = metadata["qa_bank_result"]
        logger.debug(
            "[DEBUG] QA Bank result from orchestrator",
            answer_length=len(qa_result.get("answer", "")) if qa_result else 0,
            has_reference=qa_result.get("reference") is not None if qa_result else False,
            score=qa_result.get("score", 0) if qa_result else 0,
        )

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

    logger.debug("[DEBUG] Running agent loop...")
    loop_start = time.time()

    # Run agent
    result = await agent_loop.run(
        session_id=session_id,
        query=request.query,
        grade=grade,
        age_group=request.age_group,
        topic_category=topic_category,
        scenario_type=scenario_type,
        sensitivity_level=sensitivity_level,
        hints_given=request.hints_given or 0,
        max_hints=request.max_hints,
        metadata=metadata,
    )

    loop_duration_ms = (time.time() - loop_start) * 1000
    total_duration_ms = (time.time() - start_time) * 1000

    # DEBUG: Log agent result
    logger.debug(
        "[DEBUG] ========== SD AGENT QUERY END ==========",
        response_length=len(result.answer) if result.answer else 0,
        response_preview=result.answer[:300] if result.answer else "",
        intent=result.intent,
        iterations=result.iterations,
        total_tokens=result.total_tokens,
        loop_duration_ms=round(loop_duration_ms, 2),
        total_duration_ms=round(total_duration_ms, 2),
    )

    return SDQueryResponse(
        response=result.answer,
        subject="sd",
        intent=result.intent,
        topic_category=result.topic_category,
        scenario_type=result.scenario_type,
        age_group=result.age_group,
        sensitivity_level=result.sensitivity_level,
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
    agent_name="SD Agent",
    service_name="agent-sd",
    subject_code="sd",
    subject_name="Sống đẹp theo gương Bác Hồ",
    description="Sống đẹp theo gương Bác Hồ Subject Agent - Giáo dục đạo đức, lối sống theo gương Bác Hồ",
    get_config=get_config,
    setup_agent_loop=setup_sd_loop,
    process_query=process_sd_query,
    request_model=SDQueryRequest,
    response_model=SDQueryResponse,
    version="0.1.0",
    features=[
        "ReAct pattern reasoning",
        "KB search integration",
        "Scenario detection",
        "Age-appropriate content",
        "Sensitivity filtering",
        "Safety guidance",
        "Social skills training",
        "Emotional intelligence",
    ],
    capabilities=[
        "teaching",
        "life_skills",
        "safety_guidance",
        "social_skills",
        "emotional_intelligence",
        "scenario_based_learning",
        "age_appropriate_content",
        "hint_policy",
    ],
)


# ============================================
# SSE Streaming Endpoint for True End-to-End Streaming
# ============================================

async def stream_query_response(request: SDQueryRequest, agent_loop: SDAgentLoop, config: SDAgentConfig):
    """Generator for SSE streaming response.

    Yields Server-Sent Events with tokens as they're generated.
    """
    import time
    start_time = time.time()

    # Generate session ID if not provided
    session_id = request.session_id or f"session-{hash(request.query)}"

    # Analyze query for scenario detection
    scenario_type, topic_category, sensitivity_level = analyze_query(request.query)

    # Extract metadata
    metadata = request.metadata or {}
    if request.messages:
        metadata["conversation_history"] = request.messages

    # Extract grade
    grade = None
    if request.metadata:
        grade = request.metadata.get("grade") or request.metadata.get("class_num")
    if not grade:
        grade = request.grade or 12

    logger.info(f"[STREAM] Starting streaming query: session={session_id}")

    # Stream tokens
    token_index = 0
    try:
        async for token in agent_loop.run_stream(
            session_id=session_id,
            query=request.query,
            grade=grade,
            age_group=request.age_group,
            topic_category=topic_category,
            scenario_type=scenario_type,
            sensitivity_level=sensitivity_level,
            hints_given=request.hints_given or 0,
            max_hints=request.max_hints,
            metadata=metadata,
        ):
            # Format as SSE event
            event_data = json.dumps({
                "type": "token",
                "content": token,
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


@app.post("/query/stream")
async def query_stream(request: SDQueryRequest, fastapi_request: Request):
    """Stream query response as Server-Sent Events.

    Returns SSE stream with tokens as they're generated from LLM.
    Each event is formatted as:
    - data: {"type": "token", "content": "...", "index": N}
    - data: {"type": "done", "tokens": N, "elapsed_ms": ...}
    - data: {"type": "error", "error": "..."}
    """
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
                "X-Accel-Buffering": "no",  # Disable nginx buffering
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stream query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=get_user_friendly_error(e))
