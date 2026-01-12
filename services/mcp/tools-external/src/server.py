"""
MCP Tools External Server
FastAPI server for PDF and LMS MCP tools
"""
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional
import structlog

from .tools import get_tool_schemas, call_tool, TOOLS
from .pdf import get_pdf_service, get_minio_config
from .lms import get_lms_service, get_lms_config

logger = structlog.get_logger(__name__)

# Create FastAPI app
app = FastAPI(
    title="MCP Tools External",
    description="External MCP tools for PDF and LMS integration",
    version="1.0.0"
)


class ToolCallRequest(BaseModel):
    """Request to call an MCP tool"""
    name: str
    arguments: Dict[str, Any] = {}


class ToolCallResponse(BaseModel):
    """Response from MCP tool call"""
    content: list
    isError: bool = False


@app.get("/health")
async def health():
    """Health check endpoint"""
    minio_config = get_minio_config()
    lms_config = get_lms_config()

    return {
        "status": "healthy",
        "service": "mcp-tools-external",
        "minio_endpoint": minio_config.endpoint,
        "lms_base_url": lms_config.base_url,
    }


@app.get("/tools")
async def list_tools():
    """List available MCP tools"""
    return {
        "tools": get_tool_schemas()
    }


@app.post("/tools/call", response_model=ToolCallResponse)
async def call_mcp_tool(request: ToolCallRequest):
    """
    Call an MCP tool.

    Args:
        request: Tool call request with name and arguments

    Returns:
        Tool call response
    """
    logger.info(
        "mcp_tool_call",
        tool=request.name,
        arguments=request.arguments
    )

    try:
        result = await call_tool(request.name, request.arguments)

        return ToolCallResponse(
            content=[{
                "type": "text",
                "text": str(result)
            }],
            isError=False
        )

    except ValueError as e:
        logger.warning("mcp_tool_not_found", tool=request.name, error=str(e))
        raise HTTPException(status_code=404, detail=str(e))

    except Exception as e:
        logger.error("mcp_tool_error", tool=request.name, error=str(e))
        return ToolCallResponse(
            content=[{
                "type": "text",
                "text": f"Error: {str(e)}"
            }],
            isError=True
        )


# Direct endpoints for PDF service
@app.get("/pdf/{subject}/{class_id}/{lesson_type}/{lesson}")
async def get_pdf_url(
    subject: str,
    class_id: str,
    lesson_type: str,
    lesson: int,
    ttl: int = 60
):
    """Get presigned URL for PDF"""
    service = get_pdf_service()
    return await service.get_pdf_url(subject, class_id, lesson_type, lesson, ttl)


@app.get("/pdf/{subject}/{class_id}/{lesson_type}/{lesson}/check")
async def check_pdf(
    subject: str,
    class_id: str,
    lesson_type: str,
    lesson: int
):
    """Check if PDF exists"""
    service = get_pdf_service()
    exists = await service.check_pdf_exists(subject, class_id, lesson_type, lesson)
    return {"exists": exists}


# Direct endpoints for LMS service
@app.get("/lms/scorm/{course_id}")
async def get_scorm_url(
    course_id: str,
    user_id: str,
    lesson_id: Optional[str] = None
):
    """Get SCORM launch URL"""
    service = get_lms_service()
    return await service.get_scorm_url(course_id, user_id, lesson_id)


@app.get("/lms/courses/{course_id}")
async def get_course(course_id: str):
    """Get course info"""
    service = get_lms_service()
    info = await service.get_course_info(course_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy khóa học")
    return info


@app.get("/lms/scorm/lesson")
async def get_scorm_lesson(
    class_num: int,
    lesson_num: int,
    user_id: str = "anonymous"
):
    """
    Get SCORM lesson by class and lesson number.

    Similar to aibuddy-ai pattern: scorm lop X bai Y

    Args:
        class_num: Class number (1-12)
        lesson_num: Lesson number
        user_id: Optional user identifier

    Returns:
        SCORM URL and metadata
    """
    service = get_lms_service()
    result = await service.get_scorm_by_lesson(class_num, lesson_num, user_id)

    if not result.get("success"):
        raise HTTPException(
            status_code=404,
            detail=result.get("error", "Không tìm thấy bài học SCORM")
        )

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
