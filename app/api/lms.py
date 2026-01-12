"""
LMS API
Endpoints for LMS/SCORM integration
"""
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
import structlog

# Import from packages - adjust path as needed
import sys
sys.path.insert(0, "packages/mcp-tools-external/src")

try:
    from lms import get_lms_service
except ImportError:
    # Fallback for development
    get_lms_service = None

logger = structlog.get_logger(__name__)

# Router
lms_router = APIRouter(prefix="/api/lms", tags=["lms"])


@lms_router.get("/scorm/{course_id}")
async def get_scorm_url(
    course_id: str,
    user_id: str = Query(..., description="User identifier"),
    lesson_id: Optional[str] = Query(default=None, description="Optional lesson ID")
):
    """
    Get SCORM launch URL.

    Args:
        course_id: Course identifier
        user_id: User identifier
        lesson_id: Optional specific lesson to launch

    Returns:
        JSON with launch URL and metadata
    """
    logger.info(
        "lms_get_scorm_url",
        course_id=course_id,
        user_id=user_id,
        lesson_id=lesson_id
    )

    if get_lms_service is None:
        # Return mock response for development
        from datetime import datetime, timedelta
        expires_at = datetime.utcnow() + timedelta(minutes=30)
        return {
            "url": f"http://lms-mock/scorm/launch?course={course_id}&user={user_id}",
            "expires_at": expires_at.isoformat(),
            "course_name": f"Course {course_id}",
            "course_id": course_id,
            "user_id": user_id,
            "mock": True
        }

    service = get_lms_service()
    result = await service.get_scorm_url(course_id, user_id, lesson_id)

    if result.get("error"):
        raise HTTPException(
            status_code=500,
            detail=result["error"]
        )

    return result


@lms_router.get("/courses/{course_id}")
async def get_course_info(course_id: str):
    """
    Get course information.

    Args:
        course_id: Course identifier

    Returns:
        Course information
    """
    if get_lms_service is None:
        return {
            "id": course_id,
            "name": f"Course {course_id}",
            "description": "Mock course description",
            "mock": True
        }

    service = get_lms_service()
    info = await service.get_course_info(course_id)

    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Course not found: {course_id}"
        )

    return info


@lms_router.get("/courses/{course_id}/progress/{user_id}")
async def get_user_progress(
    course_id: str,
    user_id: str
):
    """
    Get user's progress in a course.

    Args:
        course_id: Course identifier
        user_id: User identifier

    Returns:
        Progress information
    """
    if get_lms_service is None:
        return {
            "course_id": course_id,
            "user_id": user_id,
            "completion_percent": 0,
            "lessons_completed": 0,
            "total_lessons": 10,
            "mock": True
        }

    service = get_lms_service()
    progress = await service.get_user_progress(course_id, user_id)

    if progress is None:
        raise HTTPException(
            status_code=404,
            detail=f"Progress not found for user {user_id} in course {course_id}"
        )

    return progress


@lms_router.get("/courses")
async def list_courses(
    category: Optional[str] = Query(default=None, description="Category filter"),
    limit: int = Query(default=50, ge=1, le=100, description="Maximum results")
):
    """
    List available courses.

    Args:
        category: Optional category filter
        limit: Maximum courses to return

    Returns:
        List of courses
    """
    if get_lms_service is None:
        return {
            "courses": [
                {
                    "id": "course-001",
                    "name": "Mock Course 1",
                    "category": "math"
                },
                {
                    "id": "course-002",
                    "name": "Mock Course 2",
                    "category": "physics"
                }
            ],
            "count": 2,
            "mock": True
        }

    service = get_lms_service()
    courses = await service.list_courses(category, limit)

    return {
        "courses": courses,
        "count": len(courses)
    }
