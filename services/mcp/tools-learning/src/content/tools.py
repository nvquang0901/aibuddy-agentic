"""
Content MCP Tools.

MCP tool definitions for content fetching (book PDFs, practice data, SCORM).
These functions are imported and registered in server_mcp.py.
"""
from typing import Dict, Any
import structlog

from .service import get_content_service

logger = structlog.get_logger(__name__)


async def fetch_book_pdf(
    query: str,
    default_subject: str = "ttnt",
    content_type: str = "auto",
) -> Dict[str, Any]:
    """
    Fetch PDF URL for book content (theory or practice).

    Supports multiple content types:
    - general: General theory content
    - LT: Detailed theory lessons
    - TH: Practice exercises (PDF only)

    Args:
        query: User query containing class, lesson, subject info
        default_subject: Default subject if not detected (ttnt, vhnt, htlt, sd)
        content_type: Content type (auto, general, LT, TH).
                     If "auto", detects from query keywords.

    Returns:
        Dict with pdf_url, reply, class_num, lesson_num, subject, content_type
        or {"found": False} if not matched

    Example:
        fetch_book_pdf("xem lý thuyết bài 5 lớp 1", "ttnt", "auto")
        # Returns: {"pdf_url": "/book/ttnt/1/general/5", "content_type": "general", ...}

        fetch_book_pdf("bài 3 lớp 2", "ttnt", "LT")
        # Returns: {"pdf_url": "/book/ttnt/2/LT/3", "content_type": "LT", ...}
    """
    service = get_content_service()
    return await service.fetch_book_pdf(
        query=query,
        default_subject=default_subject,
        content_type=content_type,
    )


async def fetch_practice_data(
    query: str,
    default_subject: str = "ttnt",
) -> Dict[str, Any]:
    """
    Fetch practice/exercise data with PDF URL.

    Returns both the practice data (from TH_DATA) and the PDF URL.
    Currently only supports subject "ttnt" (Trí tuệ nhân tạo).

    If you only need the PDF URL without data, use fetch_book_pdf with content_type="TH".

    Args:
        query: User query containing class, lesson info
        default_subject: Default subject if not detected

    Returns:
        Dict with data, type="btth", pdf_url, reply, page_number
        or error message if not found

    Example:
        fetch_practice_data("bài tập thực hành bài 5 lớp 1")
        # Returns: {"data": {...}, "type": "btth", "pdf_url": "/book/ttnt/1/TH/5", ...}
    """
    service = get_content_service()
    return await service.fetch_practice_data(
        query=query,
        default_subject=default_subject,
    )


async def fetch_scorm_data(
    query: str,
    default_subject: str = "ttnt",
) -> Dict[str, Any]:
    """
    Fetch SCORM/digital learning content from LMS.

    Detects SCORM requests using pattern matching for queries like:
    - "scorm lop 1 bai 5"
    - "hoc lieu so lop 2 bai 3"
    - "học liệu số bài 4 lớp 1"

    Args:
        query: User query with SCORM pattern
        default_subject: Default subject if not detected

    Returns:
        Dict with type="scorm", lms_data, reply
        or error/guidance message if subject not detected

    Example:
        fetch_scorm_data("hoc lieu so lop 1 bai 5 mon tri tue nhan tao")
        # Returns: {"type": "scorm", "lms_data": {...}, "reply": "..."}
    """
    service = get_content_service()
    return await service.fetch_scorm_data(
        query=query,
        default_subject=default_subject,
    )
