"""
Content Service.

Provides logic for fetching book PDFs, practice data, and SCORM content.
"""
import os
import re
import json
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import structlog
import httpx

from .config import (
    THEORY_KEYWORDS,
    PRACTICE_KEYWORDS,
    SCORM_PATTERN,
    SCORM_API_URL,
    SCORM_SUBJECT_MAP,
    BOOK_PATTERNS,
    SUBJECT_NAMES,
    PRACTICE_PAGE_NUMBERS,
)

logger = structlog.get_logger(__name__)


# ============================================
# Helper Functions
# ============================================

def _normalize_vietnamese(text: str) -> str:
    """Normalize Vietnamese text for matching."""
    return text.lower().strip()


def _is_theory_request(normalized_query: str) -> bool:
    """Check if query is a theory request."""
    return any(kw in normalized_query for kw in THEORY_KEYWORDS)


def _is_practice_request(normalized_query: str) -> bool:
    """Check if query is a practice request."""
    return any(kw in normalized_query for kw in PRACTICE_KEYWORDS)


def _detect_book(message: str) -> Optional[str]:
    """Detect book/subject from message.

    Uses unidecode to normalize Vietnamese text with mixed accents.
    E.g., 'tri tuệ nhân tạo' → 'tri tue nhan tao' for matching.
    """
    from unidecode import unidecode

    # Normalize with unidecode to handle mixed accent cases
    normalized = unidecode(message.lower().strip())
    for book, pattern in BOOK_PATTERNS.items():
        if re.search(pattern, normalized, re.IGNORECASE):
            return book
    return None


def _extract_class_lesson(query: str) -> Tuple[Optional[int], Optional[int]]:
    """Extract class and lesson numbers from query.

    Returns:
        Tuple of (class_num, lesson_num) or (None, None) if not found
    """
    normalized = _normalize_vietnamese(query)

    # Match class number
    class_match = re.search(r'(?:lớp|lop|lốp|lơp)\s*(\d+)', normalized, re.IGNORECASE)

    # Match lesson number
    lesson_match = re.search(r'(?:bài|bai|bải|baif)\s*(\d+)', normalized, re.IGNORECASE)

    class_num = int(class_match.group(1)) if class_match else None
    lesson_num = int(lesson_match.group(1)) if lesson_match else None

    return class_num, lesson_num


def _load_th_data() -> Dict[str, Dict[str, Any]]:
    """Load practice data from AI_TH_data directory."""
    th_data: Dict[str, Dict[str, Any]] = {}

    # Determine the data directory path
    # In Docker (mcp-tools-learning): /app/data/AI_TH_data
    # Locally: various paths
    possible_paths = [
        Path("/app/data/AI_TH_data"),  # Docker path for mcp-tools-learning
        Path(__file__).parent.parent.parent.parent.parent.parent.parent / "app" / "data" / "AI_TH_data",
        Path("app/data/AI_TH_data"),  # Local path
    ]

    parent_dir = None
    for path in possible_paths:
        if path.exists():
            parent_dir = path
            break

    if not parent_dir or not parent_dir.exists():
        logger.warning("th_data_dir_not_found", paths=[str(p) for p in possible_paths])
        return th_data

    logger.info("th_data_loading", path=str(parent_dir))

    try:
        class_folders = [name for name in os.listdir(parent_dir)
                        if os.path.isdir(os.path.join(parent_dir, name))]

        for cl in class_folders:
            lesson_folders = [name for name in os.listdir(os.path.join(parent_dir, cl))
                            if os.path.isdir(os.path.join(parent_dir, cl, name))]
            cl_dict: Dict[str, Any] = {}

            for lesson in lesson_folders:
                lesson_path = os.path.join(parent_dir, cl, lesson)
                js_path = os.path.join(lesson_path, "out.json")

                if os.path.exists(js_path):
                    with open(js_path, 'r', encoding='utf-8') as f:
                        json_data = json.load(f)
                    # Extract lesson number from folder name (e.g., "TH_L1_BAI_5" -> "5")
                    lesson_num = lesson.split("_")[-1]
                    cl_dict[lesson_num] = json_data

            th_data[cl] = cl_dict

        logger.info("th_data_loaded", classes=list(th_data.keys()),
                   total_lessons=sum(len(v) for v in th_data.values()))
    except Exception as e:
        logger.error("th_data_load_error", error=str(e))

    return th_data


# ============================================
# ContentService Class
# ============================================

class ContentService:
    """Service for handling content requests (theory, practice, SCORM)."""

    def __init__(self):
        """Initialize ContentService."""
        self._th_data: Optional[Dict[str, Dict[str, Any]]] = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the service by loading data."""
        if not self._initialized:
            self._th_data = _load_th_data()
            self._initialized = True
            logger.info("content_service_initialized")

    @property
    def th_data(self) -> Dict[str, Dict[str, Any]]:
        """Get practice data, loading if necessary."""
        if self._th_data is None:
            self.initialize()
        return self._th_data or {}

    async def fetch_book_pdf(
        self,
        query: str,
        default_subject: Optional[str] = None,
        content_type: str = "auto",
    ) -> Dict[str, Any]:
        """
        Fetch PDF URL for book content.

        Multi-turn conversation flow (priority order):
        1. For ttnt only: Ask LT/TH if not specified in query
        2. Ask for class (lớp) if missing
        3. Ask for lesson (bài) if missing

        Args:
            query: User query containing class, lesson, subject info
            default_subject: Default subject if not detected
            content_type: Content type (auto, general, LT, TH)

        Returns:
            Dict with pdf_url, reply, class_num, lesson_num, subject, content_type
            or {"found": False, "reply": "..."} for clarification
        """
        normalized = _normalize_vietnamese(query)
        logger.info("fetch_book_pdf_start", query=query[:50], content_type=content_type)

        # Extract class and lesson
        class_num, lesson_num = _extract_class_lesson(query)
        logger.info("fetch_book_pdf_params", class_num=class_num, lesson_num=lesson_num)

        # Detect subject/book, fallback to default_subject
        detected_subject = _detect_book(query) or default_subject

        # Step 1: If no subject, ask for subject
        if not detected_subject:
            # Build partial info string
            info_parts = []
            if class_num:
                info_parts.append(f"lớp {class_num}")
            if lesson_num:
                info_parts.append(f"bài {lesson_num}")
            info_str = " ".join(info_parts) if info_parts else ""

            if info_str:
                reply = f"Bạn muốn xem sách {info_str} của môn nào? (Trí tuệ nhân tạo, Văn hóa nghệ thuật, Hành trình lý tưởng, hoặc Sống đẹp)"
            else:
                reply = "Bạn muốn xem sách môn nào? (Trí tuệ nhân tạo, Văn hóa nghệ thuật, Hành trình lý tưởng, hoặc Sống đẹp)"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_subject",
                "class_num": class_num,
                "lesson_num": lesson_num,
            }

        display_name = SUBJECT_NAMES.get(detected_subject, detected_subject)

        # Step 2: For ttnt only - check if user specified theory/practice
        # Only ask if content_type is auto AND user didn't specify in query
        is_theory = _is_theory_request(normalized)
        is_practice = _is_practice_request(normalized)

        if detected_subject == "ttnt" and content_type == "auto":
            if not is_theory and not is_practice:
                # User didn't specify, ask them (only for ttnt)
                info_parts = []
                if class_num:
                    info_parts.append(f"lớp {class_num}")
                if lesson_num:
                    info_parts.append(f"bài {lesson_num}")
                info_str = " ".join(info_parts) if info_parts else ""

                if info_str:
                    reply = f"Bạn muốn xem sách lý thuyết hay thực hành {info_str} môn {display_name}?"
                else:
                    reply = f"Bạn muốn xem sách lý thuyết hay thực hành môn {display_name}?"
                return {
                    "found": False,
                    "reply": reply,
                    "reason": "missing_content_type",
                    "subject": detected_subject,
                    "class_num": class_num,
                    "lesson_num": lesson_num,
                }

        # Step 3: Check for class and lesson
        # If both missing, ask both at once. If only one missing, ask for that one.
        if not class_num and not lesson_num:
            # Both missing - ask for both at once
            if detected_subject == "ttnt":
                type_text = "thực hành" if is_practice else "lý thuyết"
                reply = f"Bạn muốn xem sách của lớp mấy, bài mấy? (sách {type_text} môn {display_name})"
            else:
                reply = f"Bạn muốn xem sách của lớp mấy, bài mấy? (sách môn {display_name})"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_class_and_lesson",
                "subject": detected_subject,
            }

        if not class_num:
            # Only class missing
            if detected_subject == "ttnt":
                type_text = "thực hành" if is_practice else "lý thuyết"
                reply = f"Bạn muốn xem sách của lớp mấy? (sách {type_text} bài {lesson_num} môn {display_name})"
            else:
                reply = f"Bạn muốn xem sách của lớp mấy? (sách bài {lesson_num} môn {display_name})"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_class",
                "subject": detected_subject,
                "lesson_num": lesson_num,
            }

        # Validate class range
        if not (1 <= class_num <= 12):
            return {
                "found": False,
                "reply": f"AI Buddy không có chương trình lớp {class_num} đâu. Bạn kiểm tra lại xem mình đang học lớp mấy nhé",
                "reason": "invalid_class"
            }

        if not lesson_num:
            # Only lesson missing
            if detected_subject == "ttnt":
                type_text = "thực hành" if is_practice else "lý thuyết"
                reply = f"Bạn muốn xem bài mấy? (sách {type_text} lớp {class_num} môn {display_name})"
            else:
                reply = f"Bạn muốn xem bài mấy? (sách lớp {class_num} môn {display_name})"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_lesson",
                "subject": detected_subject,
                "class_num": class_num,
            }

        # All info available - determine content type
        detected_content_type = content_type
        if content_type == "auto":
            if detected_subject == "ttnt":
                detected_content_type = "TH" if is_practice else "LT"
            else:
                detected_content_type = "general"

        # Generate PDF URL
        pdf_url = f"/book/{detected_subject}/{class_num}/{detected_content_type}/{lesson_num}"

        logger.info(
            "fetch_book_pdf_success",
            subject=detected_subject,
            class_num=class_num,
            lesson_num=lesson_num,
            content_type=detected_content_type,
            pdf_url=pdf_url,
        )

        # Generate reply based on content type
        if detected_content_type == "TH":
            reply = f"Được thôi! Tôi sẽ gửi cho bạn bài thực hành bài {lesson_num} lớp {class_num} môn {display_name}."
        else:
            reply = f"Được thôi! Tôi sẽ gửi cho bạn lý thuyết bài {lesson_num} lớp {class_num} môn {display_name}."

        return {
            "found": True,
            "pdf_url": pdf_url,
            "reply": reply,
            "subject": detected_subject,
            "class_num": class_num,
            "lesson_num": lesson_num,
            "content_type": detected_content_type,
        }

    async def fetch_practice_data(
        self,
        query: str,
        default_subject: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch practice data with PDF URL.

        Args:
            query: User query containing class, lesson info
            default_subject: Default subject if not detected

        Returns:
            Dict with data, type, pdf_url, reply, page_number
            or error message if not found
        """
        normalized = _normalize_vietnamese(query)
        logger.info("fetch_practice_data_start", query=query[:50])

        # Check if it's a practice request
        is_practice = _is_practice_request(normalized)
        if not is_practice:
            return {"found": False, "reason": "not_practice_request"}

        # Extract class and lesson
        class_num, lesson_num = _extract_class_lesson(query)
        logger.info("fetch_practice_data_params", class_num=class_num, lesson_num=lesson_num)

        # Need both class and lesson - ask for missing info
        if not class_num and not lesson_num:
            # Both missing - ask for both at once
            return {
                "found": False,
                "reply": "Bạn muốn xem bài tập thực hành của lớp mấy, bài mấy? (môn Trí tuệ nhân tạo)",
                "reason": "missing_class_and_lesson"
            }

        if not class_num:
            # Only class missing
            return {
                "found": False,
                "reply": f"Bạn muốn xem bài tập thực hành của lớp mấy? (bài {lesson_num} môn Trí tuệ nhân tạo)",
                "reason": "missing_class"
            }

        if not lesson_num:
            # Only lesson missing
            return {
                "found": False,
                "reply": f"Bạn muốn xem bài tập thực hành bài mấy? (lớp {class_num} môn Trí tuệ nhân tạo)",
                "reason": "missing_lesson"
            }

        # Validate class range
        if not (1 <= class_num <= 12):
            return {
                "found": False,
                "reply": f"AI Buddy không có chương trình lớp {class_num} đâu. Bạn kiểm tra lại xem mình đang học lớp mấy nhé",
                "reason": "invalid_class"
            }

        # Detect subject/book, fallback to default_subject
        detected_subject = _detect_book(query) or default_subject

        if not detected_subject:
            # No subject detected - practice only supports TTNT, auto-assume TTNT
            # Since only TTNT has practice content, we can open directly without asking
            detected_subject = "ttnt"
            logger.info(
                "practice_auto_assume_ttnt",
                class_num=class_num,
                lesson_num=lesson_num,
                reason="only_ttnt_has_practice"
            )

        display_name = SUBJECT_NAMES.get(detected_subject, detected_subject)

        # Practice is only supported for ttnt currently
        if detected_subject != "ttnt":
            return {
                "found": False,
                "reply": f"Xin lỗi, bài tập thực hành chưa được hỗ trợ cho môn {display_name}. Hiện tại chỉ hỗ trợ môn Trí tuệ nhân tạo.",
                "reason": "unsupported_subject"
            }

        # Get lesson data from TH_DATA
        lesson_data = None
        if str(class_num) in self.th_data and str(lesson_num) in self.th_data[str(class_num)]:
            lesson_data = self.th_data[str(class_num)][str(lesson_num)]
            logger.info(
                "practice_data_found",
                class_num=class_num,
                lesson_num=lesson_num,
            )
        else:
            logger.warning(
                "practice_data_not_found",
                class_num=class_num,
                lesson_num=lesson_num,
                available_classes=list(self.th_data.keys()),
            )
            return {
                "found": False,
                "reply": f"Xin lỗi, không tồn tại tài liệu thực hành cho bài {lesson_num} lớp {class_num} môn {display_name}.",
                "reason": "data_not_found"
            }

        # Generate PDF URL for practice (TH subdirectory)
        pdf_url = f"/book/{detected_subject}/{class_num}/TH/{lesson_num}"

        # Get page number from PRACTICE_PAGE_NUMBERS
        page_number = PRACTICE_PAGE_NUMBERS.get(str(class_num), {}).get(str(lesson_num), 1)

        logger.info(
            "fetch_practice_data_success",
            subject=detected_subject,
            class_num=class_num,
            lesson_num=lesson_num,
            pdf_url=pdf_url,
            page_number=page_number,
        )

        return {
            "found": True,
            "data": lesson_data,
            "type": "btth",
            "pdf_url": pdf_url,
            "reply": "",
            "page_number": page_number,
        }

    async def fetch_scorm_data(
        self,
        query: str,
        default_subject: str = "ttnt",
    ) -> Dict[str, Any]:
        """
        Fetch SCORM/digital learning content from LMS.

        Args:
            query: User query with SCORM pattern
            default_subject: Default subject if not detected

        Returns:
            Dict with type=scorm, lms_data, reply
            or error/guidance message
        """
        from unidecode import unidecode

        # Normalize query for pattern matching
        normalized_query = unidecode(query.lower().strip())
        logger.info("fetch_scorm_data_start", query=normalized_query[:50])

        # Check for SCORM keywords first
        scorm_keywords = ["scorm", "hoc lieu", "học liệu", "bai giang", "bài giảng"]
        is_scorm_request = any(kw in normalized_query for kw in scorm_keywords)
        if not is_scorm_request:
            return {"found": False, "reason": "not_scorm_request"}

        # Try to extract class and lesson from pattern or generic extraction
        scorm_match = SCORM_PATTERN.search(normalized_query)
        if scorm_match:
            if scorm_match.group(1) and scorm_match.group(2):
                class_num = int(scorm_match.group(1))
                lesson_num = int(scorm_match.group(2))
            else:
                lesson_num = int(scorm_match.group(3))
                class_num = int(scorm_match.group(4))
        else:
            # Fallback to generic class/lesson extraction
            class_num, lesson_num = _extract_class_lesson(query)

        # Detect subject first for messages
        detected_subject = _detect_book(query) or default_subject
        display_name = SUBJECT_NAMES.get(detected_subject, detected_subject) if detected_subject else None

        # Ask for missing class/lesson
        if not class_num and not lesson_num:
            if display_name:
                reply = f"Bạn muốn xem học liệu của lớp mấy, bài mấy? (môn {display_name})"
            else:
                reply = "Bạn muốn xem học liệu của lớp mấy, bài mấy?"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_class_and_lesson",
                "subject": detected_subject,
            }

        if not class_num:
            if display_name:
                reply = f"Bạn muốn xem học liệu của lớp mấy? (bài {lesson_num} môn {display_name})"
            else:
                reply = f"Bạn muốn xem học liệu của lớp mấy? (bài {lesson_num})"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_class",
                "subject": detected_subject,
                "lesson_num": lesson_num,
            }

        if not lesson_num:
            if display_name:
                reply = f"Bạn muốn xem học liệu bài mấy? (lớp {class_num} môn {display_name})"
            else:
                reply = f"Bạn muốn xem học liệu bài mấy? (lớp {class_num})"
            return {
                "found": False,
                "reply": reply,
                "reason": "missing_lesson",
                "subject": detected_subject,
                "class_num": class_num,
            }

        logger.info("fetch_scorm_data_params", class_num=class_num, lesson_num=lesson_num)

        # Subject already detected above, check if missing
        if not detected_subject:
            # No subject detected and no default provided, ask user to specify
            return {
                "found": False,
                "reply": f"Bạn muốn xem học liệu lớp {class_num} bài {lesson_num} của môn nào? (Trí tuệ nhân tạo, Văn hóa nghệ thuật, Hành trình lý tưởng, hoặc Sống đẹp)",
                "reason": "missing_subject",
                "class_num": class_num,
                "lesson_num": lesson_num,
            }

        # Map subject to SCORM API format (display_name already set above)
        scorm_subject = SCORM_SUBJECT_MAP.get(detected_subject, detected_subject.upper())
        if not display_name:
            display_name = SUBJECT_NAMES.get(detected_subject, detected_subject)

        logger.info(
            "fetch_scorm_data_calling_api",
            subject=scorm_subject,
            class_num=class_num,
            lesson_num=lesson_num,
        )

        # Call SCORM API
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                scorm_payload = {
                    "grade": str(class_num),
                    "subject": scorm_subject,
                    "lesson": str(lesson_num)
                }

                response = await client.post(SCORM_API_URL, json=scorm_payload)
                response.raise_for_status()

                scorm_data = response.json()
                logger.info("fetch_scorm_data_api_response", response=scorm_data)

                # Extract info from response for reply
                if "lms_data" in scorm_data and "data" in scorm_data["lms_data"]:
                    item = scorm_data["lms_data"]["data"][0]
                    grade = item.get("grade", class_num)
                    lesson = item.get("lesson", lesson_num)

                    scorm_data["reply"] = f"Đây là bài học SCORM cho lớp {grade}, môn {display_name}, bài {lesson}."
                else:
                    scorm_data["reply"] = f"Đây là bài học SCORM cho lớp {class_num}, môn {display_name}, bài {lesson_num}."

                scorm_data["found"] = True
                scorm_data["type"] = "scorm"
                return scorm_data

        except httpx.HTTPStatusError as e:
            logger.error("fetch_scorm_data_http_error", status_code=e.response.status_code, error=str(e))
            return {
                "found": False,
                "reply": "Xin lỗi, đã có lỗi khi truy cập vào hệ thống SCORM.",
                "status": "error",
                "error": {"code": "SCORM_API_FAILURE", "message": str(e)}
            }
        except Exception as e:
            logger.error("fetch_scorm_data_error", error=str(e))
            return {
                "found": False,
                "reply": "Xin lỗi, đã có lỗi khi truy cập vào hệ thống SCORM.",
                "status": "error",
                "error": {"code": "SCORM_API_FAILURE", "message": str(e)}
            }


# ============================================
# Global Service Instance
# ============================================
_content_service: Optional[ContentService] = None


def get_content_service() -> ContentService:
    """Get or create global ContentService instance."""
    global _content_service
    if _content_service is None:
        _content_service = ContentService()
        _content_service.initialize()
    return _content_service
