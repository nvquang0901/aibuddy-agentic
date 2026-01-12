"""Content handlers for theory, practice, and SCORM content."""

import logging
import re
from typing import Any, Dict, Optional, Tuple

from orchestrator.content.mcp_client import (
    MCP_GATEWAY_URL,
    call_mcp_content_tool,
    is_valid_content_result,
    is_clarification_request,
)
from orchestrator.content.session_state import (
    get_session_state_store,
    PendingContentRequest,
    ContentContext,
)

logger = logging.getLogger(__name__)

# Subject detection patterns (Vietnamese with and without diacritics)
SUBJECT_PATTERNS = {
    "ttnt": r"tr[íi]\s*tu[ệe]\s*nh[âa]n\s*t[ạa]o|ttnt|\bai\b|tri\s*tue\s*nhan\s*tao",
    "vhnt": r"v[ăa]n\s*h[óo]a\s*ngh[ệe]\s*thu[ậa]t|vhnt|giao\s*d[ụu]c\s*v[ăa]n\s*h[óo]a|van\s*hoa\s*nghe\s*thuat",
    "htlt": r"h[àa]nh\s*tr[ìi]nh\s*l[ýy]\s*t[ưu][ởo]ng|htlt|tu[ổo]i\s*tr[ẻe]\s*vi[ệe]t\s*nam|hanh\s*trinh\s*ly\s*tuong",
    "sd": r"s[ốo]ng\s*[đd][ẹe]p|sd|g[ưu][ơo]ng\s*b[áa]c\s*h[ồo]|song\s*dep",
}


def _detect_subject_from_answer(answer: str) -> Optional[str]:
    """Detect subject from user's answer to clarification.

    Uses unidecode to normalize Vietnamese text with mixed accents.

    Args:
        answer: User's answer (e.g., "trí tuệ nhân tạo")

    Returns:
        Subject code (ttnt, vhnt, htlt, sd) or None
    """
    try:
        from unidecode import unidecode
        normalized = unidecode(answer.lower().strip())
    except ImportError:
        normalized = answer.lower().strip()

    for subject, pattern in SUBJECT_PATTERNS.items():
        if re.search(pattern, normalized, re.IGNORECASE):
            return subject
    return None


def _detect_content_type_from_answer(answer: str) -> Optional[str]:
    """Detect content type (LT/TH) from user's answer.

    Args:
        answer: User's answer (e.g., "thực hành", "lý thuyết")

    Returns:
        "LT" or "TH" or None
    """
    normalized = answer.lower().strip()

    # Check theory keywords FIRST (more specific patterns)
    # Important: Check longer patterns before short ones to avoid false matches
    # e.g., "lý thuyết" contains "th" which could match practice keyword
    theory_keywords = [
        "lý thuyết", "ly thuyet", "ly thuyết", "lý thuyet",
        "lí thuyết", "li thuyet",
        "theory",
    ]
    for kw in theory_keywords:
        if kw in normalized:
            return "LT"

    # Practice keywords (check after theory)
    practice_keywords = [
        "thực hành", "thuc hanh", "thực hanh", "thuc hành",
        "practice", "bài tập", "bai tap",
    ]
    for kw in practice_keywords:
        if kw in normalized:
            return "TH"

    # Short abbreviations - only match as standalone words
    if re.search(r'\blt\b', normalized):
        return "LT"
    if re.search(r'\bth\b', normalized):
        return "TH"

    return None


def _extract_class_from_answer(answer: str) -> Optional[int]:
    """Extract class number from user's answer.

    Args:
        answer: User's answer (e.g., "lớp 1", "1", "class 3")

    Returns:
        Class number (1-12) or None
    """
    normalized = answer.lower().strip()

    # Match "lop X" or "lớp X" or just a number
    match = re.search(r'(?:lớp|lop|class)?\s*(\d+)', normalized)
    if match:
        class_num = int(match.group(1))
        if 1 <= class_num <= 12:
            return class_num
    return None


def _extract_lesson_from_answer(answer: str) -> Optional[int]:
    """Extract lesson number from user's answer.

    Args:
        answer: User's answer (e.g., "bài 3", "3", "lesson 5")

    Returns:
        Lesson number or None
    """
    normalized = answer.lower().strip()

    # Match "bai X" or "bài X" or just a number
    match = re.search(r'(?:bài|bai|lesson)?\s*(\d+)', normalized)
    if match:
        lesson_num = int(match.group(1))
        if lesson_num >= 1:
            return lesson_num
    return None


class ContentHandler:
    """Handles content retrieval via MCP Gateway.

    Provides methods to fetch theory, practice, and SCORM content
    through MCP Gateway for centralized tool access.
    """

    def __init__(self, mcp_url: Optional[str] = None):
        """Initialize content handler.

        Args:
            mcp_url: Optional MCP URL override (defaults to MCP Gateway)
        """
        self.mcp_url = mcp_url or MCP_GATEWAY_URL

    async def handle_theory(
        self, query: str, subject: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Handle theory request via MCP fetch_book_pdf tool.

        Args:
            query: User query
            subject: Default subject code (None to trigger clarification)

        Returns:
            Content result dict or None
        """
        # Build arguments, only include default_subject if not empty
        arguments = {"query": query, "content_type": "auto"}
        if subject:
            arguments["default_subject"] = subject

        result = await call_mcp_content_tool(
            "fetch_book_pdf",
            arguments,
            mcp_url=self.mcp_url,
        )
        if is_valid_content_result(result):
            logger.info(f"Theory content found: {result.get('pdf_url')}")
            return result
        return None

    async def handle_practice(
        self, query: str, subject: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Handle practice request via MCP fetch_practice_data tool.

        Args:
            query: User query
            subject: Default subject code (None to trigger clarification)

        Returns:
            Content result dict or None
        """
        # Build arguments, only include default_subject if not empty
        arguments = {"query": query}
        if subject:
            arguments["default_subject"] = subject

        result = await call_mcp_content_tool(
            "fetch_practice_data",
            arguments,
            mcp_url=self.mcp_url,
        )
        if is_valid_content_result(result):
            logger.info(
                f"Practice content found: pdf_url={result.get('pdf_url')}, "
                f"type={result.get('type')}"
            )
            return result
        return None

    async def handle_scorm(
        self, query: str, subject: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Handle SCORM request via MCP fetch_scorm_data tool.

        Args:
            query: User query
            subject: Default subject code (None to trigger clarification)

        Returns:
            Content result dict or None
        """
        # Build arguments, only include default_subject if not empty
        arguments = {"query": query}
        if subject:
            arguments["default_subject"] = subject

        result = await call_mcp_content_tool(
            "fetch_scorm_data",
            arguments,
            mcp_url=self.mcp_url,
        )
        if is_valid_content_result(result) or (result and result.get("reply")):
            logger.info(
                f"SCORM content found: has_lms_data={bool(result.get('lms_data'))}"
            )
            return result
        return None

    async def handle_by_intent(
        self, intent: str, query: str, subject: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Handle content by intent type.

        Args:
            intent: Content intent (theory, practice, scorm)
            query: User query
            subject: Default subject code

        Returns:
            Content result dict or None
        """
        handlers = {
            "theory": self.handle_theory,
            "practice": self.handle_practice,
            "scorm": self.handle_scorm,
        }

        handler = handlers.get(intent)
        if handler:
            return await handler(query, subject)
        return None

    async def handle_by_intent_with_session(
        self,
        intent: str,
        query: str,
        session_id: str,
        subject: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Handle content by intent with session state tracking.

        Uses content context from previous successful requests to provide defaults.
        Stores pending request if clarification is needed.
        Saves content context after successful content retrieval.

        Args:
            intent: Content intent (theory, practice, scorm)
            query: User query
            session_id: Session ID for state tracking
            subject: Default subject code (optional)

        Returns:
            Tuple of (content_result, is_clarification)
        """
        store = get_session_state_store()

        # Map intent to tool name
        tool_map = {
            "theory": "fetch_book_pdf",
            "practice": "fetch_practice_data",
            "scorm": "fetch_scorm_data",
        }

        # Get content context for fallback values
        ctx = store.get_content_context(session_id)
        if ctx and ctx.has_context():
            logger.info(
                f"Using content context for session {session_id}: "
                f"subject={ctx.subject}, class={ctx.class_num}, lesson={ctx.lesson_num}"
            )
            # Use context as fallback if not provided
            if not subject and ctx.subject:
                subject = ctx.subject

            # Enrich query with context if it's a simple follow-up
            # e.g., "thuc hanh" -> "thuc hanh lop 1 bai 1"
            query_lower = query.lower()
            is_simple_followup = len(query.split()) <= 3
            has_class_lesson = any(
                kw in query_lower for kw in ["lop", "lớp", "bai", "bài", "class", "lesson"]
            )

            if is_simple_followup and not has_class_lesson:
                # Append class/lesson from context to query
                if ctx.class_num and ctx.lesson_num:
                    query = f"{query} lop {ctx.class_num} bai {ctx.lesson_num}"
                    logger.info(f"Enriched query with context: {query}")

        result = await self.handle_by_intent(intent, query, subject or "")
        if result:
            # Check if this is a clarification request
            if is_clarification_request(result):
                # Store pending request with partial params from result
                partial_params = {
                    "intent": intent,
                    "subject": result.get("subject") or subject,
                    "class_num": result.get("class_num"),
                    "lesson_num": result.get("lesson_num"),
                }
                store.set_pending_request(
                    session_id=session_id,
                    tool_name=tool_map.get(intent, "fetch_book_pdf"),
                    original_query=query,
                    missing_param=result.get("reason", "subject"),
                    partial_params=partial_params,
                )
                logger.info(
                    f"Stored pending content request for session {session_id}: "
                    f"intent={intent}, missing={result.get('reason')}, partial={partial_params}"
                )
                return result, True

            # Save content context after successful retrieval
            # Extract subject, class, lesson from result
            result_subject = result.get("subject") or subject
            result_class = result.get("class_num") or result.get("grade")
            result_lesson = result.get("lesson_num") or result.get("lesson")

            # Try to extract from reply text if not in result fields
            if not result_class or not result_lesson:
                reply = result.get("reply", "")
                import re
                class_match = re.search(r'lớp\s*(\d+)', reply, re.IGNORECASE)
                lesson_match = re.search(r'bài\s*(\d+)', reply, re.IGNORECASE)
                if class_match:
                    result_class = int(class_match.group(1))
                if lesson_match:
                    result_lesson = int(lesson_match.group(1))

            if result_subject or result_class or result_lesson:
                store.set_content_context(
                    session_id=session_id,
                    subject=result_subject,
                    class_num=result_class,
                    lesson_num=result_lesson,
                    intent=intent,
                )

            return result, False
        return None, False

    async def handle_pending_request(
        self, session_id: str, user_answer: str
    ) -> Optional[Dict[str, Any]]:
        """Handle a follow-up answer for a pending content request.

        Handles different missing parameter types:
        - missing_subject: User needs to specify the subject
        - missing_content_type: User needs to specify LT/TH (ttnt only)
        - missing_class: User needs to specify class number
        - missing_lesson: User needs to specify lesson number

        Args:
            session_id: Session ID
            user_answer: User's answer to clarification question

        Returns:
            Content result dict or None if no pending request
        """
        store = get_session_state_store()
        pending = store.get_pending_request(session_id)

        if not pending:
            logger.debug(f"No pending request for session {session_id}")
            return None

        logger.info(
            f"Processing pending request for session {session_id}: "
            f"tool={pending.tool_name}, missing={pending.missing_param}, answer={user_answer[:50]}"
        )

        # Get partial params from previous requests
        partial = pending.partial_params or {}
        detected_subject = partial.get("subject")
        detected_content_type = partial.get("content_type")
        detected_class = partial.get("class_num")
        detected_lesson = partial.get("lesson_num")

        # Extract info based on what was missing
        missing = pending.missing_param

        if missing in ("missing_subject", "subject"):
            detected_subject = _detect_subject_from_answer(user_answer)
            if not detected_subject:
                logger.debug(f"Could not detect subject from: {user_answer}")
                # Don't clear - let user try again
                return None

        elif missing == "missing_content_type":
            detected_content_type = _detect_content_type_from_answer(user_answer)
            if not detected_content_type:
                logger.debug(f"Could not detect content type from: {user_answer}")
                return None

        elif missing == "missing_class_and_lesson":
            # Extract both class and lesson from user's answer
            detected_class = _extract_class_from_answer(user_answer)
            detected_lesson = _extract_lesson_from_answer(user_answer)
            if not detected_class and not detected_lesson:
                logger.debug(f"Could not extract class or lesson from: {user_answer}")
                return None
            # If only got one, that's still progress - will ask for the other

        elif missing == "missing_class":
            detected_class = _extract_class_from_answer(user_answer)
            if not detected_class:
                logger.debug(f"Could not extract class from: {user_answer}")
                return None

        elif missing == "missing_lesson":
            detected_lesson = _extract_lesson_from_answer(user_answer)
            if not detected_lesson:
                logger.debug(f"Could not extract lesson from: {user_answer}")
                return None

        # Build combined query with all extracted info
        query_parts = [pending.original_query, user_answer]
        combined_query = " ".join(query_parts)

        # Build arguments for the tool
        tool_name = pending.tool_name
        arguments = {"query": combined_query}

        if detected_subject:
            arguments["default_subject"] = detected_subject

        if tool_name == "fetch_book_pdf":
            if detected_content_type:
                arguments["content_type"] = detected_content_type
            else:
                arguments["content_type"] = "auto"

        logger.info(f"Calling {tool_name} with args: {arguments}")

        result = await call_mcp_content_tool(
            tool_name,
            arguments,
            mcp_url=self.mcp_url,
        )

        # Check if we need more clarification (multi-step flow)
        if result and is_clarification_request(result):
            # Update pending request with new partial params and missing param
            new_partial = {
                "subject": detected_subject or partial.get("subject"),
                "content_type": detected_content_type or partial.get("content_type"),
                "class_num": detected_class or partial.get("class_num"),
                "lesson_num": detected_lesson or partial.get("lesson_num"),
                "intent": partial.get("intent"),
            }
            store.set_pending_request(
                session_id=session_id,
                tool_name=tool_name,
                original_query=combined_query,
                missing_param=result.get("reason", "unknown"),
                partial_params=new_partial,
            )
            logger.info(
                f"Multi-step clarification: next missing={result.get('reason')}, "
                f"partial={new_partial}"
            )
            return result

        # Clear pending request after successful resolution
        store.clear_pending_request(session_id)

        if is_valid_content_result(result):
            logger.info(
                f"Pending request resolved for session {session_id}: "
                f"tool={tool_name}"
            )
            return result

        return None

    def has_pending_request(self, session_id: str) -> bool:
        """Check if session has a pending content request.

        Args:
            session_id: Session ID

        Returns:
            True if pending request exists
        """
        store = get_session_state_store()
        return store.has_pending_request(session_id)

    def clear_pending_request(self, session_id: str) -> None:
        """Clear pending request for session.

        Args:
            session_id: Session ID
        """
        store = get_session_state_store()
        store.clear_pending_request(session_id)
