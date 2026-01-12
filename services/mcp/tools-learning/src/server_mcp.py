"""
MCP Tools Learning - FastMCP Server
Knowledge base, quiz, vision, and music tools using official MCP SDK 1.25.0
"""

import time
from typing import Optional, List, Literal
import structlog

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# Debug flag for detailed logging
DEBUG_MCP_SERVER = True

from .search_kb import SearchKBService, get_search_kb_service
from .quiz import (
    QuizService,
    EvaluationService,
    HintSystem,
    MultipleChoiceQuestion,
    get_progress_tracker
)
from .vision import VisionService, get_vision_service
from .music import MusicService, get_music_service
from .content import ContentService, get_content_service
from .logging_utils import tool_logged, mcp_log, MCPLogger

logger = structlog.get_logger(__name__)

# Create FastMCP server - disable DNS rebinding protection for Docker internal network
mcp = FastMCP(
    "mcp-tools-learning",
    host="0.0.0.0",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

# Type definitions
SubjectType = Literal["ttnt", "vhnt", "htlt", "sd", "block"]
DifficultyType = Literal["easy", "medium", "hard"]
QuestionTypeStr = Literal["multiple_choice", "true_false", "fill_blank", "essay"]
DetailType = Literal["low", "high", "auto"]
ContentType = Literal["auto", "general", "LT", "TH"]

# Global service instances (lazy initialization)
_search_service: Optional[SearchKBService] = None
_quiz_service: Optional[QuizService] = None
_evaluation_service: Optional[EvaluationService] = None
_hint_system: Optional[HintSystem] = None
_vision_service: Optional[VisionService] = None
_music_service: Optional[MusicService] = None
_content_service: Optional[ContentService] = None


def get_quiz_service() -> QuizService:
    """Get or create quiz service."""
    global _quiz_service
    if _quiz_service is None:
        from .quiz.service import QuizService
        _quiz_service = QuizService()
    return _quiz_service


def get_evaluation_service() -> EvaluationService:
    """Get or create evaluation service."""
    global _evaluation_service
    if _evaluation_service is None:
        from .quiz.evaluator import EvaluationService
        _evaluation_service = EvaluationService()
    return _evaluation_service


def get_hint_system() -> HintSystem:
    """Get or create hint system."""
    global _hint_system
    if _hint_system is None:
        from .quiz.hint_system import HintSystem
        _hint_system = HintSystem()
    return _hint_system


# ============================================
# Knowledge Base Tools (5 tools)
# ============================================

@mcp.tool()
async def kb_embed(text: str) -> dict:
    """
    Generate dense and sparse embeddings for text.

    Args:
        text: The text to embed

    Returns:
        Dict with dense_vector and sparse_vector
    """
    service = get_search_kb_service()
    if not service._initialized:
        service.initialize()

    dense, sparse = await service.embed(text)

    return {
        "dense_vector": dense,
        "sparse_vector": sparse.to_dict() if sparse else {},
        "success": dense is not None
    }


@mcp.tool()
@tool_logged
async def kb_search(
    query: str,
    subject: SubjectType,
    kb_id: int,
    top_k: int = 5
) -> dict:
    """
    Search knowledge base using hybrid vector search.

    Args:
        query: Search query
        subject: Subject code (ttnt, vhnt, htlt, sd, block)
        kb_id: Knowledge base ID (class number 1-12)
        top_k: Number of results to return

    Returns:
        Dict with search results
    """
    mcp_log("debug", "kb_search_params", query=query[:50], subject=subject, kb_id=kb_id, top_k=top_k)

    service = get_search_kb_service()
    if not service._initialized:
        service.initialize()

    results = await service.search(
        query=query,
        subject=subject,
        kb_id=kb_id,
        top_k=top_k
    )

    mcp_log("debug", "kb_search_results", count=len(results))

    return {
        "results": [r.to_dict() for r in results],
        "count": len(results),
        "query": query
    }


@mcp.tool()
async def kb_search_summary(
    class_num: int = 12,
    lesson_num: Optional[int] = None,
    subject: Optional[str] = None
) -> dict:
    """
    Search lesson summaries by class and lesson.

    Args:
        class_num: Class number (1-12), defaults to 12
        lesson_num: Optional lesson number filter
        subject: Optional subject filter

    Returns:
        Dict with summary results
    """
    service = get_search_kb_service()
    if not service._initialized:
        service.initialize()

    results = await service.search_summary(
        class_num=class_num,
        lesson_num=lesson_num,
        subject=subject
    )

    return {
        "results": [r.to_dict() for r in results],
        "count": len(results),
        "class_num": class_num,
        "lesson_num": lesson_num
    }


@mcp.tool()
async def kb_search_qa_bank(
    query: str,
    collection: str,
    top_k: int = 5,
    score_threshold: Optional[float] = None,
    search_type: str = "hybrid"
) -> dict:
    """
    Search QA bank for similar questions.

    Args:
        query: Search query
        collection: QA collection name
        top_k: Number of results to return
        score_threshold: Optional override for score threshold (default: dynamic based on query length)
        search_type: Type of search - "dense", "sparse", or "hybrid" (default: "hybrid")

    Returns:
        Dict with QA search results filtered by threshold
    """
    call_id = f"qa_{int(time.time() * 1000) % 100000}"
    start_time = time.time()

    if DEBUG_MCP_SERVER:
        logger.info(
            f"[MCP-SERVER][{call_id}] kb_search_qa_bank called",
            search_type=search_type,
            collection=collection,
            top_k=top_k,
            query_preview=query[:50] if query else ""
        )

    try:
        # Get service
        svc_start = time.time()
        service = get_search_kb_service()
        if not service._initialized:
            if DEBUG_MCP_SERVER:
                logger.info(f"[MCP-SERVER][{call_id}] Initializing search service...")
            service.initialize()
        svc_time = time.time() - svc_start

        if DEBUG_MCP_SERVER:
            logger.info(f"[MCP-SERVER][{call_id}] Service ready in {svc_time:.3f}s")

        # Perform search
        search_start = time.time()
        results = await service.search_qa_bank(
            query=query,
            collection=collection,
            top_k=top_k,
            score_threshold=score_threshold,
            search_type=search_type
        )
        search_time = time.time() - search_start

        total_time = time.time() - start_time
        if DEBUG_MCP_SERVER:
            logger.info(
                f"[MCP-SERVER][{call_id}] Search completed",
                results_count=len(results),
                search_time=f"{search_time:.3f}s",
                total_time=f"{total_time:.3f}s"
            )

        return {
            "results": [r.to_dict() for r in results],
            "count": len(results),
            "collection": collection
        }

    except Exception as e:
        total_time = time.time() - start_time
        logger.error(
            f"[MCP-SERVER][{call_id}] kb_search_qa_bank FAILED",
            error_type=type(e).__name__,
            error=str(e),
            total_time=f"{total_time:.3f}s",
            exc_info=True
        )
        raise


@mcp.tool()
async def kb_list_collections(prefix: Optional[str] = None) -> dict:
    """
    List available knowledge base collections.

    Args:
        prefix: Optional prefix filter

    Returns:
        Dict with list of collection names
    """
    service = get_search_kb_service()
    if not service._initialized:
        service.initialize()

    collections = await service.list_collections(prefix=prefix)

    return {
        "collections": collections,
        "count": len(collections)
    }


# ============================================
# Quiz Tools (7 tools)
# ============================================

@mcp.tool()
async def create_quiz(
    topic: str,
    subject: SubjectType,
    grade: int = 12,
    count: int = 5,
    difficulty: DifficultyType = "medium",
    types: Optional[List[str]] = None
) -> dict:
    """
    Create a quiz on a topic.

    Args:
        topic: Quiz topic/subject matter
        subject: Subject code (ttnt, vhnt, htlt, sd, block)
        grade: Student grade level (6-12)
        count: Number of questions (1-10)
        difficulty: Difficulty level (easy, medium, hard)
        types: Question types (multiple_choice, true_false, etc.)

    Returns:
        Quiz with questions and metadata
    """
    service = get_quiz_service()
    return await service.create_quiz(
        topic=topic,
        subject=subject,
        grade=grade,
        count=count,
        difficulty=difficulty,
        types=types
    )


@mcp.tool()
async def evaluate_answer(
    question_id: str,
    question: str,
    student_answer: str,
    correct_answer: str,
    question_type: QuestionTypeStr = "multiple_choice"
) -> dict:
    """
    Evaluate a student's answer.

    Args:
        question_id: Question identifier
        question: Question text
        student_answer: Student's submitted answer
        correct_answer: Expected correct answer
        question_type: Type of question (multiple_choice, true_false, essay)

    Returns:
        Evaluation result with score and feedback
    """
    service = get_evaluation_service()
    return await service.evaluate(
        question_id=question_id,
        question=question,
        student_answer=student_answer,
        correct_answer=correct_answer,
        question_type=question_type
    )


@mcp.tool()
async def get_quiz_hint(
    question_id: str,
    question_text: str,
    difficulty: DifficultyType = "medium",
    hint_count: int = 0,
    topic: str = "",
    correct_answer: Optional[str] = None
) -> dict:
    """
    Get a progressive hint for a question.

    Hint progression:
    - Level 0: Generic encouragement
    - Level 1: Question-specific hint
    - Level 2: Topic-related hint
    - Level 3+: Partial answer reveal

    Args:
        question_id: Question identifier
        question_text: The question text
        difficulty: Difficulty level (determines max hints)
        hint_count: Number of hints already given
        topic: Question topic
        correct_answer: Correct answer (for reveal)

    Returns:
        Hint or answer reveal
    """
    # Create a temporary question object
    question = MultipleChoiceQuestion(
        id=question_id,
        question=question_text,
        difficulty=difficulty,
        topic=topic,
        options={"A": "", "B": "", "C": "", "D": ""},
        correct_answer=correct_answer or "A"
    )

    system = get_hint_system()
    return system.get_hint(question, hint_count, correct_answer)


@mcp.tool()
async def get_quiz_progress(
    session_id: str,
    quiz_id: str
) -> dict:
    """
    Get progress for a quiz session.

    Args:
        session_id: User session identifier
        quiz_id: Quiz identifier

    Returns:
        Quiz progress with scores and answers
    """
    tracker = get_progress_tracker()
    progress = tracker.get_progress(session_id, quiz_id)

    if not progress:
        return {
            "found": False,
            "message": "Quiz progress not found"
        }

    return {
        "found": True,
        **progress
    }


@mcp.tool()
async def start_quiz_session(
    session_id: str,
    quiz_id: str,
    total_questions: int
) -> dict:
    """
    Start a new quiz session for progress tracking.

    Args:
        session_id: User session identifier
        quiz_id: Quiz identifier
        total_questions: Total number of questions in quiz

    Returns:
        Initial progress state
    """
    tracker = get_progress_tracker()
    return tracker.start_quiz(session_id, quiz_id, total_questions)


@mcp.tool()
async def record_quiz_answer(
    session_id: str,
    quiz_id: str,
    question_id: str,
    is_correct: bool,
    student_answer: str = "",
    score: float = 0.0
) -> dict:
    """
    Record an answer in quiz progress.

    Args:
        session_id: User session identifier
        quiz_id: Quiz identifier
        question_id: Question identifier
        is_correct: Whether answer is correct
        student_answer: The student's answer
        score: Score for this answer

    Returns:
        Updated progress state
    """
    tracker = get_progress_tracker()
    return tracker.record_answer(
        session_id=session_id,
        quiz_id=quiz_id,
        question_id=question_id,
        is_correct=is_correct,
        student_answer=student_answer,
        score=score
    )


@mcp.tool()
async def complete_quiz_session(
    session_id: str,
    quiz_id: str
) -> dict:
    """
    Complete a quiz session and get final results.

    Args:
        session_id: User session identifier
        quiz_id: Quiz identifier

    Returns:
        Final quiz results with score
    """
    tracker = get_progress_tracker()
    return tracker.complete_quiz(session_id, quiz_id)


# ============================================
# Vision Tools (1 tool)
# ============================================

@mcp.tool()
async def vision_analyze(
    images: List[str],
    prompt: str,
    detail: DetailType = "auto"
) -> dict:
    """
    Analyze images using GPT-4o Vision.

    Supports diagrams, screenshots, handwritten text, and educational content.

    Args:
        images: List of base64-encoded images or URLs (max 5)
        prompt: Question or instruction about the images
        detail: Detail level for image analysis (low, high, auto)

    Returns:
        Analysis result with response text
    """
    service = get_vision_service()
    return await service.analyze(
        images=images,
        prompt=prompt,
        detail=detail
    )


# ============================================
# Music Tools (1 tool)
# ============================================

@mcp.tool()
async def find_music(
    song_name: str,
    threshold: float = 70
) -> dict:
    """
    Search for songs by name using fuzzy matching.

    Returns song info and media URL for playback.

    Args:
        song_name: Song name to search for
        threshold: Minimum match score (0-100)

    Returns:
        Dict with matched song info and media URL
    """
    service = get_music_service()
    return await service.find_music(
        song_name=song_name,
        threshold=threshold
    )


# ============================================
# Content Tools (3 tools)
# ============================================

@mcp.tool()
@tool_logged
async def fetch_book_pdf(
    query: str,
    default_subject: Optional[SubjectType] = None,
    content_type: ContentType = "auto"
) -> dict:
    """
    Fetch PDF URL for educational book content.

    Auto-detects content type from query keywords:
    - Theory keywords (lý thuyết, ly thuyet) -> general
    - Practice keywords (thực hành, bài tập) -> TH

    Subject can be in query (e.g., "mon tri tue nhan tao") or passed as default_subject.

    Args:
        query: User query containing class, lesson, subject info
        default_subject: Subject to use if not detected from query (ttnt, vhnt, htlt, sd)
        content_type: Content type (auto, general, LT, TH)

    Returns:
        Dict with pdf_url, reply, class_num, lesson_num, subject, content_type
        or {found: False} if subject is missing
    """
    mcp_log("debug", "fetch_book_pdf_params", query=query[:50], default_subject=default_subject, content_type=content_type)
    service = get_content_service()
    result = await service.fetch_book_pdf(
        query=query,
        default_subject=default_subject,
        content_type=content_type
    )
    mcp_log("debug", "fetch_book_pdf_result", found=result.get("found", True))
    return result


@mcp.tool()
@tool_logged
async def fetch_practice_data(
    query: str,
    default_subject: Optional[SubjectType] = None
) -> dict:
    """
    Fetch practice data with exercises for a lesson.

    Currently only supports subject 'ttnt' (Trí tuệ nhân tạo).
    Subject can be in query or passed as default_subject.

    Args:
        query: User query containing class, lesson info
        default_subject: Subject to use if not detected from query

    Returns:
        Dict with data, type, pdf_url, page_number
        or error message if subject is missing
    """
    mcp_log("debug", "fetch_practice_data_params", query=query[:50], default_subject=default_subject)
    service = get_content_service()
    result = await service.fetch_practice_data(
        query=query,
        default_subject=default_subject
    )
    mcp_log("debug", "fetch_practice_data_result", type=result.get("type"))
    return result


@mcp.tool()
@tool_logged
async def fetch_scorm_data(
    query: str,
    default_subject: Optional[SubjectType] = None
) -> dict:
    """
    Fetch SCORM/digital learning content from LMS.

    Pattern: "scorm lop X bai Y" or "hoc lieu (so) lop X bai Y"
    Subject can be in query (e.g., "mon tri tue nhan tao") or passed as default_subject.

    Args:
        query: User query with SCORM pattern (class, lesson, optionally subject)
        default_subject: Subject to use if not detected from query (ttnt, vhnt, htlt, sd)

    Returns:
        Dict with type=scorm, lms_data, reply
        or error/guidance message if subject is missing
    """
    mcp_log("debug", "fetch_scorm_data_params", query=query[:50], default_subject=default_subject)
    service = get_content_service()
    result = await service.fetch_scorm_data(
        query=query,
        default_subject=default_subject
    )
    mcp_log("debug", "fetch_scorm_data_result", type=result.get("type"))
    return result


# ============================================
# Server Entry Point
# ============================================

from contextlib import asynccontextmanager
from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
import uuid


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Middleware to capture X-Request-ID header for end-to-end tracing.

    Reads X-Request-ID from incoming HTTP headers and makes it available
    to MCP tools via logging_utils context.
    """

    async def dispatch(self, request: Request, call_next):
        from .logging_utils import (
            REQUEST_ID_HEADER,
            set_http_request_id,
            clear_http_request_context,
        )

        # Capture X-Request-ID from incoming header
        request_id = request.headers.get(REQUEST_ID_HEADER)

        if request_id:
            set_http_request_id(request_id)
            if DEBUG_MCP_SERVER:
                logger.debug(
                    f"[REQUEST-ID] Captured from header",
                    request_id=request_id,
                    path=request.url.path,
                )

        try:
            response = await call_next(request)

            # Include request ID in response header
            if request_id:
                response.headers[REQUEST_ID_HEADER] = request_id

            return response
        finally:
            clear_http_request_context()


class MCPSessionLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware to log MCP session activity."""

    async def dispatch(self, request: Request, call_next):
        # Only log MCP endpoints
        if "/mcp" in request.url.path:
            request_id = str(uuid.uuid4())[:8]
            method = request.method
            path = request.url.path

            # Get session ID from header if present
            mcp_session_id = request.headers.get("mcp-session-id", "new")

            if DEBUG_MCP_SERVER:
                logger.info(
                    f"[MCP-SESSION][{request_id}] Request started",
                    method=method,
                    path=path,
                    mcp_session=mcp_session_id
                )

            start_time = time.time()
            try:
                response = await call_next(request)
                elapsed = time.time() - start_time

                # Get session ID from response if set
                response_session = response.headers.get("mcp-session-id", mcp_session_id)

                if DEBUG_MCP_SERVER:
                    logger.info(
                        f"[MCP-SESSION][{request_id}] Request completed",
                        method=method,
                        status=response.status_code,
                        elapsed=f"{elapsed:.3f}s",
                        mcp_session=response_session
                    )

                return response

            except Exception as e:
                elapsed = time.time() - start_time
                logger.error(
                    f"[MCP-SESSION][{request_id}] Request FAILED",
                    method=method,
                    error_type=type(e).__name__,
                    error=str(e),
                    elapsed=f"{elapsed:.3f}s"
                )
                raise
        else:
            return await call_next(request)


async def health_check(request):
    """Health check endpoint."""
    return JSONResponse({"status": "healthy", "service": "mcp-tools-learning"})


def _warmup_embedding_model_sync():
    """Pre-warm embedding model at startup (sync version).

    Only loads models synchronously - doesn't call async embed to avoid blocking.
    The first actual embed request will still benefit from pre-loaded models.
    """
    warmup_start = time.time()
    try:
        service = get_search_kb_service()
        # Initialize service (loads models into memory)
        if not service._initialized:
            service.initialize()

        warmup_time = time.time() - warmup_start
        logger.info(
            "embedding_model_warmed",
            warmup_time_seconds=round(warmup_time, 3),
            mode="sync_init_only"
        )
        return True
    except Exception as e:
        warmup_time = time.time() - warmup_start
        logger.warning(
            "embedding_warmup_failed",
            error=str(e),
            warmup_time_seconds=round(warmup_time, 3)
        )
        return False


@asynccontextmanager
async def lifespan(app):
    """Lifespan context manager for MCP session manager."""
    async with mcp.session_manager.run():
        logger.info("MCP Tools Learning server started", debug_enabled=DEBUG_MCP_SERVER)

        # Pre-warm embedding model (sync only - loads models into memory)
        # This avoids blocking startup with async cache init
        _warmup_embedding_model_sync()

        yield
        logger.info("MCP Tools Learning server stopping")


# Create ASGI app with health endpoint and lifespan
_mcp_app = mcp.streamable_http_app()
app = Starlette(
    routes=[
        Route("/health", health_check),
        Mount("/", app=_mcp_app),
    ],
    lifespan=lifespan,
)

# Add middlewares (order matters - later middleware wraps earlier)
# RequestIdMiddleware captures X-Request-ID header for tracing
# MCPSessionLoggingMiddleware logs MCP session activity
app.add_middleware(MCPSessionLoggingMiddleware)
app.add_middleware(RequestIdMiddleware)  # Runs first (outermost)


def main():
    """Run the MCP server."""
    import uvicorn

    logger.info("Starting MCP Tools Learning server")
    uvicorn.run(app, host="0.0.0.0", port=8004)


if __name__ == "__main__":
    main()
