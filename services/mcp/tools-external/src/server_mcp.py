"""
MCP Tools External - FastMCP Server
TTS, STT, PDF, and LMS tools using official MCP SDK 1.25.0
"""

from typing import Optional, Literal
import structlog

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .tts import get_tts_service, preprocess_text, SUPPORTED_VOICES
from .stt import get_stt_service
from .pdf import get_pdf_service
from .lms import get_lms_service

logger = structlog.get_logger(__name__)


def _get_user_friendly_error(error: Exception) -> str:
    """Convert technical error to user-friendly message for MCP services."""
    error_str = str(error).lower()

    if "timeout" in error_str or "timed out" in error_str:
        return "Service timeout. Please try again."

    if "connection" in error_str:
        return "Service temporarily unavailable."

    if "audio" in error_str or "format" in error_str:
        return "Audio format error. Please try a different file."

    return "Service error. Please try again."


# Create FastMCP server - disable DNS rebinding protection for Docker internal network
mcp = FastMCP(
    "mcp-tools-external",
    host="0.0.0.0",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

# Subject types
SubjectType = Literal["ttnt", "vhnt", "htlt", "sd", "block"]
LessonType = Literal["LT", "TH"]
LMSSubjectType = Literal["TTNT", "VHNT", "HTLT", "SDTGBH"]


# ============================================
# TTS Tools
# ============================================

@mcp.tool()
async def tts_generate(
    text: str,
    voice: str = "alloy",
    use_cache: bool = True,
    instructions: Optional[str] = None
) -> dict:
    """
    Generate speech from text using OpenAI TTS.

    Args:
        text: Text to convert to speech
        voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer)
        use_cache: Check cache first before generating
        instructions: Custom voice instructions

    Returns:
        Dict with audio_url or base64 audio data
    """
    service = get_tts_service()
    result = await service.generate_speech(
        text=text,
        voice=voice,
        use_cache=use_cache,
        instructions=instructions
    )
    return result


@mcp.tool()
async def stt_transcribe(
    audio_data: str,
    language: str = "vi",
    source_format: str = "webm"
) -> dict:
    """
    Transcribe speech to text using OpenAI Whisper.

    Args:
        audio_data: Base64-encoded audio data
        language: Language code (default: vi for Vietnamese)
        source_format: Audio format (webm, mp3, wav)

    Returns:
        Dict with transcribed text
    """
    service = get_stt_service()
    result = await service.transcribe(
        audio_data=audio_data,
        language=language,
        source_format=source_format
    )
    return result


@mcp.tool()
async def tts_list_voices() -> dict:
    """
    List available TTS voices.

    Returns:
        Dict with list of available voices and their descriptions
    """
    return {
        "voices": SUPPORTED_VOICES,
        "descriptions": {
            "alloy": "Neutral and balanced",
            "echo": "Warm and conversational",
            "fable": "Expressive and dynamic",
            "onyx": "Deep and authoritative",
            "nova": "Friendly and upbeat",
            "shimmer": "Clear and professional"
        }
    }


@mcp.tool()
async def tts_preprocess(text: str) -> dict:
    """
    Preprocess text for TTS (handle special characters, LaTeX, etc.).

    Args:
        text: Text to preprocess

    Returns:
        Dict with preprocessed text
    """
    processed = preprocess_text(text)
    return {
        "original": text,
        "processed": processed,
        "changed": text != processed
    }


# ============================================
# PDF Tools
# ============================================

@mcp.tool()
async def get_pdf_book(
    subject: SubjectType,
    class_id: str,
    lesson_type: LessonType,
    lesson: int,
    return_url: bool = True
) -> dict:
    """
    Get PDF book/lesson content from MinIO storage.

    Args:
        subject: Subject code (ttnt, vhnt, htlt, sd, block)
        class_id: Class/grade ID (1-12)
        lesson_type: Lesson type - LT (Lý thuyết) or TH (Thực hành)
        lesson: Lesson number
        return_url: If True, return presigned URL; if False, return base64 content

    Returns:
        Dict with PDF URL or content
    """
    service = get_pdf_service()

    if return_url:
        result = await service.get_pdf_url(subject, class_id, lesson_type, lesson)
    else:
        result = await service.get_pdf_content(subject, class_id, lesson_type, lesson)

    return result


@mcp.tool()
async def minio_exists(
    subject: SubjectType,
    class_id: str,
    lesson_type: LessonType,
    lesson: int
) -> dict:
    """
    Check if a PDF file exists in MinIO storage.

    Args:
        subject: Subject code (ttnt, vhnt, htlt, sd, block)
        class_id: Class/grade ID (1-12)
        lesson_type: Lesson type - LT (Lý thuyết) or TH (Thực hành)
        lesson: Lesson number

    Returns:
        Dict with exists flag and file path
    """
    service = get_pdf_service()
    exists = await service.check_pdf_exists(subject, class_id, lesson_type, lesson)

    return {
        "exists": exists,
        "subject": subject,
        "class_id": class_id,
        "lesson_type": lesson_type,
        "lesson": lesson
    }


# ============================================
# LMS Tools
# ============================================

@mcp.tool()
async def lms_get_scorm_url(
    class_num: int,
    lesson_num: int,
    subject: LMSSubjectType = "TTNT",
    user_id: str = "anonymous"
) -> dict:
    """
    Get SCORM launch URL for interactive learning content (học liệu số).

    Args:
        class_num: Class number (1-12)
        lesson_num: Lesson number
        subject: Subject code (TTNT, VHNT, HTLT, SDTGBH)
        user_id: Optional user identifier for tracking

    Returns:
        Dict with SCORM URL and metadata
    """
    service = get_lms_service()
    result = await service.get_scorm_by_lesson(class_num, lesson_num, user_id)
    return result


@mcp.tool()
async def get_practice_data(
    subject: SubjectType,
    class_num: int,
    lesson_num: int
) -> dict:
    """
    Get practice data (bài tập thực hành) for interactive lessons.

    Returns lesson data, PDF URL, and page number matching aibuddy-ai format.

    Args:
        subject: Subject code (ttnt, vhnt, htlt, sd, block)
        class_num: Class number (1-12)
        lesson_num: Lesson number

    Returns:
        Dict with lesson data, PDF URL, and practice information
    """
    pdf_service = get_pdf_service()
    lms_service = get_lms_service()

    # Get PDF URL for practice lesson
    pdf_result = await pdf_service.get_pdf_url(
        subject=subject,
        class_id=str(class_num),
        lesson_type="TH",
        lesson=lesson_num
    )

    # Get SCORM data if available
    scorm_result = await lms_service.get_scorm_by_lesson(
        class_num=class_num,
        lesson_num=lesson_num,
        user_id="anonymous"
    )

    return {
        "subject": subject,
        "class_num": class_num,
        "lesson_num": lesson_num,
        "pdf": pdf_result,
        "scorm": scorm_result,
        "lesson_type": "TH"
    }


# ============================================
# Server Entry Point
# ============================================

from contextlib import asynccontextmanager
import base64
from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse, FileResponse, Response, StreamingResponse
from starlette.requests import Request
import os


async def health_check(request):
    """Health check endpoint."""
    return JSONResponse({"status": "healthy", "service": "mcp-tools-external"})


# ============================================
# REST Endpoints (for speak.py compatibility)
# ============================================

async def rest_tts_generate(request: Request):
    """REST endpoint for TTS generation - true streaming, memory efficient."""
    try:
        body = await request.json()
        text = body.get("text", "")
        voice = body.get("voice", "alloy")
        instructions = body.get("instructions")

        service = get_tts_service()

        # Use generate_stream() - returns async generator for true streaming
        result = await service.generate_stream(
            text=text,
            voice=voice,
            instructions=instructions
        )

        # Return streaming response - chunks flow directly to client
        # Memory is freed as each chunk is sent, not held in RAM
        if result.get("stream"):
            return StreamingResponse(
                result["stream"],
                media_type="audio/mpeg",
                headers={"Content-Disposition": "inline; filename=speech.mp3"}
            )
        else:
            error_msg = result.get("error", "Failed to generate audio")
            return JSONResponse({"error": error_msg}, status_code=500)
    except Exception as e:
        logger.error("rest_tts_generate_error", error=str(e), exc_info=True)
        return JSONResponse({"error": _get_user_friendly_error(e)}, status_code=500)


async def rest_tts_voices(request: Request):
    """REST endpoint for listing TTS voices."""
    service = get_tts_service()
    voices = service.list_voices()
    return JSONResponse(voices)


async def rest_tts_audio(request: Request):
    """REST endpoint to serve audio files."""
    filename = request.path_params["filename"]

    # Security: Validate filename
    safe_filename = os.path.basename(filename)
    if safe_filename != filename or ".." in filename:
        return JSONResponse({"error": "Invalid filename"}, status_code=400)

    service = get_tts_service()
    audio_path = os.path.join(service.config.temp_dir, safe_filename)

    if not os.path.exists(audio_path):
        return JSONResponse({"error": "File not found"}, status_code=404)

    return FileResponse(audio_path, media_type="audio/mpeg", filename=safe_filename)


async def rest_tts_preprocess(request: Request):
    """REST endpoint for text preprocessing."""
    body = await request.json()
    text = body.get("text", "")
    processed = preprocess_text(text)
    return JSONResponse({"original": text, "processed": processed})


async def rest_stt_transcribe(request: Request):
    """REST endpoint for STT transcription."""
    try:
        body = await request.json()
        audio_data = body.get("audio_data", "")
        language = body.get("language", "vi")
        source_format = body.get("source_format", "webm")

        # Decode base64 audio
        audio_bytes = base64.b64decode(audio_data)

        service = get_stt_service()
        result = await service.transcribe(
            audio_data=audio_bytes,
            language=language,
            source_format=source_format
        )

        result["success"] = not bool(result.get("error"))
        return JSONResponse(result)
    except Exception as e:
        logger.error("rest_stt_transcribe_error", error=str(e), exc_info=True)
        return JSONResponse({"success": False, "error": _get_user_friendly_error(e)}, status_code=500)


@asynccontextmanager
async def lifespan(app):
    """Lifespan context manager for MCP session manager."""
    async with mcp.session_manager.run():
        logger.info("MCP Tools External server started")
        yield
        logger.info("MCP Tools External server stopping")


# Create ASGI app with health endpoint, REST endpoints, and MCP
_mcp_app = mcp.streamable_http_app()
app = Starlette(
    routes=[
        Route("/health", health_check),
        # TTS REST endpoints
        Route("/tts/generate", rest_tts_generate, methods=["POST"]),
        Route("/tts/voices", rest_tts_voices, methods=["GET"]),
        Route("/tts/audio/{filename}", rest_tts_audio, methods=["GET"]),
        Route("/tts/preprocess", rest_tts_preprocess, methods=["POST"]),
        # STT REST endpoints
        Route("/stt/transcribe", rest_stt_transcribe, methods=["POST"]),
        # MCP endpoint - mount at root to match tools-internal pattern
        # This avoids 307 redirect issues with /mcp -> /mcp/
        Mount("/", app=_mcp_app),
    ],
    lifespan=lifespan,
)


def main():
    """Run the MCP server."""
    import uvicorn

    logger.info("Starting MCP Tools External server")
    uvicorn.run(app, host="0.0.0.0", port=8003)


if __name__ == "__main__":
    main()
