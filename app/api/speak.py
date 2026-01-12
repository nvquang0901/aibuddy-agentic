"""
Speak API
Endpoints for TTS (Text-to-Speech) and STT (Speech-to-Text) services.
Proxies requests to MCP Tools External service.
"""
from typing import Optional, List
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import structlog
import httpx

from ..config import get_endpoints_config, get_performance_config
from ..http import HTTPClientManager

logger = structlog.get_logger(__name__)


def _get_user_friendly_error(error: Exception) -> str:
    """Convert technical error to user-friendly message."""
    error_str = str(error).lower()

    if "timeout" in error_str or "timed out" in error_str:
        return "Yêu cầu mất quá nhiều thời gian. Vui lòng thử lại."

    if "connection" in error_str and ("refused" in error_str or "error" in error_str):
        return "Dịch vụ giọng nói đang bận. Vui lòng thử lại sau."

    if "file" in error_str and ("size" in error_str or "large" in error_str):
        return "File âm thanh quá lớn. Vui lòng chọn file nhỏ hơn."

    if "format" in error_str or "decode" in error_str or "unsupported" in error_str:
        return "Định dạng âm thanh không hỗ trợ. Vui lòng thử định dạng khác."

    return "Dịch vụ giọng nói đang gặp sự cố. Vui lòng thử lại sau."


speak_router = APIRouter(prefix="/api/speak", tags=["speak"])


# Request/Response Models
class TTSRequest(BaseModel):
    """TTS request model"""
    text: str
    voice: Optional[str] = "alloy"
    use_cache: bool = True
    instructions: Optional[str] = None


class TTSResponse(BaseModel):
    """TTS response model"""
    success: bool
    audio_url: Optional[str] = None
    cached: bool = False
    duration_ms: Optional[float] = None
    error: Optional[str] = None


class STTRequest(BaseModel):
    """STT request model (base64 audio)"""
    audio_data: str  # Base64 encoded audio
    language: str = "vi"
    source_format: Optional[str] = None


class STTResponse(BaseModel):
    """STT response model"""
    success: bool
    text: Optional[str] = None
    language: Optional[str] = None
    duration_ms: Optional[float] = None
    error: Optional[str] = None


class VoiceInfo(BaseModel):
    """Voice information model"""
    id: str
    name: str
    language: Optional[str] = None


class PreprocessRequest(BaseModel):
    """Preprocess request model"""
    text: str


class PreprocessResponse(BaseModel):
    """Preprocess response model"""
    original: str
    processed: str


async def _get_http_client() -> httpx.AsyncClient:
    """Get HTTP client based on feature flag."""
    perf_config = get_performance_config()
    if perf_config.feature_http_pooling_enabled:
        return await HTTPClientManager.get_client()
    return httpx.AsyncClient(timeout=120.0)


async def _make_request(method: str, path: str, **kwargs) -> httpx.Response:
    """Make HTTP request to MCP Tools External service."""
    config = get_endpoints_config()
    perf_config = get_performance_config()
    url = f"{config.mcp_tools_external_url}{path}"

    if perf_config.feature_http_pooling_enabled:
        client = await HTTPClientManager.get_client()
        if method == "GET":
            return await client.get(url, **kwargs)
        elif method == "POST":
            return await client.post(url, **kwargs)
    else:
        async with httpx.AsyncClient(timeout=120.0) as client:
            if method == "GET":
                return await client.get(url, **kwargs)
            elif method == "POST":
                return await client.post(url, **kwargs)


@speak_router.get("/health")
async def speak_health():
    """Health check for speak service"""
    try:
        response = await _make_request("GET", "/health")
        return response.json()
    except Exception as e:
        logger.error("speak_health_check_failed", error=str(e))
        return {
            "status": "unhealthy",
            "error": "Service unavailable"
        }


@speak_router.get("/tts/voices")
async def list_voices():
    """List available TTS voices"""
    try:
        response = await _make_request("GET", "/tts/voices")
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        logger.error("list_voices_failed", status=e.response.status_code)
        raise HTTPException(status_code=e.response.status_code, detail="Failed to get voices")
    except Exception as e:
        logger.error("list_voices_error", error=str(e))
        raise HTTPException(status_code=503, detail=_get_user_friendly_error(e))


@speak_router.post("/tts")
async def text_to_speech(request: TTSRequest):
    """Convert text to speech - returns audio file directly"""
    try:
        response = await _make_request(
            "POST",
            "/tts/generate",
            json=request.model_dump()
        )
        response.raise_for_status()

        # Check if response is audio (binary) or JSON (error)
        content_type = response.headers.get("content-type", "")
        if "audio" in content_type:
            # Return audio file directly like aibuddy-ai
            return StreamingResponse(
                iter([response.content]),
                media_type="audio/mpeg",
                headers={"Content-Disposition": "inline; filename=speech.mp3"}
            )
        else:
            # Try to parse as JSON error response
            try:
                data = response.json()
                if data.get("error"):
                    raise HTTPException(status_code=500, detail=data["error"])
                return TTSResponse(**data)
            except Exception:
                raise HTTPException(status_code=500, detail="Unexpected response format")
    except httpx.HTTPStatusError as e:
        logger.error("tts_failed", status=e.response.status_code, text=request.text[:50])
        error_detail = "TTS service error"
        try:
            error_detail = e.response.json().get("detail", error_detail)
        except Exception:
            pass
        raise HTTPException(status_code=e.response.status_code, detail=error_detail)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("tts_error", error=str(e))
        raise HTTPException(status_code=503, detail=_get_user_friendly_error(e))


@speak_router.post("/tts/preprocess", response_model=PreprocessResponse)
async def preprocess_text(request: PreprocessRequest):
    """Preprocess text for TTS (normalize, expand abbreviations, etc.)"""
    try:
        response = await _make_request(
            "POST",
            "/tts/preprocess",
            json=request.model_dump()
        )
        response.raise_for_status()
        data = response.json()
        return PreprocessResponse(**data)
    except httpx.HTTPStatusError as e:
        logger.error("preprocess_failed", status=e.response.status_code)
        raise HTTPException(status_code=e.response.status_code, detail="Preprocess failed")
    except Exception as e:
        logger.error("preprocess_error", error=str(e))
        raise HTTPException(status_code=503, detail=_get_user_friendly_error(e))


@speak_router.post("/stt", response_model=STTResponse)
async def speech_to_text(request: STTRequest):
    """Convert speech to text (base64 audio input)"""
    try:
        response = await _make_request(
            "POST",
            "/stt/transcribe",
            json=request.model_dump()
        )
        response.raise_for_status()
        data = response.json()
        return STTResponse(**data)
    except httpx.HTTPStatusError as e:
        logger.error("stt_failed", status=e.response.status_code)
        error_detail = "STT service error"
        try:
            error_detail = e.response.json().get("detail", error_detail)
        except Exception:
            pass
        raise HTTPException(status_code=e.response.status_code, detail=error_detail)
    except Exception as e:
        logger.error("stt_error", error=str(e))
        raise HTTPException(status_code=503, detail=_get_user_friendly_error(e))


@speak_router.post("/stt/upload", response_model=STTResponse)
async def speech_to_text_upload(
    file: UploadFile = File(...),
    language: str = Form(default="vi")
):
    """Convert speech to text (file upload)"""
    try:
        config = get_endpoints_config()
        perf_config = get_performance_config()
        url = f"{config.mcp_tools_external_url}/stt/transcribe/upload"

        # Read file content
        file_content = await file.read()

        # Prepare multipart form data
        files = {"file": (file.filename, file_content, file.content_type or "audio/mpeg")}
        data = {"language": language}

        if perf_config.feature_http_pooling_enabled:
            client = await HTTPClientManager.get_client()
            response = await client.post(url, files=files, data=data, timeout=120.0)
        else:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(url, files=files, data=data)

        response.raise_for_status()
        result = response.json()
        return STTResponse(**result)
    except httpx.HTTPStatusError as e:
        logger.error("stt_upload_failed", status=e.response.status_code, filename=file.filename)
        error_detail = "STT service error"
        try:
            error_detail = e.response.json().get("detail", error_detail)
        except Exception:
            pass
        raise HTTPException(status_code=e.response.status_code, detail=error_detail)
    except Exception as e:
        logger.error("stt_upload_error", error=str(e))
        raise HTTPException(status_code=503, detail=_get_user_friendly_error(e))


@speak_router.get("/tts/audio/{filename}")
async def get_audio_file(filename: str):
    """Stream audio file from TTS service"""
    try:
        config = get_endpoints_config()
        perf_config = get_performance_config()
        url = f"{config.mcp_tools_external_url}/tts/audio/{filename}"

        if perf_config.feature_http_pooling_enabled:
            client = await HTTPClientManager.get_client()
            response = await client.get(url)
        else:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.get(url)

        response.raise_for_status()

        return StreamingResponse(
            iter([response.content]),
            media_type="audio/mpeg",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise HTTPException(status_code=404, detail="Audio file not found")
        raise HTTPException(status_code=e.response.status_code, detail="Failed to get audio")
    except Exception as e:
        logger.error("get_audio_error", error=str(e), filename=filename)
        raise HTTPException(status_code=503, detail=_get_user_friendly_error(e))
