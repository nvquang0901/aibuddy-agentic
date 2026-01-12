"""
STT Upload Service
Transcribe uploaded audio files using OpenAI Whisper
"""
import tempfile
from typing import Optional
from pathlib import Path
import structlog
from fastapi import UploadFile
import httpx

logger = structlog.get_logger(__name__)


def _get_openai_config() -> tuple[str, str]:
    """Get OpenAI config from centralized LLMConfig.

    Returns:
        Tuple of (api_key, api_base)
    """
    try:
        from llm_core import get_llm_config
        config = get_llm_config()
        return (
            config.openai_api_key or "",
            config.openai_base_url or "https://api.openai.com/v1",
        )
    except Exception:
        return ("", "https://api.openai.com/v1")


# Configuration - loaded from centralized config
OPENAI_API_KEY, OPENAI_API_BASE = _get_openai_config()
STT_MODEL = "whisper-1"
MAX_AUDIO_SIZE_MB = 25

# Supported audio formats
SUPPORTED_AUDIO_FORMATS = {
    "audio/mpeg",       # MP3
    "audio/mp3",        # MP3 (alternative)
    "audio/wav",        # WAV
    "audio/x-wav",      # WAV (alternative)
    "audio/wave",       # WAV (alternative)
    "audio/x-m4a",      # M4A
    "audio/mp4",        # M4A/MP4
    "audio/m4a",        # M4A
    "audio/webm",       # WebM
    "audio/ogg",        # OGG
    "audio/flac",       # FLAC
}

# File extensions mapping
AUDIO_EXTENSIONS = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}


class STTUploadService:
    """
    Speech-to-Text Service for transcribing uploaded audio files.

    Uses OpenAI Whisper API for accurate transcription,
    with support for Vietnamese and other languages.

    Usage:
        service = STTUploadService()
        text = await service.transcribe(uploaded_file)
    """

    def __init__(
        self,
        api_key: str = OPENAI_API_KEY,
        api_base: str = OPENAI_API_BASE,
        model: str = STT_MODEL,
        max_size_mb: int = MAX_AUDIO_SIZE_MB
    ):
        """
        Initialize STT service.

        Args:
            api_key: OpenAI API key
            api_base: OpenAI API base URL
            model: Whisper model to use
            max_size_mb: Maximum file size in MB
        """
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self._http_client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client"""
        if self._http_client is None:
            from ..main import get_app_config
            timeout = get_app_config().http_timeout_audio
            self._http_client = httpx.AsyncClient(timeout=timeout)
        return self._http_client

    async def close(self):
        """Close HTTP client"""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    def validate_file(self, file: UploadFile) -> tuple[bool, str]:
        """
        Validate file is a supported audio format and size.

        Args:
            file: Uploaded file

        Returns:
            Tuple of (is_valid, error_message)
        """
        content_type = file.content_type or ""
        filename = file.filename or ""

        # Check by content type
        if content_type in SUPPORTED_AUDIO_FORMATS:
            return True, ""

        # Check by file extension
        ext = Path(filename).suffix.lower()
        if ext in AUDIO_EXTENSIONS:
            return True, ""

        return False, f"Unsupported audio format: {content_type}"

    async def transcribe(
        self,
        file: UploadFile,
        language: str = "vi",
        prompt: str = ""
    ) -> str:
        """
        Transcribe audio file to text.

        Args:
            file: Uploaded audio file
            language: Language hint (ISO 639-1, default: Vietnamese)
            prompt: Optional prompt to guide transcription

        Returns:
            Transcribed text

        Raises:
            ValueError: If file type not supported or too large
            RuntimeError: If transcription fails
        """
        is_valid, error = self.validate_file(file)
        if not is_valid:
            raise ValueError(error)

        logger.info(
            "stt_transcribe_start",
            filename=file.filename,
            content_type=file.content_type,
            language=language
        )

        try:
            # Read file content
            content = await file.read()
            await file.seek(0)  # Reset for potential reuse

            # Check size
            if len(content) > self.max_size_bytes:
                raise ValueError(
                    f"File too large: {len(content) / 1024 / 1024:.1f}MB "
                    f"(max: {self.max_size_bytes / 1024 / 1024:.0f}MB)"
                )

            result = await self._transcribe_whisper(
                content,
                file.filename or "audio.mp3",
                language,
                prompt
            )

            logger.info(
                "stt_transcribe_complete",
                filename=file.filename,
                text_length=len(result)
            )

            return result

        except ValueError:
            raise
        except Exception as e:
            logger.error(
                "stt_transcribe_error",
                filename=file.filename,
                error=str(e)
            )
            raise RuntimeError(f"Transcription failed: {str(e)}")

    async def _transcribe_whisper(
        self,
        content: bytes,
        filename: str,
        language: str,
        prompt: str
    ) -> str:
        """
        Transcribe using OpenAI Whisper API.

        Args:
            content: Audio file content
            filename: Original filename
            language: Language hint
            prompt: Transcription prompt

        Returns:
            Transcribed text
        """
        if not self.api_key:
            raise RuntimeError("OpenAI API key not configured")

        # Get file extension for proper handling
        ext = Path(filename).suffix.lower() or ".mp3"

        # Prepare multipart form data
        files = {
            "file": (filename, content, AUDIO_EXTENSIONS.get(ext, "audio/mpeg"))
        }

        data = {
            "model": self.model,
            "language": language,
            "response_format": "text"
        }

        if prompt:
            data["prompt"] = prompt

        client = await self._get_client()

        response = await client.post(
            f"{self.api_base}/audio/transcriptions",
            headers={
                "Authorization": f"Bearer {self.api_key}"
            },
            files=files,
            data=data
        )

        response.raise_for_status()

        return response.text.strip()

    async def transcribe_with_timestamps(
        self,
        file: UploadFile,
        language: str = "vi"
    ) -> dict:
        """
        Transcribe audio with word-level timestamps.

        Args:
            file: Uploaded audio file
            language: Language hint

        Returns:
            Dict with text and segments
        """
        is_valid, error = self.validate_file(file)
        if not is_valid:
            raise ValueError(error)

        try:
            content = await file.read()
            await file.seek(0)

            if len(content) > self.max_size_bytes:
                raise ValueError(f"File too large")

            if not self.api_key:
                raise RuntimeError("OpenAI API key not configured")

            ext = Path(file.filename or "audio.mp3").suffix.lower() or ".mp3"

            files = {
                "file": (file.filename, content, AUDIO_EXTENSIONS.get(ext, "audio/mpeg"))
            }

            data = {
                "model": self.model,
                "language": language,
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word"
            }

            client = await self._get_client()

            response = await client.post(
                f"{self.api_base}/audio/transcriptions",
                headers={
                    "Authorization": f"Bearer {self.api_key}"
                },
                files=files,
                data=data
            )

            response.raise_for_status()
            result = response.json()

            return {
                "text": result.get("text", ""),
                "segments": result.get("segments", []),
                "words": result.get("words", []),
                "language": result.get("language", language),
                "duration": result.get("duration", 0)
            }

        except ValueError:
            raise
        except Exception as e:
            logger.error(
                "stt_transcribe_timestamps_error",
                filename=file.filename,
                error=str(e)
            )
            raise RuntimeError(f"Transcription failed: {str(e)}")


# Global service instance
_stt_service: Optional[STTUploadService] = None


def get_stt_upload_service() -> STTUploadService:
    """Get or create global STT service instance"""
    global _stt_service
    if _stt_service is None:
        _stt_service = STTUploadService()
    return _stt_service
