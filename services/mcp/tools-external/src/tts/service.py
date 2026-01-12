"""
Text-to-Speech Service
Uses OpenAI gpt-4o-mini-tts for Vietnamese TTS
"""
import os
import uuid
import time
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional, List
import structlog

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from ..config import TTSConfig, get_tts_config
from .preprocessor import preprocess_text, get_preprocessor
from .cache import ResponseCache, get_response_cache_sync

logger = structlog.get_logger(__name__)


# Supported voices for OpenAI TTS
SUPPORTED_VOICES: List[str] = [
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
]


class TTSService:
    """
    Text-to-Speech Service using OpenAI API

    Features:
    - Vietnamese text preprocessing
    - Response caching for common phrases
    - Multiple voice support
    """

    def __init__(
        self,
        config: Optional[TTSConfig] = None,
        cache: Optional[ResponseCache] = None
    ):
        """
        Initialize TTSService

        Args:
            config: TTSConfig instance
            cache: ResponseCache instance
        """
        self.config = config or get_tts_config()
        self.cache = cache or get_response_cache_sync(self.config)
        self.preprocessor = get_preprocessor()

        self._client: Optional[Any] = None
        self._initialized = False

    def _initialize(self):
        """Initialize OpenAI client"""
        if self._initialized:
            return

        if not OPENAI_AVAILABLE:
            logger.error("openai_not_available", message="openai package not installed")
            return

        if not self.config.openai_api_key:
            logger.error("openai_api_key_missing")
            return

        try:
            self._client = AsyncOpenAI(
                api_key=self.config.openai_api_key,
                timeout=self.config.timeout
            )

            # Ensure temp directory exists
            os.makedirs(self.config.temp_dir, exist_ok=True)

            self._initialized = True
            logger.info("tts_service_initialized")
        except Exception as e:
            logger.error("tts_init_failed", error=str(e))

    def preprocess(self, text: str) -> str:
        """
        Preprocess text for TTS

        Args:
            text: Raw text to preprocess

        Returns:
            Preprocessed text
        """
        return preprocess_text(text)

    def _check_cache(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Check if text is cached

        Args:
            text: Text to check

        Returns:
            Cache response dict if found, None otherwise
        """
        if not self.config.enable_cache:
            return None

        audio_path = self.cache.get_sync(text)
        if audio_path:
            return {
                "audio_path": audio_path,
                "cached": True,
                "duration_ms": None,  # Could read from file metadata
            }

        return None

    def _validate_voice(self, voice: str) -> str:
        """
        Validate and return voice name

        Args:
            voice: Voice name to validate

        Returns:
            Valid voice name
        """
        if voice in SUPPORTED_VOICES:
            return voice

        logger.warning(
            "invalid_voice",
            voice=voice,
            using=self.config.default_voice
        )
        return self.config.default_voice

    async def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        use_cache: bool = True,
        instructions: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate speech from text

        Args:
            text: Text to convert to speech
            voice: Voice to use (default: alloy)
            use_cache: Whether to check cache first
            instructions: Custom voice instructions

        Returns:
            Dict with:
            - audio_path: Path to generated audio file
            - cached: Whether result was from cache
            - duration_ms: Audio duration in milliseconds (if available)
        """
        # DEBUG: Log TTS generation start
        logger.debug(
            "[DEBUG] ========== TTS GENERATE START ==========",
            text_preview=text[:100] if text else "",
            text_length=len(text) if text else 0,
            voice=voice,
            use_cache=use_cache,
        )

        self._initialize()

        if not text:
            return {
                "audio_path": None,
                "cached": False,
                "error": "Văn bản trống"
            }

        # Check cache first
        if use_cache:
            cached_result = self._check_cache(text)
            if cached_result:
                return cached_result

        # Preprocess text
        processed_text = self.preprocess(text)

        # Validate voice
        voice = self._validate_voice(voice or self.config.default_voice)

        # Use default or custom instructions
        voice_instructions = instructions or self.config.default_instructions

        if self._client is None:
            return {
                "audio_path": None,
                "cached": False,
                "error": "Dịch vụ TTS chưa được khởi tạo"
            }

        try:
            # Generate unique filename
            filename = f"{uuid.uuid4()}.{self.config.audio_format}"
            output_path = os.path.join(self.config.temp_dir, filename)

            # Call OpenAI TTS API
            response = await self._client.audio.speech.create(
                model=self.config.model,
                voice=voice,
                input=processed_text,
                response_format=self.config.audio_format
            )

            # Save audio to file - use stream_to_file or write content directly
            response.stream_to_file(output_path)

            # DEBUG: Log TTS generation end
            logger.debug(
                "[DEBUG] ========== TTS GENERATE END ==========",
                text_length=len(text),
                voice=voice,
                output=output_path,
                cached=False,
            )

            logger.info(
                "tts_generated",
                text_length=len(text),
                voice=voice,
                output=output_path
            )

            return {
                "audio_path": output_path,
                "cached": False,
                "duration_ms": None,
                "voice": voice,
                "processed_text": processed_text[:100],
            }

        except Exception as e:
            logger.error("tts_generation_failed", error=str(e))
            return {
                "audio_path": None,
                "cached": False,
                "error": str(e)
            }

    async def generate_stream(
        self,
        text: str,
        voice: Optional[str] = None,
        instructions: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate speech from text and return async generator for true streaming.

        This method streams audio directly from OpenAI without loading into RAM,
        making it memory-efficient and suitable for K8s environments.

        Args:
            text: Text to convert to speech
            voice: Voice to use (default: from config)
            instructions: Custom voice instructions

        Returns:
            Dict with:
            - stream: Async generator yielding audio chunks
            - content_type: MIME type
            - error: Error message if failed
        """
        self._initialize()

        if not text:
            return {
                "stream": None,
                "error": "Văn bản trống"
            }

        # Preprocess text
        processed_text = self.preprocess(text)

        # Validate voice
        voice = self._validate_voice(voice or self.config.default_voice)

        if self._client is None:
            return {
                "stream": None,
                "error": "Dịch vụ TTS chưa được khởi tạo"
            }

        try:
            logger.debug(
                "tts_stream_start",
                text_length=len(text),
                voice=voice,
            )

            # Create async generator for true streaming
            async def audio_stream():
                """Stream audio chunks directly from OpenAI - memory efficient."""
                async with self._client.audio.speech.with_streaming_response.create(
                    model=self.config.model,
                    voice=voice,
                    input=processed_text,
                    response_format=self.config.audio_format
                ) as response:
                    async for chunk in response.iter_bytes():
                        yield chunk

                logger.info(
                    "tts_stream_completed",
                    text_length=len(text),
                    voice=voice,
                )

            return {
                "stream": audio_stream(),
                "content_type": "audio/mpeg",
                "voice": voice,
            }

        except Exception as e:
            logger.error("tts_stream_failed", error=str(e))
            return {
                "stream": None,
                "error": str(e)
            }

    def list_voices(self) -> List[Dict[str, Any]]:
        """
        List available voices

        Returns:
            List of voice info dicts
        """
        return [
            {
                "name": voice,
                "is_default": voice == self.config.default_voice
            }
            for voice in SUPPORTED_VOICES
        ]

    def is_ready(self) -> bool:
        """Check if service is ready"""
        self._initialize()
        return self._initialized and self._client is not None

    async def health_check(self) -> Dict[str, Any]:
        """Perform health check"""
        self._initialize()

        return {
            "initialized": self._initialized,
            "client_ready": self._client is not None,
            "cache_size": self.cache.size(),
            "temp_dir": self.config.temp_dir,
            "healthy": self._initialized and self._client is not None
        }

    async def cleanup_old_files(self, max_age_seconds: Optional[int] = None) -> int:
        """
        Clean up old temporary audio files.

        Args:
            max_age_seconds: Max age in seconds (uses config default if None)

        Returns:
            Number of files deleted
        """
        max_age = max_age_seconds or self.config.temp_file_max_age
        current_time = time.time()
        deleted_count = 0

        temp_path = Path(self.config.temp_dir)
        if not temp_path.exists():
            return 0

        for file_path in temp_path.glob(f"*.{self.config.audio_format}"):
            try:
                file_age = current_time - file_path.stat().st_mtime
                if file_age > max_age:
                    file_path.unlink()
                    deleted_count += 1
                    logger.debug("deleted_old_temp_file", path=str(file_path), age_seconds=file_age)
            except Exception as e:
                logger.warning("failed_to_delete_temp_file", path=str(file_path), error=str(e))

        if deleted_count > 0:
            logger.info("temp_files_cleaned", count=deleted_count, max_age_seconds=max_age)

        return deleted_count


async def run_cleanup_task(service: TTSService, interval: Optional[int] = None):
    """
    Background task for periodic temp file cleanup.

    Args:
        service: TTSService instance
        interval: Cleanup interval in seconds (uses config default if None)
    """
    cleanup_interval = interval or service.config.cleanup_interval
    logger.info("temp_cleanup_task_started", interval_seconds=cleanup_interval)

    while True:
        await asyncio.sleep(cleanup_interval)
        try:
            await service.cleanup_old_files()
        except Exception as e:
            logger.error("temp_cleanup_error", error=str(e))


# Global service instance
_service: Optional[TTSService] = None
_cleanup_task: Optional[asyncio.Task] = None


def get_tts_service() -> TTSService:
    """Get or create global TTSService instance"""
    global _service
    if _service is None:
        _service = TTSService()
    return _service


def start_cleanup_task(service: Optional[TTSService] = None) -> asyncio.Task:
    """
    Start background cleanup task.

    Args:
        service: TTSService instance (uses global if None)

    Returns:
        asyncio.Task for the cleanup task
    """
    global _cleanup_task
    if _cleanup_task is not None:
        return _cleanup_task

    svc = service or get_tts_service()
    _cleanup_task = asyncio.create_task(run_cleanup_task(svc))
    return _cleanup_task


def stop_cleanup_task():
    """Stop the background cleanup task."""
    global _cleanup_task
    if _cleanup_task is not None:
        _cleanup_task.cancel()
        _cleanup_task = None
        logger.info("temp_cleanup_task_stopped")
