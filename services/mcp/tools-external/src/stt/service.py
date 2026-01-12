"""
Speech-to-Text Service
Uses OpenAI Whisper for Vietnamese STT
"""
import os
import uuid
import tempfile
from typing import Dict, Any, Optional
import structlog

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False

from ..config import STTConfig, get_stt_config
from .silence_detector import is_speech

logger = structlog.get_logger(__name__)


class STTService:
    """
    Speech-to-Text Service using OpenAI Whisper

    Features:
    - Multiple audio format support
    - Silence detection to avoid processing empty audio
    - Vietnamese language optimization
    """

    def __init__(self, config: Optional[STTConfig] = None):
        """
        Initialize STTService

        Args:
            config: STTConfig instance
        """
        self.config = config or get_stt_config()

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
            logger.info("stt_service_initialized")
        except Exception as e:
            logger.error("stt_init_failed", error=str(e))

    def _convert_to_wav(self, audio_data: bytes, source_format: str = None) -> str:
        """
        Convert audio data to WAV format

        Args:
            audio_data: Raw audio bytes
            source_format: Source format (mp3, webm, etc.)

        Returns:
            Path to converted WAV file
        """
        if not PYDUB_AVAILABLE:
            logger.error("pydub_not_available")
            return None

        try:
            # Save to temp file
            temp_input = os.path.join(
                self.config.temp_dir,
                f"{uuid.uuid4()}.{source_format or 'raw'}"
            )

            with open(temp_input, 'wb') as f:
                f.write(audio_data)

            # Convert to WAV
            if source_format:
                audio = AudioSegment.from_file(temp_input, format=source_format)
            else:
                # Auto-detect format
                audio = AudioSegment.from_file(temp_input)

            # Export as WAV
            temp_output = os.path.join(
                self.config.temp_dir,
                f"{uuid.uuid4()}.wav"
            )

            audio.export(
                temp_output,
                format="wav",
                parameters=["-ar", str(self.config.audio_sample_rate), "-ac", "1"]  # mono
            )

            # Cleanup input file
            os.remove(temp_input)

            logger.debug("audio_converted", output=temp_output)
            return temp_output

        except Exception as e:
            logger.error("audio_conversion_failed", error=str(e))
            return None

    async def transcribe(
        self,
        audio_data: bytes,
        language: Optional[str] = None,
        source_format: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Transcribe audio to text

        Args:
            audio_data: Raw audio bytes
            language: Language code (default: 'vi' for Vietnamese)
            source_format: Source audio format (mp3, webm, wav, etc.)

        Returns:
            Dict with:
            - text: Transcribed text
            - language_detected: Detected language
            - confidence: Confidence score (if available)
            - error: Error message (if failed)
        """
        # DEBUG: Log STT transcription start
        logger.debug(
            "[DEBUG] ========== STT TRANSCRIBE START ==========",
            audio_size_bytes=len(audio_data) if audio_data else 0,
            language=language,
            source_format=source_format,
        )

        self._initialize()

        if not audio_data:
            return {
                "text": "",
                "error": "Không có dữ liệu âm thanh"
            }

        language = language or self.config.default_language

        # Save audio to temp file
        temp_audio_path = None

        try:
            # Convert to WAV for silence detection
            wav_path = self._convert_to_wav(audio_data, source_format)

            if wav_path is None:
                # If conversion fails, try to use original data
                temp_audio_path = os.path.join(
                    self.config.temp_dir,
                    f"{uuid.uuid4()}.{source_format or 'wav'}"
                )
                with open(temp_audio_path, 'wb') as f:
                    f.write(audio_data)
            else:
                temp_audio_path = wav_path

            # Check for speech
            if not is_speech(
                temp_audio_path,
                silence_ratio=self.config.silence_ratio,
                min_duration=self.config.min_speech_duration
            ):
                logger.info("no_speech_detected")
                return {
                    "text": "",
                    "language_detected": None,
                    "confidence": None,
                    "error": "Không phát hiện giọng nói trong âm thanh"
                }

            # Transcribe with OpenAI Whisper
            if self._client is None:
                return {
                    "text": "",
                    "error": "Dịch vụ STT chưa được khởi tạo"
                }

            with open(temp_audio_path, 'rb') as audio_file:
                response = await self._client.audio.transcriptions.create(
                    model=self.config.model,
                    file=audio_file,
                    language=language,
                    response_format="verbose_json"
                )

            # Extract result
            text = response.text if hasattr(response, 'text') else str(response)
            detected_language = response.language if hasattr(response, 'language') else language

            # DEBUG: Log STT transcription end
            logger.debug(
                "[DEBUG] ========== STT TRANSCRIBE END ==========",
                text_length=len(text) if text else 0,
                text_preview=text[:200] if text else "",
                language_detected=detected_language,
            )

            logger.info(
                "transcription_complete",
                text_length=len(text),
                language=detected_language
            )

            return {
                "text": text,
                "language_detected": detected_language,
                "confidence": None,  # Whisper doesn't return confidence
            }

        except Exception as e:
            logger.error("transcription_failed", error=str(e))
            return {
                "text": "",
                "error": str(e)
            }

        finally:
            # Cleanup temp files
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except Exception:
                    pass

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
            "pydub_available": PYDUB_AVAILABLE,
            "temp_dir": self.config.temp_dir,
            "healthy": self._initialized and self._client is not None
        }


# Global service instance
_service: Optional[STTService] = None


def get_stt_service() -> STTService:
    """Get or create global STTService instance"""
    global _service
    if _service is None:
        _service = STTService()
    return _service
