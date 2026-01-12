"""
OCR Service
Extract text from images using Tesseract OCR or OpenAI Vision
"""
import base64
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
OCR_PROVIDER = "openai"  # "tesseract" or "openai"
OPENAI_API_KEY, OPENAI_API_BASE = _get_openai_config()

# Supported image formats
SUPPORTED_IMAGE_FORMATS = {"image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp"}


class OCRService:
    """
    OCR Service for extracting text from images.

    Supports:
    - Tesseract OCR (local, free)
    - OpenAI Vision API (cloud, better accuracy)

    Usage:
        service = OCRService()
        text = await service.extract(uploaded_file)
    """

    def __init__(
        self,
        provider: str = OCR_PROVIDER,
        api_key: str = OPENAI_API_KEY,
        api_base: str = OPENAI_API_BASE,
        language_hint: str = "vie"
    ):
        """
        Initialize OCR service.

        Args:
            provider: OCR provider ("tesseract" or "openai")
            api_key: OpenAI API key (for openai provider)
            api_base: OpenAI API base URL
            language_hint: Language hint for OCR (default: Vietnamese)
        """
        self.provider = provider
        self.api_key = api_key
        self.api_base = api_base
        self.language_hint = language_hint
        self._http_client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client"""
        if self._http_client is None:
            from ..main import get_app_config
            timeout = get_app_config().http_timeout_default
            self._http_client = httpx.AsyncClient(timeout=timeout)
        return self._http_client

    async def close(self):
        """Close HTTP client"""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    def validate_file(self, file: UploadFile) -> bool:
        """
        Validate file is a supported image format.

        Args:
            file: Uploaded file

        Returns:
            True if valid, False otherwise
        """
        content_type = file.content_type or ""
        return content_type in SUPPORTED_IMAGE_FORMATS

    async def extract(self, file: UploadFile) -> str:
        """
        Extract text from image file.

        Args:
            file: Uploaded image file

        Returns:
            Extracted text content

        Raises:
            ValueError: If file type not supported
            RuntimeError: If OCR fails
        """
        if not self.validate_file(file):
            raise ValueError(f"Unsupported file type: {file.content_type}")

        logger.info(
            "ocr_extract_start",
            filename=file.filename,
            content_type=file.content_type,
            provider=self.provider
        )

        try:
            # Read file content
            content = await file.read()
            await file.seek(0)  # Reset for potential reuse

            if self.provider == "tesseract":
                result = await self._extract_tesseract(content, file.filename or "image")
            else:
                result = await self._extract_openai(content, file.content_type or "image/png")

            logger.info(
                "ocr_extract_complete",
                filename=file.filename,
                text_length=len(result)
            )

            return result

        except Exception as e:
            logger.error(
                "ocr_extract_error",
                filename=file.filename,
                error=str(e)
            )
            raise RuntimeError(f"OCR extraction failed: {str(e)}")

    async def _extract_tesseract(self, content: bytes, filename: str) -> str:
        """
        Extract text using Tesseract OCR.

        Args:
            content: Image file content
            filename: Original filename

        Returns:
            Extracted text
        """
        try:
            import pytesseract
            from PIL import Image
            import io

            # Load image
            image = Image.open(io.BytesIO(content))

            # Configure Tesseract for Vietnamese
            custom_config = f'--oem 3 --psm 6 -l {self.language_hint}'

            # Extract text
            text = pytesseract.image_to_string(image, config=custom_config)

            return text.strip()

        except ImportError:
            logger.warning("tesseract_not_installed", fallback="openai")
            return await self._extract_openai(content, "image/png")

    async def _extract_openai(self, content: bytes, content_type: str) -> str:
        """
        Extract text using OpenAI Vision API.

        Args:
            content: Image file content
            content_type: MIME type

        Returns:
            Extracted text
        """
        if not self.api_key:
            raise RuntimeError("OpenAI API key not configured")

        # Encode image to base64
        base64_image = base64.b64encode(content).decode("utf-8")

        # Build request
        client = await self._get_client()

        response = await client.post(
            f"{self.api_base}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an OCR assistant. Extract ALL text from the image exactly as it appears. Preserve formatting, line breaks, and structure. If the text is in Vietnamese, transcribe it accurately. Only output the extracted text, nothing else."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{content_type};base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 4096
            }
        )

        response.raise_for_status()
        data = response.json()

        return data["choices"][0]["message"]["content"].strip()


# Global service instance
_ocr_service: Optional[OCRService] = None


def get_ocr_service() -> OCRService:
    """Get or create global OCR service instance"""
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OCRService()
    return _ocr_service
