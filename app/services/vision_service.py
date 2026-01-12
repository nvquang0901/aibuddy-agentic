"""
Vision Service
Generate image descriptions using OpenAI Vision API
"""
import asyncio
import base64
from typing import Optional, List
import structlog
from fastapi import UploadFile
import httpx

from ..config.performance_config import get_performance_config

logger = structlog.get_logger(__name__)

# Threshold for async encoding (Task 3.1.1)
ASYNC_ENCODE_THRESHOLD = 1_000_000  # 1MB


def _get_openai_config() -> tuple[str, str, str]:
    """Get OpenAI config from centralized LLMConfig.

    Returns:
        Tuple of (api_key, api_base, model)
    """
    try:
        from llm_core import get_llm_config
        config = get_llm_config()
        return (
            config.openai_api_key or "",
            config.openai_base_url or "https://api.openai.com/v1",
            "gpt-4o-mini"  # Vision model
        )
    except Exception:
        return ("", "https://api.openai.com/v1", "gpt-4o-mini")


# Configuration - loaded from centralized config
OPENAI_API_KEY, OPENAI_API_BASE, VISION_MODEL = _get_openai_config()

# Supported image formats
SUPPORTED_IMAGE_FORMATS = {"image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp"}


class VisionService:
    """
    Vision Service for generating image descriptions.

    Uses OpenAI Vision API to analyze images and generate
    contextual descriptions for use in chat/tutoring.

    Usage:
        service = VisionService()
        description = await service.describe(uploaded_file)
    """

    def __init__(
        self,
        api_key: str = OPENAI_API_KEY,
        api_base: str = OPENAI_API_BASE,
        model: str = VISION_MODEL
    ):
        """
        Initialize Vision service.

        Args:
            api_key: OpenAI API key
            api_base: OpenAI API base URL
            model: Vision model to use
        """
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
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

    async def describe(
        self,
        file: UploadFile,
        context: str = "",
        detail_level: str = "high"
    ) -> str:
        """
        Generate description of image content.

        Args:
            file: Uploaded image file
            context: Optional context about what to focus on
            detail_level: Vision detail level ("low", "high", "auto")

        Returns:
            Image description

        Raises:
            ValueError: If file type not supported
            RuntimeError: If vision API fails
        """
        if not self.validate_file(file):
            raise ValueError(f"Unsupported file type: {file.content_type}")

        logger.info(
            "vision_describe_start",
            filename=file.filename,
            content_type=file.content_type,
            context_provided=bool(context)
        )

        try:
            # Read file content
            content = await file.read()
            await file.seek(0)  # Reset for potential reuse

            result = await self._describe_openai(
                content,
                file.content_type or "image/png",
                context,
                detail_level
            )

            logger.info(
                "vision_describe_complete",
                filename=file.filename,
                description_length=len(result)
            )

            return result

        except Exception as e:
            logger.error(
                "vision_describe_error",
                filename=file.filename,
                error=str(e)
            )
            raise RuntimeError(f"Vision description failed: {str(e)}")

    async def _encode_base64(self, content: bytes) -> str:
        """
        Encode content to base64, using thread pool for large files (Task 3.1.1).

        Args:
            content: Bytes to encode

        Returns:
            Base64 encoded string
        """
        perf_config = get_performance_config()

        if perf_config.feature_async_encoding_enabled and len(content) > ASYNC_ENCODE_THRESHOLD:
            # Use thread pool for large files to avoid blocking event loop
            logger.debug(
                "vision_async_encoding",
                content_size=len(content),
                threshold=ASYNC_ENCODE_THRESHOLD
            )
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None,
                lambda: base64.b64encode(content).decode("utf-8")
            )

        # Small files - encode synchronously (faster for small content)
        return base64.b64encode(content).decode("utf-8")

    async def _describe_openai(
        self,
        content: bytes,
        content_type: str,
        context: str,
        detail_level: str
    ) -> str:
        """
        Generate description using OpenAI Vision API.

        Args:
            content: Image file content
            content_type: MIME type
            context: Optional focus context
            detail_level: Vision detail level

        Returns:
            Image description
        """
        if not self.api_key:
            raise RuntimeError("OpenAI API key not configured")

        # Encode image to base64 (Task 3.1.1 - async for large files)
        base64_image = await self._encode_base64(content)

        # Build system prompt
        system_prompt = """You are an educational image analysis assistant. Analyze the image and provide a detailed description that would be helpful for a student or teacher.

Focus on:
1. Main content/subject of the image
2. Any text, equations, diagrams, or charts
3. Educational context (what subject this relates to)
4. Key elements that would help understand the content

Respond in Vietnamese if the image contains Vietnamese text, otherwise respond in the language most appropriate for the content."""

        if context:
            system_prompt += f"\n\nAdditional context: {context}"

        # Build request
        client = await self._get_client()

        response = await client.post(
            f"{self.api_base}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Please describe this image in detail."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{content_type};base64,{base64_image}",
                                    "detail": detail_level
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 2048
            }
        )

        response.raise_for_status()
        data = response.json()

        return data["choices"][0]["message"]["content"].strip()

    async def analyze_for_subject(
        self,
        file: UploadFile,
        subject: str
    ) -> dict:
        """
        Analyze image for specific subject context.

        Args:
            file: Uploaded image file
            subject: Subject code (math, physics, etc.)

        Returns:
            Dict with description and detected elements
        """
        subject_prompts = {
            "math": "Focus on mathematical equations, graphs, geometric shapes, and numerical content.",
            "physics": "Focus on physics diagrams, force vectors, circuits, and experimental setups.",
            "chemistry": "Focus on molecular structures, chemical equations, lab equipment, and reaction diagrams.",
            "biology": "Focus on biological structures, cell diagrams, anatomical illustrations, and ecosystem representations.",
            "history": "Focus on historical artifacts, maps, timelines, and document images.",
            "literature": "Focus on text content, literary references, and contextual imagery.",
            "english": "Focus on English text, grammar examples, and vocabulary content."
        }

        context = subject_prompts.get(subject, "Provide general educational analysis.")
        description = await self.describe(file, context=context)

        return {
            "description": description,
            "subject": subject,
            "filename": file.filename,
            "content_type": file.content_type
        }


# Global service instance
_vision_service: Optional[VisionService] = None


def get_vision_service() -> VisionService:
    """Get or create global Vision service instance"""
    global _vision_service
    if _vision_service is None:
        _vision_service = VisionService()
    return _vision_service


async def reset_vision_service() -> None:
    """
    Reset the global VisionService instance for test isolation.

    Properly closes any active HTTP connections before resetting.
    """
    global _vision_service
    if _vision_service is not None:
        await _vision_service.close()
        _vision_service = None
