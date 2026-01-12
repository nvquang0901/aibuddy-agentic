"""
Vision Analysis Service
Uses GPT-4o Vision API to analyze images
"""
from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING, Optional, List, Dict, Any
import structlog

OPENAI_AVAILABLE = False
try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    pass

if TYPE_CHECKING:
    from openai import AsyncOpenAI

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from .config import VisionConfig, get_config

logger = structlog.get_logger(__name__)


class VisionService:
    """
    Vision Analysis Service

    Uses GPT-4o Vision API to analyze images uploaded by users.
    Supports PNG, JPG, GIF, WebP formats.
    """

    def __init__(self, config: Optional[VisionConfig] = None):
        """Initialize VisionService."""
        self.config = config or get_config()
        self._client: Optional[AsyncOpenAI] = None

    def _get_client(self) -> AsyncOpenAI:
        """Get or create OpenAI client."""
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed")

        if self._client is None:
            self._client = AsyncOpenAI(api_key=self.config.openai_api_key)
        return self._client

    def preprocess_image(self, image_bytes: bytes) -> bytes:
        """
        Preprocess image: convert to PNG with white background.

        Args:
            image_bytes: Raw image bytes

        Returns:
            Preprocessed PNG bytes
        """
        if not PIL_AVAILABLE:
            logger.warning("PIL not available, skipping preprocessing")
            return image_bytes

        try:
            img = Image.open(io.BytesIO(image_bytes))

            # Convert to RGBA if needed
            if img.mode != 'RGBA':
                img = img.convert('RGBA')

            # Create white background
            background = Image.new('RGBA', img.size, (255, 255, 255, 255))
            background.paste(img, mask=img.split()[3])  # Use alpha channel as mask

            # Convert to RGB and save as PNG
            rgb_img = background.convert('RGB')
            output = io.BytesIO()
            rgb_img.save(output, format='PNG')
            return output.getvalue()

        except Exception as e:
            logger.error("image_preprocess_failed", error=str(e))
            return image_bytes

    def _parse_image_input(self, image: str) -> tuple[str, str]:
        """
        Parse image input - detect if base64 or URL.

        Args:
            image: Base64 string or URL

        Returns:
            Tuple of (type, data) where type is 'base64' or 'url'
        """
        if image.startswith(('http://', 'https://')):
            return 'url', image
        else:
            # Assume base64
            # Remove data URI prefix if present
            if image.startswith('data:'):
                # Extract base64 data after comma
                _, base64_data = image.split(',', 1)
                return 'base64', base64_data
            return 'base64', image

    async def analyze(
        self,
        images: List[str],
        prompt: str,
        detail: str = "auto"
    ) -> Dict[str, Any]:
        """
        Analyze images using GPT-4o Vision.

        Args:
            images: List of base64-encoded images or URLs (max 5)
            prompt: Question/instruction about images
            detail: Detail level ("low", "high", "auto")

        Returns:
            Analysis result dict
        """
        # DEBUG: Log vision analysis start
        logger.debug(
            "[DEBUG] ========== VISION ANALYZE START ==========",
            images_count=len(images),
            prompt_preview=prompt[:100] if prompt else "",
            prompt_length=len(prompt) if prompt else 0,
            detail=detail,
        )

        if len(images) > self.config.max_images:
            return {
                "success": False,
                "error": f"Maximum {self.config.max_images} images allowed",
                "images_processed": 0
            }

        if not images:
            return {
                "success": False,
                "error": "No images provided",
                "images_processed": 0
            }

        try:
            client = self._get_client()

            # Build message content
            content = [{"type": "text", "text": prompt}]

            for i, image in enumerate(images):
                image_type, image_data = self._parse_image_input(image)

                if image_type == 'url':
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": image_data,
                            "detail": detail
                        }
                    })
                else:
                    # Preprocess base64 image
                    try:
                        image_bytes = base64.b64decode(image_data)
                        processed_bytes = self.preprocess_image(image_bytes)
                        processed_b64 = base64.b64encode(processed_bytes).decode('utf-8')

                        content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{processed_b64}",
                                "detail": detail
                            }
                        })
                    except Exception as e:
                        logger.error("image_decode_failed", index=i, error=str(e))
                        return {
                            "success": False,
                            "error": f"Failed to decode image {i+1}: {str(e)}",
                            "images_processed": i
                        }

            # Call GPT-4o Vision
            response = await client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "user",
                        "content": content
                    }
                ],
                max_tokens=self.config.max_tokens
            )

            analysis = response.choices[0].message.content

            # DEBUG: Log vision analysis end
            logger.debug(
                "[DEBUG] ========== VISION ANALYZE END ==========",
                images_count=len(images),
                response_length=len(analysis) if analysis else 0,
                response_preview=analysis[:300] if analysis else "",
            )

            logger.info(
                "vision_analysis_complete",
                images_count=len(images),
                response_length=len(analysis)
            )

            return {
                "success": True,
                "analysis": analysis,
                "images_processed": len(images)
            }

        except Exception as e:
            logger.error("vision_analysis_failed", error=str(e))
            return {
                "success": False,
                "error": str(e),
                "images_processed": 0
            }

    def is_ready(self) -> bool:
        """Check if service is ready."""
        return OPENAI_AVAILABLE and self.config.openai_api_key is not None


# Global service instance
_service: Optional[VisionService] = None


def get_vision_service() -> VisionService:
    """Get or create global VisionService instance."""
    global _service
    if _service is None:
        _service = VisionService()
    return _service
