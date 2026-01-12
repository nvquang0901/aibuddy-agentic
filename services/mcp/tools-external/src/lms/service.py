"""
LMS Service
LMS integration for SCORM content delivery with Redis caching
"""
import hashlib
import hmac
import time
from typing import Optional, Dict, Any, List, TYPE_CHECKING
from datetime import datetime, timedelta
from urllib.parse import urlencode
import structlog
import httpx

try:
    from resource_optimization.cache import Cache, CacheConfig, CacheBackend
    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False
    if TYPE_CHECKING:
        from resource_optimization.cache import Cache

from .config import LMSConfig, get_lms_config

logger = structlog.get_logger(__name__)


class LMSService:
    """
    LMS Service for SCORM content integration.

    Provides functionality to:
    - Generate signed SCORM launch URLs
    - Retrieve course information
    - Manage learning progress

    Features:
    - Redis caching for course info (TTL: 1 hour)
    - Progress caching (TTL: 5 min)

    Usage:
        service = LMSService()
        result = await service.get_scorm_url("course-001", "user-001")
        # Returns: {url: "...", expires_at: "...", course_name: "..."}
    """

    # Cache TTL settings
    CACHE_TTL_COURSE = 3600  # 1 hour
    CACHE_TTL_PROGRESS = 300  # 5 minutes

    def __init__(self, config: Optional[LMSConfig] = None):
        """
        Initialize LMS service.

        Args:
            config: LMS configuration (defaults to global config)
        """
        self.config: LMSConfig = config or get_lms_config()
        self._http_client: Optional[httpx.AsyncClient] = None
        self._cache: Optional["Cache"] = None
        self._cache_initialized: bool = False

    async def _init_cache(self) -> None:
        """Initialize cache backend"""
        if self._cache_initialized:
            return

        if not CACHE_AVAILABLE:
            self._cache_initialized = True
            return

        try:
            import os
            redis_url = os.getenv("REDIS_URL")

            cache_config = CacheConfig(
                backend=CacheBackend.REDIS if redis_url else CacheBackend.MEMORY,
                default_ttl_seconds=self.CACHE_TTL_COURSE,
                redis_url=redis_url,
                redis_prefix="lms:",
                max_size=1000,
            )
            self._cache = Cache(cache_config)
            await self._cache.initialize()
            logger.info("lms_cache_initialized", backend=cache_config.backend.value)
        except Exception as e:
            logger.warning("lms_cache_init_failed", error=str(e))
            self._cache = None

        self._cache_initialized = True

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client"""
        if self._http_client is None:
            headers = {"Content-Type": "application/json"}
            # Only add Authorization header if API key is provided
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"
            self._http_client = httpx.AsyncClient(
                timeout=self.config.timeout,
                headers=headers
            )
        return self._http_client

    async def close(self) -> None:
        """Close HTTP client and cache"""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
        if self._cache:
            await self._cache.close()
            self._cache = None

    def _generate_signature(
        self,
        course_id: str,
        user_id: str,
        timestamp: Optional[int] = None,
        lesson_id: Optional[str] = None
    ) -> str:
        """
        Generate HMAC signature for SCORM launch URL.

        The signature format includes timestamp for verification:
        "{timestamp}:{signature}"

        Args:
            course_id: Course identifier
            user_id: User identifier
            timestamp: Unix timestamp (defaults to current time)
            lesson_id: Optional lesson identifier

        Returns:
            Signature string in format "timestamp:signature"
        """
        if timestamp is None:
            timestamp = int(time.time())

        # Build message
        message = f"{course_id}:{user_id}:{timestamp}"
        if lesson_id:
            message += f":{lesson_id}"

        # Generate signature
        sig = hmac.new(
            self.config.api_key.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()

        # Return with timestamp prefix for verification
        return f"{timestamp}:{sig}"

    def verify_signature(
        self,
        signature: str,
        course_id: str,
        user_id: str,
        lesson_id: Optional[str] = None,
        max_age: Optional[int] = None
    ) -> bool:
        """
        Verify HMAC signature including timestamp check.

        Args:
            signature: Signature string in format "timestamp:signature"
            course_id: Course identifier
            user_id: User identifier
            lesson_id: Optional lesson identifier
            max_age: Max signature age in seconds (uses config default if None)

        Returns:
            True if signature is valid and not expired
        """
        if max_age is None:
            max_age = self.config.signature_max_age

        try:
            # Parse timestamp from signature
            if ":" not in signature:
                logger.warning("signature_invalid_format", signature_preview=signature[:20])
                return False

            timestamp_str, sig = signature.split(":", 1)
            timestamp = int(timestamp_str)

            # Check if signature has expired
            current_time = int(time.time())
            if abs(current_time - timestamp) > max_age:
                logger.warning(
                    "signature_expired",
                    timestamp=timestamp,
                    current_time=current_time,
                    max_age=max_age
                )
                return False

            # Regenerate expected signature
            expected = self._generate_signature(course_id, user_id, timestamp, lesson_id)

            # Compare using constant-time comparison
            return hmac.compare_digest(signature, expected)

        except ValueError as e:
            logger.error("signature_verification_failed", error=str(e))
            return False
        except Exception as e:
            logger.error("signature_verification_error", error=str(e))
            return False

    async def get_scorm_url(
        self,
        course_id: str,
        user_id: str,
        lesson_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate signed SCORM launch URL.

        Args:
            course_id: Course identifier
            user_id: User identifier
            lesson_id: Optional specific lesson to launch

        Returns:
            Dict with keys:
            - url: str - Signed launch URL
            - expires_at: str - ISO timestamp when URL expires
            - course_name: str - Course display name
        """
        logger.info(
            "lms_get_scorm_url",
            course_id=course_id,
            user_id=user_id,
            lesson_id=lesson_id
        )

        try:
            # Generate timestamp and signature
            timestamp = int(time.time())
            signature = self._generate_signature(
                course_id, user_id, timestamp, lesson_id
            )

            # Build URL parameters
            params = {
                "course_id": course_id,
                "user_id": user_id,
                "timestamp": timestamp,
                "signature": signature,
            }

            if lesson_id:
                params["lesson_id"] = lesson_id

            # Build launch URL
            launch_url = f"{self.config.base_url}/scorm/launch?{urlencode(params)}"

            # Calculate expiration
            expires_at = datetime.utcnow() + timedelta(seconds=self.config.url_ttl)

            # Get course name
            course_name = await self._get_course_name(course_id)

            logger.info(
                "lms_scorm_url_generated",
                course_id=course_id,
                user_id=user_id,
                expires_at=expires_at.isoformat()
            )

            return {
                "url": launch_url,
                "expires_at": expires_at.isoformat(),
                "course_name": course_name,
                "course_id": course_id,
                "user_id": user_id,
            }

        except Exception as e:
            logger.error(
                "lms_scorm_url_error",
                course_id=course_id,
                user_id=user_id,
                error=str(e)
            )
            return {
                "url": None,
                "expires_at": None,
                "course_name": None,
                "error": str(e)
            }

    async def _get_course_name(self, course_id: str) -> str:
        """
        Get course display name from LMS API.

        Args:
            course_id: Course identifier

        Returns:
            Course name or "Unknown Course"
        """
        try:
            client = await self._get_client()
            response = await client.get(
                f"{self.config.base_url}/api/courses/{course_id}"
            )

            if response.status_code == 200:
                data = response.json()
                return data.get("name", "Unknown Course")

            return "Unknown Course"

        except Exception as e:
            logger.warning(
                "lms_get_course_name_error",
                course_id=course_id,
                error=str(e)
            )
            return "Unknown Course"

    async def get_course_info(self, course_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed course information with caching.

        Args:
            course_id: Course identifier

        Returns:
            Course info dict or None
        """
        await self._init_cache()

        # Check cache first
        cache_key = f"course:{course_id}"
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached:
                logger.debug("lms_course_cache_hit", course_id=course_id)
                return cached

        try:
            client = await self._get_client()
            response = await client.get(
                f"{self.config.base_url}/api/courses/{course_id}"
            )

            if response.status_code == 200:
                data = response.json()
                # Cache the result
                if self._cache:
                    await self._cache.set(cache_key, data, self.CACHE_TTL_COURSE)
                return data

            return None

        except Exception as e:
            logger.error(
                "lms_get_course_info_error",
                course_id=course_id,
                error=str(e)
            )
            return None

    async def get_user_progress(
        self,
        course_id: str,
        user_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get user's progress in a course.

        Args:
            course_id: Course identifier
            user_id: User identifier

        Returns:
            Progress info dict or None
        """
        try:
            client = await self._get_client()
            response = await client.get(
                f"{self.config.base_url}/api/courses/{course_id}/progress/{user_id}"
            )

            if response.status_code == 200:
                return response.json()

            return None

        except Exception as e:
            logger.error(
                "lms_get_progress_error",
                course_id=course_id,
                user_id=user_id,
                error=str(e)
            )
            return None

    async def get_scorm_by_lesson(
        self,
        class_num: int,
        lesson_num: int,
        subject: str = "TTNT",
        user_id: str = "anonymous"
    ) -> Dict[str, Any]:
        """
        Get SCORM lesson by class, lesson number and subject.

        Calls aibuddy LMS API: POST /scorm/view-url
        Matching aibuddy-ai implementation.

        Args:
            class_num: Class number (1-12)
            lesson_num: Lesson number
            subject: Subject code (TTNT, VHNT, HTLT, SDTGBH)
            user_id: User identifier (optional)

        Returns:
            Dict with SCORM URL and metadata (matches aibuddy-ai response format)
        """
        logger.info(
            "lms_get_scorm_by_lesson",
            class_num=class_num,
            lesson_num=lesson_num,
            subject=subject,
            user_id=user_id
        )

        # Subject display names - Import from centralized source
        try:
            from core.constants import SUBJECT_MAP
            SUBJECT_NAMES = {
                "TTNT": SUBJECT_MAP.get("ttnt", "Trí tuệ nhân tạo"),
                "VHNT": SUBJECT_MAP.get("vhnt", "Giáo dục văn hóa - nghệ thuật"),
                "HTLT": SUBJECT_MAP.get("htlt", "Hành trình lí tưởng - Tuổi trẻ Việt Nam"),
                "SDTGBH": SUBJECT_MAP.get("sd", "Sống đẹp theo gương Bác Hồ"),
            }
        except ImportError:
            SUBJECT_NAMES = {
                "TTNT": "Trí tuệ nhân tạo",
                "VHNT": "Giáo dục văn hóa - nghệ thuật",
                "HTLT": "Hành trình lí tưởng - Tuổi trẻ Việt Nam",
                "SDTGBH": "Sống đẹp theo gương Bác Hồ",
            }

        try:
            # Create a fresh client for each request to avoid connection pooling issues
            # This is more reliable for external API calls
            async with httpx.AsyncClient(
                timeout=self.config.timeout,
                headers={"Content-Type": "application/json"}
            ) as client:
                # Call LMS API endpoint with POST (matching aibuddy-ai)
                # Payload format: { "grade": str, "subject": str, "lesson": str }
                scorm_payload = {
                    "grade": str(class_num),
                    "subject": subject.upper(),
                    "lesson": str(lesson_num)
                }

                logger.info(
                    "lms_scorm_api_call",
                    url=f"{self.config.base_url}/scorm/view-url",
                    payload=scorm_payload
                )

                response = await client.post(
                    f"{self.config.base_url}/scorm/view-url",
                    json=scorm_payload
                )

                if response.status_code in (200, 201):
                    scorm_data = response.json()
                    logger.info(
                        "lms_scorm_lesson_found",
                        class_num=class_num,
                        lesson_num=lesson_num,
                        subject=subject
                    )

                    # Format response like aibuddy-ai
                    if "lms_data" in scorm_data and "data" in scorm_data["lms_data"]:
                        item = scorm_data["lms_data"]["data"][0]
                        grade = item.get("grade", class_num)
                        lesson = item.get("lesson", lesson_num)
                        item_subject = item.get("subject", subject)
                        display_name = SUBJECT_NAMES.get(item_subject, item_subject)

                        scorm_data["reply"] = f"Đây là bài học SCORM cho lớp {grade}, môn {display_name}, bài {lesson}."
                        scorm_data["success"] = True
                    else:
                        display_name = SUBJECT_NAMES.get(subject.upper(), subject)
                        scorm_data["reply"] = f"Đây là bài học SCORM cho lớp {class_num}, môn {display_name}, bài {lesson_num}."
                        scorm_data["success"] = True

                    return scorm_data

                logger.warning(
                    "lms_scorm_lesson_not_found",
                    class_num=class_num,
                    lesson_num=lesson_num,
                    subject=subject,
                    status=response.status_code,
                    response_text=response.text[:500] if response.text else ""
                )
                return {
                    "success": False,
                    "error": f"SCORM lesson not found (class {class_num}, lesson {lesson_num}, subject {subject})",
                    "reply": "Xin lỗi, đã có lỗi khi truy cập vào hệ thống SCORM.",
                    "status": "error",
                }

        except Exception as e:
            logger.error(
                "lms_get_scorm_by_lesson_error",
                class_num=class_num,
                lesson_num=lesson_num,
                subject=subject,
                error=str(e)
            )
            return {
                "success": False,
                "error": str(e),
                "reply": "Xin lỗi, đã có lỗi khi truy cập vào hệ thống SCORM.",
                "status": "error",
            }

    async def list_courses(
        self,
        category: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        List available courses.

        Args:
            category: Optional category filter
            limit: Maximum courses to return

        Returns:
            List of course info dicts
        """
        try:
            client = await self._get_client()

            params = {"limit": limit}
            if category:
                params["category"] = category

            response = await client.get(
                f"{self.config.base_url}/api/courses",
                params=params
            )

            if response.status_code == 200:
                data = response.json()
                return data.get("courses", [])

            return []

        except Exception as e:
            logger.error("lms_list_courses_error", error=str(e))
            return []


# Global service instance
_lms_service: Optional[LMSService] = None


def get_lms_service() -> LMSService:
    """Get or create global LMS service instance"""
    global _lms_service
    if _lms_service is None:
        _lms_service = LMSService()
    return _lms_service


async def reset_lms_service() -> None:
    """Reset the global LMS service for test isolation."""
    global _lms_service
    if _lms_service is not None:
        await _lms_service.close()
        _lms_service = None
