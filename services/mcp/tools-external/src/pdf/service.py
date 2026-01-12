"""
PDF Service
MinIO-based PDF storage and retrieval service
"""
import base64
from typing import Optional, Dict, Any, TYPE_CHECKING
from datetime import timedelta
import structlog

if TYPE_CHECKING:
    from minio import Minio

try:
    from minio import Minio as MinioClient
    from minio.error import S3Error
    MINIO_AVAILABLE = True
except ImportError:
    MinioClient = None
    MINIO_AVAILABLE = False

from .config import MinIOConfig, get_minio_config

logger = structlog.get_logger(__name__)

# Valid subjects for PDF books
VALID_SUBJECTS = {"ttnt", "vhnt", "htlt", "sd", "block"}

# Valid lesson types
VALID_LESSON_TYPES = {"LT", "TH"}


class PDFService:
    """
    PDF Service for retrieving educational materials from MinIO.

    Provides functionality to:
    - Get presigned URLs for PDF files
    - Stream PDF content
    - Build consistent file paths

    Path Pattern: {subject}/{class_id}/{lesson_type}/lesson{lesson}.pdf

    Usage:
        service = PDFService()
        result = await service.get_pdf_url("ttnt", "10", "LT", 1)
        # Returns: {exists: True, url: "...", filename: "...", content_type: "application/pdf"}
    """

    def __init__(self, config: Optional[MinIOConfig] = None):
        """
        Initialize PDF service.

        Args:
            config: MinIO configuration (defaults to global config)
        """
        self.config = config or get_minio_config()
        self._client: Optional["Minio"] = None

    def _get_client(self) -> "Minio":
        """Get or create MinIO client"""
        if not MINIO_AVAILABLE:
            raise RuntimeError("minio package not installed")

        if self._client is None:
            # Strip http:// or https:// prefix if present (MinIO client expects host:port only)
            endpoint = self.config.endpoint
            if endpoint.startswith("http://"):
                endpoint = endpoint[7:]
            elif endpoint.startswith("https://"):
                endpoint = endpoint[8:]

            self._client = MinioClient(
                endpoint,
                access_key=self.config.access_key,
                secret_key=self.config.secret_key,
                secure=self.config.secure
            )
        return self._client

    def _build_path(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int
    ) -> str:
        """
        Build MinIO object path for PDF.

        Args:
            subject: Subject code (ttnt, vhnt, htlt, sd, block)
            class_id: Class/grade ID (1-12)
            lesson_type: Lesson type (LT=Lý thuyết, TH=Thực hành)
            lesson: Lesson number

        Returns:
            Object path string

        Path Pattern: {subject}/{class_id}/{lesson_type}/lesson{lesson}.pdf
        """
        return f"{subject}/{class_id}/{lesson_type}/lesson{lesson}.pdf"

    def _validate_params(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int
    ) -> tuple[bool, str]:
        """
        Validate request parameters.

        Returns:
            Tuple of (is_valid, error_message)
        """
        if subject.lower() not in VALID_SUBJECTS:
            return False, f"Invalid subject: {subject}. Valid: {VALID_SUBJECTS}"

        try:
            class_num = int(class_id)
            if class_num < 1 or class_num > 12:
                return False, f"Invalid class_id: {class_id}. Must be 1-12"
        except ValueError:
            return False, f"Invalid class_id: {class_id}. Must be a number"

        if lesson_type.upper() not in VALID_LESSON_TYPES:
            return False, f"Invalid lesson_type: {lesson_type}. Valid: {VALID_LESSON_TYPES}"

        if lesson < 1:
            return False, f"Invalid lesson number: {lesson}. Must be >= 1"

        return True, ""

    async def get_pdf_url(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int,
        ttl_seconds: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Get presigned URL for PDF file.

        Args:
            subject: Subject code
            class_id: Class/grade ID
            lesson_type: Lesson type (LT/TH)
            lesson: Lesson number
            ttl_seconds: URL TTL (defaults to config)

        Returns:
            Dict with keys:
            - exists: bool - Whether file exists
            - url: str or None - Presigned URL if exists
            - filename: str - Object path
            - content_type: str - MIME type
        """
        # Validate parameters
        is_valid, error = self._validate_params(subject, class_id, lesson_type, lesson)
        if not is_valid:
            return {
                "exists": False,
                "url": None,
                "filename": None,
                "content_type": None,
                "error": error
            }

        # Build path
        path = self._build_path(
            subject.lower(),
            class_id,
            lesson_type.upper(),
            lesson
        )

        logger.info(
            "pdf_get_url",
            subject=subject,
            class_id=class_id,
            lesson_type=lesson_type,
            lesson=lesson,
            path=path
        )

        try:
            client = self._get_client()

            # Check if file exists
            try:
                client.stat_object(self.config.bucket, path)
            except S3Error as e:
                if e.code == "NoSuchKey":
                    logger.info("pdf_not_found", path=path)
                    return {
                        "exists": False,
                        "url": None,
                        "filename": path,
                        "content_type": None
                    }
                raise

            # Generate presigned URL
            ttl = ttl_seconds or self.config.url_ttl
            url = client.presigned_get_object(
                self.config.bucket,
                path,
                expires=timedelta(seconds=ttl)
            )

            logger.info("pdf_url_generated", path=path, ttl=ttl)

            return {
                "exists": True,
                "url": url,
                "filename": path,
                "content_type": "application/pdf"
            }

        except Exception as e:
            logger.error("pdf_url_error", path=path, error=str(e))
            return {
                "exists": False,
                "url": None,
                "filename": path,
                "content_type": None,
                "error": str(e)
            }

    async def get_pdf_stream(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int
    ) -> Optional[bytes]:
        """
        Get PDF file content as bytes.

        Args:
            subject: Subject code
            class_id: Class/grade ID
            lesson_type: Lesson type (LT/TH)
            lesson: Lesson number

        Returns:
            PDF content as bytes, or None if not found
        """
        # Validate parameters
        is_valid, error = self._validate_params(subject, class_id, lesson_type, lesson)
        if not is_valid:
            logger.warning("pdf_stream_invalid_params", error=error)
            return None

        path = self._build_path(
            subject.lower(),
            class_id,
            lesson_type.upper(),
            lesson
        )

        logger.info("pdf_get_stream", path=path)

        try:
            client = self._get_client()
            response = client.get_object(self.config.bucket, path)

            data = response.read()
            response.close()
            response.release_conn()

            logger.info("pdf_stream_retrieved", path=path, size=len(data))
            return data

        except S3Error as e:
            if e.code == "NoSuchKey":
                logger.info("pdf_stream_not_found", path=path)
                return None
            logger.error("pdf_stream_error", path=path, error=str(e))
            return None
        except Exception as e:
            logger.error("pdf_stream_error", path=path, error=str(e))
            return None

    async def get_pdf_base64(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int
    ) -> Optional[str]:
        """
        Get PDF file content as base64 encoded string.

        Args:
            subject: Subject code
            class_id: Class/grade ID
            lesson_type: Lesson type (LT/TH)
            lesson: Lesson number

        Returns:
            Base64 encoded PDF content, or None if not found
        """
        data = await self.get_pdf_stream(subject, class_id, lesson_type, lesson)
        if data:
            return base64.b64encode(data).decode("utf-8")
        return None

    async def check_pdf_exists(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int
    ) -> bool:
        """
        Check if PDF file exists.

        Args:
            subject: Subject code
            class_id: Class/grade ID
            lesson_type: Lesson type (LT/TH)
            lesson: Lesson number

        Returns:
            True if file exists
        """
        is_valid, _ = self._validate_params(subject, class_id, lesson_type, lesson)
        if not is_valid:
            return False

        path = self._build_path(
            subject.lower(),
            class_id,
            lesson_type.upper(),
            lesson
        )

        try:
            client = self._get_client()
            client.stat_object(self.config.bucket, path)
            return True
        except S3Error:
            return False
        except Exception:
            return False


# Global service instance
_pdf_service: Optional[PDFService] = None


def get_pdf_service() -> PDFService:
    """Get or create global PDF service instance"""
    global _pdf_service
    if _pdf_service is None:
        _pdf_service = PDFService()
    return _pdf_service
