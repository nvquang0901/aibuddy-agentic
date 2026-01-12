"""
Book API
Endpoints for PDF book/lesson retrieval
"""
from typing import Optional, Dict, Any
from datetime import timedelta
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
import structlog

# MinIO client for PDF retrieval
try:
    from minio import Minio as MinioClient
    from minio.error import S3Error
    MINIO_AVAILABLE = True
except ImportError:
    MinioClient = None
    MINIO_AVAILABLE = False

# Import centralized MinIO config
try:
    from app.pdf.config import get_minio_config
    MINIO_CONFIG_AVAILABLE = True
except ImportError:
    get_minio_config = None
    MINIO_CONFIG_AVAILABLE = False

logger = structlog.get_logger(__name__)

# Log module initialization for debugging
logger.info(
    "book_module_init",
    minio_available=MINIO_AVAILABLE,
    minio_config_available=MINIO_CONFIG_AVAILABLE,
)


class PDFService:
    """Simple PDF service for MinIO retrieval"""

    def __init__(self):
        if MINIO_CONFIG_AVAILABLE and get_minio_config:
            config = get_minio_config()
            self.endpoint = config.endpoint
            self.access_key = config.access_key
            self.secret_key = config.secret_key
            self.secure = config.secure
            self.bucket = config.bucket
            logger.info(
                "pdf_service_init_from_config",
                endpoint=self.endpoint,
                bucket=self.bucket,
                secure=self.secure,
                config_source="app.pdf.config",
            )
        else:
            # Fallback to defaults if config not available
            self.endpoint = "ai-buddy-minio:9000"
            self.access_key = "minioadmin"
            self.secret_key = "minioadmin"
            self.secure = False
            self.bucket = "aibuddy-books"
            logger.warning(
                "pdf_service_init_fallback",
                endpoint=self.endpoint,
                bucket=self.bucket,
                reason="MINIO_CONFIG_AVAILABLE=False or get_minio_config is None",
            )
        self._client = None

    def _get_client(self):
        if not MINIO_AVAILABLE:
            logger.error("minio_client_error", error="minio package not installed")
            raise RuntimeError("minio package not installed")
        if self._client is None:
            logger.info(
                "minio_client_creating",
                endpoint=self.endpoint,
                secure=self.secure,
            )
            try:
                self._client = MinioClient(
                    self.endpoint,
                    access_key=self.access_key,
                    secret_key=self.secret_key,
                    secure=self.secure
                )
                logger.info("minio_client_created", endpoint=self.endpoint)
            except Exception as e:
                logger.error(
                    "minio_client_create_error",
                    endpoint=self.endpoint,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise
        return self._client

    def _normalize_lesson_type(self, lesson_type: str) -> str:
        """Normalize lesson_type: LT/TH uppercase, general lowercase."""
        lt = lesson_type.lower()
        if lt in ("lt", "th"):
            return lt.upper()
        return lt  # "general" stays lowercase

    def _build_path(self, subject: str, class_id: str, lesson_type: str, lesson: int) -> str:
        return f"{subject}/{class_id}/{lesson_type}/lesson{lesson}.pdf"

    async def get_pdf_url(
        self,
        subject: str,
        class_id: str,
        lesson_type: str,
        lesson: int,
        ttl_seconds: int = 60
    ) -> Dict[str, Any]:
        normalized_type = self._normalize_lesson_type(lesson_type)
        path = self._build_path(subject.lower(), class_id, normalized_type, lesson)

        logger.info(
            "pdf_url_request",
            subject=subject,
            class_id=class_id,
            lesson_type=lesson_type,
            normalized_type=normalized_type,
            lesson=lesson,
            path=path,
            bucket=self.bucket,
            ttl_seconds=ttl_seconds,
        )

        try:
            client = self._get_client()

            # Check if file exists
            try:
                stat_result = client.stat_object(self.bucket, path)
                logger.info(
                    "pdf_stat_success",
                    path=path,
                    bucket=self.bucket,
                    size=stat_result.size,
                    last_modified=str(stat_result.last_modified),
                    etag=stat_result.etag,
                )
            except S3Error as e:
                if e.code == "NoSuchKey":
                    logger.warning(
                        "pdf_not_found",
                        path=path,
                        bucket=self.bucket,
                        error_code=e.code,
                    )
                    return {"exists": False, "url": None, "filename": path, "content_type": None}
                logger.error(
                    "pdf_stat_s3_error",
                    path=path,
                    bucket=self.bucket,
                    error_code=e.code,
                    error_message=str(e),
                )
                raise

            # Generate presigned URL
            url = client.presigned_get_object(self.bucket, path, expires=timedelta(seconds=ttl_seconds))

            # Log URL info (mask signature for security)
            url_base = url.split("?")[0] if "?" in url else url
            logger.info(
                "pdf_url_generated",
                path=path,
                bucket=self.bucket,
                url_base=url_base,
                ttl_seconds=ttl_seconds,
                url_length=len(url),
            )

            return {"exists": True, "url": url, "filename": path, "content_type": "application/pdf"}

        except Exception as e:
            logger.error(
                "pdf_url_error",
                path=path,
                bucket=self.bucket,
                endpoint=self.endpoint,
                error=str(e),
                error_type=type(e).__name__,
            )
            return {"exists": False, "url": None, "filename": path, "error": str(e)}

    async def check_pdf_exists(self, subject: str, class_id: str, lesson_type: str, lesson: int) -> bool:
        normalized_type = self._normalize_lesson_type(lesson_type)
        path = self._build_path(subject.lower(), class_id, normalized_type, lesson)
        logger.debug(
            "pdf_check_exists_request",
            path=path,
            bucket=self.bucket,
        )
        try:
            client = self._get_client()
            client.stat_object(self.bucket, path)
            logger.debug("pdf_check_exists_found", path=path)
            return True
        except Exception as e:
            logger.debug(
                "pdf_check_exists_not_found",
                path=path,
                error=str(e),
            )
            return False


def get_pdf_service() -> Optional[PDFService]:
    """Get PDF service instance"""
    if not MINIO_AVAILABLE:
        logger.warning(
            "pdf_service_unavailable",
            reason="minio package not installed",
            minio_available=MINIO_AVAILABLE,
            minio_config_available=MINIO_CONFIG_AVAILABLE,
        )
        return None
    logger.debug("pdf_service_creating")
    return PDFService()

# Router
book_router = APIRouter(prefix="/api/book", tags=["book"])


# Valid subjects
VALID_SUBJECTS = {"ttnt", "vhnt", "htlt", "sd", "block"}

# Subject display names - Import from centralized source (core.constants)
try:
    from core.constants import SUBJECT_MAP as SUBJECT_NAMES
except ImportError:
    logger.warning("core.constants not available, using local SUBJECT_NAMES")
    SUBJECT_NAMES = {
        "ttnt": "Trí tuệ nhân tạo",
        "vhnt": "Giáo dục văn hóa - nghệ thuật",
        "htlt": "Hành trình lí tưởng - Tuổi trẻ Việt Nam",
        "sd": "Sống đẹp theo gương Bác Hồ",
        "block": "Lập trình trực quan",
    }


@book_router.get("/{subject}/{class_id}/{lesson_type}/{lesson}")
async def get_pdf_url(
    subject: str,
    class_id: str,
    lesson_type: str,
    lesson: int,
    ttl: int = Query(default=60, ge=10, le=3600, description="URL TTL in seconds"),
    redirect: bool = Query(default=True, description="Redirect to presigned URL (default: True)")
):
    """
    Get presigned URL for PDF book/lesson.

    By default, redirects to the presigned MinIO URL (302 redirect).
    Use redirect=false to get JSON response with URL metadata.

    Args:
        subject: Subject code (ttnt, vhnt, htlt, sd, block)
        class_id: Class/grade ID (1-12)
        lesson_type: Lesson type (LT=Lý thuyết, TH=Thực hành)
        lesson: Lesson number
        ttl: URL TTL in seconds (default: 60)
        redirect: Whether to redirect to URL or return JSON (default: True)

    Returns:
        302 redirect to presigned URL (if redirect=true)
        JSON with presigned URL and metadata (if redirect=false)
    """
    # Validate subject
    if subject.lower() not in VALID_SUBJECTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid subject: {subject}. Valid: {list(VALID_SUBJECTS)}"
        )

    # Validate class_id
    try:
        class_num = int(class_id)
        if class_num < 1 or class_num > 12:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid class_id: {class_id}. Must be 1-12"
            )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid class_id: {class_id}. Must be a number"
        )

    # Validate lesson_type
    # Valid types: LT (Lý thuyết), TH (Thực hành), general (default theory for non-ttnt subjects)
    if lesson_type.lower() not in {"lt", "th", "general"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid lesson_type: {lesson_type}. Valid: LT, TH, general"
        )

    # Validate lesson
    if lesson < 1:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid lesson: {lesson}. Must be >= 1"
        )

    logger.info(
        "book_api_get_pdf_url",
        subject=subject,
        class_id=class_id,
        lesson_type=lesson_type,
        lesson=lesson,
        ttl=ttl,
        redirect=redirect,
    )

    service = get_pdf_service()
    if service is None:
        # Return mock response for development
        logger.warning(
            "book_api_service_unavailable",
            subject=subject,
            class_id=class_id,
            lesson_type=lesson_type,
            lesson=lesson,
        )
        return {
            "exists": False,
            "url": None,
            "filename": f"{subject}/{class_id}/{lesson_type}/lesson{lesson}.pdf",
            "content_type": "application/pdf",
            "subject_name": SUBJECT_NAMES.get(subject.lower(), subject),
            "error": "PDF service not available"
        }

    result = await service.get_pdf_url(
        subject.lower(),
        class_id,
        lesson_type,
        lesson,
        ttl_seconds=ttl
    )

    # Add subject name
    result["subject_name"] = SUBJECT_NAMES.get(subject.lower(), subject)

    if not result.get("exists"):
        logger.warning(
            "book_api_pdf_not_found",
            subject=subject,
            class_id=class_id,
            lesson_type=lesson_type,
            lesson=lesson,
            filename=result.get("filename"),
            error=result.get("error"),
        )
        raise HTTPException(
            status_code=404,
            detail=f"PDF not found: {result.get('filename')}"
        )

    # Redirect to presigned URL if redirect=true (default)
    if redirect and result.get("url"):
        url_base = result["url"].split("?")[0] if "?" in result["url"] else result["url"]
        logger.info(
            "book_api_redirect",
            subject=subject,
            class_id=class_id,
            lesson_type=lesson_type,
            lesson=lesson,
            url_base=url_base,
        )
        return RedirectResponse(url=result["url"], status_code=302)

    logger.info(
        "book_api_json_response",
        subject=subject,
        class_id=class_id,
        lesson_type=lesson_type,
        lesson=lesson,
        exists=result.get("exists"),
    )
    return result


@book_router.get("/{subject}/{class_id}/{lesson_type}/{lesson}/check")
async def check_pdf_exists(
    subject: str,
    class_id: str,
    lesson_type: str,
    lesson: int
):
    """
    Check if PDF book/lesson exists.

    Returns:
        JSON with exists status
    """
    service = get_pdf_service()
    if service is None:
        return {
            "exists": False,
            "filename": f"{subject}/{class_id}/{lesson_type}/lesson{lesson}.pdf"
        }

    exists = await service.check_pdf_exists(
        subject.lower(),
        class_id,
        lesson_type,
        lesson
    )

    # Use normalized lesson_type for filename
    normalized_type = service._normalize_lesson_type(lesson_type)
    return {
        "exists": exists,
        "filename": f"{subject.lower()}/{class_id}/{normalized_type}/lesson{lesson}.pdf"
    }


@book_router.get("/subjects")
async def list_subjects():
    """
    List available subjects.

    Returns:
        List of subject codes and names
    """
    return {
        "subjects": [
            {"code": code, "name": name}
            for code, name in SUBJECT_NAMES.items()
        ]
    }
