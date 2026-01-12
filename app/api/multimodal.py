"""
Multi-modal API Endpoint
Handle image, audio, and mixed content uploads for chat
"""
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from pydantic import BaseModel
import structlog

from ..services.ocr_service import OCRService, get_ocr_service
from ..services.vision_service import VisionService, get_vision_service
from ..services.stt_upload_service import STTUploadService, get_stt_upload_service

logger = structlog.get_logger(__name__)


def _get_user_friendly_error(error: Exception) -> str:
    """Convert technical error to user-friendly message."""
    error_str = str(error).lower()

    if "timeout" in error_str or "timed out" in error_str:
        return "Yêu cầu mất quá nhiều thời gian. Vui lòng thử lại."

    if "connection" in error_str and ("refused" in error_str or "error" in error_str):
        return "Không thể kết nối đến hệ thống. Vui lòng thử lại sau."

    if "file" in error_str and ("size" in error_str or "large" in error_str):
        return "File quá lớn. Vui lòng chọn file nhỏ hơn."

    if "format" in error_str or "decode" in error_str or "invalid" in error_str:
        return "Định dạng file không hỗ trợ. Vui lòng thử file khác."

    return "Xin lỗi, có lỗi xảy ra khi xử lý file. Vui lòng thử lại."


# Configuration - reasonable defaults
MAX_FILE_SIZE_MB = 10
MAX_FILES_PER_REQUEST = 5

# Supported file types
IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp"}
AUDIO_TYPES = {
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav",
    "audio/m4a", "audio/x-m4a", "audio/mp4", "audio/webm", "audio/ogg"
}

# Router
multimodal_router = APIRouter(prefix="/api/chat", tags=["multimodal"])


class MultimodalResponse(BaseModel):
    """Response from multimodal processing"""
    query: str
    enhanced_query: str
    extracted_content: List[dict]
    session_id: str
    processed_files: int


class ProcessedFile(BaseModel):
    """Individual processed file result"""
    filename: str
    file_type: str
    content_type: str
    extracted_text: Optional[str] = None
    description: Optional[str] = None
    error: Optional[str] = None


async def process_image_file(
    file: UploadFile,
    ocr_service: OCRService,
    vision_service: VisionService,
    include_description: bool = True
) -> ProcessedFile:
    """
    Process an image file with OCR and optional vision description.

    Args:
        file: Uploaded image file
        ocr_service: OCR service instance
        vision_service: Vision service instance
        include_description: Whether to include vision description

    Returns:
        ProcessedFile with extracted content
    """
    result = ProcessedFile(
        filename=file.filename or "unknown",
        file_type="image",
        content_type=file.content_type or "image/unknown"
    )

    try:
        # Extract text with OCR
        extracted_text = await ocr_service.extract(file)
        result.extracted_text = extracted_text

        # Get vision description if requested
        if include_description:
            description = await vision_service.describe(file)
            result.description = description

    except Exception as e:
        logger.error(
            "image_processing_error",
            filename=file.filename,
            error=str(e)
        )
        result.error = str(e)

    return result


async def process_audio_file(
    file: UploadFile,
    stt_service: STTUploadService,
    language: str = "vi"
) -> ProcessedFile:
    """
    Process an audio file with transcription.

    Args:
        file: Uploaded audio file
        stt_service: STT service instance
        language: Language hint

    Returns:
        ProcessedFile with transcribed content
    """
    result = ProcessedFile(
        filename=file.filename or "unknown",
        file_type="audio",
        content_type=file.content_type or "audio/unknown"
    )

    try:
        transcribed_text = await stt_service.transcribe(file, language=language)
        result.extracted_text = transcribed_text

    except Exception as e:
        logger.error(
            "audio_processing_error",
            filename=file.filename,
            error=str(e)
        )
        result.error = str(e)

    return result


def combine_multimodal_content(
    query: str,
    processed_files: List[ProcessedFile]
) -> str:
    """
    Combine query with extracted multimodal content.

    Args:
        query: Original user query
        processed_files: List of processed files

    Returns:
        Enhanced query with context from files
    """
    context_parts = []

    for file in processed_files:
        if file.error:
            continue

        parts = []

        if file.extracted_text:
            if file.file_type == "image":
                parts.append(f"[Văn bản từ ảnh '{file.filename}']: {file.extracted_text}")
            else:
                parts.append(f"[Nội dung ghi âm '{file.filename}']: {file.extracted_text}")

        if file.description:
            parts.append(f"[Mô tả ảnh '{file.filename}']: {file.description}")

        if parts:
            context_parts.append("\n".join(parts))

    if not context_parts:
        return query

    # Build enhanced query
    context = "\n\n".join(context_parts)
    enhanced_query = f"""Câu hỏi của học sinh: {query}

Nội dung đính kèm:
{context}

Dựa trên câu hỏi và nội dung đính kèm, hãy trả lời học sinh."""

    return enhanced_query


@multimodal_router.post("/multimodal", response_model=MultimodalResponse)
async def process_multimodal(
    query: str = Form(..., description="User query/question"),
    files: List[UploadFile] = File(default=[], description="Uploaded files (images/audio)"),
    session_id: str = Form(default="", description="Session ID"),
    user_id: str = Form(default="", description="User ID"),
    subject: str = Form(default="", description="Subject code"),
    include_description: bool = Form(default=True, description="Include vision descriptions"),
    language: str = Form(default="vi", description="Language hint for transcription")
):
    """
    Process multimodal chat request with file uploads.

    Accepts:
    - query: The user's question/text
    - files: Optional list of image/audio files
    - session_id, user_id: Session identifiers
    - subject: Subject code for context
    - include_description: Whether to include vision descriptions
    - language: Language hint for audio transcription

    Returns:
    - enhanced_query: Query combined with extracted file content
    - extracted_content: Details of each processed file

    Max file size: 10MB
    Max files per request: 5
    """
    # Validate file count
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Maximum: {MAX_FILES_PER_REQUEST}"
        )

    logger.info(
        "multimodal_request",
        query_length=len(query),
        file_count=len(files),
        session_id=session_id
    )

    # Get services
    ocr_service = get_ocr_service()
    vision_service = get_vision_service()
    stt_service = get_stt_upload_service()

    processed_files: List[ProcessedFile] = []

    for file in files:
        # Validate file size
        content = await file.read()
        await file.seek(0)

        if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
            processed_files.append(ProcessedFile(
                filename=file.filename or "unknown",
                file_type="unknown",
                content_type=file.content_type or "unknown",
                error=f"File too large. Maximum: {MAX_FILE_SIZE_MB}MB"
            ))
            continue

        # Route by file type
        content_type = file.content_type or ""

        if content_type in IMAGE_TYPES:
            result = await process_image_file(
                file, ocr_service, vision_service, include_description
            )
            processed_files.append(result)

        elif content_type in AUDIO_TYPES:
            result = await process_audio_file(file, stt_service, language)
            processed_files.append(result)

        else:
            processed_files.append(ProcessedFile(
                filename=file.filename or "unknown",
                file_type="unknown",
                content_type=content_type,
                error=f"Unsupported file type: {content_type}"
            ))

    # Combine content
    enhanced_query = combine_multimodal_content(query, processed_files)

    logger.info(
        "multimodal_processed",
        processed_count=len([f for f in processed_files if not f.error]),
        enhanced_query_length=len(enhanced_query)
    )

    return MultimodalResponse(
        query=query,
        enhanced_query=enhanced_query,
        extracted_content=[f.model_dump() for f in processed_files],
        session_id=session_id,
        processed_files=len(files)
    )


@multimodal_router.post("/multimodal/ocr")
async def ocr_only(
    file: UploadFile = File(..., description="Image file for OCR")
):
    """
    Extract text from image using OCR only.

    Args:
        file: Image file

    Returns:
        Extracted text
    """
    ocr_service = get_ocr_service()

    if file.content_type not in IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}"
        )

    try:
        text = await ocr_service.extract(file)
        return {"text": text, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=_get_user_friendly_error(e))


@multimodal_router.post("/multimodal/vision")
async def vision_only(
    file: UploadFile = File(..., description="Image file for description"),
    context: str = Form(default="", description="Optional context")
):
    """
    Get image description using vision API only.

    Args:
        file: Image file
        context: Optional context for analysis

    Returns:
        Image description
    """
    vision_service = get_vision_service()

    if file.content_type not in IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}"
        )

    try:
        description = await vision_service.describe(file, context=context)
        return {"description": description, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=_get_user_friendly_error(e))


@multimodal_router.post("/multimodal/transcribe")
async def transcribe_only(
    file: UploadFile = File(..., description="Audio file for transcription"),
    language: str = Form(default="vi", description="Language hint")
):
    """
    Transcribe audio file only.

    Args:
        file: Audio file
        language: Language hint

    Returns:
        Transcribed text
    """
    stt_service = get_stt_upload_service()

    if file.content_type not in AUDIO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}"
        )

    try:
        text = await stt_service.transcribe(file, language=language)
        return {"text": text, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=_get_user_friendly_error(e))
