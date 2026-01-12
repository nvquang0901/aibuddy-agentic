"""
Admin Routes
API routes for admin interface
"""
from typing import List, Optional
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends, Query, Body
from pydantic import BaseModel, Field
import structlog

from .auth import (
    AdminUser,
    AdminRole,
    verify_admin,
    require_role,
    require_permission,
    authenticate_admin,
    create_admin_token,
    list_admin_users,
)
from .kb_manager import (
    KBManager,
    KBCollection,
    KBDocument,
    SearchResult,
    get_kb_manager,
)

logger = structlog.get_logger(__name__)

# Router
admin_router = APIRouter(prefix="/admin", tags=["admin"])


# ==================== Request/Response Models ====================

class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    user: AdminUser
    expires_in: int = Field(default=86400, description="Token expiry in seconds")


class UploadDocumentRequest(BaseModel):
    title: str
    content: str
    content_type: str = "text"
    metadata: dict = Field(default_factory=dict)


class CreateCollectionRequest(BaseModel):
    name: str
    description: str = ""
    metadata: dict = Field(default_factory=dict)


class SearchTestRequest(BaseModel):
    query: str
    collection_id: str
    expected_doc_id: Optional[str] = None


class LogEntry(BaseModel):
    id: str
    timestamp: datetime
    level: str
    message: str
    source: str = ""
    metadata: dict = Field(default_factory=dict)


class AuditLog(BaseModel):
    id: str
    timestamp: datetime
    admin_id: str
    admin_username: str
    action: str
    resource_type: str
    resource_id: str
    details: dict = Field(default_factory=dict)


# ==================== Authentication ====================

@admin_router.post("/login", response_model=LoginResponse)
async def admin_login(request: LoginRequest):
    """
    Admin login endpoint.

    Returns JWT token for authenticated admin.
    """
    admin = await authenticate_admin(request.username, request.password)
    if admin is None:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_admin_token(admin)

    logger.info(
        "admin_login",
        username=request.username,
        role=admin.role.value
    )

    return LoginResponse(
        token=token,
        user=admin,
    )


@admin_router.get("/me", response_model=AdminUser)
async def get_current_admin_user(admin: AdminUser = Depends(verify_admin)):
    """Get current admin user info"""
    return admin


@admin_router.get("/users", response_model=List[AdminUser])
async def list_admins(admin: AdminUser = Depends(verify_admin)):
    """
    List all admin users.

    Requires: SUPER_ADMIN or MODERATOR role
    """
    if admin.role not in [AdminRole.SUPER_ADMIN, AdminRole.MODERATOR]:
        raise HTTPException(status_code=403, detail="Permission denied")

    return await list_admin_users()


# ==================== KB Management ====================

@admin_router.get("/kb/collections", response_model=List[KBCollection])
async def list_kb_collections(admin: AdminUser = Depends(verify_admin)):
    """
    List all KB collections.

    Requires: kb:read permission
    """
    if not admin.has_permission("kb:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    return await manager.list_collections()


@admin_router.get("/kb/collections/{collection_id}")
async def get_kb_collection(
    collection_id: str,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Get a specific KB collection.

    Requires: kb:read permission
    """
    if not admin.has_permission("kb:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    collection = await manager.get_collection(collection_id)

    if collection is None:
        raise HTTPException(status_code=404, detail="Collection not found")

    return collection


@admin_router.post("/kb/collections", response_model=KBCollection)
async def create_kb_collection(
    request: CreateCollectionRequest,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Create a new KB collection.

    Requires: kb:write permission
    """
    if not admin.has_permission("kb:write"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    collection = await manager.create_collection(
        name=request.name,
        description=request.description,
        metadata=request.metadata
    )

    if collection is None:
        raise HTTPException(status_code=500, detail="Failed to create collection")

    logger.info(
        "kb_collection_created",
        admin=admin.username,
        collection_name=request.name
    )

    return collection


@admin_router.delete("/kb/collections/{collection_id}")
async def delete_kb_collection(
    collection_id: str,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Delete a KB collection.

    Requires: kb:delete permission
    """
    if not admin.has_permission("kb:delete"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    success = await manager.delete_collection(collection_id)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete collection")

    logger.info(
        "kb_collection_deleted",
        admin=admin.username,
        collection_id=collection_id
    )

    return {"status": "deleted", "collection_id": collection_id}


@admin_router.get("/kb/collections/{collection_id}/documents")
async def list_kb_documents(
    collection_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    admin: AdminUser = Depends(verify_admin)
):
    """
    List documents in a KB collection.

    Requires: kb:read permission
    """
    if not admin.has_permission("kb:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    documents = await manager.list_documents(collection_id, limit, offset)

    return {
        "collection_id": collection_id,
        "documents": [d.model_dump() for d in documents],
        "count": len(documents),
        "limit": limit,
        "offset": offset,
    }


@admin_router.post("/kb/collections/{collection_id}/documents")
async def upload_kb_document(
    collection_id: str,
    request: UploadDocumentRequest,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Upload a document to KB collection.

    Requires: kb:write permission
    """
    if not admin.has_permission("kb:write"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    document = await manager.upload_document(
        collection_id=collection_id,
        title=request.title,
        content=request.content,
        content_type=request.content_type,
        metadata=request.metadata
    )

    if document is None:
        raise HTTPException(status_code=500, detail="Failed to upload document")

    logger.info(
        "kb_document_uploaded",
        admin=admin.username,
        collection_id=collection_id,
        title=request.title
    )

    return document


@admin_router.delete("/kb/collections/{collection_id}/documents/{document_id}")
async def delete_kb_document(
    collection_id: str,
    document_id: str,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Delete a document from KB collection.

    Requires: kb:delete permission
    """
    if not admin.has_permission("kb:delete"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    success = await manager.delete_document(collection_id, document_id)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete document")

    logger.info(
        "kb_document_deleted",
        admin=admin.username,
        collection_id=collection_id,
        document_id=document_id
    )

    return {"status": "deleted", "document_id": document_id}


# ==================== Search Testing ====================

@admin_router.get("/kb/search")
async def search_kb(
    query: str = Query(..., min_length=1),
    collection_id: Optional[str] = Query(default=None),
    limit: int = Query(default=10, ge=1, le=50),
    admin: AdminUser = Depends(verify_admin)
):
    """
    Search across KB.

    Requires: kb:read permission
    """
    if not admin.has_permission("kb:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    results = await manager.search(query, collection_id, limit)

    return {
        "query": query,
        "collection_id": collection_id,
        "results": [r.model_dump() for r in results],
        "count": len(results),
    }


@admin_router.post("/kb/search/test")
async def test_kb_search(
    request: SearchTestRequest,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Test KB search with expected results.

    Requires: kb:read permission
    """
    if not admin.has_permission("kb:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    manager = get_kb_manager()
    result = await manager.test_search(
        query=request.query,
        collection_id=request.collection_id,
        expected_doc_id=request.expected_doc_id
    )

    return result


# ==================== Logs ====================

@admin_router.get("/logs/errors")
async def get_error_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    admin: AdminUser = Depends(verify_admin)
):
    """
    Get error logs.

    Requires: logs:read permission
    """
    if not admin.has_permission("logs:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    # In production, fetch from logging service
    return {
        "logs": [],
        "count": 0,
        "limit": limit,
        "offset": offset,
    }


@admin_router.get("/logs/audit")
async def get_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    admin_id: Optional[str] = Query(default=None),
    action: Optional[str] = Query(default=None),
    admin: AdminUser = Depends(verify_admin)
):
    """
    Get audit logs.

    Requires: logs:read permission
    """
    if not admin.has_permission("logs:read"):
        raise HTTPException(status_code=403, detail="Permission denied")

    # In production, fetch from audit log service
    return {
        "logs": [],
        "count": 0,
        "limit": limit,
        "offset": offset,
    }


# ==================== Health & Status ====================

@admin_router.get("/health")
async def admin_health():
    """Admin service health check"""
    return {
        "status": "healthy",
        "service": "admin",
        "timestamp": datetime.utcnow().isoformat(),
    }


@admin_router.get("/status")
async def admin_status(admin: AdminUser = Depends(verify_admin)):
    """
    Get admin service status.

    Returns service status and basic metrics.
    """
    return {
        "status": "operational",
        "admin": admin.username,
        "role": admin.role.value,
        "timestamp": datetime.utcnow().isoformat(),
    }
