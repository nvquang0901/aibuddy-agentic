"""
Admin Authentication
Role-based access control for admin interface
"""
from typing import Optional, List
from enum import Enum
from datetime import datetime
from functools import wraps
from fastapi import Request, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog
import jwt

logger = structlog.get_logger(__name__)


class AdminAuthConfig(BaseSettings):
    """Admin authentication configuration."""

    secret_key: str = Field(
        default="change-this-in-production",
        validation_alias=AliasChoices("ADMIN_SECRET_KEY", "admin_secret_key"),
    )
    password: str = Field(
        default="admin123",
        validation_alias=AliasChoices("ADMIN_PASSWORD", "admin_password"),
    )
    algorithm: str = "HS256"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Singleton config
_auth_config: Optional[AdminAuthConfig] = None


def get_auth_config() -> AdminAuthConfig:
    """Get singleton AdminAuthConfig instance."""
    global _auth_config
    if _auth_config is None:
        _auth_config = AdminAuthConfig()
    return _auth_config


# Configuration - for backwards compatibility
ADMIN_SECRET_KEY = get_auth_config().secret_key
ADMIN_ALGORITHM = get_auth_config().algorithm


class AdminRole(str, Enum):
    """Admin role levels"""
    SUPER_ADMIN = "super_admin"     # All access
    CONTENT_ADMIN = "content_admin" # KB + Prompts
    MODERATOR = "moderator"         # Moderation + Users (view only)
    VIEWER = "viewer"               # Dashboard + Logs (read only)


# Role permissions mapping
ROLE_PERMISSIONS = {
    AdminRole.SUPER_ADMIN: [
        "kb:read", "kb:write", "kb:delete",
        "prompts:read", "prompts:write",
        "users:read", "users:write", "users:delete",
        "moderation:read", "moderation:write",
        "analytics:read", "analytics:export",
        "logs:read",
        "settings:read", "settings:write",
    ],
    AdminRole.CONTENT_ADMIN: [
        "kb:read", "kb:write", "kb:delete",
        "prompts:read", "prompts:write",
        "analytics:read",
        "logs:read",
    ],
    AdminRole.MODERATOR: [
        "kb:read",
        "users:read",
        "moderation:read", "moderation:write",
        "analytics:read",
        "logs:read",
    ],
    AdminRole.VIEWER: [
        "analytics:read",
        "logs:read",
    ],
}


class AdminUser(BaseModel):
    """Admin user model"""
    id: str = Field(..., description="User ID")
    username: str = Field(..., description="Username")
    email: str = Field(default="", description="Email")
    role: AdminRole = Field(..., description="Admin role")
    permissions: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_login: Optional[datetime] = None

    def has_permission(self, permission: str) -> bool:
        """Check if user has a specific permission"""
        role_perms = ROLE_PERMISSIONS.get(self.role, [])
        return permission in role_perms or permission in self.permissions


class TokenPayload(BaseModel):
    """JWT token payload"""
    sub: str  # User ID
    username: str
    role: str
    exp: datetime


# Security scheme
security = HTTPBearer(auto_error=False)


def create_admin_token(user: AdminUser, expires_hours: int = 24) -> str:
    """
    Create JWT token for admin user.

    Args:
        user: Admin user
        expires_hours: Token expiration in hours

    Returns:
        JWT token string
    """
    from datetime import timedelta

    payload = {
        "sub": user.id,
        "username": user.username,
        "role": user.role.value,
        "exp": datetime.utcnow() + timedelta(hours=expires_hours),
    }

    return jwt.encode(payload, ADMIN_SECRET_KEY, algorithm=ADMIN_ALGORITHM)


def decode_admin_token(token: str) -> Optional[TokenPayload]:
    """
    Decode and validate JWT token.

    Args:
        token: JWT token string

    Returns:
        TokenPayload or None if invalid
    """
    try:
        payload = jwt.decode(token, ADMIN_SECRET_KEY, algorithms=[ADMIN_ALGORITHM])
        return TokenPayload(**payload)
    except jwt.ExpiredSignatureError:
        logger.warning("admin_token_expired")
        return None
    except jwt.InvalidTokenError as e:
        logger.warning("admin_token_invalid", error=str(e))
        return None


async def get_current_admin(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> Optional[AdminUser]:
    """
    Get current admin user from request.

    Args:
        credentials: HTTP Bearer credentials

    Returns:
        AdminUser or None
    """
    if credentials is None:
        return None

    payload = decode_admin_token(credentials.credentials)
    if payload is None:
        return None

    # Build admin user from token
    return AdminUser(
        id=payload.sub,
        username=payload.username,
        role=AdminRole(payload.role),
    )


async def verify_admin(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> AdminUser:
    """
    Verify admin user is authenticated.

    Raises HTTPException if not authenticated.
    """
    admin = await get_current_admin(credentials)
    if admin is None:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return admin


def require_role(*allowed_roles: AdminRole):
    """
    Decorator to require specific admin roles.

    Usage:
        @router.get("/admin/users")
        @require_role(AdminRole.SUPER_ADMIN, AdminRole.MODERATOR)
        async def list_users(admin: AdminUser = Depends(verify_admin)):
            ...
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Find admin user in kwargs
            admin = kwargs.get("admin")
            if admin is None:
                raise HTTPException(status_code=401, detail="Not authenticated")

            if admin.role not in allowed_roles:
                raise HTTPException(
                    status_code=403,
                    detail=f"Role '{admin.role.value}' not allowed"
                )

            return await func(*args, **kwargs)
        return wrapper
    return decorator


def require_permission(permission: str):
    """
    Decorator to require specific permission.

    Usage:
        @router.delete("/admin/kb/{kb_id}")
        @require_permission("kb:delete")
        async def delete_kb(kb_id: str, admin: AdminUser = Depends(verify_admin)):
            ...
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            admin = kwargs.get("admin")
            if admin is None:
                raise HTTPException(status_code=401, detail="Not authenticated")

            if not admin.has_permission(permission):
                raise HTTPException(
                    status_code=403,
                    detail=f"Permission '{permission}' required"
                )

            return await func(*args, **kwargs)
        return wrapper
    return decorator


# Simple in-memory admin store (replace with database in production)
_admin_users = {
    "admin": AdminUser(
        id="admin-001",
        username="admin",
        email="admin@aibuddy.local",
        role=AdminRole.SUPER_ADMIN,
    ),
}


async def authenticate_admin(username: str, password: str) -> Optional[AdminUser]:
    """
    Authenticate admin user.

    Args:
        username: Admin username
        password: Admin password

    Returns:
        AdminUser if authenticated, None otherwise
    """
    # In production, verify password hash from database
    admin_password = get_auth_config().password

    if username in _admin_users and password == admin_password:
        admin = _admin_users[username]
        admin.last_login = datetime.utcnow()
        logger.info("admin_authenticated", username=username, role=admin.role.value)
        return admin

    logger.warning("admin_auth_failed", username=username)
    return None


async def get_admin_by_id(admin_id: str) -> Optional[AdminUser]:
    """Get admin user by ID"""
    for admin in _admin_users.values():
        if admin.id == admin_id:
            return admin
    return None


async def list_admin_users() -> List[AdminUser]:
    """List all admin users"""
    return list(_admin_users.values())
