"""
Admin Package
Administration interface for AI Buddy
"""
from .auth import AdminRole, AdminUser, verify_admin, require_role
from .routes import admin_router
from .kb_manager import KBManager, get_kb_manager

__all__ = [
    "AdminRole",
    "AdminUser",
    "verify_admin",
    "require_role",
    "admin_router",
    "KBManager",
    "get_kb_manager",
]
