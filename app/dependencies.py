"""
FastAPI Dependencies for Dependency Injection.

This module provides FastAPI-compatible dependency functions that integrate
with the DI container for proper service lifecycle management.

Usage in routes:
    from fastapi import Depends
    from app.dependencies import get_http_client, get_redis_client

    @router.get("/example")
    async def example(
        http_client: httpx.AsyncClient = Depends(get_http_client),
        redis: Redis = Depends(get_redis_client),
    ):
        # Use injected dependencies
        pass
"""

import logging
from typing import AsyncGenerator, Optional

import httpx

from app.http.client_manager import HTTPClientManager
from app.redis.pool_manager import RedisPoolManager

logger = logging.getLogger(__name__)


# =============================================================================
# HTTP Client Dependencies
# =============================================================================

async def get_http_client() -> httpx.AsyncClient:
    """
    FastAPI dependency for HTTP client.

    Returns the shared HTTP client from HTTPClientManager.
    The client is managed by the application lifespan.

    Returns:
        Configured httpx.AsyncClient
    """
    return await HTTPClientManager.get_client()


# =============================================================================
# Redis Dependencies
# =============================================================================

async def get_redis_client():
    """
    FastAPI dependency for Redis client.

    Returns the shared Redis client from RedisPoolManager.
    The client is managed by the application lifespan.

    Returns:
        Configured redis.asyncio.Redis client
    """
    return await RedisPoolManager.get_client()


async def get_redis_pool():
    """
    FastAPI dependency for Redis connection pool.

    Returns:
        Redis ConnectionPool
    """
    return await RedisPoolManager.get_pool()


# =============================================================================
# Service Dependencies
# =============================================================================

async def get_session_service():
    """
    FastAPI dependency for SessionService.

    Returns:
        SessionService instance
    """
    from app.services.session_service import get_session_service as _get_session_service
    return await _get_session_service()


async def get_vision_service():
    """
    FastAPI dependency for VisionService.

    Returns:
        VisionService instance
    """
    from app.services.vision_service import get_vision_service as _get_vision_service
    return _get_vision_service()


async def get_progress_service():
    """
    FastAPI dependency for ProgressService.

    Returns:
        ProgressService instance
    """
    from app.services.progress_service import get_progress_service as _get_progress_service
    return await _get_progress_service()


async def get_analytics_service():
    """
    FastAPI dependency for AnalyticsService.

    Returns:
        AnalyticsService instance
    """
    from app.analytics.service import get_analytics_service as _get_analytics_service
    return await _get_analytics_service()


# =============================================================================
# Config Dependencies
# =============================================================================

def get_app_config():
    """
    FastAPI dependency for AppConfig.

    Returns:
        AppConfig instance
    """
    from app.main import get_app_config as _get_app_config
    return _get_app_config()


def get_redis_config():
    """
    FastAPI dependency for RedisConfig.

    Returns:
        RedisConfig instance
    """
    from app.config import get_redis_config as _get_redis_config
    return _get_redis_config()


def get_endpoints_config():
    """
    FastAPI dependency for EndpointsConfig.

    Returns:
        EndpointsConfig instance
    """
    from app.config import get_endpoints_config as _get_endpoints_config
    return _get_endpoints_config()


# =============================================================================
# DI Container Dependencies (when core.di is available)
# =============================================================================

async def get_di_container():
    """
    FastAPI dependency for DI container.

    Returns the global DI container if available.

    Returns:
        DIContainer instance or None
    """
    try:
        from core.di import container
        return container
    except ImportError:
        return None


async def get_from_container(service_type: type):
    """
    Get a service from the DI container.

    Args:
        service_type: Type of service to resolve

    Returns:
        Service instance

    Raises:
        KeyError: If service is not registered
    """
    try:
        from core.di import container
        return await container.resolve_async(service_type)
    except ImportError:
        raise ImportError("core.di module not available")
