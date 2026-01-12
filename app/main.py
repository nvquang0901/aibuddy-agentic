"""
AI Buddy Agentic - Main Application
FastAPI application with SSE and WebSocket support
"""
import logging
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog


class HealthCheckFilter(logging.Filter):
    """Filter out health check endpoint logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True


# Filter out health check logs from uvicorn access logs
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from .api import chat_stream_router, multimodal_router, progress_router, analytics_router, book_router, lms_router, speak_router, sessions_router
from .websocket import websocket_router, ConnectionManager, get_connection_manager
from .middleware import RateLimitMiddleware
from .config import RedisConfig, get_redis_config, get_performance_config
from .job import RedisJobQueue, get_job_queue, JobWorker, create_worker
from .admin import admin_router
from .services.vision_service import VisionService
from .services.ocr_service import OCRService
from .services.stt_upload_service import STTUploadService
from .http import HTTPClientManager
from .redis import RedisPoolManager

logger = structlog.get_logger(__name__)


class AppConfig(BaseSettings):
    """Application feature configuration."""

    rate_limit_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("RATE_LIMIT_ENABLED", "rate_limit_enabled"),
    )
    job_worker_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("JOB_WORKER_ENABLED", "job_worker_enabled"),
    )
    cors_allowed_origins: str = Field(
        default="http://localhost:3000,http://localhost:8080",
        validation_alias=AliasChoices("CORS_ALLOWED_ORIGINS", "cors_allowed_origins"),
    )

    # Service timeouts (seconds)
    http_timeout_default: float = Field(
        default=60.0,
        validation_alias=AliasChoices("HTTP_TIMEOUT_DEFAULT", "http_timeout_default"),
    )
    http_timeout_audio: float = Field(
        default=120.0,
        validation_alias=AliasChoices("HTTP_TIMEOUT_AUDIO", "http_timeout_audio"),
    )
    http_timeout_kb: float = Field(
        default=30.0,
        validation_alias=AliasChoices("HTTP_TIMEOUT_KB", "http_timeout_kb"),
    )
    websocket_receive_timeout: float = Field(
        default=60.0,
        validation_alias=AliasChoices("WEBSOCKET_RECEIVE_TIMEOUT", "websocket_receive_timeout"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_cors_origins(self) -> list[str]:
        """Parse CORS origins from comma-separated string."""
        origins = [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]
        return origins if origins else ["*"]


# Singleton
_app_config: Optional[AppConfig] = None


def get_app_config() -> AppConfig:
    """Get singleton AppConfig instance."""
    global _app_config
    if _app_config is None:
        _app_config = AppConfig()
    return _app_config


def reset_app_config() -> None:
    """Reset app config singleton for test isolation."""
    global _app_config
    _app_config = None


# Feature flags - for backwards compatibility
RATE_LIMIT_ENABLED = get_app_config().rate_limit_enabled
JOB_WORKER_ENABLED = get_app_config().job_worker_enabled

# Global service instances for lifecycle management
_vision_service: Optional[VisionService] = None
_ocr_service: Optional[OCRService] = None
_stt_service: Optional[STTUploadService] = None


def get_vision_service() -> VisionService:
    """Get or create VisionService instance."""
    global _vision_service
    if _vision_service is None:
        _vision_service = VisionService()
    return _vision_service


def get_ocr_service() -> OCRService:
    """Get or create OCRService instance."""
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OCRService()
    return _ocr_service


def get_stt_service() -> STTUploadService:
    """Get or create STTUploadService instance."""
    global _stt_service
    if _stt_service is None:
        _stt_service = STTUploadService()
    return _stt_service


async def reset_services() -> None:
    """Reset all global service instances for test isolation."""
    global _vision_service, _ocr_service, _stt_service

    if _vision_service:
        await _vision_service.close()
        _vision_service = None

    if _ocr_service:
        await _ocr_service.close()
        _ocr_service = None

    if _stt_service:
        await _stt_service.close()
        _stt_service = None


async def _register_reset_functions():
    """Register all reset functions with GlobalStateRegistry."""
    try:
        from core.di import GlobalStateRegistry

        # App module resets
        GlobalStateRegistry.register("app_config", reset_app_config)
        GlobalStateRegistry.register("app_services", reset_services)

        from app.config import reset_endpoints_config, reset_redis_config, reset_performance_config
        GlobalStateRegistry.register("endpoints_config", reset_endpoints_config)
        GlobalStateRegistry.register("redis_config", reset_redis_config)
        GlobalStateRegistry.register("performance_config", reset_performance_config)

        GlobalStateRegistry.register("http_client", HTTPClientManager.reset)
        GlobalStateRegistry.register("redis_pool", RedisPoolManager.reset)

        from app.websocket.manager import reset_connection_manager
        GlobalStateRegistry.register("connection_manager", reset_connection_manager)

        from app.services.session_service import reset_session_service
        from app.services.vision_service import reset_vision_service
        from app.services.progress_service import reset_progress_service
        GlobalStateRegistry.register("session_service", reset_session_service)
        GlobalStateRegistry.register("vision_service", reset_vision_service)
        GlobalStateRegistry.register("progress_service", reset_progress_service)

        from app.analytics.service import reset_analytics_service
        from app.admin.kb_manager import reset_kb_manager
        GlobalStateRegistry.register("analytics_service", reset_analytics_service)
        GlobalStateRegistry.register("kb_manager", reset_kb_manager)

        logger.info("reset_functions_registered", count=GlobalStateRegistry.count())
    except ImportError as e:
        logger.debug("di_module_not_available", error=str(e))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager with DI integration."""
    import asyncio

    # Apply filter to uvicorn.access logger (must be done after uvicorn starts)
    logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

    # Startup
    logger.info("application_starting")

    # Register reset functions for test isolation
    await _register_reset_functions()

    # Initialize connection manager cleanup task
    manager = await get_connection_manager()
    await manager.start_cleanup_task()

    # Initialize Redis connection for rate limiting
    job_queue = None
    worker_task = None

    try:
        if RATE_LIMIT_ENABLED:
            job_queue = await get_job_queue()
            logger.info("redis_job_queue_initialized")
    except Exception as e:
        logger.warning("redis_init_failed", error=str(e))

    # Start job worker if enabled
    if JOB_WORKER_ENABLED and job_queue:
        worker = create_worker()
        worker_task = asyncio.create_task(worker.run())
        logger.info("job_worker_started")

    # Warm up MongoDB connection (avoid cold start latency on first request)
    try:
        from database.connection import get_database
        import time
        start = time.time()
        db = await get_database()
        # Verify connection is working
        await db.command("ping")
        elapsed_ms = (time.time() - start) * 1000
        logger.info("mongodb_connection_warmed", latency_ms=round(elapsed_ms, 2))
    except ImportError:
        logger.debug("mongodb_module_not_available")
    except Exception as e:
        logger.warning("mongodb_warmup_failed", error=str(e))

    yield

    # Shutdown
    logger.info("application_shutting_down")

    # Stop job worker
    if worker_task:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
        logger.info("job_worker_stopped")

    # Disconnect Redis
    if job_queue:
        await job_queue.disconnect()

    # Use DI container reset if available, otherwise manual cleanup
    try:
        from core.di import container
        results = await container.reset()
        logger.info("di_container_reset", results=len(results))
    except ImportError:
        # Fallback to manual cleanup
        global _vision_service, _ocr_service, _stt_service
        if _vision_service:
            await _vision_service.close()
            _vision_service = None
            logger.info("vision_service_closed")
        if _ocr_service:
            await _ocr_service.close()
            _ocr_service = None
            logger.info("ocr_service_closed")
        if _stt_service:
            await _stt_service.close()
            _stt_service = None
            logger.info("stt_service_closed")

        await HTTPClientManager.close()
        logger.info("http_client_manager_closed")

    # Close Redis pool (Task 1.3.5)
    await RedisPoolManager.close()
    logger.info("redis_pool_manager_closed")

    # Close MongoDB connection
    try:
        from database.connection import close_database
        await close_database()
        logger.info("mongodb_connection_closed")
    except ImportError:
        pass
    except Exception as e:
        logger.warning("mongodb_close_failed", error=str(e))

    await manager.stop_cleanup_task()
    logger.info("application_shutdown_complete")


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application.

    Returns:
        Configured FastAPI app instance
    """
    app = FastAPI(
        title="AI Buddy Agentic",
        description="AI tutoring assistant with streaming support",
        version="1.0.0",
        lifespan=lifespan
    )

    # CORS middleware - use configured origins from environment
    cors_origins = get_app_config().get_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info("cors_configured", origins=cors_origins)

    # Rate limiting middleware (added after CORS to ensure headers are set)
    if RATE_LIMIT_ENABLED:
        try:
            config = get_redis_config()
            app.add_middleware(RateLimitMiddleware, config=config)
            logger.info("rate_limit_middleware_added")
        except Exception as e:
            logger.warning("rate_limit_middleware_failed", error=str(e))

    # Include routers
    app.include_router(chat_stream_router)
    app.include_router(websocket_router)
    app.include_router(multimodal_router)
    app.include_router(progress_router)
    app.include_router(analytics_router)
    app.include_router(admin_router)
    app.include_router(book_router)
    app.include_router(lms_router)
    app.include_router(speak_router)
    app.include_router(sessions_router)

    # Health check
    @app.get("/health")
    async def health():
        """Health check endpoint"""
        manager = await get_connection_manager()
        http_stats = HTTPClientManager.get_pool_stats()

        # Only check Redis if rate limiting is enabled
        if RATE_LIMIT_ENABLED:
            redis_healthy = await RedisPoolManager.health_check()
            redis_stats = RedisPoolManager.get_pool_stats()
        else:
            redis_healthy = True  # Skip Redis check
            redis_stats = {"initialized": False, "note": "rate_limit_disabled"}

        return {
            "status": "healthy" if redis_healthy else "degraded",
            "service": "ai-buddy-agentic",
            "websocket_connections": manager.active_connections,
            "http_pool": http_stats,
            "redis_pool": redis_stats,
        }

    # Prometheus metrics endpoint (Task 1.4.2)
    @app.get("/metrics")
    async def metrics():
        """Prometheus metrics endpoint"""
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST
        )

    @app.get("/")
    async def root():
        """Root endpoint"""
        return {
            "service": "AI Buddy Agentic",
            "version": "1.0.0",
            "endpoints": {
                "sse_stream": "POST /api/chat/stream",
                "websocket": "WS /ws/chat",
                "health": "GET /health"
            }
        }

    return app


# Application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
