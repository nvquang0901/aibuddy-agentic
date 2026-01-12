"""
Application lifespan management for FastAPI applications.

This module provides a unified lifespan context manager that handles
the initialization and cleanup of all application resources.

Usage:
    from core.lifecycle import app_lifespan

    app = FastAPI(lifespan=app_lifespan)
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Callable, List, Optional

from fastapi import FastAPI

from core.di.container import container
from core.di.registry import GlobalStateRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def app_lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Default application lifespan context manager.

    This lifespan:
    1. Initializes all registered factories in the DI container
    2. Yields control to the application
    3. Resets all global state on shutdown

    Usage:
        app = FastAPI(lifespan=app_lifespan)

    Args:
        app: FastAPI application instance
    """
    logger.info("Application starting...")

    try:
        # Startup: Nothing to do by default
        # Services are lazily initialized when first accessed
        logger.info("Application started")

        yield

    finally:
        # Shutdown: Clean up all resources
        logger.info("Application shutting down...")

        # Reset DI container (closes all instances)
        try:
            await container.reset()
        except Exception as e:
            logger.error(f"Error resetting DI container: {e}")

        # Reset all global state
        try:
            await GlobalStateRegistry.reset_all()
        except Exception as e:
            logger.error(f"Error resetting global state: {e}")

        logger.info("Application shutdown complete")


def create_app_lifespan(
    on_startup: Optional[List[Callable]] = None,
    on_shutdown: Optional[List[Callable]] = None,
) -> Callable[[FastAPI], AsyncGenerator[None, None]]:
    """
    Create a customized lifespan context manager.

    This factory allows adding custom startup and shutdown handlers
    while still maintaining the default DI container and GlobalStateRegistry
    cleanup.

    Args:
        on_startup: List of async functions to call on startup
        on_shutdown: List of async functions to call on shutdown

    Returns:
        Lifespan context manager function

    Example:
        async def init_cache():
            await cache.warmup()

        async def close_cache():
            await cache.flush()

        lifespan = create_app_lifespan(
            on_startup=[init_cache],
            on_shutdown=[close_cache]
        )
        app = FastAPI(lifespan=lifespan)
    """
    on_startup = on_startup or []
    on_shutdown = on_shutdown or []

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        logger.info("Application starting...")

        # Run custom startup handlers
        for handler in on_startup:
            try:
                result = handler()
                if hasattr(result, "__await__"):
                    await result
            except Exception as e:
                logger.error(f"Startup handler failed: {e}")
                raise

        logger.info("Application started")

        try:
            yield
        finally:
            logger.info("Application shutting down...")

            # Run custom shutdown handlers (in reverse order)
            for handler in reversed(on_shutdown):
                try:
                    result = handler()
                    if hasattr(result, "__await__"):
                        await result
                except Exception as e:
                    logger.error(f"Shutdown handler failed: {e}")

            # Reset DI container
            try:
                await container.reset()
            except Exception as e:
                logger.error(f"Error resetting DI container: {e}")

            # Reset all global state
            try:
                await GlobalStateRegistry.reset_all()
            except Exception as e:
                logger.error(f"Error resetting global state: {e}")

            logger.info("Application shutdown complete")

    return lifespan
