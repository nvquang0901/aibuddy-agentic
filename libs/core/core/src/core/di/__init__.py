"""
Dependency Injection module for AI Buddy Agentic.

This module provides:
- GlobalStateRegistry: Central registry for reset functions
- DIContainer: Dependency injection container for managing singletons
- Provider factories: Factory functions for creating services

Usage:
    from core.di import container, GlobalStateRegistry

    # Register a singleton
    container.register_singleton(MyService, my_service_instance)

    # Resolve a dependency
    service = container.resolve(MyService)

    # Reset all global state (for testing)
    await GlobalStateRegistry.reset_all()
"""

from core.di.registry import GlobalStateRegistry
from core.di.container import DIContainer, container
from core.di.providers import (
    create_http_client,
    create_redis_client,
    create_database_connection,
)

__all__ = [
    "GlobalStateRegistry",
    "DIContainer",
    "container",
    "create_http_client",
    "create_redis_client",
    "create_database_connection",
]
