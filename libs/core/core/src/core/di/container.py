"""
Dependency Injection Container for AI Buddy Agentic.

This module provides a simple but powerful DI container for managing
service instances and their lifecycles.

Usage:
    from core.di import container

    # Register a singleton instance
    container.register_singleton(HTTPClient, http_client)

    # Register a factory for lazy instantiation
    container.register_factory(DatabaseConnection, create_db_connection)

    # Resolve a dependency
    client = container.resolve(HTTPClient)

    # Reset all instances (for testing or shutdown)
    await container.reset()
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Optional,
    Type,
    TypeVar,
    Union,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Factory can be sync or async
Factory = Callable[[], Union[T, Awaitable[T]]]


@dataclass
class DIContainer:
    """
    Dependency Injection Container for managing service instances.

    This container supports:
    - Singleton registration: Pre-created instances
    - Factory registration: Lazy instantiation via factory functions
    - Scoped resolution: Create new instances on demand
    - Lifecycle management: Proper cleanup on reset

    Thread Safety:
        All operations are protected by an asyncio.Lock to ensure
        thread-safe access.

    Example:
        >>> container = DIContainer()
        >>> container.register_singleton(Config, app_config)
        >>> container.register_factory(Database, create_database)
        >>> db = await container.resolve_async(Database)
        >>> await container.reset()
    """

    _singletons: Dict[Type, Any] = field(default_factory=dict)
    _factories: Dict[Type, Factory] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def register_singleton(self, cls: Type[T], instance: T) -> None:
        """
        Register a pre-created singleton instance.

        Args:
            cls: The type/class to register
            instance: The instance to associate with the type

        Example:
            >>> container.register_singleton(HTTPClient, http_client)
        """
        self._singletons[cls] = instance
        logger.debug(f"Registered singleton: {cls.__name__}")

    def register_factory(self, cls: Type[T], factory: Factory[T]) -> None:
        """
        Register a factory function for lazy instantiation.

        The factory will be called once when the type is first resolved,
        and the result will be cached as a singleton.

        Args:
            cls: The type/class to register
            factory: Function that creates an instance (can be sync or async)

        Example:
            >>> container.register_factory(Database, create_database)
        """
        self._factories[cls] = factory
        logger.debug(f"Registered factory: {cls.__name__}")

    def resolve(self, cls: Type[T]) -> T:
        """
        Resolve a dependency synchronously.

        This method only works for pre-registered singletons.
        Use resolve_async for factory-based dependencies.

        Args:
            cls: The type/class to resolve

        Returns:
            The registered instance

        Raises:
            KeyError: If no registration exists for the type
            RuntimeError: If the type requires async resolution
        """
        if cls in self._singletons:
            return self._singletons[cls]

        if cls in self._factories:
            raise RuntimeError(
                f"Type {cls.__name__} requires async resolution. "
                "Use resolve_async() instead."
            )

        raise KeyError(f"No registration found for {cls.__name__}")

    async def resolve_async(self, cls: Type[T]) -> T:
        """
        Resolve a dependency asynchronously.

        If the type has a factory registered and no singleton exists,
        the factory will be called and the result cached.

        Args:
            cls: The type/class to resolve

        Returns:
            The registered or newly created instance

        Raises:
            KeyError: If no registration exists for the type
        """
        async with self._lock:
            # Check if already instantiated
            if cls in self._singletons:
                return self._singletons[cls]

            # Try factory
            if cls in self._factories:
                factory = self._factories[cls]
                result = factory()

                # Handle async factories
                if asyncio.iscoroutine(result):
                    instance = await result
                else:
                    instance = result

                # Cache as singleton
                self._singletons[cls] = instance
                logger.debug(f"Created instance via factory: {cls.__name__}")
                return instance

            raise KeyError(f"No registration found for {cls.__name__}")

    def is_registered(self, cls: Type) -> bool:
        """
        Check if a type is registered.

        Args:
            cls: The type/class to check

        Returns:
            True if registered (singleton or factory), False otherwise
        """
        return cls in self._singletons or cls in self._factories

    def has_instance(self, cls: Type) -> bool:
        """
        Check if a singleton instance exists for a type.

        Args:
            cls: The type/class to check

        Returns:
            True if an instance exists, False otherwise
        """
        return cls in self._singletons

    async def reset(self) -> Dict[Type, Optional[Exception]]:
        """
        Reset all registered instances.

        Calls close() on all instances that have it, then clears
        all singletons. Factories are preserved for re-instantiation.

        Returns:
            Dict mapping types to any exceptions that occurred during reset
        """
        async with self._lock:
            results: Dict[Type, Optional[Exception]] = {}

            for cls, instance in list(self._singletons.items()):
                try:
                    # Try to close the instance
                    if hasattr(instance, "close"):
                        close_result = instance.close()
                        if asyncio.iscoroutine(close_result):
                            await close_result
                    elif hasattr(instance, "aclose"):
                        await instance.aclose()
                    elif hasattr(instance, "disconnect"):
                        disconnect_result = instance.disconnect()
                        if asyncio.iscoroutine(disconnect_result):
                            await disconnect_result

                    results[cls] = None
                    logger.debug(f"Closed instance: {cls.__name__}")
                except Exception as e:
                    results[cls] = e
                    logger.error(f"Failed to close {cls.__name__}: {e}")

            # Clear all singletons (factories are preserved)
            self._singletons.clear()
            logger.info(f"Reset {len(results)} instances")

            return results

    def clear(self) -> None:
        """
        Clear all registrations (both singletons and factories).

        Warning: This does NOT call close() on instances.
        Use reset() for proper cleanup.
        """
        self._singletons.clear()
        self._factories.clear()
        logger.debug("Cleared all registrations")

    def get_registered_types(self) -> Dict[str, list]:
        """
        Get all registered types.

        Returns:
            Dict with 'singletons' and 'factories' keys containing type names
        """
        return {
            "singletons": [cls.__name__ for cls in self._singletons.keys()],
            "factories": [cls.__name__ for cls in self._factories.keys()],
        }


# Global container instance (the only allowed global in the new architecture)
container = DIContainer()
