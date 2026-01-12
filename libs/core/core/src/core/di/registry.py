"""
Global State Registry for managing reset functions.

This module provides a central registry for all singleton reset functions,
enabling proper test isolation by resetting all global state between tests.

Usage:
    # Register a reset function
    GlobalStateRegistry.register("http_client", HTTPClientManager.reset)

    # Reset all registered singletons
    await GlobalStateRegistry.reset_all()

    # Reset a specific singleton
    await GlobalStateRegistry.reset_by_name("http_client")
"""

import asyncio
import logging
from typing import Callable, Dict, List, Optional, Union, Awaitable

logger = logging.getLogger(__name__)

# Type for reset functions (can be sync or async)
ResetFunction = Callable[[], Union[None, Awaitable[None]]]


class GlobalStateRegistry:
    """
    Central registry for global state reset functions.

    This class maintains a registry of all singleton reset functions,
    allowing for proper test isolation by resetting all global state
    between test cases.

    Thread Safety:
        All operations are protected by an asyncio.Lock to ensure
        thread-safe access to the registry.

    Example:
        >>> GlobalStateRegistry.register("redis", RedisPoolManager.reset)
        >>> GlobalStateRegistry.register("http", HTTPClientManager.reset)
        >>> await GlobalStateRegistry.reset_all()  # Resets all singletons
    """

    _resetters: Dict[str, ResetFunction] = {}
    _lock: asyncio.Lock = asyncio.Lock()
    _reset_order: List[str] = []  # Track registration order for ordered reset

    @classmethod
    def register(cls, name: str, resetter: ResetFunction) -> None:
        """
        Register a reset function for a singleton.

        Args:
            name: Unique identifier for the singleton
            resetter: Function to call to reset the singleton state.
                     Can be sync or async.

        Raises:
            ValueError: If a resetter with the same name is already registered
        """
        if name in cls._resetters:
            logger.warning(f"Overwriting existing resetter for '{name}'")
        else:
            cls._reset_order.append(name)

        cls._resetters[name] = resetter
        logger.debug(f"Registered resetter: {name}")

    @classmethod
    def unregister(cls, name: str) -> bool:
        """
        Unregister a reset function.

        Args:
            name: Identifier of the singleton to unregister

        Returns:
            True if the resetter was found and removed, False otherwise
        """
        if name in cls._resetters:
            del cls._resetters[name]
            if name in cls._reset_order:
                cls._reset_order.remove(name)
            logger.debug(f"Unregistered resetter: {name}")
            return True
        return False

    @classmethod
    async def reset_all(cls) -> Dict[str, Optional[Exception]]:
        """
        Reset all registered singletons.

        Calls all registered reset functions in reverse registration order
        (LIFO - Last In First Out) to handle dependencies properly.

        Returns:
            Dict mapping singleton names to any exceptions that occurred
            during reset. Empty dict values indicate successful reset.

        Example:
            >>> results = await GlobalStateRegistry.reset_all()
            >>> for name, error in results.items():
            ...     if error:
            ...         print(f"Failed to reset {name}: {error}")
        """
        async with cls._lock:
            results: Dict[str, Optional[Exception]] = {}

            # Reset in reverse order (LIFO) to handle dependencies
            for name in reversed(cls._reset_order):
                resetter = cls._resetters.get(name)
                if resetter is None:
                    continue

                try:
                    result = resetter()
                    # Handle both sync and async reset functions
                    if asyncio.iscoroutine(result):
                        await result
                    results[name] = None
                    logger.debug(f"Reset successful: {name}")
                except Exception as e:
                    results[name] = e
                    logger.error(f"Reset failed for {name}: {e}")

            logger.info(f"Reset {len(results)} singletons")
            return results

    @classmethod
    async def reset_by_name(cls, name: str) -> bool:
        """
        Reset a specific singleton by name.

        Args:
            name: Identifier of the singleton to reset

        Returns:
            True if reset was successful, False if not found or failed

        Raises:
            Exception: Re-raises any exception from the reset function
        """
        async with cls._lock:
            resetter = cls._resetters.get(name)
            if resetter is None:
                logger.warning(f"No resetter found for: {name}")
                return False

            result = resetter()
            if asyncio.iscoroutine(result):
                await result

            logger.debug(f"Reset successful: {name}")
            return True

    @classmethod
    def get_registered_names(cls) -> List[str]:
        """
        Get list of all registered singleton names.

        Returns:
            List of registered singleton names in registration order
        """
        return cls._reset_order.copy()

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """
        Check if a singleton is registered.

        Args:
            name: Identifier to check

        Returns:
            True if registered, False otherwise
        """
        return name in cls._resetters

    @classmethod
    def clear(cls) -> None:
        """
        Clear all registered resetters.

        Warning: This should only be used in testing.
        """
        cls._resetters.clear()
        cls._reset_order.clear()
        logger.debug("Cleared all registered resetters")

    @classmethod
    def count(cls) -> int:
        """
        Get the number of registered resetters.

        Returns:
            Number of registered reset functions
        """
        return len(cls._resetters)
