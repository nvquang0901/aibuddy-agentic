"""Routing protocol/interface."""

from typing import Any, Dict, Optional, Protocol, Tuple


class IRouter(Protocol):
    """Interface for message routing."""

    async def route(
        self,
        message: str,
        context: Optional[Dict] = None,
        has_images: bool = False,
    ) -> Tuple[str, float, Optional[Dict[str, Any]]]:
        """Route message to best agent.

        Args:
            message: User message
            context: Additional context
            has_images: Whether message includes images

        Returns:
            Tuple of (agent_name, confidence, extracted_params)
        """
        ...
