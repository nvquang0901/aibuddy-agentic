"""Content handler protocol/interface."""

from typing import Any, Dict, Optional, Protocol


class IContentHandler(Protocol):
    """Interface for content handling."""

    async def handle_theory(
        self, query: str, subject: str = "ttnt"
    ) -> Optional[Dict[str, Any]]:
        """Handle theory content request.

        Args:
            query: User query
            subject: Default subject code

        Returns:
            Content result dict or None
        """
        ...

    async def handle_practice(
        self, query: str, subject: str = "ttnt"
    ) -> Optional[Dict[str, Any]]:
        """Handle practice content request.

        Args:
            query: User query
            subject: Default subject code

        Returns:
            Content result dict or None
        """
        ...

    async def handle_scorm(
        self, query: str, subject: str = "ttnt"
    ) -> Optional[Dict[str, Any]]:
        """Handle SCORM content request.

        Args:
            query: User query
            subject: Default subject code

        Returns:
            Content result dict or None
        """
        ...

    async def handle_by_intent(
        self, intent: str, query: str, subject: str = "ttnt"
    ) -> Optional[Dict[str, Any]]:
        """Handle content by intent type.

        Args:
            intent: Content intent (theory, practice, scorm)
            query: User query
            subject: Default subject code

        Returns:
            Content result dict or None
        """
        ...
