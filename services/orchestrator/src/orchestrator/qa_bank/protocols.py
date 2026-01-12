"""QA Bank search protocol/interface."""

from typing import Any, Dict, Optional, Protocol


class IQABankSearcher(Protocol):
    """Interface for QA Bank search."""

    async def search(
        self, query: str, top_k: int = 3
    ) -> Optional[Dict[str, Any]]:
        """Search QA Bank for similar questions.

        Args:
            query: User query
            top_k: Number of results to retrieve

        Returns:
            Dict with 'answer', 'score', 'metadata' if match found, None otherwise
        """
        ...

    @property
    def enabled(self) -> bool:
        """Check if QA Bank search is enabled."""
        ...
