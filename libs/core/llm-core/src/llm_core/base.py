"""Base LLM provider interface."""

from abc import ABC, abstractmethod
from typing import AsyncGenerator, Any
from llm_core.models import Message, LLMResponse


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        pass

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        **kwargs
    ) -> LLMResponse:
        """Generate completion from messages.

        Args:
            messages: List of chat messages
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse with generated content
        """
        pass

    @abstractmethod
    async def generate_stream(
        self,
        messages: list[Message],
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Stream completion tokens.

        Args:
            messages: List of chat messages
            **kwargs: Additional provider-specific parameters

        Yields:
            Content chunks as they're generated
        """
        pass

    def _convert_messages(self, messages: list[Message]) -> list[dict]:
        """Convert messages to provider format."""
        return [msg.to_langchain() for msg in messages]
