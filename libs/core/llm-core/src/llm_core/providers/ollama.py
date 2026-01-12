"""Ollama Local LLM Provider."""

import time
from typing import AsyncGenerator
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from llm_core.base import LLMProvider
from llm_core.models import Message, LLMResponse, TokenUsage, LLMError
from llm_core.config import OllamaConfig


class OllamaProvider(LLMProvider):
    """Ollama local model provider implementation."""

    def __init__(self, config: OllamaConfig):
        self.config = config
        self._llm = ChatOllama(
            model=config.model,
            temperature=config.temperature,
            base_url=config.base_url,
        )

    @property
    def name(self) -> str:
        return "ollama"

    async def generate(
        self,
        messages: list[Message],
        **kwargs
    ) -> LLMResponse:
        """Generate completion using Ollama."""
        start_time = time.time()

        try:
            lc_messages = self._to_langchain_messages(messages)
            response = await self._llm.ainvoke(lc_messages, **kwargs)

            latency_ms = (time.time() - start_time) * 1000

            # Ollama doesn't always provide token counts
            # Estimate based on content length
            prompt_text = " ".join(m.content for m in messages)
            prompt_tokens = len(prompt_text.split()) * 1.3  # rough estimate
            completion_tokens = len(response.content.split()) * 1.3

            usage = TokenUsage(
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                total_tokens=int(prompt_tokens + completion_tokens),
                estimated_cost_usd=0.0,  # Local models are free
            )

            return LLMResponse(
                content=response.content,
                finish_reason="stop",
                usage=usage,
                model=self.config.model,
                provider=self.name,
                latency_ms=latency_ms,
            )

        except Exception as e:
            raise LLMError(
                message=str(e),
                provider=self.name,
                retryable=self._is_retryable_error(e),
            )

    async def generate_stream(
        self,
        messages: list[Message],
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Stream completion tokens."""
        try:
            lc_messages = self._to_langchain_messages(messages)
            async for chunk in self._llm.astream(lc_messages, **kwargs):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            raise LLMError(
                message=str(e),
                provider=self.name,
                retryable=self._is_retryable_error(e),
            )

    def _to_langchain_messages(self, messages: list[Message]) -> list:
        """Convert to LangChain message objects."""
        lc_messages = []
        for msg in messages:
            if msg.role == "system":
                lc_messages.append(SystemMessage(content=msg.content))
            elif msg.role == "user":
                lc_messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                lc_messages.append(AIMessage(content=msg.content))
            else:
                lc_messages.append(HumanMessage(content=msg.content))
        return lc_messages

    def _is_retryable_error(self, error: Exception) -> bool:
        """Check if error is retryable."""
        error_str = str(error).lower()
        retryable_patterns = ["connection", "timeout", "refused"]
        return any(p in error_str for p in retryable_patterns)
