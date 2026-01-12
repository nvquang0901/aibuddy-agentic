"""Anthropic Claude LLM Provider."""

import time
from typing import AsyncGenerator
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from llm_core.base import LLMProvider
from llm_core.models import Message, LLMResponse, TokenUsage, LLMError
from llm_core.config import AnthropicConfig
from llm_core.usage import PRICING


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider implementation."""

    def __init__(self, config: AnthropicConfig):
        self.config = config
        self._llm = ChatAnthropic(
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=config.api_key,
        )

    @property
    def name(self) -> str:
        return "anthropic"

    async def generate(
        self,
        messages: list[Message],
        **kwargs
    ) -> LLMResponse:
        """Generate completion using Claude."""
        start_time = time.time()

        try:
            lc_messages = self._to_langchain_messages(messages)
            response = await self._llm.ainvoke(lc_messages, **kwargs)

            latency_ms = (time.time() - start_time) * 1000

            # Extract usage
            usage_data = getattr(response, 'usage_metadata', {}) or {}
            prompt_tokens = usage_data.get('input_tokens', 0)
            completion_tokens = usage_data.get('output_tokens', 0)

            usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated_cost_usd=self._calculate_cost(prompt_tokens, completion_tokens),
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

    def _calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost based on token usage."""
        # Map model names to pricing keys
        model_key = self.config.model
        if "opus" in model_key:
            pricing_key = "claude-3-opus"
        elif "sonnet" in model_key:
            pricing_key = "claude-3-sonnet"
        elif "haiku" in model_key:
            pricing_key = "claude-3-haiku"
        else:
            pricing_key = "claude-3-sonnet"

        pricing = PRICING.get(pricing_key, {})
        input_cost = (prompt_tokens / 1_000_000) * pricing.get("input", 0)
        output_cost = (completion_tokens / 1_000_000) * pricing.get("output", 0)
        return input_cost + output_cost

    def _is_retryable_error(self, error: Exception) -> bool:
        """Check if error is retryable."""
        error_str = str(error).lower()
        retryable_patterns = ["rate limit", "timeout", "overloaded", "503", "529"]
        return any(p in error_str for p in retryable_patterns)
