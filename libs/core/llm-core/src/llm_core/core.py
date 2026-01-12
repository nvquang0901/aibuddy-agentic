"""LLM Core - Main implementation."""

import logging
from typing import List, AsyncIterator, Optional

from llm_core.config import LLMConfig
from llm_core.models import Message, ChatResponse

logger = logging.getLogger(__name__)


class LLMCore:
    """Unified LLM interface for OpenAI and Anthropic."""

    def __init__(self, config: LLMConfig):
        """Initialize LLM Core."""
        self.config = config
        self._client = None
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize the LLM client."""
        if self.config.provider == "openai":
            await self._init_openai()
        elif self.config.provider == "anthropic":
            await self._init_anthropic()
        else:
            raise ValueError(f"Unknown provider: {self.config.provider}")

        self._initialized = True
        logger.info(f"LLM Core initialized with {self.config.provider}/{self.config.model}")

    async def _init_openai(self) -> None:
        """Initialize OpenAI client."""
        from openai import AsyncOpenAI

        # Only pass base_url if it's not empty (use default OpenAI URL otherwise)
        kwargs = {"api_key": self.config.api_key}
        if self.config.openai_api_base:
            kwargs["base_url"] = self.config.openai_api_base

        self._client = AsyncOpenAI(**kwargs)

    async def _init_anthropic(self) -> None:
        """Initialize Anthropic client."""
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(
            api_key=self.config.api_key,
        )

    async def chat(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatResponse:
        """Send chat completion request."""
        if not self._initialized:
            raise RuntimeError("LLM Core not initialized. Call initialize() first.")

        temperature = temperature or self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens

        if self.config.provider == "openai":
            return await self._chat_openai(messages, temperature, max_tokens)
        else:
            return await self._chat_anthropic(messages, temperature, max_tokens)

    async def _chat_openai(
        self,
        messages: List[Message],
        temperature: float,
        max_tokens: int,
    ) -> ChatResponse:
        """Chat with OpenAI."""
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        choice = response.choices[0]
        return ChatResponse(
            content=choice.message.content or "",
            model=response.model,
            usage=response.usage.model_dump() if response.usage else None,
            finish_reason=choice.finish_reason,
        )

    async def _chat_anthropic(
        self,
        messages: List[Message],
        temperature: float,
        max_tokens: int,
    ) -> ChatResponse:
        """Chat with Anthropic."""
        # Extract system message if present
        system = None
        chat_messages = []

        for msg in messages:
            if msg.role == "system":
                system = msg.content
            else:
                chat_messages.append({"role": msg.role, "content": msg.content})

        response = await self._client.messages.create(
            model=self.config.model,
            system=system or "",
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = ""
        for block in response.content:
            if hasattr(block, "text"):
                content += block.text

        return ChatResponse(
            content=content,
            model=response.model,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            finish_reason=response.stop_reason,
        )

    async def stream_chat(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """Stream chat completion."""
        if not self._initialized:
            raise RuntimeError("LLM Core not initialized. Call initialize() first.")

        temperature = temperature or self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens

        if self.config.provider == "openai":
            async for chunk in self._stream_openai(messages, temperature, max_tokens):
                yield chunk
        else:
            async for chunk in self._stream_anthropic(messages, temperature, max_tokens):
                yield chunk

    async def _stream_openai(
        self,
        messages: List[Message],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream chat with OpenAI."""
        stream = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _stream_anthropic(
        self,
        messages: List[Message],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream chat with Anthropic."""
        system = None
        chat_messages = []

        for msg in messages:
            if msg.role == "system":
                system = msg.content
            else:
                chat_messages.append({"role": msg.role, "content": msg.content})

        async with self._client.messages.stream(
            model=self.config.model,
            system=system or "",
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as stream:
            async for text in stream.text_stream:
                yield text

    async def generate(
        self,
        messages: List[dict],
        tools: Optional[List[dict]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ):
        """Generate response with optional tool calling support.

        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: Optional list of tool definitions for function calling
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate (uses config default if None)

        Returns:
            ChatResponse object with optional tool_calls
        """
        if not self._initialized:
            raise RuntimeError("LLM Core not initialized. Call initialize() first.")

        # Use config max_tokens if not specified
        if max_tokens is None:
            max_tokens = self.config.recommended_max_tokens

        if self.config.provider == "openai":
            return await self._generate_openai(messages, tools, temperature, max_tokens)
        else:
            # Anthropic - fallback to chat without tools for now
            msg_objects = [Message(role=m["role"], content=m["content"]) for m in messages]
            return await self.chat(msg_objects, temperature, max_tokens)

    async def _generate_openai(
        self,
        messages: List[dict],
        tools: Optional[List[dict]] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> ChatResponse:
        """Generate with OpenAI including tool calling support."""
        import json
        from llm_core.models import ToolCall

        # Use config max_tokens if not specified
        if max_tokens is None:
            max_tokens = self.config.recommended_max_tokens

        # Build request kwargs
        kwargs = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Add tools if provided - convert to OpenAI format
        if tools:
            openai_tools = []
            for tool in tools:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.get("name"),
                        "description": tool.get("description", ""),
                        "parameters": tool.get("input_schema", {}),
                    }
                })
            kwargs["tools"] = openai_tools

        response = await self._client.chat.completions.create(**kwargs)

        choice = response.choices[0]

        # Extract tool calls if present
        tool_calls = None
        if choice.message.tool_calls:
            tool_calls = []
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except:
                    args = {}
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))

        return ChatResponse(
            content=choice.message.content or "",
            model=response.model,
            usage=response.usage.model_dump() if response.usage else None,
            finish_reason=choice.finish_reason,
            tool_calls=tool_calls,
        )

    async def close(self) -> None:
        """Close the LLM client."""
        self._client = None
        self._initialized = False
        logger.info("LLM Core closed")
