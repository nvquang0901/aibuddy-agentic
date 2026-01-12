"""
Streaming Utilities for Agent Commons.

Provides streaming support with metrics tracking for agent responses.
Migrated from agent-base/streaming.py.
"""

import time
from dataclasses import dataclass, field
from typing import Optional, AsyncIterator, Callable, Any

from agent_commons.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class StreamMetrics:
    """
    Metrics for streaming session.

    Tracks:
    - Time to First Token (TTFT)
    - Total tokens
    - Tokens per second throughput
    - Number of chunks sent

    Usage:
        metrics = StreamMetrics()
        async for chunk in stream:
            metrics.record_chunk(chunk)
        print(f"TTFT: {metrics.ttft_ms}ms, Throughput: {metrics.tokens_per_second} tok/s")
    """

    start_time: float = field(default_factory=time.time)
    first_token_time: Optional[float] = None
    total_tokens: int = 0
    chunks_sent: int = 0

    @property
    def ttft_ms(self) -> Optional[float]:
        """Time to first token in milliseconds."""
        if self.first_token_time:
            return (self.first_token_time - self.start_time) * 1000
        return None

    @property
    def elapsed_ms(self) -> float:
        """Total elapsed time in milliseconds."""
        return (time.time() - self.start_time) * 1000

    @property
    def elapsed_seconds(self) -> float:
        """Total elapsed time in seconds."""
        return time.time() - self.start_time

    @property
    def tokens_per_second(self) -> float:
        """Streaming throughput in tokens per second."""
        elapsed = self.elapsed_seconds
        if elapsed > 0:
            return self.total_tokens / elapsed
        return 0.0

    def record_chunk(self, chunk: str) -> None:
        """
        Record a streamed chunk.

        Args:
            chunk: The chunk text
        """
        if self.first_token_time is None:
            self.first_token_time = time.time()

        self.chunks_sent += 1
        # Simple word-based token estimation
        self.total_tokens += len(chunk.split())

    def record_first_token(self) -> None:
        """Record the first token time (if not already recorded)."""
        if self.first_token_time is None:
            self.first_token_time = time.time()

    def to_dict(self) -> dict:
        """Convert metrics to dictionary."""
        return {
            "ttft_ms": self.ttft_ms,
            "elapsed_ms": self.elapsed_ms,
            "total_tokens": self.total_tokens,
            "chunks_sent": self.chunks_sent,
            "tokens_per_second": round(self.tokens_per_second, 2),
        }

    def log_summary(self, context: str = "stream") -> None:
        """Log a summary of the metrics."""
        logger.info(
            f"{context}_metrics",
            ttft_ms=round(self.ttft_ms, 2) if self.ttft_ms else None,
            elapsed_ms=round(self.elapsed_ms, 2),
            total_tokens=self.total_tokens,
            tokens_per_second=round(self.tokens_per_second, 2),
        )


class TokenBuffer:
    """
    Buffer for handling partial tokens and word boundaries.

    This helps ensure cleaner streaming by not breaking words
    in the middle when streaming to clients.

    Usage:
        buffer = TokenBuffer(word_boundary=True)
        for chunk in stream:
            complete = buffer.add(chunk)
            if complete:
                yield complete
        # Flush remaining
        if buffer.remaining:
            yield buffer.remaining
    """

    def __init__(self, word_boundary: bool = False):
        """
        Initialize token buffer.

        Args:
            word_boundary: If True, buffer until word boundaries (space/newline)
        """
        self._buffer = ""
        self._word_boundary = word_boundary

    @property
    def remaining(self) -> str:
        """Get remaining buffered content."""
        return self._buffer

    def add(self, chunk: str) -> str:
        """
        Add chunk to buffer and return complete content.

        Args:
            chunk: New chunk to add

        Returns:
            Complete content to yield (empty if still buffering)
        """
        self._buffer += chunk

        if not self._word_boundary:
            result = self._buffer
            self._buffer = ""
            return result

        # Find last word boundary
        last_space = self._buffer.rfind(" ")
        last_newline = self._buffer.rfind("\n")
        last_boundary = max(last_space, last_newline)

        if last_boundary > 0:
            result = self._buffer[:last_boundary + 1]
            self._buffer = self._buffer[last_boundary + 1:]
            return result

        return ""

    def flush(self) -> str:
        """Flush all remaining content."""
        result = self._buffer
        self._buffer = ""
        return result

    def clear(self) -> None:
        """Clear the buffer without returning content."""
        self._buffer = ""


async def stream_with_metrics(
    stream: AsyncIterator[str],
    on_first_token: Optional[Callable[[], None]] = None,
    on_complete: Optional[Callable[[StreamMetrics], None]] = None,
) -> AsyncIterator[str]:
    """
    Wrap an async stream with metrics tracking.

    Args:
        stream: The source async iterator
        on_first_token: Optional callback when first token is received
        on_complete: Optional callback with metrics when stream completes

    Yields:
        Chunks from the source stream

    Example:
        async for chunk in stream_with_metrics(llm_stream, on_complete=log_metrics):
            yield chunk
    """
    metrics = StreamMetrics()

    try:
        async for chunk in stream:
            if metrics.first_token_time is None:
                metrics.record_first_token()
                if on_first_token:
                    on_first_token()

            metrics.record_chunk(chunk)
            yield chunk

    finally:
        if on_complete:
            on_complete(metrics)


async def buffered_stream(
    stream: AsyncIterator[str],
    word_boundary: bool = True,
) -> AsyncIterator[str]:
    """
    Wrap a stream with word boundary buffering.

    Args:
        stream: The source async iterator
        word_boundary: Whether to buffer on word boundaries

    Yields:
        Buffered chunks
    """
    buffer = TokenBuffer(word_boundary=word_boundary)

    async for chunk in stream:
        complete = buffer.add(chunk)
        if complete:
            yield complete

    # Flush remaining content
    remaining = buffer.flush()
    if remaining:
        yield remaining


class StreamingResponse:
    """
    Helper class for building streaming responses with metrics.

    Usage:
        response = StreamingResponse()
        async for chunk in llm_stream:
            response.add_chunk(chunk)
            yield chunk
        print(f"Stats: {response.metrics.to_dict()}")
    """

    def __init__(self):
        """Initialize streaming response."""
        self.metrics = StreamMetrics()
        self.chunks: list[str] = []
        self._complete = False

    def add_chunk(self, chunk: str) -> None:
        """Add a chunk to the response."""
        self.metrics.record_chunk(chunk)
        self.chunks.append(chunk)

    def complete(self) -> None:
        """Mark the response as complete."""
        self._complete = True
        self.metrics.log_summary("streaming_response")

    @property
    def is_complete(self) -> bool:
        """Check if response is complete."""
        return self._complete

    @property
    def full_response(self) -> str:
        """Get the full concatenated response."""
        return "".join(self.chunks)

    def to_dict(self) -> dict:
        """Convert to dictionary with response and metrics."""
        return {
            "response": self.full_response,
            "metrics": self.metrics.to_dict(),
            "complete": self._complete,
        }
