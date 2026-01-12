"""History truncation utilities for agent loops.

Provides a simple interface for truncating conversation history
before loading into agent memory, without requiring a full ContextAwareLoop.
"""

import logging
from typing import List, Optional, Tuple, Any

from agent_commons.core.context.config import ContextConfig
from agent_commons.core.context.counter import TokenCounter
from agent_commons.core.context.summarizer import ConversationSummarizer

logger = logging.getLogger(__name__)


class HistoryTruncator:
    """Truncate conversation history to fit within token limits.

    This class provides a simple way to truncate history before loading
    into agent memory, suitable for agents that use their own loop patterns
    (like LangGraph-based agents).

    Handles tool_calls/tool response pairs correctly to avoid OpenAI API errors.

    Example:
        truncator = HistoryTruncator(max_tokens=8000)

        # In agent loop.run():
        history = metadata.get("conversation_history", [])
        truncated_history, summary = await truncator.truncate(history)

        # Load only truncated history into memory
        for msg in truncated_history:
            await memory.add_message(msg["role"], msg["content"])
    """

    def __init__(
        self,
        config: Optional[ContextConfig] = None,
        max_tokens: Optional[int] = None,
        history_ratio: float = 0.7,
        llm_core: Optional[Any] = None,
    ):
        """Initialize history truncator.

        Args:
            config: Context configuration (overrides max_tokens if provided)
            max_tokens: Maximum tokens for history (used if config not provided)
            history_ratio: Ratio of max_tokens to use for history (default 0.7)
            llm_core: LLM core instance for summarization (optional)
        """
        self.config = config or ContextConfig()
        if max_tokens:
            self.max_history_tokens = int(max_tokens * history_ratio)
        else:
            self.max_history_tokens = int(self.config.max_context_tokens * history_ratio)

        self._counter = TokenCounter(self.config.model_name)
        self._summarizer = ConversationSummarizer(llm_core=llm_core)
        self._last_summary: Optional[str] = None
        self._truncation_count: int = 0

    def _ensure_tool_pairs(self, messages: List[dict]) -> List[dict]:
        """Ensure tool responses have their corresponding tool_calls.

        OpenAI requires that messages with role='tool' must follow a message
        with 'tool_calls'. This method removes orphaned tool responses that
        don't have a corresponding tool_calls message.

        Args:
            messages: List of message dicts

        Returns:
            Filtered list with valid tool pairs only
        """
        if not messages:
            return messages

        # Build set of valid tool_call_ids from assistant messages with tool_calls
        valid_tool_call_ids = set()
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    # Handle both dict format and object format
                    if isinstance(tc, dict):
                        tc_id = tc.get("id")
                    else:
                        tc_id = getattr(tc, "id", None)
                    if tc_id:
                        valid_tool_call_ids.add(tc_id)

        # Filter messages - keep tool messages only if they have valid tool_call_id
        result = []
        removed_count = 0

        for msg in messages:
            if msg.get("role") == "tool":
                tool_call_id = msg.get("tool_call_id")
                if tool_call_id not in valid_tool_call_ids:
                    removed_count += 1
                    continue
            result.append(msg)

        if removed_count > 0:
            logger.warning(
                f"Removed {removed_count} orphaned tool response(s) without matching tool_calls"
            )

        return result

    async def truncate(
        self,
        history: List[dict],
        max_messages: Optional[int] = None,
    ) -> Tuple[List[dict], Optional[str]]:
        """Truncate history to fit within token limits.

        Args:
            history: List of message dicts [{"role": "user"|"assistant", "content": "..."}]
            max_messages: Optional maximum number of messages to keep

        Returns:
            Tuple of (truncated_history, summary_of_truncated_messages)
        """
        if not history:
            return [], None

        # Calculate tokens for each message
        history_with_tokens = []
        total_tokens = 0

        for msg in history:
            content = msg.get("content", "")
            tokens = self._counter.count(content) + 4  # Add overhead
            history_with_tokens.append((msg, tokens))
            total_tokens += tokens

        # If history fits within limit, return as-is (but still ensure tool pairs)
        if total_tokens <= self.max_history_tokens:
            if max_messages and len(history) > max_messages:
                # Still need to limit by message count
                result = self._ensure_tool_pairs(history[-max_messages:])
                return result, None
            return self._ensure_tool_pairs(history), None

        # Keep recent messages within token budget
        kept_messages = []
        current_tokens = 0

        for msg, tokens in reversed(history_with_tokens):
            if current_tokens + tokens <= self.max_history_tokens:
                kept_messages.insert(0, msg)
                current_tokens += tokens
            else:
                break

        # Apply max_messages limit if specified
        if max_messages and len(kept_messages) > max_messages:
            kept_messages = kept_messages[-max_messages:]

        # Ensure we keep at least config.min_messages
        min_messages = self.config.min_messages
        if len(kept_messages) < min_messages and len(history) >= min_messages:
            kept_messages = history[-min_messages:]

        # Summarize truncated messages
        truncated_count = len(history) - len(kept_messages)
        summary = None

        if truncated_count > 0:
            truncated_messages = history[:truncated_count]

            # Include previous summary if available
            if self._last_summary:
                truncated_messages = [
                    {"role": "system", "content": f"[Previous summary]\n{self._last_summary}"}
                ] + truncated_messages

            summary = await self._summarizer.summarize(truncated_messages)
            self._last_summary = summary
            self._truncation_count += 1

            logger.info(
                f"Truncated {truncated_count} messages, "
                f"kept {len(kept_messages)}, "
                f"summary: {len(summary)} chars"
            )

        # Ensure tool_calls and tool responses are paired correctly
        kept_messages = self._ensure_tool_pairs(kept_messages)
        return kept_messages, summary

    def truncate_sync(
        self,
        history: List[dict],
        max_messages: Optional[int] = None,
    ) -> Tuple[List[dict], Optional[str]]:
        """Synchronous version of truncate (no summarization).

        Args:
            history: List of message dicts
            max_messages: Optional maximum number of messages to keep

        Returns:
            Tuple of (truncated_history, None)
        """
        if not history:
            return [], None

        # Calculate tokens for each message
        history_with_tokens = []
        total_tokens = 0

        for msg in history:
            content = msg.get("content", "")
            tokens = self._counter.count(content) + 4
            history_with_tokens.append((msg, tokens))
            total_tokens += tokens

        # If history fits, return as-is (but still ensure tool pairs)
        if total_tokens <= self.max_history_tokens:
            if max_messages and len(history) > max_messages:
                result = self._ensure_tool_pairs(history[-max_messages:])
                return result, None
            return self._ensure_tool_pairs(history), None

        # Keep recent messages within token budget
        kept_messages = []
        current_tokens = 0

        for msg, tokens in reversed(history_with_tokens):
            if current_tokens + tokens <= self.max_history_tokens:
                kept_messages.insert(0, msg)
                current_tokens += tokens
            else:
                break

        # Apply max_messages limit
        if max_messages and len(kept_messages) > max_messages:
            kept_messages = kept_messages[-max_messages:]

        # Ensure minimum messages
        min_messages = self.config.min_messages
        if len(kept_messages) < min_messages and len(history) >= min_messages:
            kept_messages = history[-min_messages:]

        truncated_count = len(history) - len(kept_messages)
        if truncated_count > 0:
            logger.info(f"Truncated {truncated_count} messages (sync, no summary)")

        # Ensure tool_calls and tool responses are paired correctly
        kept_messages = self._ensure_tool_pairs(kept_messages)
        return kept_messages, None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text.

        Args:
            text: Text to count

        Returns:
            Token count
        """
        return self._counter.count(text)

    def count_history_tokens(self, history: List[dict]) -> int:
        """Count total tokens in history.

        Args:
            history: List of message dicts

        Returns:
            Total token count
        """
        return self._counter.count_messages(history)

    @property
    def truncation_count(self) -> int:
        """Get number of truncations performed."""
        return self._truncation_count

    @property
    def last_summary(self) -> Optional[str]:
        """Get last generated summary."""
        return self._last_summary

    def clear(self) -> None:
        """Clear truncation state."""
        self._last_summary = None
        self._truncation_count = 0
