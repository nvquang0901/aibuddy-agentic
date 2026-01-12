"""Sliding window context management."""

import logging
from typing import List, Optional

from agent_commons.core.context.config import ContextConfig
from agent_commons.core.context.counter import TokenCounter

logger = logging.getLogger(__name__)


class Message:
    """Message representation for context management."""

    def __init__(
        self,
        role: str,
        content: str,
        tokens: Optional[int] = None,
        protected: bool = False,
    ):
        self.role = role
        self.content = content
        self._tokens = tokens
        self.protected = protected

    def get_tokens(self, counter: TokenCounter) -> int:
        """Get token count (cached)."""
        if self._tokens is None:
            self._tokens = counter.count(self.content)
        return self._tokens

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class SlidingWindow:
    """Sliding window context manager."""

    def __init__(self, config: Optional[ContextConfig] = None):
        """Initialize sliding window.

        Args:
            config: Context configuration
        """
        self.config = config or ContextConfig()
        self._counter = TokenCounter(self.config.model_name)
        self._messages: List[Message] = []
        self._summary: Optional[str] = None

    def add_message(self, role: str, content: str, protected: bool = False) -> None:
        """Add message to window.

        Args:
            role: Message role (system, user, assistant, tool)
            content: Message content
            protected: Whether message is protected from truncation
        """
        msg = Message(role=role, content=content, protected=protected)
        self._messages.append(msg)

        # Check if truncation needed
        if self.needs_truncation():
            self.truncate()

    def needs_truncation(self) -> bool:
        """Check if truncation is needed.

        Returns:
            True if total tokens exceed threshold
        """
        total = self.get_total_tokens()
        return total >= self.config.trigger_tokens

    def get_total_tokens(self) -> int:
        """Get total tokens in window.

        Returns:
            Total token count
        """
        return sum(msg.get_tokens(self._counter) for msg in self._messages)

    def truncate(self) -> int:
        """Truncate window to target size.

        Returns:
            Number of messages removed
        """
        if not self._messages:
            return 0

        initial_count = len(self._messages)
        target_tokens = self.config.target_tokens

        # Separate protected and unprotected
        protected = [m for m in self._messages if m.protected]
        unprotected = [m for m in self._messages if not m.protected]

        # Calculate protected token usage
        protected_tokens = sum(m.get_tokens(self._counter) for m in protected)

        if protected_tokens >= target_tokens:
            logger.warning("Protected messages exceed target tokens")
            self._messages = protected[-self.config.min_messages:]
            return initial_count - len(self._messages)

        # Available tokens for unprotected
        available = target_tokens - protected_tokens

        # Keep recent unprotected messages within budget
        kept_unprotected = []
        current_tokens = 0

        for msg in reversed(unprotected):
            msg_tokens = msg.get_tokens(self._counter)
            if current_tokens + msg_tokens <= available:
                kept_unprotected.insert(0, msg)
                current_tokens += msg_tokens
            else:
                break

        # Ensure minimum messages
        if len(kept_unprotected) < self.config.min_messages:
            kept_unprotected = unprotected[-self.config.min_messages:]

        # Rebuild messages maintaining order
        new_messages = []
        protected_iter = iter(protected)
        unprotected_iter = iter(kept_unprotected)

        for msg in self._messages:
            if msg.protected:
                try:
                    next(protected_iter)
                    new_messages.append(msg)
                except StopIteration:
                    pass
            else:
                if msg in kept_unprotected:
                    new_messages.append(msg)

        self._messages = new_messages
        removed = initial_count - len(self._messages)

        logger.info(f"Truncated {removed} messages, {len(self._messages)} remaining")
        return removed

    def get_messages(self) -> List[dict]:
        """Get messages as list of dicts.

        Returns:
            List of message dicts
        """
        messages = []

        # Include summary if available
        if self._summary:
            messages.append({
                "role": "system",
                "content": f"[Previous conversation summary]\n{self._summary}",
            })

        messages.extend([m.to_dict() for m in self._messages])
        return messages

    def set_summary(self, summary: str) -> None:
        """Set conversation summary.

        Args:
            summary: Summary text
        """
        self._summary = summary

    def clear(self) -> None:
        """Clear all messages."""
        self._messages.clear()
        self._summary = None

    @property
    def message_count(self) -> int:
        """Get number of messages."""
        return len(self._messages)
