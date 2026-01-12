"""Context truncation module.

Provides intelligent context management for agent conversations:
- Token counting and limit enforcement
- Sliding window with smart truncation
- Conversation summarization to preserve context
- Context-aware agent loop integration

Note: Most context management classes are now in agent-commons.
This module re-exports them for backwards compatibility and adds
the ContextAwareLoop which is specific to TutorAgent.
"""

# Re-export from agent-commons for backwards compatibility
from agent_commons.core.context import (
    ContextConfig,
    TokenCounter,
    SlidingWindow,
    Message,
    ConversationSummarizer,
    ContextSummaryManager,
    ContextManager,
)

# Tutor-specific context-aware loop
from agent_tutor.context.aware_loop import ContextAwareLoop

__all__ = [
    # Config
    "ContextConfig",
    # Counter
    "TokenCounter",
    # Window
    "SlidingWindow",
    "Message",
    # Summarizer
    "ConversationSummarizer",
    "ContextSummaryManager",
    # Manager
    "ContextManager",
    # Loop
    "ContextAwareLoop",
]
