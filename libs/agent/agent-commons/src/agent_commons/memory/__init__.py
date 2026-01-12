"""Memory Management for Agents.

Provides comprehensive memory systems for AI agents including:
- ShortTermMemory: Conversation history and session context
- WorkingMemory: Current task state, variables, and scratchpad
- LongTermMemory: Persistent knowledge with tags and categories
- EpisodicMemory: Past events and sessions
- SemanticMemory: Facts and embeddings for similarity search
- MemoryManager: Unified interface for all memory types

Storage backends:
- RedisShortTermMemory: Redis-backed short-term memory
- RedisChatStore: Redis-based chat history storage
- MongoMemoryStore: MongoDB-based persistent storage

Example:
    from agent_commons.memory import MemoryManager

    # Create manager with all memory types
    manager = MemoryManager(session_id="user-123", agent_id="agent-sd")
    await manager.start()

    # Add conversation (short-term)
    await manager.add_message("user", "Hello!")
    await manager.add_message("assistant", "Hi there!")

    # Track variables (working)
    manager.set_variable("topic", "photosynthesis")

    # Store knowledge (long-term)
    await manager.store_knowledge("Python is a programming language", tags=["python"])

    # Record episode (episodic)
    manager.start_episode("user_interaction")
    manager.record_action("Answered user question")
    manager.end_episode(outcome="success")

    # Add fact (semantic)
    await manager.add_fact("The sky is blue", tags=["nature"])

    # Build context for LLM
    context = await manager.build_context(
        include_long_term=True,
        include_episodic=True,
    )

    await manager.stop()
"""

# Base classes
from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
    MemoryStore,
    MongoMemoryStore,
)

# Memory Types
from agent_commons.memory.short_term import ShortTermMemory
from agent_commons.memory.working import WorkingMemory, TaskState
from agent_commons.memory.long_term import LongTermMemory
from agent_commons.memory.episodic import EpisodicMemory, Episode
from agent_commons.memory.semantic import SemanticMemory

# Redis-backed memories
from agent_commons.memory.redis_short_term import RedisShortTermMemory
from agent_commons.memory.stores import (
    ChatMessage,
    RedisChatStore,
    RedisChatStoreConfig,
    get_redis_chat_store,
)

# Manager
from agent_commons.memory.manager import MemoryManager

# Adapter for agent integration
from agent_commons.memory.adapter import AgentMemoryAdapter

__all__ = [
    # Base classes
    "Memory",
    "MemoryItem",
    "MemoryType",
    "MemoryConfig",
    "MemoryStore",
    "MongoMemoryStore",
    # Memory Types
    "ShortTermMemory",
    "WorkingMemory",
    "TaskState",
    "LongTermMemory",
    "EpisodicMemory",
    "Episode",
    "SemanticMemory",
    # Redis-backed
    "RedisShortTermMemory",
    "ChatMessage",
    "RedisChatStore",
    "RedisChatStoreConfig",
    "get_redis_chat_store",
    # Manager
    "MemoryManager",
    # Adapter
    "AgentMemoryAdapter",
]
