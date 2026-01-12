"""Database module for conversation storage with MongoDB."""

from database.config import DatabaseConfig, get_db_config
from database.connection import (
    DatabaseConnection,
    get_database,
    close_database,
    database_context,
)
from database.models import (
    Session,
    Message,
    Conversation,
    MessageRecord,
    ToolCallRecord,
    AgentIteration,
    AgentAction,
)
from database.indexes import create_indexes, drop_indexes
from database.repositories import (
    BaseRepository,
    SessionRepository,
    ConversationRepository,
    IterationRepository,
    MessageRepository,
)
from database.api import router as database_router

__all__ = [
    # Config
    "DatabaseConfig",
    "get_db_config",
    # Connection
    "DatabaseConnection",
    "get_database",
    "close_database",
    "database_context",
    # Models
    "Session",
    "Message",
    "Conversation",
    "MessageRecord",
    "ToolCallRecord",
    "AgentIteration",
    "AgentAction",
    # Indexes
    "create_indexes",
    "drop_indexes",
    # Repositories
    "BaseRepository",
    "SessionRepository",
    "ConversationRepository",
    "IterationRepository",
    "MessageRepository",
    # API
    "database_router",
]
