"""MongoDB index definitions."""

import logging
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import IndexModel, ASCENDING, DESCENDING, TEXT

logger = logging.getLogger(__name__)


async def create_indexes(db: AsyncIOMotorDatabase) -> None:
    """Create all required indexes.

    Args:
        db: Motor database instance
    """
    logger.info("Creating database indexes...")

    # Sessions collection indexes
    sessions_indexes = [
        # Index for user lookup
        IndexModel([("user_id", ASCENDING)], name="idx_sessions_user_id"),
        # TTL index for automatic expiration
        IndexModel(
            [("expires_at", ASCENDING)],
            name="idx_sessions_expires_at_ttl",
            expireAfterSeconds=0
        ),
        # Index for last_active queries
        IndexModel(
            [("last_active_at", DESCENDING)],
            name="idx_sessions_last_active"
        ),
        # Compound index for active sessions by user
        IndexModel(
            [("user_id", ASCENDING), ("status", ASCENDING)],
            name="idx_sessions_user_status"
        ),
        # NEW: Compound index for list sessions with cursor-based pagination
        IndexModel(
            [
                ("user_id", ASCENDING),
                ("status", ASCENDING),
                ("updated_at", DESCENDING),
                ("_id", DESCENDING)
            ],
            name="idx_sessions_list"
        ),
        # NEW: Text index for title search
        # NOTE: MongoDB allows only 1 text index per collection
        IndexModel(
            [("title", TEXT)],
            name="idx_sessions_title_text",
            default_language="none"
        ),
        # NEW: Index for filter by subject
        IndexModel(
            [
                ("user_id", ASCENDING),
                ("subject", ASCENDING),
                ("updated_at", DESCENDING)
            ],
            name="idx_sessions_subject"
        ),
    ]

    await db.sessions.create_indexes(sessions_indexes)
    logger.info("Sessions indexes created")

    # Messages collection indexes (NEW)
    messages_indexes = [
        # Get messages by session, sorted by time
        IndexModel(
            [("session_id", ASCENDING), ("timestamp", ASCENDING)],
            name="idx_messages_session_time"
        ),
        # Text index for content search
        # NOTE: MongoDB allows only 1 text index per collection
        IndexModel(
            [("content", TEXT)],
            name="idx_messages_content_text",
            default_language="none"
        ),
        # Compound for search + filter by user
        IndexModel(
            [
                ("user_id", ASCENDING),
                ("role", ASCENDING),
                ("timestamp", DESCENDING)
            ],
            name="idx_messages_user_role"
        ),
    ]

    await db.messages.create_indexes(messages_indexes)
    logger.info("Messages indexes created")

    # Conversations collection indexes
    conversations_indexes = [
        # Index for session lookup
        IndexModel(
            [("session_id", ASCENDING)],
            name="idx_conversations_session_id"
        ),
        # Index for recent conversations
        IndexModel(
            [("updated_at", DESCENDING)],
            name="idx_conversations_updated_at"
        ),
        # Text index for message search
        IndexModel(
            [("messages.content", TEXT)],
            name="idx_conversations_messages_text",
            default_language="english"
        ),
        # Compound for session + time
        IndexModel(
            [("session_id", ASCENDING), ("created_at", DESCENDING)],
            name="idx_conversations_session_created"
        ),
    ]

    await db.conversations.create_indexes(conversations_indexes)
    logger.info("Conversations indexes created")

    # Agent iterations collection indexes
    iterations_indexes = [
        # Index for conversation lookup
        IndexModel(
            [("conversation_id", ASCENDING)],
            name="idx_iterations_conversation_id"
        ),
        # Index for message lookup
        IndexModel(
            [("message_id", ASCENDING)],
            name="idx_iterations_message_id"
        ),
        # Index for time-based queries
        IndexModel(
            [("started_at", DESCENDING)],
            name="idx_iterations_started_at"
        ),
        # Compound for ordering iterations
        IndexModel(
            [("message_id", ASCENDING), ("iteration_number", ASCENDING)],
            name="idx_iterations_message_order"
        ),
    ]

    await db.agent_iterations.create_indexes(iterations_indexes)
    logger.info("Agent iterations indexes created")

    logger.info("All database indexes created successfully")


async def drop_indexes(db: AsyncIOMotorDatabase) -> None:
    """Drop all custom indexes (for migration/reset).

    Args:
        db: Motor database instance
    """
    logger.warning("Dropping all custom indexes...")

    collections = ["sessions", "conversations", "agent_iterations", "messages"]

    for collection_name in collections:
        collection = db[collection_name]
        # Drop all indexes except _id
        await collection.drop_indexes()
        logger.info(f"Dropped indexes for {collection_name}")

    logger.info("All custom indexes dropped")
