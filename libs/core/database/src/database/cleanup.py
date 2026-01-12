"""Database cleanup jobs."""

import logging
from datetime import datetime, timedelta
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from database.repositories import SessionRepository, ConversationRepository

logger = logging.getLogger(__name__)


async def cleanup_expired_sessions(db: AsyncIOMotorDatabase) -> int:
    """Cleanup expired sessions.

    Note: TTL index handles automatic deletion of expired documents.
    This function marks sessions as 'expired' for auditing purposes
    before they are deleted by TTL.

    Args:
        db: Database instance

    Returns:
        Number of sessions marked as expired
    """
    repo = SessionRepository(db)
    count = await repo.cleanup_expired()

    if count > 0:
        logger.info(f"Marked {count} sessions as expired")

    return count


async def cleanup_old_conversations(
    db: AsyncIOMotorDatabase,
    days: int = 90,
) -> int:
    """Delete conversations older than specified days.

    Args:
        db: Database instance
        days: Delete conversations older than this many days

    Returns:
        Number of conversations deleted
    """
    repo = ConversationRepository(db)
    cutoff_date = datetime.utcnow() - timedelta(days=days)

    count = await repo.delete_many({"updated_at": {"$lt": cutoff_date}})

    if count > 0:
        logger.info(f"Deleted {count} conversations older than {days} days")

    return count


async def cleanup_orphan_iterations(db: AsyncIOMotorDatabase) -> int:
    """Delete iterations without corresponding conversations.

    Args:
        db: Database instance

    Returns:
        Number of iterations deleted
    """
    # Get all conversation IDs
    conversations = db.conversations
    iterations = db.agent_iterations

    # Find conversation IDs
    conv_cursor = conversations.find({}, {"_id": 1})
    valid_conv_ids = set()
    async for doc in conv_cursor:
        valid_conv_ids.add(doc["_id"])

    if not valid_conv_ids:
        # No conversations, delete all iterations
        result = await iterations.delete_many({})
        if result.deleted_count > 0:
            logger.info(f"Deleted {result.deleted_count} orphan iterations")
        return result.deleted_count

    # Delete iterations not in valid conversations
    result = await iterations.delete_many({
        "conversation_id": {"$nin": list(valid_conv_ids)}
    })

    if result.deleted_count > 0:
        logger.info(f"Deleted {result.deleted_count} orphan iterations")

    return result.deleted_count


async def archive_conversation(
    db: AsyncIOMotorDatabase,
    conversation_id: str,
    archive_collection: str = "archived_conversations",
) -> bool:
    """Archive a conversation to separate collection.

    Args:
        db: Database instance
        conversation_id: Conversation to archive
        archive_collection: Target collection name

    Returns:
        True if archived successfully
    """
    conversations = db.conversations
    archive = db[archive_collection]

    # Get the conversation
    doc = await conversations.find_one({"_id": conversation_id})
    if not doc:
        logger.warning(f"Conversation {conversation_id} not found for archiving")
        return False

    # Add archive metadata
    doc["archived_at"] = datetime.utcnow()
    doc["original_collection"] = "conversations"

    # Insert into archive
    await archive.insert_one(doc)

    # Delete from main collection
    await conversations.delete_one({"_id": conversation_id})

    logger.info(f"Archived conversation {conversation_id}")
    return True


async def run_all_cleanup_jobs(
    db: AsyncIOMotorDatabase,
    conversation_retention_days: int = 90,
) -> dict:
    """Run all cleanup jobs.

    Args:
        db: Database instance
        conversation_retention_days: Days to retain conversations

    Returns:
        Summary of cleanup actions
    """
    logger.info("Starting cleanup jobs...")

    results = {
        "expired_sessions": await cleanup_expired_sessions(db),
        "old_conversations": await cleanup_old_conversations(
            db, days=conversation_retention_days
        ),
        "orphan_iterations": await cleanup_orphan_iterations(db),
        "completed_at": datetime.utcnow().isoformat(),
    }

    logger.info(f"Cleanup complete: {results}")
    return results


class CleanupScheduler:
    """Schedule periodic cleanup jobs."""

    def __init__(
        self,
        db: AsyncIOMotorDatabase,
        interval_hours: int = 24,
        retention_days: int = 90,
    ):
        self.db = db
        self.interval_hours = interval_hours
        self.retention_days = retention_days
        self._running = False

    async def start(self):
        """Start the scheduler."""
        import asyncio

        self._running = True
        logger.info(f"Cleanup scheduler started (interval: {self.interval_hours}h)")

        while self._running:
            try:
                await run_all_cleanup_jobs(
                    self.db,
                    conversation_retention_days=self.retention_days,
                )
            except Exception as e:
                logger.error(f"Cleanup job failed: {e}")

            await asyncio.sleep(self.interval_hours * 3600)

    def stop(self):
        """Stop the scheduler."""
        self._running = False
        logger.info("Cleanup scheduler stopped")
