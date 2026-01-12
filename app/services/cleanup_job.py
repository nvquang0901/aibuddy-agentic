"""
Cleanup Job - Session and Message retention policy
Runs periodically to clean up old data

Policy:
- Soft delete sessions inactive > 90 days
- Hard delete sessions with status="deleted" > 30 days
- Hard delete messages for hard-deleted sessions
"""
import asyncio
from datetime import datetime
from typing import Optional

import structlog

# MongoDB database imports
try:
    from database.connection import get_database
    from database.repositories import SessionRepository, MessageRepository
    DATABASE_AVAILABLE = True
except ImportError:
    DATABASE_AVAILABLE = False

logger = structlog.get_logger(__name__)


class CleanupJob:
    """Session cleanup job for retention policy enforcement."""

    def __init__(
        self,
        inactive_days: int = 90,
        deleted_retention_days: int = 30,
    ):
        """
        Initialize cleanup job.

        Args:
            inactive_days: Days of inactivity before soft delete (default 90)
            deleted_retention_days: Days after soft delete before hard delete (default 30)
        """
        self.inactive_days = inactive_days
        self.deleted_retention_days = deleted_retention_days
        self._session_repo: Optional[SessionRepository] = None
        self._message_repo: Optional[MessageRepository] = None

    async def _get_repos(self):
        """Get repository instances."""
        if not DATABASE_AVAILABLE:
            logger.warning("cleanup_job_database_unavailable")
            return None, None

        try:
            db = await get_database()
            self._session_repo = SessionRepository(db)
            self._message_repo = MessageRepository(db)
            return self._session_repo, self._message_repo
        except Exception as e:
            logger.error("cleanup_job_db_connection_failed", error=str(e))
            return None, None

    async def cleanup_inactive_sessions(self) -> int:
        """
        Soft delete sessions that have been inactive for too long.

        Returns:
            Number of sessions soft-deleted
        """
        session_repo, _ = await self._get_repos()
        if not session_repo:
            return 0

        try:
            count = await session_repo.cleanup_inactive_sessions(
                days=self.inactive_days
            )
            logger.info(
                "cleanup_inactive_sessions_completed",
                count=count,
                inactive_days=self.inactive_days,
            )
            return count
        except Exception as e:
            logger.error("cleanup_inactive_sessions_failed", error=str(e))
            return 0

    async def cleanup_deleted_sessions(self) -> int:
        """
        Hard delete sessions that have been soft-deleted for too long.

        Returns:
            Number of sessions hard-deleted
        """
        session_repo, message_repo = await self._get_repos()
        if not session_repo:
            return 0

        try:
            count = await session_repo.cleanup_deleted_sessions(
                days=self.deleted_retention_days
            )
            logger.info(
                "cleanup_deleted_sessions_completed",
                count=count,
                retention_days=self.deleted_retention_days,
            )
            return count
        except Exception as e:
            logger.error("cleanup_deleted_sessions_failed", error=str(e))
            return 0

    async def run(self) -> dict:
        """
        Run the complete cleanup job.

        Returns:
            Summary of cleanup operations
        """
        start_time = datetime.utcnow()
        logger.info("cleanup_job_started")

        results = {
            "started_at": start_time.isoformat(),
            "inactive_soft_deleted": 0,
            "deleted_hard_deleted": 0,
            "success": False,
            "error": None,
        }

        try:
            # Step 1: Soft delete inactive sessions
            results["inactive_soft_deleted"] = await self.cleanup_inactive_sessions()

            # Step 2: Hard delete old deleted sessions
            results["deleted_hard_deleted"] = await self.cleanup_deleted_sessions()

            results["success"] = True

        except Exception as e:
            logger.error("cleanup_job_failed", error=str(e))
            results["error"] = str(e)

        duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        results["duration_ms"] = round(duration_ms, 2)

        logger.info(
            "cleanup_job_completed",
            duration_ms=results["duration_ms"],
            inactive_soft_deleted=results["inactive_soft_deleted"],
            deleted_hard_deleted=results["deleted_hard_deleted"],
            success=results["success"],
        )

        return results


# Singleton instance
_cleanup_job: Optional[CleanupJob] = None


def get_cleanup_job(
    inactive_days: int = 90,
    deleted_retention_days: int = 30,
) -> CleanupJob:
    """
    Get or create cleanup job instance.

    Args:
        inactive_days: Days of inactivity before soft delete
        deleted_retention_days: Days after soft delete before hard delete

    Returns:
        CleanupJob instance
    """
    global _cleanup_job
    if _cleanup_job is None:
        _cleanup_job = CleanupJob(
            inactive_days=inactive_days,
            deleted_retention_days=deleted_retention_days,
        )
    return _cleanup_job


async def run_cleanup_job() -> dict:
    """
    Run cleanup job (convenience function).

    Returns:
        Cleanup results
    """
    job = get_cleanup_job()
    return await job.run()


# CLI entry point
if __name__ == "__main__":
    import sys

    async def main():
        result = await run_cleanup_job()
        print(f"Cleanup completed: {result}")
        return 0 if result.get("success") else 1

    exit_code = asyncio.run(main())
    sys.exit(exit_code)
