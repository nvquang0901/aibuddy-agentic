"""Session repository."""

from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple, Set

from database.repositories.base import BaseRepository
from database.models import Session


class SessionRepository(BaseRepository[Session]):
    """Repository for session operations."""

    collection_name = "sessions"

    async def create_session(
        self,
        user_id: str,
        user_class: Optional[str] = None,
        grade: Optional[int] = None,
        title: Optional[str] = None,
        subject: Optional[str] = None,
        ttl_hours: int = 24,
        metadata: Optional[dict] = None,
    ) -> Session:
        """Create a new session.

        Args:
            user_id: User identifier
            user_class: Optional user classification
            grade: Optional student grade level (1-12)
            title: Optional conversation title
            subject: Optional subject (ttnt, vhnt, sd, etc.)
            ttl_hours: Session TTL in hours
            metadata: Optional additional metadata

        Returns:
            Created Session
        """
        session = Session.create(
            user_id=user_id,
            user_class=user_class,
            grade=grade,
            title=title,
            subject=subject,
            ttl_hours=ttl_hours,
            metadata=metadata,
        )

        doc = session.model_dump(by_alias=True)
        await self.insert_one(doc)

        return session

    async def get_session(self, session_id: str) -> Optional[Session]:
        """Get session by ID.

        Args:
            session_id: Session ID

        Returns:
            Session if found, None otherwise
        """
        doc = await self.find_by_id(session_id)
        if doc:
            return Session(**doc)
        return None

    async def touch_session(self, session_id: str) -> bool:
        """Update session last_active_at timestamp.

        Args:
            session_id: Session ID

        Returns:
            True if session was updated
        """
        return await self.update_one(
            {"_id": session_id, "status": "active"},
            {"$set": {"last_active_at": datetime.utcnow()}}
        )

    async def extend_session(
        self,
        session_id: str,
        additional_hours: int = 24,
    ) -> bool:
        """Extend session expiration time.

        Args:
            session_id: Session ID
            additional_hours: Hours to add to expiration

        Returns:
            True if session was extended
        """
        session = await self.get_session(session_id)
        if not session or session.status != "active":
            return False

        new_expires_at = datetime.utcnow() + timedelta(hours=additional_hours)

        return await self.update_one(
            {"_id": session_id},
            {
                "$set": {
                    "expires_at": new_expires_at,
                    "last_active_at": datetime.utcnow(),
                }
            }
        )

    async def close_session(self, session_id: str) -> bool:
        """Close a session.

        Args:
            session_id: Session ID

        Returns:
            True if session was closed
        """
        return await self.update_one(
            {"_id": session_id},
            {
                "$set": {
                    "status": "closed",
                    "last_active_at": datetime.utcnow(),
                }
            }
        )

    async def list_active_sessions(self, user_id: str) -> List[Session]:
        """List all active sessions for a user.

        Args:
            user_id: User ID

        Returns:
            List of active Sessions
        """
        docs = await self.find_many(
            {"user_id": user_id, "status": "active"},
            sort=[("last_active_at", -1)],
        )
        return [Session(**doc) for doc in docs]

    async def list_all_user_sessions(
        self,
        user_id: str,
        limit: int = 50,
    ) -> List[Session]:
        """List all sessions for a user.

        Args:
            user_id: User ID
            limit: Maximum sessions to return

        Returns:
            List of Sessions
        """
        docs = await self.find_many(
            {"user_id": user_id},
            sort=[("created_at", -1)],
            limit=limit,
        )
        return [Session(**doc) for doc in docs]

    async def cleanup_expired(self) -> int:
        """Manually cleanup expired sessions.

        Note: TTL index handles automatic cleanup, this is for manual trigger.

        Returns:
            Number of sessions cleaned up
        """
        result = await self._collection.update_many(
            {
                "status": "active",
                "expires_at": {"$lt": datetime.utcnow()}
            },
            {"$set": {"status": "expired"}}
        )
        return result.modified_count

    # ========== New methods for conversation management ==========

    async def list_by_user(
        self,
        user_id: str,
        cursor: Optional[str] = None,
        limit: int = 20,
        subject: Optional[str] = None,
        status: str = "active",
    ) -> Tuple[List[Session], Optional[str], bool]:
        """List sessions for a user with cursor-based pagination.

        Args:
            user_id: User ID
            cursor: Pagination cursor (format: {updated_at}_{session_id})
            limit: Maximum sessions to return
            subject: Optional subject filter
            status: Status filter (default: active)

        Returns:
            Tuple of (sessions, next_cursor, has_more)
        """
        query: Dict[str, Any] = {
            "user_id": user_id,
            "status": status,
        }

        if subject:
            query["subject"] = subject

        if cursor:
            # Parse cursor: "{updated_at_iso}_{session_id}"
            try:
                parts = cursor.rsplit("_", 1)
                cursor_updated_at = datetime.fromisoformat(parts[0])
                cursor_id = parts[1]
                # Get sessions updated before cursor OR same time with smaller ID
                query["$or"] = [
                    {"updated_at": {"$lt": cursor_updated_at}},
                    {
                        "updated_at": cursor_updated_at,
                        "_id": {"$lt": cursor_id}
                    }
                ]
            except (ValueError, IndexError):
                pass  # Invalid cursor, ignore

        docs = await self.find_many(
            query,
            sort=[("updated_at", -1), ("_id", -1)],
            limit=limit + 1,  # Fetch one extra to check has_more
        )

        has_more = len(docs) > limit
        if has_more:
            docs = docs[:limit]

        sessions = [Session(**doc) for doc in docs]

        # Generate next cursor
        next_cursor = None
        if sessions and has_more:
            last = sessions[-1]
            next_cursor = f"{last.updated_at.isoformat()}_{last.id}"

        return sessions, next_cursor, has_more

    async def update_title(self, session_id: str, title: str) -> bool:
        """Update session title.

        Args:
            session_id: Session ID
            title: New title

        Returns:
            True if session was updated
        """
        return await self.update_one(
            {"_id": session_id},
            {"$set": {"title": title}}
        )

    async def soft_delete(self, session_id: str) -> bool:
        """Soft delete a session (set status to deleted).

        Args:
            session_id: Session ID

        Returns:
            True if session was updated
        """
        return await self.update_one(
            {"_id": session_id},
            {"$set": {"status": "deleted"}}
        )

    async def update_session_counters(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> bool:
        """Update session counters after adding a message.

        Args:
            session_id: Session ID
            role: Message role (user/assistant)
            content: Message content

        Returns:
            True if session was updated
        """
        update: Dict[str, Any] = {
            "$inc": {"message_count": 1},
            "$set": {"updated_at": datetime.utcnow()}
        }

        # Only update last_message for user messages
        if role == "user":
            update["$set"]["last_message"] = content[:100]

        return await self.update_one(
            {"_id": session_id},
            update
        )

    async def update_title_from_message(
        self,
        session_id: str,
        message_content: str,
    ) -> bool:
        """Update session title from first message content.

        Only updates if current title is default.

        Args:
            session_id: Session ID
            message_content: Message content to extract title from

        Returns:
            True if title was updated
        """
        # Generate title from first 50 chars
        title = message_content[:50].strip()
        if len(message_content) > 50:
            title += "..."

        # Only update if title is still default
        return await self.update_one(
            {
                "_id": session_id,
                "title": "Cuộc trò chuyện mới"
            },
            {"$set": {"title": title}}
        )

    async def search_by_title(
        self,
        user_id: str,
        keyword: str,
        limit: int = 20,
        subject: Optional[str] = None,
    ) -> List[Session]:
        """Search sessions by title using text index (Phase 1).

        Args:
            user_id: User ID
            keyword: Search keyword
            limit: Maximum results
            subject: Optional subject filter

        Returns:
            List of matching Sessions
        """
        query: Dict[str, Any] = {
            "user_id": user_id,
            "status": "active",
            "$text": {"$search": keyword}
        }

        if subject:
            query["subject"] = subject

        # Use aggregation for text score sorting
        pipeline = [
            {"$match": query},
            {"$addFields": {"score": {"$meta": "textScore"}}},
            {"$sort": {"score": -1, "updated_at": -1}},
            {"$limit": limit},
        ]

        cursor = self._collection.aggregate(pipeline)
        docs = await cursor.to_list(length=limit)

        return [Session(**doc) for doc in docs]

    async def search_sessions_2phase(
        self,
        user_id: str,
        keyword: str,
        limit: int = 20,
        subject: Optional[str] = None,
        message_search_func=None,
    ) -> List[Session]:
        """2-phase search: title first, then message content.

        Args:
            user_id: User ID
            keyword: Search keyword
            limit: Maximum results
            subject: Optional subject filter
            message_search_func: Async function to search messages
                                 (to avoid circular import)

        Returns:
            List of unique Sessions matching keyword
        """
        found_session_ids: Set[str] = set()
        results: List[Session] = []

        # === PHASE 1: Search by title ===
        title_matches = await self.search_by_title(
            user_id=user_id,
            keyword=keyword,
            limit=limit,
            subject=subject,
        )

        for session in title_matches:
            found_session_ids.add(session.id)
            results.append(session)

        # === PHASE 2: Search by message content ===
        if len(results) < limit and message_search_func:
            remaining = limit - len(results)

            # Get messages matching keyword
            messages = await message_search_func(
                user_id=user_id,
                keyword=keyword,
                limit=remaining * 3,  # Over-fetch for deduplication
                role="user",
            )

            # Get sessions from messages, deduplicate
            for msg in messages:
                if msg.session_id not in found_session_ids:
                    session = await self.get_session(msg.session_id)
                    if session and session.status == "active":
                        # Apply subject filter
                        if subject and session.subject != subject:
                            continue
                        found_session_ids.add(session.id)
                        results.append(session)
                        if len(results) >= limit:
                            break

        return results[:limit]

    async def cleanup_deleted_sessions(self, days: int = 30) -> int:
        """Hard delete sessions that have been soft-deleted for X days.

        Args:
            days: Days after soft delete to hard delete

        Returns:
            Number of sessions deleted
        """
        threshold = datetime.utcnow() - timedelta(days=days)
        result = await self._collection.delete_many(
            {
                "status": "deleted",
                "updated_at": {"$lt": threshold}
            }
        )
        return result.deleted_count

    async def cleanup_inactive_sessions(self, days: int = 90) -> int:
        """Soft delete sessions inactive for X days.

        Args:
            days: Days of inactivity before soft delete

        Returns:
            Number of sessions soft-deleted
        """
        threshold = datetime.utcnow() - timedelta(days=days)
        result = await self._collection.update_many(
            {
                "status": "active",
                "updated_at": {"$lt": threshold}
            },
            {"$set": {"status": "deleted"}}
        )
        return result.modified_count
