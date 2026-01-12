"""Message repository."""

from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

from database.repositories.base import BaseRepository
from database.models import Message


class MessageRepository(BaseRepository[Message]):
    """Repository for message operations."""

    collection_name = "messages"

    async def add_message(
        self,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        message_id: Optional[str] = None,
        tokens: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Message:
        """Add a new message to a session.

        Args:
            session_id: Session ID
            user_id: User ID (denormalized from session)
            role: Message role (user, assistant, system)
            content: Message content
            message_id: Optional client-generated message ID for idempotency
            tokens: Token count
            metadata: Optional metadata

        Returns:
            Created Message
        """
        message = Message.create(
            session_id=session_id,
            user_id=user_id,
            role=role,
            content=content,
            message_id=message_id,
            tokens=tokens,
            metadata=metadata,
        )

        doc = message.model_dump(by_alias=True)
        await self.insert_one(doc)

        return message

    async def add_message_idempotent(
        self,
        session_id: str,
        message_id: str,
        user_id: str,
        role: str,
        content: str,
        tokens: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Message, bool]:
        """Add message with idempotency support using client-generated ID.

        Uses upsert with $setOnInsert to prevent duplicates on retry.

        Args:
            session_id: Session ID
            message_id: Client-generated message ID
            user_id: User ID (denormalized)
            role: Message role
            content: Message content
            tokens: Token count
            metadata: Optional metadata

        Returns:
            Tuple of (Message, created: bool)
            - created=True if new message was inserted
            - created=False if message already existed (retry)
        """
        now = datetime.utcnow()
        doc = {
            "session_id": session_id,
            "user_id": user_id,
            "role": role,
            "content": content,
            "timestamp": now,
            "tokens": tokens,
            "metadata": metadata or {},
        }

        result = await self._collection.update_one(
            {"_id": message_id},
            {"$setOnInsert": doc},
            upsert=True
        )

        created = result.upserted_id is not None

        # Return the message (either newly created or existing)
        message = Message(
            id=message_id,
            session_id=session_id,
            user_id=user_id,
            role=role,
            content=content,
            timestamp=now,
            tokens=tokens,
            metadata=metadata or {},
        )

        return message, created

    async def get_messages(
        self,
        session_id: str,
        limit: int = 50,
        before_id: Optional[str] = None,
    ) -> List[Message]:
        """Get messages for a session with cursor-based pagination.

        Args:
            session_id: Session ID
            limit: Maximum messages to return
            before_id: Get messages before this message ID (cursor)

        Returns:
            List of Messages ordered by timestamp ascending
        """
        query: Dict[str, Any] = {"session_id": session_id}

        if before_id:
            # Get the timestamp of the cursor message
            cursor_doc = await self.find_by_id(before_id)
            if cursor_doc:
                query["timestamp"] = {"$lt": cursor_doc["timestamp"]}

        docs = await self.find_many(
            query,
            sort=[("timestamp", -1)],  # Newest first for pagination
            limit=limit,
        )

        # Reverse to get oldest first (chronological order)
        messages = [Message(**doc) for doc in reversed(docs)]
        return messages

    async def get_message(self, message_id: str) -> Optional[Message]:
        """Get a single message by ID.

        Args:
            message_id: Message ID

        Returns:
            Message if found, None otherwise
        """
        doc = await self.find_by_id(message_id)
        if doc:
            return Message(**doc)
        return None

    async def count_messages(self, session_id: str) -> int:
        """Count messages in a session.

        Args:
            session_id: Session ID

        Returns:
            Message count
        """
        return await self.count({"session_id": session_id})

    async def delete_session_messages(self, session_id: str) -> int:
        """Delete all messages for a session.

        Args:
            session_id: Session ID

        Returns:
            Number of deleted messages
        """
        return await self.delete_many({"session_id": session_id})

    async def search_by_content(
        self,
        user_id: str,
        keyword: str,
        limit: int = 60,
        role: str = "user",
    ) -> List[Message]:
        """Search messages by content using text index.

        Args:
            user_id: User ID for filtering
            keyword: Search keyword
            limit: Maximum results
            role: Filter by role (default: user)

        Returns:
            List of matching Messages
        """
        query = {
            "user_id": user_id,
            "role": role,
            "$text": {"$search": keyword}
        }

        # Use aggregation for text score sorting
        pipeline = [
            {"$match": query},
            {"$addFields": {"score": {"$meta": "textScore"}}},
            {"$sort": {"score": -1}},
            {"$limit": limit},
        ]

        cursor = self._collection.aggregate(pipeline)
        docs = await cursor.to_list(length=limit)

        return [Message(**doc) for doc in docs]

    async def get_latest_user_message(self, session_id: str) -> Optional[Message]:
        """Get the latest user message in a session.

        Args:
            session_id: Session ID

        Returns:
            Latest user message or None
        """
        docs = await self.find_many(
            {"session_id": session_id, "role": "user"},
            sort=[("timestamp", -1)],
            limit=1,
        )

        if docs:
            return Message(**docs[0])
        return None
