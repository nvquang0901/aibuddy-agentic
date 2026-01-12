"""Conversation repository."""

from datetime import datetime
from typing import Optional, List

from database.repositories.base import BaseRepository
from database.models import Conversation, MessageRecord


class ConversationRepository(BaseRepository[Conversation]):
    """Repository for conversation operations."""

    collection_name = "conversations"

    async def get_or_create_conversation(
        self,
        session_id: str,
        metadata: Optional[dict] = None,
    ) -> Conversation:
        """Get existing or create new conversation for session.

        Args:
            session_id: Session ID
            metadata: Optional metadata for new conversation

        Returns:
            Conversation instance
        """
        # Try to find existing
        doc = await self.find_one({"session_id": session_id})

        if doc:
            return Conversation(**doc)

        # Create new
        conversation = Conversation(
            session_id=session_id,
            metadata=metadata or {},
        )

        await self.insert_one(conversation.model_dump(by_alias=True))
        return conversation

    async def get_conversation(
        self,
        conversation_id: str,
    ) -> Optional[Conversation]:
        """Get conversation by ID.

        Args:
            conversation_id: Conversation ID

        Returns:
            Conversation if found
        """
        doc = await self.find_by_id(conversation_id)
        if doc:
            return Conversation(**doc)
        return None

    async def get_conversation_by_session(
        self,
        session_id: str,
    ) -> Optional[Conversation]:
        """Get conversation by session ID.

        Args:
            session_id: Session ID

        Returns:
            Conversation if found
        """
        doc = await self.find_one({"session_id": session_id})
        if doc:
            return Conversation(**doc)
        return None

    async def add_message(
        self,
        conversation_id: str,
        message: MessageRecord,
    ) -> bool:
        """Add message to conversation.

        Args:
            conversation_id: Conversation ID
            message: Message to add

        Returns:
            True if message was added
        """
        return await self.update_one(
            {"_id": conversation_id},
            {
                "$push": {"messages": message.model_dump()},
                "$set": {"updated_at": datetime.utcnow()},
                "$inc": {"total_tokens": message.tokens},
            }
        )

    async def add_messages(
        self,
        conversation_id: str,
        messages: List[MessageRecord],
    ) -> bool:
        """Add multiple messages to conversation.

        Args:
            conversation_id: Conversation ID
            messages: Messages to add

        Returns:
            True if messages were added
        """
        total_tokens = sum(m.tokens for m in messages)

        return await self.update_one(
            {"_id": conversation_id},
            {
                "$push": {
                    "messages": {
                        "$each": [m.model_dump() for m in messages]
                    }
                },
                "$set": {"updated_at": datetime.utcnow()},
                "$inc": {"total_tokens": total_tokens},
            }
        )

    async def get_recent_messages(
        self,
        conversation_id: str,
        limit: int = 20,
    ) -> List[MessageRecord]:
        """Get recent messages from conversation.

        Args:
            conversation_id: Conversation ID
            limit: Number of messages to retrieve

        Returns:
            List of recent messages
        """
        doc = await self._collection.find_one(
            {"_id": conversation_id},
            {"messages": {"$slice": -limit}}
        )

        if not doc or "messages" not in doc:
            return []

        return [MessageRecord(**m) for m in doc["messages"]]

    async def get_all_messages(
        self,
        conversation_id: str,
    ) -> List[MessageRecord]:
        """Get all messages from conversation.

        Args:
            conversation_id: Conversation ID

        Returns:
            List of all messages
        """
        doc = await self.find_by_id(conversation_id)

        if not doc or "messages" not in doc:
            return []

        return [MessageRecord(**m) for m in doc["messages"]]

    async def search_messages(
        self,
        query: str,
        session_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[dict]:
        """Search messages using text index.

        Args:
            query: Search query
            session_id: Optional session filter
            limit: Maximum results

        Returns:
            List of matching messages with conversation context
        """
        filter_dict = {"$text": {"$search": query}}
        if session_id:
            filter_dict["session_id"] = session_id

        cursor = self._collection.find(
            filter_dict,
            {"score": {"$meta": "textScore"}, "messages": 1, "session_id": 1}
        ).sort([("score", {"$meta": "textScore"})]).limit(limit)

        results = []
        async for doc in cursor:
            results.append({
                "conversation_id": doc["_id"],
                "session_id": doc.get("session_id"),
                "score": doc.get("score", 0),
                "messages": doc.get("messages", [])[-5:],  # Last 5 messages
            })

        return results

    async def update_summary(
        self,
        conversation_id: str,
        summary: str,
    ) -> bool:
        """Update conversation summary (for context truncation).

        Args:
            conversation_id: Conversation ID
            summary: Summary text

        Returns:
            True if updated
        """
        return await self.update_one(
            {"_id": conversation_id},
            {
                "$set": {
                    "summary": summary,
                    "last_truncated_at": datetime.utcnow(),
                    "updated_at": datetime.utcnow(),
                },
                "$inc": {"truncation_count": 1},
            }
        )

    async def get_summary(
        self,
        conversation_id: str,
    ) -> Optional[str]:
        """Get conversation summary.

        Args:
            conversation_id: Conversation ID

        Returns:
            Summary string if exists
        """
        doc = await self._collection.find_one(
            {"_id": conversation_id},
            {"summary": 1}
        )

        if doc:
            return doc.get("summary")
        return None

    async def get_conversations_by_session(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[Conversation]:
        """Get all conversations for a session.

        Args:
            session_id: Session ID
            limit: Maximum conversations

        Returns:
            List of conversations
        """
        docs = await self.find_many(
            {"session_id": session_id},
            sort=[("updated_at", -1)],
            limit=limit,
        )
        return [Conversation(**doc) for doc in docs]
