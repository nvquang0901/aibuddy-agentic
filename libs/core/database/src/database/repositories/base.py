"""Base repository class."""

from typing import Optional, Dict, Any, List, TypeVar, Generic
from motor.motor_asyncio import AsyncIOMotorDatabase, AsyncIOMotorCollection
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class BaseRepository(Generic[T]):
    """Base repository with common CRUD operations."""

    collection_name: str = ""

    def __init__(self, db: AsyncIOMotorDatabase):
        """Initialize repository with database reference.

        Args:
            db: Motor database instance
        """
        self._db = db
        self._collection: AsyncIOMotorCollection = db[self.collection_name]

    @property
    def collection(self) -> AsyncIOMotorCollection:
        """Get collection reference."""
        return self._collection

    async def find_one(
        self,
        filter_dict: Dict[str, Any],
        projection: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict]:
        """Find single document.

        Args:
            filter_dict: Query filter
            projection: Fields to include/exclude

        Returns:
            Document dict or None
        """
        return await self._collection.find_one(filter_dict, projection)

    async def find_by_id(self, id: str) -> Optional[Dict]:
        """Find document by ID.

        Args:
            id: Document ID

        Returns:
            Document dict or None
        """
        return await self.find_one({"_id": id})

    async def find_many(
        self,
        filter_dict: Dict[str, Any],
        projection: Optional[Dict[str, Any]] = None,
        sort: Optional[List[tuple]] = None,
        limit: int = 0,
        skip: int = 0,
    ) -> List[Dict]:
        """Find multiple documents.

        Args:
            filter_dict: Query filter
            projection: Fields to include/exclude
            sort: Sort order as list of (field, direction) tuples
            limit: Maximum documents to return
            skip: Documents to skip

        Returns:
            List of document dicts
        """
        cursor = self._collection.find(filter_dict, projection)

        if sort:
            cursor = cursor.sort(sort)
        if skip:
            cursor = cursor.skip(skip)
        if limit:
            cursor = cursor.limit(limit)

        return await cursor.to_list(length=limit if limit else None)

    async def insert_one(self, document: Dict[str, Any]) -> str:
        """Insert single document.

        Args:
            document: Document to insert

        Returns:
            Inserted document ID
        """
        result = await self._collection.insert_one(document)
        return str(result.inserted_id)

    async def update_one(
        self,
        filter_dict: Dict[str, Any],
        update_dict: Dict[str, Any],
        upsert: bool = False,
    ) -> bool:
        """Update single document.

        Args:
            filter_dict: Query filter
            update_dict: Update operations
            upsert: Create if not exists

        Returns:
            True if document was modified
        """
        result = await self._collection.update_one(
            filter_dict, update_dict, upsert=upsert
        )
        return result.modified_count > 0 or result.upserted_id is not None

    async def delete_one(self, filter_dict: Dict[str, Any]) -> bool:
        """Delete single document.

        Args:
            filter_dict: Query filter

        Returns:
            True if document was deleted
        """
        result = await self._collection.delete_one(filter_dict)
        return result.deleted_count > 0

    async def delete_many(self, filter_dict: Dict[str, Any]) -> int:
        """Delete multiple documents.

        Args:
            filter_dict: Query filter

        Returns:
            Number of deleted documents
        """
        result = await self._collection.delete_many(filter_dict)
        return result.deleted_count

    async def count(self, filter_dict: Optional[Dict[str, Any]] = None) -> int:
        """Count documents.

        Args:
            filter_dict: Optional query filter

        Returns:
            Document count
        """
        return await self._collection.count_documents(filter_dict or {})
