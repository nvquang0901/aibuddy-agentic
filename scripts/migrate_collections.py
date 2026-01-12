#!/usr/bin/env python3
"""
Migration Script for AI Buddy Agentic
Migrates Qdrant collections from aibuddy-ai to ai-buddy-agentic

This script handles:
1. Collection schema migration (dense + sparse vectors)
2. Data migration with embedding recalculation
3. Index optimization
"""

import os
import sys
import argparse
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class MigrationConfig:
    """Configuration for collection migration"""
    source_host: str = "localhost"
    source_port: int = 6333
    target_host: str = "localhost"
    target_port: int = 6333
    collection_name: str = "knowledge_base"
    batch_size: int = 100
    dense_model: str = "bkai-foundation-models/vietnamese-bi-encoder"
    sparse_model: str = "Qdrant/bm25"
    vector_size: int = 768


def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import (
            VectorParams, SparseVectorParams, Distance,
            PointStruct, SparseVector
        )
        from sentence_transformers import SentenceTransformer
        from fastembed import SparseTextEmbedding
        logger.info("All dependencies are installed")
        return True
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Please install: pip install qdrant-client sentence-transformers fastembed")
        return False


def create_hybrid_collection(
    client,
    collection_name: str,
    vector_size: int = 768
):
    """Create a new collection with hybrid search support"""
    from qdrant_client.models import (
        VectorParams, SparseVectorParams, Distance
    )

    logger.info(f"Creating collection: {collection_name}")

    # Check if collection exists
    collections = client.get_collections().collections
    collection_names = [c.name for c in collections]

    if collection_name in collection_names:
        logger.warning(f"Collection {collection_name} already exists. Skipping creation.")
        return False

    # Create collection with dense and sparse vectors
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams()
        }
    )

    logger.info(f"Collection {collection_name} created successfully")
    return True


def migrate_collection(config: MigrationConfig, dry_run: bool = False):
    """Migrate collection data with hybrid vectors"""
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, SparseVector
    from sentence_transformers import SentenceTransformer
    from fastembed import SparseTextEmbedding

    logger.info("Starting collection migration...")

    # Initialize clients
    source_client = QdrantClient(host=config.source_host, port=config.source_port)
    target_client = QdrantClient(host=config.target_host, port=config.target_port)

    # Initialize embedding models
    logger.info(f"Loading dense model: {config.dense_model}")
    dense_model = SentenceTransformer(config.dense_model)

    logger.info(f"Loading sparse model: {config.sparse_model}")
    sparse_model = SparseTextEmbedding(model_name=config.sparse_model)

    # Create target collection if not exists
    create_hybrid_collection(
        target_client,
        config.collection_name,
        config.vector_size
    )

    # Get source collection info
    try:
        source_info = source_client.get_collection(config.collection_name)
        total_points = source_info.points_count
        logger.info(f"Source collection has {total_points} points")
    except Exception as e:
        logger.error(f"Source collection not found: {e}")
        return False

    if dry_run:
        logger.info("Dry run mode - no data will be migrated")
        return True

    # Migrate in batches
    offset = None
    migrated = 0

    while True:
        # Scroll through source collection
        records, next_offset = source_client.scroll(
            collection_name=config.collection_name,
            limit=config.batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False  # We'll recalculate vectors
        )

        if not records:
            break

        # Process batch
        points = []
        for record in records:
            text = record.payload.get("text", "") or record.payload.get("content", "")

            if not text:
                logger.warning(f"Point {record.id} has no text content, skipping")
                continue

            # Generate embeddings
            dense_vector = dense_model.encode(text).tolist()
            sparse_embeddings = list(sparse_model.embed([text]))[0]

            # Create point with hybrid vectors
            point = PointStruct(
                id=record.id if isinstance(record.id, int) else hash(record.id) % (2**63),
                vector={
                    "dense": dense_vector,
                    "sparse": SparseVector(
                        indices=sparse_embeddings.indices.tolist(),
                        values=sparse_embeddings.values.tolist()
                    )
                },
                payload=record.payload
            )
            points.append(point)

        # Upsert to target
        if points:
            target_client.upsert(
                collection_name=config.collection_name,
                points=points
            )
            migrated += len(points)
            logger.info(f"Migrated {migrated}/{total_points} points")

        offset = next_offset
        if offset is None:
            break

    logger.info(f"Migration complete! Total points migrated: {migrated}")
    return True


def create_sample_collection(config: MigrationConfig):
    """Create a sample collection with test data for development"""
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, SparseVector
    from sentence_transformers import SentenceTransformer
    from fastembed import SparseTextEmbedding

    logger.info("Creating sample collection with test data...")

    client = QdrantClient(host=config.target_host, port=config.target_port)

    # Create collection
    create_hybrid_collection(client, config.collection_name, config.vector_size)

    # Initialize models
    dense_model = SentenceTransformer(config.dense_model)
    sparse_model = SparseTextEmbedding(model_name=config.sparse_model)

    # Sample Vietnamese educational content
    sample_data = [
        {
            "id": 1,
            "text": "Toán học là một môn khoa học nghiên cứu về số, lượng, cấu trúc, không gian và sự thay đổi.",
            "subject": "math",
            "grade": 6,
            "topic": "introduction"
        },
        {
            "id": 2,
            "text": "Phương trình bậc hai có dạng ax² + bx + c = 0, trong đó a khác 0.",
            "subject": "math",
            "grade": 9,
            "topic": "quadratic_equations"
        },
        {
            "id": 3,
            "text": "Tiếng Việt là ngôn ngữ chính thức của Việt Nam, thuộc ngữ hệ Nam Á.",
            "subject": "vietnamese",
            "grade": 6,
            "topic": "introduction"
        },
        {
            "id": 4,
            "text": "Văn học Việt Nam có lịch sử phát triển lâu đời với nhiều thể loại phong phú.",
            "subject": "vietnamese",
            "grade": 9,
            "topic": "literature"
        },
        {
            "id": 5,
            "text": "Tiếng Anh là ngôn ngữ quốc tế được sử dụng rộng rãi trong giao tiếp và học thuật.",
            "subject": "english",
            "grade": 6,
            "topic": "introduction"
        }
    ]

    # Generate embeddings and insert
    points = []
    for item in sample_data:
        text = item["text"]

        # Generate embeddings
        dense_vector = dense_model.encode(text).tolist()
        sparse_embeddings = list(sparse_model.embed([text]))[0]

        point = PointStruct(
            id=item["id"],
            vector={
                "dense": dense_vector,
                "sparse": SparseVector(
                    indices=sparse_embeddings.indices.tolist(),
                    values=sparse_embeddings.values.tolist()
                )
            },
            payload={
                "text": text,
                "subject": item["subject"],
                "grade": item["grade"],
                "topic": item["topic"]
            }
        )
        points.append(point)

    # Upsert points
    client.upsert(
        collection_name=config.collection_name,
        points=points
    )

    logger.info(f"Sample collection created with {len(points)} points")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Migrate Qdrant collections for AI Buddy Agentic"
    )

    parser.add_argument(
        "--action",
        choices=["migrate", "create-sample", "check"],
        default="check",
        help="Action to perform"
    )

    parser.add_argument(
        "--source-host",
        default="localhost",
        help="Source Qdrant host"
    )

    parser.add_argument(
        "--source-port",
        type=int,
        default=6333,
        help="Source Qdrant port"
    )

    parser.add_argument(
        "--target-host",
        default="localhost",
        help="Target Qdrant host"
    )

    parser.add_argument(
        "--target-port",
        type=int,
        default=6333,
        help="Target Qdrant port"
    )

    parser.add_argument(
        "--collection",
        default="knowledge_base",
        help="Collection name"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for migration"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform dry run without actual migration"
    )

    args = parser.parse_args()

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Create config
    config = MigrationConfig(
        source_host=args.source_host,
        source_port=args.source_port,
        target_host=args.target_host,
        target_port=args.target_port,
        collection_name=args.collection,
        batch_size=args.batch_size
    )

    # Perform action
    if args.action == "check":
        logger.info("Dependency check passed!")
        logger.info(f"Ready to migrate collection: {config.collection_name}")

    elif args.action == "migrate":
        success = migrate_collection(config, dry_run=args.dry_run)
        sys.exit(0 if success else 1)

    elif args.action == "create-sample":
        success = create_sample_collection(config)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
