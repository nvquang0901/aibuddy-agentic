"""
Knowledge Graph Module

Entity linking, relationship extraction, graph traversal, and queries.
"""

from abc import ABC, abstractmethod
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Callable, Iterator
from uuid import uuid4

import numpy as np
import structlog

from .models import (
    Entity,
    EntityType,
    GraphPath,
    GraphQuery,
    Relationship,
    RelationType,
    TraversalOrder,
)

logger = structlog.get_logger()


# ============================================================
# Graph Storage
# ============================================================


class GraphStorage(ABC):
    """Abstract base class for graph storage backends."""

    @abstractmethod
    def add_entity(self, entity: Entity) -> None:
        """Add an entity to the graph."""
        pass

    @abstractmethod
    def get_entity(self, entity_id: str) -> Entity | None:
        """Get an entity by ID."""
        pass

    @abstractmethod
    def add_relationship(self, relationship: Relationship) -> None:
        """Add a relationship to the graph."""
        pass

    @abstractmethod
    def get_relationships(
        self,
        entity_id: str,
        outgoing: bool = True,
    ) -> list[Relationship]:
        """Get relationships for an entity."""
        pass

    @abstractmethod
    def query_entities(
        self,
        entity_type: EntityType | None = None,
        limit: int = 100,
    ) -> list[Entity]:
        """Query entities by type."""
        pass


class InMemoryGraphStorage(GraphStorage):
    """In-memory graph storage implementation."""

    def __init__(self):
        self._entities: dict[str, Entity] = {}
        self._relationships: dict[str, Relationship] = {}
        self._outgoing: dict[str, list[str]] = defaultdict(list)
        self._incoming: dict[str, list[str]] = defaultdict(list)

    def add_entity(self, entity: Entity) -> None:
        self._entities[entity.entity_id] = entity

    def get_entity(self, entity_id: str) -> Entity | None:
        return self._entities.get(entity_id)

    def remove_entity(self, entity_id: str) -> bool:
        if entity_id not in self._entities:
            return False

        # Remove related relationships
        for rel_id in self._outgoing.get(entity_id, []):
            self._relationships.pop(rel_id, None)
        for rel_id in self._incoming.get(entity_id, []):
            self._relationships.pop(rel_id, None)

        self._outgoing.pop(entity_id, None)
        self._incoming.pop(entity_id, None)
        self._entities.pop(entity_id)
        return True

    def add_relationship(self, relationship: Relationship) -> None:
        self._relationships[relationship.relationship_id] = relationship
        self._outgoing[relationship.source_id].append(relationship.relationship_id)
        self._incoming[relationship.target_id].append(relationship.relationship_id)

        if relationship.bidirectional:
            self._outgoing[relationship.target_id].append(relationship.relationship_id)
            self._incoming[relationship.source_id].append(relationship.relationship_id)

    def get_relationship(self, relationship_id: str) -> Relationship | None:
        return self._relationships.get(relationship_id)

    def get_relationships(
        self,
        entity_id: str,
        outgoing: bool = True,
    ) -> list[Relationship]:
        rel_ids = self._outgoing.get(entity_id, []) if outgoing else self._incoming.get(entity_id, [])
        return [self._relationships[rid] for rid in rel_ids if rid in self._relationships]

    def query_entities(
        self,
        entity_type: EntityType | None = None,
        limit: int = 100,
    ) -> list[Entity]:
        entities = list(self._entities.values())
        if entity_type:
            entities = [e for e in entities if e.entity_type == entity_type]
        return entities[:limit]

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())

    def get_all_relationships(self) -> list[Relationship]:
        return list(self._relationships.values())

    def entity_count(self) -> int:
        return len(self._entities)

    def relationship_count(self) -> int:
        return len(self._relationships)


# ============================================================
# Graph Traversal
# ============================================================


class GraphTraversal:
    """Graph traversal algorithms."""

    def __init__(self, storage: GraphStorage):
        self.storage = storage

    def bfs(
        self,
        start_id: str,
        max_depth: int = 3,
        filter_fn: Callable[[Entity], bool] | None = None,
    ) -> Iterator[tuple[Entity, int]]:
        """Breadth-first search traversal."""
        visited = set()
        queue = deque([(start_id, 0)])

        while queue:
            entity_id, depth = queue.popleft()

            if entity_id in visited or depth > max_depth:
                continue

            visited.add(entity_id)
            entity = self.storage.get_entity(entity_id)

            if entity is None:
                continue

            if filter_fn is None or filter_fn(entity):
                yield entity, depth

            if depth < max_depth:
                for rel in self.storage.get_relationships(entity_id, outgoing=True):
                    if rel.target_id not in visited:
                        queue.append((rel.target_id, depth + 1))

    def dfs(
        self,
        start_id: str,
        max_depth: int = 3,
        filter_fn: Callable[[Entity], bool] | None = None,
    ) -> Iterator[tuple[Entity, int]]:
        """Depth-first search traversal."""
        visited = set()
        stack = [(start_id, 0)]

        while stack:
            entity_id, depth = stack.pop()

            if entity_id in visited or depth > max_depth:
                continue

            visited.add(entity_id)
            entity = self.storage.get_entity(entity_id)

            if entity is None:
                continue

            if filter_fn is None or filter_fn(entity):
                yield entity, depth

            if depth < max_depth:
                for rel in self.storage.get_relationships(entity_id, outgoing=True):
                    if rel.target_id not in visited:
                        stack.append((rel.target_id, depth + 1))

    def find_path(
        self,
        start_id: str,
        end_id: str,
        max_depth: int = 5,
    ) -> GraphPath | None:
        """Find shortest path between two entities."""
        if start_id == end_id:
            entity = self.storage.get_entity(start_id)
            if entity:
                return GraphPath(entities=[entity], relationships=[], length=0)
            return None

        visited = {start_id}
        queue = deque([(start_id, [], [])])

        while queue:
            current_id, path_entities, path_rels = queue.popleft()

            if len(path_entities) >= max_depth:
                continue

            for rel in self.storage.get_relationships(current_id, outgoing=True):
                next_id = rel.target_id

                if next_id in visited:
                    continue

                visited.add(next_id)
                next_entity = self.storage.get_entity(next_id)

                if next_entity is None:
                    continue

                new_path_entities = path_entities + [next_entity]
                new_path_rels = path_rels + [rel]

                if next_id == end_id:
                    start_entity = self.storage.get_entity(start_id)
                    all_entities = [start_entity] + new_path_entities if start_entity else new_path_entities
                    total_weight = sum(r.weight for r in new_path_rels)

                    return GraphPath(
                        entities=all_entities,
                        relationships=new_path_rels,
                        total_weight=total_weight,
                        length=len(new_path_rels),
                    )

                queue.append((next_id, new_path_entities, new_path_rels))

        return None

    def find_all_paths(
        self,
        start_id: str,
        end_id: str,
        max_depth: int = 5,
        max_paths: int = 10,
    ) -> list[GraphPath]:
        """Find all paths between two entities."""
        paths = []

        def dfs_paths(current_id: str, visited: set, path_entities: list, path_rels: list):
            if len(paths) >= max_paths:
                return
            if len(path_entities) > max_depth:
                return

            if current_id == end_id:
                total_weight = sum(r.weight for r in path_rels)
                paths.append(GraphPath(
                    entities=path_entities.copy(),
                    relationships=path_rels.copy(),
                    total_weight=total_weight,
                    length=len(path_rels),
                ))
                return

            for rel in self.storage.get_relationships(current_id, outgoing=True):
                next_id = rel.target_id
                if next_id not in visited:
                    next_entity = self.storage.get_entity(next_id)
                    if next_entity:
                        visited.add(next_id)
                        path_entities.append(next_entity)
                        path_rels.append(rel)
                        dfs_paths(next_id, visited, path_entities, path_rels)
                        path_entities.pop()
                        path_rels.pop()
                        visited.remove(next_id)

        start_entity = self.storage.get_entity(start_id)
        if start_entity:
            dfs_paths(start_id, {start_id}, [start_entity], [])

        return paths

    def get_neighbors(
        self,
        entity_id: str,
        relation_types: list[RelationType] | None = None,
        max_depth: int = 1,
    ) -> list[Entity]:
        """Get neighboring entities."""
        neighbors = []
        visited = {entity_id}

        for entity, depth in self.bfs(entity_id, max_depth=max_depth):
            if entity.entity_id != entity_id:
                neighbors.append(entity)

        if relation_types:
            # Filter by relationship type
            filtered = []
            for neighbor in neighbors:
                rels = self.storage.get_relationships(entity_id, outgoing=True)
                for rel in rels:
                    if rel.target_id == neighbor.entity_id and rel.relation_type in relation_types:
                        filtered.append(neighbor)
                        break
            return filtered

        return neighbors

    def get_subgraph(
        self,
        center_id: str,
        max_depth: int = 2,
    ) -> tuple[list[Entity], list[Relationship]]:
        """Get subgraph around an entity."""
        entities = []
        relationships = []
        entity_ids = set()

        for entity, _ in self.bfs(center_id, max_depth=max_depth):
            entities.append(entity)
            entity_ids.add(entity.entity_id)

        # Get relationships between collected entities
        for entity_id in entity_ids:
            for rel in self.storage.get_relationships(entity_id, outgoing=True):
                if rel.target_id in entity_ids:
                    relationships.append(rel)

        return entities, relationships


# ============================================================
# Entity Linker
# ============================================================


class EntityLinker:
    """Links entity mentions to knowledge base entities."""

    def __init__(self, storage: GraphStorage):
        self.storage = storage
        self._name_index: dict[str, list[str]] = defaultdict(list)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Rebuild the name index."""
        self._name_index.clear()
        for entity in self.storage.get_all_entities():
            normalized = self._normalize(entity.name)
            self._name_index[normalized].append(entity.entity_id)

    def _normalize(self, text: str) -> str:
        """Normalize text for matching."""
        return text.lower().strip()

    def link(
        self,
        mention: str,
        context: str | None = None,
        entity_type: EntityType | None = None,
        top_k: int = 5,
    ) -> list[tuple[Entity, float]]:
        """Link a mention to candidate entities."""
        normalized = self._normalize(mention)
        candidates = []

        # Exact match
        if normalized in self._name_index:
            for entity_id in self._name_index[normalized]:
                entity = self.storage.get_entity(entity_id)
                if entity:
                    if entity_type is None or entity.entity_type == entity_type:
                        candidates.append((entity, 1.0))

        # Partial match
        for name, entity_ids in self._name_index.items():
            if normalized in name or name in normalized:
                for entity_id in entity_ids:
                    if any(c[0].entity_id == entity_id for c in candidates):
                        continue
                    entity = self.storage.get_entity(entity_id)
                    if entity:
                        if entity_type is None or entity.entity_type == entity_type:
                            # Calculate similarity
                            similarity = self._string_similarity(normalized, name)
                            candidates.append((entity, similarity))

        # Sort by score
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def _string_similarity(self, s1: str, s2: str) -> float:
        """Calculate string similarity using Jaccard index on character n-grams."""
        if not s1 or not s2:
            return 0.0

        n = 2  # bigrams
        ngrams1 = set(s1[i:i + n] for i in range(len(s1) - n + 1))
        ngrams2 = set(s2[i:i + n] for i in range(len(s2) - n + 1))

        if not ngrams1 or not ngrams2:
            return 0.0

        intersection = len(ngrams1 & ngrams2)
        union = len(ngrams1 | ngrams2)

        return intersection / union if union > 0 else 0.0

    def add_entity(self, entity: Entity) -> None:
        """Add entity to linker index."""
        normalized = self._normalize(entity.name)
        self._name_index[normalized].append(entity.entity_id)


# ============================================================
# Relationship Extractor (Basic)
# ============================================================


class BasicRelationshipExtractor:
    """Extracts relationships from text using patterns."""

    PATTERNS = {
        RelationType.IS_A: [
            r"(.+?) is a (.+)",
            r"(.+?) is an (.+)",
            r"(.+?) are (.+)",
        ],
        RelationType.PART_OF: [
            r"(.+?) is part of (.+)",
            r"(.+?) belongs to (.+)",
            r"(.+?) is a member of (.+)",
        ],
        RelationType.LOCATED_IN: [
            r"(.+?) is located in (.+)",
            r"(.+?) is in (.+)",
            r"(.+?) is at (.+)",
        ],
        RelationType.CREATED_BY: [
            r"(.+?) was created by (.+)",
            r"(.+?) was made by (.+)",
            r"(.+?) was developed by (.+)",
        ],
        RelationType.USES: [
            r"(.+?) uses (.+)",
            r"(.+?) utilizes (.+)",
            r"(.+?) employs (.+)",
        ],
        RelationType.CAUSES: [
            r"(.+?) causes (.+)",
            r"(.+?) leads to (.+)",
            r"(.+?) results in (.+)",
        ],
    }

    def __init__(self):
        import re
        self._compiled_patterns: dict[RelationType, list] = {}
        for rel_type, patterns in self.PATTERNS.items():
            self._compiled_patterns[rel_type] = [re.compile(p, re.IGNORECASE) for p in patterns]

    def extract(self, text: str) -> list[tuple[str, RelationType, str]]:
        """Extract relationships from text."""
        results = []

        for rel_type, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    subject = match.group(1).strip()
                    obj = match.group(2).strip()
                    if subject and obj:
                        results.append((subject, rel_type, obj))

        return results


# ============================================================
# Knowledge Graph
# ============================================================


class KnowledgeGraph:
    """Main knowledge graph class."""

    def __init__(self, storage: GraphStorage | None = None):
        self.storage = storage or InMemoryGraphStorage()
        self.traversal = GraphTraversal(self.storage)
        self.linker = EntityLinker(self.storage)
        self.relation_extractor = BasicRelationshipExtractor()

    def add_entity(
        self,
        name: str,
        entity_type: EntityType,
        description: str | None = None,
        properties: dict[str, Any] | None = None,
        entity_id: str | None = None,
    ) -> Entity:
        """Add an entity to the graph."""
        entity = Entity(
            entity_id=entity_id or str(uuid4()),
            name=name,
            entity_type=entity_type,
            description=description,
            properties=properties or {},
        )
        self.storage.add_entity(entity)
        self.linker.add_entity(entity)

        logger.debug("entity_added", entity_id=entity.entity_id, name=name)
        return entity

    def get_entity(self, entity_id: str) -> Entity | None:
        """Get an entity by ID."""
        return self.storage.get_entity(entity_id)

    def find_entity(
        self,
        name: str,
        entity_type: EntityType | None = None,
    ) -> Entity | None:
        """Find entity by name."""
        candidates = self.linker.link(name, entity_type=entity_type, top_k=1)
        return candidates[0][0] if candidates else None

    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relation_type: RelationType,
        weight: float = 1.0,
        confidence: float = 1.0,
        bidirectional: bool = False,
        properties: dict[str, Any] | None = None,
        relationship_id: str | None = None,
    ) -> Relationship:
        """Add a relationship between entities."""
        relationship = Relationship(
            relationship_id=relationship_id or str(uuid4()),
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            weight=weight,
            confidence=confidence,
            bidirectional=bidirectional,
            properties=properties or {},
        )
        self.storage.add_relationship(relationship)

        logger.debug(
            "relationship_added",
            source=source_id,
            target=target_id,
            type=relation_type.value,
        )
        return relationship

    def get_relationships(
        self,
        entity_id: str,
        outgoing: bool = True,
    ) -> list[Relationship]:
        """Get relationships for an entity."""
        return self.storage.get_relationships(entity_id, outgoing)

    def query(self, query: GraphQuery) -> list[Entity]:
        """Query the knowledge graph."""
        results = []

        if query.start_entity_id:
            # Traverse from start entity
            order = TraversalOrder.BFS  # Default to BFS
            traversal_func = self.traversal.bfs if order == TraversalOrder.BFS else self.traversal.dfs

            def filter_fn(entity: Entity) -> bool:
                if query.entity_types and entity.entity_type not in query.entity_types:
                    return False
                return True

            for entity, depth in traversal_func(
                query.start_entity_id,
                max_depth=query.max_depth,
                filter_fn=filter_fn,
            ):
                results.append(entity)
                if len(results) >= query.limit:
                    break
        else:
            # Query all entities
            for entity_type in (query.entity_types or [None]):
                entities = self.storage.query_entities(entity_type, query.limit)
                results.extend(entities)

        return results[:query.limit]

    def find_path(
        self,
        start_id: str,
        end_id: str,
        max_depth: int = 5,
    ) -> GraphPath | None:
        """Find shortest path between entities."""
        return self.traversal.find_path(start_id, end_id, max_depth)

    def get_neighbors(
        self,
        entity_id: str,
        relation_types: list[RelationType] | None = None,
        max_depth: int = 1,
    ) -> list[Entity]:
        """Get neighboring entities."""
        return self.traversal.get_neighbors(entity_id, relation_types, max_depth)

    def get_subgraph(
        self,
        center_id: str,
        max_depth: int = 2,
    ) -> tuple[list[Entity], list[Relationship]]:
        """Get subgraph around an entity."""
        return self.traversal.get_subgraph(center_id, max_depth)

    def extract_from_text(
        self,
        text: str,
        create_entities: bool = True,
    ) -> list[Relationship]:
        """Extract entities and relationships from text."""
        relations = self.relation_extractor.extract(text)
        created_relationships = []

        for subject, rel_type, obj in relations:
            # Link or create entities
            subject_entity = self.find_entity(subject)
            if not subject_entity and create_entities:
                subject_entity = self.add_entity(subject, EntityType.CONCEPT)

            obj_entity = self.find_entity(obj)
            if not obj_entity and create_entities:
                obj_entity = self.add_entity(obj, EntityType.CONCEPT)

            if subject_entity and obj_entity:
                rel = self.add_relationship(
                    subject_entity.entity_id,
                    obj_entity.entity_id,
                    rel_type,
                )
                created_relationships.append(rel)

        return created_relationships

    def get_stats(self) -> dict[str, Any]:
        """Get graph statistics."""
        entities = self.storage.get_all_entities()
        relationships = self.storage.get_all_relationships()

        entity_by_type = defaultdict(int)
        for e in entities:
            entity_by_type[e.entity_type.value] += 1

        rel_by_type = defaultdict(int)
        for r in relationships:
            rel_by_type[r.relation_type.value] += 1

        return {
            "entity_count": len(entities),
            "relationship_count": len(relationships),
            "entities_by_type": dict(entity_by_type),
            "relationships_by_type": dict(rel_by_type),
        }

    def merge_entity(
        self,
        source_id: str,
        target_id: str,
    ) -> Entity | None:
        """Merge two entities."""
        source = self.storage.get_entity(source_id)
        target = self.storage.get_entity(target_id)

        if not source or not target:
            return None

        # Merge properties
        merged_properties = {**source.properties, **target.properties}

        # Update target with merged data
        target.properties = merged_properties
        target.updated_at = datetime.now()

        # Redirect source relationships to target
        for rel in self.storage.get_relationships(source_id, outgoing=True):
            if rel.target_id != target_id:
                self.add_relationship(
                    target_id,
                    rel.target_id,
                    rel.relation_type,
                    rel.weight,
                    rel.confidence,
                )

        for rel in self.storage.get_relationships(source_id, outgoing=False):
            if rel.source_id != target_id:
                self.add_relationship(
                    rel.source_id,
                    target_id,
                    rel.relation_type,
                    rel.weight,
                    rel.confidence,
                )

        # Remove source
        if isinstance(self.storage, InMemoryGraphStorage):
            self.storage.remove_entity(source_id)

        return target


# ============================================================
# Graph Query Builder
# ============================================================


class QueryBuilder:
    """Builder for constructing graph queries."""

    def __init__(self):
        self._start_id: str | None = None
        self._entity_types: list[EntityType] = []
        self._relation_types: list[RelationType] = []
        self._max_depth: int = 3
        self._limit: int = 100
        self._min_confidence: float = 0.0

    def start_from(self, entity_id: str) -> "QueryBuilder":
        """Set starting entity."""
        self._start_id = entity_id
        return self

    def of_type(self, *entity_types: EntityType) -> "QueryBuilder":
        """Filter by entity types."""
        self._entity_types.extend(entity_types)
        return self

    def with_relation(self, *relation_types: RelationType) -> "QueryBuilder":
        """Filter by relation types."""
        self._relation_types.extend(relation_types)
        return self

    def max_depth(self, depth: int) -> "QueryBuilder":
        """Set maximum traversal depth."""
        self._max_depth = depth
        return self

    def limit(self, count: int) -> "QueryBuilder":
        """Set result limit."""
        self._limit = count
        return self

    def min_confidence(self, confidence: float) -> "QueryBuilder":
        """Set minimum confidence threshold."""
        self._min_confidence = confidence
        return self

    def build(self) -> GraphQuery:
        """Build the query."""
        return GraphQuery(
            start_entity_id=self._start_id,
            entity_types=self._entity_types if self._entity_types else None,
            relation_types=self._relation_types if self._relation_types else None,
            max_depth=self._max_depth,
            limit=self._limit,
            min_confidence=self._min_confidence,
        )


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_graph: KnowledgeGraph | None = None


def get_knowledge_graph() -> KnowledgeGraph:
    """Get the default knowledge graph instance."""
    global _default_graph
    if _default_graph is None:
        _default_graph = KnowledgeGraph()
    return _default_graph


def add_entity(
    name: str,
    entity_type: EntityType,
    description: str | None = None,
) -> Entity:
    """Add entity to default graph."""
    return get_knowledge_graph().add_entity(name, entity_type, description)


def add_relationship(
    source_id: str,
    target_id: str,
    relation_type: RelationType,
) -> Relationship:
    """Add relationship to default graph."""
    return get_knowledge_graph().add_relationship(source_id, target_id, relation_type)


def query_graph(query: GraphQuery) -> list[Entity]:
    """Query the default graph."""
    return get_knowledge_graph().query(query)
