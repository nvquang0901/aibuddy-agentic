"""
Relationship Extractor Module

Entity linking, relation classification, and semantic relation extraction.
"""

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any
from uuid import uuid4

import numpy as np
import structlog

from .models import (
    Entity,
    EntityLink,
    EntityMention,
    EntityType,
    RelationCategory,
    RelationMention,
    RelationType,
    SemanticTriple,
)

logger = structlog.get_logger()


# ============================================================
# Entity Recognition
# ============================================================


class EntityRecognizer(ABC):
    """Abstract base class for entity recognition."""

    @abstractmethod
    def recognize(self, text: str) -> list[EntityMention]:
        """Recognize entities in text."""
        pass


class PatternEntityRecognizer(EntityRecognizer):
    """Pattern-based entity recognition."""

    PATTERNS = {
        EntityType.PERSON: [
            r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",  # Simple name pattern
            r"\b(?:Mr|Mrs|Ms|Dr|Prof)\. [A-Z][a-z]+\b",
        ],
        EntityType.ORGANIZATION: [
            r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)* (?:Inc|Corp|LLC|Ltd|Company|Organization)\b",
            r"\b[A-Z]{2,}\b",  # Acronyms
        ],
        EntityType.LOCATION: [
            r"\b(?:in|at|from|to) ([A-Z][a-z]+(?:, [A-Z][a-z]+)?)\b",
        ],
        EntityType.TECHNOLOGY: [
            r"\b(?:Python|Java|JavaScript|TypeScript|React|Vue|Angular|Docker|Kubernetes|AWS|Azure|GCP)\b",
        ],
        EntityType.PRODUCT: [
            r"\b[A-Z][a-z]+ (?:Pro|Plus|Premium|Enterprise|Studio|Platform)\b",
        ],
    }

    def __init__(self):
        self._compiled_patterns: dict[EntityType, list] = {}
        for entity_type, patterns in self.PATTERNS.items():
            self._compiled_patterns[entity_type] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def recognize(self, text: str) -> list[EntityMention]:
        """Recognize entities using patterns."""
        mentions = []
        seen_spans = set()

        for entity_type, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    start, end = match.span()

                    # Skip overlapping mentions
                    span_key = (start, end)
                    if span_key in seen_spans:
                        continue
                    seen_spans.add(span_key)

                    # Get matched text
                    matched_text = match.group(0)
                    if match.lastindex:
                        matched_text = match.group(1)

                    mention = EntityMention(
                        mention_id=str(uuid4()),
                        text=matched_text,
                        entity_type=entity_type,
                        start_offset=start,
                        end_offset=end,
                        context=text[max(0, start - 50):min(len(text), end + 50)],
                    )
                    mentions.append(mention)

        # Sort by position
        mentions.sort(key=lambda m: m.start_offset)

        logger.debug("entities_recognized", count=len(mentions))
        return mentions


class NEREntityRecognizer(EntityRecognizer):
    """Named Entity Recognition using NLP library."""

    TYPE_MAPPING = {
        "PERSON": EntityType.PERSON,
        "ORG": EntityType.ORGANIZATION,
        "GPE": EntityType.LOCATION,
        "LOC": EntityType.LOCATION,
        "PRODUCT": EntityType.PRODUCT,
        "EVENT": EntityType.EVENT,
        "DATE": EntityType.CONCEPT,
        "TIME": EntityType.CONCEPT,
    }

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self._nlp = None

    def _load_model(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load(self.model_name)
            except ImportError:
                logger.warning("spacy_not_available")
                return None
            except OSError:
                logger.warning("spacy_model_not_found", model=self.model_name)
                return None
        return self._nlp

    def recognize(self, text: str) -> list[EntityMention]:
        """Recognize entities using NER."""
        nlp = self._load_model()
        if nlp is None:
            return []

        doc = nlp(text)
        mentions = []

        for ent in doc.ents:
            entity_type = self.TYPE_MAPPING.get(ent.label_, EntityType.CONCEPT)

            mention = EntityMention(
                mention_id=str(uuid4()),
                text=ent.text,
                entity_type=entity_type,
                start_offset=ent.start_char,
                end_offset=ent.end_char,
                confidence=0.9,  # spaCy doesn't provide confidence
                context=text[max(0, ent.start_char - 50):min(len(text), ent.end_char + 50)],
            )
            mentions.append(mention)

        return mentions


# ============================================================
# Entity Linking
# ============================================================


class EntityLinker:
    """Links entity mentions to a knowledge base."""

    def __init__(self, knowledge_base: dict[str, Entity] | None = None):
        self._kb = knowledge_base or {}
        self._name_index: dict[str, list[str]] = defaultdict(list)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Rebuild name index."""
        self._name_index.clear()
        for entity_id, entity in self._kb.items():
            normalized = self._normalize(entity.name)
            self._name_index[normalized].append(entity_id)

    def _normalize(self, text: str) -> str:
        """Normalize text for matching."""
        return text.lower().strip()

    def add_entity(self, entity: Entity) -> None:
        """Add entity to knowledge base."""
        self._kb[entity.entity_id] = entity
        normalized = self._normalize(entity.name)
        self._name_index[normalized].append(entity.entity_id)

    def link(
        self,
        mention: EntityMention,
        top_k: int = 5,
    ) -> EntityLink:
        """Link a mention to knowledge base entities."""
        normalized = self._normalize(mention.text)
        candidates: list[tuple[str, float]] = []

        # Exact match
        if normalized in self._name_index:
            for entity_id in self._name_index[normalized]:
                entity = self._kb.get(entity_id)
                if entity and (mention.entity_type is None or entity.entity_type == mention.entity_type):
                    candidates.append((entity_id, 1.0))

        # Fuzzy match
        for name, entity_ids in self._name_index.items():
            if name == normalized:
                continue

            similarity = self._calculate_similarity(normalized, name)
            if similarity > 0.5:
                for entity_id in entity_ids:
                    entity = self._kb.get(entity_id)
                    if entity and (mention.entity_type is None or entity.entity_type == mention.entity_type):
                        candidates.append((entity_id, similarity))

        # Sort and deduplicate
        candidates.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        unique_candidates = []
        for entity_id, score in candidates:
            if entity_id not in seen:
                seen.add(entity_id)
                unique_candidates.append((entity_id, score))
        candidates = unique_candidates[:top_k]

        # Create link
        best_entity_id = candidates[0][0] if candidates else None
        best_confidence = candidates[0][1] if candidates else 0.0

        return EntityLink(
            mention_id=mention.mention_id,
            entity_id=best_entity_id or "",
            confidence=best_confidence,
            candidates=candidates,
        )

    def _calculate_similarity(self, s1: str, s2: str) -> float:
        """Calculate string similarity."""
        if not s1 or not s2:
            return 0.0

        # Character-level Jaccard similarity
        set1 = set(s1)
        set2 = set(s2)

        intersection = len(set1 & set2)
        union = len(set1 | set2)

        return intersection / union if union > 0 else 0.0


# ============================================================
# Relation Extraction
# ============================================================


class RelationExtractor(ABC):
    """Abstract base class for relation extraction."""

    @abstractmethod
    def extract(
        self,
        text: str,
        mentions: list[EntityMention],
    ) -> list[RelationMention]:
        """Extract relations between entity mentions."""
        pass


class PatternRelationExtractor(RelationExtractor):
    """Pattern-based relation extraction."""

    PATTERNS = {
        (RelationType.WORKS_FOR, RelationCategory.ASSOCIATIVE): [
            r"(.+?) works for (.+)",
            r"(.+?) is employed by (.+)",
            r"(.+?) joined (.+)",
        ],
        (RelationType.LOCATED_IN, RelationCategory.SPATIAL): [
            r"(.+?) is located in (.+)",
            r"(.+?) is based in (.+)",
            r"(.+?) headquarters in (.+)",
        ],
        (RelationType.CREATED_BY, RelationCategory.CAUSAL): [
            r"(.+?) was created by (.+)",
            r"(.+?) was founded by (.+)",
            r"(.+?) was developed by (.+)",
        ],
        (RelationType.IS_A, RelationCategory.HIERARCHICAL): [
            r"(.+?) is a (?:type of |kind of )?(.+)",
            r"(.+?) is an? (.+)",
        ],
        (RelationType.PART_OF, RelationCategory.COMPOSITIONAL): [
            r"(.+?) is part of (.+)",
            r"(.+?) belongs to (.+)",
            r"(.+?) is a component of (.+)",
        ],
        (RelationType.USES, RelationCategory.FUNCTIONAL): [
            r"(.+?) uses (.+)",
            r"(.+?) utilizes (.+)",
            r"(.+?) relies on (.+)",
        ],
        (RelationType.CAUSES, RelationCategory.CAUSAL): [
            r"(.+?) causes (.+)",
            r"(.+?) leads to (.+)",
            r"(.+?) results in (.+)",
        ],
        (RelationType.PRECEDES, RelationCategory.TEMPORAL): [
            r"(.+?) precedes (.+)",
            r"(.+?) comes before (.+)",
            r"(.+?) followed by (.+)",
        ],
    }

    def __init__(self):
        self._compiled_patterns: dict[tuple, list] = {}
        for key, patterns in self.PATTERNS.items():
            self._compiled_patterns[key] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def extract(
        self,
        text: str,
        mentions: list[EntityMention],
    ) -> list[RelationMention]:
        """Extract relations using patterns."""
        relations = []
        mention_by_text = {m.text.lower(): m for m in mentions}

        for (rel_type, rel_category), patterns in self._compiled_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    subject_text = match.group(1).strip().lower()
                    object_text = match.group(2).strip().lower()

                    # Find matching mentions
                    subject_mention = mention_by_text.get(subject_text)
                    object_mention = mention_by_text.get(object_text)

                    # Try partial matching
                    if not subject_mention:
                        for mention_text, mention in mention_by_text.items():
                            if subject_text in mention_text or mention_text in subject_text:
                                subject_mention = mention
                                break

                    if not object_mention:
                        for mention_text, mention in mention_by_text.items():
                            if object_text in mention_text or mention_text in object_text:
                                object_mention = mention
                                break

                    if subject_mention and object_mention:
                        relation = RelationMention(
                            mention_id=str(uuid4()),
                            subject_mention_id=subject_mention.mention_id,
                            object_mention_id=object_mention.mention_id,
                            relation_type=rel_type,
                            relation_category=rel_category,
                            confidence=0.8,
                            evidence=match.group(0),
                        )
                        relations.append(relation)

        logger.debug("relations_extracted", count=len(relations))
        return relations


class DependencyRelationExtractor(RelationExtractor):
    """Dependency parsing-based relation extraction."""

    DEPENDENCY_PATTERNS = {
        RelationType.IS_A: ["nsubj", "attr"],
        RelationType.PART_OF: ["nsubj", "prep", "pobj"],
        RelationType.LOCATED_IN: ["nsubj", "prep", "pobj"],
    }

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self._nlp = None

    def _load_model(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load(self.model_name)
            except (ImportError, OSError):
                return None
        return self._nlp

    def extract(
        self,
        text: str,
        mentions: list[EntityMention],
    ) -> list[RelationMention]:
        """Extract relations using dependency parsing."""
        nlp = self._load_model()
        if nlp is None:
            return []

        doc = nlp(text)
        relations = []

        # Build mention index by character span
        mention_by_span: dict[tuple[int, int], EntityMention] = {}
        for mention in mentions:
            mention_by_span[(mention.start_offset, mention.end_offset)] = mention

        # Extract relations from dependencies
        for token in doc:
            if token.dep_ in ["nsubj", "nsubjpass"]:
                # Subject-verb-object pattern
                verb = token.head
                for child in verb.children:
                    if child.dep_ in ["dobj", "attr", "pobj"]:
                        # Find mentions
                        subj_mention = self._find_mention(
                            token.idx,
                            token.idx + len(token.text),
                            mention_by_span,
                        )
                        obj_mention = self._find_mention(
                            child.idx,
                            child.idx + len(child.text),
                            mention_by_span,
                        )

                        if subj_mention and obj_mention:
                            rel_type = self._infer_relation_type(verb.text)
                            relation = RelationMention(
                                mention_id=str(uuid4()),
                                subject_mention_id=subj_mention.mention_id,
                                object_mention_id=obj_mention.mention_id,
                                relation_type=rel_type,
                                relation_category=RelationCategory.ASSOCIATIVE,
                                confidence=0.7,
                                evidence=f"{token.text} {verb.text} {child.text}",
                            )
                            relations.append(relation)

        return relations

    def _find_mention(
        self,
        start: int,
        end: int,
        mention_by_span: dict[tuple[int, int], EntityMention],
    ) -> EntityMention | None:
        """Find mention containing the span."""
        for (m_start, m_end), mention in mention_by_span.items():
            if m_start <= start and end <= m_end:
                return mention
        return None

    def _infer_relation_type(self, verb: str) -> RelationType:
        """Infer relation type from verb."""
        verb_lower = verb.lower()

        if verb_lower in ["is", "are", "was", "were", "be"]:
            return RelationType.IS_A
        elif verb_lower in ["has", "have", "had", "contains", "includes"]:
            return RelationType.CONTAINS
        elif verb_lower in ["uses", "utilizes", "employs"]:
            return RelationType.USES
        elif verb_lower in ["creates", "makes", "produces"]:
            return RelationType.CREATED_BY
        elif verb_lower in ["causes", "leads", "results"]:
            return RelationType.CAUSES

        return RelationType.RELATED_TO


# ============================================================
# Triple Extraction
# ============================================================


class TripleExtractor:
    """Extracts semantic triples (subject, predicate, object)."""

    def __init__(
        self,
        entity_recognizer: EntityRecognizer | None = None,
        relation_extractor: RelationExtractor | None = None,
    ):
        self.entity_recognizer = entity_recognizer or PatternEntityRecognizer()
        self.relation_extractor = relation_extractor or PatternRelationExtractor()

    def extract(self, text: str) -> list[SemanticTriple]:
        """Extract semantic triples from text."""
        # Recognize entities
        mentions = self.entity_recognizer.recognize(text)

        # Build mention lookup
        mention_lookup = {m.mention_id: m for m in mentions}

        # Extract relations
        relations = self.relation_extractor.extract(text, mentions)

        # Convert to triples
        triples = []
        for relation in relations:
            subject_mention = mention_lookup.get(relation.subject_mention_id)
            object_mention = mention_lookup.get(relation.object_mention_id)

            if subject_mention and object_mention:
                triple = SemanticTriple(
                    triple_id=str(uuid4()),
                    subject=subject_mention.text,
                    predicate=relation.relation_type.value,
                    object=object_mention.text,
                    subject_type=subject_mention.entity_type,
                    object_type=object_mention.entity_type,
                    confidence=relation.confidence,
                    source=text[:100],
                )
                triples.append(triple)

        logger.debug("triples_extracted", count=len(triples))
        return triples


# ============================================================
# Relationship Extraction Engine
# ============================================================


class RelationshipExtractionEngine:
    """Main engine for relationship extraction."""

    def __init__(self):
        self.pattern_recognizer = PatternEntityRecognizer()
        self.pattern_extractor = PatternRelationExtractor()
        self.triple_extractor = TripleExtractor()
        self.entity_linker = EntityLinker()

        # Try to use NER if available
        self.ner_recognizer = NEREntityRecognizer()

    def extract_entities(
        self,
        text: str,
        use_ner: bool = True,
    ) -> list[EntityMention]:
        """Extract entities from text."""
        if use_ner:
            mentions = self.ner_recognizer.recognize(text)
            if mentions:
                return mentions

        return self.pattern_recognizer.recognize(text)

    def extract_relations(
        self,
        text: str,
        mentions: list[EntityMention] | None = None,
    ) -> list[RelationMention]:
        """Extract relations from text."""
        if mentions is None:
            mentions = self.extract_entities(text)

        return self.pattern_extractor.extract(text, mentions)

    def extract_triples(self, text: str) -> list[SemanticTriple]:
        """Extract semantic triples from text."""
        return self.triple_extractor.extract(text)

    def link_entities(
        self,
        mentions: list[EntityMention],
    ) -> dict[str, EntityLink]:
        """Link entity mentions to knowledge base."""
        links = {}
        for mention in mentions:
            link = self.entity_linker.link(mention)
            links[mention.mention_id] = link
        return links

    def add_to_knowledge_base(self, entity: Entity) -> None:
        """Add entity to knowledge base for linking."""
        self.entity_linker.add_entity(entity)

    def process_document(
        self,
        text: str,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Process a document and extract all relationships."""
        document_id = document_id or str(uuid4())

        # Extract entities
        mentions = self.extract_entities(text)

        # Link entities
        links = self.link_entities(mentions)

        # Extract relations
        relations = self.extract_relations(text, mentions)

        # Extract triples
        triples = self.extract_triples(text)

        return {
            "document_id": document_id,
            "entities": mentions,
            "links": links,
            "relations": relations,
            "triples": triples,
            "stats": {
                "entity_count": len(mentions),
                "relation_count": len(relations),
                "triple_count": len(triples),
            },
        }

    def process_documents(
        self,
        texts: list[str],
    ) -> list[dict[str, Any]]:
        """Process multiple documents."""
        results = []
        for i, text in enumerate(texts):
            result = self.process_document(text, document_id=f"doc_{i}")
            results.append(result)
        return results


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_engine: RelationshipExtractionEngine | None = None


def get_relationship_extractor() -> RelationshipExtractionEngine:
    """Get the default relationship extraction engine."""
    global _default_engine
    if _default_engine is None:
        _default_engine = RelationshipExtractionEngine()
    return _default_engine


def extract_entities(text: str) -> list[EntityMention]:
    """Extract entities from text."""
    return get_relationship_extractor().extract_entities(text)


def extract_relations(text: str) -> list[RelationMention]:
    """Extract relations from text."""
    return get_relationship_extractor().extract_relations(text)


def extract_triples(text: str) -> list[SemanticTriple]:
    """Extract semantic triples from text."""
    return get_relationship_extractor().extract_triples(text)
