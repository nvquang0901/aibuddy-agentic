"""
Core Data Models for Exploration System

Defines all enums, base models, and data structures used across
the exploration package.
"""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ============================================================
# Knowledge Graph Enums & Models
# ============================================================


class EntityType(str, Enum):
    """Types of entities in knowledge graph."""

    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    CONCEPT = "concept"
    EVENT = "event"
    PRODUCT = "product"
    DOCUMENT = "document"
    TOPIC = "topic"
    SKILL = "skill"
    TECHNOLOGY = "technology"
    CUSTOM = "custom"


class RelationType(str, Enum):
    """Types of relationships between entities."""

    IS_A = "is_a"
    PART_OF = "part_of"
    RELATED_TO = "related_to"
    CAUSES = "causes"
    DEPENDS_ON = "depends_on"
    SIMILAR_TO = "similar_to"
    OPPOSITE_OF = "opposite_of"
    CREATED_BY = "created_by"
    LOCATED_IN = "located_in"
    WORKS_FOR = "works_for"
    KNOWS = "knows"
    USES = "uses"
    CONTAINS = "contains"
    PRECEDES = "precedes"
    FOLLOWS = "follows"
    CUSTOM = "custom"


class TraversalOrder(str, Enum):
    """Graph traversal order."""

    BFS = "bfs"
    DFS = "dfs"


class Entity(BaseModel):
    """An entity in the knowledge graph."""

    entity_id: str
    name: str
    entity_type: EntityType
    description: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def __hash__(self):
        return hash(self.entity_id)

    def __eq__(self, other):
        if isinstance(other, Entity):
            return self.entity_id == other.entity_id
        return False


class Relationship(BaseModel):
    """A relationship between two entities."""

    relationship_id: str
    source_id: str
    target_id: str
    relation_type: RelationType
    weight: float = 1.0
    confidence: float = 1.0
    properties: dict[str, Any] = Field(default_factory=dict)
    bidirectional: bool = False
    created_at: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphQuery(BaseModel):
    """Query for knowledge graph."""

    start_entity_id: str | None = None
    entity_types: list[EntityType] | None = None
    relation_types: list[RelationType] | None = None
    max_depth: int = 3
    limit: int = 100
    min_confidence: float = 0.0
    include_properties: bool = True


class GraphPath(BaseModel):
    """A path in the knowledge graph."""

    entities: list[Entity]
    relationships: list[Relationship]
    total_weight: float = 0.0
    length: int = 0


# ============================================================
# Topic Discovery Enums & Models
# ============================================================


class TopicModelType(str, Enum):
    """Types of topic models."""

    LDA = "lda"
    NMF = "nmf"
    LSA = "lsa"
    BERTOPIC = "bertopic"
    CUSTOM = "custom"


class Topic(BaseModel):
    """A discovered topic."""

    topic_id: str
    name: str | None = None
    keywords: list[str] = Field(default_factory=list)
    keyword_weights: dict[str, float] = Field(default_factory=dict)
    coherence_score: float = 0.0
    document_count: int = 0
    parent_topic_id: str | None = None
    child_topic_ids: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Concept(BaseModel):
    """An extracted concept."""

    concept_id: str
    name: str
    definition: str | None = None
    related_terms: list[str] = Field(default_factory=list)
    frequency: int = 0
    importance_score: float = 0.0
    source_documents: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TopicHierarchy(BaseModel):
    """Hierarchical topic structure."""

    root_topics: list[str] = Field(default_factory=list)
    topic_tree: dict[str, list[str]] = Field(default_factory=dict)
    depth: int = 0
    total_topics: int = 0


class DocumentTopicAssignment(BaseModel):
    """Topic assignment for a document."""

    document_id: str
    topic_distribution: dict[str, float] = Field(default_factory=dict)
    dominant_topic_id: str | None = None
    confidence: float = 0.0


# ============================================================
# Pattern Mining Enums & Models
# ============================================================


class PatternType(str, Enum):
    """Types of patterns."""

    FREQUENT = "frequent"
    SEQUENTIAL = "sequential"
    TEMPORAL = "temporal"
    ASSOCIATION = "association"
    ANOMALY = "anomaly"
    TREND = "trend"
    CYCLIC = "cyclic"


class AnomalyType(str, Enum):
    """Types of anomalies."""

    POINT = "point"
    CONTEXTUAL = "contextual"
    COLLECTIVE = "collective"


class TrendDirection(str, Enum):
    """Direction of trends."""

    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"
    CYCLIC = "cyclic"
    VOLATILE = "volatile"


class Pattern(BaseModel):
    """A discovered pattern."""

    pattern_id: str
    pattern_type: PatternType
    items: list[Any] = Field(default_factory=list)
    support: float = 0.0
    confidence: float = 0.0
    lift: float = 1.0
    occurrences: int = 0
    first_seen: datetime = Field(default_factory=datetime.now)
    last_seen: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Anomaly(BaseModel):
    """A detected anomaly."""

    anomaly_id: str
    anomaly_type: AnomalyType
    data_point: Any
    timestamp: datetime = Field(default_factory=datetime.now)
    severity: float = 0.0
    z_score: float | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Trend(BaseModel):
    """A detected trend."""

    trend_id: str
    direction: TrendDirection
    start_time: datetime
    end_time: datetime | None = None
    slope: float = 0.0
    r_squared: float = 0.0
    data_points: list[tuple[datetime, float]] = Field(default_factory=list)
    forecast: list[tuple[datetime, float]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AssociationRule(BaseModel):
    """An association rule."""

    rule_id: str
    antecedent: list[Any]
    consequent: list[Any]
    support: float = 0.0
    confidence: float = 0.0
    lift: float = 1.0
    conviction: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Autonomous Explorer Enums & Models
# ============================================================


class ExplorationStrategy(str, Enum):
    """Exploration strategies."""

    RANDOM = "random"
    CURIOSITY_DRIVEN = "curiosity_driven"
    REWARD_BASED = "reward_based"
    EPSILON_GREEDY = "epsilon_greedy"
    UCB = "ucb"  # Upper Confidence Bound
    THOMPSON_SAMPLING = "thompson_sampling"
    GOAL_DIRECTED = "goal_directed"


class StateType(str, Enum):
    """Types of states in exploration."""

    INITIAL = "initial"
    INTERMEDIATE = "intermediate"
    GOAL = "goal"
    DEAD_END = "dead_end"
    UNKNOWN = "unknown"


class State(BaseModel):
    """A state in the exploration space."""

    state_id: str
    state_type: StateType = StateType.UNKNOWN
    features: dict[str, Any] = Field(default_factory=dict)
    visit_count: int = 0
    total_reward: float = 0.0
    novelty_score: float = 1.0
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def average_reward(self) -> float:
        """Average reward from visiting this state."""
        return self.total_reward / self.visit_count if self.visit_count > 0 else 0.0


class Action(BaseModel):
    """An action in the exploration space."""

    action_id: str
    name: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    cost: float = 0.0
    expected_reward: float = 0.0
    execution_count: int = 0
    success_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        """Success rate of this action."""
        return self.success_count / self.execution_count if self.execution_count > 0 else 0.0


class Transition(BaseModel):
    """A transition between states."""

    from_state_id: str
    action_id: str
    to_state_id: str
    reward: float = 0.0
    probability: float = 1.0
    count: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)


class ExplorationPath(BaseModel):
    """A path through the exploration space."""

    path_id: str
    states: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    total_reward: float = 0.0
    length: int = 0
    start_time: datetime = Field(default_factory=datetime.now)
    end_time: datetime | None = None


# ============================================================
# Relationship Extractor Enums & Models
# ============================================================


class RelationCategory(str, Enum):
    """Categories of semantic relations."""

    HIERARCHICAL = "hierarchical"
    ASSOCIATIVE = "associative"
    CAUSAL = "causal"
    TEMPORAL = "temporal"
    SPATIAL = "spatial"
    COMPOSITIONAL = "compositional"
    FUNCTIONAL = "functional"


class EntityMention(BaseModel):
    """A mention of an entity in text."""

    mention_id: str
    text: str
    entity_id: str | None = None  # Linked entity
    entity_type: EntityType | None = None
    start_offset: int
    end_offset: int
    confidence: float = 1.0
    context: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RelationMention(BaseModel):
    """A mention of a relation in text."""

    mention_id: str
    subject_mention_id: str
    object_mention_id: str
    relation_type: RelationType
    relation_category: RelationCategory
    confidence: float = 1.0
    evidence: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityLink(BaseModel):
    """A link from mention to knowledge base entity."""

    mention_id: str
    entity_id: str
    confidence: float = 1.0
    candidates: list[tuple[str, float]] = Field(default_factory=list)
    disambiguation_method: str | None = None


class SemanticTriple(BaseModel):
    """A semantic triple (subject, predicate, object)."""

    triple_id: str
    subject: str
    predicate: str
    object: str
    subject_type: EntityType | None = None
    object_type: EntityType | None = None
    confidence: float = 1.0
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Hypothesis Engine Enums & Models
# ============================================================


class HypothesisStatus(str, Enum):
    """Status of a hypothesis."""

    PROPOSED = "proposed"
    TESTING = "testing"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


class ExperimentStatus(str, Enum):
    """Status of an experiment."""

    DESIGNED = "designed"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EvidenceType(str, Enum):
    """Types of evidence."""

    SUPPORTING = "supporting"
    CONTRADICTING = "contradicting"
    NEUTRAL = "neutral"


class Hypothesis(BaseModel):
    """A hypothesis to be tested."""

    hypothesis_id: str
    statement: str
    description: str | None = None
    status: HypothesisStatus = HypothesisStatus.PROPOSED
    confidence: float = 0.5
    prior_probability: float = 0.5
    posterior_probability: float | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    related_hypotheses: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    tested_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    """Evidence for or against a hypothesis."""

    evidence_id: str
    hypothesis_id: str
    evidence_type: EvidenceType
    description: str
    strength: float = 0.5  # 0-1
    source: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentDesign(BaseModel):
    """Design of an experiment."""

    experiment_id: str
    hypothesis_id: str
    name: str
    description: str | None = None
    variables: dict[str, Any] = Field(default_factory=dict)
    control_group: dict[str, Any] | None = None
    treatment_groups: list[dict[str, Any]] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    sample_size: int | None = None
    duration: int | None = None  # seconds
    status: ExperimentStatus = ExperimentStatus.DESIGNED
    created_at: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentResult(BaseModel):
    """Result of an experiment."""

    result_id: str
    experiment_id: str
    hypothesis_id: str
    success: bool
    p_value: float | None = None
    effect_size: float | None = None
    confidence_interval: tuple[float, float] | None = None
    metrics_results: dict[str, float] = Field(default_factory=dict)
    conclusion: str | None = None
    recommendations: list[str] = Field(default_factory=list)
    completed_at: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Exploration Event Models
# ============================================================


class ExplorationEvent(BaseModel):
    """An event in the exploration system."""

    event_id: str
    event_type: str
    source: str
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DiscoveryResult(BaseModel):
    """Result of a discovery operation."""

    discovery_id: str
    discovery_type: str
    items: list[Any] = Field(default_factory=list)
    score: float = 0.0
    confidence: float = 1.0
    timestamp: datetime = Field(default_factory=datetime.now)
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
