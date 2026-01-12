"""
Exploration Package

Unified exploration and discovery system providing knowledge graphs,
topic discovery, pattern mining, autonomous exploration, relationship
extraction, and hypothesis testing.
"""

# Models
from .models import (
    # Knowledge Graph
    EntityType,
    RelationType,
    TraversalOrder,
    Entity,
    Relationship,
    GraphQuery,
    GraphPath,
    # Topic Discovery
    TopicModelType,
    Topic,
    Concept,
    TopicHierarchy,
    DocumentTopicAssignment,
    # Pattern Mining
    PatternType,
    AnomalyType,
    TrendDirection,
    Pattern,
    Anomaly,
    Trend,
    AssociationRule,
    # Autonomous Explorer
    ExplorationStrategy,
    StateType,
    State,
    Action,
    Transition,
    ExplorationPath,
    # Relationship Extractor
    RelationCategory,
    EntityMention,
    RelationMention,
    EntityLink,
    SemanticTriple,
    # Hypothesis Engine
    HypothesisStatus,
    ExperimentStatus,
    EvidenceType,
    Hypothesis,
    Evidence,
    ExperimentDesign,
    ExperimentResult,
    # Events
    ExplorationEvent,
    DiscoveryResult,
)

# Knowledge Graph
from .knowledge_graph import (
    # Storage
    GraphStorage,
    InMemoryGraphStorage,
    # Traversal
    GraphTraversal,
    # Linking
    EntityLinker,
    # Main
    KnowledgeGraph,
    # Builder
    QueryBuilder,
    # Functions
    get_knowledge_graph,
    add_entity,
    add_relationship,
    query_graph,
)

# Topic Discovery
from .topic_discovery import (
    # Preprocessing
    TextPreprocessor,
    # Models
    TopicModel,
    SimpleLDAModel,
    NMFTopicModel,
    # Extractors
    ConceptExtractor,
    # Hierarchy
    TopicHierarchyBuilder,
    # Engine
    TopicDiscoveryEngine,
    # Functions
    get_topic_discovery_engine,
    discover_topics,
    extract_concepts,
)

# Pattern Mining
from .pattern_mining import (
    # Miners
    FrequentPatternMiner,
    AssociationRuleMiner,
    SequentialPatternMiner,
    # Anomaly Detection
    AnomalyDetector,
    ZScoreDetector,
    IQRDetector,
    MovingAverageDetector,
    CollectiveAnomalyDetector,
    # Trend Detection
    TrendDetector,
    # Engine
    PatternMiningEngine,
    # Functions
    get_pattern_mining_engine,
    mine_patterns,
    detect_anomalies,
    detect_trends,
)

# Autonomous Explorer
from .explorer import (
    # State Space
    StateSpace,
    # Strategies
    ExplorationStrategyBase,
    RandomStrategy,
    EpsilonGreedyStrategy,
    UCBStrategy,
    ThompsonSamplingStrategy,
    CuriosityDrivenStrategy,
    GoalDirectedStrategy,
    # Motivation
    IntrinsicMotivation,
    # Explorer
    AutonomousExplorer,
    # Functions
    get_autonomous_explorer,
    create_explorer,
)

# Relationship Extractor
from .relationship import (
    # Entity Recognition
    EntityRecognizer,
    PatternEntityRecognizer,
    NEREntityRecognizer,
    # Entity Linking
    EntityLinker as RelationshipEntityLinker,
    # Relation Extraction
    RelationExtractor,
    PatternRelationExtractor,
    DependencyRelationExtractor,
    # Triple Extraction
    TripleExtractor,
    # Engine
    RelationshipExtractionEngine,
    # Functions
    get_relationship_extractor,
    extract_entities,
    extract_relations,
    extract_triples,
)

# Hypothesis Engine
from .hypothesis import (
    # Generators
    HypothesisGenerator,
    PatternBasedGenerator,
    AnomalyBasedGenerator,
    ComparativeGenerator,
    # Experiment
    ExperimentDesigner,
    ExperimentExecutor,
    # Evidence
    EvidenceManager,
    # Engine
    HypothesisEngine,
    # Functions
    get_hypothesis_engine,
    generate_hypotheses,
    create_hypothesis,
    add_evidence,
)

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # === Models ===
    # Knowledge Graph
    "EntityType",
    "RelationType",
    "TraversalOrder",
    "Entity",
    "Relationship",
    "GraphQuery",
    "GraphPath",
    # Topic Discovery
    "TopicModelType",
    "Topic",
    "Concept",
    "TopicHierarchy",
    "DocumentTopicAssignment",
    # Pattern Mining
    "PatternType",
    "AnomalyType",
    "TrendDirection",
    "Pattern",
    "Anomaly",
    "Trend",
    "AssociationRule",
    # Autonomous Explorer
    "ExplorationStrategy",
    "StateType",
    "State",
    "Action",
    "Transition",
    "ExplorationPath",
    # Relationship Extractor
    "RelationCategory",
    "EntityMention",
    "RelationMention",
    "EntityLink",
    "SemanticTriple",
    # Hypothesis Engine
    "HypothesisStatus",
    "ExperimentStatus",
    "EvidenceType",
    "Hypothesis",
    "Evidence",
    "ExperimentDesign",
    "ExperimentResult",
    # Events
    "ExplorationEvent",
    "DiscoveryResult",
    # === Knowledge Graph ===
    "GraphStorage",
    "InMemoryGraphStorage",
    "GraphTraversal",
    "EntityLinker",
    "KnowledgeGraph",
    "QueryBuilder",
    "get_knowledge_graph",
    "add_entity",
    "add_relationship",
    "query_graph",
    # === Topic Discovery ===
    "TextPreprocessor",
    "TopicModel",
    "SimpleLDAModel",
    "NMFTopicModel",
    "ConceptExtractor",
    "TopicHierarchyBuilder",
    "TopicDiscoveryEngine",
    "get_topic_discovery_engine",
    "discover_topics",
    "extract_concepts",
    # === Pattern Mining ===
    "FrequentPatternMiner",
    "AssociationRuleMiner",
    "SequentialPatternMiner",
    "AnomalyDetector",
    "ZScoreDetector",
    "IQRDetector",
    "MovingAverageDetector",
    "CollectiveAnomalyDetector",
    "TrendDetector",
    "PatternMiningEngine",
    "get_pattern_mining_engine",
    "mine_patterns",
    "detect_anomalies",
    "detect_trends",
    # === Autonomous Explorer ===
    "StateSpace",
    "ExplorationStrategyBase",
    "RandomStrategy",
    "EpsilonGreedyStrategy",
    "UCBStrategy",
    "ThompsonSamplingStrategy",
    "CuriosityDrivenStrategy",
    "GoalDirectedStrategy",
    "IntrinsicMotivation",
    "AutonomousExplorer",
    "get_autonomous_explorer",
    "create_explorer",
    # === Relationship Extractor ===
    "EntityRecognizer",
    "PatternEntityRecognizer",
    "NEREntityRecognizer",
    "RelationshipEntityLinker",
    "RelationExtractor",
    "PatternRelationExtractor",
    "DependencyRelationExtractor",
    "TripleExtractor",
    "RelationshipExtractionEngine",
    "get_relationship_extractor",
    "extract_entities",
    "extract_relations",
    "extract_triples",
    # === Hypothesis Engine ===
    "HypothesisGenerator",
    "PatternBasedGenerator",
    "AnomalyBasedGenerator",
    "ComparativeGenerator",
    "ExperimentDesigner",
    "ExperimentExecutor",
    "EvidenceManager",
    "HypothesisEngine",
    "get_hypothesis_engine",
    "generate_hypotheses",
    "create_hypothesis",
    "add_evidence",
]
