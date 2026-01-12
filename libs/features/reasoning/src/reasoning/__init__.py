"""
Reasoning Package

Advanced reasoning techniques for AI agents including Tree of Thoughts,
Self-Consistency, Decomposition, Analogical, Deductive, Inductive,
Causal, Counterfactual, Meta-Reasoning, Logic Engine, and Verification.
"""

# Models
from .models import (
    # Tree of Thoughts
    NodeStatus,
    ExpansionStrategy,
    ThoughtNode,
    ThoughtPath,
    TreeOfThoughtsConfig,
    # Self-Consistency
    VotingMethod,
    SamplingStrategy,
    ReasoningPath,
    ConsensusResult,
    SelfConsistencyConfig,
    # Decomposition
    DecompositionStrategy,
    SubtaskStatus,
    Subtask,
    DecompositionPlan,
    DecompositionConfig,
    # Analogical
    CaseSimilarityMetric,
    Case,
    Analogy,
    AnalogyConfig,
    # Deductive
    LogicalOperator,
    PropositionType,
    Proposition,
    Rule,
    Syllogism,
    DeductiveConfig,
    # Inductive
    PatternType,
    Example,
    InducedRule,
    Generalization,
    InductiveConfig,
    # Causal
    CausalRelationType,
    CausalNode,
    CausalEdge,
    CausalGraph,
    Intervention,
    CausalEffect,
    CausalConfig,
    # Counterfactual
    CounterfactualType,
    WorldState,
    Counterfactual,
    ContrastiveExplanation,
    CounterfactualConfig,
    # Meta-Reasoning
    ReasoningStrategy,
    ProblemCharacteristics,
    StrategyPerformance,
    MetaDecision,
    MetaReasoningConfig,
    # Logic Engine
    TermType,
    Term,
    Predicate,
    Formula,
    Substitution,
    UnificationResult,
    Constraint,
    CSPSolution,
    LogicEngineConfig,
    # Verification
    ProofStatus,
    ProofStepType,
    ProofStep,
    Proof,
    VerificationResult,
    Invariant,
    VerificationConfig,
    # Events
    ReasoningEventType,
    ReasoningEvent,
    ReasoningResult,
)

# Tree of Thoughts
from .tree_of_thoughts import (
    ThoughtTree,
    TreeOfThoughts,
    # Strategies
    ExpansionStrategyBase,
    BreadthFirstStrategy,
    DepthFirstStrategy,
    BestFirstStrategy,
    BeamSearchStrategy,
    MonteCarloStrategy,
    # Generators/Evaluators
    SimpleThoughtGenerator,
    SimpleThoughtEvaluator,
    SimpleSolutionChecker,
    # Functions
    get_tree_of_thoughts,
    solve_with_tot,
    create_tot_with_llm,
)

# Self-Consistency
from .self_consistency import (
    SelfConsistency,
    # Voting Strategies
    VotingStrategyBase,
    MajorityVoting,
    WeightedVoting,
    PluralityVoting,
    RankedChoiceVoting,
    BordaCountVoting,
    # Sampling Strategies
    SamplingStrategyBase,
    TemperatureSampling,
    TopKSampling,
    DiverseBeamSampling,
    # Generators
    SimpleReasoningGenerator,
    SimpleAnswerNormalizer,
    SemanticAnswerClusterer,
    # Functions
    get_self_consistency,
    solve_with_consistency,
    create_consistency_with_llm,
)

# Decomposition
from .decomposition import (
    DecompositionEngine,
    # Strategies
    DecompositionStrategyBase,
    SequentialStrategy,
    HierarchicalStrategy,
    ParallelStrategy,
    RecursiveStrategy,
    GoalDrivenStrategy,
    # Components
    SimpleTaskDecomposer,
    SimpleSubtaskExecutor,
    SimpleResultAggregator,
    # Functions
    get_decomposition_engine,
    decompose_task,
    solve_with_decomposition,
    create_decomposition_with_llm,
)

# Analogical Reasoning
from .analogical import (
    AnalogicalReasoning,
    CaseLibrary,
    AnalogyFinder,
    # Similarity Calculators
    CosineSimilarity,
    JaccardSimilarity,
    SemanticSimilarity,
    StructuralSimilarity,
    # Adapters
    DirectAdapter,
    TemplateAdapter,
    LLMAdapter,
    # Feature Extractors
    SimpleFeatureExtractor,
    PatternFeatureExtractor,
    # Functions
    get_analogical_reasoning,
    solve_by_analogy,
    create_analogical_with_embeddings,
)

# Deductive Reasoning
from .deductive import (
    DeductiveReasoning,
    KnowledgeBase,
    # Inference Engines
    ForwardChaining,
    BackwardChaining,
    # Inference Rules
    ModusPonens,
    ModusTollens,
    HypotheticalSyllogism,
    DisjunctiveSyllogism,
    # Syllogism
    SyllogismAnalyzer,
    # Functions
    get_deductive_reasoning,
    prove,
    validate_argument,
)

# Inductive Reasoning
from .inductive import (
    InductiveReasoning,
    ExampleStore,
    Generalizer,
    # Rule Learners
    AssociationRuleLearner,
    DecisionRuleLearner,
    SequenceRuleLearner,
    # Functions
    get_inductive_reasoning,
    learn_rules_from_examples,
    classify_by_rules,
)

# Causal Reasoning
from .causal import (
    CausalReasoning,
    CausalDAG,
    InterventionEngine,
    CausalDiscovery,
    # Estimators
    DifferenceInMeansEstimator,
    StratifiedEstimator,
    # Functions
    get_causal_reasoning,
    estimate_causal_effect,
    discover_causes,
)

# Counterfactual Reasoning
from .counterfactual import (
    CounterfactualReasoning,
    WorldModel,
    # Generators
    MinimalInterventionGenerator,
    LLMCounterfactualGenerator,
    # Explainer
    ContrastiveExplainer,
    # Functions
    get_counterfactual_reasoning,
    what_if,
    explain_why_not,
)

# Meta-Reasoning
from .meta_reasoning import (
    MetaReasoning,
    ProblemAnalyzer,
    StrategySelector,
    StrategyExecutor,
    # Functions
    get_meta_reasoning,
    recommend_strategy,
    analyze_problem_characteristics,
)

# Logic Engine
from .logic_engine import (
    LogicEngine,
    Unifier,
    Clause,
    ResolutionProver,
    CSPSolver,
    # Term builders
    constant,
    variable,
    function,
    predicate,
    # Functions
    get_logic_engine,
    unify_terms,
    solve_constraints,
)

# Verification
from .verification import (
    VerificationEngine,
    CounterexampleFinder,
    InvariantChecker,
    # Proof Strategies
    DirectProof,
    ContradictionProof,
    InductionProof,
    CaseSplitProof,
    # Step builders
    assumption,
    inference,
    substitution,
    # Functions
    get_verification_engine,
    verify_claim,
    find_counterexample,
)

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # === Models ===
    # Tree of Thoughts
    "NodeStatus",
    "ExpansionStrategy",
    "ThoughtNode",
    "ThoughtPath",
    "TreeOfThoughtsConfig",
    # Self-Consistency
    "VotingMethod",
    "SamplingStrategy",
    "ReasoningPath",
    "ConsensusResult",
    "SelfConsistencyConfig",
    # Decomposition
    "DecompositionStrategy",
    "SubtaskStatus",
    "Subtask",
    "DecompositionPlan",
    "DecompositionConfig",
    # Analogical
    "CaseSimilarityMetric",
    "Case",
    "Analogy",
    "AnalogyConfig",
    # Deductive
    "LogicalOperator",
    "PropositionType",
    "Proposition",
    "Rule",
    "Syllogism",
    "DeductiveConfig",
    # Inductive
    "PatternType",
    "Example",
    "InducedRule",
    "Generalization",
    "InductiveConfig",
    # Causal
    "CausalRelationType",
    "CausalNode",
    "CausalEdge",
    "CausalGraph",
    "Intervention",
    "CausalEffect",
    "CausalConfig",
    # Counterfactual
    "CounterfactualType",
    "WorldState",
    "Counterfactual",
    "ContrastiveExplanation",
    "CounterfactualConfig",
    # Meta-Reasoning
    "ReasoningStrategy",
    "ProblemCharacteristics",
    "StrategyPerformance",
    "MetaDecision",
    "MetaReasoningConfig",
    # Logic Engine
    "TermType",
    "Term",
    "Predicate",
    "Formula",
    "Substitution",
    "UnificationResult",
    "Constraint",
    "CSPSolution",
    "LogicEngineConfig",
    # Verification
    "ProofStatus",
    "ProofStepType",
    "ProofStep",
    "Proof",
    "VerificationResult",
    "Invariant",
    "VerificationConfig",
    # Events
    "ReasoningEventType",
    "ReasoningEvent",
    "ReasoningResult",
    # === Tree of Thoughts ===
    "ThoughtTree",
    "TreeOfThoughts",
    "ExpansionStrategyBase",
    "BreadthFirstStrategy",
    "DepthFirstStrategy",
    "BestFirstStrategy",
    "BeamSearchStrategy",
    "MonteCarloStrategy",
    "SimpleThoughtGenerator",
    "SimpleThoughtEvaluator",
    "SimpleSolutionChecker",
    "get_tree_of_thoughts",
    "solve_with_tot",
    "create_tot_with_llm",
    # === Self-Consistency ===
    "SelfConsistency",
    "VotingStrategyBase",
    "MajorityVoting",
    "WeightedVoting",
    "PluralityVoting",
    "RankedChoiceVoting",
    "BordaCountVoting",
    "SamplingStrategyBase",
    "TemperatureSampling",
    "TopKSampling",
    "DiverseBeamSampling",
    "SimpleReasoningGenerator",
    "SimpleAnswerNormalizer",
    "SemanticAnswerClusterer",
    "get_self_consistency",
    "solve_with_consistency",
    "create_consistency_with_llm",
    # === Decomposition ===
    "DecompositionEngine",
    "DecompositionStrategyBase",
    "SequentialStrategy",
    "HierarchicalStrategy",
    "ParallelStrategy",
    "RecursiveStrategy",
    "GoalDrivenStrategy",
    "SimpleTaskDecomposer",
    "SimpleSubtaskExecutor",
    "SimpleResultAggregator",
    "get_decomposition_engine",
    "decompose_task",
    "solve_with_decomposition",
    "create_decomposition_with_llm",
    # === Analogical Reasoning ===
    "AnalogicalReasoning",
    "CaseLibrary",
    "AnalogyFinder",
    "CosineSimilarity",
    "JaccardSimilarity",
    "SemanticSimilarity",
    "StructuralSimilarity",
    "DirectAdapter",
    "TemplateAdapter",
    "LLMAdapter",
    "SimpleFeatureExtractor",
    "PatternFeatureExtractor",
    "get_analogical_reasoning",
    "solve_by_analogy",
    "create_analogical_with_embeddings",
    # === Deductive Reasoning ===
    "DeductiveReasoning",
    "KnowledgeBase",
    "ForwardChaining",
    "BackwardChaining",
    "ModusPonens",
    "ModusTollens",
    "HypotheticalSyllogism",
    "DisjunctiveSyllogism",
    "SyllogismAnalyzer",
    "get_deductive_reasoning",
    "prove",
    "validate_argument",
    # === Inductive Reasoning ===
    "InductiveReasoning",
    "ExampleStore",
    "Generalizer",
    "AssociationRuleLearner",
    "DecisionRuleLearner",
    "SequenceRuleLearner",
    "get_inductive_reasoning",
    "learn_rules_from_examples",
    "classify_by_rules",
    # === Causal Reasoning ===
    "CausalReasoning",
    "CausalDAG",
    "InterventionEngine",
    "CausalDiscovery",
    "DifferenceInMeansEstimator",
    "StratifiedEstimator",
    "get_causal_reasoning",
    "estimate_causal_effect",
    "discover_causes",
    # === Counterfactual Reasoning ===
    "CounterfactualReasoning",
    "WorldModel",
    "MinimalInterventionGenerator",
    "LLMCounterfactualGenerator",
    "ContrastiveExplainer",
    "get_counterfactual_reasoning",
    "what_if",
    "explain_why_not",
    # === Meta-Reasoning ===
    "MetaReasoning",
    "ProblemAnalyzer",
    "StrategySelector",
    "StrategyExecutor",
    "get_meta_reasoning",
    "recommend_strategy",
    "analyze_problem_characteristics",
    # === Logic Engine ===
    "LogicEngine",
    "Unifier",
    "Clause",
    "ResolutionProver",
    "CSPSolver",
    "constant",
    "variable",
    "function",
    "predicate",
    "get_logic_engine",
    "unify_terms",
    "solve_constraints",
    # === Verification ===
    "VerificationEngine",
    "CounterexampleFinder",
    "InvariantChecker",
    "DirectProof",
    "ContradictionProof",
    "InductionProof",
    "CaseSplitProof",
    "assumption",
    "inference",
    "substitution",
    "get_verification_engine",
    "verify_claim",
    "find_counterexample",
]
