"""
Reasoning Models

Core data models for all reasoning techniques including Tree of Thoughts,
Self-Consistency, Decomposition, Analogical, Deductive, Inductive,
Causal, Counterfactual, Meta-Reasoning, Logic Engine, and Verification.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Callable
from pydantic import BaseModel, Field


# =============================================================================
# Tree of Thoughts Models
# =============================================================================


class NodeStatus(str, Enum):
    """Status of a thought node."""
    PENDING = "pending"
    EXPLORING = "exploring"
    EVALUATED = "evaluated"
    PRUNED = "pruned"
    SELECTED = "selected"
    TERMINAL = "terminal"


class ExpansionStrategy(str, Enum):
    """Strategy for expanding thought nodes."""
    BREADTH_FIRST = "breadth_first"
    DEPTH_FIRST = "depth_first"
    BEST_FIRST = "best_first"
    BEAM_SEARCH = "beam_search"
    MONTE_CARLO = "monte_carlo"


class ThoughtNode(BaseModel):
    """A node in the thought tree."""
    node_id: str
    thought: str
    parent_id: str | None = None
    children_ids: list[str] = Field(default_factory=list)
    depth: int = 0
    score: float = 0.0
    status: NodeStatus = NodeStatus.PENDING
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)


class ThoughtPath(BaseModel):
    """A path through the thought tree."""
    path_id: str
    nodes: list[ThoughtNode]
    total_score: float = 0.0
    is_complete: bool = False
    final_answer: str | None = None


class TreeOfThoughtsConfig(BaseModel):
    """Configuration for Tree of Thoughts."""
    max_depth: int = 5
    branching_factor: int = 3
    beam_width: int = 5
    expansion_strategy: ExpansionStrategy = ExpansionStrategy.BEST_FIRST
    pruning_threshold: float = 0.3
    evaluation_samples: int = 3


# =============================================================================
# Self-Consistency Models
# =============================================================================


class VotingMethod(str, Enum):
    """Voting method for self-consistency."""
    MAJORITY = "majority"
    WEIGHTED = "weighted"
    PLURALITY = "plurality"
    RANKED_CHOICE = "ranked_choice"
    BORDA_COUNT = "borda_count"


class SamplingStrategy(str, Enum):
    """Sampling strategy for generating diverse responses."""
    TEMPERATURE = "temperature"
    TOP_K = "top_k"
    TOP_P = "top_p"
    DIVERSE_BEAM = "diverse_beam"


class ReasoningPath(BaseModel):
    """A single reasoning path with its answer."""
    path_id: str
    reasoning_steps: list[str]
    final_answer: str
    confidence: float = 0.0
    temperature: float = 0.7
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConsensusResult(BaseModel):
    """Result of consensus voting."""
    winning_answer: str
    vote_count: int
    total_votes: int
    confidence: float
    vote_distribution: dict[str, int]
    reasoning_paths: list[ReasoningPath]


class SelfConsistencyConfig(BaseModel):
    """Configuration for self-consistency."""
    num_samples: int = 5
    temperature_range: tuple[float, float] = (0.5, 1.0)
    voting_method: VotingMethod = VotingMethod.MAJORITY
    sampling_strategy: SamplingStrategy = SamplingStrategy.TEMPERATURE
    min_agreement_threshold: float = 0.6


# =============================================================================
# Decomposition Models
# =============================================================================


class DecompositionStrategy(str, Enum):
    """Strategy for task decomposition."""
    SEQUENTIAL = "sequential"
    HIERARCHICAL = "hierarchical"
    PARALLEL = "parallel"
    RECURSIVE = "recursive"
    GOAL_DRIVEN = "goal_driven"


class SubtaskStatus(str, Enum):
    """Status of a subtask."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class Subtask(BaseModel):
    """A subtask in a decomposition."""
    subtask_id: str
    description: str
    parent_id: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    status: SubtaskStatus = SubtaskStatus.PENDING
    result: Any = None
    priority: int = 0
    estimated_complexity: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DecompositionPlan(BaseModel):
    """A complete decomposition plan."""
    plan_id: str
    original_task: str
    strategy: DecompositionStrategy
    subtasks: list[Subtask]
    execution_order: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)


class DecompositionConfig(BaseModel):
    """Configuration for decomposition."""
    strategy: DecompositionStrategy = DecompositionStrategy.HIERARCHICAL
    max_depth: int = 5
    max_subtasks: int = 20
    enable_parallel: bool = True
    complexity_threshold: float = 0.5


# =============================================================================
# Analogical Reasoning Models
# =============================================================================


class CaseSimilarityMetric(str, Enum):
    """Metric for measuring case similarity."""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    JACCARD = "jaccard"
    SEMANTIC = "semantic"
    STRUCTURAL = "structural"


class Case(BaseModel):
    """A case in case-based reasoning."""
    case_id: str
    problem: str
    solution: str
    context: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)
    outcome: str | None = None
    success_score: float = 1.0
    usage_count: int = 0
    created_at: datetime = Field(default_factory=datetime.now)


class Analogy(BaseModel):
    """An analogy mapping between source and target."""
    analogy_id: str
    source_case: Case
    target_problem: str
    mappings: dict[str, str] = Field(default_factory=dict)
    similarity_score: float = 0.0
    transferred_solution: str | None = None
    confidence: float = 0.0


class AnalogyConfig(BaseModel):
    """Configuration for analogical reasoning."""
    similarity_metric: CaseSimilarityMetric = CaseSimilarityMetric.SEMANTIC
    min_similarity: float = 0.5
    max_candidates: int = 5
    adaptation_enabled: bool = True
    learning_enabled: bool = True


# =============================================================================
# Deductive Reasoning Models
# =============================================================================


class LogicalOperator(str, Enum):
    """Logical operators."""
    AND = "and"
    OR = "or"
    NOT = "not"
    IMPLIES = "implies"
    IFF = "iff"
    XOR = "xor"


class PropositionType(str, Enum):
    """Type of logical proposition."""
    ATOMIC = "atomic"
    COMPOUND = "compound"
    UNIVERSAL = "universal"
    EXISTENTIAL = "existential"


class Proposition(BaseModel):
    """A logical proposition."""
    prop_id: str
    content: str
    prop_type: PropositionType = PropositionType.ATOMIC
    truth_value: bool | None = None
    variables: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Rule(BaseModel):
    """A logical rule (if-then)."""
    rule_id: str
    name: str
    premises: list[Proposition]
    conclusion: Proposition
    confidence: float = 1.0
    priority: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Syllogism(BaseModel):
    """A syllogistic argument."""
    syllogism_id: str
    major_premise: Proposition
    minor_premise: Proposition
    conclusion: Proposition
    is_valid: bool = False
    form: str | None = None


class DeductiveConfig(BaseModel):
    """Configuration for deductive reasoning."""
    max_inference_depth: int = 10
    enable_forward_chaining: bool = True
    enable_backward_chaining: bool = True
    use_modus_ponens: bool = True
    use_modus_tollens: bool = True


# =============================================================================
# Inductive Reasoning Models
# =============================================================================


class PatternType(str, Enum):
    """Type of pattern for induction."""
    SEQUENCE = "sequence"
    CLASSIFICATION = "classification"
    ASSOCIATION = "association"
    CAUSAL = "causal"
    STRUCTURAL = "structural"


class Example(BaseModel):
    """An example for inductive learning."""
    example_id: str
    features: dict[str, Any]
    label: Any = None
    weight: float = 1.0
    is_positive: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class InducedRule(BaseModel):
    """A rule induced from examples."""
    rule_id: str
    conditions: list[dict[str, Any]]
    conclusion: Any
    support: float = 0.0
    confidence: float = 0.0
    lift: float = 1.0
    examples_covered: int = 0
    created_at: datetime = Field(default_factory=datetime.now)


class Generalization(BaseModel):
    """A generalization from specific examples."""
    gen_id: str
    specific_examples: list[Example]
    general_pattern: str
    abstraction_level: int = 1
    confidence: float = 0.0


class InductiveConfig(BaseModel):
    """Configuration for inductive reasoning."""
    min_support: float = 0.1
    min_confidence: float = 0.7
    max_rule_length: int = 5
    pattern_type: PatternType = PatternType.ASSOCIATION
    enable_generalization: bool = True


# =============================================================================
# Causal Reasoning Models
# =============================================================================


class CausalRelationType(str, Enum):
    """Type of causal relationship."""
    DIRECT = "direct"
    INDIRECT = "indirect"
    CONFOUNDED = "confounded"
    MEDIATING = "mediating"
    MODERATING = "moderating"


class CausalNode(BaseModel):
    """A node in a causal graph."""
    node_id: str
    name: str
    node_type: str = "variable"
    values: list[Any] = Field(default_factory=list)
    is_observed: bool = True
    is_intervention: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class CausalEdge(BaseModel):
    """An edge in a causal graph."""
    edge_id: str
    source_id: str
    target_id: str
    relation_type: CausalRelationType = CausalRelationType.DIRECT
    strength: float = 1.0
    confidence: float = 1.0
    mechanism: str | None = None


class CausalGraph(BaseModel):
    """A causal graph (DAG)."""
    graph_id: str
    nodes: list[CausalNode]
    edges: list[CausalEdge]
    confounders: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)


class Intervention(BaseModel):
    """An intervention (do-operator)."""
    intervention_id: str
    target_node: str
    set_value: Any
    conditions: dict[str, Any] = Field(default_factory=dict)


class CausalEffect(BaseModel):
    """A causal effect estimate."""
    effect_id: str
    cause: str
    effect: str
    ate: float = 0.0  # Average Treatment Effect
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    p_value: float = 1.0
    is_identifiable: bool = True


class CausalConfig(BaseModel):
    """Configuration for causal reasoning."""
    significance_level: float = 0.05
    bootstrap_samples: int = 1000
    use_instrumental_variables: bool = False
    handle_confounders: bool = True


# =============================================================================
# Counterfactual Reasoning Models
# =============================================================================


class CounterfactualType(str, Enum):
    """Type of counterfactual."""
    WHAT_IF = "what_if"
    EVEN_IF = "even_if"
    IF_ONLY = "if_only"
    WHAT_WOULD = "what_would"


class WorldState(BaseModel):
    """A possible world state."""
    state_id: str
    variables: dict[str, Any]
    is_actual: bool = False
    is_possible: bool = True
    probability: float = 1.0
    parent_state_id: str | None = None


class Counterfactual(BaseModel):
    """A counterfactual scenario."""
    cf_id: str
    cf_type: CounterfactualType
    antecedent: str  # "If X had been different..."
    consequent: str  # "...then Y would have been..."
    actual_world: WorldState
    counterfactual_world: WorldState
    probability: float = 0.0
    explanation: str | None = None


class ContrastiveExplanation(BaseModel):
    """A contrastive explanation (why X instead of Y)."""
    explanation_id: str
    fact: str
    foil: str
    difference_makers: list[str]
    counterfactual: Counterfactual | None = None


class CounterfactualConfig(BaseModel):
    """Configuration for counterfactual reasoning."""
    max_interventions: int = 3
    similarity_threshold: float = 0.8
    generate_explanations: bool = True
    consider_probability: bool = True


# =============================================================================
# Meta-Reasoning Models
# =============================================================================


class ReasoningStrategy(str, Enum):
    """Available reasoning strategies."""
    TREE_OF_THOUGHTS = "tree_of_thoughts"
    SELF_CONSISTENCY = "self_consistency"
    DECOMPOSITION = "decomposition"
    ANALOGICAL = "analogical"
    DEDUCTIVE = "deductive"
    INDUCTIVE = "inductive"
    CAUSAL = "causal"
    COUNTERFACTUAL = "counterfactual"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    DIRECT = "direct"


class ProblemCharacteristics(BaseModel):
    """Characteristics of a problem for strategy selection."""
    complexity: float = 0.5
    requires_creativity: bool = False
    has_known_structure: bool = False
    needs_precision: bool = False
    time_sensitive: bool = False
    has_similar_cases: bool = False
    requires_explanation: bool = False
    domain: str | None = None
    features: dict[str, Any] = Field(default_factory=dict)


class StrategyPerformance(BaseModel):
    """Performance metrics for a strategy."""
    strategy: ReasoningStrategy
    success_rate: float = 0.0
    avg_time: float = 0.0
    avg_quality: float = 0.0
    usage_count: int = 0
    last_used: datetime | None = None


class MetaDecision(BaseModel):
    """A meta-level decision about reasoning."""
    decision_id: str
    selected_strategy: ReasoningStrategy
    alternatives: list[ReasoningStrategy] = Field(default_factory=list)
    confidence: float = 0.0
    rationale: str | None = None
    problem_features: ProblemCharacteristics | None = None


class MetaReasoningConfig(BaseModel):
    """Configuration for meta-reasoning."""
    exploration_rate: float = 0.1
    history_weight: float = 0.7
    enable_learning: bool = True
    default_strategy: ReasoningStrategy = ReasoningStrategy.CHAIN_OF_THOUGHT


# =============================================================================
# Logic Engine Models
# =============================================================================


class TermType(str, Enum):
    """Type of logical term."""
    CONSTANT = "constant"
    VARIABLE = "variable"
    FUNCTION = "function"


class Term(BaseModel):
    """A logical term."""
    term_id: str
    name: str
    term_type: TermType
    arguments: list["Term"] = Field(default_factory=list)
    value: Any = None


class Predicate(BaseModel):
    """A predicate in first-order logic."""
    pred_id: str
    name: str
    arity: int
    arguments: list[Term] = Field(default_factory=list)
    is_negated: bool = False


class Formula(BaseModel):
    """A first-order logic formula."""
    formula_id: str
    content: str
    predicates: list[Predicate] = Field(default_factory=list)
    quantifiers: list[tuple[str, str]] = Field(default_factory=list)  # (type, variable)
    connectives: list[LogicalOperator] = Field(default_factory=list)
    is_ground: bool = False


class Substitution(BaseModel):
    """A variable substitution."""
    mappings: dict[str, Term] = Field(default_factory=dict)


class UnificationResult(BaseModel):
    """Result of unification."""
    success: bool
    substitution: Substitution | None = None
    mgu: Substitution | None = None  # Most General Unifier


class Constraint(BaseModel):
    """A constraint for CSP."""
    constraint_id: str
    variables: list[str]
    relation: str
    evaluator: str | None = None  # Name of evaluator function


class CSPSolution(BaseModel):
    """Solution to a constraint satisfaction problem."""
    solution_id: str
    assignments: dict[str, Any]
    is_complete: bool = False
    is_consistent: bool = True
    cost: float = 0.0


class LogicEngineConfig(BaseModel):
    """Configuration for logic engine."""
    max_resolution_steps: int = 100
    enable_unification: bool = True
    enable_csp: bool = True
    use_occurs_check: bool = True
    search_strategy: str = "bfs"


# =============================================================================
# Verification & Proof Models
# =============================================================================


class ProofStatus(str, Enum):
    """Status of a proof."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PROVED = "proved"
    DISPROVED = "disproved"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"


class ProofStepType(str, Enum):
    """Type of proof step."""
    ASSUMPTION = "assumption"
    INFERENCE = "inference"
    SUBSTITUTION = "substitution"
    SIMPLIFICATION = "simplification"
    CASE_SPLIT = "case_split"
    INDUCTION = "induction"
    CONTRADICTION = "contradiction"


class ProofStep(BaseModel):
    """A step in a proof."""
    step_id: str
    step_type: ProofStepType
    statement: str
    justification: str
    premises: list[str] = Field(default_factory=list)  # Step IDs
    rule_applied: str | None = None
    substitutions: dict[str, str] = Field(default_factory=dict)


class Proof(BaseModel):
    """A complete proof."""
    proof_id: str
    theorem: str
    steps: list[ProofStep]
    status: ProofStatus = ProofStatus.PENDING
    is_valid: bool = False
    created_at: datetime = Field(default_factory=datetime.now)


class VerificationResult(BaseModel):
    """Result of verification."""
    result_id: str
    claim: str
    is_verified: bool = False
    confidence: float = 0.0
    proof: Proof | None = None
    counterexample: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)


class Invariant(BaseModel):
    """An invariant for verification."""
    invariant_id: str
    condition: str
    scope: str = "global"
    is_inductive: bool = False
    verified: bool = False


class VerificationConfig(BaseModel):
    """Configuration for verification."""
    max_proof_steps: int = 100
    timeout_seconds: float = 60.0
    use_induction: bool = True
    find_counterexamples: bool = True
    proof_strategy: str = "auto"


# =============================================================================
# Common Event Models
# =============================================================================


class ReasoningEventType(str, Enum):
    """Type of reasoning event."""
    STARTED = "started"
    STEP_COMPLETED = "step_completed"
    STRATEGY_CHANGED = "strategy_changed"
    SOLUTION_FOUND = "solution_found"
    BACKTRACK = "backtrack"
    PRUNED = "pruned"
    COMPLETED = "completed"
    FAILED = "failed"


class ReasoningEvent(BaseModel):
    """Event emitted during reasoning."""
    event_id: str
    event_type: ReasoningEventType
    strategy: ReasoningStrategy | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)


class ReasoningResult(BaseModel):
    """Result of a reasoning process."""
    result_id: str
    problem: str
    solution: Any
    strategy_used: ReasoningStrategy
    confidence: float = 0.0
    reasoning_trace: list[str] = Field(default_factory=list)
    events: list[ReasoningEvent] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    created_at: datetime = Field(default_factory=datetime.now)
