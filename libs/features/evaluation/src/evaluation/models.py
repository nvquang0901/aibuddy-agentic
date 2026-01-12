"""Core data models for Evaluation package."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
import uuid


# ============== Enums ==============

class QualityDimension(str, Enum):
    """Dimensions for quality evaluation."""
    RELEVANCE = "relevance"
    COHERENCE = "coherence"
    FLUENCY = "fluency"
    ACCURACY = "accuracy"
    COMPLETENESS = "completeness"
    HELPFULNESS = "helpfulness"
    CONCISENESS = "conciseness"
    SAFETY = "safety"


class HallucinationType(str, Enum):
    """Types of hallucinations."""
    FACTUAL = "factual"  # Made up facts
    FABRICATION = "fabrication"  # Invented entities/events
    CONTRADICTION = "contradiction"  # Contradicts source
    EXTRINSIC = "extrinsic"  # Info not in source
    INTRINSIC = "intrinsic"  # Distorts source info
    TEMPORAL = "temporal"  # Wrong time/date info
    NUMERICAL = "numerical"  # Wrong numbers/stats


class GroundingStatus(str, Enum):
    """Grounding verification status."""
    GROUNDED = "grounded"
    PARTIALLY_GROUNDED = "partially_grounded"
    UNGROUNDED = "ungrounded"
    UNKNOWN = "unknown"


class ExperimentStatus(str, Enum):
    """A/B experiment status."""
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class VariantType(str, Enum):
    """Experiment variant types."""
    CONTROL = "control"
    TREATMENT = "treatment"


class SignificanceLevel(str, Enum):
    """Statistical significance levels."""
    NOT_SIGNIFICANT = "not_significant"
    LOW = "low"  # p < 0.1
    MEDIUM = "medium"  # p < 0.05
    HIGH = "high"  # p < 0.01
    VERY_HIGH = "very_high"  # p < 0.001


class BenchmarkCategory(str, Enum):
    """Benchmark categories."""
    GENERAL = "general"
    REASONING = "reasoning"
    CODING = "coding"
    MATH = "math"
    KNOWLEDGE = "knowledge"
    LANGUAGE = "language"
    SAFETY = "safety"
    INSTRUCTION_FOLLOWING = "instruction_following"


class EvaluationStatus(str, Enum):
    """Evaluation task status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ReportFormat(str, Enum):
    """Report output formats."""
    HTML = "html"
    JSON = "json"
    MARKDOWN = "markdown"
    PDF = "pdf"
    CSV = "csv"


# ============== Quality Evaluation Models ==============

class QualityScore(BaseModel):
    """Score for a single quality dimension."""

    dimension: QualityDimension
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    explanation: Optional[str] = None


class QualityResult(BaseModel):
    """Complete quality evaluation result."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    input_text: str
    output_text: str
    reference_text: Optional[str] = None

    scores: List[QualityScore] = Field(default_factory=list)
    overall_score: float = Field(ge=0.0, le=1.0, default=0.0)

    # NLP metrics
    bleu_score: Optional[float] = None
    rouge_scores: Optional[Dict[str, float]] = None
    semantic_similarity: Optional[float] = None

    # Metadata
    model_id: Optional[str] = None
    evaluator_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RelevanceScore(BaseModel):
    """Relevance scoring result."""

    query: str
    response: str
    score: float = Field(ge=0.0, le=1.0)

    query_coverage: float = Field(ge=0.0, le=1.0, default=0.0)
    topic_match: float = Field(ge=0.0, le=1.0, default=0.0)
    semantic_match: float = Field(ge=0.0, le=1.0, default=0.0)

    explanation: Optional[str] = None


# ============== Hallucination Detection Models ==============

class HallucinationSpan(BaseModel):
    """A span of text identified as hallucination."""

    text: str
    start_idx: int
    end_idx: int
    hallucination_type: HallucinationType
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: Optional[str] = None


class GroundingCheck(BaseModel):
    """Result of grounding verification."""

    claim: str
    source_text: Optional[str] = None
    status: GroundingStatus
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: List[str] = Field(default_factory=list)
    contradicting_evidence: List[str] = Field(default_factory=list)


class HallucinationResult(BaseModel):
    """Complete hallucination detection result."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    input_text: str
    output_text: str
    source_texts: List[str] = Field(default_factory=list)

    hallucination_score: float = Field(ge=0.0, le=1.0, default=0.0)
    grounding_score: float = Field(ge=0.0, le=1.0, default=1.0)

    hallucination_spans: List[HallucinationSpan] = Field(default_factory=list)
    grounding_checks: List[GroundingCheck] = Field(default_factory=list)

    has_factual_errors: bool = False
    has_contradictions: bool = False
    has_fabrications: bool = False

    metadata: Dict[str, Any] = Field(default_factory=dict)


# ============== A/B Testing Models ==============

class Variant(BaseModel):
    """Experiment variant configuration."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    variant_type: VariantType

    # Configuration
    config: Dict[str, Any] = Field(default_factory=dict)
    model_id: Optional[str] = None
    prompt_template: Optional[str] = None

    # Traffic allocation
    traffic_percentage: float = Field(ge=0.0, le=100.0, default=50.0)

    # Results
    sample_count: int = 0
    metrics: Dict[str, float] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    """A/B experiment configuration."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str = ""

    # Variants
    variants: List[Variant] = Field(default_factory=list)

    # Configuration
    target_sample_size: int = 1000
    min_sample_size: int = 100
    max_duration_days: int = 30

    # Metrics to track
    primary_metric: str = "quality_score"
    secondary_metrics: List[str] = Field(default_factory=list)

    # Statistical settings
    confidence_level: float = 0.95
    minimum_detectable_effect: float = 0.05

    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None


class ExperimentResult(BaseModel):
    """A/B experiment results."""

    experiment_id: str
    status: ExperimentStatus

    # Sample info
    total_samples: int = 0
    samples_per_variant: Dict[str, int] = Field(default_factory=dict)

    # Statistical results
    winner: Optional[str] = None
    significance_level: SignificanceLevel = SignificanceLevel.NOT_SIGNIFICANT
    p_value: Optional[float] = None
    confidence_interval: Optional[tuple] = None

    # Metrics by variant
    metrics_by_variant: Dict[str, Dict[str, float]] = Field(default_factory=dict)

    # Lift calculation
    relative_lift: Optional[float] = None
    absolute_lift: Optional[float] = None

    computed_at: datetime = Field(default_factory=datetime.utcnow)


# ============== Evaluation Pipeline Models ==============

class TestCase(BaseModel):
    """Single test case for evaluation."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""

    input_text: str
    expected_output: Optional[str] = None
    context: Optional[str] = None

    # Metadata
    category: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    difficulty: Optional[str] = None

    # Ground truth
    ground_truth_facts: List[str] = Field(default_factory=list)

    metadata: Dict[str, Any] = Field(default_factory=dict)


class TestSuite(BaseModel):
    """Collection of test cases."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str = ""

    test_cases: List[TestCase] = Field(default_factory=list)

    # Metadata
    version: str = "1.0.0"
    category: Optional[BenchmarkCategory] = None
    tags: List[str] = Field(default_factory=list)

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class EvaluationTask(BaseModel):
    """Evaluation task configuration."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str

    # What to evaluate
    test_suite_id: Optional[str] = None
    test_cases: List[TestCase] = Field(default_factory=list)

    # How to evaluate
    evaluators: List[str] = Field(default_factory=list)
    model_ids: List[str] = Field(default_factory=list)

    # Configuration
    parallel: bool = True
    max_concurrent: int = 10
    timeout_seconds: float = 60.0

    # Status
    status: EvaluationStatus = EvaluationStatus.PENDING
    progress: float = 0.0

    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class EvaluationResult(BaseModel):
    """Single evaluation result."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str
    test_case_id: str
    model_id: str

    # Response
    input_text: str
    output_text: str

    # Scores
    scores: Dict[str, float] = Field(default_factory=dict)
    passed: bool = True

    # Timing
    latency_ms: float = 0.0
    tokens_used: int = 0

    # Details
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    evaluated_at: datetime = Field(default_factory=datetime.utcnow)


# ============== Benchmark Models ==============

class BenchmarkDataset(BaseModel):
    """Benchmark dataset definition."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str = ""

    category: BenchmarkCategory

    # Dataset info
    source: Optional[str] = None
    version: str = "1.0.0"
    size: int = 0

    # Test cases
    test_cases: List[TestCase] = Field(default_factory=list)

    # Metrics
    metrics: List[str] = Field(default_factory=list)
    baseline_scores: Dict[str, float] = Field(default_factory=dict)

    metadata: Dict[str, Any] = Field(default_factory=dict)


class BenchmarkRun(BaseModel):
    """Single benchmark run."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    benchmark_id: str
    model_id: str

    # Configuration
    config: Dict[str, Any] = Field(default_factory=dict)

    # Results
    scores: Dict[str, float] = Field(default_factory=dict)
    overall_score: float = 0.0

    # Statistics
    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    error_cases: int = 0

    # Timing
    total_time_seconds: float = 0.0
    avg_latency_ms: float = 0.0

    # Details
    results: List[EvaluationResult] = Field(default_factory=list)

    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None


# ============== Model Comparison Models ==============

class ModelInfo(BaseModel):
    """Model information for comparison."""

    id: str
    name: str
    provider: str
    version: Optional[str] = None

    # Capabilities
    max_tokens: Optional[int] = None
    supports_functions: bool = False
    supports_vision: bool = False

    # Costs
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0

    metadata: Dict[str, Any] = Field(default_factory=dict)


class ComparisonResult(BaseModel):
    """Model comparison result."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Models compared
    models: List[ModelInfo] = Field(default_factory=list)

    # Benchmark used
    benchmark_id: Optional[str] = None
    test_suite_id: Optional[str] = None

    # Scores by model
    scores_by_model: Dict[str, Dict[str, float]] = Field(default_factory=dict)

    # Rankings
    overall_ranking: List[str] = Field(default_factory=list)
    ranking_by_metric: Dict[str, List[str]] = Field(default_factory=dict)

    # Winner analysis
    winner: Optional[str] = None
    winning_metrics: List[str] = Field(default_factory=list)

    # Cost analysis
    cost_by_model: Dict[str, float] = Field(default_factory=dict)
    cost_efficiency: Dict[str, float] = Field(default_factory=dict)

    created_at: datetime = Field(default_factory=datetime.utcnow)


# ============== Dashboard/Report Models ==============

class MetricSummary(BaseModel):
    """Summary of a metric."""

    name: str
    current_value: float
    previous_value: Optional[float] = None
    change_percent: Optional[float] = None

    min_value: float = 0.0
    max_value: float = 0.0
    avg_value: float = 0.0
    std_dev: float = 0.0

    trend: Optional[str] = None  # "up", "down", "stable"


class ChartData(BaseModel):
    """Data for chart visualization."""

    chart_type: str  # "line", "bar", "pie", "scatter", "heatmap"
    title: str

    labels: List[str] = Field(default_factory=list)
    datasets: List[Dict[str, Any]] = Field(default_factory=list)

    x_label: Optional[str] = None
    y_label: Optional[str] = None

    options: Dict[str, Any] = Field(default_factory=dict)


class ReportSection(BaseModel):
    """Section of a report."""

    title: str
    content: str = ""

    metrics: List[MetricSummary] = Field(default_factory=list)
    charts: List[ChartData] = Field(default_factory=list)
    tables: List[Dict[str, Any]] = Field(default_factory=list)

    subsections: List["ReportSection"] = Field(default_factory=list)


class Report(BaseModel):
    """Complete evaluation report."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    description: str = ""

    # Report content
    sections: List[ReportSection] = Field(default_factory=list)

    # Summary
    executive_summary: str = ""
    key_findings: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)

    # Metadata
    format: ReportFormat = ReportFormat.HTML
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    generated_by: Optional[str] = None

    # Data sources
    experiment_ids: List[str] = Field(default_factory=list)
    benchmark_ids: List[str] = Field(default_factory=list)
    comparison_ids: List[str] = Field(default_factory=list)
