"""
Evaluation Package

Comprehensive evaluation and monitoring toolkit for LLM outputs.
Provides quality evaluation, hallucination detection, A/B testing,
benchmark suites, model comparison, and reporting capabilities.
"""

# Models
from .models import (
    # Enums
    QualityDimension,
    HallucinationType,
    GroundingStatus,
    ExperimentStatus,
    SignificanceLevel,
    BenchmarkCategory,
    ReportFormat,
    # Quality Models
    QualityScore,
    QualityResult,
    # Hallucination Models
    HallucinationSpan,
    GroundingCheck,
    HallucinationResult,
    # A/B Testing Models
    Variant,
    ExperimentConfig,
    ExperimentResult,
    # Pipeline Models
    TestCase,
    TestSuite,
    EvaluationResult,
    # Benchmark Models
    BenchmarkDataset,
    BenchmarkRun,
    # Comparison Models
    ModelInfo,
    ComparisonResult,
    # Report Models
    Report,
)

# Quality Evaluation
from .quality import (
    # Classes
    BLEUCalculator,
    ROUGECalculator,
    SemanticSimilarityCalculator,
    QualityEvaluator,
    RelevanceEvaluator,
    # Functions
    calculate_bleu,
    calculate_rouge,
    evaluate_quality,
    # Singletons
    get_quality_evaluator,
    get_relevance_evaluator,
)

# Hallucination Detection
from .hallucination import (
    # Classes
    ClaimExtractor,
    GroundingChecker,
    ContradictionDetector,
    FactChecker,
    HallucinationDetector,
    NLIHallucinationDetector,
    # Functions
    detect_hallucinations,
    check_grounding,
    # Singletons
    get_hallucination_detector,
    get_fact_checker,
)

# A/B Testing
from .ab_testing import (
    # Classes
    VariantAssigner,
    ExperimentManager,
    MultiArmedBandit,
    ThompsonSamplingBandit,
    # Functions
    create_experiment,
    get_variant,
    record_metric,
    get_experiment_results,
    welch_t_test,
    calculate_confidence_interval,
    get_significance_level,
    # Singletons
    get_experiment_manager,
)

# Evaluation Pipeline
from .pipeline import (
    # Base Classes
    Evaluator,
    ModelRunner,
    # Evaluators
    QualityScoreEvaluator,
    HallucinationEvaluator,
    ExactMatchEvaluator,
    LengthEvaluator,
    CustomEvaluator,
    # Pipeline
    TestSuiteManager,
    EvaluationPipeline,
    # Functions
    evaluate_text,
    # Singletons
    get_evaluation_pipeline,
)

# Benchmark Suite
from .benchmark import (
    # Classes
    BenchmarkRegistry,
    BenchmarkRunner,
    BenchmarkBuilder,
    # Standard Benchmarks
    create_reasoning_benchmark,
    create_knowledge_benchmark,
    create_instruction_following_benchmark,
    create_safety_benchmark,
    # Functions
    list_benchmarks,
    run_benchmark,
    # Singletons
    get_benchmark_registry,
    get_benchmark_runner,
)

# Model Comparator
from .comparator import (
    # Classes
    ModelRegistry,
    ModelComparator,
    SideBySideEvaluator,
    CostQualityAnalyzer,
    # Functions
    register_model,
    compare_models,
    # Singletons
    get_model_registry,
    get_model_comparator,
    get_side_by_side_evaluator,
    get_cost_quality_analyzer,
)

# Dashboard & Reporting
from .dashboard import (
    # Enums
    ChartType,
    MetricType,
    # Data Classes
    ChartConfig,
    ChartData,
    DashboardWidget,
    DashboardConfig,
    DashboardState,
    # Chart Generators
    ChartGenerator,
    PlotlyChartGenerator,
    MatplotlibChartGenerator,
    # Report Generators
    ReportGenerator,
    HTMLReportGenerator,
    JSONReportGenerator,
    MarkdownReportGenerator,
    # Builders
    DashboardBuilder,
    ReportBuilder,
    # Renderers
    DashboardRenderer,
    # Export Functions
    export_report,
    export_dashboard,
    # Convenience Functions
    create_quality_report,
    create_experiment_report,
    create_benchmark_report,
    create_comparison_report,
    create_evaluation_dashboard,
    # Singletons
    get_html_generator,
    get_json_generator,
    get_markdown_generator,
    get_dashboard_renderer,
)

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # === Models ===
    # Enums
    "QualityDimension",
    "HallucinationType",
    "GroundingStatus",
    "ExperimentStatus",
    "SignificanceLevel",
    "BenchmarkCategory",
    "ReportFormat",
    # Quality Models
    "QualityScore",
    "QualityResult",
    # Hallucination Models
    "HallucinationSpan",
    "GroundingCheck",
    "HallucinationResult",
    # A/B Testing Models
    "Variant",
    "ExperimentConfig",
    "ExperimentResult",
    # Pipeline Models
    "TestCase",
    "TestSuite",
    "EvaluationResult",
    # Benchmark Models
    "BenchmarkDataset",
    "BenchmarkRun",
    # Comparison Models
    "ModelInfo",
    "ComparisonResult",
    # Report Models
    "Report",
    # === Quality Evaluation ===
    "BLEUCalculator",
    "ROUGECalculator",
    "SemanticSimilarityCalculator",
    "QualityEvaluator",
    "RelevanceEvaluator",
    "calculate_bleu",
    "calculate_rouge",
    "evaluate_quality",
    "get_quality_evaluator",
    "get_relevance_evaluator",
    # === Hallucination Detection ===
    "ClaimExtractor",
    "GroundingChecker",
    "ContradictionDetector",
    "FactChecker",
    "HallucinationDetector",
    "NLIHallucinationDetector",
    "detect_hallucinations",
    "check_grounding",
    "get_hallucination_detector",
    "get_fact_checker",
    # === A/B Testing ===
    "VariantAssigner",
    "ExperimentManager",
    "MultiArmedBandit",
    "ThompsonSamplingBandit",
    "create_experiment",
    "get_variant",
    "record_metric",
    "get_experiment_results",
    "welch_t_test",
    "calculate_confidence_interval",
    "get_significance_level",
    "get_experiment_manager",
    # === Evaluation Pipeline ===
    "Evaluator",
    "ModelRunner",
    "QualityScoreEvaluator",
    "HallucinationEvaluator",
    "ExactMatchEvaluator",
    "LengthEvaluator",
    "CustomEvaluator",
    "TestSuiteManager",
    "EvaluationPipeline",
    "evaluate_text",
    "get_evaluation_pipeline",
    # === Benchmark Suite ===
    "BenchmarkRegistry",
    "BenchmarkRunner",
    "BenchmarkBuilder",
    "create_reasoning_benchmark",
    "create_knowledge_benchmark",
    "create_instruction_following_benchmark",
    "create_safety_benchmark",
    "list_benchmarks",
    "run_benchmark",
    "get_benchmark_registry",
    "get_benchmark_runner",
    # === Model Comparator ===
    "ModelRegistry",
    "ModelComparator",
    "SideBySideEvaluator",
    "CostQualityAnalyzer",
    "register_model",
    "compare_models",
    "get_model_registry",
    "get_model_comparator",
    "get_side_by_side_evaluator",
    "get_cost_quality_analyzer",
    # === Dashboard & Reporting ===
    "ChartType",
    "MetricType",
    "ChartConfig",
    "ChartData",
    "DashboardWidget",
    "DashboardConfig",
    "DashboardState",
    "ChartGenerator",
    "PlotlyChartGenerator",
    "MatplotlibChartGenerator",
    "ReportGenerator",
    "HTMLReportGenerator",
    "JSONReportGenerator",
    "MarkdownReportGenerator",
    "DashboardBuilder",
    "ReportBuilder",
    "DashboardRenderer",
    "export_report",
    "export_dashboard",
    "create_quality_report",
    "create_experiment_report",
    "create_benchmark_report",
    "create_comparison_report",
    "create_evaluation_dashboard",
    "get_html_generator",
    "get_json_generator",
    "get_markdown_generator",
    "get_dashboard_renderer",
]
