"""
Search KB MCP Tools Package
Provides knowledge base search functionality via MCP tools
"""
from .config import SearchKBConfig, get_config
from .embeddings import (
    EmbeddingService,
    SparseVector,
    get_embedding_service
)
from .service import (
    SearchKBService,
    SearchResult,
    get_search_kb_service
)
from .threshold import (
    dynamic_threshold_qa_bank,
    get_threshold_for_answer
)
from .reranker import (
    CrossEncoderReranker,
    RerankerResult,
    get_reranker
)
from .evaluation import (
    RAGEvaluator,
    EvaluationSample,
    EvaluationResult,
    EvaluationReport,
    EvaluationMetric,
    evaluate_rag_response,
    get_evaluator
)
from .query_expansion import (
    QueryExpander,
    EducationalQueryEnhancer,
    get_query_expander,
    get_query_enhancer
)
from .semantic_cache import (
    SemanticCache,
    SearchResultCache,
    get_search_cache
)
from .tools import (
    app,
    create_search_kb_tools,
    get_tool_definitions
)

__all__ = [
    # Config
    "SearchKBConfig",
    "get_config",

    # Embeddings
    "EmbeddingService",
    "SparseVector",
    "get_embedding_service",

    # Service
    "SearchKBService",
    "SearchResult",
    "get_search_kb_service",

    # Threshold
    "dynamic_threshold_qa_bank",
    "get_threshold_for_answer",

    # Reranker
    "CrossEncoderReranker",
    "RerankerResult",
    "get_reranker",

    # Evaluation (RAGAS)
    "RAGEvaluator",
    "EvaluationSample",
    "EvaluationResult",
    "EvaluationReport",
    "EvaluationMetric",
    "evaluate_rag_response",
    "get_evaluator",

    # Query Expansion
    "QueryExpander",
    "EducationalQueryEnhancer",
    "get_query_expander",
    "get_query_enhancer",

    # Semantic Cache
    "SemanticCache",
    "SearchResultCache",
    "get_search_cache",

    # Tools
    "app",
    "create_search_kb_tools",
    "get_tool_definitions",
]

__version__ = "0.1.0"
