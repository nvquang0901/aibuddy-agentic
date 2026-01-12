"""Prompt Chaining Package.

Chain multiple LLM calls with transformations, branching, and context accumulation.

Example usage:
    from prompt_chain import Chain, ChainBuilder, ChainExecutor

    # Build a chain
    chain = (
        ChainBuilder("summarize_and_analyze")
        .add_step("summarize")
        .prompt("Summarize this text: {input}")
        .then("analyze")
        .prompt("Analyze the key points: {summarize.output}")
        .then("conclude")
        .prompt("Based on the analysis, conclude: {analyze.output}")
        .build()
    )

    # Execute
    executor = ChainExecutor(llm)
    result = await executor.execute(chain, {"input": "Long text here..."})

    # Or use built-in chains
    from prompt_chain import get_builtin_chain
    summarize = get_builtin_chain("summarize", style="bullet_points")
"""

from prompt_chain.models import (
    Chain,
    ChainStep,
    ChainContext,
    StepResult,
    ChainResult,
    StepType,
    BranchCondition,
)
from prompt_chain.builder import ChainBuilder, chain, simple_chain
from prompt_chain.executor import ChainExecutor, execute_chain
from prompt_chain.transformers import (
    Transformer,
    JsonTransformer,
    ListTransformer,
    ExtractTransformer,
    RegexTransformer,
    TemplateTransformer,
    TransformerRegistry,
    get_registry,
    register_transformer,
    transform,
)
from prompt_chain.chains import (
    get_builtin_chain,
    list_builtin_chains,
    summarize_chain,
    analyze_chain,
    summarize_and_analyze_chain,
    question_answer_chain,
    extract_chain,
    translate_chain,
    classification_chain,
    rewrite_chain,
    critique_and_improve_chain,
    multi_perspective_chain,
    iterative_refinement_chain,
    map_reduce_chain,
    branching_chain,
)

__version__ = "0.1.0"

__all__ = [
    # Models
    "Chain",
    "ChainStep",
    "ChainContext",
    "StepResult",
    "ChainResult",
    "StepType",
    "BranchCondition",
    # Builder
    "ChainBuilder",
    "chain",
    "simple_chain",
    # Executor
    "ChainExecutor",
    "execute_chain",
    # Transformers
    "Transformer",
    "JsonTransformer",
    "ListTransformer",
    "ExtractTransformer",
    "RegexTransformer",
    "TemplateTransformer",
    "TransformerRegistry",
    "get_registry",
    "register_transformer",
    "transform",
    # Built-in chains
    "get_builtin_chain",
    "list_builtin_chains",
    "summarize_chain",
    "analyze_chain",
    "summarize_and_analyze_chain",
    "question_answer_chain",
    "extract_chain",
    "translate_chain",
    "classification_chain",
    "rewrite_chain",
    "critique_and_improve_chain",
    "multi_perspective_chain",
    "iterative_refinement_chain",
    "map_reduce_chain",
    "branching_chain",
]
