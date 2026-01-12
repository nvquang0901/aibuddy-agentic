# Preprocessing Package

Preprocessing pipeline for AI Buddy agents. Provides input normalization, intent detection, and KB prefetching.

## Installation

```bash
pip install -e packages/preprocessing
```

## Quick Start

```python
from preprocessing import PreprocessingPipeline, Intent

# Create pipeline
pipeline = PreprocessingPipeline(
    intent_detection_mode="hybrid",
    kb_search_strategy="prefetch_plus_llm",
    mcp_client=your_mcp_client,
)

# Process user input
result = await pipeline.process({
    "query": "Machine learning là gì?",
    "subject": "ttnt",
    "grade": 10,
})

print(f"Intent: {result['intent']}")
print(f"KB Results: {len(result['kb_results'])}")
print(f"Context: {result['kb_context'][:100]}...")
```

## Components

### Input Normalizer

Normalizes user input for consistent processing:

```python
from preprocessing import InputNormalizer, normalize_input

normalizer = InputNormalizer()
text = normalizer.normalize("  Hello   World  ")  # "Hello World"

# Or use convenience function
text = normalize_input("  Hello   World  ")
```

### Intent Detection

Keyword-based and hybrid intent detection:

```python
from preprocessing import KeywordIntentDetector, HybridIntentDetector

# Keyword only (deterministic)
detector = KeywordIntentDetector()
result = detector.detect("Tạo quiz về Python")
print(result.intent)  # "quiz_creation"

# Hybrid (keyword + LLM fallback)
detector = HybridIntentDetector(
    mode="hybrid",
    confidence_threshold=0.8,
    llm_client=your_llm_client,
)
result = await detector.detect("Some complex query")
```

Supported intents:
- `question_answering` - Learning questions (default)
- `quiz_creation` - Creating quizzes
- `quiz_evaluation` - Evaluating answers
- `chitchat` - Casual conversation

### KB Prefetcher

Prefetches knowledge base content:

```python
from preprocessing import KBPrefetcher

prefetcher = KBPrefetcher(
    strategy="prefetch_plus_llm",
    mcp_client=your_mcp_client,
    max_additional_searches=2,
)

result = await prefetcher.prefetch(
    query="Machine learning",
    intent="question_answering",
    subject="ttnt",
)

print(f"Results: {len(result.results)}")
print(f"Remaining searches: {result.remaining_searches}")
```

Strategies:
- `always` - Always prefetch KB
- `intent_based` - Prefetch only for learning intents
- `llm_decides` - No prefetch, let LLM decide
- `prefetch_plus_llm` - Prefetch + allow additional searches

### Context Composer

Composes context for LLM prompts:

```python
from preprocessing import ContextComposer

composer = ContextComposer()
context = composer.compose(
    kb_results=kb_results,
    hints_given=1,
    max_hints=3,
    grade=10,
)
```

## Pipeline Output

The `PreprocessedState` contains:

```python
{
    # Original input
    "original_query": str,
    "normalized_query": str,

    # Intent detection
    "intent": str,
    "intent_confidence": float,
    "intent_method": str,

    # KB prefetch
    "kb_results": List[Dict],
    "kb_context": str,
    "kb_search_remaining": int,

    # Hint tracking
    "hints_given": int,
    "max_hints": int,
    "is_hint_request": bool,

    # Metadata
    "subject": str,
    "grade": int,
    "session_id": str,
    "metadata": Dict,
}
```

## Keywords

Available keyword sets:

```python
from preprocessing import (
    QUIZ_CREATION_KEYWORDS,
    QUIZ_EVALUATION_KEYWORDS,
    CHITCHAT_KEYWORDS,
    HINT_KEYWORDS,
)
```

## License

MIT
