"""Built-in chain templates for common use cases."""

from typing import Any, Dict, List, Optional

from prompt_chain.builder import ChainBuilder, chain
from prompt_chain.models import Chain


def summarize_chain(
    name: str = "summarize",
    max_length: Optional[int] = None,
    style: str = "concise",
) -> Chain:
    """Create a summarization chain.

    Args:
        name: Chain name
        max_length: Optional max summary length
        style: Summary style (concise, detailed, bullet_points)

    Returns:
        Summarization chain
    """
    length_instruction = f" Keep it under {max_length} words." if max_length else ""

    style_instructions = {
        "concise": "Be concise and focus on key points.",
        "detailed": "Provide a detailed summary with context.",
        "bullet_points": "Format as bullet points.",
    }
    style_instruction = style_instructions.get(style, style_instructions["concise"])

    return (
        chain(name)
        .describe("Summarize text content")
        .add_step("summarize")
        .prompt(
            f"Summarize the following text. {style_instruction}{length_instruction}\n\n"
            "Text: {input}"
        )
        .build()
    )


def analyze_chain(
    name: str = "analyze",
    aspects: Optional[List[str]] = None,
) -> Chain:
    """Create an analysis chain.

    Args:
        name: Chain name
        aspects: Specific aspects to analyze

    Returns:
        Analysis chain
    """
    aspects_instruction = ""
    if aspects:
        aspects_instruction = f" Focus on these aspects: {', '.join(aspects)}."

    return (
        chain(name)
        .describe("Analyze text content")
        .add_step("analyze")
        .prompt(
            f"Analyze the following text.{aspects_instruction} "
            "Identify key themes, patterns, and insights.\n\n"
            "Text: {input}"
        )
        .then("structure")
        .prompt(
            "Structure the analysis into clear sections:\n\n"
            "Analysis: {analyze.output}"
        )
        .to_json()
        .build()
    )


def summarize_and_analyze_chain(
    name: str = "summarize_and_analyze",
) -> Chain:
    """Create a chain that summarizes then analyzes.

    Args:
        name: Chain name

    Returns:
        Combined chain
    """
    return (
        chain(name)
        .describe("Summarize and analyze text")
        .add_step("summarize")
        .prompt(
            "Provide a concise summary of the following text:\n\n"
            "Text: {input}"
        )
        .then("analyze")
        .prompt(
            "Based on this summary, provide a detailed analysis of the key points "
            "and their implications:\n\n"
            "Summary: {summarize.output}"
        )
        .then("conclude")
        .prompt(
            "Draw conclusions and recommendations based on the analysis:\n\n"
            "Analysis: {analyze.output}"
        )
        .build()
    )


def question_answer_chain(
    name: str = "qa",
    include_reasoning: bool = True,
) -> Chain:
    """Create a question-answering chain.

    Args:
        name: Chain name
        include_reasoning: Include step-by-step reasoning

    Returns:
        Q&A chain
    """
    builder = chain(name).describe("Answer questions with context")

    if include_reasoning:
        builder = (
            builder.add_step("reason")
            .prompt(
                "Think through this question step by step:\n\n"
                "Context: {context}\n\n"
                "Question: {question}"
            )
            .then("answer")
            .prompt(
                "Based on your reasoning, provide a clear and direct answer:\n\n"
                "Reasoning: {reason.output}\n\n"
                "Provide your final answer:"
            )
        )
    else:
        builder = builder.add_step("answer").prompt(
            "Answer this question based on the context:\n\n"
            "Context: {context}\n\n"
            "Question: {question}"
        )

    return builder.build()


def extract_chain(
    name: str = "extract",
    fields: List[str] = None,
    output_format: str = "json",
) -> Chain:
    """Create an extraction chain.

    Args:
        name: Chain name
        fields: Fields to extract
        output_format: Output format (json, list, text)

    Returns:
        Extraction chain
    """
    fields = fields or ["entities", "dates", "numbers", "key_facts"]
    fields_str = ", ".join(fields)

    format_instruction = {
        "json": "Output as JSON.",
        "list": "Output as a bulleted list.",
        "text": "Output as plain text.",
    }.get(output_format, "Output as JSON.")

    builder = (
        chain(name)
        .describe(f"Extract {fields_str} from text")
        .add_step("extract")
        .prompt(
            f"Extract the following from the text: {fields_str}.\n"
            f"{format_instruction}\n\n"
            "Text: {input}"
        )
    )

    if output_format == "json":
        builder = builder.to_json()

    return builder.build()


def translate_chain(
    name: str = "translate",
    target_language: str = "English",
    preserve_formatting: bool = True,
) -> Chain:
    """Create a translation chain.

    Args:
        name: Chain name
        target_language: Target language
        preserve_formatting: Preserve original formatting

    Returns:
        Translation chain
    """
    formatting_instruction = " Preserve the original formatting and structure." if preserve_formatting else ""

    return (
        chain(name)
        .describe(f"Translate to {target_language}")
        .add_step("translate")
        .prompt(
            f"Translate the following text to {target_language}.{formatting_instruction}\n\n"
            "Text: {input}"
        )
        .build()
    )


def classification_chain(
    name: str = "classify",
    categories: List[str] = None,
    multi_label: bool = False,
) -> Chain:
    """Create a classification chain.

    Args:
        name: Chain name
        categories: Categories to classify into
        multi_label: Allow multiple categories

    Returns:
        Classification chain
    """
    categories = categories or ["positive", "negative", "neutral"]
    categories_str = ", ".join(categories)

    label_instruction = (
        "Select one or more applicable categories."
        if multi_label
        else "Select exactly one category."
    )

    return (
        chain(name)
        .describe(f"Classify into {categories_str}")
        .add_step("classify")
        .prompt(
            f"Classify the following text into these categories: {categories_str}.\n"
            f"{label_instruction} Respond with only the category name(s).\n\n"
            "Text: {input}"
        )
        .then("format")
        .prompt(
            "Format the classification result as JSON with 'category' and 'confidence' fields:\n\n"
            "Classification: {classify.output}"
        )
        .to_json()
        .build()
    )


def rewrite_chain(
    name: str = "rewrite",
    style: str = "professional",
    tone: Optional[str] = None,
) -> Chain:
    """Create a rewriting chain.

    Args:
        name: Chain name
        style: Writing style
        tone: Desired tone

    Returns:
        Rewriting chain
    """
    tone_instruction = f" Use a {tone} tone." if tone else ""

    return (
        chain(name)
        .describe(f"Rewrite in {style} style")
        .add_step("rewrite")
        .prompt(
            f"Rewrite the following text in a {style} style.{tone_instruction}\n\n"
            "Original text: {input}"
        )
        .build()
    )


def critique_and_improve_chain(
    name: str = "critique_improve",
    criteria: Optional[List[str]] = None,
) -> Chain:
    """Create a chain that critiques then improves content.

    Args:
        name: Chain name
        criteria: Criteria for critique

    Returns:
        Critique and improve chain
    """
    criteria = criteria or ["clarity", "accuracy", "completeness", "structure"]
    criteria_str = ", ".join(criteria)

    return (
        chain(name)
        .describe("Critique and improve content")
        .add_step("critique")
        .prompt(
            f"Critique the following content based on these criteria: {criteria_str}.\n"
            "Be specific about strengths and weaknesses.\n\n"
            "Content: {input}"
        )
        .then("improve")
        .prompt(
            "Based on the critique, provide an improved version of the content:\n\n"
            "Original: {input}\n\n"
            "Critique: {critique.output}"
        )
        .build()
    )


def multi_perspective_chain(
    name: str = "multi_perspective",
    perspectives: Optional[List[str]] = None,
) -> Chain:
    """Create a chain that analyzes from multiple perspectives.

    Args:
        name: Chain name
        perspectives: Perspectives to analyze from

    Returns:
        Multi-perspective chain
    """
    perspectives = perspectives or ["optimistic", "pessimistic", "pragmatic"]

    builder = chain(name).describe("Analyze from multiple perspectives")

    # Add a step for each perspective
    for i, perspective in enumerate(perspectives):
        step_id = f"perspective_{perspective}"
        builder = builder.add_step(step_id).prompt(
            f"Analyze the following from a {perspective} perspective:\n\n"
            "Topic: {input}"
        )
        if i < len(perspectives) - 1:
            builder = builder.then(f"perspective_{perspectives[i + 1]}")

    # Add synthesis step
    perspective_refs = " ".join(
        f"{{perspective_{p}.output}}" for p in perspectives
    )
    builder = (
        builder.then("synthesize")
        .prompt(
            "Synthesize these perspectives into a balanced view:\n\n"
            + "\n\n".join(
                f"{p.capitalize()}: {{perspective_{p}.output}}"
                for p in perspectives
            )
        )
    )

    return builder.build()


def iterative_refinement_chain(
    name: str = "iterative_refine",
    iterations: int = 2,
    criteria: str = "quality and clarity",
) -> Chain:
    """Create an iterative refinement chain.

    Args:
        name: Chain name
        iterations: Number of refinement iterations
        criteria: Refinement criteria

    Returns:
        Iterative refinement chain
    """
    builder = (
        chain(name)
        .describe("Iteratively refine content")
        .add_step("initial")
        .prompt("Create initial content based on:\n\n{input}")
    )

    prev_step = "initial"
    for i in range(iterations):
        step_id = f"refine_{i + 1}"
        builder = (
            builder.then(step_id)
            .prompt(
                f"Refine this content to improve {criteria}. "
                f"This is iteration {i + 1} of {iterations}.\n\n"
                f"Current version: {{{prev_step}.output}}"
            )
        )
        prev_step = step_id

    return builder.build()


def map_reduce_chain(
    name: str = "map_reduce",
    map_prompt: str = "Process this item: {item}",
    reduce_prompt: str = "Combine these results: {results}",
) -> Chain:
    """Create a map-reduce style chain.

    Args:
        name: Chain name
        map_prompt: Prompt for map step (uses {item})
        reduce_prompt: Prompt for reduce step (uses {results})

    Returns:
        Map-reduce chain
    """
    return (
        chain(name)
        .describe("Map-reduce processing")
        .add_step("map")
        .loop(over="items", step="process_item")
        .then("process_item")
        .prompt(map_prompt)
        .then("reduce")
        .aggregate(from_steps=["map"], strategy="list")
        .then("final")
        .prompt(reduce_prompt.replace("{results}", "{reduce.output}"))
        .build()
    )


def branching_chain(
    name: str = "branching",
    branch_field: str = "type",
    branches: Dict[str, str] = None,
    default_prompt: str = "Process: {input}",
) -> Chain:
    """Create a branching chain based on input type.

    Args:
        name: Chain name
        branch_field: Field to branch on
        branches: Dict of value -> prompt template
        default_prompt: Default prompt if no branch matches

    Returns:
        Branching chain
    """
    branches = branches or {
        "question": "Answer this question: {input}",
        "command": "Execute this command: {input}",
        "statement": "Respond to this statement: {input}",
    }

    builder = (
        chain(name)
        .describe("Branch based on input type")
        .add_step("classifier")
        .prompt(
            f"Classify the input into one of these types: {', '.join(branches.keys())}.\n"
            "Respond with only the type name.\n\n"
            "Input: {input}"
        )
    )

    # Add branch step
    branch_step = builder.then("branch")
    for value, _ in branches.items():
        branch_step = branch_step.branch_if_contains(
            "classifier.output", value, f"handle_{value}"
        )
    branch_step = branch_step.default_next("handle_default")

    # Add handler steps
    for value, prompt in branches.items():
        builder = builder.add_step(f"handle_{value}").prompt(prompt)

    # Add default handler
    builder = builder.add_step("handle_default").prompt(default_prompt)

    return builder.build()


# Registry of built-in chains
BUILTIN_CHAINS = {
    "summarize": summarize_chain,
    "analyze": analyze_chain,
    "summarize_and_analyze": summarize_and_analyze_chain,
    "qa": question_answer_chain,
    "extract": extract_chain,
    "translate": translate_chain,
    "classify": classification_chain,
    "rewrite": rewrite_chain,
    "critique_improve": critique_and_improve_chain,
    "multi_perspective": multi_perspective_chain,
    "iterative_refine": iterative_refinement_chain,
    "map_reduce": map_reduce_chain,
    "branching": branching_chain,
}


def get_builtin_chain(
    name: str,
    **kwargs,
) -> Chain:
    """Get a built-in chain by name.

    Args:
        name: Chain name
        **kwargs: Chain-specific configuration

    Returns:
        Configured chain

    Raises:
        ValueError: If chain not found
    """
    factory = BUILTIN_CHAINS.get(name)
    if not factory:
        available = ", ".join(BUILTIN_CHAINS.keys())
        raise ValueError(f"Unknown chain: {name}. Available: {available}")

    return factory(**kwargs)


def list_builtin_chains() -> List[str]:
    """List available built-in chain names.

    Returns:
        List of chain names
    """
    return list(BUILTIN_CHAINS.keys())
