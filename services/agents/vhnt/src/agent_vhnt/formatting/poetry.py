"""Poetry formatting for VHNT agent."""

import re
from typing import Optional


def preserve_verse_structure(text: str) -> str:
    """Preserve verse structure in poetry.

    Ensures that line breaks in poetry are maintained and not
    converted to prose.

    Args:
        text: Text containing poetry

    Returns:
        Text with preserved verse structure
    """
    if not text:
        return text

    # Pattern to detect poetry blocks (multiple short lines, possibly rhyming)
    # This is a heuristic - looks for 2+ consecutive short lines
    lines = text.split('\n')
    result_lines = []
    in_poetry_block = False
    poetry_block = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Check if line might be poetry (short line, possibly with rhyme)
        is_poetry_line = (
            len(stripped) > 0 and
            len(stripped) < 80 and
            not stripped.endswith('.') and
            not stripped.endswith(':')
        )

        if is_poetry_line:
            if not in_poetry_block:
                in_poetry_block = True
                poetry_block = [line]
            else:
                poetry_block.append(line)
        else:
            # End of poetry block
            if in_poetry_block and len(poetry_block) >= 2:
                # Format as poetry block
                result_lines.append('\n'.join(poetry_block))
                poetry_block = []
            elif poetry_block:
                # Not enough lines for poetry, add as normal
                result_lines.extend(poetry_block)
                poetry_block = []

            in_poetry_block = False
            if stripped:
                result_lines.append(line)

    # Handle remaining poetry block
    if poetry_block:
        if len(poetry_block) >= 2:
            result_lines.append('\n'.join(poetry_block))
        else:
            result_lines.extend(poetry_block)

    return '\n'.join(result_lines)


def format_poetry(text: str) -> str:
    """Format poetry with proper verse structure.

    Detects poetry blocks and ensures they are formatted correctly
    with preserved line breaks and proper indentation.

    Args:
        text: Text potentially containing poetry

    Returns:
        Formatted text with proper poetry structure
    """
    if not text:
        return text

    # First preserve basic verse structure
    text = preserve_verse_structure(text)

    # Detect and format poetry blocks wrapped in quotes or markers
    # Pattern: Đoạn thơ / Thơ / Câu thơ followed by poetry
    poetry_markers = [
        r'(Đoạn thơ:|Thơ:|Câu thơ:|Bài thơ:)\s*\n((?:.+\n)+)',
        r'```poetry\n((?:.+\n)+)```',
        r'"""((?:.+\n)+)"""',
    ]

    for pattern in poetry_markers:
        def format_block(match: re.Match) -> str:
            if len(match.groups()) == 2:
                marker = match.group(1)
                poetry = match.group(2)
            else:
                marker = ""
                poetry = match.group(1)

            # Clean up poetry
            lines = [line.rstrip() for line in poetry.split('\n') if line.strip()]

            # Format with proper indentation
            formatted_lines = [f"    {line}" for line in lines]

            if marker:
                return f"{marker}\n" + '\n'.join(formatted_lines)
            else:
                return '\n'.join(formatted_lines)

        text = re.sub(pattern, format_block, text, flags=re.MULTILINE)

    return text


def format_verse_citation(poem_text: str, author: Optional[str] = None, title: Optional[str] = None) -> str:
    """Format a poetry citation with author and title.

    Args:
        poem_text: The poetry text
        author: Author name (optional)
        title: Poem/work title (optional)

    Returns:
        Formatted citation
    """
    lines = [line.strip() for line in poem_text.split('\n') if line.strip()]
    formatted_poem = '\n'.join(f"    {line}" for line in lines)

    result = formatted_poem

    if title or author:
        citation_parts = []
        if title:
            citation_parts.append(f'"{title}"')
        if author:
            citation_parts.append(author)

        citation = " - ".join(citation_parts)
        result = f"{formatted_poem}\n\n        ({citation})"

    return result


def detect_poetry_content(text: str) -> bool:
    """Detect if text contains poetry.

    Uses heuristics to determine if the text contains poetic content.

    Args:
        text: Text to analyze

    Returns:
        True if poetry detected, False otherwise
    """
    if not text:
        return False

    # Heuristics for poetry detection
    lines = [line.strip() for line in text.split('\n') if line.strip()]

    if len(lines) < 2:
        return False

    # Check average line length (poetry tends to have shorter lines)
    avg_length = sum(len(line) for line in lines) / len(lines)
    if avg_length > 100:
        return False

    # Check for poetry markers
    poetry_keywords = ['thơ', 'câu thơ', 'bài thơ', 'đoạn thơ', 'khổ thơ']
    text_lower = text.lower()
    if any(keyword in text_lower for keyword in poetry_keywords):
        return True

    # Check for consistent short lines (typical of poetry)
    short_lines = sum(1 for line in lines if 10 < len(line) < 60)
    if short_lines >= len(lines) * 0.7:
        return True

    return False
