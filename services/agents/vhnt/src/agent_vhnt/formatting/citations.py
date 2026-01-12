"""Citation formatting for VHNT agent."""

import re
from typing import Optional, Tuple


def format_citations(text: str) -> str:
    """Format literary citations in text.

    Detects and formats citations from literary works with proper
    author attribution and work titles.

    Args:
        text: Text with potential citations

    Returns:
        Text with formatted citations
    """
    if not text:
        return text

    # Pattern for inline citations: "quote" (Author, "Work")
    # or "quote" - Author
    citation_patterns = [
        # "Quote" (Author, "Work")
        r'"([^"]+)"\s*\(([^,]+),\s*"([^"]+)"\)',
        # "Quote" - Author, "Work"
        r'"([^"]+)"\s*-\s*([^,]+),\s*"([^"]+)"',
        # "Quote" - Author
        r'"([^"]+)"\s*-\s*([^)]+)',
    ]

    for pattern in citation_patterns:
        def format_match(match: re.Match) -> str:
            groups = match.groups()
            quote = groups[0]

            if len(groups) == 3:
                author = groups[1].strip()
                work = groups[2].strip()
                return f'"{quote}"\n    ({author}, "{work}")'
            else:
                author = groups[1].strip()
                return f'"{quote}"\n    ({author})'

        text = re.sub(pattern, format_match, text)

    return text


def format_author_citation(quote: str, author: str, work: Optional[str] = None) -> str:
    """Format a citation with author and optionally work title.

    Args:
        quote: The quoted text
        author: Author name
        work: Work title (optional)

    Returns:
        Formatted citation
    """
    if work:
        return f'"{quote}"\n    ({author}, "{work}")'
    else:
        return f'"{quote}"\n    ({author})'


def extract_citation_info(text: str) -> Optional[Tuple[str, str, Optional[str]]]:
    """Extract citation information from text.

    Args:
        text: Text containing citation

    Returns:
        Tuple of (quote, author, work) or None if not found
    """
    # Try to extract quote, author, and work
    patterns = [
        r'"([^"]+)"\s*\(([^,]+),\s*"([^"]+)"\)',
        r'"([^"]+)"\s*-\s*([^,]+),\s*"([^"]+)"',
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return (match.group(1), match.group(2).strip(), match.group(3))

    # Try quote and author only
    pattern = r'"([^"]+)"\s*[-\(]\s*([^)]+)[\)]?'
    match = re.search(pattern, text)
    if match:
        return (match.group(1), match.group(2).strip(), None)

    return None


def format_bibliography_entry(author: str, work: str, year: Optional[int] = None, publisher: Optional[str] = None) -> str:
    """Format a bibliography entry.

    Args:
        author: Author name
        work: Work title
        year: Publication year (optional)
        publisher: Publisher name (optional)

    Returns:
        Formatted bibliography entry
    """
    parts = [author, f'"{work}"']

    if year:
        parts.append(f"({year})")

    if publisher:
        parts.append(publisher)

    return ". ".join(parts) + "."


def detect_citation_needed(text: str) -> bool:
    """Detect if text contains quotes that need citations.

    Args:
        text: Text to check

    Returns:
        True if citations needed, False otherwise
    """
    if not text:
        return False

    # Check for quotes without citations
    quotes = re.findall(r'"([^"]+)"', text)
    citations = re.findall(r'\([^)]+\)', text)

    # If we have quotes but no citations, or more quotes than citations
    if quotes and len(quotes) > len(citations):
        return True

    return False
