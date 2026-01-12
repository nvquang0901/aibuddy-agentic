"""Math notation formatting for TTNT agent."""

import re


def format_math_notation(text: str) -> str:
    """Format math notation for better display.

    Formats:
    - Big O notation: O(n), O(log n), O(n^2)
    - Subscripts: x_1 -> x₁ (optional, can be adjusted)
    - Common math symbols

    Args:
        text: Text with math formulas

    Returns:
        Formatted text
    """
    if not text:
        return text

    # Format Big O notation - ensure consistent formatting
    # O(n), O(log n), O(n log n), O(n^2), O(2^n), O(n!)
    text = re.sub(r'\bO\s*\(\s*([^)]+)\s*\)', r'O(\1)', text)

    # Format Theta notation
    text = re.sub(r'\bΘ\s*\(\s*([^)]+)\s*\)', r'Θ(\1)', text)

    # Format Omega notation
    text = re.sub(r'\bΩ\s*\(\s*([^)]+)\s*\)', r'Ω(\1)', text)

    # Format common complexity expressions
    text = re.sub(r'\blog\s*n\b', r'log n', text)
    text = re.sub(r'\bn\s*log\s*n\b', r'n log n', text)

    # Format subscripts in variable names (optional)
    # x_1 -> x₍1₎ (using parenthesized digits for visibility)
    # This is a simple approach; more complex formatting would need LaTeX
    subscript_map = {
        '0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄',
        '5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉',
        'i': 'ᵢ', 'j': 'ⱼ', 'n': 'ₙ', 'm': 'ₘ',
    }

    def format_subscript(match: re.Match) -> str:
        """Format subscript notation."""
        base = match.group(1)
        sub = match.group(2)
        # Convert to subscript if possible
        formatted_sub = ''.join(subscript_map.get(c, f'₍{c}₎') for c in sub)
        return f"{base}{formatted_sub}"

    # Match variable_subscript patterns (e.g., x_1, a_n)
    text = re.sub(r'(\w)_(\d+|\w)', format_subscript, text)

    # Format superscripts for powers (simple cases)
    superscript_map = {
        '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
        '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
        'n': 'ⁿ',
    }

    def format_superscript(match: re.Match) -> str:
        """Format superscript for powers."""
        base = match.group(1)
        sup = match.group(2)
        if sup in superscript_map:
            return f"{base}{superscript_map[sup]}"
        return match.group(0)

    # Match n^2, n^3 etc. but not inside code blocks
    text = re.sub(r'(\w)\^(\d|n)(?![a-zA-Z])', format_superscript, text)

    return text
