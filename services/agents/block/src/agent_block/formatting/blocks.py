"""Block code formatting for Block agent."""

import re
from typing import Optional, List, Tuple


# Scratch block categories and their colors (for visual reference)
BLOCK_CATEGORIES = {
    "motion": "#4C97FF",      # Blue
    "looks": "#9966FF",       # Purple
    "sound": "#CF63CF",       # Pink
    "events": "#FFD500",      # Yellow
    "control": "#FFAB19",     # Orange
    "sensing": "#5CB1D6",     # Light Blue
    "operators": "#59C059",   # Green
    "variables": "#FF8C1A",   # Orange-red
    "my blocks": "#FF6680",   # Red
}


def detect_block_category(block_text: str) -> Optional[str]:
    """Detect block category from block description.

    Args:
        block_text: Block description text

    Returns:
        Category name or None
    """
    block_lower = block_text.lower()

    # Motion blocks
    if any(kw in block_lower for kw in ["move", "turn", "go to", "glide", "point", "change x", "change y", "x position", "y position"]):
        return "motion"

    # Looks blocks
    if any(kw in block_lower for kw in ["say", "think", "show", "hide", "switch costume", "switch backdrop", "size", "effect"]):
        return "looks"

    # Sound blocks
    if any(kw in block_lower for kw in ["play sound", "stop sound", "volume", "tempo"]):
        return "sound"

    # Events blocks
    if any(kw in block_lower for kw in ["when", "green flag", "key pressed", "sprite clicked", "backdrop", "broadcast"]):
        return "events"

    # Control blocks
    if any(kw in block_lower for kw in ["wait", "repeat", "forever", "if", "else", "stop", "clone"]):
        return "control"

    # Sensing blocks
    if any(kw in block_lower for kw in ["touching", "distance", "ask", "answer", "mouse", "loudness", "timer"]):
        return "sensing"

    # Operators blocks
    if any(kw in block_lower for kw in ["+", "-", "*", "/", "<", ">", "=", "and", "or", "not", "join", "letter", "length", "mod", "round"]):
        return "operators"

    # Variables blocks
    if any(kw in block_lower for kw in ["set", "change", "variable", "list", "add to list", "delete"]):
        return "variables"

    return None


def format_block_text(block_text: str, category: Optional[str] = None) -> str:
    """Format a single block description.

    Args:
        block_text: Block description
        category: Block category (auto-detected if None)

    Returns:
        Formatted block text
    """
    if not category:
        category = detect_block_category(block_text)

    # Clean up the block text
    block_text = block_text.strip()

    # Format based on category
    if category:
        return f"[{category}] {block_text}"
    else:
        return f"[block] {block_text}"


def extract_blocks_from_text(text: str) -> List[Tuple[str, str]]:
    """Extract block descriptions from text.

    Args:
        text: Text containing block descriptions

    Returns:
        List of (original_text, formatted_text) tuples
    """
    blocks = []

    # Pattern 1: [category] "description" or [category block] "description"
    pattern1 = r'\[([^\]]+)\]\s*"([^"]+)"'
    for match in re.finditer(pattern1, text):
        original = match.group(0)
        category = match.group(1).strip()
        description = match.group(2).strip()
        formatted = f"[{category}] {description}"
        blocks.append((original, formatted))

    # Pattern 2: "when ... " or "if ..." (event/control indicators)
    pattern2 = r'"(when\s+[^"]+)"'
    for match in re.finditer(pattern2, text):
        if match.group(0) not in [b[0] for b in blocks]:  # Avoid duplicates
            original = match.group(0)
            description = match.group(1).strip()
            formatted = f"[events] {description}"
            blocks.append((original, formatted))

    return blocks


def format_block_code(text: str) -> str:
    """Format block code descriptions in text.

    Finds block descriptions and formats them consistently.

    Args:
        text: Text with block descriptions

    Returns:
        Formatted text with proper block formatting
    """
    if not text:
        return text

    # Extract and format blocks
    blocks = extract_blocks_from_text(text)

    # Replace each block with formatted version
    for original, formatted in blocks:
        text = text.replace(original, formatted)

    # Format block code sections (``` blocks with Scratch/Blockly code)
    def format_block_section(match: re.Match) -> str:
        """Format a block code section."""
        lang = match.group(1) or ""
        code = match.group(2)

        # If it's a block-based language
        if lang.lower() in ["scratch", "blockly", "blocks", "makecode"]:
            # Process each line
            lines = code.split("\n")
            formatted_lines = []

            for line in lines:
                # Skip empty lines
                if not line.strip():
                    formatted_lines.append(line)
                    continue

                # Check if line already has category
                if line.strip().startswith("["):
                    formatted_lines.append(line)
                else:
                    # Try to detect category
                    category = detect_block_category(line)
                    if category:
                        formatted_lines.append(f"  [{category}] {line.strip()}")
                    else:
                        formatted_lines.append(line)

            return f"```{lang}\n" + "\n".join(formatted_lines) + "\n```"
        else:
            # Not a block language, return as-is
            return match.group(0)

    # Match code blocks with optional language
    pattern = r'```(\w*)\n(.*?)```'
    text = re.sub(pattern, format_block_section, text, flags=re.DOTALL)

    return text


def create_block_stack(blocks: List[str]) -> str:
    """Create a visual representation of stacked blocks.

    Args:
        blocks: List of block descriptions

    Returns:
        Formatted block stack
    """
    if not blocks:
        return ""

    stack_lines = ["```blocks"]

    for i, block in enumerate(blocks):
        # Detect indentation level based on control blocks
        indent = "  "
        if i > 0:
            prev_block = blocks[i-1].lower()
            if any(kw in prev_block for kw in ["repeat", "forever", "if"]):
                indent = "    "

        # Format the block
        category = detect_block_category(block)
        if category:
            stack_lines.append(f"{indent}[{category}] {block}")
        else:
            stack_lines.append(f"{indent}{block}")

    stack_lines.append("```")
    return "\n".join(stack_lines)
