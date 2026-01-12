"""Step-by-step tutorial formatting for Block agent."""

import re
from typing import List, Optional, Dict


def detect_step_markers(text: str) -> bool:
    """Detect if text contains step-by-step instructions.

    Args:
        text: Text to analyze

    Returns:
        True if text contains steps
    """
    # Check for numbered steps
    if re.search(r'^\s*\d+[\.)]\s+', text, re.MULTILINE):
        return True

    # Check for step keywords
    step_keywords = ["buoc", "step", "buoc 1", "step 1", "thu nhat", "first"]
    text_lower = text.lower()
    return any(kw in text_lower for kw in step_keywords)


def extract_steps(text: str) -> List[Dict[str, str]]:
    """Extract step-by-step instructions from text.

    Args:
        text: Text containing steps

    Returns:
        List of step dictionaries with number and description
    """
    steps = []

    # Pattern 1: "Buoc 1:" or "Step 1:" or "1."
    pattern = r'(?:Buoc|Step)\s+(\d+)[:\.]?\s*(.+?)(?=(?:Buoc|Step)\s+\d+|$)'
    matches = re.finditer(pattern, text, re.IGNORECASE | re.DOTALL)

    for match in matches:
        step_num = match.group(1)
        step_desc = match.group(2).strip()
        steps.append({
            "number": step_num,
            "description": step_desc,
        })

    # Pattern 2: Numbered list "1. ", "2. "
    if not steps:
        pattern2 = r'^\s*(\d+)[\.)]\s+(.+?)(?=^\s*\d+[\.)]|\Z)'
        matches2 = re.finditer(pattern2, text, re.MULTILINE | re.DOTALL)

        for match in matches2:
            step_num = match.group(1)
            step_desc = match.group(2).strip()
            steps.append({
                "number": step_num,
                "description": step_desc,
            })

    return steps


def format_step_by_step(text: str) -> str:
    """Format step-by-step instructions for better readability.

    Args:
        text: Text with step-by-step instructions

    Returns:
        Formatted text with enhanced step presentation
    """
    if not text:
        return text

    # Check if text contains steps
    if not detect_step_markers(text):
        return text

    # Extract steps
    steps = extract_steps(text)

    if not steps:
        return text

    # Build formatted output
    formatted_parts = []

    # Add header if text starts with steps
    if text.strip().startswith(("Buoc", "Step", "1.")):
        formatted_parts.append("## Hướng dẫn từng bước:\n")

    # Format each step
    for step in steps:
        step_num = step["number"]
        step_desc = step["description"]

        # Clean up description
        step_desc = step_desc.strip()

        # Format the step
        formatted_step = f"**Buoc {step_num}:** {step_desc}\n"
        formatted_parts.append(formatted_step)

    # If we successfully extracted steps, replace the original text
    if formatted_parts:
        # Try to preserve any text before the first step
        first_step_pattern = r'(?:Buoc|Step)\s+1[:\.]?|^\s*1[\.)]\s+'
        match = re.search(first_step_pattern, text, re.IGNORECASE | re.MULTILINE)

        if match:
            prefix = text[:match.start()].strip()
            if prefix and len(prefix) > 10:  # Only include substantial prefix
                formatted_parts.insert(0, f"{prefix}\n\n")

        return "".join(formatted_parts)

    return text


def create_tutorial_template(
    title: str,
    steps: List[str],
    materials: Optional[List[str]] = None,
    tips: Optional[List[str]] = None,
) -> str:
    """Create a formatted tutorial template.

    Args:
        title: Tutorial title
        steps: List of step descriptions
        materials: List of required materials/blocks
        tips: List of helpful tips

    Returns:
        Formatted tutorial text
    """
    parts = [f"# {title}\n"]

    # Materials section
    if materials:
        parts.append("\n## Can chuan bi:\n")
        for material in materials:
            parts.append(f"- {material}\n")

    # Steps section
    parts.append("\n## Cac buoc thuc hien:\n")
    for i, step in enumerate(steps, 1):
        parts.append(f"\n**Buoc {i}:** {step}\n")

    # Tips section
    if tips:
        parts.append("\n## Meo hay:\n")
        for tip in tips:
            parts.append(f"- {tip}\n")

    return "".join(parts)


def format_project_structure(text: str) -> str:
    """Format project structure descriptions.

    Args:
        text: Text containing project structure

    Returns:
        Formatted text with enhanced project structure
    """
    if not text:
        return text

    # Pattern for project components: "Sprite:", "Background:", etc.
    component_pattern = r'(Sprite|Background|Backdrop|Variable|Sound)s?\s*(\d*):\s*(.+?)(?=(?:Sprite|Background|Backdrop|Variable|Sound)s?\s*\d*:|$)'

    matches = re.finditer(component_pattern, text, re.IGNORECASE | re.DOTALL)

    components = []
    for match in matches:
        comp_type = match.group(1)
        comp_num = match.group(2)
        comp_desc = match.group(3).strip()

        if comp_num:
            components.append(f"**{comp_type} {comp_num}:** {comp_desc}")
        else:
            components.append(f"**{comp_type}:** {comp_desc}")

    if components:
        formatted = "\n### Cau truc du an:\n\n" + "\n\n".join(components)
        # Replace original text with formatted version
        start = re.search(component_pattern, text, re.IGNORECASE)
        if start:
            prefix = text[:start.start()].strip()
            if prefix:
                formatted = f"{prefix}\n\n{formatted}"
        return formatted

    return text
