"""Code block formatting for TTNT agent."""

import re
from typing import Optional

# Language hints for code blocks
CODE_LANGUAGES = {
    # Python
    "import numpy": "python",
    "import pandas": "python",
    "import torch": "python",
    "import tensorflow": "python",
    "import sklearn": "python",
    "import matplotlib": "python",
    "import seaborn": "python",
    "import keras": "python",
    "from sklearn": "python",
    "from tensorflow": "python",
    "from torch": "python",
    "def ": "python",
    "class ": "python",
    "async def": "python",
    "await ": "python",
    "np.": "python",
    "pd.": "python",
    "plt.": "python",
    "tf.": "python",
    "torch.": "python",
    "print(": "python",
    "range(": "python",
    "lambda ": "python",
    "if __name__": "python",

    # SQL
    "SELECT": "sql",
    "FROM": "sql",
    "WHERE": "sql",
    "INSERT INTO": "sql",
    "UPDATE": "sql",
    "DELETE FROM": "sql",
    "CREATE TABLE": "sql",
    "ALTER TABLE": "sql",
    "DROP TABLE": "sql",
    "JOIN": "sql",
    "GROUP BY": "sql",
    "ORDER BY": "sql",

    # JavaScript
    "console.log": "javascript",
    "function ": "javascript",
    "const ": "javascript",
    "let ": "javascript",
    "var ": "javascript",
    "=> {": "javascript",
    "document.": "javascript",
    "window.": "javascript",
    "require(": "javascript",
    "module.exports": "javascript",
    "async function": "javascript",

    # C/C++
    "#include": "cpp",
    "int main": "cpp",
    "std::": "cpp",
    "iostream": "cpp",
    "printf(": "c",
    "scanf(": "c",
    "malloc(": "c",

    # Java
    "System.out": "java",
    "public class": "java",
    "public static void main": "java",
    "private ": "java",
    "protected ": "java",
    "import java.": "java",

    # HTML/CSS
    "<!DOCTYPE": "html",
    "<html": "html",
    "<div": "html",
    "<script": "html",
    "color:": "css",
    "background:": "css",
    "margin:": "css",
    "padding:": "css",
    ".class": "css",
    "#id": "css",

    # Shell
    "#!/bin/bash": "bash",
    "echo ": "bash",
    "export ": "bash",
    "chmod ": "bash",
    "sudo ": "bash",
    "apt-get": "bash",
    "pip install": "bash",
    "conda ": "bash",

    # JSON/YAML
    '{"': "json",
    '"key":': "json",
    "---": "yaml",
    "apiVersion:": "yaml",
}


def detect_language(code: str, default: str = "python") -> str:
    """Detect programming language from code content.

    Args:
        code: Code content to analyze
        default: Default language if not detected

    Returns:
        Detected language name
    """
    code_lower = code.lower()

    # Check each pattern
    for pattern, lang in CODE_LANGUAGES.items():
        if pattern.lower() in code_lower:
            return lang

    # Default to python for TTNT (AI/ML focus)
    return default


def format_code_blocks_smart(text: str, default_language: str = "python") -> str:
    """Format code blocks with language detection.

    Finds code blocks without language hints and adds appropriate
    language based on content detection.

    Args:
        text: Text with code blocks
        default_language: Default language for undetected code

    Returns:
        Formatted text with proper language hints
    """
    if not text:
        return text

    def replace_code_block(match: re.Match) -> str:
        """Replace code block with proper language hint."""
        existing_lang = match.group(1) or ""
        code = match.group(2)

        # If already has language, keep it
        if existing_lang.strip():
            return match.group(0)

        # Detect language
        detected_lang = detect_language(code, default_language)
        return f"```{detected_lang}\n{code}```"

    # Match code blocks with optional language
    # Pattern: ```optional_lang\n...code...```
    pattern = r'```(\w*)\n(.*?)```'
    text = re.sub(pattern, replace_code_block, text, flags=re.DOTALL)

    return text
