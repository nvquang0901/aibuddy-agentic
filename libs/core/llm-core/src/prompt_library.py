"""
Prompt Library for AI Buddy
Manages loading, caching, and rendering of prompt templates
with LRU eviction to prevent memory leaks
"""
import os
import re
import yaml
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, List
from functools import lru_cache
import structlog

logger = structlog.get_logger(__name__)


class PromptMetadata:
    """Metadata parsed from YAML frontmatter"""

    def __init__(
        self,
        name: str = "",
        version: str = "1.0.0",
        author: str = "",
        description: str = "",
        variables: List[str] = None,
        **kwargs
    ):
        self.name = name
        self.version = version
        self.author = author
        self.description = description
        self.variables = variables or []
        self.extra = kwargs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "author": self.author,
            "description": self.description,
            "variables": self.variables,
            **self.extra
        }


class PromptLibrary:
    """
    Prompt Library for loading and rendering prompt templates

    Features:
    - Load prompts from markdown files with YAML frontmatter
    - Cache prompts for fast access with LRU eviction
    - Render templates with variable substitution
    - Support {{include:path}} directives
    - Max cache size to prevent memory leaks
    """

    MAX_CACHE_SIZE = 5000  # Maximum number of cached prompts

    def __init__(self, base_path: str = None, max_cache_size: int = None):
        """
        Initialize PromptLibrary

        Args:
            base_path: Root path for prompt files. Defaults to prompts/ directory
            max_cache_size: Maximum cache entries (default 5000)
        """
        if base_path:
            self.base_path = Path(base_path)
        else:
            # Default to prompts/ relative to this file
            self.base_path = Path(__file__).parent.parent / "prompts"

        self.max_cache_size = max_cache_size or self.MAX_CACHE_SIZE
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._metadata_cache: OrderedDict[str, PromptMetadata] = OrderedDict()

        logger.info(
            "prompt_library_initialized",
            base_path=str(self.base_path),
            max_cache_size=self.max_cache_size
        )

    def load(self, path: str) -> str:
        """
        Load raw prompt content from file with LRU caching

        Args:
            path: Relative path from base_path (e.g., "base/personality.md")

        Returns:
            Raw prompt content as string
        """
        # Check cache first
        if path in self._cache:
            # Move to end for LRU tracking
            self._cache.move_to_end(path)
            self._metadata_cache.move_to_end(path)
            logger.debug("cache_hit", path=path)
            return self._cache[path]

        # Load from file
        full_path = self.base_path / path

        if not full_path.exists():
            logger.error("prompt_not_found", path=str(full_path))
            raise FileNotFoundError(f"Prompt not found: {full_path}")

        with open(full_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Parse frontmatter and content
        content, metadata = self._parse_frontmatter(content)

        # Resolve includes
        content = self._resolve_includes(content)

        # Evict oldest entries if at capacity
        while len(self._cache) >= self.max_cache_size:
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)
            self._metadata_cache.pop(oldest_key, None)
            logger.debug("cache_evicted", path=oldest_key)

        # Cache with LRU tracking
        self._cache[path] = content
        self._metadata_cache[path] = metadata

        logger.info("prompt_loaded", path=path, metadata=metadata.name)
        return content

    def render(self, path: str, variables: Dict[str, Any] = None) -> str:
        """
        Load and render prompt with variable substitution

        Args:
            path: Relative path to prompt file
            variables: Dictionary of variables to substitute

        Returns:
            Rendered prompt string
        """
        content = self.load(path)
        variables = variables or {}

        # Simple variable substitution using {variable_name}
        for key, value in variables.items():
            placeholder = "{" + key + "}"
            content = content.replace(placeholder, str(value))

        return content

    def get_metadata(self, path: str) -> PromptMetadata:
        """
        Get metadata for a prompt

        Args:
            path: Relative path to prompt file

        Returns:
            PromptMetadata object
        """
        # Ensure prompt is loaded
        if path not in self._metadata_cache:
            self.load(path)

        return self._metadata_cache.get(path, PromptMetadata())

    def invalidate_cache(self, path: str = None):
        """
        Invalidate cache for a specific path or all paths

        Args:
            path: Specific path to invalidate, or None for all
        """
        if path:
            self._cache.pop(path, None)
            self._metadata_cache.pop(path, None)
            logger.info("cache_invalidated", path=path)
        else:
            self._cache.clear()
            self._metadata_cache.clear()
            logger.info("cache_cleared")

    def list_prompts(self, category: str = None) -> List[str]:
        """
        List available prompts

        Args:
            category: Optional category (base, grade, subject, task)

        Returns:
            List of prompt paths
        """
        if category:
            search_path = self.base_path / category
        else:
            search_path = self.base_path

        prompts = []
        for path in search_path.rglob("*.md"):
            rel_path = path.relative_to(self.base_path)
            prompts.append(str(rel_path))

        return sorted(prompts)

    def _parse_frontmatter(self, content: str) -> tuple[str, PromptMetadata]:
        """
        Parse YAML frontmatter from markdown content

        Returns:
            Tuple of (content without frontmatter, PromptMetadata)
        """
        # Check for frontmatter
        if not content.startswith("---"):
            return content, PromptMetadata()

        # Find end of frontmatter
        lines = content.split("\n")
        end_index = -1

        for i, line in enumerate(lines[1:], start=1):
            if line.strip() == "---":
                end_index = i
                break

        if end_index == -1:
            return content, PromptMetadata()

        # Parse YAML
        frontmatter_text = "\n".join(lines[1:end_index])
        body = "\n".join(lines[end_index + 1:]).strip()

        try:
            data = yaml.safe_load(frontmatter_text) or {}
            metadata = PromptMetadata(**data)
        except yaml.YAMLError as e:
            logger.warning("frontmatter_parse_error", error=str(e))
            metadata = PromptMetadata()

        return body, metadata

    def _resolve_includes(self, content: str) -> str:
        """
        Resolve {{include:path}} directives

        Args:
            content: Content with include directives

        Returns:
            Content with includes resolved
        """
        pattern = r"\{\{include:([^}]+)\}\}"

        def replace_include(match):
            include_path = match.group(1).strip()
            try:
                # Load included content (without caching to avoid loops)
                full_path = self.base_path / include_path

                if not full_path.exists():
                    logger.warning("include_not_found", path=include_path)
                    return f"[Include not found: {include_path}]"

                with open(full_path, "r", encoding="utf-8") as f:
                    included = f.read()

                # Parse frontmatter from included file
                included, _ = self._parse_frontmatter(included)

                return included

            except Exception as e:
                logger.error("include_error", path=include_path, error=str(e))
                return f"[Include error: {include_path}]"

        return re.sub(pattern, replace_include, content)

    def get_grade_prompt(self, grade: int) -> str:
        """
        Get appropriate grade-level prompt

        Args:
            grade: Grade level (1-12)

        Returns:
            Grade prompt content
        """
        if grade <= 3:
            path = "grade/grade_1_3.md"
        elif grade <= 9:
            path = "grade/grade_4_9.md"
        else:
            path = "grade/grade_10_12.md"

        return self.load(path)

    def get_subject_prompt(self, subject: str) -> str:
        """
        Get subject-specific prompt

        Args:
            subject: Subject code (ttnt, vhnt, htlt, sd, block)

        Returns:
            Subject prompt content
        """
        valid_subjects = ["ttnt", "vhnt", "htlt", "sd", "block"]

        if subject.lower() not in valid_subjects:
            logger.warning("invalid_subject", subject=subject)
            raise ValueError(f"Invalid subject: {subject}")

        return self.load(f"subject/{subject.lower()}.md")

    def get_task_prompt(self, task: str) -> str:
        """
        Get task-specific prompt

        Args:
            task: Task type (question_answering, quiz_creation, quiz_evaluation, qa_bank)

        Returns:
            Task prompt content
        """
        valid_tasks = ["question_answering", "quiz_creation", "quiz_evaluation", "qa_bank"]

        if task.lower() not in valid_tasks:
            logger.warning("invalid_task", task=task)
            raise ValueError(f"Invalid task: {task}")

        return self.load(f"task/{task.lower()}.md")

    def compose_prompt(
        self,
        subject: str,
        grade: int,
        task: str,
        variables: Dict[str, Any] = None
    ) -> str:
        """
        Compose a complete prompt from multiple components

        Formula: BASE + GRADE + SUBJECT + TASK

        Args:
            subject: Subject code
            grade: Grade level
            task: Task type
            variables: Variables for template substitution

        Returns:
            Composed prompt string
        """
        variables = variables or {}

        # Load components
        base_prompt = self.load("base/personality.md")
        grade_prompt = self.get_grade_prompt(grade)
        subject_prompt = self.get_subject_prompt(subject)
        task_prompt = self.get_task_prompt(task)

        # Compose
        composed = f"""
{base_prompt}

---
# Communication Style (Grade {grade})
{grade_prompt}

---
# Subject Context: {subject.upper()}
{subject_prompt}

---
# Task Instructions: {task}
{task_prompt}
"""

        # Render variables
        for key, value in variables.items():
            placeholder = "{" + key + "}"
            composed = composed.replace(placeholder, str(value))

        return composed.strip()


# Global instance
_prompt_library: Optional[PromptLibrary] = None


def get_prompt_library() -> PromptLibrary:
    """Get or create global PromptLibrary instance"""
    global _prompt_library

    if _prompt_library is None:
        _prompt_library = PromptLibrary()

    return _prompt_library


def load_prompt(path: str) -> str:
    """Convenience function to load a prompt"""
    return get_prompt_library().load(path)


def render_prompt(path: str, variables: Dict[str, Any] = None) -> str:
    """Convenience function to render a prompt"""
    return get_prompt_library().render(path, variables)
