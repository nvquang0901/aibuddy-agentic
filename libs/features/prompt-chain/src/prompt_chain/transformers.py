"""Output transformers for prompt chain steps."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel


class Transformer(ABC):
    """Base class for output transformers."""

    @abstractmethod
    def transform(self, output: str, config: Dict[str, Any]) -> Any:
        """Transform the output.

        Args:
            output: Raw output string
            config: Transformer configuration

        Returns:
            Transformed output
        """
        pass

    @classmethod
    def get_name(cls) -> str:
        """Get transformer name for registration."""
        return cls.__name__.replace("Transformer", "").lower()


class JsonTransformer(Transformer):
    """Transform output to JSON/dict."""

    def transform(self, output: str, config: Dict[str, Any]) -> Any:
        """Parse JSON from output.

        Args:
            output: Raw output (may contain markdown code blocks)
            config: Configuration options:
                - extract_from_markdown: bool - Extract from ```json blocks
                - default: Any - Default value if parsing fails
                - strict: bool - Raise error on failure

        Returns:
            Parsed JSON object
        """
        extract_markdown = config.get("extract_from_markdown", True)
        default = config.get("default", None)
        strict = config.get("strict", False)

        text = output.strip()

        # Try to extract from markdown code block
        if extract_markdown:
            # Match ```json ... ``` or ``` ... ```
            patterns = [
                r"```json\s*([\s\S]*?)\s*```",
                r"```\s*([\s\S]*?)\s*```",
            ]
            for pattern in patterns:
                match = re.search(pattern, text)
                if match:
                    text = match.group(1).strip()
                    break

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            if strict:
                raise ValueError(f"Failed to parse JSON: {e}")
            return default


class ListTransformer(Transformer):
    """Transform output to a list."""

    def transform(self, output: str, config: Dict[str, Any]) -> List[str]:
        """Parse list from output.

        Args:
            output: Raw output
            config: Configuration options:
                - delimiter: str - Split delimiter (default: newline)
                - strip: bool - Strip whitespace from items
                - filter_empty: bool - Remove empty items
                - pattern: str - Regex pattern to match items
                - numbered: bool - Handle numbered lists (1. item)
                - bulleted: bool - Handle bulleted lists (- item, * item)

        Returns:
            List of strings
        """
        delimiter = config.get("delimiter", "\n")
        strip = config.get("strip", True)
        filter_empty = config.get("filter_empty", True)
        pattern = config.get("pattern")
        numbered = config.get("numbered", True)
        bulleted = config.get("bulleted", True)

        # Use pattern if provided
        if pattern:
            matches = re.findall(pattern, output)
            return matches

        # Split by delimiter
        items = output.split(delimiter)

        result = []
        for item in items:
            if strip:
                item = item.strip()

            # Handle numbered lists
            if numbered:
                numbered_match = re.match(r"^\d+[\.\)]\s*(.+)$", item)
                if numbered_match:
                    item = numbered_match.group(1)

            # Handle bulleted lists
            if bulleted:
                bulleted_match = re.match(r"^[-*•]\s*(.+)$", item)
                if bulleted_match:
                    item = bulleted_match.group(1)

            if strip:
                item = item.strip()

            if filter_empty and not item:
                continue

            result.append(item)

        return result


class ExtractTransformer(Transformer):
    """Extract specific fields from output."""

    def transform(self, output: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """Extract fields from output.

        Args:
            output: Raw output
            config: Configuration options:
                - fields: Dict[str, str] - Field name to regex pattern mapping
                - json_path: str - JSON path to extract (if output is JSON)
                - sections: List[str] - Extract named sections

        Returns:
            Dict with extracted values
        """
        fields = config.get("fields", {})
        json_path = config.get("json_path")
        sections = config.get("sections", [])

        result = {}

        # Try JSON extraction first
        if json_path:
            try:
                data = json.loads(output)
                result["data"] = self._extract_json_path(data, json_path)
            except (json.JSONDecodeError, KeyError):
                pass

        # Extract fields using regex
        for field_name, pattern in fields.items():
            match = re.search(pattern, output, re.IGNORECASE | re.DOTALL)
            if match:
                result[field_name] = match.group(1) if match.groups() else match.group(0)

        # Extract sections
        for section in sections:
            section_pattern = rf"(?:^|\n)#+\s*{re.escape(section)}[:\s]*\n([\s\S]*?)(?=\n#+|\Z)"
            match = re.search(section_pattern, output, re.IGNORECASE)
            if match:
                result[section] = match.group(1).strip()

        return result

    def _extract_json_path(self, data: Any, path: str) -> Any:
        """Extract value from JSON using dot notation path.

        Args:
            data: JSON data
            path: Dot notation path (e.g., 'result.items[0].name')

        Returns:
            Extracted value
        """
        parts = re.split(r"\.|\[|\]", path)
        parts = [p for p in parts if p]

        current = data
        for part in parts:
            if isinstance(current, dict):
                current = current[part]
            elif isinstance(current, list):
                current = current[int(part)]
            else:
                raise KeyError(f"Cannot access '{part}' in {type(current)}")

        return current


class RegexTransformer(Transformer):
    """Transform output using regex patterns."""

    def transform(self, output: str, config: Dict[str, Any]) -> Any:
        """Apply regex transformation.

        Args:
            output: Raw output
            config: Configuration options:
                - pattern: str - Regex pattern
                - replacement: str - Replacement string (for sub)
                - operation: str - findall, search, match, sub, split
                - flags: List[str] - Regex flags (IGNORECASE, DOTALL, etc.)
                - group: int - Group to extract (default: 0)

        Returns:
            Transformed output
        """
        pattern = config.get("pattern", ".*")
        replacement = config.get("replacement", "")
        operation = config.get("operation", "findall")
        flag_names = config.get("flags", [])
        group = config.get("group", 0)

        # Build flags
        flags = 0
        flag_map = {
            "IGNORECASE": re.IGNORECASE,
            "DOTALL": re.DOTALL,
            "MULTILINE": re.MULTILINE,
            "VERBOSE": re.VERBOSE,
        }
        for flag_name in flag_names:
            if flag_name.upper() in flag_map:
                flags |= flag_map[flag_name.upper()]

        compiled = re.compile(pattern, flags)

        if operation == "findall":
            return compiled.findall(output)
        elif operation == "search":
            match = compiled.search(output)
            if match:
                return match.group(group) if match.groups() else match.group(0)
            return None
        elif operation == "match":
            match = compiled.match(output)
            if match:
                return match.group(group) if match.groups() else match.group(0)
            return None
        elif operation == "sub":
            return compiled.sub(replacement, output)
        elif operation == "split":
            return compiled.split(output)
        else:
            raise ValueError(f"Unknown regex operation: {operation}")


class TemplateTransformer(Transformer):
    """Transform output using a template."""

    def transform(self, output: str, config: Dict[str, Any]) -> str:
        """Apply template transformation.

        Args:
            output: Raw output
            config: Configuration options:
                - template: str - Template string with {output} placeholder
                - prefix: str - Prefix to add
                - suffix: str - Suffix to add
                - wrap: str - Wrapper format (e.g., '<tag>{}</tag>')
                - strip: bool - Strip whitespace

        Returns:
            Transformed output
        """
        template = config.get("template")
        prefix = config.get("prefix", "")
        suffix = config.get("suffix", "")
        wrap = config.get("wrap")
        strip = config.get("strip", True)

        result = output
        if strip:
            result = result.strip()

        if template:
            result = template.format(output=result)
        elif wrap:
            result = wrap.format(result)
        else:
            result = f"{prefix}{result}{suffix}"

        return result


class TrimTransformer(Transformer):
    """Trim and clean output."""

    def transform(self, output: str, config: Dict[str, Any]) -> str:
        """Trim and clean output.

        Args:
            output: Raw output
            config: Configuration options:
                - max_length: int - Maximum length
                - truncate_at: str - Truncate at this string
                - remove_patterns: List[str] - Patterns to remove
                - normalize_whitespace: bool - Normalize whitespace

        Returns:
            Trimmed output
        """
        max_length = config.get("max_length")
        truncate_at = config.get("truncate_at")
        remove_patterns = config.get("remove_patterns", [])
        normalize_whitespace = config.get("normalize_whitespace", False)

        result = output.strip()

        # Remove patterns
        for pattern in remove_patterns:
            result = re.sub(pattern, "", result)

        # Normalize whitespace
        if normalize_whitespace:
            result = re.sub(r"\s+", " ", result)

        # Truncate at string
        if truncate_at and truncate_at in result:
            result = result[: result.index(truncate_at)]

        # Apply max length
        if max_length and len(result) > max_length:
            result = result[:max_length] + "..."

        return result.strip()


class ChainTransformer(Transformer):
    """Chain multiple transformers together."""

    def __init__(self, registry: Optional["TransformerRegistry"] = None):
        """Initialize with optional registry.

        Args:
            registry: Transformer registry to use
        """
        self.registry = registry or TransformerRegistry()

    def transform(self, output: str, config: Dict[str, Any]) -> Any:
        """Apply multiple transformers in sequence.

        Args:
            output: Raw output
            config: Configuration options:
                - transformers: List[Dict] - List of transformer configs
                  Each dict has: name, config

        Returns:
            Final transformed output
        """
        transformers = config.get("transformers", [])

        result: Any = output
        for transformer_config in transformers:
            name = transformer_config.get("name")
            inner_config = transformer_config.get("config", {})

            transformer = self.registry.get(name)
            if transformer:
                result = transformer.transform(
                    str(result) if not isinstance(result, str) else result,
                    inner_config,
                )

        return result


class ConditionalTransformer(Transformer):
    """Apply different transformers based on conditions."""

    def __init__(self, registry: Optional["TransformerRegistry"] = None):
        """Initialize with optional registry.

        Args:
            registry: Transformer registry to use
        """
        self.registry = registry or TransformerRegistry()

    def transform(self, output: str, config: Dict[str, Any]) -> Any:
        """Apply transformer based on condition.

        Args:
            output: Raw output
            config: Configuration options:
                - conditions: List[Dict] - List of condition configs
                  Each dict has: pattern (regex), transformer, config
                - default: Dict - Default transformer if no match
                  Has: transformer, config

        Returns:
            Transformed output
        """
        conditions = config.get("conditions", [])
        default = config.get("default")

        for condition in conditions:
            pattern = condition.get("pattern", "")
            if re.search(pattern, output):
                transformer_name = condition.get("transformer")
                transformer_config = condition.get("config", {})

                transformer = self.registry.get(transformer_name)
                if transformer:
                    return transformer.transform(output, transformer_config)

        # Apply default if no condition matched
        if default:
            transformer_name = default.get("transformer")
            transformer_config = default.get("config", {})

            transformer = self.registry.get(transformer_name)
            if transformer:
                return transformer.transform(output, transformer_config)

        return output


class TransformerRegistry:
    """Registry for transformer classes."""

    _instance: Optional["TransformerRegistry"] = None
    _transformers: Dict[str, Transformer]

    def __new__(cls):
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._transformers = {}
            cls._instance._register_defaults()
        return cls._instance

    def _register_defaults(self):
        """Register default transformers."""
        defaults = [
            JsonTransformer(),
            ListTransformer(),
            ExtractTransformer(),
            RegexTransformer(),
            TemplateTransformer(),
            TrimTransformer(),
        ]
        for transformer in defaults:
            self.register(transformer)

        # Register chain transformer with reference to this registry
        self.register(ChainTransformer(self), "chain")
        self.register(ConditionalTransformer(self), "conditional")

    def register(self, transformer: Transformer, name: Optional[str] = None):
        """Register a transformer.

        Args:
            transformer: Transformer instance
            name: Optional name override
        """
        key = name or transformer.get_name()
        self._transformers[key] = transformer

    def get(self, name: str) -> Optional[Transformer]:
        """Get a transformer by name.

        Args:
            name: Transformer name

        Returns:
            Transformer or None
        """
        return self._transformers.get(name)

    def list_transformers(self) -> List[str]:
        """List all registered transformer names.

        Returns:
            List of transformer names
        """
        return list(self._transformers.keys())

    def apply(
        self,
        output: str,
        transformer_name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Apply a transformer by name.

        Args:
            output: Output to transform
            transformer_name: Transformer name
            config: Transformer configuration

        Returns:
            Transformed output

        Raises:
            ValueError: If transformer not found
        """
        transformer = self.get(transformer_name)
        if not transformer:
            raise ValueError(f"Unknown transformer: {transformer_name}")
        return transformer.transform(output, config or {})


# Global registry instance
_registry = TransformerRegistry()


def get_registry() -> TransformerRegistry:
    """Get the global transformer registry.

    Returns:
        TransformerRegistry instance
    """
    return _registry


def register_transformer(transformer: Transformer, name: Optional[str] = None):
    """Register a transformer in the global registry.

    Args:
        transformer: Transformer instance
        name: Optional name override
    """
    _registry.register(transformer, name)


def transform(
    output: str,
    transformer_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    """Transform output using a registered transformer.

    Args:
        output: Output to transform
        transformer_name: Transformer name
        config: Transformer configuration

    Returns:
        Transformed output
    """
    return _registry.apply(output, transformer_name, config)
