"""
ComposedPrompt Dataclass
Represents a fully composed prompt with metadata
"""
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class PromptLayer:
    """Represents a single layer in the composed prompt"""
    name: str
    content: str
    token_count: int
    source_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "token_count": self.token_count,
            "source_path": self.source_path,
            "content_preview": self.content[:100] + "..." if len(self.content) > 100 else self.content
        }


@dataclass
class ComposedPrompt:
    """
    Represents a fully composed prompt with metadata

    Attributes:
        content: The full composed prompt text
        token_count: Total token count
        layers: List of prompt layers that were composed
        variables_used: Variables that were substituted
        metadata: Additional metadata about the composition
    """
    content: str
    token_count: int
    layers: List[PromptLayer] = field(default_factory=list)
    variables_used: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        """Return the prompt content when converted to string"""
        return self.content

    def __len__(self) -> int:
        """Return the length of the content"""
        return len(self.content)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "content": self.content,
            "token_count": self.token_count,
            "layers": [layer.to_dict() for layer in self.layers],
            "variables_used": self.variables_used,
            "metadata": self.metadata,
            "token_breakdown": self.get_token_breakdown()
        }

    def get_token_breakdown(self) -> Dict[str, int]:
        """Get token count breakdown by layer"""
        return {layer.name: layer.token_count for layer in self.layers}

    def get_layer(self, name: str) -> Optional[PromptLayer]:
        """Get a specific layer by name"""
        for layer in self.layers:
            if layer.name == name:
                return layer
        return None

    def has_undefined_variables(self) -> bool:
        """Check if there are undefined variables in content"""
        import re
        pattern = r'\{[a-zA-Z_][a-zA-Z0-9_]*\}'
        matches = re.findall(pattern, self.content)
        return len(matches) > 0

    def get_undefined_variables(self) -> List[str]:
        """Get list of undefined variables"""
        import re
        pattern = r'\{([a-zA-Z_][a-zA-Z0-9_]*)\}'
        matches = re.findall(pattern, self.content)
        return list(set(matches))


@dataclass
class TokenBudget:
    """
    Token budget allocation for different prompt components

    Default allocations (total ~8000 for GPT-4 with 8k context):
    - System/Base: 1000 tokens
    - Task: 500 tokens
    - Search Results: 2000 tokens
    - Conversation History: 1500 tokens
    - User Query: 500 tokens
    - Response Reserve: 2500 tokens
    """
    system: int = 1000
    task: int = 500
    search_results: int = 2000
    history: int = 1500
    query: int = 500
    response_reserve: int = 2500

    @property
    def total(self) -> int:
        """Total allocated tokens"""
        return (
            self.system +
            self.task +
            self.search_results +
            self.history +
            self.query +
            self.response_reserve
        )

    @property
    def prompt_total(self) -> int:
        """Total tokens for prompt (excluding response reserve)"""
        return self.total - self.response_reserve

    def to_dict(self) -> Dict[str, int]:
        return {
            "system": self.system,
            "task": self.task,
            "search_results": self.search_results,
            "history": self.history,
            "query": self.query,
            "response_reserve": self.response_reserve,
            "total": self.total,
            "prompt_total": self.prompt_total
        }

    @classmethod
    def for_model(cls, model: str) -> "TokenBudget":
        """
        Get token budget for specific model

        Args:
            model: Model name (gpt-4o, gpt-4o-mini, etc.)
        """
        # Model context limits (approximate)
        model_limits = {
            "gpt-4o": 128000,
            "gpt-4o-mini": 128000,
            "gpt-4": 8000,
            "gpt-4-turbo": 128000,
            "gpt-3.5-turbo": 4000,
            "gpt-3.5-turbo-16k": 16000,
            "claude-3-opus": 200000,
            "claude-3-sonnet": 200000,
            "claude-3-haiku": 200000,
        }

        limit = model_limits.get(model, 128000)

        # Allocate proportionally
        if limit <= 4000:
            return cls(
                system=500,
                task=300,
                search_results=1000,
                history=800,
                query=400,
                response_reserve=1000
            )
        elif limit <= 16000:
            return cls(
                system=1000,
                task=500,
                search_results=4000,
                history=3000,
                query=500,
                response_reserve=3000
            )
        else:
            # Large context models
            return cls(
                system=2000,
                task=1000,
                search_results=10000,
                history=10000,
                query=1000,
                response_reserve=8000
            )
