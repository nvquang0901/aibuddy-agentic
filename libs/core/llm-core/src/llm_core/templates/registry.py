"""Prompt template registry."""

from typing import Dict, Optional, Any, List
from pydantic import BaseModel, Field
from string import Template
import re


class PromptTemplate(BaseModel):
    """A prompt template with variable substitution."""
    name: str
    template: str
    description: str = ""
    variables: List[str] = Field(default_factory=list)
    version: str = "1.0"

    def __init__(self, **data):
        super().__init__(**data)
        # Auto-extract variables from template
        if not self.variables:
            self.variables = self._extract_variables()

    def _extract_variables(self) -> List[str]:
        """Extract variable names from template."""
        # Match ${var} or $var patterns
        pattern = r'\$\{?([a-zA-Z_][a-zA-Z0-9_]*)\}?'
        return list(set(re.findall(pattern, self.template)))

    def render(self, **kwargs) -> str:
        """Render template with provided variables."""
        # Validate required variables
        missing = set(self.variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing required variables: {missing}")

        # Use safe substitution to avoid KeyError
        template = Template(self.template)
        return template.safe_substitute(**kwargs)

    def validate_variables(self, **kwargs) -> bool:
        """Check if all required variables are provided."""
        return all(var in kwargs for var in self.variables)


class PromptTemplateRegistry:
    """Registry for managing prompt templates."""

    def __init__(self):
        self._templates: Dict[str, PromptTemplate] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """Register default templates."""
        # System prompt for agent
        self.register(PromptTemplate(
            name="agent_system",
            template="""You are an AI assistant with access to tools.

Your capabilities:
- Answer questions using your knowledge
- Use tools when needed to get real-time information
- Maintain context from conversation history

Guidelines:
- Be concise and helpful
- Use tools appropriately
- Admit when you don't know something
$additional_instructions""",
            description="Default system prompt for agent",
        ))

        # ReAct reasoning prompt
        self.register(PromptTemplate(
            name="react_reasoning",
            template="""Based on the user's query, decide what action to take.

User Query: $query

Available Tools:
$tools

Think step by step:
1. What does the user want?
2. Do I need to use a tool?
3. If yes, which tool and with what parameters?

Respond in JSON format:
{
    "thought": "your reasoning",
    "action": "tool_name" or "respond",
    "action_input": {} or "your response"
}""",
            description="ReAct reasoning template",
        ))

        # Tool result integration
        self.register(PromptTemplate(
            name="tool_result",
            template="""Tool: $tool_name
Result: $result

Based on this result, provide a helpful response to the user's original query:
$original_query""",
            description="Integrate tool results into response",
        ))

        # Context summarization
        self.register(PromptTemplate(
            name="summarize_context",
            template="""Summarize the following conversation history, preserving key information:

$conversation

Provide a concise summary that captures:
- Main topics discussed
- Important facts and decisions
- Pending questions or tasks""",
            description="Summarize conversation context",
        ))

        # Error response
        self.register(PromptTemplate(
            name="error_response",
            template="""I encountered an issue while processing your request.

Error: $error_type
Details: $error_message

$recovery_suggestion""",
            description="Format error responses",
        ))

    def register(self, template: PromptTemplate) -> None:
        """Register a template."""
        self._templates[template.name] = template

    def get(self, name: str) -> Optional[PromptTemplate]:
        """Get a template by name."""
        return self._templates.get(name)

    def render(self, name: str, **kwargs) -> str:
        """Render a template by name."""
        template = self.get(name)
        if not template:
            raise KeyError(f"Template not found: {name}")
        return template.render(**kwargs)

    def list_templates(self) -> List[str]:
        """List all registered template names."""
        return list(self._templates.keys())

    def unregister(self, name: str) -> bool:
        """Unregister a template."""
        if name in self._templates:
            del self._templates[name]
            return True
        return False

    def update(self, name: str, template: str) -> None:
        """Update an existing template's content."""
        if name not in self._templates:
            raise KeyError(f"Template not found: {name}")
        existing = self._templates[name]
        self._templates[name] = PromptTemplate(
            name=name,
            template=template,
            description=existing.description,
            version=existing.version,
        )
