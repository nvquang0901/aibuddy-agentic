"""Custom exceptions for AI Buddy agents.

Provides a hierarchy of exceptions for common error scenarios.
"""

from typing import Optional


class AgentError(Exception):
    """Base exception for all agent errors.

    All agent-specific exceptions should inherit from this class.
    """

    def __init__(self, message: str, details: Optional[dict] = None):
        """Initialize agent error.

        Args:
            message: Human-readable error message.
            details: Optional dict with additional error context.
        """
        self.message = message
        self.details = details or {}
        super().__init__(message)


class ToolExecutionError(AgentError):
    """Error during tool execution.

    Raised when a tool call fails, times out, or returns an error.
    """

    def __init__(
        self,
        tool_name: str,
        message: str,
        details: Optional[dict] = None,
    ):
        """Initialize tool execution error.

        Args:
            tool_name: Name of the tool that failed.
            message: Error message describing the failure.
            details: Optional dict with additional context.
        """
        self.tool_name = tool_name
        full_message = f"Tool '{tool_name}' failed: {message}"
        super().__init__(full_message, details)


class GuardrailBlockedError(AgentError):
    """Request blocked by guardrails.

    Raised when a guardrail blocks an action or response.
    """

    def __init__(
        self,
        guardrail_name: str,
        message: str,
        suggestion: Optional[str] = None,
    ):
        """Initialize guardrail blocked error.

        Args:
            guardrail_name: Name of the guardrail that blocked.
            message: Message explaining why it was blocked.
            suggestion: Optional suggestion for how to proceed.
        """
        self.guardrail_name = guardrail_name
        self.suggestion = suggestion
        details = {"guardrail": guardrail_name}
        if suggestion:
            details["suggestion"] = suggestion
        super().__init__(f"Blocked by {guardrail_name}: {message}", details)


class MaxIterationsError(AgentError):
    """Max iterations reached without completing.

    Raised when the ReAct loop hits max_iterations without generating
    a final answer.
    """

    def __init__(
        self,
        iterations: int,
        max_iterations: int,
        last_thought: Optional[str] = None,
    ):
        """Initialize max iterations error.

        Args:
            iterations: Number of iterations executed.
            max_iterations: Maximum iterations allowed.
            last_thought: The last thought before hitting the limit.
        """
        self.iterations = iterations
        self.max_iterations = max_iterations
        self.last_thought = last_thought
        details = {
            "iterations": iterations,
            "max_iterations": max_iterations,
        }
        if last_thought:
            details["last_thought"] = last_thought
        super().__init__(
            f"Max iterations ({max_iterations}) reached without answer",
            details,
        )


class KBSearchError(AgentError):
    """Error during knowledge base search.

    Raised when KB search fails or returns no results.
    """

    def __init__(
        self,
        query: str,
        kb_id: int,
        message: str,
    ):
        """Initialize KB search error.

        Args:
            query: The search query that failed.
            kb_id: Knowledge base ID.
            message: Error message.
        """
        self.query = query
        self.kb_id = kb_id
        details = {"query": query, "kb_id": kb_id}
        super().__init__(f"KB search failed: {message}", details)


class LLMError(AgentError):
    """Error from LLM provider.

    Raised when LLM call fails due to API error, rate limiting, etc.
    """

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: Optional[int] = None,
    ):
        """Initialize LLM error.

        Args:
            provider: LLM provider name (e.g., 'openai', 'anthropic').
            message: Error message from provider.
            status_code: Optional HTTP status code.
        """
        self.provider = provider
        self.status_code = status_code
        details = {"provider": provider}
        if status_code:
            details["status_code"] = status_code
        super().__init__(f"LLM error ({provider}): {message}", details)


class ConfigurationError(AgentError):
    """Error in agent configuration.

    Raised when agent is misconfigured or missing required settings.
    """

    def __init__(
        self,
        config_key: str,
        message: str,
    ):
        """Initialize configuration error.

        Args:
            config_key: Configuration key that has an issue.
            message: Error message describing the issue.
        """
        self.config_key = config_key
        details = {"config_key": config_key}
        super().__init__(f"Configuration error for '{config_key}': {message}", details)


class ContextNotFoundError(AgentError):
    """Agent context not found.

    Raised when agent context is required but not available.
    """

    def __init__(self, component: str = "context"):
        """Initialize context not found error.

        Args:
            component: Name of the missing component.
        """
        self.component = component
        super().__init__(
            f"Agent {component} not found. Ensure it is properly initialized.",
            {"component": component},
        )


class MemoryOperationError(AgentError):
    """Error during memory operations.

    Raised when memory read/write operations fail (Redis, MongoDB, etc.).
    """

    def __init__(
        self,
        operation: str,
        message: str,
        session_id: Optional[str] = None,
    ):
        """Initialize memory operation error.

        Args:
            operation: Type of operation that failed (read, write, cache, etc.).
            message: Error message describing the failure.
            session_id: Optional session ID for context.
        """
        self.operation = operation
        self.session_id = session_id
        details = {"operation": operation}
        if session_id:
            details["session_id"] = session_id
        super().__init__(f"Memory {operation} failed: {message}", details)


class ToolLoadError(AgentError):
    """Error loading MCP tools.

    Raised when agent fails to load tool definitions from MCP server.
    """

    def __init__(
        self,
        message: str,
        mcp_url: Optional[str] = None,
    ):
        """Initialize tool load error.

        Args:
            message: Error message describing the failure.
            mcp_url: Optional MCP server URL that failed.
        """
        self.mcp_url = mcp_url
        details = {}
        if mcp_url:
            details["mcp_url"] = mcp_url
        super().__init__(f"Failed to load tools: {message}", details)


class MCPConnectionError(AgentError):
    """Error connecting to MCP server.

    Raised when agent fails to connect to MCP gateway or tool server.
    """

    def __init__(
        self,
        url: str,
        message: str,
        status_code: Optional[int] = None,
    ):
        """Initialize MCP connection error.

        Args:
            url: MCP server URL that failed.
            message: Error message describing the failure.
            status_code: Optional HTTP status code.
        """
        self.url = url
        self.status_code = status_code
        details = {"url": url}
        if status_code:
            details["status_code"] = status_code
        super().__init__(f"MCP connection failed ({url}): {message}", details)


class ValidationError(AgentError):
    """Input validation error.

    Raised when request input fails validation.
    """

    def __init__(
        self,
        field: str,
        message: str,
        value: Optional[str] = None,
    ):
        """Initialize validation error.

        Args:
            field: Field name that failed validation.
            message: Error message describing the validation failure.
            value: Optional invalid value (sanitized for logging).
        """
        self.field = field
        self.value = value
        details = {"field": field}
        if value is not None:
            # Truncate value for logging (avoid huge values in logs)
            details["value"] = str(value)[:100]
        super().__init__(f"Validation failed for '{field}': {message}", details)
