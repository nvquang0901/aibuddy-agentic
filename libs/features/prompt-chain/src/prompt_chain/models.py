"""Models for Prompt Chaining."""

import ast
import operator
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

from pydantic import BaseModel, Field


# Safe operators for expression evaluation
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.And: lambda a, b: a and b,
    ast.Or: lambda a, b: a or b,
    ast.Not: operator.not_,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def safe_eval_expression(expression: str, context: Dict[str, Any]) -> Any:
    """
    Safely evaluate a simple expression using AST parsing.

    Only allows: comparisons, boolean ops, arithmetic, and variable lookups.
    """
    try:
        tree = ast.parse(expression, mode='eval')
        return _eval_node(tree.body, context)
    except Exception:
        return False


def _eval_node(node: ast.AST, context: Dict[str, Any]) -> Any:
    """Recursively evaluate AST node."""
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.Name):
        return context.get(node.id)
    elif isinstance(node, ast.BinOp):
        left = _eval_node(node.left, context)
        right = _eval_node(node.right, context)
        op = _SAFE_OPERATORS.get(type(node.op))
        if op:
            return op(left, right)
        raise ValueError(f"Unsupported operator: {type(node.op)}")
    elif isinstance(node, ast.Compare):
        left = _eval_node(node.left, context)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, context)
            op_func = _SAFE_OPERATORS.get(type(op))
            if not op_func:
                raise ValueError(f"Unsupported comparison: {type(op)}")
            if not op_func(left, right):
                return False
            left = right
        return True
    elif isinstance(node, ast.BoolOp):
        values = [_eval_node(v, context) for v in node.values]
        op = _SAFE_OPERATORS.get(type(node.op))
        if op:
            result = values[0]
            for v in values[1:]:
                result = op(result, v)
            return result
        raise ValueError(f"Unsupported bool op: {type(node.op)}")
    elif isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, context)
        if isinstance(node.op, ast.Not):
            return not operand
        raise ValueError(f"Unsupported unary op: {type(node.op)}")
    elif isinstance(node, ast.Subscript):
        value = _eval_node(node.value, context)
        key = _eval_node(node.slice, context)
        return value[key] if value else None
    elif isinstance(node, ast.Attribute):
        value = _eval_node(node.value, context)
        return getattr(value, node.attr, None) if value else None
    else:
        raise ValueError(f"Unsupported node type: {type(node)}")


class StepType(str, Enum):
    """Type of chain step."""

    PROMPT = "prompt"  # LLM prompt step
    TRANSFORM = "transform"  # Data transformation step
    BRANCH = "branch"  # Conditional branching
    PARALLEL = "parallel"  # Parallel execution
    LOOP = "loop"  # Loop/iteration step
    AGGREGATE = "aggregate"  # Aggregate results from parallel/loop
    VALIDATE = "validate"  # Validation step
    FALLBACK = "fallback"  # Fallback on error


class BranchCondition(BaseModel):
    """Condition for branching logic."""

    condition_type: str = Field(
        default="expression",
        description="Type: expression, contains, equals, regex, custom",
    )
    expression: Optional[str] = Field(
        default=None,
        description="Python expression to evaluate",
    )
    field: Optional[str] = Field(
        default=None,
        description="Field to check in context",
    )
    value: Optional[Any] = Field(
        default=None,
        description="Value to compare against",
    )
    pattern: Optional[str] = Field(
        default=None,
        description="Regex pattern for matching",
    )
    target_step: str = Field(
        ...,
        description="Step to jump to if condition is true",
    )

    def evaluate(self, context: Dict[str, Any]) -> bool:
        """Evaluate the condition against context.

        Args:
            context: Current chain context

        Returns:
            True if condition matches
        """
        import re

        if self.condition_type == "expression" and self.expression:
            return bool(safe_eval_expression(self.expression, context))

        elif self.condition_type == "contains" and self.field:
            field_value = context.get(self.field, "")
            return self.value in str(field_value) if self.value else False

        elif self.condition_type == "equals" and self.field:
            return context.get(self.field) == self.value

        elif self.condition_type == "regex" and self.field and self.pattern:
            field_value = str(context.get(self.field, ""))
            return bool(re.search(self.pattern, field_value))

        return False


class ChainStep(BaseModel):
    """A single step in a prompt chain."""

    id: str = Field(..., description="Unique step identifier")
    name: str = Field(..., description="Human-readable step name")
    step_type: StepType = Field(default=StepType.PROMPT, description="Type of step")

    # Prompt configuration
    prompt_template: Optional[str] = Field(
        default=None,
        description="Prompt template with {variable} placeholders",
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="System prompt for this step",
    )

    # Model configuration
    model: Optional[str] = Field(
        default=None,
        description="Override model for this step",
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Override temperature",
    )
    max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description="Override max tokens",
    )

    # Transformation
    transformer: Optional[str] = Field(
        default=None,
        description="Transformer to apply to output",
    )
    transformer_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Transformer configuration",
    )

    # Branching
    conditions: List[BranchCondition] = Field(
        default_factory=list,
        description="Conditions for branching",
    )
    default_next: Optional[str] = Field(
        default=None,
        description="Default next step if no condition matches",
    )

    # Parallel execution
    parallel_steps: List[str] = Field(
        default_factory=list,
        description="Steps to execute in parallel",
    )

    # Loop configuration
    loop_over: Optional[str] = Field(
        default=None,
        description="Context field to iterate over",
    )
    loop_step: Optional[str] = Field(
        default=None,
        description="Step to execute for each item",
    )
    max_iterations: int = Field(
        default=100,
        description="Maximum loop iterations",
    )

    # Aggregation
    aggregate_from: List[str] = Field(
        default_factory=list,
        description="Steps to aggregate results from",
    )
    aggregate_strategy: str = Field(
        default="list",
        description="How to aggregate: list, concat, merge, first, last",
    )

    # Validation
    validation_schema: Optional[Dict[str, Any]] = Field(
        default=None,
        description="JSON schema for validation",
    )
    validation_expression: Optional[str] = Field(
        default=None,
        description="Python expression for validation",
    )

    # Fallback
    fallback_step: Optional[str] = Field(
        default=None,
        description="Step to execute on error",
    )
    retry_count: int = Field(
        default=0,
        ge=0,
        description="Number of retries before fallback",
    )
    retry_delay: float = Field(
        default=1.0,
        ge=0,
        description="Delay between retries in seconds",
    )

    # Output configuration
    output_key: Optional[str] = Field(
        default=None,
        description="Key to store output in context (defaults to step id)",
    )
    store_in_context: bool = Field(
        default=True,
        description="Whether to store output in context",
    )

    # Metadata
    description: Optional[str] = Field(
        default=None,
        description="Step description",
    )
    tags: List[str] = Field(
        default_factory=list,
        description="Tags for categorization",
    )

    @property
    def context_key(self) -> str:
        """Get the key used to store this step's output."""
        return self.output_key or self.id


class ChainContext(BaseModel):
    """Context accumulated during chain execution."""

    # Input/output data
    initial_input: Dict[str, Any] = Field(
        default_factory=dict,
        description="Original input to the chain",
    )
    variables: Dict[str, Any] = Field(
        default_factory=dict,
        description="Current variables in context",
    )
    step_outputs: Dict[str, Any] = Field(
        default_factory=dict,
        description="Outputs from each step",
    )

    # Execution state
    current_step: Optional[str] = Field(
        default=None,
        description="Currently executing step",
    )
    executed_steps: List[str] = Field(
        default_factory=list,
        description="Steps that have been executed",
    )

    # Metadata
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata",
    )

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from context.

        Args:
            key: Key to look up (supports dot notation like 'step.output')
            default: Default value if not found

        Returns:
            Value or default
        """
        # Check variables first
        if key in self.variables:
            return self.variables[key]

        # Check step outputs with dot notation
        if "." in key:
            parts = key.split(".", 1)
            step_id = parts[0]
            field = parts[1]

            if step_id in self.step_outputs:
                output = self.step_outputs[step_id]
                if isinstance(output, dict) and field in output:
                    return output[field]
                elif hasattr(output, field):
                    return getattr(output, field)
                elif field == "output":
                    return output

        # Check step outputs directly
        if key in self.step_outputs:
            return self.step_outputs[key]

        # Check initial input
        if key in self.initial_input:
            return self.initial_input[key]

        return default

    def set(self, key: str, value: Any):
        """Set a value in context.

        Args:
            key: Key to set
            value: Value to store
        """
        self.variables[key] = value

    def set_step_output(self, step_id: str, output: Any):
        """Store output from a step.

        Args:
            step_id: Step identifier
            output: Step output
        """
        self.step_outputs[step_id] = output
        self.executed_steps.append(step_id)

    def to_template_vars(self) -> Dict[str, Any]:
        """Get all variables for template rendering.

        Returns:
            Combined dict of all accessible variables
        """
        result = {}
        result.update(self.initial_input)
        result.update(self.variables)

        # Add step outputs with dot notation support
        for step_id, output in self.step_outputs.items():
            result[step_id] = output
            if isinstance(output, dict):
                for k, v in output.items():
                    result[f"{step_id}.{k}"] = v
            result[f"{step_id}.output"] = output

        return result


class StepResult(BaseModel):
    """Result from executing a single step."""

    step_id: str = Field(..., description="Step identifier")
    step_name: str = Field(..., description="Step name")
    step_type: StepType = Field(..., description="Step type")

    # Output
    output: Any = Field(default=None, description="Step output")
    raw_output: Optional[str] = Field(
        default=None,
        description="Raw LLM output before transformation",
    )

    # Execution info
    success: bool = Field(default=True, description="Whether step succeeded")
    error: Optional[str] = Field(default=None, description="Error message if failed")

    # Metrics
    start_time: datetime = Field(
        default_factory=datetime.utcnow,
        description="When step started",
    )
    end_time: Optional[datetime] = Field(
        default=None,
        description="When step ended",
    )
    duration_ms: Optional[float] = Field(
        default=None,
        description="Step duration in milliseconds",
    )

    # LLM metrics
    tokens_used: Optional[int] = Field(
        default=None,
        description="Total tokens used",
    )
    prompt_tokens: Optional[int] = Field(
        default=None,
        description="Prompt tokens",
    )
    completion_tokens: Optional[int] = Field(
        default=None,
        description="Completion tokens",
    )

    # Retry info
    retry_count: int = Field(
        default=0,
        description="Number of retries performed",
    )

    def complete(self, output: Any, raw_output: Optional[str] = None):
        """Mark step as completed.

        Args:
            output: Step output
            raw_output: Raw LLM output
        """
        self.output = output
        self.raw_output = raw_output
        self.end_time = datetime.utcnow()
        self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000

    def fail(self, error: str):
        """Mark step as failed.

        Args:
            error: Error message
        """
        self.success = False
        self.error = error
        self.end_time = datetime.utcnow()
        self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000


class ChainResult(BaseModel):
    """Result from executing a complete chain."""

    chain_id: str = Field(..., description="Chain identifier")
    chain_name: str = Field(..., description="Chain name")

    # Output
    output: Any = Field(default=None, description="Final chain output")
    context: ChainContext = Field(
        default_factory=ChainContext,
        description="Final context state",
    )

    # Step results
    step_results: List[StepResult] = Field(
        default_factory=list,
        description="Results from each step",
    )

    # Execution info
    success: bool = Field(default=True, description="Whether chain succeeded")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    failed_step: Optional[str] = Field(
        default=None,
        description="Step that caused failure",
    )

    # Metrics
    start_time: datetime = Field(
        default_factory=datetime.utcnow,
        description="When chain started",
    )
    end_time: Optional[datetime] = Field(
        default=None,
        description="When chain ended",
    )
    duration_ms: Optional[float] = Field(
        default=None,
        description="Total duration in milliseconds",
    )

    # Aggregate metrics
    total_tokens: int = Field(default=0, description="Total tokens used")
    total_prompt_tokens: int = Field(default=0, description="Total prompt tokens")
    total_completion_tokens: int = Field(default=0, description="Total completion tokens")
    steps_executed: int = Field(default=0, description="Number of steps executed")

    def add_step_result(self, result: StepResult):
        """Add a step result and update metrics.

        Args:
            result: Step result to add
        """
        self.step_results.append(result)
        self.steps_executed += 1

        if result.tokens_used:
            self.total_tokens += result.tokens_used
        if result.prompt_tokens:
            self.total_prompt_tokens += result.prompt_tokens
        if result.completion_tokens:
            self.total_completion_tokens += result.completion_tokens

    def complete(self, output: Any):
        """Mark chain as completed.

        Args:
            output: Final output
        """
        self.output = output
        self.end_time = datetime.utcnow()
        self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000

    def fail(self, error: str, step_id: Optional[str] = None):
        """Mark chain as failed.

        Args:
            error: Error message
            step_id: Step that caused failure
        """
        self.success = False
        self.error = error
        self.failed_step = step_id
        self.end_time = datetime.utcnow()
        self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000


class Chain(BaseModel):
    """A complete prompt chain definition."""

    id: str = Field(..., description="Unique chain identifier")
    name: str = Field(..., description="Human-readable chain name")
    description: Optional[str] = Field(
        default=None,
        description="Chain description",
    )
    version: str = Field(default="1.0.0", description="Chain version")

    # Steps
    steps: List[ChainStep] = Field(
        default_factory=list,
        description="Chain steps in order",
    )
    entry_step: Optional[str] = Field(
        default=None,
        description="First step to execute (defaults to first step)",
    )

    # Default configuration
    default_model: Optional[str] = Field(
        default=None,
        description="Default model for all steps",
    )
    default_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Default temperature",
    )
    default_max_tokens: int = Field(
        default=1000,
        gt=0,
        description="Default max tokens",
    )

    # Execution settings
    max_steps: int = Field(
        default=50,
        gt=0,
        description="Maximum steps before timeout",
    )
    timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        description="Total timeout in seconds",
    )

    # Context configuration
    preserve_intermediate: bool = Field(
        default=True,
        description="Keep intermediate step outputs",
    )
    output_step: Optional[str] = Field(
        default=None,
        description="Step whose output is the chain output (defaults to last)",
    )

    # Metadata
    tags: List[str] = Field(
        default_factory=list,
        description="Tags for categorization",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When chain was created",
    )

    def get_step(self, step_id: str) -> Optional[ChainStep]:
        """Get a step by ID.

        Args:
            step_id: Step identifier

        Returns:
            ChainStep or None
        """
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def get_entry_step(self) -> Optional[ChainStep]:
        """Get the entry step.

        Returns:
            First step to execute
        """
        if self.entry_step:
            return self.get_step(self.entry_step)
        return self.steps[0] if self.steps else None

    def get_next_step(self, current_step_id: str) -> Optional[ChainStep]:
        """Get the next step after the current one.

        Args:
            current_step_id: Current step ID

        Returns:
            Next step or None
        """
        for i, step in enumerate(self.steps):
            if step.id == current_step_id:
                if i + 1 < len(self.steps):
                    return self.steps[i + 1]
                return None
        return None

    def validate_chain(self) -> List[str]:
        """Validate chain configuration.

        Returns:
            List of validation errors
        """
        errors = []

        if not self.steps:
            errors.append("Chain has no steps")
            return errors

        step_ids = {step.id for step in self.steps}

        # Check entry step
        if self.entry_step and self.entry_step not in step_ids:
            errors.append(f"Entry step '{self.entry_step}' not found")

        # Check output step
        if self.output_step and self.output_step not in step_ids:
            errors.append(f"Output step '{self.output_step}' not found")

        # Check step references
        for step in self.steps:
            # Check branch conditions
            for cond in step.conditions:
                if cond.target_step not in step_ids:
                    errors.append(
                        f"Step '{step.id}' references unknown target '{cond.target_step}'"
                    )

            # Check default next
            if step.default_next and step.default_next not in step_ids:
                errors.append(
                    f"Step '{step.id}' has unknown default_next '{step.default_next}'"
                )

            # Check parallel steps
            for parallel_id in step.parallel_steps:
                if parallel_id not in step_ids:
                    errors.append(
                        f"Step '{step.id}' references unknown parallel step '{parallel_id}'"
                    )

            # Check loop step
            if step.loop_step and step.loop_step not in step_ids:
                errors.append(
                    f"Step '{step.id}' references unknown loop step '{step.loop_step}'"
                )

            # Check aggregate from
            for agg_id in step.aggregate_from:
                if agg_id not in step_ids:
                    errors.append(
                        f"Step '{step.id}' references unknown aggregate source '{agg_id}'"
                    )

            # Check fallback step
            if step.fallback_step and step.fallback_step not in step_ids:
                errors.append(
                    f"Step '{step.id}' references unknown fallback '{step.fallback_step}'"
                )

        return errors
