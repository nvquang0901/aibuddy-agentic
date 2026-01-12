"""Fluent builder API for prompt chains."""

import uuid
from typing import Any, Callable, Dict, List, Optional, Union

from prompt_chain.models import (
    Chain,
    ChainStep,
    StepType,
    BranchCondition,
)


class StepBuilder:
    """Builder for individual chain steps."""

    def __init__(self, step_id: str, name: str, chain_builder: "ChainBuilder"):
        """Initialize step builder.

        Args:
            step_id: Step identifier
            name: Step name
            chain_builder: Parent chain builder
        """
        self._step_id = step_id
        self._name = name
        self._chain_builder = chain_builder
        self._step_type = StepType.PROMPT
        self._prompt_template: Optional[str] = None
        self._system_prompt: Optional[str] = None
        self._model: Optional[str] = None
        self._temperature: Optional[float] = None
        self._max_tokens: Optional[int] = None
        self._transformer: Optional[str] = None
        self._transformer_config: Dict[str, Any] = {}
        self._conditions: List[BranchCondition] = []
        self._default_next: Optional[str] = None
        self._parallel_steps: List[str] = []
        self._loop_over: Optional[str] = None
        self._loop_step: Optional[str] = None
        self._max_iterations: int = 100
        self._aggregate_from: List[str] = []
        self._aggregate_strategy: str = "list"
        self._validation_schema: Optional[Dict[str, Any]] = None
        self._validation_expression: Optional[str] = None
        self._fallback_step: Optional[str] = None
        self._retry_count: int = 0
        self._retry_delay: float = 1.0
        self._output_key: Optional[str] = None
        self._store_in_context: bool = True
        self._description: Optional[str] = None
        self._tags: List[str] = []

    def prompt(self, template: str) -> "StepBuilder":
        """Set prompt template.

        Args:
            template: Prompt template with {variable} placeholders

        Returns:
            Self for chaining
        """
        self._prompt_template = template
        self._step_type = StepType.PROMPT
        return self

    def system(self, prompt: str) -> "StepBuilder":
        """Set system prompt.

        Args:
            prompt: System prompt

        Returns:
            Self for chaining
        """
        self._system_prompt = prompt
        return self

    def model(self, model_name: str) -> "StepBuilder":
        """Set model for this step.

        Args:
            model_name: Model identifier

        Returns:
            Self for chaining
        """
        self._model = model_name
        return self

    def temperature(self, temp: float) -> "StepBuilder":
        """Set temperature.

        Args:
            temp: Temperature value (0.0 to 2.0)

        Returns:
            Self for chaining
        """
        self._temperature = temp
        return self

    def max_tokens(self, tokens: int) -> "StepBuilder":
        """Set max tokens.

        Args:
            tokens: Maximum tokens

        Returns:
            Self for chaining
        """
        self._max_tokens = tokens
        return self

    def transform(
        self,
        transformer: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> "StepBuilder":
        """Set output transformer.

        Args:
            transformer: Transformer name
            config: Transformer configuration

        Returns:
            Self for chaining
        """
        self._transformer = transformer
        self._transformer_config = config or {}
        return self

    def to_json(self, **config) -> "StepBuilder":
        """Transform output to JSON.

        Args:
            **config: Transformer config

        Returns:
            Self for chaining
        """
        return self.transform("json", config)

    def to_list(self, **config) -> "StepBuilder":
        """Transform output to list.

        Args:
            **config: Transformer config

        Returns:
            Self for chaining
        """
        return self.transform("list", config)

    def extract(self, fields: Dict[str, str]) -> "StepBuilder":
        """Extract fields from output.

        Args:
            fields: Field name to regex pattern mapping

        Returns:
            Self for chaining
        """
        return self.transform("extract", {"fields": fields})

    def branch(
        self,
        condition_type: str,
        target_step: str,
        **kwargs,
    ) -> "StepBuilder":
        """Add a branch condition.

        Args:
            condition_type: Type of condition
            target_step: Step to jump to
            **kwargs: Condition-specific arguments

        Returns:
            Self for chaining
        """
        condition = BranchCondition(
            condition_type=condition_type,
            target_step=target_step,
            **kwargs,
        )
        self._conditions.append(condition)
        self._step_type = StepType.BRANCH
        return self

    def branch_if_contains(
        self,
        field: str,
        value: str,
        target_step: str,
    ) -> "StepBuilder":
        """Branch if field contains value.

        Args:
            field: Field to check
            value: Value to look for
            target_step: Step to jump to

        Returns:
            Self for chaining
        """
        return self.branch(
            "contains",
            target_step,
            field=field,
            value=value,
        )

    def branch_if_equals(
        self,
        field: str,
        value: Any,
        target_step: str,
    ) -> "StepBuilder":
        """Branch if field equals value.

        Args:
            field: Field to check
            value: Value to compare
            target_step: Step to jump to

        Returns:
            Self for chaining
        """
        return self.branch(
            "equals",
            target_step,
            field=field,
            value=value,
        )

    def branch_if_matches(
        self,
        field: str,
        pattern: str,
        target_step: str,
    ) -> "StepBuilder":
        """Branch if field matches regex.

        Args:
            field: Field to check
            pattern: Regex pattern
            target_step: Step to jump to

        Returns:
            Self for chaining
        """
        return self.branch(
            "regex",
            target_step,
            field=field,
            pattern=pattern,
        )

    def branch_if(
        self,
        expression: str,
        target_step: str,
    ) -> "StepBuilder":
        """Branch if expression evaluates to true.

        Args:
            expression: Python expression
            target_step: Step to jump to

        Returns:
            Self for chaining
        """
        return self.branch(
            "expression",
            target_step,
            expression=expression,
        )

    def default_next(self, step_id: str) -> "StepBuilder":
        """Set default next step for branching.

        Args:
            step_id: Default next step

        Returns:
            Self for chaining
        """
        self._default_next = step_id
        return self

    def parallel(self, *step_ids: str) -> "StepBuilder":
        """Execute steps in parallel.

        Args:
            *step_ids: Steps to execute in parallel

        Returns:
            Self for chaining
        """
        self._parallel_steps = list(step_ids)
        self._step_type = StepType.PARALLEL
        return self

    def loop(
        self,
        over: str,
        step: str,
        max_iterations: int = 100,
    ) -> "StepBuilder":
        """Loop over items.

        Args:
            over: Context field to iterate
            step: Step to execute for each item
            max_iterations: Maximum iterations

        Returns:
            Self for chaining
        """
        self._loop_over = over
        self._loop_step = step
        self._max_iterations = max_iterations
        self._step_type = StepType.LOOP
        return self

    def aggregate(
        self,
        from_steps: List[str],
        strategy: str = "list",
    ) -> "StepBuilder":
        """Aggregate results from steps.

        Args:
            from_steps: Steps to aggregate from
            strategy: Aggregation strategy (list, concat, merge, first, last)

        Returns:
            Self for chaining
        """
        self._aggregate_from = from_steps
        self._aggregate_strategy = strategy
        self._step_type = StepType.AGGREGATE
        return self

    def validate(
        self,
        schema: Optional[Dict[str, Any]] = None,
        expression: Optional[str] = None,
    ) -> "StepBuilder":
        """Add validation.

        Args:
            schema: JSON schema for validation
            expression: Python expression for validation

        Returns:
            Self for chaining
        """
        self._validation_schema = schema
        self._validation_expression = expression
        self._step_type = StepType.VALIDATE
        return self

    def fallback(
        self,
        step_id: str,
        retry_count: int = 0,
        retry_delay: float = 1.0,
    ) -> "StepBuilder":
        """Set fallback step on error.

        Args:
            step_id: Fallback step
            retry_count: Retries before fallback
            retry_delay: Delay between retries

        Returns:
            Self for chaining
        """
        self._fallback_step = step_id
        self._retry_count = retry_count
        self._retry_delay = retry_delay
        return self

    def output_as(self, key: str) -> "StepBuilder":
        """Set output key in context.

        Args:
            key: Key to store output

        Returns:
            Self for chaining
        """
        self._output_key = key
        return self

    def no_store(self) -> "StepBuilder":
        """Don't store output in context.

        Returns:
            Self for chaining
        """
        self._store_in_context = False
        return self

    def describe(self, description: str) -> "StepBuilder":
        """Set step description.

        Args:
            description: Step description

        Returns:
            Self for chaining
        """
        self._description = description
        return self

    def tag(self, *tags: str) -> "StepBuilder":
        """Add tags to step.

        Args:
            *tags: Tags to add

        Returns:
            Self for chaining
        """
        self._tags.extend(tags)
        return self

    def then(self, step_id: str, name: Optional[str] = None) -> "StepBuilder":
        """Add next step.

        Args:
            step_id: Step identifier
            name: Optional step name

        Returns:
            New StepBuilder for the next step
        """
        self._finish()
        return self._chain_builder.add_step(step_id, name or step_id)

    def done(self) -> "ChainBuilder":
        """Finish building this step.

        Returns:
            Parent chain builder
        """
        self._finish()
        return self._chain_builder

    def _finish(self):
        """Finalize and add step to chain."""
        step = ChainStep(
            id=self._step_id,
            name=self._name,
            step_type=self._step_type,
            prompt_template=self._prompt_template,
            system_prompt=self._system_prompt,
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            transformer=self._transformer,
            transformer_config=self._transformer_config,
            conditions=self._conditions,
            default_next=self._default_next,
            parallel_steps=self._parallel_steps,
            loop_over=self._loop_over,
            loop_step=self._loop_step,
            max_iterations=self._max_iterations,
            aggregate_from=self._aggregate_from,
            aggregate_strategy=self._aggregate_strategy,
            validation_schema=self._validation_schema,
            validation_expression=self._validation_expression,
            fallback_step=self._fallback_step,
            retry_count=self._retry_count,
            retry_delay=self._retry_delay,
            output_key=self._output_key,
            store_in_context=self._store_in_context,
            description=self._description,
            tags=self._tags,
        )
        self._chain_builder._add_step(step)

    def build(self) -> Chain:
        """Build the chain.

        Returns:
            Complete Chain
        """
        return self.done().build()


class ChainBuilder:
    """Fluent builder for prompt chains."""

    def __init__(self, name: str, chain_id: Optional[str] = None):
        """Initialize chain builder.

        Args:
            name: Chain name
            chain_id: Optional chain ID (generated if not provided)
        """
        self._chain_id = chain_id or str(uuid.uuid4())
        self._name = name
        self._description: Optional[str] = None
        self._version: str = "1.0.0"
        self._steps: List[ChainStep] = []
        self._entry_step: Optional[str] = None
        self._default_model: Optional[str] = None
        self._default_temperature: float = 0.7
        self._default_max_tokens: int = 1000
        self._max_steps: int = 50
        self._timeout_seconds: float = 300.0
        self._preserve_intermediate: bool = True
        self._output_step: Optional[str] = None
        self._tags: List[str] = []
        self._metadata: Dict[str, Any] = {}
        self._current_step_builder: Optional[StepBuilder] = None

    def describe(self, description: str) -> "ChainBuilder":
        """Set chain description.

        Args:
            description: Chain description

        Returns:
            Self for chaining
        """
        self._description = description
        return self

    def version(self, version: str) -> "ChainBuilder":
        """Set chain version.

        Args:
            version: Version string

        Returns:
            Self for chaining
        """
        self._version = version
        return self

    def default_model(self, model: str) -> "ChainBuilder":
        """Set default model.

        Args:
            model: Model identifier

        Returns:
            Self for chaining
        """
        self._default_model = model
        return self

    def default_temperature(self, temp: float) -> "ChainBuilder":
        """Set default temperature.

        Args:
            temp: Temperature value

        Returns:
            Self for chaining
        """
        self._default_temperature = temp
        return self

    def default_max_tokens(self, tokens: int) -> "ChainBuilder":
        """Set default max tokens.

        Args:
            tokens: Max tokens

        Returns:
            Self for chaining
        """
        self._default_max_tokens = tokens
        return self

    def max_steps(self, steps: int) -> "ChainBuilder":
        """Set maximum steps.

        Args:
            steps: Maximum steps

        Returns:
            Self for chaining
        """
        self._max_steps = steps
        return self

    def timeout(self, seconds: float) -> "ChainBuilder":
        """Set timeout.

        Args:
            seconds: Timeout in seconds

        Returns:
            Self for chaining
        """
        self._timeout_seconds = seconds
        return self

    def preserve_intermediate(self, preserve: bool = True) -> "ChainBuilder":
        """Set whether to preserve intermediate outputs.

        Args:
            preserve: Preserve intermediate outputs

        Returns:
            Self for chaining
        """
        self._preserve_intermediate = preserve
        return self

    def output_from(self, step_id: str) -> "ChainBuilder":
        """Set which step provides the final output.

        Args:
            step_id: Output step ID

        Returns:
            Self for chaining
        """
        self._output_step = step_id
        return self

    def entry(self, step_id: str) -> "ChainBuilder":
        """Set entry step.

        Args:
            step_id: Entry step ID

        Returns:
            Self for chaining
        """
        self._entry_step = step_id
        return self

    def tag(self, *tags: str) -> "ChainBuilder":
        """Add tags.

        Args:
            *tags: Tags to add

        Returns:
            Self for chaining
        """
        self._tags.extend(tags)
        return self

    def metadata(self, **kwargs) -> "ChainBuilder":
        """Add metadata.

        Args:
            **kwargs: Metadata key-value pairs

        Returns:
            Self for chaining
        """
        self._metadata.update(kwargs)
        return self

    def add_step(self, step_id: str, name: Optional[str] = None) -> StepBuilder:
        """Add a new step.

        Args:
            step_id: Step identifier
            name: Optional step name

        Returns:
            StepBuilder for the new step
        """
        # Finish previous step if exists
        if self._current_step_builder:
            self._current_step_builder._finish()

        builder = StepBuilder(step_id, name or step_id, self)
        self._current_step_builder = builder
        return builder

    def _add_step(self, step: ChainStep):
        """Internal: Add a finished step.

        Args:
            step: Step to add
        """
        # Check for duplicates
        existing_ids = {s.id for s in self._steps}
        if step.id not in existing_ids:
            self._steps.append(step)

    def step(
        self,
        step_id: str,
        prompt: str,
        name: Optional[str] = None,
        **kwargs,
    ) -> "ChainBuilder":
        """Add a simple prompt step.

        Args:
            step_id: Step identifier
            prompt: Prompt template
            name: Optional step name
            **kwargs: Additional step options

        Returns:
            Self for chaining
        """
        step = ChainStep(
            id=step_id,
            name=name or step_id,
            step_type=StepType.PROMPT,
            prompt_template=prompt,
            **kwargs,
        )
        self._steps.append(step)
        return self

    def transform_step(
        self,
        step_id: str,
        transformer: str,
        config: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
    ) -> "ChainBuilder":
        """Add a transformation step.

        Args:
            step_id: Step identifier
            transformer: Transformer name
            config: Transformer configuration
            name: Optional step name

        Returns:
            Self for chaining
        """
        step = ChainStep(
            id=step_id,
            name=name or step_id,
            step_type=StepType.TRANSFORM,
            transformer=transformer,
            transformer_config=config or {},
        )
        self._steps.append(step)
        return self

    def build(self) -> Chain:
        """Build the chain.

        Returns:
            Complete Chain
        """
        # Finish current step if exists
        if self._current_step_builder:
            self._current_step_builder._finish()
            self._current_step_builder = None

        chain = Chain(
            id=self._chain_id,
            name=self._name,
            description=self._description,
            version=self._version,
            steps=self._steps,
            entry_step=self._entry_step,
            default_model=self._default_model,
            default_temperature=self._default_temperature,
            default_max_tokens=self._default_max_tokens,
            max_steps=self._max_steps,
            timeout_seconds=self._timeout_seconds,
            preserve_intermediate=self._preserve_intermediate,
            output_step=self._output_step,
            tags=self._tags,
            metadata=self._metadata,
        )

        # Validate chain
        errors = chain.validate_chain()
        if errors:
            raise ValueError(f"Invalid chain: {'; '.join(errors)}")

        return chain


def chain(name: str, chain_id: Optional[str] = None) -> ChainBuilder:
    """Create a new chain builder.

    Args:
        name: Chain name
        chain_id: Optional chain ID

    Returns:
        ChainBuilder instance
    """
    return ChainBuilder(name, chain_id)


def simple_chain(
    name: str,
    steps: List[Dict[str, Any]],
    **chain_options,
) -> Chain:
    """Create a simple linear chain from step definitions.

    Args:
        name: Chain name
        steps: List of step definitions with 'id', 'prompt' and optional fields
        **chain_options: Additional chain options

    Returns:
        Complete Chain

    Example:
        chain = simple_chain("analyze", [
            {"id": "summarize", "prompt": "Summarize: {input}"},
            {"id": "analyze", "prompt": "Analyze: {summarize.output}"},
        ])
    """
    builder = ChainBuilder(name)

    for option, value in chain_options.items():
        if hasattr(builder, option):
            method = getattr(builder, option)
            if callable(method):
                method(value)

    for step_def in steps:
        step_id = step_def.pop("id")
        prompt = step_def.pop("prompt", None)
        step_name = step_def.pop("name", step_id)

        builder.step(step_id, prompt, step_name, **step_def)

    return builder.build()
