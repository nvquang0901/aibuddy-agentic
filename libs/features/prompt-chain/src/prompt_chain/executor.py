"""Chain execution engine."""

import ast
import asyncio
import operator
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Protocol, Union

import structlog


# Safe built-in functions for expression evaluation
_SAFE_BUILTINS = {
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "abs": abs,
    "min": min,
    "max": max,
}

# Safe operators for expression evaluation
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.And: lambda a, b: a and b,
    ast.Or: lambda a, b: a or b,
    ast.Not: operator.not_,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


def _safe_eval_node(node: ast.AST, context: Dict[str, Any]) -> Any:
    """Recursively evaluate AST node safely."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body, context)
    elif isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.Name):
        if node.id in context:
            return context[node.id]
        raise NameError(f"Name '{node.id}' is not defined")
    elif isinstance(node, ast.BinOp):
        left = _safe_eval_node(node.left, context)
        right = _safe_eval_node(node.right, context)
        op_func = _SAFE_OPERATORS.get(type(node.op))
        if op_func:
            return op_func(left, right)
        raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
    elif isinstance(node, ast.UnaryOp):
        operand = _safe_eval_node(node.operand, context)
        op_func = _SAFE_OPERATORS.get(type(node.op))
        if op_func:
            return op_func(operand)
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
    elif isinstance(node, ast.Compare):
        left = _safe_eval_node(node.left, context)
        for op, comparator in zip(node.ops, node.comparators):
            right = _safe_eval_node(comparator, context)
            op_func = _SAFE_OPERATORS.get(type(op))
            if not op_func:
                raise ValueError(f"Unsupported comparison: {type(op).__name__}")
            if not op_func(left, right):
                return False
            left = right
        return True
    elif isinstance(node, ast.BoolOp):
        values = [_safe_eval_node(v, context) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(values)
        elif isinstance(node.op, ast.Or):
            return any(values)
    elif isinstance(node, ast.IfExp):
        test = _safe_eval_node(node.test, context)
        if test:
            return _safe_eval_node(node.body, context)
        return _safe_eval_node(node.orelse, context)
    elif isinstance(node, ast.Subscript):
        value = _safe_eval_node(node.value, context)
        slice_val = _safe_eval_node(node.slice, context)
        return value[slice_val]
    elif isinstance(node, ast.Attribute):
        value = _safe_eval_node(node.value, context)
        return getattr(value, node.attr)
    elif isinstance(node, ast.List):
        return [_safe_eval_node(elt, context) for elt in node.elts]
    elif isinstance(node, ast.Tuple):
        return tuple(_safe_eval_node(elt, context) for elt in node.elts)
    elif isinstance(node, ast.Dict):
        return {
            _safe_eval_node(k, context): _safe_eval_node(v, context)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    elif isinstance(node, ast.Call):
        # Only allow safe built-in functions
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name in _SAFE_BUILTINS:
            args = [_safe_eval_node(arg, context) for arg in node.args]
            return _SAFE_BUILTINS[func_name](*args)
        raise ValueError(f"Function call not allowed: {func_name}")

    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_eval_expression(expression: str, context: Dict[str, Any]) -> Any:
    """
    Safely evaluate a simple expression using AST parsing.

    Args:
        expression: Expression string to evaluate
        context: Variable context for evaluation

    Returns:
        Evaluation result

    Raises:
        ValueError: If expression contains unsafe constructs
    """
    try:
        tree = ast.parse(expression, mode='eval')
        return _safe_eval_node(tree.body, context)
    except SyntaxError as e:
        raise ValueError(f"Invalid expression syntax: {e}")
    except Exception as e:
        raise ValueError(f"Expression evaluation failed: {e}")

from prompt_chain.models import (
    Chain,
    ChainContext,
    ChainResult,
    ChainStep,
    StepResult,
    StepType,
)
from prompt_chain.transformers import get_registry, TransformerRegistry

logger = structlog.get_logger(__name__)


class LLMProtocol(Protocol):
    """Protocol for LLM interface."""

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: System prompt
            model: Model to use
            temperature: Temperature
            max_tokens: Max tokens
            **kwargs: Additional options

        Returns:
            Generated text
        """
        ...


class SimpleLLM:
    """Simple LLM wrapper for testing."""

    def __init__(
        self,
        generate_fn: Optional[Callable[..., str]] = None,
    ):
        """Initialize simple LLM.

        Args:
            generate_fn: Custom generate function
        """
        self._generate_fn = generate_fn

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> str:
        """Generate response."""
        if self._generate_fn:
            return self._generate_fn(
                prompt=prompt,
                system_prompt=system_prompt,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        return f"Response to: {prompt[:100]}..."


class ChainExecutor:
    """Executes prompt chains."""

    def __init__(
        self,
        llm: LLMProtocol,
        transformer_registry: Optional[TransformerRegistry] = None,
    ):
        """Initialize chain executor.

        Args:
            llm: LLM instance for generation
            transformer_registry: Custom transformer registry
        """
        self.llm = llm
        self.transformers = transformer_registry or get_registry()
        self._hooks: Dict[str, List[Callable]] = {
            "before_step": [],
            "after_step": [],
            "on_error": [],
            "on_branch": [],
        }

    def on_before_step(self, callback: Callable) -> "ChainExecutor":
        """Register before step hook.

        Args:
            callback: Callback function(step, context)

        Returns:
            Self for chaining
        """
        self._hooks["before_step"].append(callback)
        return self

    def on_after_step(self, callback: Callable) -> "ChainExecutor":
        """Register after step hook.

        Args:
            callback: Callback function(step, result, context)

        Returns:
            Self for chaining
        """
        self._hooks["after_step"].append(callback)
        return self

    def on_error(self, callback: Callable) -> "ChainExecutor":
        """Register error hook.

        Args:
            callback: Callback function(step, error, context)

        Returns:
            Self for chaining
        """
        self._hooks["on_error"].append(callback)
        return self

    def on_branch(self, callback: Callable) -> "ChainExecutor":
        """Register branch hook.

        Args:
            callback: Callback function(from_step, to_step, condition, context)

        Returns:
            Self for chaining
        """
        self._hooks["on_branch"].append(callback)
        return self

    async def execute(
        self,
        chain: Chain,
        inputs: Optional[Dict[str, Any]] = None,
        context: Optional[ChainContext] = None,
    ) -> ChainResult:
        """Execute a chain.

        Args:
            chain: Chain to execute
            inputs: Input variables
            context: Existing context to continue from

        Returns:
            ChainResult with final output and all step results
        """
        # Initialize context
        ctx = context or ChainContext()
        if inputs:
            ctx.initial_input = inputs
            ctx.variables.update(inputs)

        # Initialize result
        result = ChainResult(
            chain_id=chain.id,
            chain_name=chain.name,
            context=ctx,
        )

        # Get entry step
        current_step = chain.get_entry_step()
        if not current_step:
            result.fail("Chain has no entry step")
            return result

        steps_executed = 0
        start_time = time.time()

        try:
            while current_step and steps_executed < chain.max_steps:
                # Check timeout
                elapsed = time.time() - start_time
                if elapsed > chain.timeout_seconds:
                    result.fail(f"Chain timeout after {elapsed:.1f}s", current_step.id)
                    return result

                # Execute step
                ctx.current_step = current_step.id
                step_result = await self._execute_step(current_step, chain, ctx)
                result.add_step_result(step_result)

                if not step_result.success:
                    # Check for fallback
                    if current_step.fallback_step:
                        fallback = chain.get_step(current_step.fallback_step)
                        if fallback:
                            current_step = fallback
                            steps_executed += 1
                            continue

                    result.fail(step_result.error or "Step failed", current_step.id)
                    return result

                # Store output in context
                if current_step.store_in_context:
                    ctx.set_step_output(current_step.context_key, step_result.output)

                # Determine next step
                next_step = await self._get_next_step(current_step, chain, ctx)
                current_step = next_step
                steps_executed += 1

            # Determine final output
            output = self._get_final_output(chain, ctx)
            result.complete(output)

        except Exception as e:
            logger.exception("Chain execution error", chain_id=chain.id)
            result.fail(str(e), ctx.current_step)

        return result

    async def _execute_step(
        self,
        step: ChainStep,
        chain: Chain,
        ctx: ChainContext,
    ) -> StepResult:
        """Execute a single step.

        Args:
            step: Step to execute
            chain: Parent chain
            ctx: Current context

        Returns:
            StepResult
        """
        result = StepResult(
            step_id=step.id,
            step_name=step.name,
            step_type=step.step_type,
        )

        # Call before hooks
        for hook in self._hooks["before_step"]:
            try:
                await self._call_hook(hook, step, ctx)
            except Exception as e:
                logger.warning("Before step hook error", error=str(e))

        try:
            # Execute based on step type
            if step.step_type == StepType.PROMPT:
                output = await self._execute_prompt_step(step, chain, ctx, result)
            elif step.step_type == StepType.TRANSFORM:
                output = await self._execute_transform_step(step, ctx, result)
            elif step.step_type == StepType.BRANCH:
                output = await self._execute_branch_step(step, ctx, result)
            elif step.step_type == StepType.PARALLEL:
                output = await self._execute_parallel_step(step, chain, ctx, result)
            elif step.step_type == StepType.LOOP:
                output = await self._execute_loop_step(step, chain, ctx, result)
            elif step.step_type == StepType.AGGREGATE:
                output = await self._execute_aggregate_step(step, ctx, result)
            elif step.step_type == StepType.VALIDATE:
                output = await self._execute_validate_step(step, ctx, result)
            elif step.step_type == StepType.FALLBACK:
                output = await self._execute_prompt_step(step, chain, ctx, result)
            else:
                output = await self._execute_prompt_step(step, chain, ctx, result)

            result.complete(output)

        except Exception as e:
            # Handle retries
            if step.retry_count > 0 and result.retry_count < step.retry_count:
                result.retry_count += 1
                await asyncio.sleep(step.retry_delay)
                return await self._execute_step(step, chain, ctx)

            result.fail(str(e))

            # Call error hooks
            for hook in self._hooks["on_error"]:
                try:
                    await self._call_hook(hook, step, e, ctx)
                except Exception as hook_error:
                    logger.warning("Error hook error", error=str(hook_error))

        # Call after hooks
        for hook in self._hooks["after_step"]:
            try:
                await self._call_hook(hook, step, result, ctx)
            except Exception as e:
                logger.warning("After step hook error", error=str(e))

        return result

    async def _execute_prompt_step(
        self,
        step: ChainStep,
        chain: Chain,
        ctx: ChainContext,
        result: StepResult,
    ) -> Any:
        """Execute a prompt step.

        Args:
            step: Step to execute
            chain: Parent chain
            ctx: Current context
            result: Step result to update

        Returns:
            Step output
        """
        if not step.prompt_template:
            raise ValueError(f"Step {step.id} has no prompt template")

        # Render prompt template
        template_vars = ctx.to_template_vars()
        prompt = self._render_template(step.prompt_template, template_vars)

        # Get model settings
        model = step.model or chain.default_model
        temperature = step.temperature if step.temperature is not None else chain.default_temperature
        max_tokens = step.max_tokens or chain.default_max_tokens

        # Render system prompt if present
        system_prompt = None
        if step.system_prompt:
            system_prompt = self._render_template(step.system_prompt, template_vars)

        # Call LLM
        raw_output = await self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        result.raw_output = raw_output

        # Apply transformer if specified
        output = raw_output
        if step.transformer:
            output = self.transformers.apply(
                raw_output,
                step.transformer,
                step.transformer_config,
            )

        return output

    async def _execute_transform_step(
        self,
        step: ChainStep,
        ctx: ChainContext,
        result: StepResult,
    ) -> Any:
        """Execute a transform step.

        Args:
            step: Step to execute
            ctx: Current context
            result: Step result

        Returns:
            Transformed output
        """
        if not step.transformer:
            raise ValueError(f"Transform step {step.id} has no transformer")

        # Get input from previous step or context
        prev_step = ctx.executed_steps[-1] if ctx.executed_steps else None
        input_data = ctx.step_outputs.get(prev_step, "") if prev_step else ""

        return self.transformers.apply(
            str(input_data),
            step.transformer,
            step.transformer_config,
        )

    async def _execute_branch_step(
        self,
        step: ChainStep,
        ctx: ChainContext,
        result: StepResult,
    ) -> Any:
        """Execute a branch step.

        Args:
            step: Step to execute
            ctx: Current context
            result: Step result

        Returns:
            Branch target step ID
        """
        template_vars = ctx.to_template_vars()

        for condition in step.conditions:
            if condition.evaluate(template_vars):
                # Call branch hooks
                for hook in self._hooks["on_branch"]:
                    try:
                        await self._call_hook(
                            hook,
                            step.id,
                            condition.target_step,
                            condition,
                            ctx,
                        )
                    except Exception as e:
                        logger.warning("Branch hook error", error=str(e))

                return {"branch_target": condition.target_step}

        # Return default if no condition matched
        return {"branch_target": step.default_next}

    async def _execute_parallel_step(
        self,
        step: ChainStep,
        chain: Chain,
        ctx: ChainContext,
        result: StepResult,
    ) -> Dict[str, Any]:
        """Execute steps in parallel.

        Args:
            step: Step to execute
            chain: Parent chain
            ctx: Current context
            result: Step result

        Returns:
            Dict of step outputs
        """
        tasks = []
        for step_id in step.parallel_steps:
            parallel_step = chain.get_step(step_id)
            if parallel_step:
                # Create isolated context copy for each parallel execution
                parallel_ctx = ChainContext(
                    initial_input=ctx.initial_input.copy(),
                    variables=ctx.variables.copy(),
                    step_outputs=ctx.step_outputs.copy(),
                )
                tasks.append(
                    self._execute_step(parallel_step, chain, parallel_ctx)
                )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        outputs = {}
        for step_id, step_result in zip(step.parallel_steps, results):
            if isinstance(step_result, Exception):
                outputs[step_id] = {"error": str(step_result)}
            else:
                outputs[step_id] = step_result.output

        return outputs

    async def _execute_loop_step(
        self,
        step: ChainStep,
        chain: Chain,
        ctx: ChainContext,
        result: StepResult,
    ) -> List[Any]:
        """Execute a loop step.

        Args:
            step: Step to execute
            chain: Parent chain
            ctx: Current context
            result: Step result

        Returns:
            List of outputs
        """
        if not step.loop_over or not step.loop_step:
            raise ValueError(f"Loop step {step.id} missing loop_over or loop_step")

        items = ctx.get(step.loop_over, [])
        if not isinstance(items, list):
            items = [items]

        loop_step = chain.get_step(step.loop_step)
        if not loop_step:
            raise ValueError(f"Loop step {step.loop_step} not found")

        outputs = []
        for i, item in enumerate(items[: step.max_iterations]):
            # Set loop variables in context
            loop_ctx = ChainContext(
                initial_input=ctx.initial_input.copy(),
                variables={
                    **ctx.variables,
                    "item": item,
                    "index": i,
                    "loop_items": items,
                },
                step_outputs=ctx.step_outputs.copy(),
            )

            step_result = await self._execute_step(loop_step, chain, loop_ctx)
            outputs.append(step_result.output)

        return outputs

    async def _execute_aggregate_step(
        self,
        step: ChainStep,
        ctx: ChainContext,
        result: StepResult,
    ) -> Any:
        """Execute an aggregate step.

        Args:
            step: Step to execute
            ctx: Current context
            result: Step result

        Returns:
            Aggregated output
        """
        values = []
        for step_id in step.aggregate_from:
            value = ctx.step_outputs.get(step_id)
            if value is not None:
                values.append(value)

        if step.aggregate_strategy == "list":
            return values
        elif step.aggregate_strategy == "concat":
            return "\n".join(str(v) for v in values)
        elif step.aggregate_strategy == "merge":
            merged = {}
            for v in values:
                if isinstance(v, dict):
                    merged.update(v)
            return merged
        elif step.aggregate_strategy == "first":
            return values[0] if values else None
        elif step.aggregate_strategy == "last":
            return values[-1] if values else None
        else:
            return values

    async def _execute_validate_step(
        self,
        step: ChainStep,
        ctx: ChainContext,
        result: StepResult,
    ) -> bool:
        """Execute a validation step.

        Args:
            step: Step to execute
            ctx: Current context
            result: Step result

        Returns:
            True if validation passes
        """
        # Get value to validate from previous step
        prev_step = ctx.executed_steps[-1] if ctx.executed_steps else None
        value = ctx.step_outputs.get(prev_step) if prev_step else None

        # Validate with expression
        if step.validation_expression:
            template_vars = ctx.to_template_vars()
            template_vars["value"] = value
            try:
                valid = bool(safe_eval_expression(step.validation_expression, template_vars))
                if not valid:
                    raise ValueError(f"Validation failed: {step.validation_expression}")
            except ValueError as e:
                raise ValueError(f"Validation error: {e}")

        # JSON schema validation would go here
        # (requires jsonschema library)

        return True

    async def _get_next_step(
        self,
        current_step: ChainStep,
        chain: Chain,
        ctx: ChainContext,
    ) -> Optional[ChainStep]:
        """Determine the next step to execute.

        Args:
            current_step: Current step
            chain: Parent chain
            ctx: Current context

        Returns:
            Next step or None
        """
        # Check for branch step output
        if current_step.step_type == StepType.BRANCH:
            output = ctx.step_outputs.get(current_step.context_key, {})
            target = output.get("branch_target") if isinstance(output, dict) else None
            if target:
                return chain.get_step(target)

        # Check for explicit next step in conditions (for prompt steps too)
        if current_step.conditions:
            template_vars = ctx.to_template_vars()
            for condition in current_step.conditions:
                if condition.evaluate(template_vars):
                    return chain.get_step(condition.target_step)

        # Check default next
        if current_step.default_next:
            return chain.get_step(current_step.default_next)

        # Fall back to sequential order
        return chain.get_next_step(current_step.id)

    def _get_final_output(
        self,
        chain: Chain,
        ctx: ChainContext,
    ) -> Any:
        """Get the final output of the chain.

        Args:
            chain: Chain
            ctx: Context

        Returns:
            Final output
        """
        # Use specified output step
        if chain.output_step:
            return ctx.step_outputs.get(chain.output_step)

        # Use last executed step
        if ctx.executed_steps:
            return ctx.step_outputs.get(ctx.executed_steps[-1])

        return None

    def _render_template(
        self,
        template: str,
        variables: Dict[str, Any],
    ) -> str:
        """Render a template with variables.

        Args:
            template: Template string with {var} placeholders
            variables: Variables to substitute

        Returns:
            Rendered string
        """

        def replace(match):
            key = match.group(1)
            value = variables.get(key)
            if value is None:
                # Try dot notation
                parts = key.split(".")
                value = variables
                for part in parts:
                    if isinstance(value, dict):
                        value = value.get(part)
                    else:
                        value = None
                        break
            return str(value) if value is not None else match.group(0)

        return re.sub(r"\{([^}]+)\}", replace, template)

    async def _call_hook(self, hook: Callable, *args, **kwargs):
        """Call a hook function.

        Args:
            hook: Hook function
            *args: Arguments
            **kwargs: Keyword arguments
        """
        if asyncio.iscoroutinefunction(hook):
            await hook(*args, **kwargs)
        else:
            hook(*args, **kwargs)


async def execute_chain(
    chain: Chain,
    llm: LLMProtocol,
    inputs: Optional[Dict[str, Any]] = None,
) -> ChainResult:
    """Convenience function to execute a chain.

    Args:
        chain: Chain to execute
        llm: LLM instance
        inputs: Input variables

    Returns:
        ChainResult
    """
    executor = ChainExecutor(llm)
    return await executor.execute(chain, inputs)
