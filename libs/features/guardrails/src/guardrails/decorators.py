"""Convenience decorators for guardrails."""

import asyncio
import functools
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar, Union

import structlog
from pydantic import BaseModel

from guardrails.models import (
    GuardrailConfig,
    GuardrailResult,
    GuardrailAction,
    PIIType,
    ToxicityCategory,
)
from guardrails.pipeline import GuardrailsPipeline, get_guardrails_pipeline
from guardrails.pii import PIIDetector, detect_pii, redact_pii
from guardrails.toxicity import ToxicityFilter, is_toxic
from guardrails.rate_limiter import RateLimiter, RateLimitConfig
from guardrails.schema import validate_output

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class GuardrailError(Exception):
    """Error raised when guardrail blocks content."""

    def __init__(self, result: GuardrailResult):
        """Initialize error.

        Args:
            result: The guardrail result that caused the block
        """
        self.result = result
        messages = [v.message for v in result.violations]
        super().__init__(f"Guardrail blocked: {'; '.join(messages)}")


def with_guardrails(
    config: Optional[GuardrailConfig] = None,
    pipeline: Optional[GuardrailsPipeline] = None,
    input_param: str = "text",
    output_key: Optional[str] = None,
    user_id_param: Optional[str] = None,
    raise_on_block: bool = True,
    redact_pii_in_output: bool = False,
):
    """Decorator to add guardrails to a function.

    Args:
        config: Guardrail configuration
        pipeline: Custom pipeline instance
        input_param: Name of input parameter to check
        output_key: Key in output dict to check (None = entire output)
        user_id_param: Parameter name for user ID
        raise_on_block: Raise exception on block
        redact_pii_in_output: Redact PII in output

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            pipe = pipeline or get_guardrails_pipeline(config)

            # Get input text
            input_text = kwargs.get(input_param, "")
            if not input_text and args:
                input_text = str(args[0])

            # Get user ID
            user_id = "default"
            if user_id_param and user_id_param in kwargs:
                user_id = kwargs[user_id_param]

            # Check input
            input_result = await pipe.check_input(input_text, user_id=user_id)

            if not input_result.passed:
                if raise_on_block:
                    raise GuardrailError(input_result)
                return None

            # Use modified input if available
            if input_result.modified_content:
                kwargs[input_param] = input_result.modified_content

            # Call function
            result = await func(*args, **kwargs)

            # Check output
            if result is not None:
                output_text = result
                if output_key and isinstance(result, dict):
                    output_text = result.get(output_key, "")

                output_result = await pipe.check_output(str(output_text))

                if not output_result.passed:
                    if raise_on_block:
                        raise GuardrailError(output_result)
                    return None

                # Redact PII in output if requested
                if redact_pii_in_output and output_result.pii and output_result.pii.has_pii:
                    if isinstance(result, str):
                        result = output_result.pii.redacted_text
                    elif isinstance(result, dict) and output_key:
                        result[output_key] = output_result.pii.redacted_text

            return result

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def rate_limited(
    tokens_per_call: int = 0,
    cost_per_call: float = 0.0,
    config: Optional[RateLimitConfig] = None,
    user_id_param: Optional[str] = None,
    wait_on_limit: bool = False,
    max_wait: float = 60.0,
):
    """Decorator to add rate limiting to a function.

    Args:
        tokens_per_call: Estimated tokens per call
        cost_per_call: Estimated cost per call
        config: Rate limit configuration
        user_id_param: Parameter name for user ID
        wait_on_limit: Wait for capacity instead of blocking
        max_wait: Maximum wait time in seconds

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        limiter = RateLimiter(config)

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            user_id = "default"
            if user_id_param and user_id_param in kwargs:
                user_id = kwargs[user_id_param]

            if wait_on_limit:
                status = await limiter.wait_for_capacity(
                    tokens=tokens_per_call,
                    cost=cost_per_call,
                    user_id=user_id,
                    max_wait=max_wait,
                )
            else:
                status = await limiter.check_limit(
                    tokens=tokens_per_call,
                    cost=cost_per_call,
                    user_id=user_id,
                )

            if not status.allowed:
                raise Exception(f"Rate limit exceeded. Wait {status.wait_seconds:.1f}s")

            # Call function
            result = await func(*args, **kwargs)

            # Record usage
            await limiter.consume(
                tokens=tokens_per_call,
                cost=cost_per_call,
                user_id=user_id,
            )

            return result

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def validate_schema(
    schema_name: Optional[str] = None,
    schema: Optional[Dict[str, Any]] = None,
    pydantic_model: Optional[Type[BaseModel]] = None,
    raise_on_invalid: bool = True,
):
    """Decorator to validate function output against a schema.

    Args:
        schema_name: Name of registered schema
        schema: Custom JSON Schema
        pydantic_model: Pydantic model class
        raise_on_invalid: Raise exception on invalid output

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            result = await func(*args, **kwargs)

            if result is not None:
                validation = validate_output(
                    result,
                    schema_name=schema_name,
                    schema=schema,
                    pydantic_model=pydantic_model,
                )

                if not validation.valid:
                    if raise_on_invalid:
                        errors = "; ".join(e.message for e in validation.errors)
                        raise ValueError(f"Output validation failed: {errors}")
                    return None

                # Return coerced value if available
                if validation.coerced_value is not None:
                    return validation.coerced_value

            return result

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def redact_pii_output(
    pii_types: Optional[List[PIIType]] = None,
    output_key: Optional[str] = None,
):
    """Decorator to redact PII from function output.

    Args:
        pii_types: Types of PII to redact (None = all)
        output_key: Key in output dict to redact

    Returns:
        Decorated function
    """
    detector = PIIDetector(pii_types=pii_types)

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            result = await func(*args, **kwargs)

            if result is not None:
                if isinstance(result, str):
                    return detector.redact(result)
                elif isinstance(result, dict) and output_key:
                    text = result.get(output_key)
                    if text:
                        result[output_key] = detector.redact(str(text))

            return result

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def block_toxic(
    categories: Optional[List[ToxicityCategory]] = None,
    threshold: float = 0.7,
    check_input: bool = True,
    check_output: bool = True,
    input_param: str = "text",
):
    """Decorator to block toxic content.

    Args:
        categories: Categories to check
        threshold: Toxicity threshold
        check_input: Check input for toxicity
        check_output: Check output for toxicity
        input_param: Input parameter name

    Returns:
        Decorated function
    """
    filter_ = ToxicityFilter(categories=categories)

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            # Check input
            if check_input:
                input_text = kwargs.get(input_param, "")
                if not input_text and args:
                    input_text = str(args[0])

                result = filter_.analyze(input_text)
                if result.is_toxic and result.overall_score >= threshold:
                    raise ValueError(f"Toxic input detected: {result.explanation}")

            # Call function
            output = await func(*args, **kwargs)

            # Check output
            if check_output and output is not None:
                output_text = str(output)
                result = filter_.analyze(output_text)
                if result.is_toxic and result.overall_score >= threshold:
                    raise ValueError(f"Toxic output detected: {result.explanation}")

            return output

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def require_safe_input(
    max_length: int = 10000,
    block_injection: bool = True,
    block_pii: bool = False,
    input_param: str = "text",
):
    """Decorator to require safe input.

    Args:
        max_length: Maximum input length
        block_injection: Block injection attempts
        block_pii: Block PII in input
        input_param: Input parameter name

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            # Get input text
            input_text = kwargs.get(input_param, "")
            if not input_text and args:
                input_text = str(args[0])

            # Check length
            if len(input_text) > max_length:
                raise ValueError(f"Input too long: {len(input_text)} > {max_length}")

            # Check injection
            if block_injection:
                from guardrails.validators import InjectionValidator
                validator = InjectionValidator()
                result = validator.validate(input_text)
                if not result.valid:
                    messages = [v.message for v in result.violations]
                    raise ValueError(f"Unsafe input: {'; '.join(messages)}")

            # Check PII
            if block_pii:
                pii_result = detect_pii(input_text)
                if pii_result.has_pii:
                    raise ValueError(f"PII detected in input: {pii_result.pii_types_found}")

            return await func(*args, **kwargs)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def log_guardrail_events(
    log_violations: bool = True,
    log_blocks: bool = True,
    include_content: bool = False,
):
    """Decorator to log guardrail events.

    Args:
        log_violations: Log all violations
        log_blocks: Log blocks
        include_content: Include content in logs

    Returns:
        Decorated function
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            try:
                result = await func(*args, **kwargs)

                # Log success
                logger.debug(
                    "Guardrail check passed",
                    function=func.__name__,
                )
                return result

            except GuardrailError as e:
                if log_blocks:
                    log_data = {
                        "function": func.__name__,
                        "violations": len(e.result.violations),
                        "action": e.result.action.value,
                    }
                    if include_content:
                        log_data["content"] = e.result.original_content[:100]

                    logger.warning("Guardrail blocked", **log_data)
                raise

            except Exception as e:
                logger.error(
                    "Guardrail error",
                    function=func.__name__,
                    error=str(e),
                )
                raise

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return asyncio.run(async_wrapper(*args, **kwargs))

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# Convenience aliases
guardrails = with_guardrails
rate_limit = rate_limited
safe_input = require_safe_input
no_toxic = block_toxic
no_pii = redact_pii_output
schema = validate_schema
