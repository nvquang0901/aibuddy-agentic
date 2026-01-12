"""
Unified Tracing Decorators
Combines Opik and OpenTelemetry in single decorators
"""
import time
import functools
import asyncio
import logging
from typing import Callable, List, Optional, Any

from .opik_tracer import track as opik_track, dummy_track
from .otel_tracer import create_span
from .metrics import get_metrics

logger = logging.getLogger(__name__)


def trace(
    name: Optional[str] = None,
    tags: Optional[List[str]] = None,
    record_metrics: bool = True
) -> Callable:
    """
    Unified tracing decorator.
    Combines Opik LLM tracing and OpenTelemetry spans.

    Args:
        name: Span/trace name (defaults to function name)
        tags: Tags for Opik tracing
        record_metrics: Whether to record Prometheus metrics

    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        trace_name = name or func.__name__
        trace_tags = tags or []

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> Any:
            start_time = time.time()
            error = None

            # OpenTelemetry span
            with create_span(trace_name) as span:
                try:
                    # Apply Opik tracking if available
                    if opik_track and opik_track != dummy_track:
                        tracked_func = opik_track(tags=trace_tags)(func)
                        result = await tracked_func(*args, **kwargs)
                    else:
                        result = await func(*args, **kwargs)

                    return result

                except Exception as e:
                    error = e
                    if hasattr(span, 'set_attribute'):
                        span.set_attribute('error', True)
                        span.set_attribute('error.message', str(e))
                    raise

                finally:
                    latency = time.time() - start_time
                    if record_metrics:
                        metrics = get_metrics()
                        status = 500 if error else 200
                        metrics.record_request('TRACE', trace_name, status, latency)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> Any:
            start_time = time.time()
            error = None

            # OpenTelemetry span
            with create_span(trace_name) as span:
                try:
                    # Apply Opik tracking if available
                    if opik_track and opik_track != dummy_track:
                        tracked_func = opik_track(tags=trace_tags)(func)
                        result = tracked_func(*args, **kwargs)
                    else:
                        result = func(*args, **kwargs)

                    return result

                except Exception as e:
                    error = e
                    if hasattr(span, 'set_attribute'):
                        span.set_attribute('error', True)
                        span.set_attribute('error.message', str(e))
                    raise

                finally:
                    latency = time.time() - start_time
                    if record_metrics:
                        metrics = get_metrics()
                        status = 500 if error else 200
                        metrics.record_request('TRACE', trace_name, status, latency)

        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def trace_llm(
    model: Optional[str] = None,
    tags: Optional[List[str]] = None
) -> Callable:
    """
    Specialized decorator for LLM calls.
    Records token usage metrics.

    Args:
        model: LLM model name
        tags: Tags for tracing

    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        trace_name = f"llm_{func.__name__}"
        trace_tags = tags or ["llm"]

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> Any:
            with create_span(trace_name) as span:
                if model and hasattr(span, 'set_attribute'):
                    span.set_attribute('llm.model', model)

                # Apply Opik tracking
                if opik_track and opik_track != dummy_track:
                    tracked_func = opik_track(tags=trace_tags)(func)
                    result = await tracked_func(*args, **kwargs)
                else:
                    result = await func(*args, **kwargs)

                # Try to extract token usage from result
                metrics = get_metrics()
                if hasattr(result, 'usage'):
                    usage = result.usage
                    model_name = model or 'unknown'
                    if hasattr(usage, 'prompt_tokens'):
                        metrics.record_llm_tokens(model_name, usage.prompt_tokens, 0)
                    if hasattr(usage, 'completion_tokens'):
                        metrics.record_llm_tokens(model_name, 0, usage.completion_tokens)

                return result

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> Any:
            with create_span(trace_name) as span:
                if model and hasattr(span, 'set_attribute'):
                    span.set_attribute('llm.model', model)

                if opik_track and opik_track != dummy_track:
                    tracked_func = opik_track(tags=trace_tags)(func)
                    result = tracked_func(*args, **kwargs)
                else:
                    result = func(*args, **kwargs)

                return result

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
