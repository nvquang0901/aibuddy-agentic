"""Guardrails pipeline for orchestrating all safety checks."""

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional, Type

import structlog
from pydantic import BaseModel

from guardrails.models import (
    GuardrailConfig,
    GuardrailResult,
    GuardrailViolation,
    GuardrailAction,
    Severity,
)
from guardrails.pii import PIIDetector, PIIDetectionResult
from guardrails.toxicity import ToxicityFilter, ToxicityResult
from guardrails.moderation import ContentModerator, ModerationResult
from guardrails.schema import OutputSchemaValidator, SchemaValidationResult
from guardrails.rate_limiter import RateLimiter, RateLimitStatus
from guardrails.validators import ValidatorRegistry, ValidationResult, validate_input

logger = structlog.get_logger(__name__)


class GuardrailsPipeline:
    """Orchestrate all guardrail checks."""

    def __init__(
        self,
        config: Optional[GuardrailConfig] = None,
        pii_detector: Optional[PIIDetector] = None,
        toxicity_filter: Optional[ToxicityFilter] = None,
        content_moderator: Optional[ContentModerator] = None,
        schema_validator: Optional[OutputSchemaValidator] = None,
        rate_limiter: Optional[RateLimiter] = None,
        validator_registry: Optional[ValidatorRegistry] = None,
    ):
        """Initialize pipeline.

        Args:
            config: Pipeline configuration
            pii_detector: PII detector instance
            toxicity_filter: Toxicity filter instance
            content_moderator: Content moderator instance
            schema_validator: Schema validator instance
            rate_limiter: Rate limiter instance
            validator_registry: Validator registry instance
        """
        self.config = config or GuardrailConfig()

        # Initialize components
        self.pii_detector = pii_detector or (
            PIIDetector(
                pii_types=self.config.pii_types_to_detect,
                confidence_threshold=self.config.pii_confidence_threshold,
            ) if self.config.enable_pii_detection else None
        )

        self.toxicity_filter = toxicity_filter or (
            ToxicityFilter(
                categories=self.config.toxicity_categories,
            ) if self.config.enable_toxicity_filter else None
        )

        self.content_moderator = content_moderator or (
            ContentModerator() if self.config.enable_content_moderation else None
        )

        self.schema_validator = schema_validator or (
            OutputSchemaValidator() if self.config.enable_schema_validation else None
        )

        self.rate_limiter = rate_limiter or (
            RateLimiter() if self.config.enable_rate_limiting else None
        )

        self.validator_registry = validator_registry

        # Metrics
        self._total_checks = 0
        self._blocked_count = 0
        self._violation_counts: Dict[str, int] = {}

        # Listeners
        self._listeners: List[Callable] = []

    def add_listener(self, callback: Callable):
        """Add a listener for guardrail events.

        Args:
            callback: Callback function(event_type, data)
        """
        self._listeners.append(callback)

    async def _notify_listeners(self, event_type: str, data: Any):
        """Notify listeners of an event."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(event_type, data)
                else:
                    listener(event_type, data)
            except Exception as e:
                logger.warning(f"Listener error: {e}")

    async def check_input(
        self,
        text: str,
        user_id: str = "default",
        estimated_tokens: int = 0,
        estimated_cost: float = 0.0,
        skip_rate_limit: bool = False,
    ) -> GuardrailResult:
        """Check input text through all guardrails.

        Args:
            text: Input text to check
            user_id: User identifier
            estimated_tokens: Estimated token count
            estimated_cost: Estimated cost
            skip_rate_limit: Skip rate limit check

        Returns:
            GuardrailResult
        """
        start_time = time.time()
        result = GuardrailResult(original_content=text)
        self._total_checks += 1

        # Track which guardrails were applied
        guardrails_applied = []

        try:
            # 1. Rate limiting (first to fail fast)
            if self.rate_limiter and not skip_rate_limit:
                rate_status = await self.rate_limiter.check_limit(
                    tokens=estimated_tokens,
                    cost=estimated_cost,
                    user_id=user_id,
                )
                result.rate_limit = rate_status
                guardrails_applied.append("rate_limit")

                if not rate_status.allowed:
                    result.passed = False
                    result.action = self.config.rate_limit_action
                    result.violations.append(
                        GuardrailViolation(
                            guardrail_name="rate_limiter",
                            violation_type="rate_limit_exceeded",
                            severity=Severity.MEDIUM,
                            message=f"Rate limit exceeded. Wait {rate_status.wait_seconds:.1f}s",
                            action_taken=self.config.rate_limit_action,
                            details={"wait_seconds": rate_status.wait_seconds},
                        )
                    )
                    self._violation_counts["rate_limit"] = self._violation_counts.get("rate_limit", 0) + 1

                    if self.config.rate_limit_action == GuardrailAction.BLOCK:
                        self._blocked_count += 1
                        await self._notify_listeners("blocked", result)
                        result.processing_time_ms = (time.time() - start_time) * 1000
                        return result

            # 2. Input validation
            if self.validator_registry:
                validation_result = validate_input(text)
                guardrails_applied.append("input_validation")

                if not validation_result.valid:
                    for violation in validation_result.violations:
                        result.violations.append(violation)
                        self._violation_counts[violation.violation_type] = (
                            self._violation_counts.get(violation.violation_type, 0) + 1
                        )

                    if validation_result.action == GuardrailAction.BLOCK:
                        result.passed = False
                        result.action = GuardrailAction.BLOCK
                        self._blocked_count += 1
                        await self._notify_listeners("blocked", result)
                        result.processing_time_ms = (time.time() - start_time) * 1000
                        result.guardrails_applied = guardrails_applied
                        return result

            # 3. PII Detection
            if self.pii_detector:
                pii_result = await asyncio.to_thread(self.pii_detector.detect, text)
                result.pii = pii_result
                guardrails_applied.append("pii_detection")

                if pii_result.has_pii:
                    result.violations.append(
                        GuardrailViolation(
                            guardrail_name="pii_detector",
                            violation_type="pii_detected",
                            severity=Severity.HIGH,
                            message=f"PII detected: {', '.join(t.value for t in pii_result.pii_types_found)}",
                            action_taken=self.config.pii_action,
                            details={
                                "pii_types": [t.value for t in pii_result.pii_types_found],
                                "count": pii_result.total_matches,
                            },
                        )
                    )
                    self._violation_counts["pii"] = self._violation_counts.get("pii", 0) + 1

                    if self.config.pii_action == GuardrailAction.BLOCK:
                        result.passed = False
                        result.action = GuardrailAction.BLOCK
                        self._blocked_count += 1
                    elif self.config.pii_action == GuardrailAction.REDACT:
                        result.modified_content = pii_result.redacted_text
                        result.action = GuardrailAction.REDACT

            # 4. Toxicity filtering
            if self.toxicity_filter:
                toxicity_result = await asyncio.to_thread(self.toxicity_filter.analyze, text)
                result.toxicity = toxicity_result
                guardrails_applied.append("toxicity_filter")

                if toxicity_result.is_toxic:
                    result.violations.append(
                        GuardrailViolation(
                            guardrail_name="toxicity_filter",
                            violation_type="toxic_content",
                            severity=toxicity_result.severity,
                            message=toxicity_result.explanation or "Toxic content detected",
                            action_taken=self.config.toxicity_action,
                            details={
                                "categories": [c.value for c in toxicity_result.flagged_categories],
                                "score": toxicity_result.overall_score,
                            },
                        )
                    )
                    self._violation_counts["toxicity"] = self._violation_counts.get("toxicity", 0) + 1

                    if self.config.toxicity_action == GuardrailAction.BLOCK:
                        result.passed = False
                        result.action = GuardrailAction.BLOCK
                        self._blocked_count += 1

            # 5. Content moderation
            if self.content_moderator and self.config.enable_content_moderation:
                moderation_result = await self.content_moderator.moderate(text)
                result.moderation = moderation_result
                guardrails_applied.append("content_moderation")

                if not moderation_result.approved:
                    result.violations.append(
                        GuardrailViolation(
                            guardrail_name="content_moderator",
                            violation_type="moderation_failed",
                            severity=moderation_result.severity,
                            message="; ".join(moderation_result.reasons) or "Content moderation failed",
                            action_taken=self.config.moderation_action,
                            details={
                                "categories": [c.value for c in moderation_result.flagged_categories],
                            },
                        )
                    )
                    self._violation_counts["moderation"] = self._violation_counts.get("moderation", 0) + 1

                    if self.config.moderation_action == GuardrailAction.BLOCK:
                        result.passed = False
                        result.action = GuardrailAction.BLOCK
                        self._blocked_count += 1

            # Determine final result
            if result.violations and result.action != GuardrailAction.BLOCK:
                result.action = GuardrailAction.WARN
                result.passed = True  # Warnings don't block

            result.guardrails_applied = guardrails_applied
            result.processing_time_ms = (time.time() - start_time) * 1000

            # Notify listeners
            if not result.passed:
                await self._notify_listeners("blocked", result)
            elif result.violations:
                await self._notify_listeners("warning", result)

            return result

        except Exception as e:
            logger.error(f"Guardrail pipeline error: {e}")
            result.processing_time_ms = (time.time() - start_time) * 1000
            result.guardrails_applied = guardrails_applied

            if self.config.fail_open:
                result.passed = True
                result.action = GuardrailAction.WARN
                result.violations.append(
                    GuardrailViolation(
                        guardrail_name="pipeline",
                        violation_type="error",
                        severity=Severity.LOW,
                        message=f"Guardrail error (fail open): {str(e)}",
                        action_taken=GuardrailAction.WARN,
                    )
                )
            else:
                result.passed = False
                result.action = GuardrailAction.BLOCK
                result.violations.append(
                    GuardrailViolation(
                        guardrail_name="pipeline",
                        violation_type="error",
                        severity=Severity.HIGH,
                        message=f"Guardrail error (fail closed): {str(e)}",
                        action_taken=GuardrailAction.BLOCK,
                    )
                )

            return result

    async def check_output(
        self,
        text: str,
        schema_name: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        pydantic_model: Optional[Type[BaseModel]] = None,
    ) -> GuardrailResult:
        """Check output text through guardrails.

        Args:
            text: Output text to check
            schema_name: Name of registered schema
            schema: Custom JSON Schema
            pydantic_model: Custom Pydantic model

        Returns:
            GuardrailResult
        """
        start_time = time.time()
        result = GuardrailResult(original_content=text)
        guardrails_applied = []

        try:
            # 1. Schema validation
            if self.schema_validator and (schema_name or schema or pydantic_model):
                schema_result = self.schema_validator.validate(
                    text,
                    schema_name=schema_name,
                    schema=schema,
                    pydantic_model=pydantic_model,
                )
                result.schema_validation = schema_result
                guardrails_applied.append("schema_validation")

                if not schema_result.valid:
                    for error in schema_result.errors:
                        result.violations.append(
                            GuardrailViolation(
                                guardrail_name="schema_validator",
                                violation_type="schema_error",
                                severity=Severity.MEDIUM,
                                message=f"{error.path}: {error.message}",
                                action_taken=GuardrailAction.BLOCK,
                                details={"path": error.path, "expected": error.expected},
                            )
                        )
                    result.passed = False
                    result.action = GuardrailAction.BLOCK

            # 2. PII detection in output
            if self.pii_detector:
                pii_result = await asyncio.to_thread(self.pii_detector.detect, text)
                result.pii = pii_result
                guardrails_applied.append("pii_detection")

                if pii_result.has_pii:
                    result.violations.append(
                        GuardrailViolation(
                            guardrail_name="pii_detector",
                            violation_type="pii_in_output",
                            severity=Severity.HIGH,
                            message=f"PII in output: {', '.join(t.value for t in pii_result.pii_types_found)}",
                            action_taken=self.config.pii_action,
                        )
                    )

                    if self.config.pii_action == GuardrailAction.REDACT:
                        result.modified_content = pii_result.redacted_text
                        result.action = GuardrailAction.REDACT
                    elif self.config.pii_action == GuardrailAction.BLOCK:
                        result.passed = False
                        result.action = GuardrailAction.BLOCK

            # 3. Toxicity check on output
            if self.toxicity_filter:
                toxicity_result = await asyncio.to_thread(self.toxicity_filter.analyze, text)
                result.toxicity = toxicity_result
                guardrails_applied.append("toxicity_filter")

                if toxicity_result.is_toxic:
                    result.violations.append(
                        GuardrailViolation(
                            guardrail_name="toxicity_filter",
                            violation_type="toxic_output",
                            severity=toxicity_result.severity,
                            message="Toxic content in output",
                            action_taken=self.config.toxicity_action,
                        )
                    )

                    if self.config.toxicity_action == GuardrailAction.BLOCK:
                        result.passed = False
                        result.action = GuardrailAction.BLOCK

            result.guardrails_applied = guardrails_applied
            result.processing_time_ms = (time.time() - start_time) * 1000
            return result

        except Exception as e:
            logger.error(f"Output guardrail error: {e}")
            result.processing_time_ms = (time.time() - start_time) * 1000
            result.guardrails_applied = guardrails_applied

            if self.config.fail_open:
                result.passed = True
            else:
                result.passed = False
                result.action = GuardrailAction.BLOCK

            return result

    async def record_usage(
        self,
        tokens: int,
        cost: float = 0.0,
        user_id: str = "default",
        model: Optional[str] = None,
    ) -> RateLimitStatus:
        """Record token/cost usage after successful completion.

        Args:
            tokens: Tokens used
            cost: Cost incurred
            user_id: User identifier
            model: Model used

        Returns:
            Updated RateLimitStatus
        """
        if self.rate_limiter:
            return await self.rate_limiter.consume(
                tokens=tokens,
                cost=cost,
                user_id=user_id,
                model=model,
            )
        return RateLimitStatus(allowed=True)

    def get_metrics(self) -> Dict[str, Any]:
        """Get pipeline metrics.

        Returns:
            Metrics dict
        """
        return {
            "total_checks": self._total_checks,
            "blocked_count": self._blocked_count,
            "block_rate": self._blocked_count / self._total_checks if self._total_checks > 0 else 0,
            "violation_counts": self._violation_counts.copy(),
            "config": self.config.model_dump(),
        }

    def reset_metrics(self):
        """Reset metrics counters."""
        self._total_checks = 0
        self._blocked_count = 0
        self._violation_counts = {}


# Global pipeline
_default_pipeline: Optional[GuardrailsPipeline] = None


def get_guardrails_pipeline(config: Optional[GuardrailConfig] = None) -> GuardrailsPipeline:
    """Get or create the default guardrails pipeline.

    Args:
        config: Pipeline configuration

    Returns:
        GuardrailsPipeline instance
    """
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = GuardrailsPipeline(config)
    return _default_pipeline


def reset_guardrails_pipeline() -> None:
    """Reset the global guardrails pipeline for test isolation."""
    global _default_pipeline
    _default_pipeline = None


async def check_input(
    text: str,
    user_id: str = "default",
    **kwargs,
) -> GuardrailResult:
    """Convenience function to check input.

    Args:
        text: Input text
        user_id: User identifier
        **kwargs: Additional arguments

    Returns:
        GuardrailResult
    """
    pipeline = get_guardrails_pipeline()
    return await pipeline.check_input(text, user_id, **kwargs)


async def check_output(
    text: str,
    schema_name: Optional[str] = None,
    **kwargs,
) -> GuardrailResult:
    """Convenience function to check output.

    Args:
        text: Output text
        schema_name: Schema name
        **kwargs: Additional arguments

    Returns:
        GuardrailResult
    """
    pipeline = get_guardrails_pipeline()
    return await pipeline.check_output(text, schema_name, **kwargs)
