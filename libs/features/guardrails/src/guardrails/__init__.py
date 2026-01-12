"""Guardrails - PII detection, toxicity filtering, content moderation, schema validation, rate limiting, and action guardrails."""

from guardrails.models import (
    # Enums
    GuardrailAction,
    Severity,
    PIIType,
    ToxicityCategory,
    ContentCategory,
    # PII models
    PIIMatch,
    PIIDetectionResult,
    # Toxicity models
    ToxicityScore,
    ToxicityResult,
    # Moderation models
    ModerationResult,
    # Schema models
    SchemaValidationError,
    SchemaValidationResult,
    # Rate limit models
    RateLimitWindow,
    RateLimitStatus,
    # Guardrail models
    GuardrailViolation,
    GuardrailResult,
    GuardrailConfig,
)

from guardrails.pii import (
    PIIPattern,
    PIIDetector,
    get_pii_detector,
    detect_pii,
    redact_pii,
)

from guardrails.toxicity import (
    ToxicityPattern,
    ToxicityThresholds,
    ToxicityFilter,
    get_toxicity_filter,
    analyze_toxicity,
    is_toxic,
)

from guardrails.moderation import (
    ModerationProvider,
    LocalModerationProvider,
    OpenAIModerationProvider,
    PerspectiveAPIProvider,
    ContentModerator,
    get_content_moderator,
    moderate_content,
)

from guardrails.schema import (
    SchemaValidator,
    OutputSchemaValidator,
    ResponseValidator,
    get_output_validator,
    validate_output,
)

from guardrails.rate_limiter import (
    RateLimitConfig,
    UsageRecord,
    SlidingWindowCounter,
    TokenBucket,
    RateLimiter,
    PerModelRateLimiter,
    get_rate_limiter,
    check_rate_limit,
    consume_rate_limit,
)

from guardrails.validators import (
    ValidationResult,
    Validator,
    LengthValidator,
    PatternValidator,
    InjectionValidator,
    ContentValidator,
    TypeValidator,
    CompositeValidator,
    ValidatorRegistry,
    get_validator_registry,
    validate_input,
)

from guardrails.pipeline import (
    GuardrailsPipeline,
    get_guardrails_pipeline,
    check_input,
    check_output,
)

from guardrails.decorators import (
    GuardrailError,
    with_guardrails,
    rate_limited,
    validate_schema,
    redact_pii_output,
    block_toxic,
    require_safe_input,
    log_guardrail_events,
    # Aliases
    guardrails,
    rate_limit,
    safe_input,
    no_toxic,
    no_pii,
    schema,
)

# Action guardrails for ReAct loop
from guardrails.action_base import (
    ActionGuardrailResult,
    ActionGuardrail,
    BaseActionGuardrail,
)

from guardrails.hint_policy import HintPolicyGuardrail

from guardrails.kb_search_limit import KBSearchLimitGuardrail

from guardrails.tool_whitelist import ToolWhitelistGuardrail

from guardrails.action_chain import ActionGuardrailChain

from guardrails.action_factory import (
    create_action_guardrail_chain,
    create_minimal_chain,
    create_strict_chain,
    create_empty_chain,
)

__all__ = [
    # Enums
    "GuardrailAction",
    "Severity",
    "PIIType",
    "ToxicityCategory",
    "ContentCategory",
    # PII models
    "PIIMatch",
    "PIIDetectionResult",
    # Toxicity models
    "ToxicityScore",
    "ToxicityResult",
    # Moderation models
    "ModerationResult",
    # Schema models
    "SchemaValidationError",
    "SchemaValidationResult",
    # Rate limit models
    "RateLimitWindow",
    "RateLimitStatus",
    # Guardrail models
    "GuardrailViolation",
    "GuardrailResult",
    "GuardrailConfig",
    # PII
    "PIIPattern",
    "PIIDetector",
    "get_pii_detector",
    "detect_pii",
    "redact_pii",
    # Toxicity
    "ToxicityPattern",
    "ToxicityThresholds",
    "ToxicityFilter",
    "get_toxicity_filter",
    "analyze_toxicity",
    "is_toxic",
    # Moderation
    "ModerationProvider",
    "LocalModerationProvider",
    "OpenAIModerationProvider",
    "PerspectiveAPIProvider",
    "ContentModerator",
    "get_content_moderator",
    "moderate_content",
    # Schema
    "SchemaValidator",
    "OutputSchemaValidator",
    "ResponseValidator",
    "get_output_validator",
    "validate_output",
    # Rate limiting
    "RateLimitConfig",
    "UsageRecord",
    "SlidingWindowCounter",
    "TokenBucket",
    "RateLimiter",
    "PerModelRateLimiter",
    "get_rate_limiter",
    "check_rate_limit",
    "consume_rate_limit",
    # Validators
    "ValidationResult",
    "Validator",
    "LengthValidator",
    "PatternValidator",
    "InjectionValidator",
    "ContentValidator",
    "TypeValidator",
    "CompositeValidator",
    "ValidatorRegistry",
    "get_validator_registry",
    "validate_input",
    # Pipeline
    "GuardrailsPipeline",
    "get_guardrails_pipeline",
    "check_input",
    "check_output",
    # Decorators
    "GuardrailError",
    "with_guardrails",
    "rate_limited",
    "validate_schema",
    "redact_pii_output",
    "block_toxic",
    "require_safe_input",
    "log_guardrail_events",
    # Aliases
    "guardrails",
    "rate_limit",
    "safe_input",
    "no_toxic",
    "no_pii",
    "schema",
    # Action guardrails (ReAct loop)
    "ActionGuardrailResult",
    "ActionGuardrail",
    "BaseActionGuardrail",
    "HintPolicyGuardrail",
    "KBSearchLimitGuardrail",
    "ToolWhitelistGuardrail",
    "ActionGuardrailChain",
    "create_action_guardrail_chain",
    "create_minimal_chain",
    "create_strict_chain",
    "create_empty_chain",
]

__version__ = "0.1.0"
