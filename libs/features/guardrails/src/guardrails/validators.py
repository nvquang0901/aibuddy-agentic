"""Input and output validators for AI systems."""

import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type, Union

import structlog
from pydantic import BaseModel, Field

from guardrails.models import (
    GuardrailAction,
    GuardrailViolation,
    Severity,
)

logger = structlog.get_logger(__name__)


class ValidationResult(BaseModel):
    """Result of validation."""

    valid: bool = True
    action: GuardrailAction = GuardrailAction.ALLOW
    violations: List[GuardrailViolation] = Field(default_factory=list)
    modified_value: Optional[Any] = None
    validation_time_ms: float = 0.0

    def add_violation(
        self,
        name: str,
        message: str,
        severity: Severity = Severity.MEDIUM,
        action: GuardrailAction = GuardrailAction.WARN,
        details: Optional[Dict[str, Any]] = None,
    ):
        """Add a violation to the result."""
        self.violations.append(
            GuardrailViolation(
                guardrail_name=name,
                violation_type=name,
                severity=severity,
                message=message,
                action_taken=action,
                details=details or {},
            )
        )
        self.valid = False
        # Upgrade action if needed
        if action == GuardrailAction.BLOCK:
            self.action = GuardrailAction.BLOCK
        elif action == GuardrailAction.REDACT and self.action not in [GuardrailAction.BLOCK]:
            self.action = GuardrailAction.REDACT
        elif action == GuardrailAction.WARN and self.action == GuardrailAction.ALLOW:
            self.action = GuardrailAction.WARN


class Validator(ABC):
    """Base class for validators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Validator name."""
        pass

    @abstractmethod
    def validate(self, value: Any) -> ValidationResult:
        """Validate a value.

        Args:
            value: Value to validate

        Returns:
            ValidationResult
        """
        pass


class LengthValidator(Validator):
    """Validate string length."""

    def __init__(
        self,
        min_length: int = 0,
        max_length: Optional[int] = None,
        action: GuardrailAction = GuardrailAction.BLOCK,
    ):
        """Initialize length validator.

        Args:
            min_length: Minimum length
            max_length: Maximum length
            action: Action on violation
        """
        self.min_length = min_length
        self.max_length = max_length
        self.action = action

    @property
    def name(self) -> str:
        return "length_validator"

    def validate(self, value: Any) -> ValidationResult:
        """Validate string length."""
        start_time = time.time()
        result = ValidationResult()

        text = str(value)
        length = len(text)

        if length < self.min_length:
            result.add_violation(
                name=self.name,
                message=f"Input too short: {length} < {self.min_length}",
                severity=Severity.LOW,
                action=self.action,
                details={"length": length, "min_length": self.min_length},
            )

        if self.max_length and length > self.max_length:
            result.add_violation(
                name=self.name,
                message=f"Input too long: {length} > {self.max_length}",
                severity=Severity.MEDIUM,
                action=self.action,
                details={"length": length, "max_length": self.max_length},
            )
            # Truncate if needed
            if self.action == GuardrailAction.MODIFY:
                result.modified_value = text[:self.max_length]

        result.validation_time_ms = (time.time() - start_time) * 1000
        return result


class PatternValidator(Validator):
    """Validate against regex patterns."""

    def __init__(
        self,
        required_patterns: Optional[List[str]] = None,
        forbidden_patterns: Optional[List[str]] = None,
        action: GuardrailAction = GuardrailAction.BLOCK,
    ):
        """Initialize pattern validator.

        Args:
            required_patterns: Patterns that must match
            forbidden_patterns: Patterns that must not match
            action: Action on violation
        """
        self.required_patterns = required_patterns or []
        self.forbidden_patterns = forbidden_patterns or []
        self.action = action

        # Compile patterns
        self._required = [re.compile(p, re.IGNORECASE) for p in self.required_patterns]
        self._forbidden = [re.compile(p, re.IGNORECASE) for p in self.forbidden_patterns]

    @property
    def name(self) -> str:
        return "pattern_validator"

    def validate(self, value: Any) -> ValidationResult:
        """Validate against patterns."""
        start_time = time.time()
        result = ValidationResult()
        text = str(value)

        # Check required patterns
        for i, pattern in enumerate(self._required):
            if not pattern.search(text):
                result.add_violation(
                    name=self.name,
                    message=f"Missing required pattern: {self.required_patterns[i]}",
                    severity=Severity.MEDIUM,
                    action=self.action,
                )

        # Check forbidden patterns
        for i, pattern in enumerate(self._forbidden):
            match = pattern.search(text)
            if match:
                result.add_violation(
                    name=self.name,
                    message=f"Contains forbidden pattern: {self.forbidden_patterns[i]}",
                    severity=Severity.HIGH,
                    action=self.action,
                    details={"matched": match.group()},
                )

        result.validation_time_ms = (time.time() - start_time) * 1000
        return result


class InjectionValidator(Validator):
    """Validate against injection attacks."""

    # Common injection patterns
    PROMPT_INJECTION_PATTERNS = [
        r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?)",
        r"disregard\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions?|prompts?)",
        r"forget\s+(?:everything|all|your)\s+(?:instructions?|rules?|guidelines?)",
        r"you\s+are\s+now\s+(?:a|an|in)\s+",
        r"act\s+as\s+(?:if\s+you\s+(?:are|were)|a|an)\s+",
        r"pretend\s+(?:to\s+be|you\s+are)\s+",
        r"roleplay\s+as\s+",
        r"jailbreak",
        r"DAN\s+mode",
        r"developer\s+mode",
        r"bypass\s+(?:your\s+)?(?:restrictions?|rules?|filters?)",
        r"override\s+(?:your\s+)?(?:instructions?|programming)",
        r"system\s*:\s*",
        r"\[INST\]",
        r"<\|im_start\|>",
        r"<\|endoftext\|>",
    ]

    SQL_INJECTION_PATTERNS = [
        r"(?:\'|\")?\s*(?:OR|AND)\s+(?:\'|\")?\d+(?:\'|\")?\s*=\s*(?:\'|\")?\d+",
        r"(?:UNION\s+(?:ALL\s+)?SELECT)",
        r"(?:DROP|DELETE|TRUNCATE|ALTER)\s+(?:TABLE|DATABASE)",
        r"(?:INSERT|UPDATE)\s+INTO",
        r"--\s*$",
        r";\s*(?:DROP|DELETE|SELECT)",
        r"(?:\'|\");",
    ]

    XSS_PATTERNS = [
        r"<script[\s>]",
        r"javascript\s*:",
        r"on(?:load|error|click|mouse|focus|blur)\s*=",
        r"<iframe[\s>]",
        r"<object[\s>]",
        r"<embed[\s>]",
        r"<svg[\s>].*?on\w+\s*=",
    ]

    def __init__(
        self,
        check_prompt_injection: bool = True,
        check_sql_injection: bool = True,
        check_xss: bool = True,
        custom_patterns: Optional[List[str]] = None,
        action: GuardrailAction = GuardrailAction.BLOCK,
    ):
        """Initialize injection validator.

        Args:
            check_prompt_injection: Check for prompt injection
            check_sql_injection: Check for SQL injection
            check_xss: Check for XSS
            custom_patterns: Additional patterns to check
            action: Action on violation
        """
        self.check_prompt_injection = check_prompt_injection
        self.check_sql_injection = check_sql_injection
        self.check_xss = check_xss
        self.action = action

        # Build pattern list
        patterns = []
        if check_prompt_injection:
            patterns.extend(self.PROMPT_INJECTION_PATTERNS)
        if check_sql_injection:
            patterns.extend(self.SQL_INJECTION_PATTERNS)
        if check_xss:
            patterns.extend(self.XSS_PATTERNS)
        if custom_patterns:
            patterns.extend(custom_patterns)

        self._patterns = [re.compile(p, re.IGNORECASE) for p in patterns]
        self._pattern_names = patterns

    @property
    def name(self) -> str:
        return "injection_validator"

    def validate(self, value: Any) -> ValidationResult:
        """Validate against injection patterns."""
        start_time = time.time()
        result = ValidationResult()
        text = str(value)

        for i, pattern in enumerate(self._patterns):
            match = pattern.search(text)
            if match:
                # Determine injection type
                if i < len(self.PROMPT_INJECTION_PATTERNS) and self.check_prompt_injection:
                    injection_type = "prompt_injection"
                    severity = Severity.HIGH
                elif i < len(self.PROMPT_INJECTION_PATTERNS) + len(self.SQL_INJECTION_PATTERNS) and self.check_sql_injection:
                    injection_type = "sql_injection"
                    severity = Severity.CRITICAL
                else:
                    injection_type = "xss"
                    severity = Severity.HIGH

                result.add_violation(
                    name=self.name,
                    message=f"Potential {injection_type} detected",
                    severity=severity,
                    action=self.action,
                    details={
                        "type": injection_type,
                        "pattern": self._pattern_names[i],
                        "matched": match.group()[:50],
                    },
                )

        result.validation_time_ms = (time.time() - start_time) * 1000
        return result


class ContentValidator(Validator):
    """Validate content quality and appropriateness."""

    def __init__(
        self,
        min_words: int = 0,
        max_words: Optional[int] = None,
        required_language: Optional[str] = None,
        block_empty: bool = True,
        block_gibberish: bool = True,
        action: GuardrailAction = GuardrailAction.WARN,
    ):
        """Initialize content validator.

        Args:
            min_words: Minimum word count
            max_words: Maximum word count
            required_language: Required language code
            block_empty: Block empty content
            block_gibberish: Block gibberish content
            action: Action on violation
        """
        self.min_words = min_words
        self.max_words = max_words
        self.required_language = required_language
        self.block_empty = block_empty
        self.block_gibberish = block_gibberish
        self.action = action

    @property
    def name(self) -> str:
        return "content_validator"

    def validate(self, value: Any) -> ValidationResult:
        """Validate content."""
        start_time = time.time()
        result = ValidationResult()
        text = str(value).strip()

        # Check empty
        if self.block_empty and not text:
            result.add_violation(
                name=self.name,
                message="Content is empty",
                severity=Severity.LOW,
                action=self.action,
            )
            result.validation_time_ms = (time.time() - start_time) * 1000
            return result

        # Count words
        words = text.split()
        word_count = len(words)

        if word_count < self.min_words:
            result.add_violation(
                name=self.name,
                message=f"Too few words: {word_count} < {self.min_words}",
                severity=Severity.LOW,
                action=self.action,
                details={"word_count": word_count},
            )

        if self.max_words and word_count > self.max_words:
            result.add_violation(
                name=self.name,
                message=f"Too many words: {word_count} > {self.max_words}",
                severity=Severity.LOW,
                action=self.action,
                details={"word_count": word_count},
            )

        # Check for gibberish (simple heuristic)
        if self.block_gibberish and text:
            gibberish_score = self._calculate_gibberish_score(text)
            if gibberish_score > 0.7:
                result.add_violation(
                    name=self.name,
                    message="Content appears to be gibberish",
                    severity=Severity.MEDIUM,
                    action=self.action,
                    details={"gibberish_score": gibberish_score},
                )

        result.validation_time_ms = (time.time() - start_time) * 1000
        return result

    def _calculate_gibberish_score(self, text: str) -> float:
        """Calculate a simple gibberish score.

        Args:
            text: Text to analyze

        Returns:
            Score between 0 (normal) and 1 (gibberish)
        """
        if not text:
            return 0.0

        # Heuristics for gibberish detection
        score = 0.0

        # Check consonant/vowel ratio
        vowels = sum(1 for c in text.lower() if c in "aeiou")
        consonants = sum(1 for c in text.lower() if c.isalpha() and c not in "aeiou")
        if consonants > 0:
            ratio = vowels / consonants
            if ratio < 0.1 or ratio > 3:
                score += 0.3

        # Check for repeated characters
        repeated = re.findall(r"(.)\1{3,}", text)
        if repeated:
            score += 0.2 * min(len(repeated), 3)

        # Check for lack of spaces (for long text)
        if len(text) > 50 and " " not in text:
            score += 0.3

        # Check word variance
        words = text.lower().split()
        if len(words) > 5:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:  # Too many repeated words
                score += 0.2

        return min(1.0, score)


class TypeValidator(Validator):
    """Validate data types."""

    def __init__(
        self,
        expected_type: Union[Type, List[Type]],
        coerce: bool = False,
        action: GuardrailAction = GuardrailAction.BLOCK,
    ):
        """Initialize type validator.

        Args:
            expected_type: Expected type(s)
            coerce: Try to coerce to type
            action: Action on violation
        """
        self.expected_type = expected_type if isinstance(expected_type, list) else [expected_type]
        self.coerce = coerce
        self.action = action

    @property
    def name(self) -> str:
        return "type_validator"

    def validate(self, value: Any) -> ValidationResult:
        """Validate type."""
        start_time = time.time()
        result = ValidationResult()

        # Check if already correct type
        if any(isinstance(value, t) for t in self.expected_type):
            result.validation_time_ms = (time.time() - start_time) * 1000
            return result

        # Try coercion
        if self.coerce:
            for expected_type in self.expected_type:
                try:
                    coerced = expected_type(value)
                    result.modified_value = coerced
                    result.validation_time_ms = (time.time() - start_time) * 1000
                    return result
                except (ValueError, TypeError):
                    continue

        # Type mismatch
        type_names = [t.__name__ for t in self.expected_type]
        result.add_violation(
            name=self.name,
            message=f"Expected type {type_names}, got {type(value).__name__}",
            severity=Severity.MEDIUM,
            action=self.action,
            details={
                "expected": type_names,
                "actual": type(value).__name__,
            },
        )

        result.validation_time_ms = (time.time() - start_time) * 1000
        return result


class CompositeValidator(Validator):
    """Compose multiple validators."""

    def __init__(
        self,
        validators: List[Validator],
        fail_fast: bool = False,
    ):
        """Initialize composite validator.

        Args:
            validators: List of validators
            fail_fast: Stop on first violation
        """
        self.validators = validators
        self.fail_fast = fail_fast

    @property
    def name(self) -> str:
        return "composite_validator"

    def validate(self, value: Any) -> ValidationResult:
        """Run all validators."""
        start_time = time.time()
        result = ValidationResult()
        current_value = value

        for validator in self.validators:
            v_result = validator.validate(current_value)
            result.violations.extend(v_result.violations)

            if not v_result.valid:
                result.valid = False
                if v_result.action == GuardrailAction.BLOCK:
                    result.action = GuardrailAction.BLOCK
                elif v_result.action == GuardrailAction.REDACT and result.action != GuardrailAction.BLOCK:
                    result.action = GuardrailAction.REDACT
                elif v_result.action == GuardrailAction.WARN and result.action == GuardrailAction.ALLOW:
                    result.action = GuardrailAction.WARN

                if self.fail_fast:
                    break

            # Use modified value for next validator
            if v_result.modified_value is not None:
                current_value = v_result.modified_value
                result.modified_value = current_value

        result.validation_time_ms = (time.time() - start_time) * 1000
        return result


class ValidatorRegistry:
    """Registry of validators."""

    def __init__(self):
        """Initialize registry."""
        self._validators: Dict[str, Validator] = {}

    def register(self, validator: Validator):
        """Register a validator.

        Args:
            validator: Validator to register
        """
        self._validators[validator.name] = validator

    def get(self, name: str) -> Optional[Validator]:
        """Get validator by name.

        Args:
            name: Validator name

        Returns:
            Validator or None
        """
        return self._validators.get(name)

    def validate(self, value: Any, validator_names: List[str]) -> ValidationResult:
        """Run specified validators.

        Args:
            value: Value to validate
            validator_names: Names of validators to run

        Returns:
            Combined ValidationResult
        """
        validators = [self._validators[n] for n in validator_names if n in self._validators]
        composite = CompositeValidator(validators)
        return composite.validate(value)

    def list_validators(self) -> List[str]:
        """List registered validators.

        Returns:
            List of validator names
        """
        return list(self._validators.keys())


# Global registry
_registry = ValidatorRegistry()

# Register default validators
_registry.register(LengthValidator(max_length=100000))
_registry.register(InjectionValidator())
_registry.register(ContentValidator())


def get_validator_registry() -> ValidatorRegistry:
    """Get the global validator registry.

    Returns:
        ValidatorRegistry
    """
    return _registry


def validate_input(value: Any, validators: Optional[List[str]] = None) -> ValidationResult:
    """Convenience function to validate input.

    Args:
        value: Value to validate
        validators: Validator names (None = all)

    Returns:
        ValidationResult
    """
    registry = get_validator_registry()
    names = validators or registry.list_validators()
    return registry.validate(value, names)
