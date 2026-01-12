"""PII (Personally Identifiable Information) detection and redaction."""

import re
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import structlog
from pydantic import BaseModel, Field

from guardrails.models import (
    PIIType,
    PIIMatch,
    PIIDetectionResult,
    GuardrailAction,
)

logger = structlog.get_logger(__name__)


class PIIPattern(BaseModel):
    """Pattern for detecting PII."""

    pii_type: PIIType
    pattern: str
    flags: int = Field(default=re.IGNORECASE)
    confidence: float = Field(default=0.9, ge=0, le=1)
    validator: Optional[str] = Field(default=None, description="Validation function name")


# Built-in PII patterns
DEFAULT_PII_PATTERNS: List[PIIPattern] = [
    # Email
    PIIPattern(
        pii_type=PIIType.EMAIL,
        pattern=r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        confidence=0.95,
    ),
    # Phone numbers (various formats)
    PIIPattern(
        pii_type=PIIType.PHONE,
        pattern=r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b",
        confidence=0.85,
    ),
    # Vietnamese phone numbers
    PIIPattern(
        pii_type=PIIType.PHONE,
        pattern=r"\b(?:\+84|84|0)(?:\d{9}|\d{10})\b",
        confidence=0.9,
    ),
    # Social Security Number (US)
    PIIPattern(
        pii_type=PIIType.SSN,
        pattern=r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b",
        confidence=0.8,
        validator="validate_ssn",
    ),
    # Credit Card Numbers
    PIIPattern(
        pii_type=PIIType.CREDIT_CARD,
        pattern=r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b",
        confidence=0.9,
        validator="validate_credit_card",
    ),
    # Credit Card with spaces/dashes
    PIIPattern(
        pii_type=PIIType.CREDIT_CARD,
        pattern=r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
        confidence=0.7,
        validator="validate_credit_card",
    ),
    # IP Address (IPv4)
    PIIPattern(
        pii_type=PIIType.IP_ADDRESS,
        pattern=r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b",
        confidence=0.95,
    ),
    # IP Address (IPv6)
    PIIPattern(
        pii_type=PIIType.IP_ADDRESS,
        pattern=r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b",
        confidence=0.95,
    ),
    # Date of Birth patterns
    PIIPattern(
        pii_type=PIIType.DATE_OF_BIRTH,
        pattern=r"\b(?:0?[1-9]|1[0-2])[/\-.](?:0?[1-9]|[12][0-9]|3[01])[/\-.](?:19|20)\d{2}\b",
        confidence=0.7,
    ),
    PIIPattern(
        pii_type=PIIType.DATE_OF_BIRTH,
        pattern=r"\b(?:19|20)\d{2}[/\-.](?:0?[1-9]|1[0-2])[/\-.](?:0?[1-9]|[12][0-9]|3[01])\b",
        confidence=0.7,
    ),
    # Passport Number (generic)
    PIIPattern(
        pii_type=PIIType.PASSPORT,
        pattern=r"\b[A-Z]{1,2}\d{6,9}\b",
        confidence=0.6,
    ),
    # Driver License (US generic)
    PIIPattern(
        pii_type=PIIType.DRIVER_LICENSE,
        pattern=r"\b[A-Z]{1,2}\d{5,8}\b",
        confidence=0.5,
    ),
    # Vietnamese National ID
    PIIPattern(
        pii_type=PIIType.NATIONAL_ID,
        pattern=r"\b\d{9}(?:\d{3})?\b",
        confidence=0.6,
    ),
    # Bank Account (generic)
    PIIPattern(
        pii_type=PIIType.BANK_ACCOUNT,
        pattern=r"\b\d{8,17}\b",
        confidence=0.4,  # Low confidence, needs context
    ),
    # API Keys (generic patterns)
    PIIPattern(
        pii_type=PIIType.API_KEY,
        pattern=r"\b(?:sk|pk|api|key|token|secret)[-_]?[a-zA-Z0-9]{20,}\b",
        confidence=0.85,
        flags=re.IGNORECASE,
    ),
    # AWS Access Key
    PIIPattern(
        pii_type=PIIType.API_KEY,
        pattern=r"\bAKIA[0-9A-Z]{16}\b",
        confidence=0.95,
    ),
    # Password patterns (in config files)
    PIIPattern(
        pii_type=PIIType.PASSWORD,
        pattern=r"(?:password|passwd|pwd)\s*[=:]\s*['\"]?([^'\"\s]+)['\"]?",
        confidence=0.8,
        flags=re.IGNORECASE,
    ),
]


class PIIDetector:
    """Detect and redact PII from text."""

    def __init__(
        self,
        patterns: Optional[List[PIIPattern]] = None,
        pii_types: Optional[List[PIIType]] = None,
        confidence_threshold: float = 0.5,
        redaction_char: str = "*",
        use_presidio: bool = False,
    ):
        """Initialize PII detector.

        Args:
            patterns: Custom PII patterns
            pii_types: Types of PII to detect (None = all)
            confidence_threshold: Minimum confidence to report
            redaction_char: Character for redaction
            use_presidio: Use Presidio library if available
        """
        self.patterns = patterns or DEFAULT_PII_PATTERNS
        self.pii_types = set(pii_types) if pii_types else None
        self.confidence_threshold = confidence_threshold
        self.redaction_char = redaction_char
        self.use_presidio = use_presidio

        # Compile patterns
        self._compiled_patterns: List[Tuple[PIIPattern, re.Pattern]] = []
        for p in self.patterns:
            if self.pii_types is None or p.pii_type in self.pii_types:
                try:
                    compiled = re.compile(p.pattern, p.flags)
                    self._compiled_patterns.append((p, compiled))
                except re.error as e:
                    logger.warning(f"Invalid PII pattern: {p.pattern}", error=str(e))

        # Presidio analyzer (optional)
        self._presidio_analyzer = None
        if use_presidio:
            self._init_presidio()

        # Validators
        self._validators: Dict[str, Callable] = {
            "validate_ssn": self._validate_ssn,
            "validate_credit_card": self._validate_credit_card,
        }

    def _init_presidio(self):
        """Initialize Presidio analyzer if available."""
        try:
            from presidio_analyzer import AnalyzerEngine
            self._presidio_analyzer = AnalyzerEngine()
            logger.info("Presidio analyzer initialized")
        except ImportError:
            logger.warning("Presidio not available, using regex patterns only")

    def _validate_ssn(self, value: str) -> bool:
        """Validate SSN format."""
        # Remove separators
        ssn = re.sub(r"[-\s]", "", value)
        if len(ssn) != 9:
            return False
        # Check for invalid SSNs
        if ssn.startswith("000") or ssn.startswith("666"):
            return False
        if ssn[3:5] == "00" or ssn[5:] == "0000":
            return False
        return True

    def _validate_credit_card(self, value: str) -> bool:
        """Validate credit card using Luhn algorithm."""
        # Remove separators
        number = re.sub(r"[-\s]", "", value)
        if not number.isdigit():
            return False
        if len(number) < 13 or len(number) > 19:
            return False

        # Luhn algorithm
        total = 0
        reverse = number[::-1]
        for i, digit in enumerate(reverse):
            n = int(digit)
            if i % 2 == 1:
                n *= 2
                if n > 9:
                    n -= 9
            total += n
        return total % 10 == 0

    def _mask_value(self, value: str, pii_type: PIIType) -> str:
        """Mask a PII value."""
        if pii_type == PIIType.EMAIL:
            # Show first char and domain
            parts = value.split("@")
            if len(parts) == 2:
                local = parts[0][0] + self.redaction_char * (len(parts[0]) - 1)
                return f"{local}@{parts[1]}"
        elif pii_type == PIIType.CREDIT_CARD:
            # Show last 4 digits
            clean = re.sub(r"[-\s]", "", value)
            return self.redaction_char * (len(clean) - 4) + clean[-4:]
        elif pii_type == PIIType.PHONE:
            # Show last 4 digits
            digits = re.sub(r"\D", "", value)
            return self.redaction_char * (len(digits) - 4) + digits[-4:]
        elif pii_type == PIIType.SSN:
            # Show last 4 digits
            clean = re.sub(r"[-\s]", "", value)
            return self.redaction_char * 5 + clean[-4:]

        # Default: mask entire value
        return self.redaction_char * len(value)

    def _get_context(self, text: str, start: int, end: int, window: int = 20) -> str:
        """Get surrounding context for a match."""
        ctx_start = max(0, start - window)
        ctx_end = min(len(text), end + window)
        return text[ctx_start:ctx_end]

    def detect(self, text: str) -> PIIDetectionResult:
        """Detect PII in text.

        Args:
            text: Text to analyze

        Returns:
            PIIDetectionResult
        """
        start_time = time.time()
        matches: List[PIIMatch] = []
        seen_positions: Set[Tuple[int, int]] = set()

        # Use regex patterns
        for pattern, compiled in self._compiled_patterns:
            for match in compiled.finditer(text):
                pos = (match.start(), match.end())
                if pos in seen_positions:
                    continue

                value = match.group()

                # Apply validator if specified
                confidence = pattern.confidence
                if pattern.validator and pattern.validator in self._validators:
                    validator = self._validators[pattern.validator]
                    if not validator(value):
                        confidence *= 0.5  # Reduce confidence if validation fails

                if confidence < self.confidence_threshold:
                    continue

                seen_positions.add(pos)
                matches.append(
                    PIIMatch(
                        pii_type=pattern.pii_type,
                        value=value,
                        masked_value=self._mask_value(value, pattern.pii_type),
                        start=match.start(),
                        end=match.end(),
                        confidence=confidence,
                        context=self._get_context(text, match.start(), match.end()),
                    )
                )

        # Use Presidio if available
        if self._presidio_analyzer:
            try:
                results = self._presidio_analyzer.analyze(text=text, language="en")
                for result in results:
                    pos = (result.start, result.end)
                    if pos in seen_positions:
                        continue
                    if result.score < self.confidence_threshold:
                        continue

                    # Map Presidio entity to PIIType
                    pii_type = self._map_presidio_entity(result.entity_type)
                    if self.pii_types and pii_type not in self.pii_types:
                        continue

                    value = text[result.start:result.end]
                    seen_positions.add(pos)
                    matches.append(
                        PIIMatch(
                            pii_type=pii_type,
                            value=value,
                            masked_value=self._mask_value(value, pii_type),
                            start=result.start,
                            end=result.end,
                            confidence=result.score,
                            context=self._get_context(text, result.start, result.end),
                        )
                    )
            except Exception as e:
                logger.warning("Presidio analysis failed", error=str(e))

        # Sort matches by position
        matches.sort(key=lambda m: m.start)

        # Create redacted text
        redacted_text = self._create_redacted_text(text, matches)

        detection_time = (time.time() - start_time) * 1000

        return PIIDetectionResult(
            has_pii=len(matches) > 0,
            matches=matches,
            redacted_text=redacted_text,
            pii_types_found=list(set(m.pii_type for m in matches)),
            total_matches=len(matches),
            detection_time_ms=detection_time,
        )

    def _map_presidio_entity(self, entity_type: str) -> PIIType:
        """Map Presidio entity type to PIIType."""
        mapping = {
            "EMAIL_ADDRESS": PIIType.EMAIL,
            "PHONE_NUMBER": PIIType.PHONE,
            "US_SSN": PIIType.SSN,
            "CREDIT_CARD": PIIType.CREDIT_CARD,
            "IP_ADDRESS": PIIType.IP_ADDRESS,
            "PERSON": PIIType.NAME,
            "DATE_TIME": PIIType.DATE_OF_BIRTH,
            "LOCATION": PIIType.ADDRESS,
            "US_PASSPORT": PIIType.PASSPORT,
            "US_DRIVER_LICENSE": PIIType.DRIVER_LICENSE,
            "MEDICAL_LICENSE": PIIType.MEDICAL_RECORD,
            "US_BANK_NUMBER": PIIType.BANK_ACCOUNT,
        }
        return mapping.get(entity_type, PIIType.CUSTOM)

    def _create_redacted_text(self, text: str, matches: List[PIIMatch]) -> str:
        """Create redacted version of text."""
        if not matches:
            return text

        result = []
        last_end = 0

        for match in matches:
            result.append(text[last_end:match.start])
            result.append(f"[{match.pii_type.value.upper()}]")
            last_end = match.end

        result.append(text[last_end:])
        return "".join(result)

    def redact(self, text: str, replacement: Optional[str] = None) -> str:
        """Redact PII from text.

        Args:
            text: Text to redact
            replacement: Custom replacement (None = use masked value)

        Returns:
            Redacted text
        """
        result = self.detect(text)
        if replacement is not None:
            # Use custom replacement
            redacted = text
            for match in reversed(result.matches):
                redacted = redacted[:match.start] + replacement + redacted[match.end:]
            return redacted
        return result.redacted_text or text

    def add_pattern(self, pattern: PIIPattern):
        """Add a custom PII pattern.

        Args:
            pattern: Pattern to add
        """
        try:
            compiled = re.compile(pattern.pattern, pattern.flags)
            self.patterns.append(pattern)
            self._compiled_patterns.append((pattern, compiled))
        except re.error as e:
            logger.error(f"Invalid pattern: {pattern.pattern}", error=str(e))
            raise


# Global detector
_default_detector: Optional[PIIDetector] = None


def get_pii_detector(**kwargs) -> PIIDetector:
    """Get or create the default PII detector.

    Args:
        **kwargs: Arguments for PIIDetector

    Returns:
        PIIDetector instance
    """
    global _default_detector
    if _default_detector is None:
        _default_detector = PIIDetector(**kwargs)
    return _default_detector


def detect_pii(text: str, **kwargs) -> PIIDetectionResult:
    """Convenience function to detect PII.

    Args:
        text: Text to analyze
        **kwargs: Arguments for PIIDetector

    Returns:
        PIIDetectionResult
    """
    detector = get_pii_detector(**kwargs)
    return detector.detect(text)


def redact_pii(text: str, **kwargs) -> str:
    """Convenience function to redact PII.

    Args:
        text: Text to redact
        **kwargs: Arguments for PIIDetector

    Returns:
        Redacted text
    """
    detector = get_pii_detector(**kwargs)
    return detector.redact(text)


def reset_pii_detector() -> None:
    """Reset the global PII detector for test isolation."""
    global _default_detector
    _default_detector = None
