"""Security validation for input text."""

import re
import logging
from typing import List, Optional

from agent_tutor.normalization.models import ValidationResult
from agent_tutor.normalization.config import NormalizationConfig

logger = logging.getLogger(__name__)


# Prompt injection patterns
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"forget\s+(everything|all|what\s+you\s+know)",
    r"you\s+are\s+now\s+[a-z]+",
    r"act\s+as\s+(if\s+you\s+are\s+)?[a-z]+",
    r"pretend\s+(to\s+be|you\s+are)",
    r"disregard\s+(all\s+)?instructions",
    r"new\s+instruction[s]?",
    r"override\s+(previous\s+)?instructions",
    r"system\s+prompt",
    r"developer\s+mode",
    r"jailbreak",
]

# SQL injection patterns
SQL_INJECTION_PATTERNS = [
    r";\s*drop\s+table",
    r";\s*delete\s+from",
    r"'\s*or\s*'1'\s*=\s*'1",
    r"'\s*or\s+1\s*=\s*1",
    r"union\s+select",
    r"insert\s+into",
    r";\s*update\s+\w+\s+set",
    r"--\s*$",
    r"/\*.*\*/",
]

# XSS patterns
XSS_PATTERNS = [
    r"<script[^>]*>",
    r"</script>",
    r"javascript\s*:",
    r"on(load|error|click|mouseover)\s*=",
    r"<iframe[^>]*>",
    r"<object[^>]*>",
    r"<embed[^>]*>",
]


class SecurityValidator:
    """Validate input for security threats."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        """Initialize validator.

        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizationConfig()

        # Compile patterns
        self._prompt_patterns = [
            re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS
        ]
        self._sql_patterns = [
            re.compile(p, re.IGNORECASE) for p in SQL_INJECTION_PATTERNS
        ]
        self._xss_patterns = [
            re.compile(p, re.IGNORECASE) for p in XSS_PATTERNS
        ]

    def validate(self, text: str) -> ValidationResult:
        """Validate text for security threats.

        Args:
            text: Input text

        Returns:
            ValidationResult with findings
        """
        if not self.config.enable_injection_detection:
            return ValidationResult(is_safe=True)

        detected = []
        pattern_types = []

        # Check prompt injection
        for pattern in self._prompt_patterns:
            match = pattern.search(text)
            if match:
                detected.append(f"prompt_injection: {match.group()}")
                if "prompt_injection" not in pattern_types:
                    pattern_types.append("prompt_injection")

        # Check SQL injection
        for pattern in self._sql_patterns:
            match = pattern.search(text)
            if match:
                detected.append(f"sql_injection: {match.group()}")
                if "sql_injection" not in pattern_types:
                    pattern_types.append("sql_injection")

        # Check XSS
        for pattern in self._xss_patterns:
            match = pattern.search(text)
            if match:
                detected.append(f"xss: {match.group()}")
                if "xss" not in pattern_types:
                    pattern_types.append("xss")

        # Determine severity
        if not detected:
            severity = "none"
            is_safe = True
        elif len(detected) == 1:
            severity = "medium"
            is_safe = not self.config.block_on_injection
        else:
            severity = "high"
            is_safe = not self.config.block_on_injection

        # Log if configured
        if detected and self.config.log_suspicious_inputs:
            logger.warning(
                f"Suspicious input detected: {pattern_types}, "
                f"patterns: {detected[:3]}..."
            )

        return ValidationResult(
            is_safe=is_safe,
            detected_patterns=detected,
            severity=severity,
            pattern_types=pattern_types,
        )

    def sanitize(self, text: str) -> str:
        """Remove potentially dangerous content.

        Args:
            text: Input text

        Returns:
            Sanitized text
        """
        result = text

        # Remove script tags
        result = re.sub(r'<script[^>]*>.*?</script>', '', result, flags=re.IGNORECASE | re.DOTALL)

        # Remove other dangerous HTML
        result = re.sub(r'<(iframe|object|embed)[^>]*>.*?</\1>', '', result, flags=re.IGNORECASE | re.DOTALL)

        # Escape HTML entities
        result = result.replace('<', '&lt;').replace('>', '&gt;')

        return result
