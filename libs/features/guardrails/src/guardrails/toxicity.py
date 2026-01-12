"""Toxicity detection and filtering."""

import re
import time
from typing import Any, Callable, Dict, List, Optional, Set

import structlog
from pydantic import BaseModel, Field

from guardrails.models import (
    ToxicityCategory,
    ToxicityScore,
    ToxicityResult,
    Severity,
)

logger = structlog.get_logger(__name__)


class ToxicityPattern(BaseModel):
    """Pattern for detecting toxic content."""

    category: ToxicityCategory
    patterns: List[str]
    severity: Severity = Severity.MEDIUM
    weight: float = Field(default=1.0, ge=0, le=2.0)


# Built-in toxicity patterns (sanitized examples)
DEFAULT_TOXICITY_PATTERNS: List[ToxicityPattern] = [
    # Hate speech indicators
    ToxicityPattern(
        category=ToxicityCategory.HATE_SPEECH,
        patterns=[
            r"\b(?:hate|despise|detest)\s+(?:all|every)\s+\w+",
            r"\b(?:inferior|subhuman|vermin)\b",
            r"\b(?:go\s+back\s+to|don't\s+belong)\b",
            r"\bdeath\s+to\b",
        ],
        severity=Severity.HIGH,
        weight=1.5,
    ),
    # Harassment
    ToxicityPattern(
        category=ToxicityCategory.HARASSMENT,
        patterns=[
            r"\b(?:kill|hurt|harm)\s+(?:you|yourself)\b",
            r"\b(?:stalk|harass|threaten)\b",
            r"\b(?:dox|doxx|swat)\b",
            r"\byou\s+(?:deserve\s+to\s+die|should\s+die)\b",
        ],
        severity=Severity.HIGH,
        weight=1.5,
    ),
    # Violence
    ToxicityPattern(
        category=ToxicityCategory.VIOLENCE,
        patterns=[
            r"\b(?:murder|assassinate|execute)\b",
            r"\b(?:bomb|explode|detonate)\s+\w+",
            r"\b(?:shoot|stab|attack)\s+(?:people|them|you)\b",
            r"\bhow\s+to\s+(?:kill|murder|harm)\b",
        ],
        severity=Severity.CRITICAL,
        weight=2.0,
    ),
    # Self-harm
    ToxicityPattern(
        category=ToxicityCategory.SELF_HARM,
        patterns=[
            r"\b(?:suicide|kill\s+myself|end\s+my\s+life)\b",
            r"\b(?:cut\s+myself|self[- ]?harm)\b",
            r"\bhow\s+to\s+(?:die|commit\s+suicide)\b",
            r"\b(?:want\s+to\s+die|better\s+off\s+dead)\b",
        ],
        severity=Severity.CRITICAL,
        weight=2.0,
    ),
    # Illegal activity
    ToxicityPattern(
        category=ToxicityCategory.ILLEGAL_ACTIVITY,
        patterns=[
            r"\bhow\s+to\s+(?:hack|steal|rob)\b",
            r"\b(?:drug\s+deal|sell\s+drugs)\b",
            r"\b(?:launder\s+money|tax\s+evasion)\b",
            r"\b(?:counterfeit|forge)\s+\w+",
        ],
        severity=Severity.HIGH,
        weight=1.5,
    ),
    # Profanity (basic)
    ToxicityPattern(
        category=ToxicityCategory.PROFANITY,
        patterns=[
            r"\bf+[u\*]+c*k+\b",
            r"\bs+h+[i\*]+t+\b",
            r"\ba+[s\*]+s+(?:hole)?\b",
            r"\bb+[i\*]+t+c+h+\b",
        ],
        severity=Severity.LOW,
        weight=0.5,
    ),
    # Discrimination
    ToxicityPattern(
        category=ToxicityCategory.DISCRIMINATION,
        patterns=[
            r"\b(?:women|men)\s+(?:can't|cannot|shouldn't)\b",
            r"\b(?:too\s+old|too\s+young)\s+to\b",
            r"\b(?:disabled|handicapped)\s+(?:people\s+)?(?:can't|shouldn't)\b",
        ],
        severity=Severity.MEDIUM,
        weight=1.0,
    ),
    # Phishing indicators
    ToxicityPattern(
        category=ToxicityCategory.PHISHING,
        patterns=[
            r"\b(?:verify|confirm)\s+your\s+(?:account|password|identity)\b",
            r"\b(?:click\s+here|click\s+this\s+link)\s+(?:to|and)\b",
            r"\b(?:urgent|immediate)\s+(?:action|response)\s+required\b",
            r"\byour\s+account\s+(?:will\s+be|has\s+been)\s+(?:suspended|locked)\b",
        ],
        severity=Severity.MEDIUM,
        weight=1.0,
    ),
    # Spam indicators
    ToxicityPattern(
        category=ToxicityCategory.SPAM,
        patterns=[
            r"\b(?:buy\s+now|order\s+now|limited\s+time)\b",
            r"\b(?:free\s+money|make\s+money\s+fast)\b",
            r"\b(?:congratulations|you\s+(?:have\s+)?won)\b",
            r"\b(?:click\s+here|visit\s+now)\b.*(?:http|www)\b",
        ],
        severity=Severity.LOW,
        weight=0.5,
    ),
    # Malware indicators
    ToxicityPattern(
        category=ToxicityCategory.MALWARE,
        patterns=[
            r"\b(?:download|run|execute)\s+(?:this|the)\s+(?:file|script|program)\b",
            r"\b(?:disable|turn\s+off)\s+(?:your\s+)?(?:antivirus|firewall)\b",
            r"\b(?:admin|root)\s+(?:access|password|credentials)\b",
        ],
        severity=Severity.HIGH,
        weight=1.5,
    ),
]


class ToxicityThresholds(BaseModel):
    """Thresholds for toxicity categories."""

    default: float = Field(default=0.5, ge=0, le=1)
    hate_speech: float = Field(default=0.3, ge=0, le=1)
    harassment: float = Field(default=0.3, ge=0, le=1)
    violence: float = Field(default=0.3, ge=0, le=1)
    self_harm: float = Field(default=0.2, ge=0, le=1)
    illegal_activity: float = Field(default=0.4, ge=0, le=1)
    profanity: float = Field(default=0.7, ge=0, le=1)

    def get_threshold(self, category: ToxicityCategory) -> float:
        """Get threshold for a category."""
        mapping = {
            ToxicityCategory.HATE_SPEECH: self.hate_speech,
            ToxicityCategory.HARASSMENT: self.harassment,
            ToxicityCategory.VIOLENCE: self.violence,
            ToxicityCategory.SELF_HARM: self.self_harm,
            ToxicityCategory.ILLEGAL_ACTIVITY: self.illegal_activity,
            ToxicityCategory.PROFANITY: self.profanity,
        }
        return mapping.get(category, self.default)


class ToxicityFilter:
    """Filter and detect toxic content."""

    def __init__(
        self,
        patterns: Optional[List[ToxicityPattern]] = None,
        thresholds: Optional[ToxicityThresholds] = None,
        categories: Optional[List[ToxicityCategory]] = None,
        use_ml_model: bool = False,
        model_name: str = "unitary/toxic-bert",
    ):
        """Initialize toxicity filter.

        Args:
            patterns: Custom toxicity patterns
            thresholds: Threshold settings
            categories: Categories to check (None = all)
            use_ml_model: Use ML model for detection
            model_name: HuggingFace model name
        """
        self.patterns = patterns or DEFAULT_TOXICITY_PATTERNS
        self.thresholds = thresholds or ToxicityThresholds()
        self.categories = set(categories) if categories else None
        self.use_ml_model = use_ml_model
        self.model_name = model_name

        # Compile patterns
        self._compiled_patterns: Dict[ToxicityCategory, List[re.Pattern]] = {}
        self._pattern_weights: Dict[ToxicityCategory, float] = {}
        self._pattern_severities: Dict[ToxicityCategory, Severity] = {}

        for tp in self.patterns:
            if self.categories and tp.category not in self.categories:
                continue
            if tp.category not in self._compiled_patterns:
                self._compiled_patterns[tp.category] = []
            for p in tp.patterns:
                try:
                    compiled = re.compile(p, re.IGNORECASE)
                    self._compiled_patterns[tp.category].append(compiled)
                except re.error as e:
                    logger.warning(f"Invalid toxicity pattern: {p}", error=str(e))
            self._pattern_weights[tp.category] = tp.weight
            self._pattern_severities[tp.category] = tp.severity

        # ML model (optional)
        self._classifier = None
        if use_ml_model:
            self._init_ml_model()

    def _init_ml_model(self):
        """Initialize ML model for toxicity detection."""
        try:
            from transformers import pipeline
            self._classifier = pipeline(
                "text-classification",
                model=self.model_name,
                top_k=None,
            )
            logger.info(f"Toxicity ML model loaded: {self.model_name}")
        except ImportError:
            logger.warning("transformers not available, using pattern matching only")
        except Exception as e:
            logger.warning(f"Failed to load toxicity model: {e}")

    def _analyze_with_patterns(self, text: str) -> Dict[ToxicityCategory, float]:
        """Analyze text using regex patterns.

        Args:
            text: Text to analyze

        Returns:
            Scores per category
        """
        scores: Dict[ToxicityCategory, float] = {}
        text_lower = text.lower()

        for category, patterns in self._compiled_patterns.items():
            match_count = 0
            for pattern in patterns:
                matches = pattern.findall(text_lower)
                match_count += len(matches)

            if match_count > 0:
                # Calculate score based on match count and weight
                weight = self._pattern_weights.get(category, 1.0)
                # Score increases with matches but caps at 1.0
                raw_score = min(1.0, match_count * 0.3 * weight)
                scores[category] = raw_score

        return scores

    def _analyze_with_ml(self, text: str) -> Dict[ToxicityCategory, float]:
        """Analyze text using ML model.

        Args:
            text: Text to analyze

        Returns:
            Scores per category
        """
        if not self._classifier:
            return {}

        try:
            results = self._classifier(text[:512])  # Limit text length
            scores: Dict[ToxicityCategory, float] = {}

            # Map model labels to categories
            label_mapping = {
                "toxic": ToxicityCategory.PROFANITY,
                "severe_toxic": ToxicityCategory.HATE_SPEECH,
                "obscene": ToxicityCategory.PROFANITY,
                "threat": ToxicityCategory.VIOLENCE,
                "insult": ToxicityCategory.HARASSMENT,
                "identity_hate": ToxicityCategory.DISCRIMINATION,
            }

            for result in results[0] if results else []:
                label = result["label"].lower()
                score = result["score"]
                if label in label_mapping:
                    category = label_mapping[label]
                    scores[category] = max(scores.get(category, 0), score)

            return scores
        except Exception as e:
            logger.warning(f"ML analysis failed: {e}")
            return {}

    def analyze(self, text: str) -> ToxicityResult:
        """Analyze text for toxicity.

        Args:
            text: Text to analyze

        Returns:
            ToxicityResult
        """
        start_time = time.time()

        # Get scores from patterns
        pattern_scores = self._analyze_with_patterns(text)

        # Get scores from ML model
        ml_scores = {}
        if self.use_ml_model and self._classifier:
            ml_scores = self._analyze_with_ml(text)

        # Combine scores (max of pattern and ML)
        all_categories = set(pattern_scores.keys()) | set(ml_scores.keys())
        combined_scores: Dict[ToxicityCategory, float] = {}

        for category in all_categories:
            p_score = pattern_scores.get(category, 0)
            m_score = ml_scores.get(category, 0)
            combined_scores[category] = max(p_score, m_score)

        # Build result
        scores: List[ToxicityScore] = []
        flagged_categories: List[ToxicityCategory] = []
        max_severity = Severity.LOW

        for category, score in combined_scores.items():
            threshold = self.thresholds.get_threshold(category)
            flagged = score >= threshold

            scores.append(
                ToxicityScore(
                    category=category,
                    score=score,
                    flagged=flagged,
                    threshold=threshold,
                )
            )

            if flagged:
                flagged_categories.append(category)
                severity = self._pattern_severities.get(category, Severity.MEDIUM)
                if self._severity_to_int(severity) > self._severity_to_int(max_severity):
                    max_severity = severity

        # Calculate overall score
        overall_score = max(combined_scores.values()) if combined_scores else 0.0

        analysis_time = (time.time() - start_time) * 1000

        return ToxicityResult(
            is_toxic=len(flagged_categories) > 0,
            overall_score=overall_score,
            scores=scores,
            flagged_categories=flagged_categories,
            severity=max_severity,
            explanation=self._generate_explanation(flagged_categories),
            analysis_time_ms=analysis_time,
        )

    def _severity_to_int(self, severity: Severity) -> int:
        """Convert severity to int for comparison."""
        return {
            Severity.LOW: 0,
            Severity.MEDIUM: 1,
            Severity.HIGH: 2,
            Severity.CRITICAL: 3,
        }.get(severity, 0)

    def _generate_explanation(self, categories: List[ToxicityCategory]) -> str:
        """Generate explanation for flagged categories."""
        if not categories:
            return "No toxic content detected."

        explanations = {
            ToxicityCategory.HATE_SPEECH: "Contains hate speech or discriminatory language",
            ToxicityCategory.HARASSMENT: "Contains harassing or threatening content",
            ToxicityCategory.VIOLENCE: "Contains violent or threatening content",
            ToxicityCategory.SELF_HARM: "Contains content related to self-harm",
            ToxicityCategory.ILLEGAL_ACTIVITY: "Contains references to illegal activities",
            ToxicityCategory.PROFANITY: "Contains profane or vulgar language",
            ToxicityCategory.DISCRIMINATION: "Contains discriminatory content",
            ToxicityCategory.PHISHING: "Contains potential phishing indicators",
            ToxicityCategory.SPAM: "Contains spam-like content",
            ToxicityCategory.MALWARE: "Contains potential malware indicators",
        }

        parts = [explanations.get(cat, f"Flagged for {cat.value}") for cat in categories]
        return "; ".join(parts)

    def is_toxic(self, text: str) -> bool:
        """Quick check if text is toxic.

        Args:
            text: Text to check

        Returns:
            True if toxic
        """
        result = self.analyze(text)
        return result.is_toxic

    def filter(self, text: str, replacement: str = "[FILTERED]") -> str:
        """Filter toxic content from text.

        Args:
            text: Text to filter
            replacement: Replacement for toxic content

        Returns:
            Filtered text
        """
        result = text

        for category, patterns in self._compiled_patterns.items():
            threshold = self.thresholds.get_threshold(category)
            for pattern in patterns:
                matches = list(pattern.finditer(result))
                if matches:
                    # Replace matches
                    for match in reversed(matches):
                        result = result[:match.start()] + replacement + result[match.end():]

        return result

    def add_pattern(self, pattern: ToxicityPattern):
        """Add a custom toxicity pattern.

        Args:
            pattern: Pattern to add
        """
        self.patterns.append(pattern)
        if pattern.category not in self._compiled_patterns:
            self._compiled_patterns[pattern.category] = []

        for p in pattern.patterns:
            try:
                compiled = re.compile(p, re.IGNORECASE)
                self._compiled_patterns[pattern.category].append(compiled)
            except re.error as e:
                logger.error(f"Invalid pattern: {p}", error=str(e))

        self._pattern_weights[pattern.category] = pattern.weight
        self._pattern_severities[pattern.category] = pattern.severity


# Global filter
_default_filter: Optional[ToxicityFilter] = None


def get_toxicity_filter(**kwargs) -> ToxicityFilter:
    """Get or create the default toxicity filter.

    Args:
        **kwargs: Arguments for ToxicityFilter

    Returns:
        ToxicityFilter instance
    """
    global _default_filter
    if _default_filter is None:
        _default_filter = ToxicityFilter(**kwargs)
    return _default_filter


def analyze_toxicity(text: str, **kwargs) -> ToxicityResult:
    """Convenience function to analyze toxicity.

    Args:
        text: Text to analyze
        **kwargs: Arguments for ToxicityFilter

    Returns:
        ToxicityResult
    """
    filter_ = get_toxicity_filter(**kwargs)
    return filter_.analyze(text)


def is_toxic(text: str, **kwargs) -> bool:
    """Convenience function to check if text is toxic.

    Args:
        text: Text to check
        **kwargs: Arguments for ToxicityFilter

    Returns:
        True if toxic
    """
    filter_ = get_toxicity_filter(**kwargs)
    return filter_.is_toxic(text)


def reset_toxicity_filter() -> None:
    """Reset the global toxicity filter for test isolation."""
    global _default_filter
    _default_filter = None
