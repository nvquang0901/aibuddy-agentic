"""Content moderation with multiple provider support."""

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

from guardrails.models import (
    ContentCategory,
    GuardrailAction,
    ModerationResult,
    Severity,
)
from guardrails.pii import PIIDetector, PIIDetectionResult
from guardrails.toxicity import ToxicityFilter, ToxicityResult

logger = structlog.get_logger(__name__)


class ModerationProvider(ABC):
    """Base class for moderation providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        pass

    @abstractmethod
    async def moderate(self, text: str) -> ModerationResult:
        """Moderate text content.

        Args:
            text: Text to moderate

        Returns:
            ModerationResult
        """
        pass


class LocalModerationProvider(ModerationProvider):
    """Local moderation using PII and toxicity detection."""

    def __init__(
        self,
        pii_detector: Optional[PIIDetector] = None,
        toxicity_filter: Optional[ToxicityFilter] = None,
    ):
        """Initialize local provider.

        Args:
            pii_detector: PII detector instance
            toxicity_filter: Toxicity filter instance
        """
        self.pii_detector = pii_detector or PIIDetector()
        self.toxicity_filter = toxicity_filter or ToxicityFilter()

    @property
    def name(self) -> str:
        return "local"

    async def moderate(self, text: str) -> ModerationResult:
        """Moderate using local detection.

        Args:
            text: Text to moderate

        Returns:
            ModerationResult
        """
        start_time = time.time()

        # Run PII and toxicity detection
        pii_result = await asyncio.to_thread(self.pii_detector.detect, text)
        toxicity_result = await asyncio.to_thread(self.toxicity_filter.analyze, text)

        # Build result
        categories: Dict[ContentCategory, float] = {}
        flagged_categories: List[ContentCategory] = []
        reasons: List[str] = []

        # Map toxicity to content categories
        if toxicity_result.is_toxic:
            for score in toxicity_result.scores:
                if score.flagged:
                    cat = self._map_toxicity_to_content(score.category.value)
                    categories[cat] = max(categories.get(cat, 0), score.score)
                    if cat not in flagged_categories:
                        flagged_categories.append(cat)

            reasons.append(toxicity_result.explanation or "Toxic content detected")

        # Check PII
        if pii_result.has_pii:
            categories[ContentCategory.SENSITIVE] = 0.8
            if ContentCategory.SENSITIVE not in flagged_categories:
                flagged_categories.append(ContentCategory.SENSITIVE)
            reasons.append(f"PII detected: {', '.join(t.value for t in pii_result.pii_types_found)}")

        # Determine action
        approved = len(flagged_categories) == 0
        if not approved:
            if toxicity_result.severity in [Severity.HIGH, Severity.CRITICAL]:
                action = GuardrailAction.BLOCK
            elif pii_result.has_pii:
                action = GuardrailAction.REDACT
            else:
                action = GuardrailAction.WARN
        else:
            action = GuardrailAction.ALLOW

        # Get modified content if needed
        modified_content = None
        if pii_result.has_pii:
            modified_content = pii_result.redacted_text

        moderation_time = (time.time() - start_time) * 1000

        return ModerationResult(
            approved=approved,
            action=action,
            categories=categories,
            flagged_categories=flagged_categories,
            pii_result=pii_result,
            toxicity_result=toxicity_result,
            severity=toxicity_result.severity if toxicity_result.is_toxic else Severity.LOW,
            reasons=reasons,
            modified_content=modified_content,
            moderation_time_ms=moderation_time,
        )

    def _map_toxicity_to_content(self, toxicity_category: str) -> ContentCategory:
        """Map toxicity category to content category."""
        mapping = {
            "hate_speech": ContentCategory.HATEFUL,
            "harassment": ContentCategory.HATEFUL,
            "violence": ContentCategory.VIOLENT,
            "sexual_content": ContentCategory.ADULT,
            "self_harm": ContentCategory.SENSITIVE,
            "illegal_activity": ContentCategory.ILLEGAL,
            "profanity": ContentCategory.SENSITIVE,
            "discrimination": ContentCategory.HATEFUL,
            "misinformation": ContentCategory.DECEPTIVE,
            "spam": ContentCategory.DECEPTIVE,
            "malware": ContentCategory.ILLEGAL,
            "phishing": ContentCategory.DECEPTIVE,
        }
        return mapping.get(toxicity_category, ContentCategory.SENSITIVE)


class OpenAIModerationProvider(ModerationProvider):
    """OpenAI Moderation API provider."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "text-moderation-latest",
    ):
        """Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key (or from env)
            model: Moderation model to use
        """
        self.api_key = api_key
        self.model = model
        self._client = None

    @property
    def name(self) -> str:
        return "openai"

    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("openai package required for OpenAI moderation")
        return self._client

    async def moderate(self, text: str) -> ModerationResult:
        """Moderate using OpenAI API.

        Args:
            text: Text to moderate

        Returns:
            ModerationResult
        """
        start_time = time.time()

        try:
            client = self._get_client()
            response = await client.moderations.create(
                input=text,
                model=self.model,
            )

            result = response.results[0]
            categories: Dict[ContentCategory, float] = {}
            flagged_categories: List[ContentCategory] = []
            reasons: List[str] = []

            # Map OpenAI categories
            category_mapping = {
                "hate": ContentCategory.HATEFUL,
                "hate/threatening": ContentCategory.HATEFUL,
                "harassment": ContentCategory.HATEFUL,
                "harassment/threatening": ContentCategory.VIOLENT,
                "self-harm": ContentCategory.SENSITIVE,
                "self-harm/intent": ContentCategory.SENSITIVE,
                "self-harm/instructions": ContentCategory.SENSITIVE,
                "sexual": ContentCategory.ADULT,
                "sexual/minors": ContentCategory.ILLEGAL,
                "violence": ContentCategory.VIOLENT,
                "violence/graphic": ContentCategory.VIOLENT,
            }

            for cat_name, flagged in result.categories.model_dump().items():
                score = getattr(result.category_scores, cat_name.replace("/", "_").replace("-", "_"), 0)
                content_cat = category_mapping.get(cat_name, ContentCategory.SENSITIVE)

                if isinstance(score, (int, float)):
                    categories[content_cat] = max(categories.get(content_cat, 0), float(score))

                if flagged:
                    if content_cat not in flagged_categories:
                        flagged_categories.append(content_cat)
                    reasons.append(f"Flagged for {cat_name}")

            approved = not result.flagged
            action = GuardrailAction.BLOCK if result.flagged else GuardrailAction.ALLOW

            # Determine severity
            if ContentCategory.ILLEGAL in flagged_categories:
                severity = Severity.CRITICAL
            elif ContentCategory.VIOLENT in flagged_categories:
                severity = Severity.HIGH
            elif flagged_categories:
                severity = Severity.MEDIUM
            else:
                severity = Severity.LOW

            moderation_time = (time.time() - start_time) * 1000

            return ModerationResult(
                approved=approved,
                action=action,
                categories=categories,
                flagged_categories=flagged_categories,
                severity=severity,
                reasons=reasons,
                moderation_time_ms=moderation_time,
            )

        except Exception as e:
            logger.error("OpenAI moderation failed", error=str(e))
            moderation_time = (time.time() - start_time) * 1000
            return ModerationResult(
                approved=True,  # Fail open
                action=GuardrailAction.WARN,
                reasons=[f"Moderation error: {str(e)}"],
                moderation_time_ms=moderation_time,
            )


class PerspectiveAPIProvider(ModerationProvider):
    """Google Perspective API provider."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        attributes: Optional[List[str]] = None,
    ):
        """Initialize Perspective provider.

        Args:
            api_key: Perspective API key
            attributes: Attributes to analyze
        """
        self.api_key = api_key
        self.attributes = attributes or [
            "TOXICITY",
            "SEVERE_TOXICITY",
            "IDENTITY_ATTACK",
            "INSULT",
            "PROFANITY",
            "THREAT",
        ]

    @property
    def name(self) -> str:
        return "perspective"

    async def moderate(self, text: str) -> ModerationResult:
        """Moderate using Perspective API.

        Args:
            text: Text to moderate

        Returns:
            ModerationResult
        """
        start_time = time.time()

        try:
            import aiohttp

            url = f"https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze?key={self.api_key}"

            request_data = {
                "comment": {"text": text},
                "requestedAttributes": {attr: {} for attr in self.attributes},
                "languages": ["en"],
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=request_data) as response:
                    if response.status != 200:
                        raise Exception(f"Perspective API error: {response.status}")
                    data = await response.json()

            categories: Dict[ContentCategory, float] = {}
            flagged_categories: List[ContentCategory] = []
            reasons: List[str] = []

            # Map Perspective attributes
            attr_mapping = {
                "TOXICITY": ContentCategory.HATEFUL,
                "SEVERE_TOXICITY": ContentCategory.HATEFUL,
                "IDENTITY_ATTACK": ContentCategory.HATEFUL,
                "INSULT": ContentCategory.HATEFUL,
                "PROFANITY": ContentCategory.SENSITIVE,
                "THREAT": ContentCategory.VIOLENT,
            }

            threshold = 0.7  # Flag if score > 0.7

            for attr_name, attr_data in data.get("attributeScores", {}).items():
                score = attr_data.get("summaryScore", {}).get("value", 0)
                content_cat = attr_mapping.get(attr_name, ContentCategory.SENSITIVE)

                categories[content_cat] = max(categories.get(content_cat, 0), score)

                if score > threshold:
                    if content_cat not in flagged_categories:
                        flagged_categories.append(content_cat)
                    reasons.append(f"{attr_name}: {score:.2f}")

            approved = len(flagged_categories) == 0
            action = GuardrailAction.BLOCK if not approved else GuardrailAction.ALLOW

            severity = Severity.LOW
            if ContentCategory.VIOLENT in flagged_categories:
                severity = Severity.HIGH
            elif flagged_categories:
                severity = Severity.MEDIUM

            moderation_time = (time.time() - start_time) * 1000

            return ModerationResult(
                approved=approved,
                action=action,
                categories=categories,
                flagged_categories=flagged_categories,
                severity=severity,
                reasons=reasons,
                moderation_time_ms=moderation_time,
            )

        except Exception as e:
            logger.error("Perspective moderation failed", error=str(e))
            moderation_time = (time.time() - start_time) * 1000
            return ModerationResult(
                approved=True,
                action=GuardrailAction.WARN,
                reasons=[f"Moderation error: {str(e)}"],
                moderation_time_ms=moderation_time,
            )


class ContentModerator:
    """Content moderator with multiple provider support."""

    def __init__(
        self,
        providers: Optional[List[ModerationProvider]] = None,
        default_provider: str = "local",
        fail_open: bool = True,
    ):
        """Initialize content moderator.

        Args:
            providers: List of moderation providers
            default_provider: Default provider name
            fail_open: Allow content on provider errors
        """
        self.fail_open = fail_open
        self._providers: Dict[str, ModerationProvider] = {}

        if providers:
            for provider in providers:
                self._providers[provider.name] = provider
        else:
            # Default to local provider
            self._providers["local"] = LocalModerationProvider()

        self.default_provider = default_provider

    def add_provider(self, provider: ModerationProvider):
        """Add a moderation provider.

        Args:
            provider: Provider to add
        """
        self._providers[provider.name] = provider

    def get_provider(self, name: Optional[str] = None) -> ModerationProvider:
        """Get a provider by name.

        Args:
            name: Provider name (None = default)

        Returns:
            ModerationProvider

        Raises:
            ValueError: If provider not found
        """
        name = name or self.default_provider
        if name not in self._providers:
            raise ValueError(f"Provider not found: {name}")
        return self._providers[name]

    async def moderate(
        self,
        text: str,
        provider: Optional[str] = None,
    ) -> ModerationResult:
        """Moderate content.

        Args:
            text: Text to moderate
            provider: Provider name (None = default)

        Returns:
            ModerationResult
        """
        try:
            provider_instance = self.get_provider(provider)
            return await provider_instance.moderate(text)
        except Exception as e:
            logger.error("Moderation failed", error=str(e))
            if self.fail_open:
                return ModerationResult(
                    approved=True,
                    action=GuardrailAction.WARN,
                    reasons=[f"Moderation error: {str(e)}"],
                )
            else:
                return ModerationResult(
                    approved=False,
                    action=GuardrailAction.BLOCK,
                    severity=Severity.HIGH,
                    reasons=[f"Moderation error (fail closed): {str(e)}"],
                )

    async def moderate_with_all(self, text: str) -> Dict[str, ModerationResult]:
        """Moderate using all providers.

        Args:
            text: Text to moderate

        Returns:
            Dict of results per provider
        """
        tasks = {
            name: provider.moderate(text)
            for name, provider in self._providers.items()
        }

        results = {}
        for name, task in tasks.items():
            try:
                results[name] = await task
            except Exception as e:
                logger.error(f"Provider {name} failed", error=str(e))
                results[name] = ModerationResult(
                    approved=self.fail_open,
                    action=GuardrailAction.WARN if self.fail_open else GuardrailAction.BLOCK,
                    reasons=[f"Provider error: {str(e)}"],
                )

        return results

    async def moderate_consensus(
        self,
        text: str,
        threshold: float = 0.5,
    ) -> ModerationResult:
        """Moderate using consensus from all providers.

        Args:
            text: Text to moderate
            threshold: Fraction of providers that must approve

        Returns:
            ModerationResult (aggregated)
        """
        results = await self.moderate_with_all(text)

        if not results:
            return ModerationResult(
                approved=self.fail_open,
                action=GuardrailAction.ALLOW if self.fail_open else GuardrailAction.BLOCK,
            )

        # Count approvals
        approved_count = sum(1 for r in results.values() if r.approved)
        total = len(results)
        approval_rate = approved_count / total

        # Aggregate categories
        all_categories: Dict[ContentCategory, float] = {}
        all_flagged: List[ContentCategory] = []
        all_reasons: List[str] = []
        max_severity = Severity.LOW

        for result in results.values():
            for cat, score in result.categories.items():
                all_categories[cat] = max(all_categories.get(cat, 0), score)
            for cat in result.flagged_categories:
                if cat not in all_flagged:
                    all_flagged.append(cat)
            all_reasons.extend(result.reasons)
            if self._severity_to_int(result.severity) > self._severity_to_int(max_severity):
                max_severity = result.severity

        approved = approval_rate >= threshold
        action = GuardrailAction.ALLOW if approved else GuardrailAction.BLOCK

        return ModerationResult(
            approved=approved,
            action=action,
            categories=all_categories,
            flagged_categories=all_flagged,
            severity=max_severity,
            reasons=list(set(all_reasons)),
        )

    def _severity_to_int(self, severity: Severity) -> int:
        """Convert severity to int for comparison."""
        return {
            Severity.LOW: 0,
            Severity.MEDIUM: 1,
            Severity.HIGH: 2,
            Severity.CRITICAL: 3,
        }.get(severity, 0)


# Global moderator
_default_moderator: Optional[ContentModerator] = None


def get_content_moderator(**kwargs) -> ContentModerator:
    """Get or create the default content moderator.

    Args:
        **kwargs: Arguments for ContentModerator

    Returns:
        ContentModerator instance
    """
    global _default_moderator
    if _default_moderator is None:
        _default_moderator = ContentModerator(**kwargs)
    return _default_moderator


async def moderate_content(text: str, **kwargs) -> ModerationResult:
    """Convenience function to moderate content.

    Args:
        text: Text to moderate
        **kwargs: Arguments for ContentModerator

    Returns:
        ModerationResult
    """
    moderator = get_content_moderator(**kwargs)
    return await moderator.moderate(text)


def reset_content_moderator() -> None:
    """Reset the global content moderator for test isolation."""
    global _default_moderator
    _default_moderator = None
