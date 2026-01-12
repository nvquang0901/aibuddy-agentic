"""Intent classification."""

import re
import logging
from typing import Optional, Dict

from agent_tutor.normalization.models import IntentResult
from agent_tutor.normalization.config import NormalizationConfig

logger = logging.getLogger(__name__)


# Intent categories
INTENT_CATEGORIES = [
    "question",
    "command",
    "search",
    "chitchat",
    "unknown",
]

# Pattern definitions for each intent
INTENT_PATTERNS = {
    "question": {
        "vi": [
            r"\b(ai|gì|như\s+thế\s+nào|tại\s+sao|bao\s+nhiêu|ở\s+đâu|khi\s+nào|có\s+phải)\b",
            r"\?$",
            r"^(có|là|được|biết)\s+.+\s+không\??$",
        ],
        "en": [
            r"\b(what|who|where|when|why|how|which|whose|whom)\b",
            r"\b(is|are|was|were|do|does|did|can|could|will|would|should)\s+\w+\s+\w+",
            r"\?$",
        ],
    },
    "command": {
        "vi": [
            r"^(hãy|làm|tạo|viết|giúp|cho|đưa|gửi|mở|đóng|xóa|sửa)\s+",
            r"(giúp|cho)\s+tôi\s+",
        ],
        "en": [
            r"^(please\s+)?(create|make|write|help|give|send|open|close|delete|edit|show|list)\s+",
            r"^(can|could|would)\s+you\s+",
        ],
    },
    "search": {
        "vi": [
            r"\b(tìm|tìm\s+kiếm|search|tra\s+cứu)\b",
            r"\b(thông\s+tin\s+về|về|liên\s+quan)\b",
        ],
        "en": [
            r"\b(search|find|look\s+for|lookup|query)\b",
            r"\b(information\s+about|about|related\s+to)\b",
        ],
    },
    "chitchat": {
        "vi": [
            r"^(xin\s+chào|chào|hi|hello|hey)\s*[!.]?$",
            r"^(cảm\s+ơn|thanks|thank\s+you)\s*[!.]?$",
            r"^(tạm\s+biệt|bye|goodbye)\s*[!.]?$",
            r"^(khỏe\s+không|bạn\s+có\s+khỏe)\s*\??$",
        ],
        "en": [
            r"^(hi|hello|hey|greetings)\s*[!.]?$",
            r"^(thanks|thank\s+you|thx)\s*[!.]?$",
            r"^(bye|goodbye|see\s+you)\s*[!.]?$",
            r"^(how\s+are\s+you|what's\s+up)\s*\??$",
        ],
    },
}


class IntentClassifier:
    """Classify intent of input text."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        """Initialize classifier.

        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizationConfig()
        self._compiled_patterns = self._compile_patterns()

    def _compile_patterns(self) -> Dict[str, Dict[str, list]]:
        """Compile regex patterns for performance."""
        compiled = {}
        for intent, lang_patterns in INTENT_PATTERNS.items():
            compiled[intent] = {}
            for lang, patterns in lang_patterns.items():
                compiled[intent][lang] = [
                    re.compile(p, re.IGNORECASE | re.UNICODE)
                    for p in patterns
                ]
        return compiled

    def classify(
        self,
        text: str,
        language: str = "vi",
    ) -> IntentResult:
        """Classify intent of text.

        Args:
            text: Input text
            language: Detected language code

        Returns:
            IntentResult with classification
        """
        if not text:
            return IntentResult(intent="unknown", confidence=0.0)

        text = text.strip()
        scores: Dict[str, float] = {intent: 0.0 for intent in INTENT_CATEGORIES}

        # Score each intent
        for intent, lang_patterns in self._compiled_patterns.items():
            # Try language-specific patterns
            patterns = lang_patterns.get(language, [])
            for pattern in patterns:
                if pattern.search(text):
                    scores[intent] += 1.0

            # Try English patterns as fallback
            if language != "en":
                en_patterns = lang_patterns.get("en", [])
                for pattern in en_patterns:
                    if pattern.search(text):
                        scores[intent] += 0.5

        # Find best intent
        max_score = max(scores.values())
        if max_score == 0:
            return IntentResult(intent="unknown", confidence=0.0)

        # Normalize scores
        total = sum(scores.values())
        normalized = {k: v / total if total > 0 else 0 for k, v in scores.items()}

        # Get top intent
        top_intent = max(scores, key=scores.get)
        confidence = normalized[top_intent]

        # Check threshold
        if confidence < self.config.intent_confidence_threshold:
            top_intent = "unknown"

        # Get secondary intents
        secondary = {
            k: v for k, v in normalized.items()
            if k != top_intent and v > 0.1
        }

        return IntentResult(
            intent=top_intent,
            confidence=confidence,
            secondary_intents=secondary,
        )
