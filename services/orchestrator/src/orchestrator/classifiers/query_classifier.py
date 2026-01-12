"""
QueryClassifier - Detects "bài X lớp Y" patterns and prompts for clarification.

Runs AFTER CommandParser, BEFORE IntentClassifier.
"""
import re
from dataclasses import dataclass, field
from typing import Optional, List
import logging

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        """Fallback if unidecode not installed."""
        return text

logger = logging.getLogger(__name__)


@dataclass
class QueryClassifyResult:
    """Result of query classification."""
    has_lesson_class: bool = False
    lesson_num: Optional[int] = None
    class_num: Optional[int] = None
    is_short_query: bool = False
    needs_clarification: bool = False
    clarification_prompt: Optional[str] = None
    extra_words: List[str] = field(default_factory=list)


class QueryClassifier:
    """Classifier for detecting lesson/class patterns in queries."""

    # Vietnamese clarification prompt template
    CLARIFICATION_TEMPLATE = (
        "Bạn muốn tìm hiểu điều gì về Bài {lesson} Lớp {class_num}?\n\n"
        "Hãy cho mình biết cụ thể hơn:\n"
        "- Tóm tắt bài học\n"
        "- Thực hành bài tập\n"
        "- Xem lý thuyết\n"
        "- Làm quiz kiểm tra\n"
        "- Hoặc đặt câu hỏi cụ thể"
    )

    # Patterns for extracting lesson and class numbers
    # Pattern 1: Compact format "bài 5-10" or "bai 5-10"
    COMPACT_PATTERN = re.compile(
        r'(?:bài|bai|bải|baif)\s*(\d+)[-–](\d+)',
        re.IGNORECASE
    )

    # Pattern 2: Lesson-class order "bài 5 lớp 10"
    LESSON_CLASS_PATTERN = re.compile(
        r'(?:bài|bai|bải|baif)\s*(\d+).*?(?:lớp|lop|lốp|lơp)\s*(\d+)',
        re.IGNORECASE | re.DOTALL
    )

    # Pattern 3: Class-lesson order "lớp 10 bài 5"
    CLASS_LESSON_PATTERN = re.compile(
        r'(?:lớp|lop|lốp|lơp)\s*(\d+).*?(?:bài|bai|bải|baif)\s*(\d+)',
        re.IGNORECASE | re.DOTALL
    )

    # Pattern 4: Just lesson "bài 5"
    LESSON_ONLY_PATTERN = re.compile(
        r'(?:bài|bai|bải|baif)\s*(\d+)',
        re.IGNORECASE
    )

    # Pattern 5: Just class "lớp 10"
    CLASS_ONLY_PATTERN = re.compile(
        r'(?:lớp|lop|lốp|lơp)\s*(\d+)',
        re.IGNORECASE
    )

    # Minimum extra words to consider as detailed query
    MIN_EXTRA_WORDS = 4

    def classify(self, query: str, class_name: int = 10) -> QueryClassifyResult:
        """
        Classify a query for lesson/class patterns.

        Args:
            query: User query string
            class_name: Default class number from context

        Returns:
            QueryClassifyResult with classification results
        """
        # Normalize query for pattern matching
        normalized = query.strip()

        result = QueryClassifyResult()

        # Try patterns in order
        lesson_num, class_num = self._extract_lesson_class(normalized, class_name)

        if lesson_num is None:
            # No lesson pattern found
            return result

        result.has_lesson_class = True
        result.lesson_num = lesson_num
        result.class_num = class_num

        # Validate class number (1-12)
        if class_num < 1 or class_num > 12:
            result.needs_clarification = True
            result.clarification_prompt = f"Lớp phải từ 1 đến 12. Bạn đã nhập lớp: {class_num}"
            return result

        # Check if query is short (needs clarification)
        extra_words = self._get_extra_words(normalized)
        result.extra_words = extra_words
        result.is_short_query = len(extra_words) < self.MIN_EXTRA_WORDS

        if result.is_short_query:
            result.needs_clarification = True
            result.clarification_prompt = self.CLARIFICATION_TEMPLATE.format(
                lesson=lesson_num,
                class_num=class_num
            )

        logger.info(
            f"Query classified: lesson={lesson_num}, class={class_num}, "
            f"short={result.is_short_query}, extra_words={extra_words}"
        )

        return result

    def _extract_lesson_class(
        self,
        query: str,
        default_class: int
    ) -> tuple[Optional[int], Optional[int]]:
        """
        Extract lesson and class numbers from query.

        Returns:
            Tuple of (lesson_num, class_num)
        """
        # Try compact format first: "bài 5-10"
        match = self.COMPACT_PATTERN.search(query)
        if match:
            return int(match.group(1)), int(match.group(2))

        # Try lesson-class format: "bài 5 lớp 10"
        match = self.LESSON_CLASS_PATTERN.search(query)
        if match:
            return int(match.group(1)), int(match.group(2))

        # Try class-lesson format: "lớp 10 bài 5"
        match = self.CLASS_LESSON_PATTERN.search(query)
        if match:
            return int(match.group(2)), int(match.group(1))

        # Try lesson only: "bài 5"
        match = self.LESSON_ONLY_PATTERN.search(query)
        if match:
            lesson_num = int(match.group(1))
            # Also check for class in same query
            class_match = self.CLASS_ONLY_PATTERN.search(query)
            class_num = int(class_match.group(1)) if class_match else default_class
            return lesson_num, class_num

        return None, None

    def _get_extra_words(self, query: str) -> List[str]:
        """
        Get extra words after removing lesson/class patterns.

        Args:
            query: Original query

        Returns:
            List of extra words
        """
        # Remove patterns
        cleaned = query

        # Remove compact pattern
        cleaned = self.COMPACT_PATTERN.sub('', cleaned)

        # Remove lesson-class pattern
        cleaned = self.LESSON_CLASS_PATTERN.sub('', cleaned)

        # Remove class-lesson pattern
        cleaned = self.CLASS_LESSON_PATTERN.sub('', cleaned)

        # Remove standalone lesson/class patterns
        cleaned = self.LESSON_ONLY_PATTERN.sub('', cleaned)
        cleaned = self.CLASS_ONLY_PATTERN.sub('', cleaned)

        # Split into words and filter empty
        words = [w.strip() for w in cleaned.split() if w.strip()]

        return words
