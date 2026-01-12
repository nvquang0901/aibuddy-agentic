"""
Class/Lesson Extraction from Query
Extracts class number and lesson number from Vietnamese queries.
"""
import re
from typing import Optional, Dict, Any

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        return text


class QueryExtractor:
    """Extracts lesson and class numbers from queries."""

    # Lesson pattern: bài X or bai X
    LESSON_PATTERN = re.compile(
        r'(?:bài|bai|bải|baif)\s*(\d+)',
        re.IGNORECASE
    )

    # Class pattern: lớp X or lop X
    CLASS_PATTERN = re.compile(
        r'(?:lớp|lop|lốp|lơp)\s*(\d+)',
        re.IGNORECASE
    )

    def extract_params(
        self,
        query: str,
        context_class: int = 10
    ) -> Dict[str, Any]:
        """
        Extract class and lesson numbers from query.

        Args:
            query: User query
            context_class: Default class from context

        Returns:
            Dict with class_num, lesson_num
        """
        # Normalize query for matching
        normalized = query.strip()

        # Extract lesson number
        lesson_match = self.LESSON_PATTERN.search(normalized)
        lesson_num = int(lesson_match.group(1)) if lesson_match else None

        # Extract class number
        class_match = self.CLASS_PATTERN.search(normalized)
        class_num = int(class_match.group(1)) if class_match else context_class

        # Validate class number
        if class_num < 1 or class_num > 12:
            class_num = context_class

        return {
            "class_num": class_num,
            "lesson_num": lesson_num,
            "has_lesson": lesson_num is not None,
            "has_class": class_match is not None,
        }
