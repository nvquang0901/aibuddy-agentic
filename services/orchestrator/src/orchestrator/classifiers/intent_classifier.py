"""
IntentClassifier - Detects user intent using fuzzy keyword matching.

Priority order: image > quiz_answer > music > scorm > summary > practice > theory > quiz_creation > default
"""
import re
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any
import logging

try:
    from rapidfuzz import fuzz
except ImportError:
    # Fallback to basic matching
    class fuzz:
        @staticmethod
        def partial_ratio(s1: str, s2: str) -> float:
            return 100 if s1.lower() in s2.lower() or s2.lower() in s1.lower() else 0

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        return text

logger = logging.getLogger(__name__)


@dataclass
class IntentClassifyResult:
    """Result of intent classification."""
    intent: str
    confidence: float
    extracted_params: Dict[str, Any] = field(default_factory=dict)
    should_skip_agent: bool = False
    matched_keyword: Optional[str] = None


class IntentClassifier:
    """Classifier for detecting user intent from query."""

    # Fuzzy matching threshold (0-100)
    FUZZY_THRESHOLD = 85

    # Intent keywords (Vietnamese, includes partial diacritic variations)
    INTENT_KEYWORDS = {
        "exit": [
            # Exit/stop intents - user wants to stop current action
            "không muốn xem nữa", "khong muon xem nua",
            "không muốn học nữa", "khong muon hoc nua",
            "không cần nữa", "khong can nua",
            "dừng lại", "dung lai", "dừng", "dung",
            "thoát", "thoat", "kết thúc", "ket thuc",
            "hủy bỏ", "huy bo", "hủy đi", "huy di", "bỏ đi", "bo di", "bỏ qua", "bo qua",
            "thôi", "thoi", "đủ rồi", "du roi",
            "xong rồi", "xong roi", "ok rồi", "ok roi",
            "quay lại", "quay lai", "trở lại", "tro lai",
            "stop", "exit", "cancel", "done", "quit",
        ],
        "practice": [
            # Full and no diacritics
            "thực hành", "thuc hanh", "thực hàng", "làm bài tập", "lam bai tap",
            # Partial diacritics
            "thực hanh", "thuc hành", "làm bai tập", "lam bài tập",
            "bài tập", "bai tap", "bài tap", "bai tập",
            "tập thực hành", "tap thuc hanh",
            "practice", "exercise", "làm thử", "lam thu",
        ],
        "summary": [
            "tóm tắt", "tom tat", "tóm tắc", "tổng kết", "tong ket",
            "summary", "summarize", "khái quát", "khai quat",
            "nội dung chính", "noi dung chinh", "ý chính", "y chinh",
        ],
        "quiz_creation": [
            "tạo quiz", "tao quiz", "tạo câu hỏi", "tao cau hoi",
            "tạo bài kiểm tra", "tao bai kiem tra", "tạo trắc nghiệm", "tao trac nghiem",
            "create quiz", "make quiz", "generate quiz",
            "ra câu hỏi", "ra cau hoi", "đề bài", "de bai",
        ],
        "theory": [
            # Full and no diacritics
            "lý thuyết", "ly thuyet", "lí thuyết", "li thuyet",
            # Partial diacritics (common input patterns)
            "ly thuyết", "lý thuyet", "li thuyết", "lí thuyet",
            "theory", "xem lý thuyết", "xem ly thuyet", "xem ly thuyết",
            "đọc lý thuyết", "doc ly thuyet", "đọc ly thuyết",
            "kiến thức", "kien thuc", "pdf", "tài liệu", "tai lieu",
        ],
        "scorm": [
            "bài giảng", "bai giang", "bài giảng điện tử", "bai giang dien tu",
            "scorm", "xem bài giảng", "xem bai giang",
            "học bài giảng", "hoc bai giang", "video bài giảng",
            "học liệu", "hoc lieu", "học liệu số", "hoc lieu so",
        ],
        "music": [
            "bật nhạc", "bat nhac", "phát nhạc", "phat nhac",
            "bật bài hát", "bat bai hat", "phát bài hát", "phat bai hat",
            "nghe nhạc", "nghe nhac", "play music", "nhạc", "nhac",
            "mở nhạc", "mo nhac", "hát bài", "hat bai", "ca khúc", "ca khuc",
            "bài hát", "bai hat",
            # Note: Removed "song" to avoid conflict with "sống đẹp" subject
        ],
        "image": [
            # Image intent is detected by has_images flag, not keywords
        ],
    }

    # Quiz answer pattern: "1-A, 2-B, 3-C" or "1.A 2.B 3.C"
    QUIZ_ANSWER_PATTERN = re.compile(
        r'(\d+)\s*[-:．.\s]\s*([A-Da-d])',
        re.IGNORECASE
    )

    # Intent priority (higher = more priority)
    INTENT_PRIORITY = {
        "image": 100,
        "exit": 95,  # High priority - user wants to stop
        "quiz_evaluation": 90,
        "music": 80,
        "scorm": 70,
        "summary": 60,
        "practice": 50,
        "theory": 40,
        "quiz_creation": 30,
        "question_answering": 0,  # default
    }

    # Intents that should skip agent reasoning
    SKIP_AGENT_INTENTS = {"music", "scorm", "theory", "image", "exit"}

    def classify(
        self,
        query: str,
        has_images: bool = False
    ) -> IntentClassifyResult:
        """
        Classify user intent from query.

        Args:
            query: User query string
            has_images: Whether query includes images

        Returns:
            IntentClassifyResult with classification
        """
        # Priority 1: Image intent
        if has_images:
            return IntentClassifyResult(
                intent="image",
                confidence=1.0,
                should_skip_agent=False,  # Need agent to analyze image
            )

        # Priority 2: Quiz answer pattern
        answers = self._extract_quiz_answers(query)
        if answers:
            return IntentClassifyResult(
                intent="quiz_evaluation",
                confidence=0.95,
                extracted_params={"answers": answers},
                should_skip_agent=False,  # Need Quiz Agent
            )

        # Priority 3: Keyword matching
        normalized_query = self._normalize(query)
        best_intent = None
        best_score = 0
        best_keyword = None

        for intent, keywords in self.INTENT_KEYWORDS.items():
            for keyword in keywords:
                normalized_keyword = self._normalize(keyword)
                score = fuzz.partial_ratio(normalized_keyword, normalized_query)

                if score >= self.FUZZY_THRESHOLD:
                    priority = self.INTENT_PRIORITY.get(intent, 0)
                    # Use priority as tiebreaker
                    weighted_score = score + priority * 0.01

                    if weighted_score > best_score:
                        best_score = weighted_score
                        best_intent = intent
                        best_keyword = keyword

        if best_intent:
            should_skip = best_intent in self.SKIP_AGENT_INTENTS
            return IntentClassifyResult(
                intent=best_intent,
                confidence=best_score / 100.0,
                should_skip_agent=should_skip,
                matched_keyword=best_keyword,
            )

        # Default: question answering
        return IntentClassifyResult(
            intent="question_answering",
            confidence=0.5,
            should_skip_agent=False,
        )

    def _normalize(self, text: str) -> str:
        """
        Normalize text for matching.

        Args:
            text: Input text

        Returns:
            Normalized lowercase text without diacritics
        """
        return unidecode(text.lower().strip())

    def _extract_quiz_answers(self, query: str) -> List[Dict[str, Any]]:
        """
        Extract quiz answers from query.

        Args:
            query: User query

        Returns:
            List of {question_num, answer} dicts
        """
        matches = self.QUIZ_ANSWER_PATTERN.findall(query)

        if len(matches) >= 2:  # At least 2 answers to be considered quiz evaluation
            answers = [
                {"question_num": int(m[0]), "answer": m[1].upper()}
                for m in matches
            ]
            return answers

        return []

    def get_tool_for_intent(self, intent: str) -> Optional[str]:
        """
        Get the MCP tool name for an intent.

        Args:
            intent: The classified intent

        Returns:
            Tool name or None if agent should handle
        """
        tool_mapping = {
            "music": "find_music",
            "scorm": "get_scorm_lesson",
            "theory": "get_pdf_url",
            "image": "vision_analyze",
        }
        return tool_mapping.get(intent)

    def get_agent_for_intent(self, intent: str) -> Optional[str]:
        """
        Get the agent name for an intent.

        Args:
            intent: The classified intent

        Returns:
            Agent name or None
        """
        agent_mapping = {
            "quiz_evaluation": "tutor",  # tutor handles quiz evaluation
            "quiz_creation": "tutor",  # tutor handles quiz creation
            "summary": "summary",
            "practice": "interactive_lesson",
            "scorm": "tutor",  # tutor uses SCORM tool
            "theory": "tutor",  # tutor uses PDF tool
            "music": "tutor",  # tutor uses music tool
            "image": "tutor",  # tutor uses vision tool
            "question_answering": "tutor",
        }
        return agent_mapping.get(intent)
