"""
Query Expansion Module for Vietnamese Search

Provides query expansion capabilities to improve search recall:
- Vietnamese synonym expansion
- Related term detection
- Query reformulation
- Educational domain-specific expansions
"""
import re
from typing import List, Dict, Set, Optional, Tuple
import structlog

from .config import SearchKBConfig, get_config

logger = structlog.get_logger(__name__)


# Vietnamese synonyms dictionary for educational domain
VIETNAMESE_SYNONYMS: Dict[str, List[str]] = {
    # Math terms
    "cộng": ["thêm", "tổng", "hợp"],
    "trừ": ["bớt", "hiệu", "giảm"],
    "nhân": ["gấp", "tích", "lần"],
    "chia": ["phân", "thương", "chia hết"],
    "phương trình": ["pt", "equation"],
    "bất phương trình": ["bpt", "inequation"],
    "hàm số": ["hàm", "function"],
    "đạo hàm": ["vi phân", "derivative"],
    "tích phân": ["nguyên hàm", "integral"],
    "giới hạn": ["lim", "limit"],
    "ma trận": ["matrix"],
    "vector": ["véc tơ", "vectơ"],
    "xác suất": ["probability", "xs"],
    "thống kê": ["statistics", "tk"],

    # Physics terms
    "vận tốc": ["tốc độ", "v", "velocity"],
    "gia tốc": ["a", "acceleration"],
    "lực": ["f", "force"],
    "khối lượng": ["m", "mass"],
    "năng lượng": ["e", "energy"],
    "công suất": ["p", "power"],
    "điện trở": ["r", "resistance"],
    "điện áp": ["u", "voltage", "hiệu điện thế"],
    "cường độ dòng điện": ["i", "current"],
    "từ trường": ["magnetic field"],
    "điện trường": ["electric field"],

    # Chemistry terms
    "phản ứng": ["reaction", "pứ"],
    "axit": ["acid", "a xít"],
    "bazơ": ["base", "kiềm"],
    "muối": ["salt"],
    "oxi hóa": ["oxidation", "oxy hóa"],
    "khử": ["reduction"],
    "mol": ["mole"],
    "nguyên tử": ["atom"],
    "phân tử": ["molecule"],
    "ion": ["i-on"],
    "liên kết": ["bond", "kết nối"],

    # Biology terms
    "tế bào": ["cell"],
    "gen": ["gene"],
    "ADN": ["DNA", "axit deoxyribonucleic"],
    "ARN": ["RNA", "axit ribonucleic"],
    "protein": ["prô-tê-in"],
    "enzyme": ["enzym", "men"],
    "quang hợp": ["photosynthesis"],
    "hô hấp": ["respiration"],
    "di truyền": ["heredity", "genetic"],
    "đột biến": ["mutation"],

    # Literature terms
    "thơ": ["poetry", "thi ca"],
    "văn xuôi": ["prose"],
    "truyện ngắn": ["short story"],
    "tiểu thuyết": ["novel"],
    "nhân vật": ["character", "nv"],
    "cốt truyện": ["plot"],
    "chủ đề": ["theme", "đề tài"],
    "phong cách": ["style"],
    "tu từ": ["rhetoric"],
    "ẩn dụ": ["metaphor"],
    "so sánh": ["simile", "comparison"],

    # History terms
    "triều đại": ["dynasty"],
    "cách mạng": ["revolution", "cm"],
    "chiến tranh": ["war"],
    "độc lập": ["independence"],
    "thống nhất": ["unification"],
    "phong trào": ["movement"],
    "khởi nghĩa": ["uprising", "revolt"],

    # Geography terms
    "địa hình": ["terrain", "topography"],
    "khí hậu": ["climate"],
    "dân số": ["population"],
    "kinh tế": ["economy"],
    "nông nghiệp": ["agriculture"],
    "công nghiệp": ["industry"],

    # Common educational terms
    "bài tập": ["exercise", "bt"],
    "ví dụ": ["example", "vd"],
    "định nghĩa": ["definition"],
    "định lý": ["theorem"],
    "công thức": ["formula", "ct"],
    "chứng minh": ["prove", "proof", "cm"],
    "giải": ["solve", "solution"],
    "tính": ["calculate", "compute"],
    "tìm": ["find"],
    "xác định": ["determine"],
    "so sánh": ["compare"],
    "phân tích": ["analyze"],
    "giải thích": ["explain"],
    "mô tả": ["describe"],

    # Question words
    "là gì": ["what is", "định nghĩa"],
    "tại sao": ["why", "vì sao", "lý do"],
    "như thế nào": ["how", "cách nào"],
    "ở đâu": ["where"],
    "khi nào": ["when"],
    "bao nhiêu": ["how many", "how much"],
}

# Reverse mapping for quick lookup
_REVERSE_SYNONYMS: Dict[str, str] = {}
for main_term, synonyms in VIETNAMESE_SYNONYMS.items():
    for syn in synonyms:
        _REVERSE_SYNONYMS[syn.lower()] = main_term


class QueryExpander:
    """
    Query Expander for Vietnamese educational search.

    Features:
    - Synonym expansion using Vietnamese dictionary
    - Abbreviation expansion (pt → phương trình)
    - Query normalization
    - Weight-based expansion (main terms weighted higher)
    """

    def __init__(self, config: Optional[SearchKBConfig] = None):
        """
        Initialize QueryExpander.

        Args:
            config: SearchKBConfig instance
        """
        self.config = config or get_config()
        self._synonyms = VIETNAMESE_SYNONYMS
        self._reverse = _REVERSE_SYNONYMS

    def expand_query(
        self,
        query: str,
        max_expansions: Optional[int] = None,
        include_original: bool = True
    ) -> List[Tuple[str, float]]:
        """
        Expand query with synonyms and related terms.

        Args:
            query: Original query
            max_expansions: Maximum number of expanded terms per word (uses config if None)
            include_original: Include original query in results

        Returns:
            List of (expanded_query, weight) tuples
        """
        if max_expansions is None:
            max_expansions = self.config.query_expansion_max_terms

        results = []

        if include_original:
            results.append((query, 1.0))

        # Normalize query
        normalized = self._normalize_query(query)

        # Find expandable terms
        expansions = self._find_expansions(normalized, max_expansions)

        # Generate expanded queries
        for expanded_query, weight in expansions:
            if expanded_query != query and expanded_query != normalized:
                results.append((expanded_query, weight))

        logger.debug(
            "query_expanded",
            original=query,
            num_expansions=len(results) - 1
        )

        return results

    def get_expanded_terms(self, query: str) -> Set[str]:
        """
        Get all expanded terms for a query (flat set).

        Args:
            query: Original query

        Returns:
            Set of all terms including expansions
        """
        terms = set()
        words = query.lower().split()

        for word in words:
            terms.add(word)

            # Check if word has synonyms
            if word in self._synonyms:
                terms.update(self._synonyms[word])

            # Check if word is a synonym of something
            if word in self._reverse:
                main_term = self._reverse[word]
                terms.add(main_term)
                terms.update(self._synonyms.get(main_term, []))

        return terms

    def _normalize_query(self, query: str) -> str:
        """Normalize Vietnamese query."""
        # Lowercase
        query = query.lower()

        # Normalize whitespace
        query = re.sub(r'\s+', ' ', query).strip()

        # Remove extra punctuation but keep question marks
        query = re.sub(r'[^\w\s\?\u00C0-\u024F\u1E00-\u1EFF]', ' ', query)
        query = re.sub(r'\s+', ' ', query).strip()

        return query

    def _find_expansions(
        self,
        query: str,
        max_per_word: int
    ) -> List[Tuple[str, float]]:
        """Find all possible expansions for query."""
        words = query.split()
        expansions = []

        for i, word in enumerate(words):
            word_lower = word.lower()

            # Direct synonym lookup
            if word_lower in self._synonyms:
                min_weight = self.config.query_expansion_min_weight
                for j, syn in enumerate(self._synonyms[word_lower][:max_per_word]):
                    # Create expanded query by replacing word
                    new_words = words.copy()
                    new_words[i] = syn
                    expanded = ' '.join(new_words)
                    # Decreasing weight for each synonym
                    weight = 0.8 - (j * 0.1)
                    expansions.append((expanded, max(min_weight, weight)))

            # Reverse lookup (synonym → main term)
            elif word_lower in self._reverse:
                main_term = self._reverse[word_lower]
                new_words = words.copy()
                new_words[i] = main_term
                expanded = ' '.join(new_words)
                expansions.append((expanded, 0.9))  # High weight for main term

        return expansions

    def expand_for_search(
        self,
        query: str,
        strategy: str = "union"
    ) -> str:
        """
        Expand query for search using specified strategy.

        Args:
            query: Original query
            strategy: Expansion strategy
                - "union": Combine original + expansions with OR
                - "boost": Boost original, include expansions
                - "simple": Just add expanded terms

        Returns:
            Expanded query string
        """
        terms = self.get_expanded_terms(query)

        if strategy == "union":
            # For semantic search, just combine terms
            return ' '.join(terms)
        elif strategy == "boost":
            # Original terms first (higher weight in embedding)
            original_words = query.split()
            expanded = original_words + [t for t in terms if t not in original_words]
            return ' '.join(expanded)
        else:  # simple
            return ' '.join(terms)


class EducationalQueryEnhancer:
    """
    Educational domain-specific query enhancement.

    Handles:
    - Grade level context (lớp 10, lớp 11, lớp 12)
    - Subject detection and tagging
    - Question type classification
    """

    GRADE_PATTERNS = {
        "10": ["lớp 10", "l10", "grade 10", "lớp mười"],
        "11": ["lớp 11", "l11", "grade 11", "lớp mười một"],
        "12": ["lớp 12", "l12", "grade 12", "lớp mười hai"],
    }

    SUBJECT_PATTERNS = {
        "math": ["toán", "đại số", "hình học", "giải tích", "math"],
        "physics": ["vật lý", "lý", "physics"],
        "chemistry": ["hóa học", "hóa", "chemistry"],
        "biology": ["sinh học", "sinh", "biology"],
        "literature": ["văn học", "ngữ văn", "văn", "literature"],
        "history": ["lịch sử", "sử", "history"],
        "geography": ["địa lý", "địa", "geography"],
        "english": ["tiếng anh", "anh văn", "english"],
    }

    QUESTION_TYPES = {
        "definition": ["là gì", "định nghĩa", "khái niệm"],
        "explanation": ["tại sao", "vì sao", "giải thích", "lý do"],
        "calculation": ["tính", "tìm", "giải", "xác định", "bao nhiêu"],
        "comparison": ["so sánh", "khác nhau", "giống nhau"],
        "proof": ["chứng minh", "cm"],
        "example": ["ví dụ", "cho ví dụ", "vd"],
        "application": ["ứng dụng", "áp dụng", "vận dụng"],
    }

    def __init__(self):
        self._expander = QueryExpander()

    def enhance_query(self, query: str) -> Dict[str, any]:
        """
        Enhance query with educational context.

        Args:
            query: Original query

        Returns:
            Dict with enhanced query info:
            - original: Original query
            - expanded: Expanded query
            - grade: Detected grade level
            - subject: Detected subject
            - question_type: Detected question type
            - terms: All search terms
        """
        query_lower = query.lower()

        result = {
            "original": query,
            "expanded": self._expander.expand_for_search(query, "boost"),
            "grade": self._detect_grade(query_lower),
            "subject": self._detect_subject(query_lower),
            "question_type": self._detect_question_type(query_lower),
            "terms": list(self._expander.get_expanded_terms(query)),
        }

        logger.debug("query_enhanced", **result)
        return result

    def _detect_grade(self, query: str) -> Optional[str]:
        """Detect grade level from query."""
        for grade, patterns in self.GRADE_PATTERNS.items():
            for pattern in patterns:
                if pattern in query:
                    return grade
        return None

    def _detect_subject(self, query: str) -> Optional[str]:
        """Detect subject from query."""
        for subject, patterns in self.SUBJECT_PATTERNS.items():
            for pattern in patterns:
                if pattern in query:
                    return subject
        return None

    def _detect_question_type(self, query: str) -> Optional[str]:
        """Detect question type from query."""
        for qtype, patterns in self.QUESTION_TYPES.items():
            for pattern in patterns:
                if pattern in query:
                    return qtype
        return None


# Global instances
_expander: Optional[QueryExpander] = None
_enhancer: Optional[EducationalQueryEnhancer] = None


def get_query_expander() -> QueryExpander:
    """Get or create global QueryExpander instance."""
    global _expander
    if _expander is None:
        _expander = QueryExpander()
    return _expander


def get_query_enhancer() -> EducationalQueryEnhancer:
    """Get or create global EducationalQueryEnhancer instance."""
    global _enhancer
    if _enhancer is None:
        _enhancer = EducationalQueryEnhancer()
    return _enhancer


def reset_query_expansion() -> None:
    """Reset all query expansion singletons for test isolation."""
    global _expander, _enhancer
    _expander = None
    _enhancer = None
