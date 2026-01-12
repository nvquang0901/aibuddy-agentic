"""
Unit tests for content module config.py
Tests constants, patterns, and configuration values.
"""
import pytest
import re

from .config import (
    CONTENT_TYPES,
    THEORY_KEYWORDS,
    PRACTICE_KEYWORDS,
    SCORM_PATTERN,
    SCORM_API_URL,
    SCORM_SUBJECT_MAP,
    BOOK_PATTERNS,
    SUBJECT_NAMES,
    PRACTICE_PAGE_NUMBERS,
    VALID_SUBJECTS,
)


class TestContentTypes:
    """Tests for CONTENT_TYPES Literal."""

    def test_content_types_includes_auto(self):
        """Test that 'auto' is a valid content type."""
        # CONTENT_TYPES is a Literal, check the __args__
        assert "auto" in CONTENT_TYPES.__args__

    def test_content_types_includes_general(self):
        """Test that 'general' is a valid content type."""
        assert "general" in CONTENT_TYPES.__args__

    def test_content_types_includes_lt(self):
        """Test that 'LT' is a valid content type."""
        assert "LT" in CONTENT_TYPES.__args__

    def test_content_types_includes_th(self):
        """Test that 'TH' is a valid content type."""
        assert "TH" in CONTENT_TYPES.__args__


class TestTheoryKeywords:
    """Tests for THEORY_KEYWORDS."""

    def test_theory_keywords_not_empty(self):
        """Test that THEORY_KEYWORDS is not empty."""
        assert len(THEORY_KEYWORDS) > 0

    def test_contains_vietnamese_keywords(self):
        """Test that Vietnamese keywords are included."""
        assert "lý thuyết" in THEORY_KEYWORDS
        assert "lí thuyết" in THEORY_KEYWORDS

    def test_contains_ascii_keywords(self):
        """Test that ASCII keywords are included."""
        assert "ly thuyet" in THEORY_KEYWORDS
        assert "theory" in THEORY_KEYWORDS


class TestPracticeKeywords:
    """Tests for PRACTICE_KEYWORDS."""

    def test_practice_keywords_not_empty(self):
        """Test that PRACTICE_KEYWORDS is not empty."""
        assert len(PRACTICE_KEYWORDS) > 0

    def test_contains_vietnamese_keywords(self):
        """Test that Vietnamese keywords are included."""
        assert "thực hành" in PRACTICE_KEYWORDS
        assert "bài tập" in PRACTICE_KEYWORDS

    def test_contains_btth(self):
        """Test that btth shorthand is included."""
        assert "btth" in PRACTICE_KEYWORDS


class TestScormPattern:
    """Tests for SCORM_PATTERN regex."""

    def test_pattern_compiles(self):
        """Test that SCORM_PATTERN is a compiled regex."""
        assert isinstance(SCORM_PATTERN, re.Pattern)

    def test_matches_scorm_lop_bai(self):
        """Test pattern matches 'scorm lop X bai Y'."""
        match = SCORM_PATTERN.search("scorm lop 10 bai 5")
        assert match is not None
        assert match.group(1) == "10"
        assert match.group(2) == "5"

    def test_matches_hoc_lieu_so(self):
        """Test pattern matches 'hoc lieu so lop X bai Y'."""
        match = SCORM_PATTERN.search("hoc lieu so lop 12 bai 3")
        assert match is not None
        assert match.group(1) == "12"
        assert match.group(2) == "3"

    def test_matches_reverse_order(self):
        """Test pattern matches 'hoc lieu bai Y lop X'."""
        match = SCORM_PATTERN.search("hoc lieu bai 7 lop 11")
        assert match is not None
        assert match.group(3) == "7"
        assert match.group(4) == "11"

    def test_case_insensitive(self):
        """Test pattern is case insensitive."""
        match = SCORM_PATTERN.search("SCORM LOP 10 BAI 5")
        assert match is not None


class TestScormConfig:
    """Tests for SCORM configuration."""

    def test_scorm_api_url_not_empty(self):
        """Test that SCORM_API_URL is defined."""
        assert len(SCORM_API_URL) > 0
        assert SCORM_API_URL.startswith("http")

    def test_scorm_subject_map_contains_ttnt(self):
        """Test SCORM_SUBJECT_MAP contains ttnt."""
        assert "ttnt" in SCORM_SUBJECT_MAP
        assert SCORM_SUBJECT_MAP["ttnt"] == "TTNT"

    def test_scorm_subject_map_contains_all_subjects(self):
        """Test SCORM_SUBJECT_MAP contains all subjects."""
        assert "ttnt" in SCORM_SUBJECT_MAP
        assert "vhnt" in SCORM_SUBJECT_MAP
        assert "htlt" in SCORM_SUBJECT_MAP
        assert "sd" in SCORM_SUBJECT_MAP


class TestBookPatterns:
    """Tests for BOOK_PATTERNS."""

    def test_book_patterns_not_empty(self):
        """Test that BOOK_PATTERNS is not empty."""
        assert len(BOOK_PATTERNS) > 0

    def test_all_patterns_compile(self):
        """Test that all book patterns compile as regex."""
        for book, pattern in BOOK_PATTERNS.items():
            compiled = re.compile(pattern, re.IGNORECASE)
            assert compiled is not None, f"Pattern for {book} failed to compile"

    def test_ttnt_pattern_matches(self):
        """Test ttnt pattern matches expected strings."""
        pattern = BOOK_PATTERNS["ttnt"]
        assert re.search(pattern, "trí tuệ nhân tạo", re.IGNORECASE)
        assert re.search(pattern, "ttnt", re.IGNORECASE)

    def test_vhnt_pattern_matches(self):
        """Test vhnt pattern matches expected strings."""
        pattern = BOOK_PATTERNS["vhnt"]
        assert re.search(pattern, "văn hóa nghệ thuật", re.IGNORECASE)
        assert re.search(pattern, "vhnt", re.IGNORECASE)

    def test_htlt_pattern_matches(self):
        """Test htlt pattern matches expected strings."""
        pattern = BOOK_PATTERNS["htlt"]
        assert re.search(pattern, "hành trình lý tưởng", re.IGNORECASE)
        assert re.search(pattern, "htlt", re.IGNORECASE)

    def test_sd_pattern_matches(self):
        """Test sd pattern matches expected strings."""
        pattern = BOOK_PATTERNS["sd"]
        assert re.search(pattern, "sống đẹp", re.IGNORECASE)
        assert re.search(pattern, "sd", re.IGNORECASE)


class TestSubjectNames:
    """Tests for SUBJECT_NAMES."""

    def test_all_subjects_have_names(self):
        """Test that all subjects have display names."""
        assert "ttnt" in SUBJECT_NAMES
        assert "vhnt" in SUBJECT_NAMES
        assert "htlt" in SUBJECT_NAMES
        assert "sd" in SUBJECT_NAMES

    def test_names_are_vietnamese(self):
        """Test that names are in Vietnamese."""
        assert "Trí tuệ nhân tạo" in SUBJECT_NAMES["ttnt"]


class TestPracticePageNumbers:
    """Tests for PRACTICE_PAGE_NUMBERS."""

    def test_structure_is_nested_dict(self):
        """Test that structure is nested dict."""
        assert isinstance(PRACTICE_PAGE_NUMBERS, dict)
        for class_num, lessons in PRACTICE_PAGE_NUMBERS.items():
            assert isinstance(lessons, dict)

    def test_page_numbers_are_positive(self):
        """Test that all page numbers are positive."""
        for class_num, lessons in PRACTICE_PAGE_NUMBERS.items():
            for lesson_num, page in lessons.items():
                assert isinstance(page, int)
                assert page > 0


class TestValidSubjects:
    """Tests for VALID_SUBJECTS."""

    def test_valid_subjects_is_set(self):
        """Test that VALID_SUBJECTS is a set."""
        assert isinstance(VALID_SUBJECTS, set)

    def test_contains_expected_subjects(self):
        """Test that VALID_SUBJECTS contains expected subjects."""
        assert "ttnt" in VALID_SUBJECTS
        assert "vhnt" in VALID_SUBJECTS
        assert "htlt" in VALID_SUBJECTS
        assert "sd" in VALID_SUBJECTS
        assert "block" in VALID_SUBJECTS
