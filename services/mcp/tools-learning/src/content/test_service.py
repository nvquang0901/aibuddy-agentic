"""
Unit tests for content module service.py
Tests ContentService class and helper functions.
"""
import pytest
import asyncio
from unittest.mock import patch, MagicMock
import json

from .service import (
    ContentService,
    get_content_service,
    _normalize_vietnamese,
    _is_theory_request,
    _is_practice_request,
    _detect_book,
    _extract_class_lesson,
    _load_th_data,
)


def run_async(coro):
    """Helper to run async functions in sync tests."""
    return asyncio.get_event_loop().run_until_complete(coro)


class TestNormalizeVietnamese:
    """Tests for _normalize_vietnamese function."""

    def test_lowercase(self):
        """Test that text is lowercased."""
        assert _normalize_vietnamese("Hello") == "hello"
        assert _normalize_vietnamese("TTNT") == "ttnt"

    def test_strip_whitespace(self):
        """Test that whitespace is stripped."""
        assert _normalize_vietnamese("  hello  ") == "hello"
        assert _normalize_vietnamese("\tworld\n") == "world"

    def test_preserves_vietnamese(self):
        """Test that Vietnamese characters are preserved."""
        assert _normalize_vietnamese("Trí tuệ nhân tạo") == "trí tuệ nhân tạo"


class TestIsTheoryRequest:
    """Tests for _is_theory_request function."""

    def test_detects_vietnamese_ly_thuyet(self):
        """Test detection of 'lý thuyết'."""
        assert _is_theory_request("cho tôi xem lý thuyết bài 5")
        assert _is_theory_request("lí thuyết lớp 10")

    def test_detects_ascii_ly_thuyet(self):
        """Test detection of 'ly thuyet'."""
        assert _is_theory_request("ly thuyet bai 3 lop 12")

    def test_detects_english_theory(self):
        """Test detection of 'theory'."""
        assert _is_theory_request("show me the theory")

    def test_returns_false_for_non_theory(self):
        """Test returns False for non-theory queries."""
        assert not _is_theory_request("bài tập thực hành")
        assert not _is_theory_request("chào bạn")


class TestIsPracticeRequest:
    """Tests for _is_practice_request function."""

    def test_detects_vietnamese_thuc_hanh(self):
        """Test detection of 'thực hành'."""
        assert _is_practice_request("thực hành bài 5 lớp 10")
        assert _is_practice_request("bài tập thực hành")

    def test_detects_btth(self):
        """Test detection of 'btth'."""
        assert _is_practice_request("btth lớp 12 bài 3")

    def test_detects_bai_tap(self):
        """Test detection of 'bài tập'."""
        assert _is_practice_request("bài tập lớp 10")

    def test_returns_false_for_non_practice(self):
        """Test returns False for non-practice queries."""
        assert not _is_practice_request("lý thuyết bài 5")
        assert not _is_practice_request("chào bạn")


class TestDetectBook:
    """Tests for _detect_book function."""

    def test_detects_ttnt(self):
        """Test detection of ttnt subject."""
        assert _detect_book("trí tuệ nhân tạo lớp 10") == "ttnt"
        assert _detect_book("ttnt bài 5") == "ttnt"

    def test_detects_vhnt(self):
        """Test detection of vhnt subject."""
        assert _detect_book("văn hóa nghệ thuật") == "vhnt"
        assert _detect_book("vhnt lớp 12") == "vhnt"

    def test_detects_htlt(self):
        """Test detection of htlt subject."""
        assert _detect_book("hành trình lý tưởng") == "htlt"
        assert _detect_book("htlt bài 3") == "htlt"

    def test_detects_sd(self):
        """Test detection of sd subject."""
        assert _detect_book("sống đẹp theo gương bác hồ") == "sd"
        assert _detect_book("sd lớp 10") == "sd"

    def test_returns_none_for_unknown(self):
        """Test returns None for unknown subjects."""
        assert _detect_book("hello world") is None
        assert _detect_book("random text") is None

    def test_avoids_false_positive_ai_in_bai(self):
        """Test that 'ai' in 'bài' doesn't match ttnt."""
        # The word boundary \bai\b should prevent matching "bai"
        result = _detect_book("bài 5 lớp 10")
        assert result != "ttnt" or result is None


class TestExtractClassLesson:
    """Tests for _extract_class_lesson function."""

    def test_extracts_class_and_lesson(self):
        """Test extraction of class and lesson numbers."""
        class_num, lesson_num = _extract_class_lesson("lớp 10 bài 5")
        assert class_num == 10
        assert lesson_num == 5

    def test_extracts_with_ascii(self):
        """Test extraction with ASCII text."""
        class_num, lesson_num = _extract_class_lesson("lop 12 bai 3")
        assert class_num == 12
        assert lesson_num == 3

    def test_returns_none_for_missing_class(self):
        """Test returns None when class is missing."""
        class_num, lesson_num = _extract_class_lesson("bài 5")
        assert class_num is None
        assert lesson_num == 5

    def test_returns_none_for_missing_lesson(self):
        """Test returns None when lesson is missing."""
        class_num, lesson_num = _extract_class_lesson("lớp 10")
        assert class_num == 10
        assert lesson_num is None

    def test_returns_none_for_no_match(self):
        """Test returns None when no match."""
        class_num, lesson_num = _extract_class_lesson("hello world")
        assert class_num is None
        assert lesson_num is None


class TestContentService:
    """Tests for ContentService class."""

    def test_initialization(self):
        """Test ContentService initialization."""
        service = ContentService()
        assert service._th_data is None
        assert service._initialized is False

    def test_lazy_initialization(self):
        """Test lazy initialization pattern."""
        service = ContentService()
        # Access th_data triggers initialization
        with patch.object(service, 'initialize') as mock_init:
            _ = service.th_data
            # initialize should be called since _th_data is None

    def test_fetch_book_pdf_missing_class(self):
        """Test fetch_book_pdf with missing class."""
        service = ContentService()
        result = run_async(service.fetch_book_pdf("bài 5"))
        assert result["found"] is False
        assert result["reason"] == "missing_class_or_lesson"

    def test_fetch_book_pdf_invalid_class(self):
        """Test fetch_book_pdf with invalid class."""
        service = ContentService()
        result = run_async(service.fetch_book_pdf("lý thuyết lớp 15 bài 5"))
        assert result["found"] is False
        assert result["reason"] == "invalid_class"

    def test_fetch_book_pdf_success(self):
        """Test fetch_book_pdf with valid input."""
        service = ContentService()
        result = run_async(service.fetch_book_pdf("lý thuyết lớp 10 bài 5 môn ttnt"))
        assert result["found"] is True
        assert "pdf_url" in result
        assert result["class_num"] == 10
        assert result["lesson_num"] == 5

    def test_fetch_book_pdf_content_type_auto(self):
        """Test fetch_book_pdf auto-detects content type."""
        service = ContentService()
        # Theory request should get general/LT
        result = run_async(service.fetch_book_pdf(
            "lý thuyết lớp 10 bài 5",
            content_type="auto"
        ))
        assert result["content_type"] == "general"

        # Practice request should get TH
        result = run_async(service.fetch_book_pdf(
            "thực hành lớp 10 bài 5",
            content_type="auto"
        ))
        assert result["content_type"] == "TH"

    def test_fetch_practice_data_not_practice_request(self):
        """Test fetch_practice_data with non-practice query."""
        service = ContentService()
        result = run_async(service.fetch_practice_data("lý thuyết lớp 10 bài 5"))
        assert result["found"] is False
        assert result["reason"] == "not_practice_request"

    def test_fetch_practice_data_unsupported_subject(self):
        """Test fetch_practice_data with unsupported subject."""
        service = ContentService()
        result = run_async(service.fetch_practice_data("thực hành lớp 10 bài 5 môn vhnt"))
        assert result["found"] is False
        assert result["reason"] == "unsupported_subject"


class TestGetContentService:
    """Tests for get_content_service function."""

    def test_returns_content_service(self):
        """Test that get_content_service returns ContentService."""
        service = get_content_service()
        assert isinstance(service, ContentService)

    def test_returns_same_instance(self):
        """Test that get_content_service returns singleton."""
        service1 = get_content_service()
        service2 = get_content_service()
        assert service1 is service2
