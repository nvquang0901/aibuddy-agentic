"""
Unit tests for content module tools.py
Tests MCP tool functions.
"""
import pytest
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock

from .tools import (
    fetch_book_pdf,
    fetch_practice_data,
    fetch_scorm_data,
)


def run_async(coro):
    """Helper to run async functions in sync tests."""
    return asyncio.get_event_loop().run_until_complete(coro)


class TestFetchBookPdf:
    """Tests for fetch_book_pdf tool."""

    def test_returns_dict(self):
        """Test that fetch_book_pdf returns a dict."""
        result = run_async(fetch_book_pdf("lý thuyết lớp 10 bài 5"))
        assert isinstance(result, dict)

    def test_found_true_with_valid_input(self):
        """Test found=True with valid theory request."""
        result = run_async(fetch_book_pdf("lý thuyết lớp 10 bài 5 môn ttnt"))
        assert result.get("found") is True
        assert "pdf_url" in result

    def test_found_false_with_missing_params(self):
        """Test found=False when class/lesson missing."""
        result = run_async(fetch_book_pdf("hello world"))
        assert result.get("found") is False

    def test_pdf_url_format(self):
        """Test PDF URL has correct format."""
        result = run_async(fetch_book_pdf("lý thuyết lớp 10 bài 5 môn ttnt"))
        if result.get("found"):
            assert result["pdf_url"].startswith("/book/")
            assert "/10/" in result["pdf_url"]
            assert "/5" in result["pdf_url"]

    def test_content_type_general_for_theory(self):
        """Test content_type is general for theory request."""
        result = run_async(fetch_book_pdf(
            "lý thuyết lớp 10 bài 5",
            content_type="auto"
        ))
        if result.get("found"):
            assert result["content_type"] == "general"

    def test_content_type_th_for_practice(self):
        """Test content_type is TH for practice request."""
        result = run_async(fetch_book_pdf(
            "thực hành lớp 10 bài 5",
            content_type="auto"
        ))
        if result.get("found"):
            assert result["content_type"] == "TH"

    def test_explicit_content_type(self):
        """Test explicit content_type parameter."""
        result = run_async(fetch_book_pdf(
            "lớp 10 bài 5 môn ttnt",
            content_type="LT"
        ))
        if result.get("found"):
            assert result["content_type"] == "LT"

    def test_default_subject(self):
        """Test default_subject parameter."""
        result = run_async(fetch_book_pdf(
            "lý thuyết lớp 10 bài 5",
            default_subject="vhnt"
        ))
        if result.get("found"):
            # If no subject detected in query, should use default
            assert result["subject"] in ["ttnt", "vhnt"]  # May detect or use default


class TestFetchPracticeData:
    """Tests for fetch_practice_data tool."""

    def test_returns_dict(self):
        """Test that fetch_practice_data returns a dict."""
        result = run_async(fetch_practice_data("thực hành lớp 10 bài 5"))
        assert isinstance(result, dict)

    def test_not_practice_request(self):
        """Test returns found=False for non-practice query."""
        result = run_async(fetch_practice_data("lý thuyết lớp 10 bài 5"))
        assert result.get("found") is False
        assert result.get("reason") == "not_practice_request"

    def test_missing_class_lesson(self):
        """Test returns found=False for missing class/lesson."""
        result = run_async(fetch_practice_data("thực hành"))
        assert result.get("found") is False

    def test_unsupported_subject(self):
        """Test returns error for unsupported subject."""
        result = run_async(fetch_practice_data("thực hành lớp 10 bài 5 môn vhnt"))
        assert result.get("found") is False
        assert "unsupported_subject" in result.get("reason", "")


class TestFetchScormData:
    """Tests for fetch_scorm_data tool."""

    def test_returns_dict(self):
        """Test that fetch_scorm_data returns a dict."""
        result = run_async(fetch_scorm_data("random query"))
        assert isinstance(result, dict)

    def test_not_scorm_request(self):
        """Test returns found=False for non-SCORM query."""
        result = run_async(fetch_scorm_data("lý thuyết lớp 10 bài 5"))
        assert result.get("found") is False
        assert result.get("reason") == "not_scorm_request"

    def test_missing_subject_guidance(self):
        """Test returns guidance when subject is missing."""
        result = run_async(fetch_scorm_data("hoc lieu so lop 10 bai 5"))
        # Should return guidance message if subject not detected
        if not result.get("found"):
            assert "reply" in result or "reason" in result


class TestToolIntegration:
    """Integration tests for content tools."""

    def test_all_tools_callable(self):
        """Test that all tools are callable."""
        # These should not raise exceptions
        result1 = run_async(fetch_book_pdf("test query"))
        result2 = run_async(fetch_practice_data("test query"))
        result3 = run_async(fetch_scorm_data("test query"))

        assert isinstance(result1, dict)
        assert isinstance(result2, dict)
        assert isinstance(result3, dict)

    def test_consistent_response_structure(self):
        """Test that all tools return consistent structure."""
        queries = [
            ("fetch_book_pdf", "lý thuyết lớp 10 bài 5"),
            ("fetch_practice_data", "thực hành lớp 10 bài 5"),
            ("fetch_scorm_data", "hoc lieu so lop 10 bai 5"),
        ]

        for tool_name, query in queries:
            if tool_name == "fetch_book_pdf":
                result = run_async(fetch_book_pdf(query))
            elif tool_name == "fetch_practice_data":
                result = run_async(fetch_practice_data(query))
            else:
                result = run_async(fetch_scorm_data(query))

            # All results should have either 'found' or 'reply'
            assert "found" in result or "reply" in result, \
                f"{tool_name} missing 'found' or 'reply'"
