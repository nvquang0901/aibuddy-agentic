"""Tests for reason helper functions."""

import pytest
from agent_commons.react.nodes.reason_helpers import (
    should_use_direct_answer,
    detect_politics_topic,
    build_conversation_context,
    extract_kb_context,
    format_kb_metadata,
)


class TestShouldUseDirectAnswer:
    """Tests for should_use_direct_answer function."""

    def test_sufficient_context(self):
        """Test with sufficient KB context."""
        kb_context = "A" * 600  # 600 chars > 500 threshold
        assert should_use_direct_answer(kb_context) is True

    def test_insufficient_context(self):
        """Test with insufficient KB context."""
        kb_context = "A" * 400  # 400 chars < 500 threshold
        assert should_use_direct_answer(kb_context) is False

    def test_empty_context(self):
        """Test with empty context."""
        assert should_use_direct_answer("") is False

    def test_custom_threshold(self):
        """Test with custom threshold."""
        kb_context = "A" * 200
        assert should_use_direct_answer(kb_context, threshold=100) is True
        assert should_use_direct_answer(kb_context, threshold=300) is False

    def test_with_high_relevance_scores(self):
        """Test with high relevance scores."""
        kb_context = "A" * 600
        kb_results = [
            {"score": 0.9},
            {"score": 0.85},
            {"score": 0.8},
        ]
        assert should_use_direct_answer(
            kb_context, kb_results=kb_results, min_relevance_score=0.7
        ) is True

    def test_with_low_relevance_scores(self):
        """Test with low relevance scores - should return False."""
        kb_context = "A" * 600
        kb_results = [
            {"score": 0.5},
            {"score": 0.4},
            {"score": 0.3},
        ]
        assert should_use_direct_answer(
            kb_context, kb_results=kb_results, min_relevance_score=0.7
        ) is False

    def test_with_relevance_score_field(self):
        """Test with relevance_score instead of score field."""
        kb_context = "A" * 600
        kb_results = [
            {"relevance_score": 0.9},
            {"relevance_score": 0.85},
        ]
        assert should_use_direct_answer(
            kb_context, kb_results=kb_results, min_relevance_score=0.7
        ) is True


class TestDetectPoliticsTopic:
    """Tests for detect_politics_topic function."""

    def test_politics_keywords(self):
        """Test detection of various political keywords."""
        assert detect_politics_topic("Chính trị Việt Nam") is True
        assert detect_politics_topic("Đảng cộng sản") is True
        assert detect_politics_topic("Quốc hội họp") is True
        assert detect_politics_topic("bầu cử tổng thống") is True

    def test_non_political_queries(self):
        """Test that non-political queries return False."""
        assert detect_politics_topic("Lập trình Python") is False
        assert detect_politics_topic("Toán học lớp 10") is False
        assert detect_politics_topic("Văn học Việt Nam") is False

    def test_case_insensitive(self):
        """Test case insensitivity."""
        assert detect_politics_topic("CHÍNH TRỊ") is True
        assert detect_politics_topic("Chính Trị") is True

    def test_empty_query(self):
        """Test with empty query."""
        assert detect_politics_topic("") is False


class TestBuildConversationContext:
    """Tests for build_conversation_context function."""

    def test_basic_conversation(self):
        """Test building context from basic conversation."""
        messages = [
            {"role": "user", "content": "Xin chào"},
            {"role": "assistant", "content": "Chào bạn!"},
        ]
        context = build_conversation_context(messages)
        assert "Học sinh: Xin chào" in context
        assert "Gia sư: Chào bạn!" in context

    def test_max_messages_limit(self):
        """Test that max_messages limit works."""
        messages = [
            {"role": "user", "content": f"Message {i}"}
            for i in range(30)
        ]
        context = build_conversation_context(messages, max_messages=5)
        # Should only contain last 5 messages
        assert "Message 25" in context
        assert "Message 29" in context
        assert "Message 0" not in context

    def test_exclude_system_messages(self):
        """Test that system messages are excluded by default."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello"},
        ]
        context = build_conversation_context(messages)
        assert "helpful assistant" not in context
        assert "Học sinh: Hello" in context

    def test_include_system_messages(self):
        """Test including system messages."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        context = build_conversation_context(messages, include_system=True)
        assert "system: You are helpful" in context

    def test_empty_messages(self):
        """Test with empty messages list."""
        assert build_conversation_context([]) == ""


class TestExtractKbContext:
    """Tests for extract_kb_context function."""

    def test_basic_extraction(self):
        """Test basic KB context extraction."""
        kb_results = [
            {"content": "First result content"},
            {"content": "Second result content"},
        ]
        context = extract_kb_context(kb_results)
        assert "First result content" in context
        assert "Second result content" in context
        assert "---" in context  # Separator

    def test_text_field_fallback(self):
        """Test fallback to 'text' field."""
        kb_results = [
            {"text": "Text field content"},
        ]
        context = extract_kb_context(kb_results)
        assert "Text field content" in context

    def test_max_results_limit(self):
        """Test max_results limit."""
        kb_results = [
            {"content": f"Content {i}"}
            for i in range(10)
        ]
        context = extract_kb_context(kb_results, max_results=3)
        assert "Content 0" in context
        assert "Content 2" in context
        assert "Content 5" not in context

    def test_max_length_limit(self):
        """Test max_length limit."""
        kb_results = [
            {"content": "A" * 2000},
            {"content": "B" * 2000},
        ]
        context = extract_kb_context(kb_results, max_length=2500)
        # First result should be included
        assert "A" * 100 in context
        # Second result may be truncated or excluded
        assert len(context) <= 2600  # Allow some buffer for separators

    def test_empty_results(self):
        """Test with empty results."""
        assert extract_kb_context([]) == ""

    def test_skip_empty_content(self):
        """Test that empty content is skipped."""
        kb_results = [
            {"content": ""},
            {"content": "Valid content"},
        ]
        context = extract_kb_context(kb_results)
        assert "Valid content" in context


class TestFormatKbMetadata:
    """Tests for format_kb_metadata function."""

    def test_basic_metadata(self):
        """Test basic metadata formatting."""
        result = {"source": "Sách giáo khoa", "grade": 10}
        formatted = format_kb_metadata(result)
        assert "Nguồn: Sách giáo khoa" in formatted
        assert "Lớp: 10" in formatted

    def test_with_title(self):
        """Test with title instead of source."""
        result = {"title": "Bài học số 1"}
        formatted = format_kb_metadata(result)
        assert "Nguồn: Bài học số 1" in formatted

    def test_with_score(self):
        """Test including score."""
        result = {"source": "KB", "score": 0.85}
        formatted = format_kb_metadata(result, include_score=True)
        assert "Độ liên quan: 0.85" in formatted

    def test_without_score(self):
        """Test excluding score by default."""
        result = {"source": "KB", "score": 0.85}
        formatted = format_kb_metadata(result)
        assert "Độ liên quan" not in formatted

    def test_empty_result(self):
        """Test with empty result."""
        formatted = format_kb_metadata({})
        assert formatted == ""
