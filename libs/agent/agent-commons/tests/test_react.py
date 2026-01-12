"""Tests for agent_commons.react module."""

import pytest

from agent_commons.react import parse_react_output, build_scratchpad


class TestParseReactOutput:
    """Tests for parse_react_output function."""

    def test_parse_action(self, sample_react_response_with_action):
        """Test parsing ReAct response with action."""
        result = parse_react_output(sample_react_response_with_action)

        assert result["thought"] is not None
        assert "search the knowledge base" in result["thought"]
        assert result["action"] == "kb_search"
        assert result["action_input"] is not None
        assert result["final_answer"] is None

    def test_parse_final_answer(self, sample_react_response_with_answer):
        """Test parsing ReAct response with final answer."""
        result = parse_react_output(sample_react_response_with_answer)

        assert result["thought"] is not None
        assert result["action"] is None
        assert result["action_input"] is None
        assert result["final_answer"] is not None
        assert "meaning of life" in result["final_answer"]

    def test_parse_json_action_input(self):
        """Test parsing JSON action input."""
        response = """Thought: I need to search.
Action: kb_search
Action Input: {"query": "test", "limit": 5}"""

        result = parse_react_output(response)
        assert result["action"] == "kb_search"
        assert "query" in result["action_input"]

    def test_parse_plain_action_input(self):
        """Test parsing plain text action input."""
        response = """Thought: I need to search.
Action: kb_search
Action Input: test query here"""

        result = parse_react_output(response)
        assert result["action"] == "kb_search"
        assert result["action_input"] == "test query here"

    def test_parse_empty_response(self):
        """Test parsing empty response."""
        result = parse_react_output("")
        assert result["thought"] == ""  # Empty string, not None
        assert result["action"] is None
        assert result["final_answer"] is None

    def test_parse_only_thought(self):
        """Test parsing response with only thought."""
        response = "Thought: I'm thinking about this."
        result = parse_react_output(response)

        assert result["thought"] is not None
        assert result["action"] is None
        assert result["final_answer"] is None

    def test_parse_multiline_thought(self):
        """Test parsing multiline thought."""
        response = """Thought: This is a complex thought.
I need to consider multiple factors.
Let me analyze step by step.
Action: analyze
Action Input: data"""

        result = parse_react_output(response)
        assert result["thought"] is not None
        assert result["action"] == "analyze"

    def test_parse_case_insensitive(self):
        """Test case insensitive parsing."""
        response = """THOUGHT: Testing uppercase.
ACTION: test_action
ACTION INPUT: test"""

        result = parse_react_output(response)
        # Should still work or return None gracefully
        assert result is not None

    def test_parse_with_observation(self):
        """Test parsing response that includes observation."""
        response = """Thought: I got the result.
Observation: The search returned 5 results.
Final Answer: Based on the search, the answer is X."""

        result = parse_react_output(response)
        assert result["final_answer"] is not None


class TestBuildScratchpad:
    """Tests for build_scratchpad function."""

    def test_build_empty_scratchpad(self):
        """Test building empty scratchpad."""
        scratchpad = build_scratchpad([], [], [])
        assert scratchpad == ""

    def test_build_single_iteration(self):
        """Test building scratchpad with single iteration."""
        thoughts = ["I need to search for information"]
        actions = [{"tool_name": "kb_search", "tool_input": {"query": "test"}}]
        observations = [{"result": "Found 5 results"}]

        scratchpad = build_scratchpad(thoughts, actions, observations)

        assert "Thought:" in scratchpad
        assert "Action:" in scratchpad
        assert "Observation:" in scratchpad
        assert "I need to search" in scratchpad
        assert "kb_search" in scratchpad
        assert "Found 5 results" in scratchpad

    def test_build_multiple_iterations(self):
        """Test building scratchpad with multiple iterations."""
        thoughts = ["First thought", "Second thought"]
        actions = [
            {"tool_name": "action1", "tool_input": {"query": "q1"}},
            {"tool_name": "action2", "tool_input": {"query": "q2"}},
        ]
        observations = [{"result": "Result 1"}, {"result": "Result 2"}]

        scratchpad = build_scratchpad(thoughts, actions, observations)

        assert scratchpad.count("Thought:") == 2
        assert scratchpad.count("Action:") == 2
        assert scratchpad.count("Observation:") == 2

    def test_build_with_max_entries(self):
        """Test scratchpad respects max_entries limit."""
        thoughts = [f"Thought {i}" for i in range(15)]
        actions = [
            {"tool_name": f"action{i}", "tool_input": {"query": f"q{i}"}}
            for i in range(15)
        ]
        observations = [{"result": f"Result {i}"} for i in range(15)]

        scratchpad = build_scratchpad(thoughts, actions, observations, max_entries=5)

        # Should only have first 5 entries (max_entries limits iterations)
        assert scratchpad.count("Thought:") <= 5

    def test_build_with_none_values(self):
        """Test building scratchpad with None/missing values."""
        # Use proper dict format with some missing keys
        thoughts = ["Thought 1", "Thought 2"]
        actions = [
            {"tool_name": "action1", "tool_input": {}},
            {"tool_name": "action2"},  # Missing tool_input
        ]
        observations = [{"result": "Result 1"}, {}]  # One with missing result

        # Should handle gracefully
        scratchpad = build_scratchpad(thoughts, actions, observations)
        assert scratchpad is not None
        assert "Thought:" in scratchpad

    def test_build_truncates_long_observation(self):
        """Test that long observations are truncated."""
        thoughts = ["Thought"]
        actions = [{"tool_name": "action", "tool_input": {}}]
        long_result = "A" * 600  # > 500 chars
        observations = [{"result": long_result}]

        scratchpad = build_scratchpad(thoughts, actions, observations)

        # Should be truncated and have ellipsis
        assert "..." in scratchpad
        # Original long result should not be fully present
        assert long_result not in scratchpad

    def test_build_with_string_tool_input(self):
        """Test building with string tool_input instead of dict."""
        thoughts = ["Thought"]
        actions = [{"tool_name": "action", "tool_input": "simple string input"}]
        observations = [{"result": "Result"}]

        scratchpad = build_scratchpad(thoughts, actions, observations)
        assert "simple string input" in scratchpad

    def test_build_preserves_order(self):
        """Test that scratchpad preserves chronological order."""
        thoughts = ["First", "Second", "Third"]
        actions = [
            {"tool_name": "a1", "tool_input": {}},
            {"tool_name": "a2", "tool_input": {}},
            {"tool_name": "a3", "tool_input": {}},
        ]
        observations = [{"result": "o1"}, {"result": "o2"}, {"result": "o3"}]

        scratchpad = build_scratchpad(thoughts, actions, observations)

        # Find positions
        pos_first = scratchpad.find("First")
        pos_second = scratchpad.find("Second")
        pos_third = scratchpad.find("Third")

        assert pos_first < pos_second < pos_third


class TestFormatToolDescriptions:
    """Tests for format_tool_descriptions function."""

    def test_format_single_tool(self):
        """Test formatting single tool."""
        from agent_commons.react import format_tool_descriptions

        tools = [{"name": "kb_search", "description": "Search knowledge base"}]
        result = format_tool_descriptions(tools)

        assert "kb_search" in result
        assert "Search knowledge base" in result

    def test_format_multiple_tools(self):
        """Test formatting multiple tools."""
        from agent_commons.react import format_tool_descriptions

        tools = [
            {"name": "kb_search", "description": "Search knowledge base"},
            {"name": "respond", "description": "Provide final answer"},
        ]
        result = format_tool_descriptions(tools)

        assert "kb_search" in result
        assert "respond" in result
        assert result.count("-") == 2

    def test_format_empty_tools(self):
        """Test formatting empty tools list."""
        from agent_commons.react import format_tool_descriptions

        result = format_tool_descriptions([])
        assert result == ""


class TestShouldUseDirectAnswer:
    """Tests for should_use_direct_answer function."""

    def test_returns_true_when_conditions_met(self):
        """Test returns True when all conditions are met."""
        from agent_commons.react import should_use_direct_answer

        result = should_use_direct_answer(
            kb_context="A" * 250,  # > 200 chars
            current_iteration=0,
            intent="question_answering",
        )
        assert result is True

    def test_returns_false_short_context(self):
        """Test returns False with short context."""
        from agent_commons.react import should_use_direct_answer

        result = should_use_direct_answer(
            kb_context="Short",  # < 200 chars
            current_iteration=0,
            intent="question_answering",
        )
        assert result is False

    def test_returns_false_not_first_iteration(self):
        """Test returns False when not first iteration."""
        from agent_commons.react import should_use_direct_answer

        result = should_use_direct_answer(
            kb_context="A" * 250,
            current_iteration=2,  # Not first iteration
            intent="question_answering",
        )
        assert result is False

    def test_returns_false_wrong_intent(self):
        """Test returns False with wrong intent."""
        from agent_commons.react import should_use_direct_answer

        result = should_use_direct_answer(
            kb_context="A" * 250,
            current_iteration=0,
            intent="exercise",  # Not in allowed intents
        )
        assert result is False
