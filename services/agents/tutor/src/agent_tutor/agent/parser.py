"""ReAct output parser."""

import re
import json
import logging
from typing import Optional, Tuple, Dict, Any

logger = logging.getLogger(__name__)


class ParseResult:
    """Result from parsing LLM output."""

    def __init__(
        self,
        thought: str = "",
        action: str = "",
        action_input: Any = None,
        is_final: bool = False,
        raw_output: str = "",
        error: Optional[str] = None,
    ):
        self.thought = thought
        self.action = action
        self.action_input = action_input
        self.is_final = is_final
        self.raw_output = raw_output
        self.error = error


class ReActOutputParser:
    """Parse ReAct format from LLM output."""

    # Regex patterns
    THOUGHT_PATTERN = re.compile(
        r"Thought:\s*(.+?)(?=Action:|$)",
        re.IGNORECASE | re.DOTALL
    )
    ACTION_PATTERN = re.compile(
        r"Action:\s*(.+?)(?=Action Input:|$)",
        re.IGNORECASE | re.DOTALL
    )
    ACTION_INPUT_PATTERN = re.compile(
        r"Action Input:\s*(.+?)(?=Thought:|Observation:|$)",
        re.IGNORECASE | re.DOTALL
    )
    FINAL_ANSWER_PATTERN = re.compile(
        r"Final Answer:\s*(.+)",
        re.IGNORECASE | re.DOTALL
    )

    def parse(self, output: str) -> ParseResult:
        """Parse LLM output into structured result.

        Args:
            output: Raw LLM output

        Returns:
            ParseResult with extracted components
        """
        if not output:
            return ParseResult(error="Empty output")

        # Check for final answer first
        final_match = self.FINAL_ANSWER_PATTERN.search(output)
        if final_match:
            return ParseResult(
                thought="Providing final answer",
                action="respond",
                action_input=final_match.group(1).strip(),
                is_final=True,
                raw_output=output,
            )

        # Extract thought
        thought = ""
        thought_match = self.THOUGHT_PATTERN.search(output)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Extract action
        action = ""
        action_match = self.ACTION_PATTERN.search(output)
        if action_match:
            action = action_match.group(1).strip()

        # Check if action is "respond"
        is_final = action.lower() == "respond"

        # Extract action input
        action_input = None
        input_match = self.ACTION_INPUT_PATTERN.search(output)
        if input_match:
            raw_input = input_match.group(1).strip()
            action_input = self._parse_action_input(raw_input)

        # Validate
        if not thought and not action:
            # Try to extract any useful content
            return ParseResult(
                thought=output.strip()[:200],
                action="respond",
                action_input=output.strip(),
                is_final=True,
                raw_output=output,
                error="Could not parse ReAct format, using raw output",
            )

        return ParseResult(
            thought=thought,
            action=action,
            action_input=action_input,
            is_final=is_final,
            raw_output=output,
        )

    def _parse_action_input(self, raw_input: str) -> Any:
        """Parse action input, attempting JSON parsing.

        Args:
            raw_input: Raw action input string

        Returns:
            Parsed input (dict if JSON, string otherwise)
        """
        # Try JSON parsing
        try:
            # Handle common JSON-like patterns
            cleaned = raw_input.strip()

            # Remove markdown code blocks
            if cleaned.startswith("```"):
                cleaned = re.sub(r"```\w*\n?", "", cleaned).strip()

            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from text
        json_match = re.search(r'\{[^{}]+\}', raw_input)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # Return as string
        return raw_input.strip()

    def is_final_answer(self, output: str) -> bool:
        """Check if output contains final answer.

        Args:
            output: LLM output

        Returns:
            True if final answer detected
        """
        # Check explicit final answer
        if self.FINAL_ANSWER_PATTERN.search(output):
            return True

        # Check Action: respond
        action_match = self.ACTION_PATTERN.search(output)
        if action_match:
            action = action_match.group(1).strip().lower()
            return action == "respond"

        return False

    def extract_tool_call(self, output: str) -> Optional[Tuple[str, Dict]]:
        """Extract tool call from output.

        Args:
            output: LLM output

        Returns:
            Tuple of (tool_name, arguments) or None
        """
        result = self.parse(output)

        if result.is_final or not result.action:
            return None

        # Skip "respond" action
        if result.action.lower() == "respond":
            return None

        arguments = result.action_input
        if isinstance(arguments, str):
            arguments = {"input": arguments}
        elif arguments is None:
            arguments = {}

        return (result.action, arguments)
