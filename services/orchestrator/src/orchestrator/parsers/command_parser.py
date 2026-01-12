"""
CommandParser - Intercepts slash commands before agent routing.

Commands:
- /thuchanh <lesson> - Practice data
- /lythuyet <lesson> - Theory PDF
- /baigiang <lesson> - SCORM lesson
"""
import re
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class CommandParseResult:
    """Result of parsing a command."""
    is_command: bool
    command_type: Optional[str] = None
    lesson_num: Optional[int] = None
    class_num: Optional[int] = None
    error_message: Optional[str] = None


class CommandParser:
    """Parser for slash commands."""

    # Valid commands
    VALID_COMMANDS = {"thuchanh", "lythuyet", "baigiang"}

    # Command pattern: /command lesson_num (optional class_num)
    COMMAND_PATTERN = re.compile(
        r'^/(\w+)\s+(\d+)(?:\s+(\d+))?$',
        re.IGNORECASE
    )

    # Error messages in Vietnamese
    INVALID_COMMAND_MSG = (
        "Lệnh không hợp lệ. Các lệnh được hỗ trợ:\n"
        "- /thuchanh <số bài>\n"
        "- /lythuyet <số bài>\n"
        "- /baigiang <số bài>"
    )

    INVALID_SYNTAX_MSG = (
        "Cú pháp không đúng. Vui lòng sử dụng:\n"
        "/{command} <số bài>\n"
        "Ví dụ: /thuchanh 5"
    )

    def parse(self, query: str, class_name: int = 10) -> CommandParseResult:
        """
        Parse a query for slash commands.

        Args:
            query: User query string
            class_name: Default class number from context

        Returns:
            CommandParseResult with parsing results
        """
        # Check if starts with /
        query = query.strip()
        if not query.startswith('/'):
            return CommandParseResult(is_command=False)

        # Try to match command pattern
        match = self.COMMAND_PATTERN.match(query)

        if not match:
            # Check if it's a command but with wrong syntax
            if query.startswith('/'):
                parts = query.split()
                if len(parts) >= 1:
                    cmd = parts[0][1:].lower()  # Remove /
                    if cmd in self.VALID_COMMANDS:
                        return CommandParseResult(
                            is_command=True,
                            error_message=self.INVALID_SYNTAX_MSG.format(command=cmd)
                        )
                    else:
                        return CommandParseResult(
                            is_command=True,
                            error_message=self.INVALID_COMMAND_MSG
                        )
            return CommandParseResult(is_command=False)

        # Extract parts
        command = match.group(1).lower()
        lesson_num = int(match.group(2))
        class_num = int(match.group(3)) if match.group(3) else class_name

        # Validate command
        if command not in self.VALID_COMMANDS:
            return CommandParseResult(
                is_command=True,
                error_message=self.INVALID_COMMAND_MSG
            )

        # Validate class number (1-12)
        if class_num < 1 or class_num > 12:
            return CommandParseResult(
                is_command=True,
                error_message=f"Lớp phải từ 1 đến 12. Bạn đã nhập: {class_num}"
            )

        logger.info(f"Parsed command: {command}, lesson: {lesson_num}, class: {class_num}")

        return CommandParseResult(
            is_command=True,
            command_type=command,
            lesson_num=lesson_num,
            class_num=class_num
        )

    def get_tool_for_command(self, command_type: str) -> str:
        """
        Get the MCP tool name for a command type.

        Args:
            command_type: The command type (thuchanh, lythuyet, baigiang)

        Returns:
            Tool name to call
        """
        tool_mapping = {
            "thuchanh": "get_practice_data",
            "lythuyet": "get_pdf_url",
            "baigiang": "get_scorm_lesson",
        }
        return tool_mapping.get(command_type, "")
