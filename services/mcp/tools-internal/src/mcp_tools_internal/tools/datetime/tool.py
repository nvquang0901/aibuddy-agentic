"""DateTime tool implementation."""

from typing import Dict, Any

from mcp_tools_internal.tools.base import Tool, ToolOutput
from mcp_tools_internal.tools.datetime import utils


class DateTimeTool(Tool):
    """Tool for date and time operations."""

    def __init__(self, default_timezone: str = "Asia/Ho_Chi_Minh"):
        """Initialize datetime tool.

        Args:
            default_timezone: Default timezone
        """
        self._timezone = default_timezone

    @property
    def name(self) -> str:
        return "datetime"

    @property
    def description(self) -> str:
        return "Get current date/time, parse dates, calculate date differences, and more."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["now", "format", "parse", "relative", "diff", "day_of_week", "week_number"],
                    "description": "Action to perform"
                },
                "timezone": {
                    "type": "string",
                    "description": "Timezone (default: Asia/Ho_Chi_Minh)"
                },
                "format": {
                    "type": "string",
                    "description": "Date format string"
                },
                "date": {
                    "type": "string",
                    "description": "Date string to parse"
                },
                "days": {
                    "type": "integer",
                    "description": "Days offset for relative date"
                },
                "date1": {
                    "type": "string",
                    "description": "First date for diff calculation"
                },
                "date2": {
                    "type": "string",
                    "description": "Second date for diff calculation"
                },
            },
            "required": ["action"]
        }

    async def execute(self, arguments: Dict[str, Any]) -> ToolOutput:
        """Execute datetime operation.

        Args:
            arguments: Tool arguments

        Returns:
            ToolOutput with result
        """
        action = arguments.get("action", "now")
        timezone = arguments.get("timezone", self._timezone)

        try:
            if action == "now":
                dt = utils.get_current_time(timezone)
                format_str = arguments.get("format", "%Y-%m-%d %H:%M:%S")
                result = {
                    "datetime": utils.format_datetime(dt, format_str),
                    "timezone": timezone,
                    "timestamp": int(dt.timestamp()),
                }
                return ToolOutput.success(str(result))

            elif action == "format":
                date_str = arguments.get("date")
                if not date_str:
                    return ToolOutput.error("Missing 'date' parameter")
                dt = utils.parse_datetime(date_str)
                format_str = arguments.get("format", "%Y-%m-%d %H:%M:%S")
                return ToolOutput.success(utils.format_datetime(dt, format_str))

            elif action == "parse":
                date_str = arguments.get("date")
                if not date_str:
                    return ToolOutput.error("Missing 'date' parameter")
                dt = utils.parse_datetime(date_str)
                result = {
                    "year": dt.year,
                    "month": dt.month,
                    "day": dt.day,
                    "hour": dt.hour,
                    "minute": dt.minute,
                    "second": dt.second,
                    "weekday": dt.strftime("%A"),
                }
                return ToolOutput.success(str(result))

            elif action == "relative":
                days = arguments.get("days", 0)
                dt = utils.get_relative_date(days, timezone)
                format_str = arguments.get("format", "%Y-%m-%d")
                return ToolOutput.success(utils.format_datetime(dt, format_str))

            elif action == "diff":
                date1_str = arguments.get("date1")
                date2_str = arguments.get("date2")
                if not date1_str or not date2_str:
                    return ToolOutput.error("Missing 'date1' or 'date2' parameter")
                dt1 = utils.parse_datetime(date1_str)
                dt2 = utils.parse_datetime(date2_str)
                diff = utils.calculate_date_diff(dt1, dt2)
                return ToolOutput.success(str(diff))

            elif action == "day_of_week":
                date_str = arguments.get("date")
                if date_str:
                    dt = utils.parse_datetime(date_str)
                else:
                    dt = None
                return ToolOutput.success(utils.get_day_of_week(dt, timezone))

            elif action == "week_number":
                date_str = arguments.get("date")
                if date_str:
                    dt = utils.parse_datetime(date_str)
                else:
                    dt = None
                return ToolOutput.success(str(utils.get_week_number(dt, timezone)))

            else:
                return ToolOutput.error(f"Unknown action: {action}")

        except Exception as e:
            return ToolOutput.error(str(e))
