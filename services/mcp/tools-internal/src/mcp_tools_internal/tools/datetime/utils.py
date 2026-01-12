"""DateTime utilities."""

from datetime import datetime, timedelta
from typing import Optional
import pytz


def get_current_time(timezone: str = "Asia/Ho_Chi_Minh") -> datetime:
    """Get current time in timezone.

    Args:
        timezone: Timezone name

    Returns:
        Current datetime in timezone
    """
    tz = pytz.timezone(timezone)
    return datetime.now(tz)


def format_datetime(dt: datetime, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Format datetime to string.

    Args:
        dt: Datetime to format
        format_str: Format string

    Returns:
        Formatted string
    """
    return dt.strftime(format_str)


def parse_datetime(date_str: str, format_str: Optional[str] = None) -> datetime:
    """Parse datetime from string.

    Args:
        date_str: Date string
        format_str: Optional format string

    Returns:
        Parsed datetime
    """
    if format_str:
        return datetime.strptime(date_str, format_str)

    # Try common formats
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y",
        "%d-%m-%Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    raise ValueError(f"Could not parse date: {date_str}")


def get_relative_date(days: int, timezone: str = "Asia/Ho_Chi_Minh") -> datetime:
    """Get date relative to today.

    Args:
        days: Number of days (positive=future, negative=past)
        timezone: Timezone name

    Returns:
        Relative datetime
    """
    now = get_current_time(timezone)
    return now + timedelta(days=days)


def get_day_of_week(dt: Optional[datetime] = None, timezone: str = "Asia/Ho_Chi_Minh") -> str:
    """Get day of week name.

    Args:
        dt: Datetime (uses current if None)
        timezone: Timezone name

    Returns:
        Day name (e.g., "Monday")
    """
    if dt is None:
        dt = get_current_time(timezone)
    return dt.strftime("%A")


def get_week_number(dt: Optional[datetime] = None, timezone: str = "Asia/Ho_Chi_Minh") -> int:
    """Get week number of year.

    Args:
        dt: Datetime (uses current if None)
        timezone: Timezone name

    Returns:
        Week number (1-53)
    """
    if dt is None:
        dt = get_current_time(timezone)
    return dt.isocalendar()[1]


def calculate_date_diff(date1: datetime, date2: datetime) -> dict:
    """Calculate difference between dates.

    Args:
        date1: First date
        date2: Second date

    Returns:
        Dict with days, hours, minutes difference
    """
    diff = abs(date2 - date1)
    return {
        "days": diff.days,
        "hours": diff.seconds // 3600,
        "minutes": (diff.seconds % 3600) // 60,
        "total_seconds": int(diff.total_seconds()),
    }
