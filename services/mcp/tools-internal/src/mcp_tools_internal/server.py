"""
MCP Tools Internal - FastMCP Server
DateTime and utility tools using official MCP SDK 1.25.0
"""

from datetime import datetime, timedelta
from typing import Optional, List
import pytz
import structlog

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .tools.config import ToolsConfig

logger = structlog.get_logger(__name__)

# Load configuration
_config: Optional[ToolsConfig] = None


def get_config() -> ToolsConfig:
    """Get or create global config instance."""
    global _config
    if _config is None:
        _config = ToolsConfig()
    return _config


# Create FastMCP server - disable DNS rebinding protection for Docker internal network
mcp = FastMCP(
    "mcp-tools-internal",
    host="0.0.0.0",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


# ============================================
# DateTime Utilities
# ============================================

# Allowed date formats (whitelist)
ALLOWED_DATE_FORMATS: List[str] = [
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S%z",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%Y%m%d",
    "%d/%m/%Y %H:%M:%S",
]


def get_timezone(timezone_str: Optional[str] = None) -> pytz.timezone:
    """
    Get timezone with validation and fallback.

    Args:
        timezone_str: Timezone string (uses config default if None)

    Returns:
        pytz timezone object
    """
    config = get_config()
    tz_str = timezone_str or config.default_timezone

    try:
        return pytz.timezone(tz_str)
    except Exception as e:
        logger.warning(
            "invalid_timezone",
            timezone=tz_str,
            error=str(e),
            fallback="UTC"
        )
        return pytz.UTC


def get_current_time(timezone: Optional[str] = None) -> datetime:
    """Get current time in timezone."""
    tz = get_timezone(timezone)
    return datetime.now(tz)


def format_datetime(dt: datetime, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Format datetime to string."""
    return dt.strftime(format_str)


def validate_date_input(date_str: str, format_str: Optional[str] = None) -> None:
    """
    Validate date input string.

    Args:
        date_str: Date string to validate
        format_str: Optional format string to validate

    Raises:
        ValueError: If input is invalid
    """
    config = get_config()

    # Check input length
    if len(date_str) > config.max_date_input_length:
        raise ValueError(
            f"Date string too long: max {config.max_date_input_length} characters"
        )

    # Warn if using non-standard format
    if format_str and format_str not in ALLOWED_DATE_FORMATS:
        logger.warning(
            "non_standard_date_format",
            format=format_str,
            message="Using non-standard date format"
        )


def parse_datetime(date_str: str, format_str: Optional[str] = None) -> datetime:
    """
    Parse datetime from string with validation.

    Args:
        date_str: Date string to parse
        format_str: Optional format string

    Returns:
        Parsed datetime object

    Raises:
        ValueError: If parsing fails or input is invalid
    """
    # Validate input first
    validate_date_input(date_str, format_str)

    if format_str:
        return datetime.strptime(date_str, format_str)

    # Try standard formats
    for fmt in ALLOWED_DATE_FORMATS:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    raise ValueError(f"Could not parse date: {date_str}")


# ============================================
# MCP Tools
# ============================================

@mcp.tool()
async def datetime_now(
    timezone: Optional[str] = None,
    format: str = "%Y-%m-%d %H:%M:%S"
) -> dict:
    """
    Get current date and time.

    Args:
        timezone: Timezone name (default: Asia/Ho_Chi_Minh from config)
        format: Output format string (default: %Y-%m-%d %H:%M:%S)

    Returns:
        Current datetime information including formatted string, timestamp, and ISO format
    """
    config = get_config()
    tz_name = timezone or config.default_timezone
    tz = get_timezone(tz_name)
    dt = datetime.now(tz)

    return {
        "datetime": dt.strftime(format),
        "timezone": tz_name,
        "timestamp": int(dt.timestamp()),
        "iso": dt.isoformat(),
        "year": dt.year,
        "month": dt.month,
        "day": dt.day,
        "hour": dt.hour,
        "minute": dt.minute,
        "second": dt.second,
        "weekday": dt.strftime("%A"),
    }


@mcp.tool()
async def datetime_format(
    date: str,
    format: str = "%Y-%m-%d %H:%M:%S",
    input_format: Optional[str] = None
) -> str:
    """
    Format a date string to a different format.

    Args:
        date: Date string to format
        format: Output format string
        input_format: Optional input format (auto-detected if not provided)

    Returns:
        Formatted date string
    """
    dt = parse_datetime(date, input_format)
    return format_datetime(dt, format)


@mcp.tool()
async def datetime_parse(date: str) -> dict:
    """
    Parse a date string and extract components.

    Args:
        date: Date string to parse

    Returns:
        Dict with year, month, day, hour, minute, second, weekday
    """
    dt = parse_datetime(date)
    return {
        "year": dt.year,
        "month": dt.month,
        "day": dt.day,
        "hour": dt.hour,
        "minute": dt.minute,
        "second": dt.second,
        "weekday": dt.strftime("%A"),
        "iso": dt.isoformat(),
    }


@mcp.tool()
async def datetime_relative(
    days: int = 0,
    timezone: Optional[str] = None,
    format: str = "%Y-%m-%d"
) -> dict:
    """
    Get a date relative to today.

    Args:
        days: Number of days offset (positive=future, negative=past)
        timezone: Timezone name (default from config)
        format: Output format string

    Returns:
        Relative date information
    """
    tz = get_timezone(timezone)
    now = datetime.now(tz)
    target = now + timedelta(days=days)

    return {
        "date": target.strftime(format),
        "iso": target.isoformat(),
        "days_from_now": days,
        "weekday": target.strftime("%A"),
    }


@mcp.tool()
async def datetime_diff(date1: str, date2: str) -> dict:
    """
    Calculate the difference between two dates.

    Args:
        date1: First date string
        date2: Second date string

    Returns:
        Difference in days, hours, minutes, and total seconds
    """
    dt1 = parse_datetime(date1)
    dt2 = parse_datetime(date2)
    diff = abs(dt2 - dt1)

    return {
        "days": diff.days,
        "hours": diff.seconds // 3600,
        "minutes": (diff.seconds % 3600) // 60,
        "seconds": diff.seconds % 60,
        "total_seconds": int(diff.total_seconds()),
        "is_future": dt2 > dt1,
    }


@mcp.tool()
async def datetime_day_of_week(
    date: Optional[str] = None,
    timezone: Optional[str] = None
) -> dict:
    """
    Get the day of week for a date.

    Args:
        date: Date string (uses current date if not provided)
        timezone: Timezone name (default from config)

    Returns:
        Day of week information
    """
    if date:
        dt = parse_datetime(date)
    else:
        tz = get_timezone(timezone)
        dt = datetime.now(tz)

    return {
        "day_name": dt.strftime("%A"),
        "day_number": dt.weekday(),  # 0=Monday, 6=Sunday
        "date": dt.strftime("%Y-%m-%d"),
    }


@mcp.tool()
async def datetime_week_number(
    date: Optional[str] = None,
    timezone: Optional[str] = None
) -> dict:
    """
    Get the week number for a date.

    Args:
        date: Date string (uses current date if not provided)
        timezone: Timezone name (default from config)

    Returns:
        Week number information
    """
    if date:
        dt = parse_datetime(date)
    else:
        tz = get_timezone(timezone)
        dt = datetime.now(tz)

    iso_calendar = dt.isocalendar()

    return {
        "week_number": iso_calendar[1],
        "year": iso_calendar[0],
        "day_of_week": iso_calendar[2],
        "date": dt.strftime("%Y-%m-%d"),
    }


# ============================================
# Server Entry Point
# ============================================

from contextlib import asynccontextmanager
from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware


async def health_check(request):
    """Health check endpoint."""
    return JSONResponse({"status": "healthy", "service": "mcp-tools-internal"})


@asynccontextmanager
async def lifespan(app):
    """Lifespan context manager for MCP session manager."""
    async with mcp.session_manager.run():
        logger.info("MCP Tools Internal server started")
        yield
        logger.info("MCP Tools Internal server stopping")


# Create ASGI app with health endpoint and lifespan
def create_app() -> Starlette:
    """Create the Starlette ASGI app with configured middleware."""
    config = get_config()

    # Parse allowed hosts from config
    if config.allowed_hosts == "*":
        allowed_hosts = ["*"]
    else:
        allowed_hosts = [h.strip() for h in config.allowed_hosts.split(",") if h.strip()]

    _mcp_app = mcp.streamable_http_app()
    return Starlette(
        routes=[
            Route("/health", health_check),
            Mount("/", app=_mcp_app),
        ],
        lifespan=lifespan,
        middleware=[
            Middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts),
        ],
    )


app = create_app()


def main():
    """Run the MCP server."""
    import uvicorn

    logger.info("Starting MCP Tools Internal server")
    uvicorn.run(app, host="0.0.0.0", port=8002)


if __name__ == "__main__":
    main()
