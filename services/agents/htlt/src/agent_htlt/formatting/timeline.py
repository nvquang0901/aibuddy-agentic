"""Timeline formatting for HTLT agent.

Formats historical events in a clear timeline structure.
"""

import re
from typing import List, Tuple, Optional


def format_timeline_response(text: str, format_type: str = "year_event") -> str:
    """Format response with timeline structure.

    Args:
        text: Response text
        format_type: Timeline format ("year_event", "detailed", "compact")

    Returns:
        Formatted text with timeline structure
    """
    if format_type == "year_event":
        return _format_year_event_timeline(text)
    elif format_type == "detailed":
        return _format_detailed_timeline(text)
    elif format_type == "compact":
        return _format_compact_timeline(text)
    else:
        return text


def _format_year_event_timeline(text: str) -> str:
    """Format as 'Year - Event' timeline.

    Example:
    - **1945** - Cách mạng Tháng Tám
    - **1954** - Chiến thắng Điện Biên Phủ

    Args:
        text: Input text

    Returns:
        Formatted timeline
    """
    # Extract year-event pairs
    events = _extract_timeline_events(text)

    if not events:
        return text

    # Check if already formatted
    if "**" in text and any(str(year) in text for year, _ in events):
        # Already has some formatting, preserve it
        return text

    # Build timeline
    timeline_parts = []
    non_timeline_parts = []

    # Split text into sentences
    sentences = re.split(r'[.!?]\s+', text)

    for sentence in sentences:
        # Check if sentence contains a year
        year_match = re.search(r'\b(1\d{3}|20\d{2})\b', sentence)
        if year_match:
            year = year_match.group(1)
            # Extract event description
            event = sentence.strip()
            timeline_parts.append(f"- **{year}**: {event}")
        else:
            non_timeline_parts.append(sentence)

    # Combine
    result = []
    if non_timeline_parts:
        intro = '. '.join(non_timeline_parts[:2])
        if intro:
            result.append(intro + ".\n")

    if timeline_parts:
        result.append("\n".join(timeline_parts))

    if len(non_timeline_parts) > 2:
        conclusion = '. '.join(non_timeline_parts[2:])
        if conclusion:
            result.append("\n\n" + conclusion + ".")

    return ''.join(result) if result else text


def _format_detailed_timeline(text: str) -> str:
    """Format as detailed timeline with sections.

    Args:
        text: Input text

    Returns:
        Formatted timeline
    """
    events = _extract_timeline_events(text)

    if not events:
        return text

    # Group by period
    periods = _group_by_period(events)

    # Build detailed timeline
    parts = []
    for period_name, period_events in periods.items():
        parts.append(f"\n### {period_name}\n")
        for year, event in period_events:
            parts.append(f"- **Năm {year}**: {event}")

    return '\n'.join(parts) if parts else text


def _format_compact_timeline(text: str) -> str:
    """Format as compact timeline.

    Args:
        text: Input text

    Returns:
        Compact timeline
    """
    events = _extract_timeline_events(text)

    if not events:
        return text

    # Sort by year
    events.sort(key=lambda x: x[0])

    # Build compact timeline
    parts = []
    for year, event in events:
        # Shorten event description
        short_event = event[:100] + "..." if len(event) > 100 else event
        parts.append(f"{year}: {short_event}")

    return '\n'.join(parts) if parts else text


def _extract_timeline_events(text: str) -> List[Tuple[str, str]]:
    """Extract year-event pairs from text.

    Args:
        text: Input text

    Returns:
        List of (year, event) tuples
    """
    events = []

    # Pattern: year followed by event description
    # Look for sentences containing years
    sentences = re.split(r'[.!?]\s+', text)

    for sentence in sentences:
        # Find year in sentence
        year_match = re.search(r'\b(1\d{3}|20\d{2})\b', sentence)
        if year_match:
            year = year_match.group(1)
            # Use the whole sentence as event description
            event = sentence.strip()
            # Remove the year from the event description
            event = re.sub(r'\b' + year + r'\b[:\-\s]*', '', event).strip()
            if event:
                events.append((year, event))

    return events


def _group_by_period(events: List[Tuple[str, str]]) -> dict:
    """Group events by historical period.

    Args:
        events: List of (year, event) tuples

    Returns:
        Dict of period_name -> events
    """
    periods = {
        "Thời kỳ cổ đại (Trước 1000)": [],
        "Thời kỳ trung đại (1000-1858)": [],
        "Thời kỳ cận đại (1858-1945)": [],
        "Thời kỳ hiện đại (1945-1975)": [],
        "Thời kỳ đương đại (Sau 1975)": [],
    }

    for year, event in events:
        year_int = int(year)
        if year_int < 1000:
            periods["Thời kỳ cổ đại (Trước 1000)"].append((year, event))
        elif year_int < 1858:
            periods["Thời kỳ trung đại (1000-1858)"].append((year, event))
        elif year_int < 1945:
            periods["Thời kỳ cận đại (1858-1945)"].append((year, event))
        elif year_int < 1975:
            periods["Thời kỳ hiện đại (1945-1975)"].append((year, event))
        else:
            periods["Thời kỳ đương đại (Sau 1975)"].append((year, event))

    # Remove empty periods
    return {k: v for k, v in periods.items() if v}


def format_date(date_str: str) -> str:
    """Format date string (Vietnamese style).

    Args:
        date_str: Date string (e.g., "02/09/1945")

    Returns:
        Formatted date (e.g., "ngày 02 tháng 09 năm 1945")
    """
    # Pattern: DD/MM/YYYY or DD-MM-YYYY
    match = re.match(r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})', date_str)
    if match:
        day, month, year = match.groups()
        return f"ngày {day} tháng {month} năm {year}"
    return date_str


def detect_timeline_structure(text: str) -> Optional[str]:
    """Detect if text has timeline structure.

    Args:
        text: Input text

    Returns:
        Timeline type or None
    """
    # Check for year patterns
    year_pattern = r'\b(1\d{3}|20\d{2})\b'
    years = re.findall(year_pattern, text)

    if len(years) >= 3:
        # Check if already formatted
        if "**" in text and "-" in text:
            return "formatted"
        else:
            return "needs_formatting"

    return None
