"""Music Tool Definitions for MCP."""
from typing import List, Dict, Any


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Get music tool definitions for MCP registration."""
    return [
        {
            "name": "find_music",
            "description": "Search for songs by name using fuzzy matching. Returns song info and media URL for playback.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "song_name": {
                        "type": "string",
                        "description": "Song name to search for"
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Minimum match score (0-100)",
                        "minimum": 0,
                        "maximum": 100,
                        "default": 70
                    }
                },
                "required": ["song_name"]
            }
        }
    ]
