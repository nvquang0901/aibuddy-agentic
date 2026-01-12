"""Vision Tool Definitions for MCP."""
from typing import List, Dict, Any


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Get vision tool definitions for MCP registration."""
    return [
        {
            "name": "vision_analyze",
            "description": "Analyze images using GPT-4o Vision. Supports diagrams, screenshots, handwritten text, and educational content.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "images": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Base64-encoded images or URLs (max 5)",
                        "maxItems": 5
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Question or instruction about the images"
                    },
                    "detail": {
                        "type": "string",
                        "enum": ["low", "high", "auto"],
                        "default": "auto",
                        "description": "Detail level for image analysis"
                    }
                },
                "required": ["images", "prompt"]
            }
        }
    ]
