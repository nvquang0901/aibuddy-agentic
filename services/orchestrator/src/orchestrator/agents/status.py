"""Agent status data classes."""

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class AgentStatus:
    """Status of an agent."""

    name: str
    url: str
    healthy: bool = False
    metadata: Dict = field(default_factory=dict)
    error: Optional[str] = None
