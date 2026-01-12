"""Prompts for TTNT agent."""

from agent_ttnt.agent.prompts.react import (
    REACT_FORMAT_PROMPT,
    build_scratchpad,
    build_full_prompt,
)
from agent_ttnt.agent.prompts.subject import (
    TTNT_SYSTEM_PROMPT,
    TTNT_GRADE_PROMPTS,
    get_grade_prompt,
)

__all__ = [
    "REACT_FORMAT_PROMPT",
    "build_scratchpad",
    "build_full_prompt",
    "TTNT_SYSTEM_PROMPT",
    "TTNT_GRADE_PROMPTS",
    "get_grade_prompt",
]
