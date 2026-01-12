"""Prompts for Block agent."""

from agent_block.agent.prompts.react import (
    REACT_FORMAT_PROMPT,
    build_scratchpad,
    build_full_prompt,
)
from agent_block.agent.prompts.subject import (
    BLOCK_SYSTEM_PROMPT,
    BLOCK_GRADE_PROMPTS,
    COMMON_BLOCKS,
    get_grade_prompt,
    get_platform_guidance,
)

__all__ = [
    "REACT_FORMAT_PROMPT",
    "build_scratchpad",
    "build_full_prompt",
    "BLOCK_SYSTEM_PROMPT",
    "BLOCK_GRADE_PROMPTS",
    "COMMON_BLOCKS",
    "get_grade_prompt",
    "get_platform_guidance",
]
