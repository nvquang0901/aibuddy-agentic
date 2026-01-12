"""Prompt utilities for AI Buddy agents.

This module provides standardized prompt building that integrates with
llm-core's PromptComposer while allowing agent-specific customization.

Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │                    AGENT CUSTOM LAYER                   │
    │  (Politics handling, ReAct format, Special rules...)    │
    ├─────────────────────────────────────────────────────────┤
    │                   SUBJECT LAYER (llm-core)              │
    │         (ttnt.md, vhnt.md, block.md, sd.md...)          │
    ├─────────────────────────────────────────────────────────┤
    │                    GRADE LAYER (llm-core)               │
    │        (grade_1_3.md, grade_4_9.md, grade_10_12.md)     │
    ├─────────────────────────────────────────────────────────┤
    │                    BASE LAYER (llm-core)                │
    │  (personality.md, hint_policy.md, emotion_response.md)  │
    └─────────────────────────────────────────────────────────┘

Usage:
    from agent_commons.prompts import (
        TTNTPromptFactory,
        PromptConfig,
        create_factory,
    )

    # Create factory for specific subject
    factory = TTNTPromptFactory()

    # Or use registry
    factory = create_factory("ttnt")

    # Build prompts
    config = PromptConfig(grade=10, subject="ttnt")
    prompt = factory.build_system_prompt(config, kb_context="...")

    # Build complete ReAct prompt
    full_prompt = factory.build_complete_prompt(
        query="Machine learning là gì?",
        grade=10,
        kb_context="...",
        include_react=True,
    )
"""

# Base factory and config
from .base_factory import (
    BasePromptFactory,
    PromptConfig,
    BuiltPrompt,
)

# ReAct prompts
from .react_prompts import (
    REACT_FORMAT_PROMPT,
    REACT_FORMAT_PROMPT_VI,
    build_scratchpad,
    build_full_react_prompt,
    format_tool_descriptions,
    DEFAULT_TOOL_DESCRIPTIONS,
)

# Subject-specific factories
from .factories import (
    TTNTPromptFactory,
    VHNTPromptFactory,
    BlockPromptFactory,
    HTLTPromptFactory,
    SDPromptFactory,
    FACTORY_REGISTRY,
    get_factory,
    create_factory,
)

__all__ = [
    # Base
    "BasePromptFactory",
    "PromptConfig",
    "BuiltPrompt",
    # ReAct
    "REACT_FORMAT_PROMPT",
    "REACT_FORMAT_PROMPT_VI",
    "build_scratchpad",
    "build_full_react_prompt",
    "format_tool_descriptions",
    "DEFAULT_TOOL_DESCRIPTIONS",
    # Factories
    "TTNTPromptFactory",
    "VHNTPromptFactory",
    "BlockPromptFactory",
    "HTLTPromptFactory",
    "SDPromptFactory",
    # Registry
    "FACTORY_REGISTRY",
    "get_factory",
    "create_factory",
]
