# Agent Behavior Config

Configurable behavior system for AI Buddy agents. This package provides a flexible configuration system that allows agents to switch between deterministic (keyword-based) and LLM-driven behaviors.

## Installation

```bash
pip install -e packages/agent-behavior-config
```

## Quick Start

```python
from agent_behavior_config import (
    AgentBehaviorConfig,
    get_config,
    create_config_from_profile,
    IntentDetectionMode,
    KBSearchStrategy,
)

# Use global config (reads from environment)
config = get_config()

# Or create from profile
config = create_config_from_profile("balanced")

# Or create with custom settings
config = AgentBehaviorConfig(
    intent_detection_mode=IntentDetectionMode.HYBRID,
    kb_search_strategy=KBSearchStrategy.PREFETCH_PLUS_LLM,
    max_iterations=5,
)
```

## Configuration Options

### Intent Detection Mode

| Mode | Description | Determinism | Cost |
|------|-------------|-------------|------|
| `keyword` | Pure keyword matching | 100% | Low |
| `llm` | Full LLM-based detection | 0% | High |
| `hybrid` | Keyword first, LLM fallback | 90%+ | Medium |
| `keyword_verify` | Keyword + LLM verification | 95%+ | Medium |

### KB Search Strategy

| Strategy | Description | When KB Searched |
|----------|-------------|------------------|
| `always` | Always search KB | Every query |
| `intent_based` | Based on intent | Learning queries only |
| `llm_decides` | LLM chooses | When LLM requests |
| `prefetch_plus_llm` | Prefetch + limited additional | Always + up to N more |

### Tool Selection Mode

| Mode | Description | Control |
|------|-------------|---------|
| `fixed` | Fixed pipeline | Deterministic |
| `guided` | LLM with guardrails | Balanced |
| `llm` | Full LLM control | Flexible |

## Profiles

Three built-in profiles are available:

### Production (Maximum Determinism)
```yaml
intent_detection_mode: keyword
kb_search_strategy: always
tool_selection_mode: fixed
enable_react_loop: false
```

### Balanced (Recommended)
```yaml
intent_detection_mode: hybrid
kb_search_strategy: prefetch_plus_llm
tool_selection_mode: guided
enable_react_loop: true
max_iterations: 5
```

### Experimental (Full LLM Control)
```yaml
intent_detection_mode: llm
kb_search_strategy: llm_decides
tool_selection_mode: llm
enable_react_loop: true
max_iterations: 10
```

## Environment Variables

All settings can be configured via environment variables with `AGENT_` prefix:

```bash
AGENT_INTENT_DETECTION_MODE=hybrid
AGENT_KB_SEARCH_STRATEGY=prefetch_plus_llm
AGENT_TOOL_SELECTION_MODE=guided
AGENT_ENABLE_REACT_LOOP=true
AGENT_MAX_ITERATIONS=5
AGENT_ENFORCE_HINT_POLICY=true
AGENT_PROFILE=balanced
```

## Validation

```python
from agent_behavior_config import (
    validate_config,
    validate_or_raise,
    log_active_config,
    get_config_summary,
)

config = get_config()

# Validate and get warnings
result = validate_config(config)
if result.warnings:
    print(f"Warnings: {result.warnings}")

# Validate and raise if invalid
validate_or_raise(config)

# Log config on startup
log_active_config(config)

# Get human-readable summary
print(get_config_summary(config))
```

## API Reference

### Classes

- `AgentBehaviorConfig` - Main configuration class
- `ProfileLoader` - Load configs from YAML profiles
- `ValidationResult` - Result of config validation

### Enums

- `IntentDetectionMode` - Intent detection modes
- `KBSearchStrategy` - KB search strategies
- `ToolSelectionMode` - Tool selection modes
- `DifficultyLevel` - Difficulty levels for hints

### Functions

- `get_config()` - Get global config singleton
- `reset_config()` - Reset global config
- `load_profile(name)` - Load profile by name
- `create_config_from_profile(name, **overrides)` - Create config from profile
- `validate_config(config)` - Validate configuration
- `validate_or_raise(config)` - Validate and raise on error
- `log_active_config(config)` - Log config at startup
- `get_config_summary(config)` - Get human-readable summary

## License

MIT
