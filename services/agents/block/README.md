# Agent Block Service

Visual Programming/Block Coding Subject Agent (Lap Trinh Khoi) with ReAct pattern.

## Overview

Agent Block is a specialized educational agent for teaching visual programming and block coding concepts (Scratch, Blockly, MakeCode). It uses the ReAct (Reasoning + Acting) pattern for multi-step reasoning and integrates with shared packages for preprocessing, guardrails, and configuration.

## Features

- **ReAct Pattern**: Multi-step reasoning with Thought → Action → Observation loop
- **KB Integration**: Prefetches and searches knowledge base for relevant content
- **Block Code Formatting**: Smart detection and formatting of block code descriptions
- **Step-by-Step Tutorials**: Formats step-by-step instructions for project creation
- **Hint Policy**: Enforces hint limits via guardrails
- **Grade-Adaptive**: Adjusts explanations based on student grade level
- **Multi-Platform Support**: Scratch, Blockly, and MakeCode

## Directory Structure

```
services/agent-block/
├── src/agent_block/
│   ├── __init__.py
│   ├── config.py          # BlockAgentConfig
│   ├── app.py             # FastAPI application
│   ├── main.py            # Entry point
│   ├── agent/
│   │   ├── state.py       # BlockLoopState
│   │   ├── graph.py       # LangGraph definition
│   │   ├── loop.py        # BlockAgentLoop
│   │   ├── nodes/         # ReAct nodes
│   │   │   ├── reason.py
│   │   │   ├── execute.py
│   │   │   ├── observe.py
│   │   │   └── respond.py
│   │   └── prompts/       # Subject prompts
│   │       ├── react.py
│   │       └── subject.py
│   └── formatting/        # Output formatting
│       ├── blocks.py      # Block code formatting
│       └── steps.py       # Step-by-step formatting
├── tests/
├── Dockerfile
├── pyproject.toml
└── README.md
```

## API Endpoints

- `POST /query` - Process a query
- `GET /health` - Health check
- `GET /info` - Agent information

## Request/Response

### Query Request
```json
{
    "query": "Lam sao de tao game Scratch?",
    "session_id": "session-123",
    "grade": 10,
    "hints_given": 0,
    "metadata": {}
}
```

### Query Response
```json
{
    "response": "De tao game Scratch, ban lam theo cac buoc sau...",
    "subject": "block",
    "intent": "tutorial_creation",
    "hints_given": 0,
    "iterations": 2,
    "metadata": {
        "total_tokens": 150,
        "execution_time_ms": 1500
    }
}
```

## Block Code Format

The agent formats block descriptions in a visual way:

```blocks
[events] when green flag clicked
[motion] move 10 steps
[looks] say Hello! for 2 seconds
[control] forever
  [motion] turn right 15 degrees
```

## Step-by-Step Format

Tutorial responses are formatted as clear steps:

```
## Huong dan tung buoc:

**Buoc 1:** Tao sprite moi cho nhan vat chinh

**Buoc 2:** Them khoi lenh su kien "when green flag clicked"

**Buoc 3:** Them cac khoi lenh di chuyen
```

## Running Locally

```bash
# Install dependencies
pip install -e .

# Run service
python -m agent_block.main
```

## Docker

```bash
# Build from project root
docker build -f services/agent-block/Dockerfile -t agent-block .

# Run
docker run -p 8005:8005 agent-block
```

## Environment Variables

- `BLOCK_HOST`: Service host (default: 0.0.0.0)
- `BLOCK_PORT`: Service port (default: 8005)
- `BLOCK_LOG_LEVEL`: Logging level (default: INFO)
- `BLOCK_MAX_ITERATIONS`: Max ReAct iterations (default: 10)

## Subject-Specific Features

### Scratch Support
- Sprite-based projects
- Event-driven programming
- Motion, Looks, Sound blocks
- Game and animation creation

### Blockly Support
- Visual to code translation
- Algorithm visualization
- Puzzle-based learning
- Code structure emphasis

### MakeCode Support
- Hardware interaction (micro:bit, Circuit Playground)
- Physical computing
- Arcade game development
- Real-world applications

## Grade Levels

### Grade 10 (Co Ban)
- Introduction to visual programming
- Basic concepts: sprites, events, motion
- Simple animations and interactions
- Step-by-step detailed guidance

### Grade 11 (Trung Binh)
- Advanced concepts: variables, conditionals, loops
- Simple game development
- Debugging and problem-solving
- Multiple block combinations

### Grade 12 (Nang Cao)
- Complex multi-level games
- Custom blocks/functions
- Optimization and best practices
- Transition to text-based coding

## Dependencies

- `agent-behavior-config`: Configuration management
- `preprocessing`: Input preprocessing and KB prefetching
- `guardrails`: Action guardrails (hint policy, KB limits, tool whitelist)
- `langgraph`: State machine framework
- `fastapi`: Web framework

## Testing

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=agent_block --cov-report=html
```

## License

MIT
