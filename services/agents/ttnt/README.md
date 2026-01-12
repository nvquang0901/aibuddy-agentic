# Agent TTNT Service

AI/ML Subject Agent (Tri Tuệ Nhân Tạo) with ReAct pattern.

## Overview

Agent TTNT is a specialized educational agent for teaching AI and Machine Learning concepts. It uses the ReAct (Reasoning + Acting) pattern for multi-step reasoning and integrates with shared packages for preprocessing, guardrails, and configuration.

## Features

- **ReAct Pattern**: Multi-step reasoning with Thought → Action → Observation loop
- **KB Integration**: Prefetches and searches knowledge base for relevant content
- **Code Formatting**: Smart detection and formatting of code blocks (Python, SQL, JS, etc.)
- **Math Notation**: Formats Big O notation and mathematical subscripts/superscripts
- **Hint Policy**: Enforces hint limits via guardrails
- **Grade-Adaptive**: Adjusts explanations based on student grade level

## Directory Structure

```
services/agent-ttnt/
├── src/agent_ttnt/
│   ├── __init__.py
│   ├── config.py          # TTNTAgentConfig
│   ├── app.py             # FastAPI application
│   ├── main.py            # Entry point
│   ├── agent/
│   │   ├── state.py       # TTNTLoopState
│   │   ├── graph.py       # LangGraph definition
│   │   ├── loop.py        # TTNTAgentLoop
│   │   ├── nodes/         # ReAct nodes
│   │   │   ├── reason.py
│   │   │   ├── execute.py
│   │   │   ├── observe.py
│   │   │   └── respond.py
│   │   └── prompts/       # Subject prompts
│   │       ├── react.py
│   │       └── subject.py
│   └── formatting/        # Output formatting
│       ├── code_blocks.py
│       └── math_notation.py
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
    "query": "Machine learning là gì?",
    "session_id": "session-123",
    "grade": 10,
    "hints_given": 0,
    "metadata": {}
}
```

### Query Response
```json
{
    "response": "Machine learning là...",
    "subject": "ttnt",
    "intent": "question_answering",
    "hints_given": 0,
    "iterations": 2,
    "metadata": {
        "total_tokens": 150,
        "execution_time_ms": 1500
    }
}
```

## Running Locally

```bash
# Install dependencies
pip install -e .

# Run service
python -m agent_ttnt.main
```

## Docker

```bash
# Build from project root
docker build -f services/agent-ttnt/Dockerfile -t agent-ttnt .

# Run
docker run -p 8001:8001 agent-ttnt
```

## Environment Variables

- `TTNT_HOST`: Service host (default: 0.0.0.0)
- `TTNT_PORT`: Service port (default: 8001)
- `TTNT_LOG_LEVEL`: Logging level (default: INFO)
- `TTNT_MAX_ITERATIONS`: Max ReAct iterations (default: 10)

## Dependencies

- `agent-behavior-config`: Configuration management
- `preprocessing`: Input preprocessing and KB prefetching
- `guardrails`: Action guardrails (hint policy, KB limits, tool whitelist)
- `langgraph`: State machine framework
- `fastapi`: Web framework

## License

MIT
