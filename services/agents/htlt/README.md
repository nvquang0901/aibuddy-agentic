# Agent HTLT Service

History and Geography Subject Agent (Hoc Them Lich Su) with KB-only mode.

## Overview

Agent HTLT is a specialized educational agent for teaching Vietnamese and World History, as well as Geography. It operates in **KB-only mode**, which means it uses a simplified processing pipeline focused on knowledge base retrieval without the full ReAct reasoning loop.

## Features

- **KB-only Mode**: Simplified processing: Preprocess → KB Search → Compose → Generate → Format
- **History Content**: Vietnamese history, World history, historical events, timelines
- **Geography Content**: Vietnamese geography, World geography, maps, climate, resources
- **Timeline Formatting**: Automatic detection and formatting of historical timelines
- **Date Formatting**: Vietnamese-style date formatting
- **Content Type Detection**: Automatically detects if query is about history, geography, or both
- **Time Period Detection**: Identifies historical periods mentioned in queries
- **Grade-Adaptive**: Adjusts explanations based on student grade level (10, 11, 12)

## KB-Only Mode

Unlike Agent TTNT which uses the full ReAct pattern, Agent HTLT uses KB-only mode for faster, simpler responses:

1. **Preprocess** (done before agent): Query normalization, intent detection, KB prefetch
2. **Reason**: Analyze KB context, detect content type and time period
3. **Execute** (optional): Additional KB search if needed
4. **Observe**: Process KB results
5. **Respond**: Compose answer from KB context, apply formatting

This is suitable for history/geography queries where:
- Information is primarily factual and knowledge-based
- Multi-step reasoning is less critical
- Response speed is important
- Timeline and date formatting add value

## Directory Structure

```
services/agent-htlt/
├── src/agent_htlt/
│   ├── __init__.py
│   ├── config.py          # HTLTAgentConfig (KB-only settings)
│   ├── app.py             # FastAPI application
│   ├── main.py            # Entry point
│   ├── agent/
│   │   ├── state.py       # HTLTLoopState (KB-only fields)
│   │   ├── graph.py       # Simplified LangGraph (no loop back)
│   │   ├── loop.py        # HTLTAgentLoop
│   │   ├── nodes/         # Simplified nodes
│   │   │   ├── reason.py  # Content type detection
│   │   │   ├── execute.py # KB search only
│   │   │   ├── observe.py # KB result processing
│   │   │   └── respond.py # KB-based response generation
│   │   └── prompts/       # HTLT prompts
│   │       ├── react.py   # Simplified ReAct format
│   │       └── subject.py # History/Geography prompts
│   └── formatting/        # HTLT-specific formatting
│       └── timeline.py    # Timeline formatting
├── tests/
│   ├── test_state.py
│   └── test_formatting.py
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
    "query": "Lịch sử Việt Nam từ 1945-1975?",
    "session_id": "session-123",
    "grade": 12,
    "metadata": {}
}
```

### Query Response
```json
{
    "response": "Lịch sử Việt Nam từ 1945-1975:\n\n- **1945**: Cách mạng Tháng Tám...\n- **1954**: Chiến thắng Điện Biên Phủ...\n- **1975**: Giải phóng hoàn toàn miền Nam...",
    "subject": "htlt",
    "intent": "question_answering",
    "content_type": "history",
    "has_timeline": true,
    "iterations": 1,
    "metadata": {
        "total_tokens": 250,
        "execution_time_ms": 800,
        "kb_only_mode": true
    }
}
```

## HTLT-Specific Features

### Content Type Detection
Automatically detects if query is about:
- **History**: Events, wars, periods, dynasties, heroes
- **Geography**: Maps, regions, climate, resources, population
- **Both**: Questions spanning both subjects

### Time Period Detection
For history queries, detects:
- Specific years: "1945", "1954"
- Year ranges: "1945-1975"
- Named periods: "thời Pháp thuộc", "kháng chiến", "hiện đại"

### Timeline Formatting
Automatically formats historical timelines:

Input:
```
Năm 1945 Cách mạng Tháng Tám. Năm 1954 Điện Biên Phủ. Năm 1975 thống nhất.
```

Output:
```
- **1945**: Cách mạng Tháng Tám thành công
- **1954**: Chiến thắng Điện Biên Phủ
- **1975**: Giải phóng miền Nam, thống nhất đất nước
```

### Date Formatting
Vietnamese-style dates:
- Input: `02/09/1945`
- Output: `ngày 02 tháng 09 năm 1945`

## Configuration

### Environment Variables

- `HTLT_HOST`: Service host (default: 0.0.0.0)
- `HTLT_PORT`: Service port (default: 8002)
- `HTLT_LOG_LEVEL`: Logging level (default: INFO)
- `HTLT_KB_ID`: Knowledge base ID (default: 20)
- `HTLT_KB_ONLY_MODE`: KB-only mode (default: true)
- `HTLT_MAX_ITERATIONS`: Max iterations (default: 1)
- `HTLT_TIMELINE_FORMATTING_ENABLED`: Enable timeline formatting (default: true)

### Configuration File

See `src/agent_htlt/config.py` for full configuration options.

## Running Locally

```bash
# Install dependencies
pip install -e .

# Run service
python -m agent_htlt.main
```

The service will start on http://localhost:8002

## Docker

```bash
# Build from project root
docker build -f services/agent-htlt/Dockerfile -t agent-htlt .

# Run
docker run -p 8002:8002 agent-htlt
```

## Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=agent_htlt tests/
```

## Dependencies

- `agent-behavior-config`: Configuration management
- `preprocessing`: Input preprocessing and KB prefetching
- `guardrails`: Action guardrails (KB limits, tool whitelist)
- `langgraph`: State machine framework
- `fastapi`: Web framework

## Comparison: HTLT (KB-only) vs TTNT (Full ReAct)

| Feature | HTLT (KB-only) | TTNT (Full ReAct) |
|---------|---------------|-------------------|
| Mode | KB-only | Full ReAct loop |
| Iterations | 1 (single pass) | Up to 10 |
| Reasoning | Simplified | Multi-step reasoning |
| Tools | kb_search only | kb_search, calculate, etc. |
| Use Case | Factual Q&A | Problem solving |
| Speed | Faster | Slower but thorough |
| Complexity | Lower | Higher |

## Subject-Specific Prompts

The agent includes specialized prompts for:
- **Vietnamese History**: From Hung Kings to modern era
- **World History**: Ancient civilizations, world wars, major events
- **Vietnamese Geography**: Terrain, climate, resources, regions
- **World Geography**: Continents, countries, global geography

## Grade Levels

- **Grade 10**: Basic concepts, clear explanations
- **Grade 11**: Deeper analysis, cause-effect relationships
- **Grade 12**: Advanced analysis, exam preparation, critical thinking

## License

MIT
