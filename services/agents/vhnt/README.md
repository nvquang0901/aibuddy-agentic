# Agent VHNT Service

Literature & Art Subject Agent (Văn Học Nghệ Thuật) with ReAct pattern.

## Overview

Agent VHNT is a specialized educational agent for teaching Vietnamese Literature and Art. It uses the ReAct (Reasoning + Acting) pattern for multi-step reasoning and integrates with shared packages for preprocessing, guardrails, and configuration.

## Features

- **ReAct Pattern**: Multi-step reasoning with Thought → Action → Observation loop
- **KB Integration**: Prefetches and searches knowledge base for relevant content
- **Poetry Formatting**: Smart preservation of verse structure and line breaks
- **Citation Formatting**: Proper formatting of literary citations with author attribution
- **Hint Policy**: Enforces hint limits via guardrails
- **Grade-Adaptive**: Adjusts explanations based on student grade level
- **Literary Analysis**: Supports analysis of poems, prose, drama, and art

## Subject Areas

### Văn Học (Literature)
- **Thơ (Poetry)**: Classical poetry, modern poetry, verse forms (lục bát, thất ngôn, free verse)
- **Văn xuôi (Prose)**: Short stories, novels, essays, memoirs
- **Kịch (Drama)**: Spoken drama, sung drama, famous plays
- **Lịch sử văn học (Literary History)**: Literary movements and periods

### Nghệ Thuật (Art)
- **Hội họa (Painting)**: Vietnamese painting, art movements, famous artists
- **Âm nhạc (Music)**: Traditional music, folk songs, traditional instruments
- **Điêu khắc (Sculpture)**: Traditional and modern sculpture
- **Văn hóa nghệ thuật (Cultural Arts)**: Cultural values, customs, traditions

## Directory Structure

```
services/agent-vhnt/
├── src/agent_vhnt/
│   ├── __init__.py
│   ├── config.py          # VHNTAgentConfig
│   ├── app.py             # FastAPI application
│   ├── main.py            # Entry point
│   ├── agent/
│   │   ├── state.py       # VHNTLoopState
│   │   ├── graph.py       # LangGraph definition
│   │   ├── loop.py        # VHNTAgentLoop
│   │   ├── nodes/         # ReAct nodes
│   │   │   ├── reason.py
│   │   │   ├── execute.py
│   │   │   ├── observe.py
│   │   │   └── respond.py
│   │   └── prompts/       # Subject prompts
│   │       ├── react.py
│   │       └── subject.py
│   └── formatting/        # Output formatting
│       ├── poetry.py      # Poetry verse structure
│       └── citations.py   # Literary citations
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
    "query": "Phân tích bài thơ Việt Bắc của Tố Hữu",
    "session_id": "session-123",
    "grade": 11,
    "hints_given": 0,
    "metadata": {}
}
```

### Query Response
```json
{
    "response": "Bài thơ Việt Bắc của Tố Hữu...",
    "subject": "vhnt",
    "intent": "literary_analysis",
    "hints_given": 0,
    "iterations": 2,
    "metadata": {
        "total_tokens": 200,
        "execution_time_ms": 1800
    }
}
```

## VHNT-Specific Features

### Poetry Formatting
The agent automatically detects and preserves verse structure in poetry:

```python
# Input poetry (may be in prose form)
"Việt Bắc thu sang gió lộng cao Thơm hương lúa chín đồng khoai nương"

# Output with preserved structure
"""
Việt Bắc thu sang gió lộng cao
Thơm hương lúa chín đồng khoai nương
"""
```

### Citation Formatting
Proper attribution for literary quotes:

```python
# Input
'"Bây giờ đã quá muộn" (Nam Cao, "Lão Hạc")'

# Formatted output
"""
"Bây giờ đã quá muộn"
    (Nam Cao, "Lão Hạc")
"""
```

### Literary Analysis Support
The agent can analyze:
- **Nội dung (Content)**: Themes, messages, ideas
- **Nghệ thuật (Artistry)**: Literary devices, structure, style
- **Giá trị (Value)**: Cultural, historical, social significance
- **Bối cảnh (Context)**: Historical and social background

## State Fields

VHNT-specific state fields:
- `content_type`: Type of content (van_hoc, hoi_hoa, am_nhac, dieu_khac)
- `literary_period`: Historical period (co_dai, trung_dai, can_dai, hien_dai)
- `has_poetry_content`: Boolean flag for poetry detection

## Running Locally

```bash
# Install dependencies
pip install -e .

# Run service
python -m agent_vhnt.main
```

## Docker

```bash
# Build from project root
docker build -f services/agent-vhnt/Dockerfile -t agent-vhnt .

# Run
docker run -p 8003:8003 agent-vhnt
```

## Environment Variables

- `VHNT_HOST`: Service host (default: 0.0.0.0)
- `VHNT_PORT`: Service port (default: 8003)
- `VHNT_LOG_LEVEL`: Logging level (default: INFO)
- `VHNT_MAX_ITERATIONS`: Max ReAct iterations (default: 10)
- `VHNT_KB_ID`: Knowledge base ID (default: 30)
- `VHNT_POETRY_FORMATTING_ENABLED`: Enable poetry formatting (default: true)
- `VHNT_CITATION_FORMATTING_ENABLED`: Enable citation formatting (default: true)

## Example Queries

### Poetry Analysis
```
"Phân tích bài thơ Việt Bắc của Tố Hữu"
"Hãy giải thích ý nghĩa của đoạn thơ: Việt Bắc thu sang gió lộng cao..."
```

### Literary Device Analysis
```
"Tìm các biện pháp tu từ trong đoạn văn..."
"So sánh và ẩn dụ trong tác phẩm Chí Phèo"
```

### Author and Work Information
```
"Giới thiệu về nhà văn Nam Cao"
"Bối cảnh sáng tác của truyện Lão Hạc"
```

### Art and Culture
```
"Các nhạc cụ truyền thống Việt Nam"
"Đặc điểm hội họa Việt Nam hiện đại"
```

## Dependencies

- `agent-behavior-config`: Configuration management
- `preprocessing`: Input preprocessing and KB prefetching
- `guardrails`: Action guardrails (hint policy, KB limits, tool whitelist)
- `langgraph`: State machine framework
- `fastapi`: Web framework

## Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=agent_vhnt tests/
```

## License

MIT
