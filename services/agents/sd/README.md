# Agent SD Service

Life Skills Subject Agent (Song Dep - Ky Nang Song) with ReAct pattern.

## Overview

Agent SD is a specialized educational agent for teaching life skills to students. It covers three main areas: Safety (An Toan), Social Skills (Ky Nang Xa Hoi), and Emotional Intelligence (Ky Nang Cam Xuc). The agent uses the ReAct (Reasoning + Acting) pattern for multi-step reasoning and provides age-appropriate, culturally sensitive guidance.

## Features

- **ReAct Pattern**: Multi-step reasoning with Thought → Action → Observation loop
- **KB Integration**: Prefetches and searches knowledge base for relevant content
- **Scenario Detection**: Automatically detects question, scenario, or roleplay queries
- **Topic Detection**: Identifies safety, social, or emotional topics
- **Sensitivity Filtering**: Detects sensitive topics and adjusts responses accordingly
- **Age-Appropriate Content**: Adapts language and examples based on age group (6-8, 9-11, 12-14, 15-17)
- **Comprehensive Templates**: Pre-built scenario templates for common life skills situations

## Subject Areas

### 1. An Toan (Safety)
- **Giao thong**: Traffic safety, pedestrian rules, cycling safety
- **Phong chong xam hai**: Recognizing dangerous situations, self-protection
- **Internet safety**: Online safety, privacy, cyberbullying prevention
- **An toan trong nha**: Home safety, emergency response

### 2. Ky Nang Xa Hoi (Social Skills)
- **Giao tiep**: Communication, active listening, expressing opinions
- **Lam viec nhom**: Teamwork, collaboration, conflict resolution
- **Ket ban**: Making friends, maintaining friendships
- **Ton trong su khac biet**: Cultural diversity, gender equality

### 3. Ky Nang Cam Xuc (Emotional Intelligence)
- **Nhan biet cam xuc**: Identifying and naming emotions
- **Dieu chinh cam xuc**: Managing stress, anxiety, anger
- **Dong cam**: Understanding others' emotions, empathy
- **Tu tin**: Building self-esteem, overcoming failure

## Directory Structure

```
services/agent-sd/
├── src/agent_sd/
│   ├── __init__.py
│   ├── config.py          # SDAgentConfig
│   ├── app.py             # FastAPI application
│   ├── main.py            # Entry point
│   ├── agent/
│   │   ├── state.py       # SDLoopState
│   │   ├── graph.py       # LangGraph definition
│   │   ├── loop.py        # SDAgentLoop
│   │   ├── nodes/         # ReAct nodes
│   │   │   ├── reason.py
│   │   │   ├── execute.py
│   │   │   ├── observe.py
│   │   │   └── respond.py
│   │   └── prompts/       # Subject prompts
│   │       ├── react.py
│   │       └── subject.py
│   └── scenarios/         # Scenario detection & templates
│       ├── detector.py
│       └── templates.py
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
    "query": "Làm thế nào để kết bạn mới?",
    "session_id": "session-123",
    "grade": 10,
    "age_group": "12-14",
    "hints_given": 0,
    "metadata": {}
}
```

### Query Response
```json
{
    "response": "Để kết bạn mới, bạn có thể...",
    "subject": "sd",
    "intent": "question_answering",
    "topic_category": "social",
    "scenario_type": "question",
    "age_group": "12-14",
    "sensitivity_level": "low",
    "hints_given": 0,
    "iterations": 2,
    "metadata": {
        "total_tokens": 150,
        "execution_time_ms": 1500
    }
}
```

## Configuration

Agent SD is configured via `SDAgentConfig`:

- `subject_code`: "sd"
- `subject_name`: "Song Dep - Ky Nang Song"
- `port`: 8004
- `kb_id`: 40
- `enable_scenario_detection`: true
- `enable_sensitivity_filter`: true
- `enable_age_appropriate_content`: true

## Age Groups

The agent adapts its responses based on four age groups:

### 6-8 (Tieu hoc thap)
- Simple language, short sentences
- Concrete examples from school and family
- Clear, easy-to-remember rules
- Encourages role-play and practice

### 9-11 (Tieu hoc cao)
- More complex language
- Examples from school and extracurricular activities
- Explains the "why" behind rules
- Discusses consequences of actions

### 12-14 (THCS)
- Deeper discussion of emotions and relationships
- Examples from social media, peer pressure
- Encourages critical thinking
- Discusses personal and social values

### 15-17 (THPT)
- Mature discussion of complex issues
- Examples from future planning, broader social contexts
- Encourages personal identity development
- Discusses ethics and social responsibility

## Sensitivity Levels

Queries are classified into three sensitivity levels:

- **Low**: General social skills, basic safety rules
- **Medium**: Bullying, anxiety, peer conflicts, traffic safety
- **High**: Abuse, violence, depression, severe safety concerns

For high-sensitivity topics, the agent:
- Encourages seeking help from trusted adults
- Provides crisis hotline information when appropriate
- Uses empathetic and supportive language
- Avoids alarming or judgmental tone

## Running Locally

```bash
# Install dependencies
pip install -e .

# Run service
python -m agent_sd.main
```

## Docker

```bash
# Build from project root
docker build -f services/agent-sd/Dockerfile -t agent-sd .

# Run
docker run -p 8004:8004 agent-sd
```

## Environment Variables

- `SD_HOST`: Service host (default: 0.0.0.0)
- `SD_PORT`: Service port (default: 8004)
- `SD_LOG_LEVEL`: Logging level (default: INFO)
- `SD_MAX_ITERATIONS`: Max ReAct iterations (default: 10)

## Dependencies

- `agent-behavior-config`: Configuration management
- `preprocessing`: Input preprocessing and KB prefetching
- `guardrails`: Action guardrails (hint policy, KB limits, sensitivity checks)
- `langgraph`: State machine framework
- `fastapi`: Web framework

## Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=agent_sd tests/
```

## Example Queries

### Safety
```
"Nếu bị lạc ở trung tâm thương mại thì phải làm gì?"
"Cách an toàn khi sử dụng mạng xã hội"
"Khi thấy bạn bị bắt nạt, tôi nên làm gì?"
```

### Social Skills
```
"Làm thế nào để kết bạn với bạn mới?"
"Cách giải quyết xung đột với bạn bè"
"Làm việc nhóm hiệu quả như thế nào?"
```

### Emotional Intelligence
```
"Khi cảm thấy lo lắng trước kỳ thi, tôi nên làm gì?"
"Cách xử lý cảm xúc giận dữ"
"Làm thế nào để tự tin hơn?"
```

## License

MIT
