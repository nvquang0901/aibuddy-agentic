# AI-Buddy-Agentic Architecture

> Document generated from actual source code analysis on 2025-12-15

## Overview

AI-Buddy-Agentic is a multi-agent orchestration system for educational AI tutoring. The system follows a microservices architecture with specialized agents, MCP tools, and infrastructure services.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                    CLIENT                                            │
│                              (Web App, Mobile, API)                                  │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           API STREAMING (Port 8080)                                  │
│                         ai-buddy-api-streaming                                       │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                          ORCHESTRATOR (Port 8019→8000)                              │
│                          ai-buddy-orchestrator                                       │
│                                                                                      │
│  Source: services/orchestrator/src/orchestrator/coordinator.py                      │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌────────────────────────────────────────────────────────────────────────────────┐ │
│  │                         ROUTING PRIORITY ORDER                                 │ │
│  │                    (follows aibuddy-ai chat.py flow)                           │ │
│  ├────────────────────────────────────────────────────────────────────────────────┤ │
│  │ 1. Image (has_images)     → tutor + intent=image                               │ │
│  │ 2. Slash Command          → command_handler (/thuchanh, /lythuyet, /baigiang)  │ │
│  │ 3. Music regex            → tutor + intent=music                               │ │
│  │ 4. SCORM regex            → tutor + intent=scorm                               │ │
│  │ 5. Short Query            → clarification + prompt                             │ │
│  │ 6. Book detection         → set subject (ttnt/vhnt/htlt/sd)                    │ │
│  │ 7. Summary keywords       → summary agent                                       │ │
│  │ 8. Theory/Practice        → tutor / interactive_lesson                         │ │
│  │ 9. Quiz patterns          → tutor + quiz intent                                │ │
│  │ 10. Subject agent         → ttnt/vhnt/htlt/sd/block                            │ │
│  │ 11. Keyword scoring       → ROUTING_KEYWORDS match                             │ │
│  │ 12. Default               → tutor                                               │ │
│  └────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                      │
│  API Endpoints (api.py):                                                            │
│  ├── GET  /health           - Health check                                          │
│  ├── GET  /agents           - List all agents                                       │
│  ├── POST /chat             - Single agent processing                               │
│  ├── POST /route            - Route only (no execute)                               │
│  ├── POST /chat/parallel    - Parallel strategies (sectioning/voting/fanout)        │
│  ├── POST /chat/sectioning  - Split task to multiple agents                         │
│  ├── POST /chat/voting      - Multiple agents, select best                          │
│  ├── POST /chat/fanout      - Broadcast to all, merge                               │
│  ├── POST /chat/reflect     - Reflection (self/critic/iterative)                    │
│  ├── POST /chat/with-reflection - Chat + reflection                                 │
│  ├── POST /plan             - Planning (static/dynamic/react)                       │
│  ├── POST /plan/static      - Static planning                                       │
│  ├── POST /plan/dynamic     - Dynamic planning                                      │
│  └── POST /plan/react       - ReAct planning                                        │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
          │                    │                    │                    │
          ▼                    ▼                    ▼                    ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              SPECIALIZED AGENTS                                      │
│                                                                                      │
│  Source: services/agents/*/                                                         │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────────────┐  │
│  │   SUBJECT AGENTS    │  │   GENERIC AGENTS    │  │    FUNCTIONAL AGENTS        │  │
│  ├─────────────────────┤  ├─────────────────────┤  ├─────────────────────────────┤  │
│  │                     │  │                     │  │                             │  │
│  │ ttnt (8011→8001)    │  │ tutor (8016→8010)   │  │ summary (8017→8012)         │  │
│  │ Trí tuệ nhân tạo    │  │ - Default agent     │  │ - Tóm tắt bài học           │  │
│  │ capabilities:       │  │ - Handles: image,   │  │ - capabilities:             │  │
│  │   teaching, chat,   │  │   music, scorm,     │  │   summary, chat             │  │
│  │   tool_use, rag     │  │   quiz, theory      │  │                             │  │
│  │                     │  │ - Tool use enabled  │  │ interactive_lesson          │  │
│  │ vhnt (8012→8003)    │  │ - capabilities:     │  │ (8018→8013)                 │  │
│  │ Văn hóa nghệ thuật  │  │   teaching, chat,   │  │ - Thực hành bài tập         │  │
│  │                     │  │   tool_use, rag     │  │ - capabilities:             │  │
│  │ htlt (8013→8002)    │  │                     │  │   practice, interactive,    │  │
│  │ Hành trình lý tưởng │  │                     │  │   chat                      │  │
│  │                     │  │                     │  │                             │  │
│  │ sd (8014→8004)      │  │                     │  │                             │  │
│  │ Sống đẹp            │  │                     │  │                             │  │
│  │                     │  │                     │  │                             │  │
│  │ block (8015→8005)   │  │                     │  │                             │  │
│  │ Block Studio        │  │                     │  │                             │  │
│  │                     │  │                     │  │                             │  │
│  └─────────────────────┘  └─────────────────────┘  └─────────────────────────────┘  │
│                                                                                      │
│  Each Agent Endpoints:                                                              │
│  ├── GET  /health    - Health check                                                 │
│  ├── GET  /metadata  - Agent metadata (description, capabilities)                   │
│  └── POST /query     - Process query                                                │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              MCP TOOLS SERVERS                                       │
│                                                                                      │
│  Source: services/mcp/*/                                                            │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌──────────────────────────────────┐  ┌──────────────────────────────────────────┐ │
│  │ tools-learning (8004→8003)       │  │ tools-external (8003→8003)               │ │
│  │ ai-buddy-mcp-tools-learning      │  │ ai-buddy-mcp-tools-external              │ │
│  ├──────────────────────────────────┤  ├──────────────────────────────────────────┤ │
│  │                                  │  │                                          │ │
│  │ src/search_kb/                   │  │ src/lms/                                 │ │
│  │ ├── service.py                   │  │ ├── service.py - LMSService              │ │
│  │ ├── tools.py                     │  │ │   └── get_scorm_by_lesson()            │ │
│  │ ├── embeddings.py                │  │ │       → /lms/scorm/lesson endpoint     │ │
│  │ └── threshold.py                 │  │ └── config.py                            │ │
│  │     → Knowledge Base Search      │  │     → LMS_BASE_URL env                   │ │
│  │     → Qdrant vector DB           │  │                                          │ │
│  │                                  │  │ src/pdf/                                 │ │
│  │ src/quiz/                        │  │ ├── service.py - PDFService              │ │
│  │ ├── service.py - QuizService     │  │ └── config.py                            │ │
│  │ ├── evaluator.py                 │  │     → MinIO PDF storage                  │ │
│  │ ├── hint_system.py               │  │                                          │ │
│  │ ├── progress.py                  │  │ src/tts/                                 │ │
│  │ ├── question_types.py            │  │ ├── service.py - TTSService              │ │
│  │ └── tools.py                     │  │ ├── cache.py                             │ │
│  │     → Quiz create/evaluate       │  │ └── preprocessor.py                      │ │
│  │                                  │  │     → OpenAI TTS API                     │ │
│  │ src/music/                       │  │                                          │ │
│  │ ├── service.py - MusicService    │  │ src/stt/                                 │ │
│  │ ├── config.py                    │  │ ├── service.py - STTService              │ │
│  │ └── tools.py                     │  │ └── silence_detector.py                  │ │
│  │     → find_song() fuzzy match    │  │     → OpenAI STT API                     │ │
│  │                                  │  │                                          │ │
│  │ src/vision/                      │  └──────────────────────────────────────────┘ │
│  │ ├── service.py - VisionService   │                                              │ │
│  │ ├── config.py                    │  ┌──────────────────────────────────────────┐ │
│  │ └── tools.py                     │  │ tools-internal (8002→8002)               │ │
│  │     → Image analysis             │  │ ai-buddy-mcp-tools-internal              │ │
│  │                                  │  ├──────────────────────────────────────────┤ │
│  └──────────────────────────────────┘  │                                          │ │
│                                        │ src/mcp_tools_internal/                  │ │
│  ┌──────────────────────────────────┐  │ ├── tools/datetime/                      │ │
│  │ mcp-gateway (8001→8001)           │  │ │   └── tool.py - DateTimeTool           │ │
│  │ ai-buddy-mcp-gateway              │  │ ├── tools/registry.py                    │ │
│  │ MCP Protocol Server              │  │ └── api.py                               │ │
│  └──────────────────────────────────┘  └──────────────────────────────────────────┘ │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                             LEARNING SERVICES                                        │
│                                                                                      │
│  Source: services/learning/*/                                                       │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌──────────────────────────────────┐  ┌──────────────────────────────────────────┐ │
│  │ learning-adaptation (8020)       │  │ goal-tracking (8021)                     │ │
│  │ ai-buddy-learning-adaptation     │  │ ai-buddy-goal-tracking                   │ │
│  │                                  │  │                                          │ │
│  │ - Adaptive learning algorithms   │  │ - Learning progress tracking             │ │
│  │ - Personalization                │  │ - Goal management                        │ │
│  │ - Learning path adjustment       │  │ - Achievement tracking                   │ │
│  └──────────────────────────────────┘  └──────────────────────────────────────────┘ │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              INFRASTRUCTURE                                          │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  ┌────────────────────┐ │
│  │ MongoDB        │  │ Redis          │  │ Qdrant         │  │ MinIO              │ │
│  │ (27017)        │  │ (6379)         │  │ (6333-6334)    │  │ (9000-9001)        │ │
│  │ ai-buddy-      │  │ ai-buddy-redis │  │ ai-buddy-      │  │ ai-buddy-minio     │ │
│  │ mongodb        │  │                │  │ qdrant         │  │                    │ │
│  │ ────────────── │  │ ────────────── │  │ ────────────── │  │ ──────────────     │ │
│  │ Sessions,      │  │ Cache,         │  │ Vector DB,     │  │ PDF Storage,       │ │
│  │ User data,     │  │ Rate limiting, │  │ Embeddings,    │  │ SCORM files,       │ │
│  │ Conversations  │  │ Pub/Sub        │  │ RAG Search     │  │ Media files        │ │
│  └────────────────┘  └────────────────┘  └────────────────┘  └────────────────────┘ │
│                                                                                      │
│  ┌──────────────────────────────────────────────────────────────────────────────┐   │
│  │                           Kafka (9092-9093)                                   │   │
│  │                         ai-buddy-kafka                                        │   │
│  │                 Event streaming, Message queue                                │   │
│  └──────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Request Processing Flow

### Example: "xem ly thuyet bai 5 lop 10"

```
User: "xem ly thuyet bai 5 lop 10"
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│ coordinator.route(message, context, has_images=False)                                │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│ 1. has_images? ─────────────────────────────────────────────────────── NO ──────┐   │
│                                                                                 │   │
│ 2. CommandParser.parse() ─────────────────────────────────────────── NO ──────┐│   │
│    (Not /thuchanh, /lythuyet, /baigiang)                                      ││   │
│                                                                               ││   │
│ 3. MUSIC_PATTERN.search() ────────────────────────────────────────── NO ──────┼┤   │
│    (No match "bat nhac|phat nhac|...")                                        ││   │
│                                                                               ││   │
│ 4. SCORM_PATTERN.search() ────────────────────────────────────────── NO ──────┼┤   │
│    (No match "scorm|hoc lieu lop X bai Y")                                    ││   │
│                                                                               ││   │
│ 5. QueryClassifier.classify() ────────────────────────────────────────────────┤│   │
│    → lesson_num=5, class_num=10                                               ││   │
│    → needs_clarification=True (short query)                                   ││   │
│    → BUT has_intent=True (_is_theory_request) ──────────── SKIP clarify ──────┤│   │
│                                                                               ││   │
│ 6. _detect_book() ─────────────────────────────────────────────────── None ───┤│   │
│                                                                               ││   │
│ 7. _is_summary_request() ─────────────────────────────────────────── NO ──────┤│   │
│                                                                               ││   │
│ 8. _is_theory_request() ─────────────────────────────────────────── YES ◄─────┘│   │
│    ("ly thuyet" matches THEORY_KEYWORDS)                                       │   │
│                                                                                │   │
│    RETURN: ("tutor", 1.0, {"intent": "theory", "lesson_num": 5, "class_num": 10})  │
│                                                                                │   │
└────────────────────────────────────────────────────────────────────────────────┘   │
         │                                                                            │
         ▼                                                                            │
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              AGENT PROCESSING                                        │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  tutor agent (ai-buddy-agent-tutor:8010)                                            │
│       │                                                                              │
│       ├── Receives: query, session_id, metadata={intent, lesson_num, class_num}     │
│       │                                                                              │
│       ├── Uses MCP Tools:                                                           │
│       │   └── tools-external → PDFService → MinIO                                   │
│       │       GET /pdf/url?class_num=10&lesson_num=5                                │
│       │                                                                              │
│       └── Returns: PDF URL + lesson content                                          │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Routing Patterns

### Pattern Definitions (coordinator.py)

```python
# Music pattern (Priority 3)
MUSIC_PATTERN = re.compile(
    r"(bat nhac|phat nhac|bat bai hat|phat bai hat|bật nhạc|phát nhạc|"
    r"bật bài hát|phát bài hát|nghe nhạc|nghe nhac|mở nhạc|mo nhac)",
    re.IGNORECASE
)

# SCORM pattern (Priority 4)
SCORM_PATTERN = re.compile(
    r'(?:scorm|hoc\s*lieu(?:\s*so)?|học\s*liệu(?:\s*số)?)\s+'
    r'(?:lop\s+(\d+)\s+bai\s+(\d+)|lớp\s+(\d+)\s+bài\s+(\d+)|'
    r'bai\s+(\d+)\s+lop\s+(\d+)|bài\s+(\d+)\s+lớp\s+(\d+))',
    re.IGNORECASE
)

# Book/Subject patterns (Priority 6)
BOOK_PATTERNS = {
    "ttnt": r"(trí tuệ nhân tạo|tri tue nhan tao|ttnt|artificial intelligence)",
    "vhnt": r"(văn hóa nghệ thuật|van hoa nghe thuat|vhnt|nghệ thuật|nghe thuat)",
    "htlt": r"(hành trình lý tưởng|hanh trinh ly tuong|htlt|lý tưởng|ly tuong)",
    "sd": r"(sống đẹp|song dep|gương bác hồ|guong bac ho|sdgbh)",
}

# Keyword lists
SUMMARY_KEYWORDS = ["tóm tắt", "tom tat", "summary", "summarize", ...]
THEORY_KEYWORDS = ["lý thuyết", "ly thuyet", "theory", ...]
PRACTICE_KEYWORDS = ["thực hành", "thuc hanh", "practice", "exercise", ...]
QUIZ_CREATION_KEYWORDS = ["tạo quiz", "tao quiz", "create quiz", ...]
```

---

## Container Summary

| Container                      | Port Mapping | Role                     | Source                            |
|:-------------------------------|:------------:|:-------------------------|:----------------------------------|
| **orchestrator**               | 8019→8000    | Routing & Coordination   | services/orchestrator/            |
| **api-streaming**              | 8080         | Client API Gateway       | -                                 |
| **agent-tutor**                | 8016→8010    | Default AI Tutor         | services/agents/tutor/            |
| **agent-summary**              | 8017→8012    | Summary Agent            | services/agents/summary/          |
| **agent-interactive-lesson**   | 8018→8013    | Practice Agent           | services/agents/interactive_lesson/ |
| **agent-ttnt**                 | 8011→8001    | Trí tuệ nhân tạo         | services/agents/ttnt/             |
| **agent-vhnt**                 | 8012→8003    | Văn hóa nghệ thuật       | services/agents/vhnt/             |
| **agent-htlt**                 | 8013→8002    | Hành trình lý tưởng      | services/agents/htlt/             |
| **agent-sd**                   | 8014→8004    | Sống đẹp                 | services/agents/sd/               |
| **agent-block**                | 8015→8005    | Block Studio             | services/agents/block/            |
| **mcp-tools-learning**         | 8004→8003    | KB, Quiz, Music, Vision  | services/mcp/tools-learning/      |
| **mcp-tools-external**         | 8003         | LMS, PDF, TTS, STT       | services/mcp/tools-external/      |
| **mcp-tools-internal**         | 8002         | DateTime tools           | services/mcp/tools-internal/      |
| **mcp-gateway**                 | 8001         | MCP Protocol Server      | services/mcp/gateway/              |
| **learning-adaptation**        | 8020         | Adaptive Learning        | services/learning/adaptation/     |
| **goal-tracking**              | 8021         | Progress Tracking        | services/learning/goal-tracking/  |
| **mongodb**                    | 27017        | Document Store           | -                                 |
| **redis**                      | 6379         | Cache                    | -                                 |
| **qdrant**                     | 6333-6334    | Vector DB                | -                                 |
| **minio**                      | 9000-9001    | Object Storage           | -                                 |
| **kafka**                      | 9092-9093    | Message Queue            | -                                 |

---

## Agent Configuration (config.py)

```python
agents=[
    AgentEndpoint(
        name="ttnt",
        url="http://ai-buddy-agent-ttnt:8001",
        description="AI Tutor cho môn Trí tuệ nhân tạo",
        capabilities=["teaching", "chat", "tool_use", "rag"],
        priority=10,
    ),
    AgentEndpoint(
        name="vhnt",
        url="http://ai-buddy-agent-vhnt:8003",
        description="AI Tutor cho môn Văn học nghệ thuật",
        capabilities=["teaching", "chat", "tool_use", "rag"],
        priority=10,
    ),
    AgentEndpoint(
        name="htlt",
        url="http://ai-buddy-agent-htlt:8002",
        description="AI Tutor cho môn Hành trình lý tưởng",
        capabilities=["teaching", "chat", "tool_use", "rag"],
        priority=10,
    ),
    AgentEndpoint(
        name="sd",
        url="http://ai-buddy-agent-sd:8004",
        description="AI Tutor cho môn Sống đẹp theo gương Bác Hồ",
        capabilities=["teaching", "chat", "tool_use", "rag"],
        priority=10,
    ),
    AgentEndpoint(
        name="block",
        url="http://ai-buddy-agent-block:8005",
        description="AI Tutor cho Block Studio",
        capabilities=["teaching", "chat", "tool_use", "rag"],
        priority=10,
    ),
    AgentEndpoint(
        name="tutor",
        url="http://ai-buddy-agent-tutor:8010",
        description="AI Tutor tổng hợp",
        capabilities=["teaching", "chat", "tool_use", "rag"],
        priority=5,
    ),
    AgentEndpoint(
        name="summary",
        url="http://ai-buddy-agent-summary:8012",
        description="Agent tóm tắt bài học",
        capabilities=["summary", "chat"],
        priority=8,
    ),
    AgentEndpoint(
        name="interactive_lesson",
        url="http://ai-buddy-agent-interactive-lesson:8013",
        description="Agent thực hành bài học tương tác",
        capabilities=["practice", "interactive", "chat"],
        priority=8,
    ),
]
```

---

## Routing Examples

### Agents other than Tutor

| Agent                    | Query Example                          | Routing Reason                            |
|:-------------------------|:---------------------------------------|:------------------------------------------|
| **summary**              | "tóm tắt bài học hôm nay"              | Matches SUMMARY_KEYWORDS: "tóm tắt"       |
| **summary**              | "summary bài 5"                        | Matches SUMMARY_KEYWORDS: "summary"       |
| **summary**              | "nội dung chính của bài 3"             | Matches SUMMARY_KEYWORDS: "nội dung chính"|
| **summary**              | "khái quát kiến thức bài 7"            | Matches SUMMARY_KEYWORDS: "khái quát"     |
| **interactive_lesson**   | "thực hành bài 5 lớp 10"               | Matches PRACTICE_KEYWORDS: "thực hành"    |
| **interactive_lesson**   | "làm bài tập chương 3"                 | Matches PRACTICE_KEYWORDS: "làm bài tập"  |
| **interactive_lesson**   | "practice exercise lesson 2"           | Matches PRACTICE_KEYWORDS: "practice"     |
| **interactive_lesson**   | "cho em bài tập về AI"                 | Matches PRACTICE_KEYWORDS: "bài tập"      |
| **ttnt**                 | "học về trí tuệ nhân tạo"              | Matches BOOK_PATTERNS["ttnt"]             |
| **ttnt**                 | "artificial intelligence là gì"        | Matches BOOK_PATTERNS["ttnt"]             |
| **ttnt**                 | "hỏi về TTNT bài 3"                    | Matches BOOK_PATTERNS["ttnt"]             |
| **vhnt**                 | "bài học văn hóa nghệ thuật"           | Matches BOOK_PATTERNS["vhnt"]             |
| **vhnt**                 | "nghệ thuật thời kỳ phục hưng"         | Matches BOOK_PATTERNS["vhnt"]             |
| **htlt**                 | "hành trình lý tưởng của thanh niên"   | Matches BOOK_PATTERNS["htlt"]             |
| **htlt**                 | "lý tưởng sống là gì"                  | Matches BOOK_PATTERNS["htlt"]             |
| **sd**                   | "sống đẹp theo gương Bác Hồ"           | Matches BOOK_PATTERNS["sd"]               |
| **sd**                   | "gương Bác Hồ về tiết kiệm"            | Matches BOOK_PATTERNS["sd"]               |
| **command_handler**      | "/thuchanh bài 5"                      | Slash command detected                    |
| **command_handler**      | "/lythuyet bài 3"                      | Slash command detected                    |
| **command_handler**      | "/baigiang lớp 10 bài 2"               | Slash command detected                    |
| **clarification**        | "bài 5"                                | Short query, no intent keywords           |
| **clarification**        | "lớp 10 bài 3"                         | Short query, needs context                |

### Processing Flow Examples

#### Example 1: Summary Agent
```
User: "tóm tắt nội dung bài 5 lớp 10"
         │
         ▼
coordinator.route()
    │
    ├── 1-4: Image/Command/Music/SCORM ─── NO
    ├── 5: QueryClassifier → lesson_num=5, class_num=10
    │      needs_clarification=True BUT has_intent=True (summary) → SKIP
    ├── 6: _detect_book() → None
    ├── 7: _is_summary_request("tom tat...") → YES ◄──────────────
    │
    └── RETURN: ("summary", 1.0, {intent: "summary", lesson_num: 5, class_num: 10})
```

#### Example 2: Interactive Lesson Agent
```
User: "thực hành bài tập về neural network"
         │
         ▼
coordinator.route()
    │
    ├── 1-7: Image/Command/Music/SCORM/Query/Book/Summary ─── NO
    ├── 8: _is_theory_request() → NO
    │      _is_practice_request("thuc hanh...") → YES ◄──────────────
    │
    └── RETURN: ("interactive_lesson", 1.0, {intent: "practice"})
```

#### Example 3: Subject Agent (ttnt)
```
User: "giải thích machine learning trong trí tuệ nhân tạo"
         │
         ▼
coordinator.route()
    │
    ├── 1-5: Image/Command/Music/SCORM/Query ─── NO
    ├── 6: _detect_book("...trí tuệ nhân tạo") → "ttnt" ◄──────────
    │      extracted_params["subject"] = "ttnt"
    ├── 7-9: Summary/Theory/Practice/Quiz ─── NO
    ├── 10: detected_book="ttnt" AND "ttnt" in healthy_names → YES ◄──
    │
    └── RETURN: ("ttnt", 0.8, {subject: "ttnt"})
```

#### Example 4: Clarification
```
User: "bài 5 lớp 10"
         │
         ▼
coordinator.route()
    │
    ├── 1-4: Image/Command/Music/SCORM ─── NO
    ├── 5: QueryClassifier.classify()
    │      → lesson_num=5, class_num=10
    │      → needs_clarification=True
    │      → has_intent check:
    │          _is_summary_request() → NO
    │          _is_theory_request() → NO
    │          _is_practice_request() → NO
    │          _is_quiz_creation() → NO
    │      → has_intent=False → RETURN clarification ◄──────────────
    │
    └── RETURN: ("clarification", 1.0, {
           needs_clarification: True,
           clarification_prompt: "Bạn muốn học gì về bài 5 lớp 10?...",
           lesson_num: 5,
           class_num: 10
       })
```

#### Example 5: Command Handler
```
User: "/thuchanh bài 5"
         │
         ▼
coordinator.route()
    │
    ├── 1: has_images → NO
    ├── 2: CommandParser.parse("/thuchanh bài 5")
    │      → is_command=True
    │      → command="thuchanh"
    │      → args=["bài", "5"]
    │      → RETURN immediately ◄──────────────
    │
    └── RETURN: ("command_handler", 1.0, {command: "thuchanh", args: ["bài", "5"]})
```

---

## Comparison with AIBuddy-AI

| Feature                     | AIBuddy-AI (chat.py) | AI-Buddy-Agentic      | Status     |
|:----------------------------|:--------------------:|:---------------------:|:----------:|
| Image Handling              | Priority 1           | Priority 1            | ✅ Match   |
| Slash Commands              | Priority 2           | Priority 2            | ✅ Match   |
| Music Pattern               | Priority 3           | Priority 3            | ✅ Match   |
| SCORM Pattern               | Priority 4           | Priority 4            | ✅ Match   |
| Short Query Clarification   | Priority 5           | Priority 5            | ✅ Match   |
| Book Detection              | Priority 6           | Priority 6            | ✅ Match   |
| Summary Request             | Priority 7           | Priority 7            | ✅ Match   |
| Theory/Practice             | Priority 8           | Priority 8            | ✅ Match   |
| Quiz Patterns               | In RAG Agent         | Priority 9            | ✅ Match   |
| Subject Keywords            | In RAG Agent         | Priority 10           | ✅ Match   |
| Default Fallback            | RAG Agent            | Priority 11 (tutor)   | ✅ Match   |

---

## Directory Structure

```
ai-buddy-agentic/
├── services/
│   ├── orchestrator/           # Main orchestrator service
│   │   └── src/orchestrator/
│   │       ├── api.py          # FastAPI endpoints
│   │       ├── coordinator.py  # Routing logic
│   │       ├── config.py       # Agent configuration
│   │       ├── parsers/        # Command parser
│   │       ├── classifiers/    # Intent, Query classifiers
│   │       ├── parallel.py     # Parallel execution
│   │       ├── reflection.py   # Reflection patterns
│   │       └── planning.py     # Planning strategies
│   │
│   ├── agents/                 # Specialized agents
│   │   ├── tutor/              # Default tutor agent
│   │   ├── summary/            # Summary agent
│   │   ├── interactive_lesson/ # Practice agent
│   │   ├── ttnt/               # Trí tuệ nhân tạo
│   │   ├── vhnt/               # Văn hóa nghệ thuật
│   │   ├── htlt/               # Hành trình lý tưởng
│   │   ├── sd/                 # Sống đẹp
│   │   └── block/              # Block Studio
│   │
│   ├── mcp/                    # MCP tool servers
│   │   ├── tools-learning/     # KB, Quiz, Music, Vision
│   │   ├── tools-external/     # LMS, PDF, TTS, STT
│   │   ├── tools-internal/     # DateTime tools
│   │   └── server/             # MCP protocol server
│   │
│   └── learning/               # Learning services
│       ├── adaptation/         # Adaptive learning
│       └── goal-tracking/      # Progress tracking
│
└── docs/
    └── architecture.md         # This file
```

---

*Document generated from actual source code analysis on 2025-12-15*
