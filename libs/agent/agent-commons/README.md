# Agent Commons

Shared utilities for AI Buddy subject agents. This library reduces code duplication across ReAct-based agents by providing common functionality.

## Installation

Add to your agent's `pyproject.toml`:

```toml
dependencies = [
    "agent-commons",
    # ... other dependencies
]

# Optional: For structured logging
[project.optional-dependencies]
structlog = ["agent-commons[structlog]"]
```

## Modules

### App Factory (`agent_commons.app`)

**NEW!** Create complete FastAPI applications with minimal boilerplate:

```python
from agent_commons import create_agent_app

async def process_query(request, agent_loop, config):
    result = await agent_loop.run(
        session_id=request.session_id,
        query=request.query,
        grade=request.grade,
    )
    return SDQueryResponse(response=result.answer, subject="sd")

app = create_agent_app(
    agent_name="SD Agent",
    service_name="agent-sd",
    subject_code="sd",
    subject_name="Sống Đẹp",
    description="Life Skills Agent",
    get_config=get_config,
    setup_agent_loop=setup_sd_loop,
    process_query=process_query,
    request_model=SDQueryRequest,
    response_model=SDQueryResponse,
    features=["ReAct pattern", "KB search", "Age-appropriate content"],
    capabilities=["teaching", "life_skills", "safety_guidance"],
)
```

This automatically creates:
- `/health` - Health check endpoint
- `/info` - Agent information
- `/metadata` - Orchestrator routing metadata
- `/query` - Main query endpoint

### Logging Utilities (`agent_commons.logging_utils`)

**NEW!** Structured logging with structlog support (falls back to standard logging):

```python
from agent_commons import configure_logging, get_logger, LogContext

# Configure logging
configure_logging(
    service_name="agent-sd",
    log_level="INFO",
    json_logs=True,  # For production
)

logger = get_logger(__name__)

# Structured logging
logger.info("Processing query", query=query, session_id=session_id)

# Context management
with LogContext(session_id="abc123", user_id="user1"):
    logger.info("Request received")  # Includes session_id and user_id
```

### Models (`agent_commons.models`)

Common Pydantic models for API requests/responses:

- `BaseQueryRequest` - Base request model for `/query` endpoint
- `BaseQueryResponse` - Base response model
- `HealthResponse` - Health check response
- `MetadataResponse` - Agent metadata for orchestrator
- `InfoResponse` - Agent info response
- `ErrorResponse` - Standard error response

```python
from agent_commons import BaseQueryRequest, BaseQueryResponse

class SDQueryRequest(BaseQueryRequest):
    age_group: Optional[str] = Field(default=None)
    topic_category: Optional[str] = Field(default=None)
```

### Config (`agent_commons.config`)

Base configuration with shared settings:

```python
from agent_commons import BaseAgentConfig

class SDAgentConfig(BaseAgentConfig):
    # SD-specific fields
    enable_scenario_detection: bool = Field(default=True)

    model_config = SettingsConfigDict(
        env_prefix="SD_",
    )
```

### Middleware (`agent_commons.middleware`)

Common FastAPI middleware:

```python
from agent_commons import setup_health_check_filter, LatencyTracker

# Filter health check logs
setup_health_check_filter()

# Track operation latency
with LatencyTracker() as tracker:
    await some_operation()
print(f"Took {tracker.latency_ms:.2f}ms")
```

### ReAct Utilities (`agent_commons.react`)

ReAct pattern utilities:

```python
from agent_commons import parse_react_output, build_scratchpad

# Parse LLM response in ReAct format
result = parse_react_output(response)
if result["final_answer"]:
    return result["final_answer"]
elif result["action"]:
    tool_result = await call_tool(result["action"], result["action_input"])

# Build scratchpad for next iteration
scratchpad = build_scratchpad(thoughts, actions, observations)
```

### Lifespan (`agent_commons.lifespan`)

Application lifespan management:

```python
from agent_commons import create_agent_lifespan, AgentDependencies

def setup_sd_loop(deps: AgentDependencies) -> SDAgentLoop:
    return SDAgentLoop(
        llm_core=deps.llm_core,
        mcp_client=deps.mcp_manager,
        config=deps.config,
        memory_manager=deps.memory_manager,
        preprocessor=deps.preprocessor,
        knowledge_graph=deps.knowledge_graph,
    )

lifespan = create_agent_lifespan(
    agent_name="SD Agent",
    get_config=get_config,
    setup_agent_loop=setup_sd_loop,
)

app = FastAPI(lifespan=lifespan)
```

## Migration Guide

### Before (duplicate code in each agent)

```python
# app.py (repeated in SD, TTNT, VHNT, HTLT, Block)
class HealthCheckFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True

class QueryRequest(BaseModel):
    query: str = Field(...)
    session_id: Optional[str] = Field(default=None)
    # ... same fields in every agent

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ... 100+ lines of identical initialization code

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health(): ...

@app.get("/info")
async def info(): ...

@app.get("/metadata")
async def metadata(): ...

@app.post("/query")
async def query(): ...
```

### After (using agent-commons with create_agent_app)

```python
# app.py - ~50 lines instead of ~400 lines
from agent_commons import (
    create_agent_app,
    configure_logging,
    BaseQueryRequest,
    BaseQueryResponse,
    AgentDependencies,
)

configure_logging(service_name="agent-sd")

class SDQueryRequest(BaseQueryRequest):
    age_group: Optional[str] = Field(default=None)

class SDQueryResponse(BaseQueryResponse):
    topic_category: Optional[str] = None

async def process_query(request, agent_loop, config):
    result = await agent_loop.run(query=request.query)
    return SDQueryResponse(response=result.answer, subject="sd")

def setup_loop(deps: AgentDependencies):
    return SDAgentLoop(llm_core=deps.llm_core, config=deps.config)

app = create_agent_app(
    agent_name="SD Agent",
    service_name="agent-sd",
    subject_code="sd",
    subject_name="Sống Đẹp",
    description="Life Skills Agent",
    get_config=get_config,
    setup_agent_loop=setup_loop,
    process_query=process_query,
    request_model=SDQueryRequest,
    response_model=SDQueryResponse,
)
```

## Benefits

- **Reduced duplication**: ~2500+ lines of duplicate code eliminated
- **Consistency**: All agents use the same patterns
- **Easier maintenance**: Fix bugs in one place
- **Faster agent development**: New agents can be created with minimal boilerplate
- **Structured logging**: Built-in support for structlog with fallback
- **App factory**: Create complete FastAPI apps with one function call
