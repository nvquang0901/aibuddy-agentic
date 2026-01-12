# Interactive Lesson Agent Dockerfile

FROM python:3.11-slim as builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl && rm -rf /var/lib/apt/lists/*

# Install build tools
RUN pip install --no-cache-dir build hatchling

# Copy and install shared packages
COPY libs/mcp/mcp-utils/pyproject.toml /app/libs/mcp/mcp-utils/
COPY libs/mcp/mcp-utils/src/ /app/libs/mcp/mcp-utils/src/
RUN pip install --no-cache-dir /app/libs/mcp/mcp-utils/

# Install agent-commons (shared utilities for agents)
COPY libs/agent/agent-commons/pyproject.toml /app/libs/agent/agent-commons/
COPY libs/agent/agent-commons/README.md /app/libs/agent/agent-commons/
COPY libs/agent/agent-commons/src/ /app/libs/agent/agent-commons/src/
RUN pip install --no-cache-dir /app/libs/agent/agent-commons/

# Copy agent pyproject.toml for dependency caching
COPY services/agents/interactive_lesson/pyproject.toml .

# Install dependencies
RUN pip install --no-cache-dir \
    fastapi>=0.104.0 \
    uvicorn>=0.24.0 \
    pydantic>=2.5.0 \
    pydantic-settings>=2.1.0 \
    python-dotenv>=1.0.0 \
    httpx>=0.26.0 \
    rapidfuzz>=3.0.0 \
    unidecode>=1.3.0 \
    structlog>=24.1.0

# Copy source code
COPY services/agents/interactive_lesson/src/ ./src/
RUN pip install --no-cache-dir .

# Runtime stage
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY services/agents/interactive_lesson/src/ ./src/
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
EXPOSE 8013
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 CMD curl -f http://localhost:8013/health || exit 1
# Run application (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn interactive_lesson_agent.app:app --host 0.0.0.0 --port 8013 ${RELOAD:+--reload}"
