# Dockerfile for TTNT Agent Service
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/packages:/app/services/agents/ttnt/src

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy shared packages first (for caching)
COPY libs/agent/agent-behavior-config/ packages/agent-behavior-config/
COPY libs/agent/agent-commons/ packages/agent-commons/
COPY libs/features/preprocessing/ packages/preprocessing/
COPY libs/features/guardrails/ packages/guardrails/
COPY libs/core/core/ packages/core/
COPY libs/core/llm-core/ packages/llm-core/
COPY libs/mcp/mcp-utils/ packages/mcp-utils/

# Copy agent-ttnt service
COPY services/agents/ttnt/ services/agents/ttnt/

# Install shared packages first (agent-commons is required by agent-ttnt)
RUN pip install --no-cache-dir \
    -e /app/packages/agent-behavior-config \
    -e /app/packages/agent-commons \
    -e /app/packages/preprocessing \
    -e /app/packages/guardrails \
    -e /app/packages/core \
    -e /app/packages/llm-core \
    -e /app/packages/mcp-utils

# Install agent-ttnt service
WORKDIR /app/services/agents/ttnt
RUN pip install --no-cache-dir -e .

# Set working directory
WORKDIR /app/services/agents/ttnt

# Expose port
EXPOSE 8001

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8001/health || exit 1

# Run the service (set RELOAD=1 for hot reload during development)
CMD sh -c "uvicorn agent_ttnt.app:app --host 0.0.0.0 --port 8001 ${RELOAD:+--reload}"
