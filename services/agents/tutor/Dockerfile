# AI Tutor Agent Dockerfile - Optimized for caching

FROM python:3.11-slim as builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl && rm -rf /var/lib/apt/lists/*

# Install build tools first (cached)
RUN pip install --no-cache-dir build hatchling

# Pin numpy<2 for compatibility with torch and scipy
RUN pip install --no-cache-dir "numpy<2"

# Install heavy dependencies first (cached separately)
# These rarely change and take long to download
# Use torch 2.2.0+ and pin transformers to compatible version
# Install torch and torchvision CPU versions together to prevent GPU deps
RUN pip install --no-cache-dir \
    torch==2.2.0+cpu \
    torchvision==0.17.0+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu
# Install transformers and sentence-transformers with no-deps to avoid torch upgrade
RUN pip install --no-cache-dir \
    transformers==4.36.0
RUN pip install --no-cache-dir --no-deps \
    sentence-transformers==2.2.2
# Install remaining sentence-transformers deps (except torch/torchvision)
RUN pip install --no-cache-dir \
    scikit-learn scipy nltk sentencepiece huggingface-hub tqdm

# Copy and install shared packages (pyproject.toml only for dependency caching)
COPY libs/core/llm-core/pyproject.toml /app/libs/core/llm-core/
COPY libs/core/llm-core/src/ /app/libs/core/llm-core/src/
RUN pip install --no-cache-dir /app/libs/core/llm-core/

# Install MCP Utils (replaces mcp-client, uses official MCP SDK 1.25.0)
COPY libs/mcp/mcp-utils/pyproject.toml /app/libs/mcp/mcp-utils/
COPY libs/mcp/mcp-utils/src/ /app/libs/mcp/mcp-utils/src/
RUN pip install --no-cache-dir /app/libs/mcp/mcp-utils/

# Install Database module
COPY libs/core/database/pyproject.toml /app/libs/core/database/
COPY libs/core/database/src/ /app/libs/core/database/src/
RUN pip install --no-cache-dir /app/libs/core/database/

# Install agent-commons (shared utilities for agents)
COPY libs/agent/agent-commons/pyproject.toml /app/libs/agent/agent-commons/
COPY libs/agent/agent-commons/README.md /app/libs/agent/agent-commons/
COPY libs/agent/agent-commons/src/ /app/libs/agent/agent-commons/src/
RUN pip install --no-cache-dir /app/libs/agent/agent-commons/

# Copy agent-tutor pyproject.toml first for dependency caching
COPY services/agents/tutor/pyproject.toml .

# Install remaining dependencies
RUN pip install --no-cache-dir \
    fastapi>=0.104.0 \
    uvicorn>=0.24.0 \
    pydantic>=2.5.0 \
    pydantic-settings>=2.1.0 \
    python-dotenv>=1.0.0 \
    langdetect>=1.0.9 \
    underthesea>=6.8.0 \
    qdrant-client>=1.7.0 \
    structlog>=24.1.0 \
    tenacity>=8.2.0

# Copy source code last (changes most frequently)
COPY services/agents/tutor/src/ ./src/
RUN pip install --no-cache-dir .

# Runtime stage
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY services/agents/tutor/src/ ./src/
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 CMD curl -f http://localhost:8010/health || exit 1
# Run application (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn agent_tutor.app:app --host 0.0.0.0 --port 8010 ${RELOAD:+--reload}"
