# Build stage
FROM python:3.11-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast package management
RUN pip install uv

# Copy dependency files
COPY pyproject.toml .

# Copy shared packages
COPY libs/core/database /app/libs/core/database
COPY libs/core/llm-core /app/libs/core/llm-core

# Copy service pyproject.toml and install its dependencies
COPY services/learning/pyproject.toml /app/services/learning/
COPY services/learning/goal-tracking/pyproject.toml /app/services/learning/goal-tracking/

# Install shared packages (non-editable for proper packaging in runtime stage)
RUN uv pip install --system libs/core/database libs/core/llm-core
RUN uv pip install --system -e services/learning/goal-tracking

# Runtime stage
FROM python:3.11-slim

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy source code
COPY services/learning/goal-tracking/src /app/src

# Set Python path
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 8021

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8021/health || exit 1

# Run the application (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn goal_tracking.app:app --host 0.0.0.0 --port 8021 ${RELOAD:+--reload}"
