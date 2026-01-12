# ============================================
# Orchestrator Service Dockerfile
# ============================================
# Build context: root directory (.)
# Build: docker compose build orchestrator
# ============================================

FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/packages:/app/services/orchestrator/src

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy shared packages first (for caching)
COPY libs/core/core/ packages/core/

# Copy orchestrator service
COPY services/orchestrator/ services/orchestrator/

# Install shared packages
RUN pip install --no-cache-dir \
    -e /app/packages/core

# Install orchestrator service dependencies
RUN pip install --no-cache-dir \
    fastapi>=0.104.0 \
    "uvicorn[standard]>=0.24.0" \
    pydantic>=2.5.0 \
    pydantic-settings>=2.1.0 \
    "httpx[http2]>=0.25.0" \
    structlog>=24.1.0 \
    mcp==1.25.0

# Set working directory
WORKDIR /app/services/orchestrator

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run application (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn orchestrator.api:app --host 0.0.0.0 --port 8000 ${RELOAD:+--reload}"
