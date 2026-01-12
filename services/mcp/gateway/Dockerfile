# ============================================
# MCP Gateway - Centralized Tool Management
# ============================================
# Build from repo root: docker build -f services/mcp/gateway/Dockerfile -t mcp-gateway .
# ============================================

# syntax=docker/dockerfile:1.4

# ============================================
# Stage 1: Builder
# ============================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install dependencies with cache mount
# Uses official MCP SDK 1.25.0 with Streamable HTTP transport
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install \
    "mcp>=1.25.0,<2.0.0" \
    fastapi>=0.104.0 \
    uvicorn[standard]>=0.24.0 \
    pydantic>=2.5.0 \
    pydantic-settings>=2.0.0 \
    httpx>=0.27.0 \
    structlog>=24.1.0 \
    anyio>=4.5

# ============================================
# Stage 2: Runtime
# ============================================
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Create non-root user
RUN useradd -m -u 1000 appuser

# Copy source code
COPY services/mcp/gateway/src/ ./src/

# Set ownership
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PORT=8001 \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8001

# Expose port
EXPOSE ${PORT}

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Run FastMCP server (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn mcp_gateway.server:app --host 0.0.0.0 --port ${PORT:-8001} ${RELOAD:+--reload}"
