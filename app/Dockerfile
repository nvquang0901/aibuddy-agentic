# Streaming API Dockerfile
# Multi-stage build for optimized image size

# =================================
# Stage 1: Builder
# =================================
FROM python:3.11-slim as builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements
COPY app/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy and install local libraries
COPY libs/agent/agent-commons /build/libs/agent-commons
RUN pip install --no-cache-dir /build/libs/agent-commons

# Copy and install database library for Sessions/Messages
COPY libs/core/database /build/libs/database
RUN pip install --no-cache-dir /build/libs/database

# =================================
# Stage 2: Runtime
# =================================
FROM python:3.11-slim as runtime

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY app/ ./app/

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH="/app"

# Port configuration
ENV PORT=8080
EXPOSE ${PORT}

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Run application (set RELOAD=1 for hot reload during development)
CMD sh -c "uvicorn app.main:app --host 0.0.0.0 --port 8080 ${RELOAD:+--reload}"
