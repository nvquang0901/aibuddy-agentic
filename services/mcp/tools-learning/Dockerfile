# MCP Tools Learning - Optimized Dockerfile
# Models are mounted via volume from ai-buddy-agentic/models/
# Build context: root directory (.)

FROM python:3.11-slim as base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first for better caching
COPY services/mcp/tools-learning/requirements.txt .

# Install PyTorch CPU-only first (smaller image)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy and install core library
COPY libs/core/core/ /app/packages/core/
RUN pip install --no-cache-dir -e /app/packages/core

# Final production image
FROM python:3.11-slim as production

WORKDIR /app

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from base
COPY --from=base /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=base /usr/local/bin /usr/local/bin
COPY --from=base /app/packages /app/packages

# Copy application code
COPY services/mcp/tools-learning/ .

# Create models directory (will be mounted via volume)
RUN mkdir -p /models

# Copy practice data (AI_TH_data) into image
# This can be overridden by volume mount in development
COPY services/mcp/tools-learning/data/AI_TH_data /app/data/AI_TH_data

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8004 \
    DENSE_MODEL_PATH=/models/Vietnamese_Embedding \
    ONNX_MODEL_PATH=/models/Vietnamese_Embedding_ONNX \
    MODEL_CACHE_DIR=/models/cache

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app /models /app/data
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Expose port
EXPOSE ${PORT}

# Set Python path for module imports (includes packages for core)
ENV PYTHONPATH=/app:/app/packages

# Run FastMCP server (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn src.server_mcp:app --host 0.0.0.0 --port ${PORT:-8004} ${RELOAD:+--reload}"
