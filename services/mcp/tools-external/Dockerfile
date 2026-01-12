# MCP Tools External - Optimized Multi-stage Dockerfile
# Stage 1: Base with Python dependencies
FROM python:3.11-slim as base

WORKDIR /app

# Install system dependencies including ffmpeg for pydub
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Production image
FROM python:3.11-slim as production

WORKDIR /app

# Install runtime dependencies (ffmpeg for audio processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from base
COPY --from=base /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=base /usr/local/bin /usr/local/bin

# Copy application code
COPY . .

# Create directories
RUN mkdir -p /tmp/tts /tmp/stt /app/static/voice

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8003 \
    TTS_TEMP_DIR=/tmp/tts \
    STT_TEMP_DIR=/tmp/stt \
    TTS_CACHE_PATH=/app/config/ai_response.json

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app /tmp/tts /tmp/stt
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Expose port
EXPOSE ${PORT}

# Set Python path for module imports
ENV PYTHONPATH=/app/src

# Run FastMCP server (set RELOAD=1 for hot reload during development)
CMD sh -c "python -m uvicorn src.server_mcp:app --host 0.0.0.0 --port ${PORT:-8003} ${RELOAD:+--reload}"
