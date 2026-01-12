# ============================================
# AI Buddy Agentic - Python ML Base Image
# ============================================
# Base image for services requiring ML dependencies (torch, transformers)
# Build: docker build -f docker/base-ml.Dockerfile -t aibuddy-base-ml:latest .
# ============================================

FROM python:3.11-slim as base

# Build arguments
ARG BUILDKIT_INLINE_CACHE=1

# Labels
LABEL maintainer="AI Buddy Team"
LABEL version="1.0"
LABEL description="Python 3.11 ML base image with PyTorch CPU"

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install common system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user
RUN useradd -m -u 1000 -s /bin/bash appuser

WORKDIR /app

# ============================================
# Builder stage
# ============================================
FROM base as builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv and pip tools
RUN pip install uv

# Install PyTorch CPU-only (smaller size)
RUN pip install --no-cache-dir \
    torch==2.1.0+cpu \
    -f https://download.pytorch.org/whl/torch_stable.html

# Install common ML dependencies
RUN pip install --no-cache-dir \
    sentence-transformers>=2.2.0 \
    tiktoken>=0.5.0 \
    numpy>=1.24.0

# ============================================
# Runtime stage
# ============================================
FROM base as runtime

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Set ownership
RUN chown -R appuser:appuser /app

# Default healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1
