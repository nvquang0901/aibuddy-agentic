# ============================================
# AI Buddy Agentic - Python Base Image
# ============================================
# Shared base image for all Python services
# Build: docker build -f docker/base.Dockerfile -t aibuddy-base:latest .
# ============================================

FROM python:3.11-slim as base

# Build arguments
ARG BUILDKIT_INLINE_CACHE=1

# Labels
LABEL maintainer="AI Buddy Team"
LABEL version="1.0"
LABEL description="Python 3.11 base image for AI Buddy services"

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
# Builder stage for installing dependencies
# ============================================
FROM base as builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast package management
RUN pip install uv

# ============================================
# Runtime stage
# ============================================
FROM base as runtime

# Copy uv from builder if needed
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uv

# Set ownership
RUN chown -R appuser:appuser /app

# Default healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1
