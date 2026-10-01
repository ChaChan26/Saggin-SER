FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user and group for container security
RUN groupadd -r appgroup && useradd -r -g appgroup -d /app -s /sbin/nologin appuser

# Set environment variables
ENV OMP_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib_cache \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy and install dependencies first for layer caching
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy application code, model assets, and sample audio with non-root ownership
COPY --chown=appuser:appgroup src/ src/
COPY --chown=appuser:appgroup best_model/ best_model/
COPY --chown=appuser:appgroup sample_audio/ sample_audio/
COPY --chown=appuser:appgroup app.py .

# Setup cache directories with non-root ownership
RUN mkdir -p /tmp/numba_cache /tmp/matplotlib_cache && chown -R appuser:appgroup /tmp/numba_cache /tmp/matplotlib_cache

USER appuser

# Expose microservice port
EXPOSE 7860

# Health check probe (verifies both server up and model ready)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:7860/api/health/ready || exit 1

# Start production application using Gunicorn process manager with configurable Uvicorn workers (default 2)
# Uses 'exec' so Gunicorn runs as PID 1 to correctly handle SIGTERM / SIGINT for graceful shutdown
CMD ["sh", "-c", "exec gunicorn app:app -w ${WORKERS:-2} -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:7860 --timeout 120"]
