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

# Copy application code, model assets, and sample audio
COPY src/ src/
COPY best_model/ best_model/
COPY sample_audio/ sample_audio/
COPY app.py .

# Set permissions for non-root user
RUN mkdir -p /tmp/numba_cache /tmp/matplotlib_cache && chown -R appuser:appgroup /app /tmp/numba_cache /tmp/matplotlib_cache

USER appuser

# Expose microservice port
EXPOSE 7860

# Health check probe
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:7860/api/health || exit 1

# Start production application using Gunicorn process manager with configurable Uvicorn workers (default 2)
CMD ["sh", "-c", "gunicorn app:app -w ${WORKERS:-2} -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:7860 --timeout 120"]
