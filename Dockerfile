# Lightweight CPU-Only Dockerfile for Nutrify FastAPI Backend
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_MODE=mock \
    PORT=8000

WORKDIR /app

# Install system dependencies needed for Pillow and image operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libjpeg-dev \
    zlib1g-dev \
    libpng-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency specifications first for Docker layer caching
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source directories
COPY backend/ ./backend/
COPY nutrify/ ./nutrify/
COPY ml/ ./ml/
COPY tools/ ./tools/
COPY configs/ ./configs/
COPY data/ ./data/

# Expose FastAPI port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run API in CPU mock mode
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
