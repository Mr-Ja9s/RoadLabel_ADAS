# RoadLabel ADAS — FastAPI Open-Source AI Inference Backend (Render & Cloud CPU Docker Image)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AI_BACKEND_HOST=0.0.0.0 \
    AI_DEVICE=cpu \
    AI_RUNTIME=auto \
    AI_USE_FP16=false \
    AI_LOW_VRAM_MODE=true \
    AI_PRELOAD_ON_STARTUP=false \
    SAM2_ENABLED=false \
    CELERY_ENABLED=false \
    TORCH_HOME=/app/backend/models/torch_cache \
    HF_HOME=/app/backend/models/hf_cache

# System libraries required by headless OpenCV and PyTorch/ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

# Install CPU-only PyTorch + RF-DETR + FastAPI + OpenCV + ONNX Runtime
COPY backend/requirements-render.txt /app/backend/requirements-render.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements-render.txt

# Copy backend source
COPY backend/ /app/backend/

# Create runtime directories and run as a non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/backend/models/custom /app/backend/cache /app/backend/datasets /app/backend/runs /app/backend/tmp \
    && chown -R appuser:appuser /app/backend

USER appuser

# Render automatically injects PORT; default to 8001 for local Docker runs
ENV PORT=8001
EXPOSE 8001

CMD ["python", "run.py"]
