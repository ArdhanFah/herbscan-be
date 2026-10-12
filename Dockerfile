# ─────────────────────────────────────────────────────────────
# HerbalScan2 — FastAPI + PyTorch (CUDA) inference image
# Base image includes CUDA runtime so it can use a GPU on
# TensorDock (and still runs fine on CPU-only hosts).
# ─────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Jakarta

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3-pip \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && python -m pip install --upgrade pip setuptools wheel

WORKDIR /app

# Install CUDA-enabled PyTorch first (requirements.txt then treats it as satisfied)
RUN pip install --index-url https://download.pytorch.org/whl/cu121 \
        torch torchvision

# Project dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Pre-download the rembg (u2netp) segmentation model at build time
# so the container has no cold-start network dependency.
RUN python -c "from rembg import new_session; new_session('u2netp')"

# App source
COPY . .

# Non-root user
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/uploads \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
