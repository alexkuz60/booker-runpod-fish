# syntax=docker/dockerfile:1
# Booker Fish-Speech Serverless Endpoint for RunPod
# Target: GPU 24GB Pro (RTX 3090/4090/A5000 class)

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System dependencies: git, ffmpeg, build tools, PortAudio (for pyaudio wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        git-lfs \
        libsox-dev \
        build-essential \
        portaudio19-dev \
        libportaudio2 \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip/setuptools/wheel before everything else
RUN pip install --upgrade pip setuptools wheel

# Copy requirements first (for layer caching)
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Clone Fish-Speech v1.5.0 and install as editable package
RUN git clone --depth 1 --branch v1.5.0 \
        https://github.com/fishaudio/fish-speech.git /opt/fish-speech \
    && cd /opt/fish-speech \
    && pip install -e .

# Add fish-speech to PYTHONPATH so imports work without being in /opt/fish-speech
ENV PYTHONPATH="/opt/fish-speech:${PYTHONPATH}"

# --- Optional: prefetch weights at build time ---
# Set PREFETCH_WEIGHTS=1 as build-arg in RunPod to download models during build.
# Otherwise they download on first cold start.
ARG PREFETCH_WEIGHTS=0
ARG HUGGINGFACE_TOKEN
RUN if [ "$PREFETCH_WEIGHTS" = "1" ]; then \
        python -c "
import os, sys
os.environ.setdefault('HF_TOKEN', os.getenv('HUGGINGFACE_TOKEN', ''))
from huggingface_hub import snapshot_download
snapshot_download(repo_id='fishaudio/fish-speech-1.5', local_dir='/opt/fish-speech/checkpoints/fish-speech-1.5')
print('Weights prefetched.')
        "; \
    fi

# Copy handler last (changes most often)
COPY handler.py /app/handler.py

# Smoke test: verify imports
RUN python -c "import runpod; import fish_speech; print('Imports OK')"

# RunPod serverless entrypoint
CMD ["python", "-m", "runpod.serverless.start", "--handler", "/app/handler.py"]

