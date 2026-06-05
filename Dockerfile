# Booker RunPod GPU Worker — Fish Speech 1.5
#
# Base: RunPod official PyTorch 2.4 + CUDA 12.4 + Python 3.11.
# Fish Speech 1.5 поддерживает torch 2.3-2.4, CUDA 12.1+ — без dependency hell.
#
# fish-speech ставится из git (на PyPI его нет — официально только source install).
# Build-time smoke test проверяет, что fish_speech импортируется и torch видит CUDA.

FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/hf-cache \
    TRANSFORMERS_CACHE=/runpod-volume/hf-cache

# ── System deps: ffmpeg, git, sox ────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git git-lfs libsox-dev build-essential \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python deps (без fish-speech) ─────────────────────────────────────
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel \
 && pip install -r requirements.txt

# ── Fish Speech из git (тег v1.5.0) ───────────────────────────────────
# Клонируем репозиторий и ставим как editable пакет.
RUN git clone --depth 1 --branch v1.5.0 https://github.com/fishaudio/fish-speech.git /opt/fish-speech \
 && cd /opt/fish-speech \
 && pip install -e .

# ── Pre-fetch Fish Speech 1.5 weights в образ ─────────────────────────
ARG PREFETCH_WEIGHTS=true
RUN if [ "$PREFETCH_WEIGHTS" = "true" ]; then \
      python -c "from huggingface_hub import snapshot_download; \
        snapshot_download(repo_id='fishaudio/fish-speech-1.5', \
        local_dir='/app/checkpoints/fish-speech-1.5', \
        local_dir_use_symlinks=False)"; \
    fi

# ── Build-time smoke test ─────────────────────────────────────────────
RUN python -c "import torch, fish_speech; \
print('OK fish_speech + torch', torch.__version__, 'cuda compiled:', torch.version.cuda)"

# ── Handler ───────────────────────────────────────────────────────────
COPY handler.py .

CMD ["python", "-u", "handler.py"]
