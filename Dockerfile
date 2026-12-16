FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/models/hf \
    TORCH_HOME=/tmp/models/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rubberband-cli \
    libsndfile1 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache -r /app/requirements.txt accelerate && \
    uv pip uninstall --system torchvision && \
    python3 -c "import torch, torchaudio, faster_whisper, demucs, runpod; from parler_tts import ParlerTTSForConditionalGeneration; from transformers import AutoTokenizer; from speechbrain.inference.speaker import EncoderClassifier; print('ALL IMPORTS OK:', torch.__version__, torchaudio.__version__)"

COPY entrypoint.sh /app/entrypoint.sh
COPY handler.py /app/handler.py
RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
