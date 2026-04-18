FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/models/torch \
    XDG_CACHE_HOME=/models/xdg

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip \
        ffmpeg ca-certificates git && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/bin/python3.11 /usr/bin/python3

WORKDIR /app

COPY requirements.txt .
# Install CUDA 12.1 compatible torch wheels first (demucs pulls cpu torch otherwise)
RUN pip install --upgrade pip && \
    pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements.txt

# Pre-download htdemucs checkpoint so cold start doesn't pull ~200MB
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs')"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
