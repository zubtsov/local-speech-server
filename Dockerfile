# syntax=docker/dockerfile:1

# Stage 1: compile native libtinyasr.so (Apache-2.0) without fetching any model weights.
FROM rust:1-slim-bookworm AS tinyasr-builder
ARG TINYASR_REPO=https://github.com/zubtsov/tinyasr.git
ARG TINYASR_REF=v0.1.0
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 --branch "${TINYASR_REF}" --filter=blob:none --no-checkout "${TINYASR_REPO}" /src \
    && cd /src \
    && git sparse-checkout set Cargo.toml LICENSE src include \
    && git checkout \
    && cargo rustc --lib --crate-type cdylib --release --features c-api

# Stage 2: Python 3.14 runtime with faster-whisper (CUDA 12 + CPU fallback), TinyASR C API,
# Piper TTS, and Kartoffel Nano. Zero voice models are baked into the image — all models
# download lazily on first run into /data.
FROM python:3.14-slim-bookworm AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra all-tts --extra cuda \
    && rm -rf /root/.cache/uv

COPY src ./src
RUN uv sync --frozen --no-dev --extra all-tts --extra cuda \
    && rm -rf /root/.cache/uv

COPY --from=tinyasr-builder /src/target/release/libtinyasr.so /usr/local/lib/libtinyasr.so
COPY --from=tinyasr-builder /src/LICENSE /usr/local/share/tinyasr-LICENSE
RUN ldconfig && mkdir -p /data/voices /data/tinyasr /data/huggingface /data/cache

ENV PATH="/app/.venv/bin:${PATH}" \
    LD_LIBRARY_PATH="/app/.venv/lib/python3.14/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.14/site-packages/nvidia/cudnn/lib" \
    LOCAL_SPEECH_HOST="0.0.0.0" \
    LOCAL_SPEECH_PORT="7900" \
    LOCAL_SPEECH_ALLOW_REMOTE="1" \
    LOCAL_SPEECH_STT_MODEL="tinyasr" \
    LOCAL_SPEECH_AUTO_DOWNLOAD_VOICES="1" \
    LOCAL_SPEECH_VOICES_DIR="/data/voices" \
    LOCAL_SPEECH_TINYASR_DIR="/data/tinyasr" \
    LOCAL_SPEECH_TINYASR_DLL="/usr/local/lib/libtinyasr.so" \
    HF_HOME="/data/huggingface" \
    XDG_CACHE_HOME="/data/cache" \
    PYTHONUNBUFFERED="1"

VOLUME ["/data"]
EXPOSE 7900

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7900/healthz', timeout=3)"

ENTRYPOINT ["local-speech-server"]
