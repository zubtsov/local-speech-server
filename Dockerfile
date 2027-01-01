# syntax=docker/dockerfile:1

# Stage 1: compile native libtinyasr.so (Apache-2.0) without fetching any model weights.
FROM rust:1-slim-bookworm AS tinyasr-builder
ARG TINYASR_REPO=https://github.com/zubtsov/tinyasr.git
ARG TINYASR_REF=v0.1.0
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates binutils \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 --branch "${TINYASR_REF}" --filter=blob:none --no-checkout "${TINYASR_REPO}" /src \
    && cd /src \
    && git sparse-checkout set Cargo.toml LICENSE src include \
    && git checkout \
    && cargo rustc --lib --crate-type cdylib --release --features c-api \
    && strip --strip-unneeded /src/target/release/libtinyasr.so \
    && git rev-parse HEAD > /src/.tinyasr-commit

# Stage 2: compile a tiny (~2 MB) self-contained audio-only ffmpeg binary for decoding
# browser mic recordings (webm/opus, ogg/opus, mp4/aac, wav, mp3, flac) without PyAV's
# 132 MB video-encoder bundle.
FROM debian:bookworm-slim AS ffmpeg-builder
ARG FFMPEG_VERSION=7.1.1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gcc libc6-dev make xz-utils binutils \
    && if [ "$(dpkg --print-architecture)" = "amd64" ]; then \
        apt-get install -y --no-install-recommends nasm; \
       fi \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" -o /tmp/ffmpeg.tar.xz \
    && mkdir -p /src/ffmpeg \
    && tar -xf /tmp/ffmpeg.tar.xz --strip-components=1 -C /src/ffmpeg \
    && rm -f /tmp/ffmpeg.tar.xz \
    && cd /src/ffmpeg \
    && ./configure \
        --prefix=/out \
        --disable-everything \
        --disable-doc \
        --disable-network \
        --disable-autodetect \
        --disable-debug \
        --disable-avdevice \
        --disable-swscale \
        --disable-postproc \
        --disable-ffplay \
        --disable-ffprobe \
        --enable-small \
        --enable-ffmpeg \
        --enable-avcodec \
        --enable-avformat \
        --enable-avfilter \
        --enable-swresample \
        --enable-protocol=file,pipe \
        --enable-demuxer=matroska,ogg,wav,mov,mp3,flac,aac \
        --enable-decoder=opus,vorbis,aac,mp3,mp3float,flac,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s32le,pcm_f32le,pcm_u8 \
        --enable-parser=opus,vorbis,aac,mpegaudio,flac \
        --enable-filter=aresample,aformat,anull \
        --enable-muxer=pcm_f32le \
        --enable-encoder=pcm_f32le \
    && make -j"$(nproc)" \
    && make install \
    && strip --strip-all /out/bin/ffmpeg \
    && /out/bin/ffmpeg -hide_banner -formats | grep -q ' f32le ' \
    && /out/bin/ffmpeg -hide_banner -decoders | grep -q ' opus '

# Stage 3: build thin Python venv (TinyASR + Piper EN/DE/RU + Kartoffel Nano; no PyAV/Whisper/CUDA).
# uv stays strictly in this builder stage and is never copied to the runtime image.
FROM python:3.14-slim-bookworm AS venv-builder
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra server \
    && rm -rf /root/.cache/uv

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --extra server \
    && rm -rf /root/.cache/uv \
    && SITE="/app/.venv/lib/python3.14/site-packages" \
    # Trim non-EN/DE/RU language assets and training/dev bloat from Piper, ORT, and NumPy.
    && rm -rf \
        "${SITE}/piper_tts/train" \
        "${SITE}/onnxruntime/transformers" \
        "${SITE}/onnxruntime/quantization" \
        "${SITE}/onnxruntime/tools" \
        "${SITE}/onnxruntime/datasets" \
        "${SITE}/numpy/f2py" \
        "${SITE}/numpy/typing" \
        "${SITE}/numpy/tests" \
        "${SITE}/numpy/_core/tests" \
        "${SITE}/numpy/_core/include" \
    # Keep tiny .py modules (voice.py imports .tashkeel), drop non-EN/DE/RU model data.
    && find "${SITE}/piper_tts/hebrew" "${SITE}/piper_tts/tashkeel" "${SITE}/piper_tts/lithuanian" \
        -type f ! -name '*.py' -delete 2>/dev/null || true \
    && find "${SITE}/piper_tts/espeak-ng-data" -maxdepth 1 -type f -name '*_dict' \
        ! -name 'en_dict' ! -name 'de_dict' ! -name 'ru_dict' -delete \
    && find "${SITE}" -type f \( -name '*.a' -o -name '*.pyi' -o -name '*.pxd' \) -delete \
    && find /app/.venv -type d -name '__pycache__' -prune -exec rm -rf {} +

# Optional Stage 4: full GPU venv (TinyASR + faster-whisper + PyAV + CUDA 12 + Piper + Kartoffel).
# Skipped on default builds; only built when targeting `--target runtime-cuda`.
FROM python:3.14-slim-bookworm AS venv-cuda-builder
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra full --extra cuda \
    && rm -rf /root/.cache/uv

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --extra full --extra cuda \
    && rm -rf /root/.cache/uv \
    && find /app/.venv -type d -name '__pycache__' -prune -exec rm -rf {} +

# Optional Stage 5: GPU-capable runtime image (`--target runtime-cuda`, tagged `:whisper-cuda`).
FROM python:3.14-slim-bookworm AS runtime-cuda
WORKDIR /app
COPY --from=venv-cuda-builder /app/.venv /app/.venv
COPY --from=tinyasr-builder /src/target/release/libtinyasr.so /usr/local/lib/libtinyasr.so
COPY --from=tinyasr-builder /src/LICENSE /usr/local/share/tinyasr-LICENSE
COPY --from=tinyasr-builder /src/.tinyasr-commit /tmp/tinyasr-commit
ARG TINYASR_REPO=https://github.com/zubtsov/tinyasr.git
ARG TINYASR_REF=v0.1.0
ARG GIT_COMMIT=""
ARG GIT_REF=""
ARG BUILT_AT=""
ARG DOCKER_IMAGE="ghcr.io/zubtsov/local-speech-server"
ARG DOCKER_TAG=""
ARG BUILD_SOURCE=""
ARG BUILD_RUN_ID=""
ARG BUILD_URL=""
ARG PIPELINE_URL="https://github.com/zubtsov/local-speech-server/actions/workflows/publish.yml"
RUN ldconfig && mkdir -p /data/voices /data/tinyasr /data/huggingface /data/cache \
    && python - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

tinyasr_commit = Path("/tmp/tinyasr-commit").read_text("utf-8").strip() or None
tinyasr_repo = os.environ.get("TINYASR_REPO", "").strip().rstrip("/")
if tinyasr_repo.endswith(".git"):
    tinyasr_repo = tinyasr_repo[:-4]
built_at = os.environ.get("BUILT_AT", "").strip() or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
run_id = os.environ.get("BUILD_RUN_ID", "").strip() or None
info = {
    "name": "local-speech-server",
    "git_commit": os.environ.get("GIT_COMMIT", "").strip() or None,
    "git_ref": os.environ.get("GIT_REF", "").strip() or None,
    "docker_image": os.environ.get("DOCKER_IMAGE", "").strip() or None,
    "docker_tag": os.environ.get("DOCKER_TAG", "").strip() or None,
    "docker_target": "runtime-cuda",
    "built_at": built_at,
    "build_source": os.environ.get("BUILD_SOURCE", "").strip() or ("ci" if run_id else "local"),
    "repo_url": "https://github.com/zubtsov/local-speech-server",
    "pipeline_url": os.environ.get("PIPELINE_URL", "").strip() or None,
    "build_run_id": run_id,
    "build_run_url": os.environ.get("BUILD_URL", "").strip() or None,
    "subcomponents": {
        "tinyasr": {
            "name": "tinyasr",
            "version": os.environ.get("TINYASR_REF", "").strip() or None,
            "git_commit": tinyasr_commit,
            "repo_url": tinyasr_repo or None,
            "pipeline_url": "https://github.com/zubtsov/tinyasr/actions/workflows/release.yml",
        }
    },
}
Path("/app/build-info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
PY
RUN rm -f /tmp/tinyasr-commit

ENV PATH="/app/.venv/bin:${PATH}" \
    LOCAL_SPEECH_BUILD_INFO_FILE="/app/build-info.json" \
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
    PYTHONDONTWRITEBYTECODE="1" \
    PYTHONUNBUFFERED="1"

VOLUME ["/data"]
EXPOSE 7900

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port=os.environ.get('LOCAL_SPEECH_PORT','7900'); urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3)"]

ENTRYPOINT ["local-speech-server"]

# Default Stage 6: thin CPU runtime (<500 MB) with TinyASR, Piper EN/DE/RU, Kartoffel Nano,
# and minimal audio-only ffmpeg. Zero voice models are baked into the image — all models
# download lazily on first run into the shared /data volume.
FROM python:3.14-slim-bookworm AS runtime
WORKDIR /app
COPY --from=venv-builder /app/.venv /app/.venv
COPY --from=ffmpeg-builder /out/bin/ffmpeg /usr/local/bin/ffmpeg
COPY --from=tinyasr-builder /src/target/release/libtinyasr.so /usr/local/lib/libtinyasr.so
COPY --from=tinyasr-builder /src/LICENSE /usr/local/share/tinyasr-LICENSE
COPY --from=tinyasr-builder /src/.tinyasr-commit /tmp/tinyasr-commit
ARG TINYASR_REPO=https://github.com/zubtsov/tinyasr.git
ARG TINYASR_REF=v0.1.0
ARG FFMPEG_VERSION=7.1.1
ARG GIT_COMMIT=""
ARG GIT_REF=""
ARG BUILT_AT=""
ARG DOCKER_IMAGE="ghcr.io/zubtsov/local-speech-server"
ARG DOCKER_TAG=""
ARG BUILD_SOURCE=""
ARG BUILD_RUN_ID=""
ARG BUILD_URL=""
ARG PIPELINE_URL="https://github.com/zubtsov/local-speech-server/actions/workflows/publish.yml"
RUN ldconfig && mkdir -p /data/voices /data/tinyasr /data/huggingface /data/cache \
    && python - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

tinyasr_commit = Path("/tmp/tinyasr-commit").read_text("utf-8").strip() or None
tinyasr_repo = os.environ.get("TINYASR_REPO", "").strip().rstrip("/")
if tinyasr_repo.endswith(".git"):
    tinyasr_repo = tinyasr_repo[:-4]
built_at = os.environ.get("BUILT_AT", "").strip() or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
run_id = os.environ.get("BUILD_RUN_ID", "").strip() or None
info = {
    "name": "local-speech-server",
    "git_commit": os.environ.get("GIT_COMMIT", "").strip() or None,
    "git_ref": os.environ.get("GIT_REF", "").strip() or None,
    "docker_image": os.environ.get("DOCKER_IMAGE", "").strip() or None,
    "docker_tag": os.environ.get("DOCKER_TAG", "").strip() or None,
    "docker_target": "runtime",
    "built_at": built_at,
    "build_source": os.environ.get("BUILD_SOURCE", "").strip() or ("ci" if run_id else "local"),
    "repo_url": "https://github.com/zubtsov/local-speech-server",
    "pipeline_url": os.environ.get("PIPELINE_URL", "").strip() or None,
    "build_run_id": run_id,
    "build_run_url": os.environ.get("BUILD_URL", "").strip() or None,
    "subcomponents": {
        "tinyasr": {
            "name": "tinyasr",
            "version": os.environ.get("TINYASR_REF", "").strip() or None,
            "git_commit": tinyasr_commit,
            "repo_url": tinyasr_repo or None,
            "pipeline_url": "https://github.com/zubtsov/tinyasr/actions/workflows/release.yml",
        },
        "ffmpeg": {
            "name": "ffmpeg",
            "version": os.environ.get("FFMPEG_VERSION", "").strip() or None,
        },
    },
}
Path("/app/build-info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
PY
RUN rm -f /tmp/tinyasr-commit

ENV PATH="/app/.venv/bin:${PATH}" \
    LOCAL_SPEECH_BUILD_INFO_FILE="/app/build-info.json" \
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
    PYTHONDONTWRITEBYTECODE="1" \
    PYTHONUNBUFFERED="1"

VOLUME ["/data"]
EXPOSE 7900

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port=os.environ.get('LOCAL_SPEECH_PORT','7900'); urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3)"]

ENTRYPOINT ["local-speech-server"]
