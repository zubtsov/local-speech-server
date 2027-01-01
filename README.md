# local-speech-server

Local **EN / DE / RU** speech-to-text (STT) and text-to-speech (TTS) Python library, loopback HTTP server, and Piper voice downloader CLI.

## Features

- **STT:**
  - `tinyasr` (default) — pluggable [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) INT4 CPU ctypes loader (`dkaraush/tinyasr`, Apache-2.0).
  - `faster-whisper` (`--extra whisper` / `:whisper-cuda` Docker tag) — with CUDA 12 + automatic CPU fallback.
- **TTS:**
  - `piper` (`--extra piper` / `--extra server`) — fast local ONNX voices (`rhasspy/piper-voices` EN/DE/RU + `vishalrao8/piper-jarvis-high` `en_GB-jarvis-high`), auto-downloaded lazily on first use or via `local-speech-download-voices` CLI.
  - `kartoffel-nano` (`--extra kartoffel-tts` / `--extra server`) — Kartoffel TinyVoca Nano (German-only CPU ONNX).
- **Lightweight core package:** installing `local-speech-server` without extras only pulls the pure-Python HTTP/client/dialogue/catalogue helpers (so thin clients like `pi-web-voice` stay tiny).
- **Loopback HTTP server (`local-speech-server`):** serves `/healthz`, `/readyz`, `/v1/status`, `/v1/stt/transcribe`, `/v1/tts/synthesize`, `/v1/tts/plan`, `/v1/tts/test` plus matching `HttpTranscriber` and `HttpSpeaker` clients.

## Quick start

```bash
# Install the thin CPU server (TinyASR + Piper + Kartoffel Nano)
uv tool install "local-speech-server[server] @ git+https://github.com/zubtsov/local-speech-server"

# Or include faster-whisper + PyAV as well
uv tool install "local-speech-server[full] @ git+https://github.com/zubtsov/local-speech-server"

# Download default Piper EN/DE/RU voices
local-speech-download-voices

# Start loopback speech server on http://127.0.0.1:7900 (defaults to tinyasr STT and piper TTS)
local-speech-server --stt-model tinyasr --tts-engine piper
```

## Docker containers (lazy first-run model loading into a shared named volume)

No voice models are baked into the container images. Mount a shared Docker named volume (e.g. `local-speech-data:/data`) so TinyASR, Piper (including `en_GB-jarvis-high`), Kartoffel Nano, and Whisper models download once on first use and are reused across container restarts and multiple instances.

> **Security:** the HTTP API has no built-in user authentication. Images bind `0.0.0.0` inside the container so published ports work; always publish to host loopback (`-p 127.0.0.1:7900:7900`) and never expose port 7900 directly to untrusted networks without a firewall or authenticating reverse proxy.

```bash
# Thin CPU image (<500 MB, linux/amd64 & linux/arm64): TinyASR + Piper EN/DE/RU + Kartoffel Nano
docker run --rm -p 127.0.0.1:7900:7900 -v local-speech-data:/data \
  ghcr.io/zubtsov/local-speech-server:latest --stt-model tinyasr --tts-engine piper

# Optional GPU image for faster-whisper models (linux/amd64 only; shares the same /data named volume)
docker run --rm --gpus all -p 127.0.0.1:7900:7900 -v local-speech-data:/data \
  ghcr.io/zubtsov/local-speech-server:whisper-cuda --stt-model large-v3-turbo --tts-engine piper
```

## Optional TinyASR backend

[`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) is licensed under **Apache-2.0**. On Windows x64, selecting `--stt-model tinyasr` automatically downloads and SHA-256-verifies `tinyasr.dll` from [`zubtsov/tinyasr` GitHub Releases](https://github.com/zubtsov/tinyasr/releases) into `~/.local-speech-server/tinyasr/`, and downloads the INT4 model packs lazily from [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR). Prebuilt binaries for Windows, macOS, and Linux are published in [`zubtsov/tinyasr` releases](https://github.com/zubtsov/tinyasr/releases), and you can point `LOCAL_SPEECH_TINYASR_DLL` (or `WILHELM_TINYASR_DLL`) to your downloaded or self-compiled shared library on any platform (`tinyasr.dll`, `libtinyasr.dylib`, or `libtinyasr.so`).

## Development

```bash
uv sync --extra full
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

To enable the tracked pre-commit hook (runs `ruff check` and `ruff format --check` on staged Python files):

```bash
git config core.hooksPath .githooks
```

## License

MIT — see [LICENSE](LICENSE).
