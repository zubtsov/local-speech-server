# local-speech-server

Local **EN / DE / RU** speech-to-text (STT) and text-to-speech (TTS) Python library, loopback HTTP server, and Piper voice downloader CLI.

## Features

- **STT:** [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (with Windows CUDA 12 DLL preload + automatic CPU fallback) and an optional pluggable [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) ctypes loader.
- **TTS:**
  - `piper` — fast local ONNX voices (`rhasspy/piper-voices` EN/DE/RU + `vishalrao8/piper-jarvis-high` `en_GB-jarvis-high`), auto-downloaded lazily on first use or via `local-speech-download-voices` CLI.
  - `kartoffel-nano` (`--extra kartoffel-tts`) — Kartoffel TinyVoca Nano (German-only CPU ONNX).
- **Speech helpers:** `SentenceSplitter`, markdown stripping, EN/DE/RU language detection, `"new session"` voice-command parser, reply language planner, and rolling WAV store.
- **Loopback HTTP server (`local-speech-server`):** serves `/healthz`, `/readyz`, `/v1/status`, `/v1/stt/transcribe`, `/v1/tts/synthesize`, `/v1/tts/plan`, `/v1/tts/test` plus matching `HttpTranscriber` and `HttpSpeaker` clients.

## Quick start

```bash
# Install with Piper (default, no extra deps)
uv tool install git+https://github.com/zubtsov/local-speech-server

# Or include Kartoffel Nano extras
uv tool install "local-speech-server[kartoffel-tts] @ git+https://github.com/zubtsov/local-speech-server"

# Download default Piper EN/DE/RU voices
local-speech-download-voices

# Start loopback speech server on http://127.0.0.1:7900 (defaults to tinyasr STT and piper TTS)
local-speech-server --stt-model tinyasr --tts-engine piper
```

## Docker container (host GPU + lazy first-run model loading)

No voice models are baked into the container image; Whisper, TinyASR, Piper (including `en_GB-jarvis-high`), and Kartoffel Nano models download lazily on first run into `/data`:

```bash
# With host NVIDIA GPU (falls back to CPU automatically if unavailable)
docker run --rm --gpus all -p 127.0.0.1:7900:7900 -v local-speech-data:/data \
  ghcr.io/zubtsov/local-speech-server:latest --stt-model large-v3-turbo --tts-engine piper

# CPU-only host
docker run --rm -p 127.0.0.1:7900:7900 -v local-speech-data:/data \
  ghcr.io/zubtsov/local-speech-server:latest --stt-model tinyasr --tts-engine piper
```

## Optional TinyASR backend

[`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) is licensed under **Apache-2.0**. On Windows x64, selecting `--stt-model tinyasr` automatically downloads and SHA-256-verifies `tinyasr.dll` from [`zubtsov/tinyasr` GitHub Releases](https://github.com/zubtsov/tinyasr/releases) into `~/.local-speech-server/tinyasr/`, and downloads the INT4 model packs lazily from [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR). You can also point `LOCAL_SPEECH_TINYASR_DLL` (or `WILHELM_TINYASR_DLL`) to your own compiled shared library on any platform.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

## License

MIT — see [LICENSE](LICENSE).
