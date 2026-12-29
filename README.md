# local-speech-server

Local **EN / DE / RU** speech-to-text (STT) and text-to-speech (TTS) Python library, loopback HTTP server, and Piper voice downloader CLI.

## Features

- **STT:** [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (with Windows CUDA 12 DLL preload + automatic CPU fallback) and an optional pluggable [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) ctypes loader.
- **TTS:**
  - `piper` — fast local ONNX voices (`rhasspy/piper-voices`, EN/DE/RU) + `local-speech-download-voices` CLI.
  - `neutts-mini` (`--extra neutts-tts`) — Neuphonic NeuTTS Mini 1 (EN/DE CPU + `.wav` reference voice cloning with `.mtv` cache + Hugging Face gated-model auth helper).
  - `kartoffel-nano` (`--extra kartoffel-tts`) — Kartoffel TinyVoca Nano (German-only CPU ONNX).
- **Speech helpers:** `SentenceSplitter`, markdown stripping, EN/DE/RU language detection, `"new session"` voice-command parser, reply language planner, and rolling WAV store.
- **Loopback HTTP server (`local-speech-server`):** serves `/healthz`, `/readyz`, `/v1/status`, `/v1/stt/transcribe`, `/v1/tts/synthesize`, `/v1/tts/plan`, `/v1/tts/test`, `/v1/auth/hf`, `/v1/auth/hf/token` plus matching `HttpTranscriber` and `HttpSpeaker` clients.

## Quick start

```bash
# Install with Piper (default, no extra deps)
uv tool install git+https://github.com/zubtsov/local-speech-server

# Or include NeuTTS Mini 1 / Kartoffel Nano extras
uv tool install "local-speech-server[neutts-tts] @ git+https://github.com/zubtsov/local-speech-server"

# Download default Piper EN/DE/RU voices
local-speech-download-voices

# Start loopback speech server on http://127.0.0.1:7900
local-speech-server --stt-model small --tts-engine piper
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
