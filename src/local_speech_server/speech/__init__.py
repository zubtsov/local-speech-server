"""Local speech: faster-whisper STT, Piper/HF TTS and text helpers.

Everything is lazy: importing this package does not load models, download
anything, or require a GPU. Models load on first use so the UI starts
instantly and ``--help`` works on any machine.
"""

from local_speech_server.speech.http_client import SpeechServerError
from local_speech_server.speech.speaker import Speaker, VoiceMissingError
from local_speech_server.speech.text import (
    SUPPORTED_LANGUAGES,
    SentenceSplitter,
    detect_text_language,
    normalize_language,
    split_text_for_streaming_tts,
    strip_markdown_for_speech,
)
from local_speech_server.speech.tinyasr import (
    TINYASR_MODEL_ID,
    TINYASR_MODEL_INFO,
    TinyAsrModelInfo,
    TinyAsrRuntime,
    ensure_tinyasr_library,
    is_tinyasr_model,
)
from local_speech_server.speech.whisper import (
    WHISPER_MODELS,
    Transcriber,
    Transcription,
    WhisperDependencyMissingError,
    WhisperDownloadError,
    WhisperModelInfo,
    whisper_model_names,
)

__all__ = [
    "SUPPORTED_LANGUAGES",
    "TINYASR_MODEL_ID",
    "TINYASR_MODEL_INFO",
    "WHISPER_MODELS",
    "SentenceSplitter",
    "Speaker",
    "SpeechServerError",
    "TinyAsrModelInfo",
    "TinyAsrRuntime",
    "Transcriber",
    "Transcription",
    "VoiceMissingError",
    "WhisperDependencyMissingError",
    "WhisperDownloadError",
    "WhisperModelInfo",
    "detect_text_language",
    "ensure_tinyasr_library",
    "is_tinyasr_model",
    "normalize_language",
    "split_text_for_streaming_tts",
    "strip_markdown_for_speech",
    "whisper_model_names",
]
