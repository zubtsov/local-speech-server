"""Local EN/DE/RU STT/TTS library and HTTP server."""

__version__ = "0.1.0"

from local_speech_server.dialogue import parse_new_session_command, plan_reply_language
from local_speech_server.hf_auth import GatedModelSpec, HfAccessStatus, HfModelAccessManager
from local_speech_server.languages import SUPPORTED_LANGUAGES, normalize_language
from local_speech_server.speech import (
    SentenceSplitter,
    Speaker,
    Transcriber,
    Transcription,
    VoiceMissingError,
    detect_text_language,
    strip_markdown_for_speech,
)
from local_speech_server.speech.http_client import HttpSpeaker, HttpTranscriber
from local_speech_server.speech.server import build_speech_app, serve_speech_server

__all__ = [
    "__version__",
    "GatedModelSpec",
    "HfAccessStatus",
    "HfModelAccessManager",
    "HttpSpeaker",
    "HttpTranscriber",
    "SUPPORTED_LANGUAGES",
    "SentenceSplitter",
    "Speaker",
    "Transcriber",
    "Transcription",
    "VoiceMissingError",
    "build_speech_app",
    "detect_text_language",
    "normalize_language",
    "parse_new_session_command",
    "plan_reply_language",
    "serve_speech_server",
    "strip_markdown_for_speech",
]
