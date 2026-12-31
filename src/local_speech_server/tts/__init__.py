"""Optional Hugging Face TTS engines (Kartoffel).

The package is import-light: importing it pulls in no model-runtime modules.
Loaders import their heavy dependencies lazily on first use and raise
:class:`TtsDependencyMissingError` with the install command when an
optional extra is absent. Loader callables are injectable through
:class:`local_speech_server.speech.Speaker`, so tests never need the
optional runtimes installed.
"""

from local_speech_server.tts.builtin_voices import (
    BUILTIN_VOICE_BANKS,
    KARTOFFEL_DEFAULT_VOICES,
    KARTOFFEL_HF_MODEL_ID,
    KARTOFFEL_LANGUAGES,
    KARTOFFEL_VOICE_KINDS,
    KARTOFFEL_VOICES,
)
from local_speech_server.tts.engines import (
    TTS_ENGINES,
    engine_info,
    engine_languages,
    engine_supports_streaming,
    missing_engine_modules,
    normalize_engine_id,
    tts_engine_ids,
)
from local_speech_server.tts.loaders import (
    load_kartoffel_model,
)
from local_speech_server.tts.runtime import (
    TtsDependencyMissingError,
    root_cause_text,
)
from local_speech_server.tts.wav import (
    build_wav_bytes,
    flatten_samples,
    read_wav_floats,
    samples_to_pcm16_bytes,
    write_pcm16_wav,
)

__all__ = [
    "BUILTIN_VOICE_BANKS",
    "KARTOFFEL_DEFAULT_VOICES",
    "KARTOFFEL_HF_MODEL_ID",
    "KARTOFFEL_LANGUAGES",
    "KARTOFFEL_VOICE_KINDS",
    "KARTOFFEL_VOICES",
    "TTS_ENGINES",
    "TtsDependencyMissingError",
    "build_wav_bytes",
    "engine_info",
    "engine_languages",
    "engine_supports_streaming",
    "flatten_samples",
    "load_kartoffel_model",
    "missing_engine_modules",
    "normalize_engine_id",
    "read_wav_floats",
    "root_cause_text",
    "samples_to_pcm16_bytes",
    "tts_engine_ids",
    "write_pcm16_wav",
]
