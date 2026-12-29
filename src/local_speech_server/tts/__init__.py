"""Optional Hugging Face TTS engines (NeuTTS, Kartoffel).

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
    NEUTTS_DEFAULT_VOICES,
    NEUTTS_HF_MODEL_ID,
    NEUTTS_LANGUAGES,
    NEUTTS_VOICES,
)
from local_speech_server.tts.engines import (
    TTS_ENGINES,
    engine_info,
    engine_languages,
    missing_engine_modules,
    normalize_engine_id,
    tts_engine_ids,
)
from local_speech_server.tts.loaders import (
    NeuttsHandle,
    load_kartoffel_model,
    load_neutts_model,
)
from local_speech_server.tts.references import (
    discover_reference_wavs,
    neutts_clone_path,
    normalize_reference_name,
    reference_language_from_filename,
    sidecar_transcript,
)
from local_speech_server.tts.runtime import (
    TtsDependencyMissingError,
    root_cause_text,
)
from local_speech_server.tts.wav import (
    flatten_samples,
    read_wav_floats,
    write_pcm16_wav,
)

__all__ = [
    "BUILTIN_VOICE_BANKS",
    "KARTOFFEL_DEFAULT_VOICES",
    "KARTOFFEL_HF_MODEL_ID",
    "KARTOFFEL_LANGUAGES",
    "KARTOFFEL_VOICE_KINDS",
    "KARTOFFEL_VOICES",
    "NEUTTS_DEFAULT_VOICES",
    "NEUTTS_HF_MODEL_ID",
    "NEUTTS_LANGUAGES",
    "NEUTTS_VOICES",
    "TTS_ENGINES",
    "NeuttsHandle",
    "TtsDependencyMissingError",
    "discover_reference_wavs",
    "engine_info",
    "engine_languages",
    "flatten_samples",
    "load_kartoffel_model",
    "load_neutts_model",
    "missing_engine_modules",
    "neutts_clone_path",
    "normalize_engine_id",
    "normalize_reference_name",
    "read_wav_floats",
    "reference_language_from_filename",
    "root_cause_text",
    "sidecar_transcript",
    "tts_engine_ids",
    "write_pcm16_wav",
]
