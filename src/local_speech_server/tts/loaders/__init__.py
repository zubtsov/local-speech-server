"""Real (lazy-importing) loaders for the optional Hugging Face TTS engines.

Handle protocol consumed by :class:`local_speech_server.speech.Speaker`:

* NeuTTS Mini / Kartoffel TinyVoca Nano:
  ``handle.synthesize(text, language=lang, speaker=name)``
  -> ``(samples, sample_rate)``; NeuTTS handles additionally support
  ``add_voice(...)`` for cloned reference voices
"""

from local_speech_server.tts.loaders.kartoffel import KartoffelHandle, load_kartoffel_model
from local_speech_server.tts.loaders.neutts import NeuttsHandle, load_neutts_model

__all__ = [
    "KartoffelHandle",
    "NeuttsHandle",
    "load_kartoffel_model",
    "load_neutts_model",
]
