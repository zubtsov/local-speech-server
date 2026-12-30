"""Real (lazy-importing) loaders for the optional Hugging Face TTS engines.

Handle protocol consumed by :class:`local_speech_server.speech.Speaker`:

* Kartoffel TinyVoca Nano:
  ``handle.synthesize(text, language=lang, speaker=name)``
  -> ``(samples, sample_rate)``
"""

from local_speech_server.tts.loaders.kartoffel import KartoffelHandle, load_kartoffel_model

__all__ = [
    "KartoffelHandle",
    "load_kartoffel_model",
]
