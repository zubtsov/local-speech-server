"""NeuTTS Mini 1 loader (gated model, CPU-only native runtime)."""

from __future__ import annotations

from local_speech_server.tts.builtin_voices import (
    NEUTTS_HF_MODEL_ID,
    NEUTTS_SAMPLE_RATE,
)
from local_speech_server.tts.runtime import (
    NEUTTS_GATED_HINT,
    NEUTTS_TTS_INSTALL_HINT,
    TtsDependencyMissingError,
)
from local_speech_server.tts.wav import flatten_samples


class NeuttsHandle:
    """Speaker-facing wrapper around a ``NeuTTSMini`` instance.

    ``infer(text, speaker=..., language=...)`` returns a float32 numpy
    waveform at 24 kHz; the wrapper normalizes it to the
    ``(samples, sample_rate)`` protocol Speaker consumes.
    """

    def __init__(self, api, sample_rate: int = NEUTTS_SAMPLE_RATE):
        self._api = api
        self.sample_rate = int(getattr(api, "sample_rate", None) or sample_rate)

    def add_voice(
        self,
        name: str,
        audio,
        transcript: str,
        language: str | None = None,
        save_as=None,
    ) -> None:
        """Clone/load one reference voice on the underlying ``NeuTTSMini``."""
        self._api.add_voice(
            name,
            audio=audio,
            transcript=transcript,
            language=language,
            save_as=save_as,
        )

    def synthesize(
        self,
        text: str,
        language: str | None = None,
        speaker: str | None = None,
    ) -> tuple[list[float], int]:
        wav = self._api.infer(text, speaker=speaker, language=language)
        return flatten_samples(wav), self.sample_rate


def load_neutts_model() -> NeuttsHandle:
    """Load NeuTTS Mini 1 (downloads the gated model on first use).

    CPU-only by design (upstream's native runtime). The model repo is
    gated, so first use needs the licence accepted for the account
    ``hf auth login``/``HF_TOKEN`` provides; telemetry is disabled
    (upstream otherwise sends anonymous daily usage counts). Opening the
    model here also *downloads* it (~80 MB), so callers load it once and
    cache the handle (Speaker does).
    """
    try:
        from neutts import NeuTTSMini
    except Exception as exc:
        raise TtsDependencyMissingError(
            f"NeuTTS Mini 1 ({NEUTTS_HF_MODEL_ID}) needs the neutts "
            f"package; {NEUTTS_TTS_INSTALL_HINT}."
        ) from exc
    try:
        api = NeuTTSMini(telemetry=False)
    except PermissionError as exc:
        # Gated repo without (accepted) credentials: upstream raises
        # PermissionError with an access explanation. Convert to the
        # global missing-dependency error so the turn reports the
        # remedy once instead of once per language/sentence.
        raise TtsDependencyMissingError(f"{NEUTTS_GATED_HINT} ({exc}).") from exc
    except (ImportError, OSError) as exc:
        # e.g. the native engine library cannot load (no wheel for
        # this platform and the source build's C++20 compiler absent).
        raise TtsDependencyMissingError(
            f"NeuTTS Mini 1's native engine could not be loaded ({exc}); "
            f"{NEUTTS_TTS_INSTALL_HINT} (on a platform without a "
            "prebuilt wheel the source build needs a C++20 compiler -- "
            "see github.com/neuphonic/neutts)."
        ) from exc
    return NeuttsHandle(api)
