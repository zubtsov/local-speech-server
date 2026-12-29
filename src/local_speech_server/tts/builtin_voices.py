"""Built-in voice catalogues for NeuTTS Mini and Kartoffel TinyVoca Nano.

These engines ship their speakers inside the model snapshot rather than
as files in ``voices/``. The catalogues here drive validation, errors and
the UI voice dropdowns.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

# ---------------------------------------------------------------------------
# NeuTTS Mini 1 (en/de only)
# ---------------------------------------------------------------------------

NEUTTS_HF_MODEL_ID = "neuphonic/neutts-mini-1"
NEUTTS_LANGUAGES: tuple[str, ...] = ("en", "de")
NEUTTS_VOICES: dict[str, tuple[str, ...]] = {
    "en": ("amelia", "oscar"),
    "de": ("jonas", "lena", "felix"),
}
NEUTTS_DEFAULT_VOICES: dict[str, str] = {lang: voices[0] for lang, voices in NEUTTS_VOICES.items()}
NEUTTS_SAMPLE_RATE = 24000


def normalize_neutts_voice_name(voice: str | Path) -> str:
    """Built-in NeuTTS Mini speaker name for a name/stem/path.

    ``amelia.mtv`` (the packaged voice file) normalizes to ``amelia``.
    ``.wav`` cloning references are handled separately by Speaker from
    ``voices_dir`` (they are not built-in speaker names).
    """
    name = Path(str(voice)).name.strip()
    if name.lower().endswith(".wav"):
        known = ", ".join(sorted(v for vs in NEUTTS_VOICES.values() for v in vs))
        raise ValueError(
            f"{name!r} is a .wav cloning reference, not a built-in NeuTTS Mini 1 speaker ({known})"
        )
    if name.lower().endswith(".mtv"):
        name = name[: -len(".mtv")]
    return name.lower()


# ---------------------------------------------------------------------------
# Kartoffel TinyVoca Nano (German only)
# ---------------------------------------------------------------------------

KARTOFFEL_HF_MODEL_ID = "SebastianBodza/Kartoffel-TinyVoca-Nano"
KARTOFFEL_LANGUAGES: tuple[str, ...] = ("de",)
# Built-in Kartoffel TinyVoca Nano speaker ids in upstream config.json order.
KARTOFFEL_VOICES: dict[str, tuple[str, ...]] = {
    "de": tuple(
        (
            "f01 f02 f03 f04 f05 f06 f07 f11 f12 f13 f14 f15 f16 f18 f19 f20 "
            "f21 f24 f25 f26 f27 f28 f29 f30 f31 f32 "
            "m02 m03 m04 m06 m07 m08 m09 m10 m11 m12 m13 m14 m15 m16 m17 m20 "
            "m21 m22 m24 m25 m26 m27 m29 m30 m32 "
            "s01 s02 s03 s04 s05 s06 s07 s08 s09 s10 s11 s12 s13 s14 s15 s16 "
            "s17 s18 s19 s20 s21 s22 s23"
        ).split()
    ),
}
KARTOFFEL_DEFAULT_VOICES: dict[str, str] = {"de": "m10"}
# Display kind per built-in Kartoffel voice (upstream's f05 checkpoint row is male).
KARTOFFEL_VOICE_KINDS: dict[str, str] = {
    voice: (
        "male"
        if voice == "f05"
        else {"f": "female", "m": "male", "s": "studio/narrator"}.get(voice[:1], "built-in")
    )
    for voice in KARTOFFEL_VOICES["de"]
}
KARTOFFEL_SAMPLE_RATE = 24000
KARTOFFEL_MAX_TOKENS = 512
KARTOFFEL_MAX_FRAMES = 3000
KARTOFFEL_SNAPSHOT_PATTERNS: tuple[str, ...] = (
    "config.json",
    "onnx/acoustic.onnx",
    "onnx/vocoder.onnx",
    "src/tiny_voca/__init__.py",
    "src/tiny_voca/text.py",
    "src/dizione/**",
)


def normalize_kartoffel_voice_name(voice: str | Path) -> str:
    """Built-in Kartoffel speaker id for a name/stem/path (``M10`` -> ``m10``)."""
    name = Path(str(voice)).name.strip()
    if name.lower().endswith((".wav", ".onnx")):
        raise ValueError(
            f"{name!r} is not a Kartoffel TinyVoca Nano voice; its voices "
            "are built-in German speaker ids (e.g. m10, f01, s01 -- 74 in "
            "the voice dropdown), not .wav/.onnx files"
        )
    return name.lower()


# ---------------------------------------------------------------------------
# Shared bank description consumed by the speaker and the UI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BuiltinVoiceBank:
    """One engine whose voices are built-in speaker ids, not files."""

    engine_id: str
    product_name: str
    languages: tuple[str, ...]
    voices: dict[str, tuple[str, ...]]
    defaults: dict[str, str]
    normalize: Callable[[str | Path], str]

    @cached_property
    def voice_languages(self) -> dict[str, str]:
        return {voice: lang for lang, voices in self.voices.items() for voice in voices}

    def language_of(self, voice: str | Path | None) -> str | None:
        if not voice:
            return None
        try:
            name = self.normalize(voice)
        except ValueError:
            return None
        return self.voice_languages.get(name)


NEUTTS_BANK = BuiltinVoiceBank(
    engine_id="neutts-mini",
    product_name="NeuTTS Mini 1",
    languages=NEUTTS_LANGUAGES,
    voices=NEUTTS_VOICES,
    defaults=NEUTTS_DEFAULT_VOICES,
    normalize=normalize_neutts_voice_name,
)
KARTOFFEL_BANK = BuiltinVoiceBank(
    engine_id="kartoffel-nano",
    product_name="Kartoffel TinyVoca Nano",
    languages=KARTOFFEL_LANGUAGES,
    voices=KARTOFFEL_VOICES,
    defaults=KARTOFFEL_DEFAULT_VOICES,
    normalize=normalize_kartoffel_voice_name,
)
BUILTIN_VOICE_BANKS: dict[str, BuiltinVoiceBank] = {
    NEUTTS_BANK.engine_id: NEUTTS_BANK,
    KARTOFFEL_BANK.engine_id: KARTOFFEL_BANK,
}
