"""Optional Hugging Face TTS engine metadata and selection helpers.

The catalogue drives CLI choices, UI dropdowns and language guardrails.
Each engine has the same per-language "voice" concept handled by
:class:`local_speech_server.speech.Speaker`:

* Piper -- local ONNX voices from the rhasspy catalogue;
* NeuTTS Mini 1 (default) -- built-in en/de voices plus cloned references
  from ``voices/*.wav``, CPU-only, gated model;
* Kartoffel TinyVoca Nano -- built-in German voices, ONNX CPU.

Two engines deliberately cover only a subset of en/de/ru (NeuTTS Mini:
en/de; Kartoffel TinyVoca Nano: de). Callers must not offer or feed them
languages they do not speak; the UI disables those choices, the turn
loop asks Pi to answer in a supported language, and the speaker skips
unsupported sentences as text-only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from local_speech_server.languages import SUPPORTED_LANGUAGES
from local_speech_server.tts.builtin_voices import (
    KARTOFFEL_HF_MODEL_ID,
    KARTOFFEL_LANGUAGES,
    NEUTTS_HF_MODEL_ID,
    NEUTTS_LANGUAGES,
)

logger = logging.getLogger(__name__)

_ENGINE_ALIASES = {
    "piper": "piper",
    "neutts": "neutts-mini",
    "neutts-mini": "neutts-mini",
    "neutts-mini-1": "neutts-mini",
    "neuttsmini": "neutts-mini",
    "neu-tts": "neutts-mini",
    "neu-tts-mini": "neutts-mini",
    "neuphonic-neutts": "neutts-mini",
    "neuphonic/neutts-mini": "neutts-mini",
    "neuphonic/neutts-mini-1": "neutts-mini",
    "kartoffel": "kartoffel-nano",
    "kartoffel-nano": "kartoffel-nano",
    "kartoffel-tinyvoca": "kartoffel-nano",
    "kartoffel-tinyvoca-nano": "kartoffel-nano",
    "tinyvoca": "kartoffel-nano",
    "tinyvoca-nano": "kartoffel-nano",
    "tiny-voca": "kartoffel-nano",
    "tiny-voca-nano": "kartoffel-nano",
    "sebastianbodza/kartoffel-tinyvoca-nano": "kartoffel-nano",
}


@dataclass(frozen=True)
class TtsEngineInfo:
    """One selectable speech engine (Piper or an HF model family)."""

    id: str
    label: str
    #: Hugging Face repo id(s) behind the engine, keyed by language
    #: (empty for Piper, whose voices live in the rhasspy catalogue).
    hf_model_ids: dict[str, str]
    description: str
    #: Of this app's languages (en/de/ru), the ones this engine can
    #: actually speak. Every engine covers all three except NeuTTS
    #: Mini 1 (en/de only) and Kartoffel TinyVoca Nano (de only) --
    #: callers must not offer/feed the others.
    languages: tuple[str, ...] = SUPPORTED_LANGUAGES
    #: Top-level Python packages this engine's optional extra provides,
    #: used to warn when switching to an engine whose extra is not synced.
    required_modules: tuple[str, ...] = ()
    #: Optional pyproject extra name installing ``required_modules``.
    extra_name: str | None = None
    #: Status note appended when switching to this engine in the UI.
    switch_note: str = ""
    #: Background warmup scope printed at startup for optional engines.
    warmup_scope: str = ""
    #: True when the engine's Hugging Face repo requires license acceptance / token.
    gated: bool = False

    @property
    def short_name(self) -> str:
        """Human-readable engine name without the catalogue tagline."""
        return self.label.split(" \u2014 ")[0].split(" (")[0]


TTS_ENGINES: tuple[TtsEngineInfo, ...] = (
    TtsEngineInfo(
        id="piper",
        label="Piper \u2014 local ONNX voices, fastest on CPU",
        hf_model_ids={},
        description=(
            "One small ONNX voice per language from the Piper catalogue; "
            "realtime-or-faster on CPU, no extra dependencies."
        ),
    ),
    TtsEngineInfo(
        id="neutts-mini",
        label=(
            "NeuTTS Mini 1 (Hugging Face, default) \u2014 "
            "neuphonic/neutts-mini-1, on-device CPU voices (en/de only, no Russian)"
        ),
        hf_model_ids={lang: NEUTTS_HF_MODEL_ID for lang in NEUTTS_LANGUAGES},
        description=(
            "Neuphonic's small on-device model (~37M params, ~80 MB, "
            "24 kHz, CPU only -- no torch/GPU): built-in English/German "
            "voices and voice cloning from short reference .wav files "
            "in voices/ (cloned before startup). No Russian: Pi is "
            "asked to answer in English/German instead. Gated HF model "
            "(needs the neutts-tts extra, licence acceptance + hf auth "
            "login); NeuTTS Open License 1.1."
        ),
        languages=NEUTTS_LANGUAGES,
        required_modules=("neutts",),
        extra_name="neutts-tts",
        switch_note=(
            "NeuTTS Mini 1 speaks English/German only \u2014 Pi is "
            "asked to answer in English/German instead of Russian "
            "(no Russian in the voice dropdowns)."
        ),
        warmup_scope=(
            "German voices share this model; no Russian (Pi answers in English/German instead)."
        ),
        gated=True,
    ),
    TtsEngineInfo(
        id="kartoffel-nano",
        label=(
            "Kartoffel TinyVoca Nano (Hugging Face) \u2014 "
            "SebastianBodza/Kartoffel-TinyVoca-Nano, tiny ONNX CPU voices "
            "(German only, no English/Russian)"
        ),
        hf_model_ids={lang: KARTOFFEL_HF_MODEL_ID for lang in KARTOFFEL_LANGUAGES},
        description=(
            "Tiny German-only ONNX model (6.8M params, 74 built-in "
            "voices, 24 kHz, CC-BY-4.0): CPU-only via ONNX Runtime, "
            "~15x realtime. No English/Russian: Pi is asked to answer "
            "in German instead. Downloads ~60 MB (graphs + G2P "
            "frontend) on first use (needs the kartoffel-tts extra)."
        ),
        languages=KARTOFFEL_LANGUAGES,
        required_modules=("onnxruntime", "huggingface_hub", "numpy"),
        extra_name="kartoffel-tts",
        switch_note=(
            "Kartoffel TinyVoca Nano speaks German only \u2014 Pi "
            "is asked to answer in German whatever language you "
            "use (no English or Russian in the voice dropdowns)."
        ),
        warmup_scope="Pi answers in German instead of English/Russian; German loads here.",
    ),
)


def normalize_engine_id(engine: str | None) -> str:
    """Map an engine name/alias to a canonical engine id (fallback piper)."""
    if not engine:
        return "piper"
    key = str(engine).strip().lower()
    return _ENGINE_ALIASES.get(key, "piper")


def parse_engine_id(value: str) -> str:
    """Validate and canonicalize a user-supplied engine id/alias.

    Unlike :func:`normalize_engine_id`, unknown values raise ``ValueError``
    instead of silently falling back to Piper, so CLI/env typos fail loudly.
    """
    key = str(value).strip().lower()
    engine = _ENGINE_ALIASES.get(key)
    if engine is None:
        known = ", ".join(tts_engine_ids())
        raise ValueError(
            f"unknown TTS engine {value!r}; expected one of {known} "
            "(or a known alias such as neutts or kartoffel)"
        )
    return engine


_ENGINE_INFO_BY_ID: dict[str, TtsEngineInfo] = {info.id: info for info in TTS_ENGINES}


def engine_info(engine: str | None) -> TtsEngineInfo:
    """Catalogue entry for an engine id/alias (unknown ids fall back to Piper)."""
    return _ENGINE_INFO_BY_ID.get(normalize_engine_id(engine), TTS_ENGINES[0])


def tts_engine_ids() -> list[str]:
    return [info.id for info in TTS_ENGINES]


def engine_languages(engine: str | None) -> tuple[str, ...]:
    """Of en/de/ru, the languages ``engine`` can speak (see TtsEngineInfo)."""
    return engine_info(engine).languages


def missing_engine_modules(engine: str) -> list[str]:
    """Top-level packages the engine needs that are not installed.

    Piper needs none (its runtime is a core dependency); the optional
    engines live in extras that ``start.ps1`` only syncs when the engine
    was requested at launch. Switching to an engine without its extra in
    the UI must warn instead of failing text-only at the first sentence.
    """
    import importlib.util

    missing: list[str] = []
    for name in engine_info(engine).required_modules:
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            logger.debug("find_spec failed for optional module %r", name, exc_info=True)
            spec = None
        if spec is None:
            missing.append(name)
    return missing
