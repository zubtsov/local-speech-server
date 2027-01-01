"""Optional Hugging Face TTS engine metadata and selection helpers.

The catalogue drives CLI choices, UI dropdowns and language guardrails.
Each engine has the same per-language "voice" concept handled by
:class:`local_speech_server.speech.Speaker`:

* Piper -- local ONNX voices from the rhasspy catalogue;
* Kartoffel TinyVoca Nano -- built-in German voices, ONNX CPU.

Kartoffel TinyVoca Nano deliberately covers only a subset of en/de/ru
(German only). Callers must not offer or feed it languages it does not
speak; the UI disables those choices, the turn loop asks Pi to answer
in a supported language, and the speaker skips unsupported sentences as
text-only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from local_speech_server.languages import SUPPORTED_LANGUAGES
from local_speech_server.tts.builtin_voices import (
    KARTOFFEL_HF_MODEL_ID,
    KARTOFFEL_LANGUAGES,
)

logger = logging.getLogger(__name__)

_ENGINE_ALIASES = {
    "piper": "piper",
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
    #: actually speak. Piper covers all three; Kartoffel TinyVoca Nano
    #: covers German only -- callers must not offer/feed the others.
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
    #: Whether this engine can emit incremental PCM chunks before synthesis completes.
    supports_streaming: bool = False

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
            "One small ONNX voice per language from the Piper catalogue; realtime-or-faster on CPU."
        ),
        required_modules=("piper_tts",),
        extra_name="piper",
        supports_streaming=True,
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
        supports_streaming=True,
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
            "(or a known alias such as kartoffel)"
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


def engine_supports_streaming(engine: str | None) -> bool:
    """True when ``engine`` supports incremental chunk streaming during synthesis."""
    return bool(engine_info(engine).supports_streaming)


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
