"""Dropdown option builders and per-engine voice metadata for the web UI."""

from __future__ import annotations

from pathlib import Path

from local_speech_server.languages import SUPPORTED_LANGUAGES, normalize_language
from local_speech_server.speech import (
    TINYASR_MODEL_INFO,
    WHISPER_MODELS,
    Speaker,
    is_tinyasr_model,
)
from local_speech_server.tts import (
    BUILTIN_VOICE_BANKS,
    KARTOFFEL_DEFAULT_VOICES,
    KARTOFFEL_VOICE_KINDS,
    KARTOFFEL_VOICES,
    NEUTTS_DEFAULT_VOICES,
    NEUTTS_VOICES,
    TTS_ENGINES,
    discover_reference_wavs,
    engine_languages,
    normalize_engine_id,
    reference_language_from_filename,
)
from local_speech_server.voices import (
    default_voice_stem,
    discover_voice_files,
    known_voices,
    resolve_voice_file,
    voice_is_downloaded,
    voice_language,
    voice_stem,
)

_LANG_NAMES = {"en": "English", "de": "Deutsch", "ru": "\u0420\u0443\u0441\u0441\u043a\u0438\u0439"}


def whisper_model_options(current: str | None) -> list[tuple[str, str]]:
    """(label, value) options for the speech-to-text model dropdown.

    Includes all built-in faster-whisper models plus Telegram's TinyASR.
    A custom model passed on the command line (``--whisper-model`` with
    any Hugging Face id/path) is included as a selectable entry so the
    dropdown always reflects -- and can return to -- the startup model.
    """
    options = [(info.label, info.name) for info in WHISPER_MODELS]
    options.append((TINYASR_MODEL_INFO.label, TINYASR_MODEL_INFO.name))
    current = (current or "").strip()
    if current and not is_tinyasr_model(current) and current not in {v for _l, v in options}:
        options.append((f"{current} (current / custom)", current))
    return options


def voice_options(
    voices_dir: Path, language: str, selected: str | None = None
) -> list[tuple[str, str]]:
    """(label, value) options for one language's Piper voice dropdown.

    Voices present in ``voices_dir`` come first (the catalogue default
    first of all), labelled by download state; the rest of the
    catalogue follows, labelled as not downloaded -- fetch those with
    ``wilhelm-kuenstlich-download-voices`` and restart the UI. Values
    are voice stems (``en_US-amy-medium``). A currently selected voice
    is always included, even if its files were removed since.
    """
    lang = normalize_language(language)
    default_stem = default_voice_stem(lang)
    known = known_voices(lang)
    canonical = {stem.lower(): stem for stem in known}
    order: list[str] = []
    seen: set[str] = set()

    def add(stem: str) -> None:
        # Known catalogue voices use their canonical casing; custom names
        # keep the on-disk spelling while deduplicating case-insensitively.
        canonical_stem = canonical.get(stem.lower(), stem)
        key = canonical_stem.lower()
        if key not in seen:
            seen.add(key)
            order.append(canonical_stem)

    discovered = [
        voice_stem(path.name)
        for path in discover_voice_files(voices_dir)
        if voice_language(path.name) == lang
    ]
    if any(stem.lower() == default_stem.lower() for stem in discovered):
        add(default_stem)
    for stem in sorted(discovered, key=str.lower):
        add(stem)
    if selected:
        selected_stem = voice_stem(selected)
        if voice_language(selected_stem) in (lang, None):
            add(selected_stem)
    for stem in known:
        add(stem)
    add(default_stem)

    options: list[tuple[str, str]] = []
    for stem in order:
        if voice_is_downloaded(voices_dir, stem):
            note = "downloaded"
        elif resolve_voice_file(voices_dir, f"{stem}.onnx").is_file():
            note = "model present, .onnx.json missing"
        else:
            note = "not downloaded"
        options.append((f"{stem} ({note})", stem))
    return options


def tts_engine_options() -> list[tuple[str, str]]:
    """(label, value) options for the speech-engine dropdown.

    Labels name the engine and its Hugging Face model(s) so the page
    itself documents what the choice downloads on first use.
    """
    return [(info.label, info.id) for info in TTS_ENGINES]


def spoken_language_options(engine: str | None = None) -> list[tuple[str, str]]:
    """Options for the "Voice (spoken reply)" language dropdown."""
    supported = engine_languages(engine)
    have = [lang for lang in SUPPORTED_LANGUAGES if lang in supported]
    return [
        (f"Auto-detect ({'/'.join(have)})", "auto"),
        *[(_LANG_NAMES[lang], lang) for lang in have],
    ]


def neutts_voice_options(language: str, voices_dir: Path | None = None) -> list[tuple[str, str]]:
    """(label, value) options for one language's NeuTTS Mini dropdown.

    Built-in speaker names of that language (catalogue/default first), plus
    any valid ``.wav`` voice references found in ``voices_dir`` (cloned by
    NeuTTS before startup). A language NeuTTS Mini does not speak (ru) gets
    a single disabled placeholder with an empty value -- the matching UI
    dropdown is rendered non-interactive, and an empty pick applies no
    voice.
    """
    lang = normalize_language(language)
    if lang not in NEUTTS_VOICES:
        return [
            (
                f"{lang.upper()} \u2014 not supported by NeuTTS Mini 1 "
                "(en/de only); Pi answers in English/German instead",
                "",
            )
        ]
    default = NEUTTS_DEFAULT_VOICES[lang]
    options = [
        (f"{voice} (built-in default)" if voice == default else f"{voice} (built-in)", voice)
        for voice in NEUTTS_VOICES[lang]
    ]
    if voices_dir is not None:
        options.extend(
            (f"{path.name} (cloned .wav reference)", path.name)
            for path in discover_reference_wavs(voices_dir)
            if reference_language_from_filename(path) in (None, lang)
        )
    return options


def kartoffel_voice_options(language: str) -> list[tuple[str, str]]:
    """(label, value) options for one language's Kartoffel TinyVoca Nano dropdown.

    Built-in German speaker ids (74; the default ``m10`` labelled as
    such). A language Kartoffel does not speak (en/ru) gets a single
    disabled placeholder with an empty value -- the matching UI
    dropdown is rendered non-interactive, and an empty pick applies
    no voice.
    """
    lang = normalize_language(language)
    if lang not in KARTOFFEL_VOICES:
        return [
            (
                f"{lang.upper()} \u2014 not supported by Kartoffel TinyVoca "
                "Nano (German only); Pi answers in German instead",
                "",
            )
        ]
    default = KARTOFFEL_DEFAULT_VOICES[lang]
    return [
        (
            f"{voice} ({KARTOFFEL_VOICE_KINDS.get(voice, 'built-in')}, "
            f"{'built-in default' if voice == default else 'built-in'})",
            voice,
        )
        for voice in KARTOFFEL_VOICES[lang]
    ]


def selected_voice_value(speaker: Speaker, language: str) -> str:
    """Dropdown value for a speaker's current voice selection for a language."""
    engine = normalize_engine_id(getattr(speaker, "engine", "piper"))
    filename = speaker.selected_filename(language)
    return Path(filename).stem if engine == "piper" else filename


def _match_choice(selected: str, values: list[str]) -> str:
    if selected in values:
        return selected
    return next((v for v in values if v and v.lower() == selected.lower()), selected)


_BUILTIN_DROPDOWN_UI = {
    "neutts-mini": ("en/de only", "English/German", neutts_voice_options),
    "kartoffel-nano": ("German only", "German", lambda lang, _dir: kartoffel_voice_options(lang)),
}


def _builtin_dropdown_spec(
    speaker: Speaker,
    engine: str,
    lang: str,
    name: str,
    current: str | None,
) -> dict:
    """Shared dropdown spec for engines with built-in speaker ids."""
    bank = BUILTIN_VOICE_BANKS[engine]
    product = bank.product_name
    language_note, answer_language, option_builder = _BUILTIN_DROPDOWN_UI[engine]
    if lang not in engine_languages(engine):
        return {
            "choices": [
                (
                    f"{name} \u2014 not supported by {product} "
                    f"({language_note}); Pi answers in {answer_language} "
                    "instead under this engine",
                    "",
                )
            ],
            "value": "",
            "interactive": False,
            "label": f"{name} voice ({product} \u2014 unsupported)",
        }
    options = option_builder(lang, speaker.voices_dir)
    values = [value for _label, value in options]
    selected = current if current and current in values else selected_voice_value(speaker, lang)
    selected = _match_choice(selected, values)
    if selected not in values:
        default = bank.defaults[lang]
        selected = default if default in values else (values[0] if values else "")
    references = engine == "neutts-mini" and any(value.lower().endswith(".wav") for value in values)
    label_tail = "built-in / cloned .wav reference" if references else "built-in"
    return {
        "choices": options,
        "value": selected,
        "interactive": True,
        "label": f"{name} voice ({product} {label_tail})",
    }


def voice_dropdown_spec(speaker: Speaker, lang: str, current: str | None = None) -> dict:
    """Choices/value/interactive/label for one per-language voice dropdown."""
    engine = normalize_engine_id(getattr(speaker, "engine", "piper"))
    name = _LANG_NAMES[lang]
    if engine in _BUILTIN_DROPDOWN_UI:
        return _builtin_dropdown_spec(speaker, engine, lang, name, current)
    selected = (
        current
        if current and voice_language(current) == lang and not current.lower().endswith(".wav")
        else selected_voice_value(speaker, lang)
    )
    choices = voice_options(speaker.voices_dir, lang, selected)
    values = [value for _label, value in choices]
    selected = _match_choice(selected, values)
    return {
        "choices": choices,
        "value": selected,
        "interactive": True,
        "label": f"{name} voice (Piper model)",
    }
