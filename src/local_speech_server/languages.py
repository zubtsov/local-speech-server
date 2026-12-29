"""Language codes shared by the speech stack and the UI."""

from __future__ import annotations

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "de", "ru")


def normalize_language(language: str | None) -> str:
    """Map language codes/names (``de-DE``, ``German``, ``русский``) to en/de/ru.

    Unknown or empty values fall back to ``"en"``, matching Whisper's
    default when language detection is unavailable.
    """
    if not language:
        return "en"
    raw = str(language).strip().lower().replace("_", "-")
    aliases = {
        "en": "en",
        "eng": "en",
        "english": "en",
        "de": "de",
        "deu": "de",
        "german": "de",
        "deutsch": "de",
        "ru": "ru",
        "rus": "ru",
        "russian": "ru",
        "russisch": "ru",
        "русский": "ru",
    }
    if raw in aliases:
        return aliases[raw]
    head = raw.split("-", 1)[0]
    if head in aliases:
        return aliases[head]
    code = raw[:2]
    return code if code in SUPPORTED_LANGUAGES else "en"
