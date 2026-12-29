"""Voice dialogue helpers: TTS language planning and voice commands."""

from __future__ import annotations

import re
import unicodedata

from local_speech_server.languages import SUPPORTED_LANGUAGES, normalize_language
from local_speech_server.speech.text import detect_text_language
from local_speech_server.tts import engine_info, engine_languages

__all__ = [
    "parse_new_session_command",
    "plan_reply_language",
]

# Leading "new session" voice/text command in all three supported input
# languages. The boundary (?!\w) keeps words like "sessions" from matching.
_NEW_SESSION_COMMAND_RE = re.compile(
    r"^\s*(?:"
    r"new\s+session"
    r"|neue\s+session"
    r"|neue\s+sitzung"
    r"|новая\s+сессия"
    r"|новую\s+сессию"
    r")(?!\w)(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_COMMAND_SEPARATOR_CHARS = " \t\r\n,.;:!?…—–-\"'„“«»"
_POLITE_FILLERS = frozenset({"please", "bitte", "пожалуйста"})


def parse_new_session_command(text: str) -> str | None:
    """Parse a message that starts with the ``new session`` voice command.

    Recognized at the start of a message in English (``new session``),
    German (``neue Session`` / ``neue Sitzung``), or Russian
    (``новая сессия`` / ``новую сессию``), case-insensitively. Returns
    ``None`` when the message does not start with the trigger; otherwise
    returns the trailing prompt text (empty string when the message was
    just the command or a politeness filler like ``please``/``bitte``).
    """
    if not isinstance(text, str) or not text.strip():
        return None
    normalized = unicodedata.normalize("NFKC", text)
    match = _NEW_SESSION_COMMAND_RE.match(normalized)
    if match is None:
        return None
    remainder = match.group("rest").lstrip(_COMMAND_SEPARATOR_CHARS).strip()
    if not remainder:
        return ""
    if remainder.strip(_COMMAND_SEPARATOR_CHARS).lower() in _POLITE_FILLERS:
        return ""
    return remainder


def plan_reply_language(
    user_text: str,
    *,
    detected_lang: str | None,
    voice_choice: str,
    speak: bool,
    engine: str,
) -> tuple[str, str, list[str]]:
    """Plan the target TTS language and status notes without modifying the prompt.

    Returns ``(user_text, tts_lang, notes)``. Language settings are never
    enforced in prompts sent to Pi; TTS simply speaks replies whose language
    is supported by the active engine and skips unsupported ones.
    """
    notes: list[str] = []
    detected_unsupported_lang: str | None = None

    if voice_choice and voice_choice != "auto":
        tts_lang = normalize_language(voice_choice)
    elif detected_lang:
        tts_lang = normalize_language(detected_lang)
        if detected_lang[:2].lower() not in SUPPORTED_LANGUAGES:
            detected_unsupported_lang = detected_lang
    else:
        tts_lang = detect_text_language(user_text) or "en"

    supported_tts_langs = engine_languages(engine)
    if speak and supported_tts_langs and set(supported_tts_langs) != set(SUPPORTED_LANGUAGES):
        engine_name = engine_info(engine).short_name
        if detected_unsupported_lang:
            notes.append(
                f"Detected language {detected_unsupported_lang!r} has no TTS voice; "
                "replies in that language will not be spoken."
            )
        elif tts_lang not in supported_tts_langs:
            notes.append(
                f"{engine_name} has no {tts_lang.upper()} voice; "
                f"replies in {tts_lang.upper()} will not be spoken."
            )
    return user_text, tts_lang, notes
