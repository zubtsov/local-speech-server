"""Tests for voice command parsing and TTS reply-language planning."""

from __future__ import annotations

import pytest

from local_speech_server.dialogue import (
    parse_new_session_command,
    plan_reply_language,
)


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("new session", ""),
        ("New Session!", ""),
        ("new session please", ""),
        ("new session: explain Docker", "explain Docker"),
        ("neue Session, erkläre Python", "erkläre Python"),
        ("Neue Sitzung bitte", ""),
        ("Neue Sitzung — was ist neu?", "was ist neu?"),
        ("Новая сессия", ""),
        ("Новую сессию, пожалуйста", ""),
        ("Новая сессия: расскажи про Rust", "расскажи про Rust"),
        ("new sessions are useful", None),
        ("let's start a new session later", None),
        ("", None),
    ],
)
def test_parse_new_session_command(utterance, expected):
    assert parse_new_session_command(utterance) == expected


def test_plan_reply_language_never_wraps_prompts():
    # Piper covers EN/DE/RU -> plain prompt, no notes
    prompt, lang, notes = plan_reply_language(
        "Привет мир",
        detected_lang="ru",
        voice_choice="auto",
        speak=True,
        engine="piper",
    )
    assert prompt == "Привет мир"
    assert lang == "ru"
    assert notes == []

    # NeuTTS Mini (EN/DE) with Russian input -> keeps prompt clean and reports RU has no voice
    prompt_ru, lang_ru, notes_ru = plan_reply_language(
        "Привет мир",
        detected_lang="ru",
        voice_choice="auto",
        speak=True,
        engine="neutts-mini",
    )
    assert prompt_ru == "Привет мир"
    assert lang_ru == "ru"
    assert notes_ru and "no RU voice" in notes_ru[0]

    # NeuTTS Mini with German input -> plain prompt, no notes
    prompt_de, lang_de, notes_de = plan_reply_language(
        "Hallo Welt, wie geht es dir?",
        detected_lang="de",
        voice_choice="auto",
        speak=True,
        engine="neutts-mini",
    )
    assert prompt_de == "Hallo Welt, wie geht es dir?"
    assert lang_de == "de"
    assert notes_de == []

    # NeuTTS Mini with unsupported detected language -> keeps prompt clean with note
    prompt_fr, _lang_fr, notes_fr = plan_reply_language(
        "Bonjour le monde",
        detected_lang="fr",
        voice_choice="auto",
        speak=True,
        engine="neutts-mini",
    )
    assert prompt_fr == "Bonjour le monde"
    assert notes_fr and "'fr'" in notes_fr[0]

    # Kartoffel Nano (DE only) with English input -> keeps prompt clean and reports EN has no voice
    prompt_k, lang_k, notes_k = plan_reply_language(
        "Hello world",
        detected_lang="en",
        voice_choice="auto",
        speak=True,
        engine="kartoffel-nano",
    )
    assert prompt_k == "Hello world"
    assert lang_k == "en"
    assert notes_k and "no EN voice" in notes_k[0]

    # Explicit voice choice is also not enforced in the prompt
    prompt_forced, lang_forced, notes_forced = plan_reply_language(
        "Hello world",
        detected_lang="en",
        voice_choice="de",
        speak=True,
        engine="kartoffel-nano",
    )
    assert prompt_forced == "Hello world"
    assert lang_forced == "de"
    assert notes_forced == []

    # Speech disabled -> plain prompt, no notes
    prompt_muted, _lang, notes_muted = plan_reply_language(
        "Привет мир",
        detected_lang="ru",
        voice_choice="auto",
        speak=False,
        engine="neutts-mini",
    )
    assert prompt_muted == "Привет мир"
    assert notes_muted == []
