"""Tests for ``voices/*.wav`` reference voices and NeuTTS Mini cloning."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from tts_fakes import FakeNeuttsHandle, ref_file

from local_speech_server.options import (
    neutts_voice_options,
    voice_dropdown_spec,
)
from local_speech_server.speech import Speaker, VoiceMissingError
from local_speech_server.tts import (
    NeuttsHandle,
    discover_reference_wavs,
    neutts_clone_path,
    reference_language_from_filename,
)
from local_speech_server.tts.references import load_reference_cache


class FakeNeuttsApi:
    """Minimal ``NeuTTSMini`` API for cloning tests."""

    sample_rate = 24000
    SPEAKERS = ("amelia", "oscar", "jonas", "lena", "felix")

    def __init__(self):
        self.add_calls: list[tuple] = []
        self.infer_calls: list[tuple] = []
        self.added: set[str] = set()

    def add_voice(self, name, audio, transcript, language=None, save_as=None):
        self.add_calls.append(
            (
                name,
                str(audio),
                transcript,
                language,
                str(save_as) if save_as is not None else None,
            )
        )
        self.added.add(name)
        if save_as is not None:
            Path(save_as).write_bytes(b"MTV" * 100)

    def infer(self, text, speaker=None, language=None):
        self.infer_calls.append((text, speaker, language))
        return [0.1] * 2400


class FakeWhisper:
    def __init__(self, text="Hallo Welt.", language="de"):
        self.text = text
        self.language = language
        self.calls: list[Path] = []

    def transcribe(self, path):
        self.calls.append(Path(path))
        return SimpleNamespace(text=self.text, language=self.language)


class ExplodingWhisper:
    def transcribe(self, path):
        raise AssertionError("cached transcript should have been reused")


def test_reference_language_tokens_in_filenames(tmp_path):
    en = ref_file(tmp_path, "ref_en_ruslan.wav")
    de = ref_file(tmp_path, "ref_de_galina.wav")
    ru = ref_file(tmp_path, "ref_ru_person3.wav")
    assert reference_language_from_filename(en) == "en"
    assert reference_language_from_filename(de) == "de"
    assert reference_language_from_filename(ru) == "ru"
    assert reference_language_from_filename(tmp_path / "alice.wav") is None


def test_voice_references_are_listed_per_language_in_dropdowns(tmp_path):
    ref_file(tmp_path, "ref_en_ruslan.wav")
    ref_file(tmp_path, "ref_de_galina.wav")
    ref_file(tmp_path, "ref_ru_person3.wav")
    ref_file(tmp_path, "unlabelled.wav")

    neutts = Speaker(tmp_path, engine="neutts-mini", neutts_loader=lambda d: FakeNeuttsHandle())
    en = voice_dropdown_spec(neutts, "en")
    en_values = [value for _label, value in en["choices"]]
    assert en["interactive"] is True
    assert "ref_en_ruslan.wav" in en_values
    assert "unlabelled.wav" in en_values
    assert "ref_de_galina.wav" not in en_values
    assert "ref_ru_person3.wav" not in en_values
    assert ("ref_en_ruslan.wav (cloned .wav reference)", "ref_en_ruslan.wav") in en["choices"]
    de_values = [value for _label, value in voice_dropdown_spec(neutts, "de")["choices"]]
    assert "ref_de_galina.wav" in de_values
    assert "ref_en_ruslan.wav" not in de_values
    ru = voice_dropdown_spec(neutts, "ru")
    assert ru["interactive"] is False and ru["value"] == ""
    assert "ref_ru_person3.wav" not in [value for _label, value in ru["choices"]]

    # Selecting a reference works by full name or stem and canonicalizes case.
    assert neutts.set_voice("en", "ref_en_ruslan") == "ref_en_ruslan.wav"
    assert neutts.selected_filename("en") == "ref_en_ruslan.wav"
    assert voice_dropdown_spec(neutts, "en")["value"] == "ref_en_ruslan.wav"
    assert neutts.set_voice("en", "REF_EN_RUSLAN.WAV") == "ref_en_ruslan.wav"
    with pytest.raises(ValueError, match="reference"):
        neutts.set_voice("en", "missing.wav")


def test_neutts_prepares_reference_voices_before_startup_and_reuses_cache(tmp_path):
    wav = ref_file(tmp_path, "ref_en_ruslan.wav")
    wav.with_suffix(".txt").write_text("Hello there, friend.", encoding="utf-8")
    api = FakeNeuttsApi()
    handle = NeuttsHandle(api)
    speaker = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: handle,
        transcriber=ExplodingWhisper(),
    )

    notes = speaker.prepare_voice_references()
    assert any("Cloned voice reference 'ref_en_ruslan.wav'" in note for note in notes)
    assert len(api.add_calls) == 1
    name, audio, transcript, language, save_as = api.add_calls[0]
    assert name == "ref_en_ruslan.wav"
    assert audio == str(wav)
    assert transcript == "Hello there, friend."
    assert language == "en"
    assert save_as == str(neutts_clone_path(tmp_path, wav))
    assert Path(save_as).is_file()
    cache = load_reference_cache(tmp_path)
    assert cache["ref_en_ruslan.wav"]["transcript"] == "Hello there, friend."
    assert cache["ref_en_ruslan.wav"]["language"] == "en"

    # The next sentence does not clone or transcribe again.
    out = tmp_path / "tts" / "out.wav"
    assert speaker.synthesize("Hi.", "en", out) == pytest.approx(0.1)
    assert api.infer_calls[-1] == ("Hi.", "amelia", "en")
    speaker.set_voice("en", "ref_en_ruslan.wav")
    speaker.synthesize("Hi again.", "en", out)
    assert api.infer_calls[-1] == ("Hi again.", "ref_en_ruslan.wav", "en")
    assert len(api.add_calls) == 1

    # A fresh app process loads the cached .mtv clone without re-encoding,
    # re-transcribing, or touching the source WAV through add_voice again.
    api2 = FakeNeuttsApi()
    speaker2 = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(api2),
        transcriber=ExplodingWhisper(),
    )
    notes2 = speaker2.prepare_voice_references()
    assert any("Loaded cloned voice reference 'ref_en_ruslan.wav'" in note for note in notes2)
    assert len(api2.add_calls) == 1
    name2, audio2, transcript2, language2, save_as2 = api2.add_calls[0]
    assert name2 == "ref_en_ruslan.wav"
    assert audio2 == str(neutts_clone_path(tmp_path, wav))
    assert transcript2 == "Hello there, friend."
    assert language2 == "en"
    assert save_as2 is None


def test_neutts_preclone_transcribes_untagged_refs_and_skips_unsupported(tmp_path):
    wav = ref_file(tmp_path, "galina.wav")
    ru = ref_file(tmp_path, "ref_ru_person3.wav")
    whisper = FakeWhisper(text="Guten Tag.", language="de")
    api = FakeNeuttsApi()
    speaker = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(api),
        transcriber=whisper,
    )
    notes = speaker.prepare_voice_references()
    assert any("Cloned voice reference 'galina.wav'" in note for note in notes)
    assert [call[0] for call in api.add_calls] == ["galina.wav"]
    assert api.add_calls[0][2:4] == ("Guten Tag.", "de")
    assert [path.name for path in whisper.calls] == ["galina.wav"]
    assert ru.is_file()
    # Language token in the filename overrides Whisper's language label.
    en_dir = tmp_path / "en_only"
    en_dir.mkdir()
    en_wav = ref_file(en_dir, "ref_en_ruslan.wav")
    whisper2 = FakeWhisper(text="Hello.", language="de")
    api2 = FakeNeuttsApi()
    speaker2 = Speaker(
        en_dir,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(api2),
        transcriber=whisper2,
    )
    assert speaker2.prepare_voice_references()
    assert api2.add_calls[0][0] == "ref_en_ruslan.wav"
    assert api2.add_calls[0][3] == "en"
    assert wav.is_file() and en_wav.is_file()


def test_neutts_lazy_clone_on_first_synthesis_and_missing_transcript(tmp_path):
    wav = ref_file(tmp_path, "ref_de_galina.wav")
    # No sidecar and no transcriber: selecting is fine, synthesis explains
    # the missing transcript instead of feeding a wrong voice to the model.
    api = FakeNeuttsApi()
    speaker = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(api),
    )
    assert speaker.set_voice("de", "ref_de_galina.wav") == "ref_de_galina.wav"
    out = tmp_path / "tts" / "out.wav"
    with pytest.raises(VoiceMissingError, match="transcript"):
        speaker.synthesize("Hallo.", "de", out)
    assert api.add_calls == [] and api.infer_calls == []

    # On-demand cloning also works when no startup preparation ran yet.
    whisper = FakeWhisper(text="Hallo.", language="de")
    speaker2 = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(api),
        transcriber=whisper,
    )
    assert speaker2.synthesize("Hallo.", "de", out, voice="ref_de_galina") == pytest.approx(0.1)
    assert [path.name for path in whisper.calls] == ["ref_de_galina.wav"]
    assert api.add_calls[-1][0] == "ref_de_galina.wav"
    assert api.add_calls[-1][3] == "de"
    assert api.infer_calls[-1] == ("Hallo.", "ref_de_galina.wav", "de")

    # A changed WAV invalidates the cached clone and re-clones.
    wav.write_bytes(b"RIFF" + b"y" * 6000)
    whisper2 = FakeWhisper(text="Neuer Text.", language="de")
    speaker3 = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(FakeNeuttsApi()),
        transcriber=whisper2,
    )
    speaker3.prepare_voice_references()
    assert len(whisper2.calls) == 1


def test_speaker_prepare_voice_references_uses_attached_transcriber(tmp_path):
    class TranscriberStub:
        def transcribe(self, path, language=None):
            return type("T", (), {"text": "reference line", "language": "en"})()

    stub = TranscriberStub()
    speaker = Speaker(tmp_path, engine="piper")
    speaker.set_transcriber(stub)
    assert speaker._transcriber is stub
    assert speaker.prepare_voice_references() == []


def test_neutts_preclone_does_not_run_for_other_engines_or_when_already_builtin(tmp_path):
    ref_file(tmp_path, "ref_en_ruslan.wav")
    for engine in ("piper", "kartoffel-nano"):
        speaker = Speaker(tmp_path, engine=engine)
        assert speaker.prepare_voice_references() == []
    # Built-in NeuTTS selection still works alongside WAV references.
    neutts = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: FakeNeuttsHandle(),
    )
    assert neutts.set_voice("en", "amelia") == "amelia"
    assert neutts.selected_filename("en") == "amelia"
    # Reference options are also available through the helper directly.
    assert any(
        value == "ref_en_ruslan.wav" for _label, value in neutts_voice_options("en", tmp_path)
    )
    assert discover_reference_wavs(tmp_path)


def test_neutts_synthesis_skips_unchanged_manifest_writes(tmp_path, monkeypatch):
    from local_speech_server.speech import speaker as speaker_module

    wav = ref_file(tmp_path, "ref_en_ruslan.wav")
    wav.with_suffix(".txt").write_text("Hello there.", encoding="utf-8")
    api = FakeNeuttsApi()
    speaker = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: NeuttsHandle(api),
        transcriber=ExplodingWhisper(),
    )
    speaker.prepare_voice_references()
    speaker.set_voice("en", "ref_en_ruslan.wav")

    writes = 0
    real_save = speaker_module.save_reference_cache

    def count_save(*args, **kwargs):
        nonlocal writes
        writes += 1
        return real_save(*args, **kwargs)

    monkeypatch.setattr(speaker_module, "save_reference_cache", count_save)
    out = tmp_path / "tts" / "out.wav"
    speaker.synthesize("First sentence.", "en", out)
    speaker.synthesize("Second sentence.", "en", out)
    assert writes == 0


def test_save_reference_cache_cleans_up_temp_file_on_replace_failure(tmp_path, monkeypatch):
    import os

    from local_speech_server.tts.references import reference_cache_dir, save_reference_cache

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    save_reference_cache(tmp_path, {"ref.wav": {"transcript": "hello"}})
    cache_dir = reference_cache_dir(tmp_path)
    assert not list(cache_dir.glob("*.tmp"))
