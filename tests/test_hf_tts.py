"""Tests for the optional Hugging Face TTS engines and TTS wiring.

Covers engine catalogue/aliases/options, WAV writing, NeuTTS Mini and
Kartoffel TinyVoca Nano through Speaker and AppState, and CLI/config
parsing. Fake loaders stand in for the optional engines and obey the
same protocol as the real loaders in local_speech_server.tts.loaders.
"""

import sys
import wave
from pathlib import Path

import pytest
from tts_fakes import (
    FakeKartoffelHandle,
    FakeNeuttsHandle,
    FakeVoice,
)

from local_speech_server.options import (
    kartoffel_voice_options,
    neutts_voice_options,
    selected_voice_value,
    spoken_language_options,
    tts_engine_options,
    voice_dropdown_spec,
)
from local_speech_server.speech import Speaker, VoiceMissingError
from local_speech_server.speech.server import build_parser
from local_speech_server.tts import (
    KARTOFFEL_DEFAULT_VOICES,
    KARTOFFEL_HF_MODEL_ID,
    KARTOFFEL_LANGUAGES,
    KARTOFFEL_VOICES,
    NEUTTS_DEFAULT_VOICES,
    NEUTTS_HF_MODEL_ID,
    NEUTTS_LANGUAGES,
    NEUTTS_VOICES,
    TTS_ENGINES,
    NeuttsHandle,
    TtsDependencyMissingError,
    discover_reference_wavs,
    engine_info,
    load_kartoffel_model,
    load_neutts_model,
    normalize_engine_id,
    tts_engine_ids,
    write_pcm16_wav,
)

FAKE_PI = str(Path(__file__).resolve().parent / "fake_pi.py")


# ---------------------------------------------------------------------------
# Engine catalogue
# ---------------------------------------------------------------------------


def test_engine_catalogue_covers_en_de_ru_with_hf_ids():
    assert tts_engine_ids() == [
        "piper",
        "neutts-mini",
        "kartoffel-nano",
    ]
    assert engine_info("piper").hf_model_ids == {}
    neutts = engine_info("neutts-mini")
    assert neutts.languages == ("en", "de") == NEUTTS_LANGUAGES
    assert set(neutts.hf_model_ids) == {"en", "de"}
    assert set(neutts.hf_model_ids.values()) == {NEUTTS_HF_MODEL_ID}
    assert NEUTTS_HF_MODEL_ID == "neuphonic/neutts-mini-1"
    assert NEUTTS_VOICES == {
        "en": ("amelia", "oscar"),
        "de": ("jonas", "lena", "felix"),
    }
    assert NEUTTS_DEFAULT_VOICES == {"en": "amelia", "de": "jonas"}
    kartoffel = engine_info("kartoffel-nano")
    assert kartoffel.languages == ("de",) == KARTOFFEL_LANGUAGES
    assert set(kartoffel.hf_model_ids) == {"de"}
    assert set(kartoffel.hf_model_ids.values()) == {KARTOFFEL_HF_MODEL_ID}
    assert KARTOFFEL_HF_MODEL_ID == "SebastianBodza/Kartoffel-TinyVoca-Nano"
    # 74 German voices (26 female f*, 25 male m*, 23 studio s*) in
    # config.json order; upstream default voice is m10.
    assert len(KARTOFFEL_VOICES["de"]) == 74
    assert KARTOFFEL_VOICES["de"][0] == "f01"
    assert "m10" in KARTOFFEL_VOICES["de"] and "s01" in KARTOFFEL_VOICES["de"]
    assert KARTOFFEL_DEFAULT_VOICES == {"de": "m10"}
    # Each HF engine's model ids are keyed by exactly the languages it speaks.
    for info in TTS_ENGINES[1:]:
        assert set(info.hf_model_ids) == set(info.languages)
    for info in TTS_ENGINES:
        assert info.label and info.description


def test_neutts_handle_normalizes_infer_output():
    calls = []

    class FakeApi:
        sample_rate = 24000

        def infer(self, text, speaker=None, language=None):
            calls.append((text, speaker, language))
            return [[0.1, -0.2, 0.3]]

    handle = NeuttsHandle(FakeApi())
    samples, rate = handle.synthesize("Hello.", "en", "amelia")
    assert calls == [("Hello.", "amelia", "en")]
    assert samples == [0.1, -0.2, 0.3]
    assert rate == 24000


def test_load_neutts_model_missing_package_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "neutts", None)
    with pytest.raises(TtsDependencyMissingError, match="extra neutts-tts"):
        load_neutts_model()


def test_load_neutts_model_gated_and_native_errors(monkeypatch):
    import types

    class GatedApi:
        def __init__(self, **kwargs):
            raise PermissionError("gated repo requires accepted licence")

    module = types.ModuleType("neutts")
    module.NeuTTSMini = GatedApi
    monkeypatch.setitem(sys.modules, "neutts", module)
    with pytest.raises(TtsDependencyMissingError, match="hf auth login") as caught:
        load_neutts_model()
    assert "gated" in str(caught.value)

    class BrokenNativeApi:
        def __init__(self, **kwargs):
            raise ImportError("native shared library unavailable")

    module.NeuTTSMini = BrokenNativeApi
    with pytest.raises(TtsDependencyMissingError, match="native engine") as caught:
        load_neutts_model()
    assert "C++20" in str(caught.value)

    class BrokenNativeOsErrorApi:
        def __init__(self, **kwargs):
            raise OSError("DLL load failed while importing native engine")

    module.NeuTTSMini = BrokenNativeOsErrorApi
    with pytest.raises(TtsDependencyMissingError, match="native engine") as caught:
        load_neutts_model()
    assert "C++20" in str(caught.value)


def test_load_neutts_model_disables_telemetry(monkeypatch):
    import types

    seen = {}

    class FakeApi:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def infer(self, text, speaker=None, language=None):
            return [0.0] * 24

    module = types.ModuleType("neutts")
    module.NeuTTSMini = FakeApi
    monkeypatch.setitem(sys.modules, "neutts", module)
    handle = load_neutts_model()
    assert isinstance(handle, NeuttsHandle)
    assert seen == {"telemetry": False}


def test_neutts_speaker_validates_wrong_language_and_unknown_voice(tmp_path):
    speaker = Speaker(
        tmp_path,
        engine="neutts-mini",
        neutts_loader=lambda: FakeNeuttsHandle(),
    )
    with pytest.raises(ValueError, match="cannot be selected for EN sentences under NeuTTS Mini"):
        speaker.set_voice("en", "jonas")
    with pytest.raises(ValueError, match="unknown NeuTTS Mini voice"):
        speaker.set_voice("en", "nope")
    assert speaker.set_voice("en", "oscar") == "oscar"
    with pytest.raises(ValueError, match="cannot speak EN sentences under NeuTTS Mini"):
        speaker.synthesize("Hello.", "en", tmp_path / "out.wav", voice="jonas")


def test_reset_voice_language_isolation_across_engines(tmp_path):
    speaker = Speaker(tmp_path, engine="piper", voice_loader=lambda path: FakeVoice())
    speaker.set_voice("en", "en_US-amy-medium")
    speaker.set_voice("de", "de_DE-ramona-low")
    speaker.set_engine("neutts-mini")
    speaker.set_voice("en", "oscar")
    speaker.set_voice("de", "lena")
    speaker.reset_voice("en")
    assert speaker.selected_filename("en") == "amelia"
    assert speaker.selected_filename("de") == "lena"
    speaker.set_engine("piper")
    assert speaker.selected_filename("en") == "en_US-lessac-medium.onnx"
    assert speaker.selected_filename("de") == "de_DE-ramona-low.onnx"


def test_speaker_reset_voice_clears_every_engine_selection(tmp_path):
    speaker = Speaker(tmp_path, engine="piper", voice_loader=lambda path: FakeVoice())
    speaker.set_voice("en", "en_US-amy-medium")
    speaker.set_voice("de", "de_DE-ramona-low")
    speaker.set_engine("neutts-mini")
    speaker.set_voice("en", "oscar")
    speaker.set_voice("de", "lena")
    speaker.set_engine("kartoffel-nano")
    speaker.set_voice("de", "f01")
    speaker.reset_voice()
    assert speaker.selected_filename("de") == "m10"
    speaker.set_engine("neutts-mini")
    assert speaker.selected_filename("en") == "amelia"
    speaker.set_engine("kartoffel-nano")
    assert speaker.selected_filename("de") == "m10"
    speaker.set_engine("piper")
    assert speaker.selected_filename("en") == "en_US-lessac-medium.onnx"
    assert speaker.selected_filename("de") == "de_DE-thorsten-medium.onnx"


def test_neutts_speaker_rejects_russian_before_loading(tmp_path):
    loaded = []

    def loader():
        loaded.append(True)
        raise AssertionError("must not load for unsupported language")

    speaker = Speaker(tmp_path, engine="neutts-mini", neutts_loader=loader)
    assert speaker.selected_filename("ru") == ""
    with pytest.raises(VoiceMissingError, match="no RU voice"):
        speaker.ensure_loaded("ru")
    with pytest.raises(VoiceMissingError, match="no RU voice"):
        speaker.synthesize("Привет.", "ru", tmp_path / "o.wav")
    with pytest.raises(ValueError, match="no RU voice"):
        speaker.set_voice("ru", "amelia")
    assert loaded == []


def test_remove_injected_kartoffel_imports_cleans_path_and_modules(tmp_path, monkeypatch):
    import importlib

    from local_speech_server.tts.loaders import kartoffel

    src = tmp_path / "snapshot" / "src"
    src.mkdir(parents=True)
    (src / "wk_snapshot_probe.py").write_text("VALUE = 42\n", encoding="utf-8")
    monkeypatch.setattr(kartoffel, "_INJECTED_SRC_DIRS", [str(src)])
    monkeypatch.syspath_prepend(str(src))
    probe = importlib.import_module("wk_snapshot_probe")
    assert probe.VALUE == 42
    assert str(src) in sys.path

    kartoffel._remove_injected_imports()
    assert str(src) not in sys.path
    assert "wk_snapshot_probe" not in sys.modules
    assert kartoffel._INJECTED_SRC_DIRS == []


def test_engine_aliases_and_fallback():
    assert normalize_engine_id("neutts") == "neutts-mini"
    assert normalize_engine_id("NeuTTS-Mini") == "neutts-mini"
    assert normalize_engine_id("neuphonic/neutts-mini-1") == "neutts-mini"
    assert normalize_engine_id("kartoffel") == "kartoffel-nano"
    assert normalize_engine_id("Kartoffel-TinyVoca-Nano") == "kartoffel-nano"
    assert normalize_engine_id("tinyvoca") == "kartoffel-nano"
    assert normalize_engine_id("tiny-voca-nano") == "kartoffel-nano"
    assert normalize_engine_id("SebastianBodza/Kartoffel-TinyVoca-Nano") == "kartoffel-nano"
    assert normalize_engine_id("nonsense") == "piper"
    assert normalize_engine_id(None) == "piper"
    assert engine_info("neutts").id == "neutts-mini"
    # Removed engines are no longer recognized and fall back to Piper.
    assert normalize_engine_id("mms") == "piper"
    assert normalize_engine_id("Chatterbox-TTS") == "piper"


def test_tts_engine_options_list_all_engines():
    values = [value for _label, value in tts_engine_options()]
    assert values == [
        "piper",
        "neutts-mini",
        "kartoffel-nano",
    ]


# ---------------------------------------------------------------------------
# WAV writing for float samples
# ---------------------------------------------------------------------------


def test_write_pcm16_wav_clips_and_reports_duration(tmp_path):
    out = tmp_path / "out.wav"
    # 16000 samples at 16 kHz = 1 s; values beyond [-1, 1] must clip.
    duration = write_pcm16_wav(out, [0.5, -0.5, 2.0, -2.0] * 4000, 16000)
    assert duration == pytest.approx(1.0)
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnframes() == 16000
        frames = wav.readframes(4)
    import struct

    assert struct.unpack("<4h", frames) == (16383, -16383, 32767, -32767)


def test_write_pcm16_wav_empty_input_raises(tmp_path):
    with pytest.raises(RuntimeError, match="no audio"):
        write_pcm16_wav(tmp_path / "empty.wav", [], 16000)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_write_pcm16_wav_rejects_non_finite_atomically(tmp_path, bad):
    for name, samples in (
        ("list.wav", [0.1, bad, 0.2]),
        ("generator.wav", iter([0.1, bad, 0.2])),
    ):
        out = tmp_path / name
        out.write_bytes(b"previous")  # existing file must survive a bad render
        with pytest.raises(RuntimeError, match="non-finite"):
            write_pcm16_wav(out, samples, 16000)
        assert out.read_bytes() == b"previous"
        assert not (tmp_path / f".{name}.tmp").exists()


# ---------------------------------------------------------------------------
# Pinned engine dispatch, reference files and engine switching
# ---------------------------------------------------------------------------


def test_speaker_pinned_engine_ensure_loaded_and_synthesize(tmp_path):
    piper_loaded = []
    neutts_loaded = []

    class Chunk:
        sample_rate = 22050
        sample_width = 2
        sample_channels = 1
        audio_int16_bytes = b"\x00\x00" * 11025

    class PiperVoice:
        def synthesize(self, text):
            yield Chunk()

    def load_voice(path):
        piper_loaded.append(path.name)
        return PiperVoice()

    neutts = FakeNeuttsHandle()

    def load_neutts():
        neutts_loaded.append(True)
        return neutts

    speaker = Speaker(
        tmp_path,
        engine="piper",
        voice_loader=load_voice,
        neutts_loader=load_neutts,
    )
    speaker.ensure_loaded("en", engine="neutts-mini")
    assert neutts_loaded == [True]
    assert piper_loaded == []
    speaker.ensure_loaded("en", engine="piper")
    assert piper_loaded == ["en_US-lessac-medium.onnx"]

    out = tmp_path / "neutts.wav"
    assert speaker.synthesize("Hello.", "en", out, engine="neutts-mini") == pytest.approx(0.1)
    assert neutts.calls == [("Hello.", "en", "amelia")]
    assert piper_loaded == ["en_US-lessac-medium.onnx"]
    assert speaker.synthesize("Hi.", "en", out, engine="piper") == pytest.approx(0.5)


def test_reference_discovery_and_resolve(tmp_path):
    from local_speech_server.tts.references import resolve_reference_file

    assert discover_reference_wavs(tmp_path) == []
    missing = tmp_path / "missing"
    assert discover_reference_wavs(missing) == []
    assert resolve_reference_file(missing, "ref_de.wav") == missing / "ref_de.wav"
    (tmp_path / "clara.wav").write_bytes(b"x" * 2048)
    (tmp_path / "ref_ru.wav").write_bytes(b"x" * 2048)
    assert [p.name for p in discover_reference_wavs(tmp_path)] == [
        "clara.wav",
        "ref_ru.wav",
    ]
    (tmp_path / "CLIP.WAV").write_bytes(b"x" * 2048)
    assert "CLIP.WAV" in [p.name for p in discover_reference_wavs(tmp_path)]


def test_resolve_reference_file_prefers_valid_case_match_on_case_sensitive_fs():
    from types import SimpleNamespace

    from local_speech_server.tts.references import resolve_reference_file

    class FakeFile:
        def __init__(self, name, size):
            self.name = name
            self.size = size

        def is_file(self):
            return True

        def stat(self):
            return SimpleNamespace(st_size=self.size)

    class FakeDir:
        def __init__(self, files):
            self.files = files

        def iterdir(self):
            return iter(self.files)

        def __truediv__(self, name):
            return next((f for f in self.files if f.name == name), FakeFile(name, 0))

    stub = FakeFile("ref_de.wav", 10)
    valid = FakeFile("REF_DE.WAV", 5000)
    fake_dir = FakeDir([stub, valid])
    # Exact-case lowercase stub must not shadow the valid uppercase clip.
    assert resolve_reference_file(fake_dir, "ref_de.wav") is valid
    # Both valid: exact-case match wins over the differently-cased one.
    upper_valid = FakeFile("REF_EN.WAV", 5000)
    lower_valid = FakeFile("ref_en.wav", 5000)
    exact_dir = FakeDir([upper_valid, lower_valid])
    assert resolve_reference_file(exact_dir, "ref_en.wav") is lower_valid
    sorted_dir = FakeDir([FakeFile("Ref_DE.WAV", 5000), FakeFile("REF_DE.WAV", 5000)])
    assert resolve_reference_file(sorted_dir, "ref_de.wav").name == "REF_DE.WAV"
    reversed_dir = FakeDir([FakeFile("REF_DE.WAV", 5000), FakeFile("Ref_DE.WAV", 5000)])
    assert resolve_reference_file(reversed_dir, "ref_de.wav").name == "REF_DE.WAV"


def test_speaker_engine_switching_keeps_piper_defaults():
    speaker = Speaker(Path("/x"), engine="piper")
    assert speaker.set_engine("neutts-mini") is True
    assert speaker.set_engine("neutts-mini") is False
    assert speaker.selected_filename("en") == "amelia"
    assert speaker.selected_filename("de") == "jonas"
    assert speaker.selected_filename("ru") == ""  # no Russian voice exists
    assert speaker.set_engine("Kartoffel-TinyVoca-Nano") is True
    assert speaker.selected_filename("de") == "m10"
    assert speaker.selected_filename("en") == ""  # German only: no EN voice
    assert speaker.selected_filename("ru") == ""  # German only: no RU voice
    assert speaker.set_engine("piper") is True
    assert speaker.selected_filename("en") == "en_US-lessac-medium.onnx"


# ---------------------------------------------------------------------------
# Kartoffel TinyVoca Nano through Speaker (German only, ONNX)
# ---------------------------------------------------------------------------


def make_kartoffel_speaker(tmp_path, handle=None):
    loaded = []

    def loader():
        loaded.append(True)
        return handle or FakeKartoffelHandle()

    speaker = Speaker(tmp_path, engine="kartoffel-nano", kartoffel_loader=loader)
    return speaker, loaded


def test_ui_voice_dropdown_specs_and_values_cover_all_engines(tmp_path):
    piper = Speaker(tmp_path, engine="piper")
    assert selected_voice_value(piper, "en") == "en_US-lessac-medium"
    spec = voice_dropdown_spec(piper, "en", "en_US-amy-medium")
    assert spec["interactive"] is True and spec["value"] == "en_US-amy-medium"
    assert spec["label"] == "English voice (Piper model)"
    # A wrong-language current value is ignored rather than displayed.
    assert voice_dropdown_spec(piper, "en", "ru_RU-irina-medium")["value"] == "en_US-lessac-medium"

    neutts = Speaker(tmp_path, engine="neutts-mini")
    assert selected_voice_value(neutts, "en") == "amelia"
    assert neutts_voice_options("en") == [
        ("amelia (built-in default)", "amelia"),
        ("oscar (built-in)", "oscar"),
    ]
    assert neutts_voice_options("de")[0] == ("jonas (built-in default)", "jonas")
    assert neutts_voice_options("ru")[0][1] == ""
    en_spec = voice_dropdown_spec(neutts, "en", "oscar")
    assert en_spec["interactive"] is True and en_spec["value"] == "oscar"
    stale = voice_dropdown_spec(neutts, "en", "not-a-voice")
    assert stale["value"] == "amelia"  # invalid current -> default
    ru_spec = voice_dropdown_spec(neutts, "ru")
    assert ru_spec["interactive"] is False and ru_spec["value"] == ""
    assert "NeuTTS Mini 1" in ru_spec["label"]
    assert "not supported by NeuTTS Mini 1" in ru_spec["choices"][0][0]

    kartoffel = Speaker(tmp_path, engine="kartoffel-nano")
    assert selected_voice_value(kartoffel, "de") == "m10"
    assert selected_voice_value(kartoffel, "en") == ""
    de_spec = voice_dropdown_spec(kartoffel, "de", "f01")
    assert de_spec["interactive"] is True and de_spec["value"] == "f01"
    assert voice_dropdown_spec(kartoffel, "de", "x99")["value"] == "m10"
    en_spec = voice_dropdown_spec(kartoffel, "en")
    assert en_spec["interactive"] is False and en_spec["value"] == ""
    assert "not supported by Kartoffel TinyVoca Nano" in en_spec["choices"][0][0]


def test_kartoffel_speaker_synthesizes_german_and_caches_model(tmp_path):
    handle = FakeKartoffelHandle()
    speaker, loaded = make_kartoffel_speaker(tmp_path, handle)
    assert speaker.set_voice("de", "f01") == "f01"
    out = tmp_path / "o.wav"
    assert speaker.synthesize("Hallo Welt.", "de", out) == pytest.approx(1.0)
    assert handle.calls == [("Hallo Welt.", "de", "f01")]
    speaker.synthesize("Und noch einmal.", "de", out)  # model cached
    assert loaded == [True]
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == 24000


def test_slow_kartoffel_preload_does_not_block_voice_selection(tmp_path):
    # Switching engines in the UI starts a background preload; while
    # the model downloads/loads, voice metadata (selected_filename /
    # set_voice used by the voice dropdowns) must stay responsive
    # instead of waiting on a shared speaker lock for the whole load.
    import threading

    started = threading.Event()
    release = threading.Event()
    loads = []

    class Handle:
        def synthesize(self, text, language=None, speaker=None):
            return [0.1] * 2400, 24000

    def loader():
        loads.append(True)
        started.set()
        assert release.wait(5)
        return Handle()

    speaker = Speaker(tmp_path, engine="kartoffel-nano", kartoffel_loader=loader)
    preload = threading.Thread(target=speaker.ensure_loaded, args=("de",), daemon=True)
    preload.start()
    assert started.wait(2)
    seen = {}

    def pick_voice():
        seen["selected"] = speaker.selected_filename("de")
        seen["picked"] = speaker.set_voice("de", "f01")

    probe = threading.Thread(target=pick_voice, daemon=True)
    probe.start()
    probe.join(timeout=1.5)
    assert not probe.is_alive(), "voice selection blocked behind the model load"
    assert seen == {"selected": "m10", "picked": "f01"}
    release.set()
    preload.join(timeout=5)
    assert loads == [True]
    assert speaker.selected_filename("de") == "f01"
    assert speaker._builtin_models["kartoffel-nano"] is not None


def test_kartoffel_unsupported_languages_never_reach_the_model(tmp_path):
    # German-only guardrail: en/ru are text-only -- selecting,
    # preloading or synthesizing them raises *before* the
    # (downloading) loader is ever invoked.
    speaker, loaded = make_kartoffel_speaker(tmp_path)
    for lang, text in (("en", "Hello."), ("ru", "\u041f\u0440\u0438\u0432\u0435\u0442.")):
        assert speaker.selected_filename(lang) == ""
        with pytest.raises(VoiceMissingError, match="German only"):
            speaker.ensure_loaded(lang)
        with pytest.raises(VoiceMissingError, match="German only"):
            speaker.synthesize(text, lang, tmp_path / "o.wav")
        with pytest.raises(ValueError, match="German only"):
            speaker.set_voice(lang, "m10")
    assert loaded == []


def test_kartoffel_voice_validation_and_normalization(tmp_path):
    speaker, _loaded = make_kartoffel_speaker(tmp_path)
    assert speaker.set_voice("de", "F01") == "f01"  # case-insensitive
    assert speaker.selected_filename("de") == "f01"
    with pytest.raises(ValueError, match="unknown Kartoffel"):
        speaker.set_voice("de", "x99")
    with pytest.raises(ValueError, match="speaker ids"):
        speaker.set_voice("de", "m10.wav")
    with pytest.raises(ValueError, match="unknown Kartoffel"):
        speaker.synthesize("Hallo.", "de", tmp_path / "o.wav", voice="nope")
    speaker.reset_voice("de")
    assert speaker.selected_filename("de") == "m10"  # upstream default


def test_kartoffel_missing_dependencies_error_mentions_install_hint(monkeypatch):
    # Block onnxruntime regardless of this environment (the base sync
    # already pulls it in via piper-tts, so a find_spec skip would
    # always trigger): the loader must name the kartoffel-tts extra.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(TtsDependencyMissingError, match="kartoffel-tts"):
        load_kartoffel_model()


def test_kartoffel_handle_chunks_long_text_and_normalizes_peak():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    token_counts = []

    class FakeAcoustic:
        def run(self, _session, inputs):
            token_counts.append(len(inputs["tokens"][0]))
            assert inputs["speaker"][0] == 1  # f01 in the fake roster
            assert inputs["emotion"][0] == 0  # neutral
            return [[0.0] * 80], [1.0], [1.0], [[1]]

    class FakeVocoder:
        def run(self, _session, inputs):
            return [[[0.5] * 2400]]  # [batch][time]: 0.1 s at 24 kHz, peak 0.5

    def fake_phonemize(text):
        n = 10 * len(text.split())
        return types.SimpleNamespace(ids=tuple(range(n)), stress=tuple([0] * n))

    handle = KartoffelHandle(
        FakeAcoustic(), FakeVocoder(), fake_phonemize, ["m10", "f01"], max_tokens=25
    )
    text = " ".join(f"Wort{i}" for i in range(10))  # 100 fake tokens
    samples, rate = handle.synthesize(text, language="de", speaker="f01")
    assert rate == 24000
    assert token_counts and max(token_counts) <= 25
    assert len(token_counts) == 5  # 2 words (20 tokens) per chunk
    assert len(samples) == 5 * 2400
    assert samples[0] == pytest.approx(0.92)  # peak-normalized upstream-style


def test_kartoffel_handle_splits_chunk_over_max_frames():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    token_counts = []

    class FakeAcoustic:
        def run(self, _session, inputs):
            tokens = len(inputs["tokens"][0])
            token_counts.append(tokens)
            return [[0.0] * 80], [1.0], [1.0], [float(tokens)]

    class FakeVocoder:
        def run(self, _session, inputs):
            return [[[0.5] * 2400]]

    def fake_phonemize(text):
        n = 10 * len(text.split())
        return types.SimpleNamespace(ids=tuple(range(n)), stress=tuple([0] * n))

    handle = KartoffelHandle(
        FakeAcoustic(),
        FakeVocoder(),
        fake_phonemize,
        ["m10"],
        max_tokens=100,
        max_frames=10,
    )
    samples, rate = handle.synthesize("zwei worte", language="de", speaker="m10")
    assert rate == 24000
    assert token_counts == [20, 10, 10]
    assert len(samples) == 2 * 2400
    assert samples[0] == pytest.approx(0.92)


def test_kartoffel_handle_recursively_splits_over_max_frames():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    token_counts = []

    class FakeAcoustic:
        def run(self, _session, inputs):
            tokens = len(inputs["tokens"][0])
            token_counts.append(tokens)
            return [[0.0] * 4], [1.0], [1.0], [float(tokens)]

    class FakeVocoder:
        def run(self, _session, inputs):
            return [[[0.5] * 2400]]

    def fake_phonemize(text):
        n = 10 * len(text.split())
        return types.SimpleNamespace(ids=tuple(range(n)), stress=tuple([0] * n))

    handle = KartoffelHandle(
        FakeAcoustic(),
        FakeVocoder(),
        fake_phonemize,
        ["m10"],
        max_tokens=100,
        max_frames=15,
    )
    samples, rate = handle.synthesize("eins zwei drei vier", language="de", speaker="m10")
    assert rate == 24000
    assert token_counts == [40, 20, 10, 10, 20, 10, 10]
    assert len(samples) == 4 * 2400


def test_kartoffel_handle_caps_single_word_over_max_frames():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    seen_shapes = []

    class FakeAcoustic:
        def run(self, _session, inputs):
            frames = 20
            return (
                [[[0.0] * 80 for _ in range(frames)]],
                [[1.0] * frames],
                [[1.0] * frames],
                [20.0],
            )

    class FakeVocoder:
        def run(self, _session, inputs):
            seen_shapes.append((inputs["mel"].shape, inputs["f0"].shape, inputs["uv"].shape))
            return [[[0.5] * 240]]

    def fake_phonemize(text):
        return types.SimpleNamespace(ids=(1,), stress=(0,))

    handle = KartoffelHandle(
        FakeAcoustic(),
        FakeVocoder(),
        fake_phonemize,
        ["m10"],
        max_tokens=10,
        max_frames=5,
    )
    samples, rate = handle.synthesize("wort", language="de", speaker="m10")
    assert rate == 24000
    assert samples
    # Capped from 20 frames to max_frames=5 along the time axis; the
    # 80-mel feature axis stays intact even though 80 > max_frames.
    assert seen_shapes == [((1, 5, 80), (1, 5), (1, 5))]


def test_kartoffel_handle_chunk_trial_errors_and_partial_split():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    token_counts = []
    speaker_indices = []
    phonemize_calls = []

    class FakeAcoustic:
        def run(self, _session, inputs):
            token_counts.append(len(inputs["tokens"][0]))
            speaker_indices.append(int(inputs["speaker"][0]))
            return [[0.0] * 4], [1.0], [1.0], [5.0]

    class FakeVocoder:
        def run(self, _session, inputs):
            return [[[0.5] * 240]]

    def phonemize(text):
        phonemize_calls.append(text)
        if text == "bad":
            raise ValueError("NothingToPronounce")
        n = 2 * len(text.split())
        return types.SimpleNamespace(ids=tuple(range(n)), stress=tuple([0] * n))

    handle = KartoffelHandle(
        FakeAcoustic(),
        FakeVocoder(),
        phonemize,
        ["f01"],
        max_tokens=2,
        max_frames=4,
    )
    # Whole text phonemizes, but a single-word trial raises ValueError and
    # the over-token-limit chunk splits into a skipped unpronounceable word
    # plus the remaining pronounceable chunk.
    assert handle._chunks("bad x") == ["bad", "x"]
    samples, rate = handle.synthesize("bad x", language="de")
    assert rate == 24000 and len(samples) == 240
    assert token_counts == [2]
    assert speaker_indices == [0]  # default m10 absent -> first roster voice
    # warm_up falls back to the first available voice too.
    handle.warm_up()
    assert "Hallo." in phonemize_calls
    assert speaker_indices[-1] == 0


def test_load_kartoffel_model_happy_path(tmp_path, monkeypatch):
    import json
    import types
    from types import SimpleNamespace

    from local_speech_server.tts.builtin_voices import KARTOFFEL_SNAPSHOT_PATTERNS
    from local_speech_server.tts.loaders import kartoffel

    repo = tmp_path / "snapshot"
    (repo / "src").mkdir(parents=True)
    (repo / "config.json").write_text(
        json.dumps(
            {
                "speakers": ["f01", "m25"],
                "sample_rate": 22050,
                "max_tokens": 16,
                "max_frames": 50,
            }
        ),
        encoding="utf-8",
    )
    snapshot_calls = []
    session_calls = []
    frontends = []

    def fake_snapshot(model_id, allow_patterns=None):
        snapshot_calls.append((model_id, list(allow_patterns)))
        return str(repo)

    class FakeSessionOptions:
        pass

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = Path(path).name
            session_calls.append(
                (
                    "session",
                    self.path,
                    providers,
                    sess_options.intra_op_num_threads,
                    sess_options.inter_op_num_threads,
                    sess_options.graph_optimization_level,
                )
            )

        def run(self, _session, inputs):
            session_calls.append(("run", self.path))
            if self.path == "acoustic.onnx":
                frames = 10
                return (
                    [[[0.0] * 80 for _ in range(frames)]],
                    [[1.0] * frames],
                    [[1.0] * frames],
                    [float(frames)],
                )
            return [[[0.25] * 240]]

    hf = types.ModuleType("huggingface_hub")
    hf.snapshot_download = fake_snapshot
    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = FakeSessionOptions
    ort.GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL="all")
    ort.InferenceSession = FakeSession
    tv_pkg = types.ModuleType("tiny_voca")
    tv_pkg.__path__ = []
    tv_text = types.ModuleType("tiny_voca.text")
    tv_text.set_frontend = frontends.append
    tv_text.phonemize = lambda text: SimpleNamespace(ids=(1, 2), stress=(0, 0))
    tv_pkg.text = tv_text
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tiny_voca", tv_pkg)
    monkeypatch.setitem(sys.modules, "tiny_voca.text", tv_text)

    try:
        handle = kartoffel.load_kartoffel_model()
    finally:
        kartoffel._remove_injected_imports()
    assert snapshot_calls == [
        (KARTOFFEL_HF_MODEL_ID, list(KARTOFFEL_SNAPSHOT_PATTERNS)),
    ]
    assert frontends == ["own"]
    assert handle.speakers == ["f01", "m25"]  # taken from the snapshot config
    sessions = [call for call in session_calls if call[0] == "session"]
    assert {call[1] for call in sessions} == {"acoustic.onnx", "vocoder.onnx"}
    for call in sessions:
        assert call[2] == ["CPUExecutionProvider"]
        assert call[3] <= 4 and call[4] == 1
        assert call[5] == "all"
    # Loader runs warm_up; both graphs were queried.
    assert ("run", "acoustic.onnx") in session_calls
    assert ("run", "vocoder.onnx") in session_calls
    samples, rate = handle.synthesize("Hallo.", language="de")
    assert rate == 22050
    assert samples and max(abs(v) for v in samples) == pytest.approx(0.92)


def test_kartoffel_handle_warm_up_runs_short_synthesis():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    seen = []

    class FakeAcoustic:
        def run(self, _session, inputs):
            seen.append(("acoustic", len(inputs["tokens"][0])))
            return [[0.0] * 80], [1.0], [1.0], [[1]]

    class FakeVocoder:
        def run(self, _session, inputs):
            seen.append(("vocoder", len(inputs["mel"])))
            return [[[0.5] * 2400]]

    def fake_phonemize(text):
        seen.append(("phonemize", text))
        return types.SimpleNamespace(ids=(1, 2), stress=(0, 0))

    handle = KartoffelHandle(FakeAcoustic(), FakeVocoder(), fake_phonemize, ["m10", "f01"])
    handle.warm_up()
    assert ("phonemize", "Hallo.") in seen
    assert any(kind == "acoustic" for kind, _ in seen)
    assert any(kind == "vocoder" for kind, _ in seen)


def test_kartoffel_handle_unpronounceable_text_is_brief_silence():
    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    def nothing_to_pronounce(text):
        raise ValueError("the text has nothing to pronounce")

    handle = KartoffelHandle(None, None, nothing_to_pronounce, ["m10"])
    samples, rate = handle.synthesize("!!!", language="de", speaker="m10")
    assert rate == 24000
    assert samples == [0.0] * 1200  # 50 ms silence; acoustic never called


def test_kartoffel_handle_rejects_other_languages_and_unknown_voices():
    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    handle = KartoffelHandle(None, None, lambda t: None, ["m10", "f01"])
    with pytest.raises(ValueError, match="German only"):
        handle.synthesize("Hello.", language="en", speaker="m10")
    with pytest.raises(ValueError, match="Unknown Kartoffel"):
        handle.synthesize("Hallo.", language="de", speaker="s99")


def test_kartoffel_voice_options_and_spoken_languages():
    de_options = kartoffel_voice_options("de")
    assert [value for _label, value in de_options] == list(KARTOFFEL_VOICES["de"])
    assert de_options[0] == ("f01 (female, built-in)", "f01")
    assert ("f05 (male, built-in)", "f05") in de_options
    assert ("m10 (male, built-in default)", "m10") in de_options
    assert ("s01 (studio/narrator, built-in)", "s01") in de_options
    placeholder = (
        "not supported by Kartoffel TinyVoca Nano (German only); Pi answers in German instead"
    )
    assert kartoffel_voice_options("en") == [(f"EN \u2014 {placeholder}", "")]
    assert kartoffel_voice_options("ru") == [(f"RU \u2014 {placeholder}", "")]
    assert spoken_language_options("kartoffel-nano") == [
        ("Auto-detect (de)", "auto"),
        ("Deutsch", "de"),
    ]
    assert spoken_language_options("neutts-mini") == [
        ("Auto-detect (en/de)", "auto"),
        ("English", "en"),
        ("Deutsch", "de"),
    ]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_tts_engine_cli_and_env(monkeypatch):
    parser = build_parser()
    assert parser.parse_args(["--tts-engine", "neutts-mini"]).tts_engine == "neutts-mini"
    assert parser.parse_args(["--tts-engine", "piper"]).tts_engine == "piper"
    assert parser.parse_args(["--tts-engine", "kartoffel-nano"]).tts_engine == "kartoffel-nano"
    assert parser.parse_args(["--tts-engine", "neutts"]).tts_engine == "neutts-mini"
    assert parser.parse_args(["--tts-engine", "kartoffel"]).tts_engine == "kartoffel-nano"
    with pytest.raises(SystemExit):
        parser.parse_args(["--tts-engine", "not-an-engine"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--tts-engine", "mms"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--tts-engine", "chatterbox"])
    assert parser.parse_args([]).tts_engine == "piper"
    monkeypatch.setenv("LOCAL_SPEECH_TTS_ENGINE", "kartoffel")
    args = build_parser().parse_args([])
    assert args.tts_engine == "kartoffel-nano"


def test_kartoffel_chunks_binary_search_avoids_quadratic_phonemization():
    import types

    from local_speech_server.tts.loaders.kartoffel import KartoffelHandle

    calls = 0

    def phonemize(text):
        nonlocal calls
        calls += 1
        words = text.split()
        # 2 tokens per word
        n = 2 * len(words)
        return types.SimpleNamespace(ids=tuple(range(n)), stress=tuple([0] * n))

    handle = KartoffelHandle(None, None, phonemize, ["m10"], max_tokens=16)
    sentence = " ".join(f"wort{i}" for i in range(64))
    chunks = handle._chunks(sentence)
    assert len(chunks) == 8
    assert " ".join(chunks) == sentence
    # 64 words at 8 words/chunk: linear scan would take ~65+ calls, binary
    # search over 8 chunks stays well below that and scales O(k log N).
    assert calls < 55


def test_load_kartoffel_model_passes_env_revision_and_appends_sys_path(tmp_path, monkeypatch):
    import json
    import types
    from types import SimpleNamespace

    from local_speech_server.tts.loaders import kartoffel

    repo = tmp_path / "snapshot"
    (repo / "src").mkdir(parents=True)
    (repo / "config.json").write_text(
        json.dumps({"speakers": ["f01"], "sample_rate": 24000}),
        encoding="utf-8",
    )
    seen_kwargs: list[dict[str, object]] = []
    seen_path_index: list[int] = []

    def fake_snapshot(model_id, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return str(repo)

    class FakeSessionOptions:
        pass

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = Path(path).name

        def run(self, _session, inputs):
            if self.path == "acoustic.onnx":
                return ([[[0.0] * 80]], [[1.0]], [[1.0]], [1.0])
            return [[[0.25] * 120]]

    def fake_set_frontend(name):
        # Record where repo/src was added on sys.path (must not be index 0).
        seen_path_index.append(sys.path.index(str(repo / "src")))

    hf = types.ModuleType("huggingface_hub")
    hf.snapshot_download = fake_snapshot
    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = FakeSessionOptions
    ort.GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL="all")
    ort.InferenceSession = FakeSession
    tv_pkg = types.ModuleType("tiny_voca")
    tv_pkg.__path__ = []
    tv_text = types.ModuleType("tiny_voca.text")
    tv_text.set_frontend = fake_set_frontend
    tv_text.phonemize = lambda text: SimpleNamespace(ids=(1, 2), stress=(0, 0))
    tv_pkg.text = tv_text
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tiny_voca", tv_pkg)
    monkeypatch.setitem(sys.modules, "tiny_voca.text", tv_text)
    monkeypatch.setenv("WILHELM_KARTOFFEL_REVISION", "deadbeef" * 5)

    try:
        kartoffel.load_kartoffel_model()
    finally:
        kartoffel._remove_injected_imports()

    assert seen_kwargs and seen_kwargs[0].get("revision") == "deadbeef" * 5
    assert seen_path_index and seen_path_index[0] > 0
