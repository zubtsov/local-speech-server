"""Speech output: Piper or the optional Hugging Face engines.

One engine is selected at a time (``piper`` / ``kartoffel-nano``; see
:mod:`local_speech_server.tts`). Its per-language "voice" means:

* piper -- a catalogue ``.onnx`` voice file;
* kartoffel-nano -- a built-in Kartoffel TinyVoca Nano speaker id for
  German only (74 voices, default ``m10``).

Loaded voices/models are cached so switching selections or engines back
and forth does not reload anything. Everything is lazy: nothing downloads
or loads until :meth:`ensure_loaded` / :meth:`synthesize` needs it.
"""

from __future__ import annotations

import logging
import threading
import wave
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any

from local_speech_server.core.atomic_io import atomic_open
from local_speech_server.languages import normalize_language
from local_speech_server.tts.builtin_voices import (
    BUILTIN_VOICE_BANKS,
    BuiltinVoiceBank,
)
from local_speech_server.tts.engines import engine_languages, normalize_engine_id
from local_speech_server.tts.loaders import load_kartoffel_model
from local_speech_server.tts.wav import samples_to_pcm16_bytes, write_pcm16_wav
from local_speech_server.voices import (
    VOICE_CATALOGUE,
    download_voice,
    normalize_voice_name,
    resolve_voice_file,
    voice_filename,
    voice_language,
    voice_stem,
)

logger = logging.getLogger(__name__)


class VoiceMissingError(RuntimeError):
    """The voice for a language has not been downloaded/provided yet."""


class Speaker:
    """Speech-output wrapper: Piper or an optional HF engine."""

    def __init__(
        self,
        voices_dir: Path,
        voice_loader: Any = None,  # injectable for tests (Piper)
        *,
        engine: str = "piper",
        kartoffel_loader: Any = None,  # injectable for tests: () -> handle; CPU-only (ONNX)
        transcriber: Any = None,  # kept optional for caller compatibility
        auto_download: bool = False,
    ) -> None:
        self.voices_dir = Path(voices_dir)
        self._voice_loader = voice_loader
        self.engine = normalize_engine_id(engine)
        self._transcriber = transcriber
        self._auto_download = bool(auto_download)
        self._builtin_loaders = {
            "kartoffel-nano": kartoffel_loader or load_kartoffel_model,
        }
        self._voices: dict[str, Any] = {}  # Piper cache, keyed by voice file name
        self._builtin_models: dict[str, Any] = {}  # engine id -> built-in voice handle
        self._builtin_load_locks = {
            engine_id: threading.Lock() for engine_id in BUILTIN_VOICE_BANKS
        }
        self._selected: dict[str, str] = {}  # language -> Piper voice file name
        self._builtin_selections: dict[str, dict[str, str]] = {
            engine_id: {} for engine_id in BUILTIN_VOICE_BANKS
        }
        self._lock = threading.Lock()
        self._piper_load_lock = threading.Lock()
        # Serializes actual synthesis across the turn's prefetch worker
        # and an abandoned previous turn's worker (Stop/barge-in can leave
        # one model call in flight); the backends are not all safe to call
        # concurrently.
        self._synth_lock = threading.Lock()

    def set_transcriber(self, transcriber: Any) -> None:
        """Attach/replace the optional transcriber reference."""
        self._transcriber = transcriber

    # -- engine selection ---------------------------------------------------

    def set_engine(self, engine: str | None) -> bool:
        """Switch speech engine; True when it actually changed.

        Cached models of every engine are kept, so switching back is
        free. Kartoffel TinyVoca Nano is CPU-only ONNX and downloads
        once, on first de use.
        """
        wanted = normalize_engine_id(engine)
        with self._lock:
            if wanted == self.engine:
                return False
            self.engine = wanted
            return True

    # -- Piper voice selection ------------------------------------------------

    def _load_voice(self, model_path: Path, config_path: Path | None = None) -> Any:
        if self._voice_loader is not None:
            return self._voice_loader(model_path)
        try:
            from piper_tts.voice import PiperVoice
        except ImportError:  # piper-tts < 1.9 exposed the same API as `piper`
            from piper.voice import PiperVoice  # type: ignore[no-redef]

        voice = PiperVoice.load(model_path, config_path=config_path)
        # Warm the ONNX graphs / phonemizer once at load time (preloaded
        # in the background at startup) instead of on the first sentence.
        warm_text = {
            "en": "Hello.",
            "de": "Hallo.",
            "ru": "\u041f\u0440\u0438\u0432\u0435\u0442.",
        }
        lang = voice_language(model_path.name) or "en"
        try:
            for _chunk in voice.synthesize(warm_text.get(lang, "Hello.")):
                break
        except Exception:
            logger.debug("Piper voice warm-up failed", exc_info=True)
        return voice

    def _engine(self) -> str:
        """Snapshot the active engine under the short state lock."""
        with self._lock:
            return self.engine

    def selected_filename(self, language: str, engine: str | None = None) -> str:
        """Voice identifier used for a language under the active engine.

        Piper: the ``.onnx`` file name. Kartoffel: the built-in speaker id
        (empty for ``en``/``ru`` -- there is no voice to name).
        """
        return self._selected_filename_for(
            engine if engine is not None else self._engine(), language
        )

    def _selected_filename_for(self, engine: str, language: str) -> str:
        lang = normalize_language(language)
        engine = normalize_engine_id(engine)
        bank = BUILTIN_VOICE_BANKS.get(engine)
        if bank is not None:
            if lang not in bank.languages:
                return ""
            with self._lock:
                selected = self._builtin_selections[bank.engine_id].get(lang)
            return selected or bank.defaults[lang]
        with self._lock:
            selected = self._selected.get(lang)
        return selected or voice_filename(lang)

    def set_voice(self, language: str, voice: str | Path) -> str:
        """Select the voice for a language under the active engine.

        Returns the canonical identifier (Piper file name or Kartoffel
        speaker id). Raises ``ValueError`` for a voice that cannot serve
        ``language`` under the active engine (a Piper voice of another
        language, or any voice at all for a language the engine does not
        speak -- e.g. English/Russian under Kartoffel TinyVoca Nano) --
        feeding e.g. Cyrillic text to an English-only voice produces
        gibberish.
        """
        lang = normalize_language(language)
        engine = self._engine()
        bank = BUILTIN_VOICE_BANKS.get(engine)
        if bank is not None:
            if lang not in bank.languages:
                raise ValueError(self._builtin_unsupported_message(bank, lang))
            filename = self._validate_builtin_voice(bank, lang, voice, selecting=True)
            with self._lock:
                self._builtin_selections[bank.engine_id][lang] = filename
            return filename
        filename = normalize_voice_name(voice)
        voice_lang = voice_language(filename)
        if voice_lang is not None and voice_lang != lang:
            raise ValueError(
                f"voice {filename!r} is a {voice_lang.upper()} voice and cannot "
                f"be selected for {lang.upper()} sentences"
            )
        with self._lock:
            self._selected[lang] = filename
        return filename

    def reset_voice(self, language: str | None = None) -> None:
        """Forget the selection for one language (all when ``None``); defaults apply."""
        with self._lock:
            if language is None:
                self._selected.clear()
                for selected in self._builtin_selections.values():
                    selected.clear()
            else:
                lang = normalize_language(language)
                self._selected.pop(lang, None)
                for selected in self._builtin_selections.values():
                    selected.pop(lang, None)

    # -- built-in voice validation -------------------------------------------

    @staticmethod
    def _builtin_unsupported_message(bank: BuiltinVoiceBank, lang: str) -> str:
        return (
            f"{bank.product_name} has no {lang.upper()} voice "
            "(German only); Pi is asked to answer in German "
            f"instead, and any {lang.upper()} sentence it still "
            f"produces stays text-only under {bank.product_name} -- "
            "switch to Piper for English/Russian speech"
        )

    @staticmethod
    def _builtin_unknown_message(bank: BuiltinVoiceBank, lang: str, filename: str) -> str:
        voices = bank.voices[lang]
        return (
            f"unknown {bank.product_name} voice {filename!r}; "
            "German speaker ids are e.g. m10/f01/s01 "
            f"({len(voices)} in the voice dropdown)"
        )

    @staticmethod
    def _builtin_wrong_language_message(
        bank: BuiltinVoiceBank,
        lang: str,
        filename: str,
        voice_lang: str,
        *,
        selecting: bool,
    ) -> str:
        verb = "be selected for" if selecting else "speak"
        tail = (
            f"one of {', '.join(bank.voices[lang][:3])}... (German voices in the dropdown)"
            if selecting
            else "a German voice (m10/f01/s01...)"
        )
        return (
            f"voice {filename!r} is a {voice_lang.upper()} voice and cannot {verb} "
            f"{lang.upper()} sentences under {bank.product_name}; use {tail}"
        )

    def _validate_builtin_voice(
        self,
        bank: BuiltinVoiceBank,
        lang: str,
        voice: str | Path,
        *,
        selecting: bool,
    ) -> str:
        filename = bank.normalize(voice)
        voice_lang = bank.language_of(filename)
        if voice_lang is None:
            raise ValueError(self._builtin_unknown_message(bank, lang, filename))
        if voice_lang != lang:
            raise ValueError(
                self._builtin_wrong_language_message(
                    bank, lang, filename, voice_lang, selecting=selecting
                )
            )
        return filename

    # -- loading --------------------------------------------------------------

    def ensure_loaded(
        self,
        language: str,
        voice: str | Path | None = None,
        *,
        engine: str | None = None,
    ) -> None:
        """Load the model/voice for ``language`` under the selected engine."""
        target_engine = self._engine() if engine is None else normalize_engine_id(engine)
        lang = normalize_language(language)
        bank = BUILTIN_VOICE_BANKS.get(target_engine)
        if bank is not None:
            self._ensure_builtin_loaded(bank, lang)
            return
        self._ensure_piper_loaded(target_engine, lang, voice)

    def preload(self, engine: str | None = None) -> None:
        """Warm the default voices for an engine in the background."""
        target_engine = self._engine() if engine is None else normalize_engine_id(engine)
        for language in engine_languages(target_engine):
            try:
                self.ensure_loaded(language, engine=target_engine)
            except Exception:
                logger.debug("TTS preload failed for %s/%s", target_engine, language, exc_info=True)

    def _ensure_builtin_loaded(self, bank: BuiltinVoiceBank, lang: str) -> Any:
        if lang not in bank.languages:
            raise VoiceMissingError(self._builtin_unsupported_message(bank, lang))
        with self._lock:
            existing = self._builtin_models.get(bank.engine_id)
            if existing is not None:
                return existing
        with self._builtin_load_locks[bank.engine_id]:
            with self._lock:
                existing = self._builtin_models.get(bank.engine_id)
                if existing is not None:
                    return existing
            loaded = self._builtin_loaders[bank.engine_id]()
            with self._lock:
                self._builtin_models[bank.engine_id] = loaded
            return loaded

    def _resolve_piper_voice(self, filename: str) -> tuple[str, Path, Path]:
        """Resolve a Piper voice to (cache key, model path, config path).

        The cache key uses the actual resolved file name so different
        casings of the same on-disk voice share one loaded model.
        """
        model_path = resolve_voice_file(self.voices_dir, filename)
        config_path = resolve_voice_file(self.voices_dir, model_path.name + ".json")
        return model_path.name, model_path, config_path

    @staticmethod
    def _is_catalogue_voice(filename: str) -> bool:
        stem_lower = voice_stem(filename).lower()
        return any(known.lower() == stem_lower for known in VOICE_CATALOGUE)

    def _ensure_piper_loaded(self, engine: str, lang: str, voice: str | Path | None = None) -> str:
        filename = (
            normalize_voice_name(voice)
            if voice is not None
            else self._selected_filename_for(engine, lang)
        )
        voice_lang = voice_language(filename)
        if voice_lang is not None and voice_lang != lang:
            raise ValueError(
                f"voice {filename!r} is a {voice_lang.upper()} voice and cannot "
                f"be selected for {lang.upper()} sentences"
            )
        cache_key, model_path, config_path = self._resolve_piper_voice(filename)
        with self._lock:
            if cache_key in self._voices:
                return cache_key

        def _ready(mp: Path, cp: Path) -> bool:
            return mp.is_file() and cp.is_file() and mp.stat().st_size > 1024

        with self._piper_load_lock:
            with self._lock:
                if cache_key in self._voices:
                    return cache_key
            if self._voice_loader is None and not _ready(model_path, config_path):
                if self._auto_download and self._is_catalogue_voice(filename):
                    try:
                        download_voice(self.voices_dir, filename)
                    except Exception as exc:
                        stem = voice_stem(filename)
                        raise VoiceMissingError(
                            f"Failed to auto-download {lang.upper()} Piper voice {stem!r} "
                            f"into {self.voices_dir}: {exc}"
                        ) from exc
                    cache_key, model_path, config_path = self._resolve_piper_voice(filename)
                if not _ready(model_path, config_path):
                    stem = filename[: -len(".onnx")]
                    raise VoiceMissingError(
                        f"No {lang.upper()} Piper voice {stem!r} found in "
                        f"{self.voices_dir} (expected {model_path.name}). Run: "
                        f"local-speech-download-voices {stem} "
                        "(or pick an installed voice)."
                    )
            loaded = self._load_voice(model_path, config_path)
            with self._lock:
                self._voices[cache_key] = loaded
        return cache_key

    # -- synthesis --------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        language: str,
        out_path: str | Path,
        voice: str | Path | None = None,
        *,
        engine: str | None = None,
    ) -> float:
        """Synthesize one chunk of text to a WAV file; returns duration (s).

        The active engine is snapshotted once so a concurrent engine switch
        cannot mix e.g. Piper dispatch with a Kartoffel voice name. ``engine``
        optionally pins a turn to the engine that planned its language
        constraint. Model loading/downloading happens before ``_synth_lock``
        is taken; the lock only serializes the actual backend inference call.
        """
        lang = normalize_language(language)
        target_engine = self._engine() if engine is None else normalize_engine_id(engine)
        bank = BUILTIN_VOICE_BANKS.get(target_engine)
        if bank is not None:
            return self._synthesize_builtin(bank, text, lang, out_path, voice)
        return self._synthesize_piper(target_engine, text, lang, out_path, voice)

    def _synthesize_piper(
        self,
        engine: str,
        text: str,
        lang: str,
        out_path: str | Path,
        voice: str | Path | None,
    ) -> float:
        filename = (
            normalize_voice_name(voice)
            if voice is not None
            else self._selected_filename_for(engine, lang)
        )
        cache_key = self._ensure_piper_loaded(engine, lang, voice=filename)
        with self._lock:
            voice_obj = self._voices[cache_key]
        total_frames = 0
        sample_rate = 0
        with self._synth_lock:
            chunks = iter(voice_obj.synthesize(text))
            first = next(chunks, None)
            if first is not None:
                with atomic_open(out_path) as temp_file, wave.open(temp_file, "wb") as wav:
                    for chunk in chain((first,), chunks):
                        if sample_rate == 0:
                            sample_rate = chunk.sample_rate
                            wav.setnchannels(chunk.sample_channels)
                            wav.setsampwidth(chunk.sample_width)
                            wav.setframerate(sample_rate)
                        wav.writeframes(chunk.audio_int16_bytes)
                        total_frames += len(chunk.audio_int16_bytes) // (
                            chunk.sample_width * chunk.sample_channels
                        )
        if sample_rate == 0:
            # Piper legitimately yields no chunks for unpronounceable text
            # (e.g. "---" / "..."): speak a brief silence instead of raising.
            return write_pcm16_wav(out_path, [0.0] * 1102, 22050)
        return total_frames / sample_rate

    def _synthesize_builtin(
        self,
        bank: BuiltinVoiceBank,
        text: str,
        lang: str,
        out_path: str | Path,
        voice: str | Path | None,
    ) -> float:
        # Language guard first: an unsupported language must never reach
        # the model -- not even trigger its download.
        if lang not in bank.languages:
            raise VoiceMissingError(self._builtin_unsupported_message(bank, lang))
        if voice is not None:
            speaker_name = self._validate_builtin_voice(bank, lang, voice, selecting=False)
        else:
            speaker_name = self._selected_filename_for(bank.engine_id, lang)
        model = self._ensure_builtin_loaded(bank, lang)
        with self._synth_lock:
            samples, sample_rate = model.synthesize(text, language=lang, speaker=speaker_name)
        return write_pcm16_wav(out_path, samples, sample_rate)

    def synthesize_stream(
        self,
        text: str,
        language: str,
        voice: str | Path | None = None,
        *,
        engine: str | None = None,
    ) -> Iterator[tuple[bytes, int, int, int]]:
        """Yield ``(pcm_bytes, sample_rate, channels, sample_width)`` chunks as synthesized."""
        lang = normalize_language(language)
        target_engine = self._engine() if engine is None else normalize_engine_id(engine)
        bank = BUILTIN_VOICE_BANKS.get(target_engine)
        if bank is not None:
            yield from self._synthesize_builtin_stream(bank, text, lang, voice)
            return
        yield from self._synthesize_piper_stream(target_engine, text, lang, voice)

    def _synthesize_piper_stream(
        self,
        engine: str,
        text: str,
        lang: str,
        voice: str | Path | None,
    ) -> Iterator[tuple[bytes, int, int, int]]:
        filename = (
            normalize_voice_name(voice)
            if voice is not None
            else self._selected_filename_for(engine, lang)
        )
        cache_key = self._ensure_piper_loaded(engine, lang, voice=filename)
        with self._lock:
            voice_obj = self._voices[cache_key]
        yielded = False
        with self._synth_lock:
            for chunk in voice_obj.synthesize(text):
                audio_bytes = bytes(chunk.audio_int16_bytes)
                if not audio_bytes:
                    continue
                yielded = True
                yield (
                    audio_bytes,
                    int(chunk.sample_rate),
                    int(chunk.sample_channels),
                    int(chunk.sample_width),
                )
        if not yielded:
            yield b"\x00\x00" * 1102, 22050, 1, 2

    def _synthesize_builtin_stream(
        self,
        bank: BuiltinVoiceBank,
        text: str,
        lang: str,
        voice: str | Path | None,
    ) -> Iterator[tuple[bytes, int, int, int]]:
        if lang not in bank.languages:
            raise VoiceMissingError(self._builtin_unsupported_message(bank, lang))
        if voice is not None:
            speaker_name = self._validate_builtin_voice(bank, lang, voice, selecting=False)
        else:
            speaker_name = self._selected_filename_for(bank.engine_id, lang)
        model = self._ensure_builtin_loaded(bank, lang)
        with self._synth_lock:
            stream_fn = getattr(model, "synthesize_stream", None)
            if callable(stream_fn):
                yielded = False
                for samples, sample_rate in stream_fn(text, language=lang, speaker=speaker_name):
                    pcm_bytes, _frames = samples_to_pcm16_bytes(samples)
                    if pcm_bytes:
                        yielded = True
                        yield pcm_bytes, int(sample_rate), 1, 2
                if not yielded:
                    yield b"\x00\x00" * 1102, int(getattr(model, "sample_rate", 24000)), 1, 2
            else:
                samples, sample_rate = model.synthesize(text, language=lang, speaker=speaker_name)
                pcm_bytes, _frames = samples_to_pcm16_bytes(samples)
                yield pcm_bytes, int(sample_rate), 1, 2
