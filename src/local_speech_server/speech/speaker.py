"""Speech output: Piper or the optional Hugging Face engines.

One engine is selected at a time (``piper`` / ``neutts-mini`` /
``kartoffel-nano``; see :mod:`local_speech_server.tts`). Its per-language
"voice" means:

* piper -- a catalogue ``.onnx`` voice file;
* neutts-mini -- a built-in NeuTTS Mini 1 speaker name (en/de only, no
  Russian voice; see the built-in voice bank) or a ``.wav`` reference
  from ``voices_dir`` cloned with NeuTTS's ``add_voice`` (cloned before
  startup when the app launches on this engine);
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
from itertools import chain
from pathlib import Path
from typing import Any

from local_speech_server.core.atomic_io import atomic_open
from local_speech_server.languages import normalize_language
from local_speech_server.speech.text import detect_text_language
from local_speech_server.tts.builtin_voices import (
    BUILTIN_VOICE_BANKS,
    BuiltinVoiceBank,
)
from local_speech_server.tts.engines import normalize_engine_id
from local_speech_server.tts.loaders import (
    load_kartoffel_model,
    load_neutts_model,
)
from local_speech_server.tts.references import (
    _valid_reference_file,
    discover_reference_wavs,
    load_reference_cache,
    neutts_clone_path,
    normalize_reference_name,
    reference_file_sha256,
    reference_language_from_filename,
    resolve_reference_file,
    save_reference_cache,
    sidecar_transcript,
)
from local_speech_server.tts.wav import write_pcm16_wav
from local_speech_server.voices import (
    normalize_voice_name,
    resolve_voice_file,
    voice_filename,
    voice_language,
)

logger = logging.getLogger(__name__)
_CLONED_CACHE_KEYS = ("cloned_sha256", "cloned_transcript", "cloned_language")


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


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
        neutts_loader: Any = None,  # injectable for tests: () -> handle; CPU-only
        kartoffel_loader: Any = None,  # injectable for tests: () -> handle; CPU-only (ONNX)
        transcriber: Any = None,  # optional Whisper transcriber for reference transcripts
    ) -> None:
        self.voices_dir = Path(voices_dir)
        self._voice_loader = voice_loader
        self.engine = normalize_engine_id(engine)
        self._transcriber = transcriber
        self._builtin_loaders = {
            "neutts-mini": neutts_loader or load_neutts_model,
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
        self._neutts_lock = threading.Lock()
        # (filename) -> (source sha256, transcript, language) registered on
        # the currently loaded NeuTTS model; cleared when a model loads.
        self._neutts_registered: dict[str, tuple[str, str, str]] = {}
        # Serializes actual synthesis across the turn's prefetch worker
        # and an abandoned previous turn's worker (Stop/barge-in can leave
        # one model call in flight); the backends are not all safe to call
        # concurrently.
        self._synth_lock = threading.Lock()

    def set_transcriber(self, transcriber: Any) -> None:
        """Attach/replace the Whisper transcriber used for WAV transcripts."""
        self._transcriber = transcriber

    # -- engine selection ---------------------------------------------------

    def set_engine(self, engine: str | None) -> bool:
        """Switch speech engine; True when it actually changed.

        Cached models of every engine are kept, so switching back is
        free. NeuTTS Mini is CPU-only and downloads its gated model once,
        on first en/de use; Kartoffel TinyVoca Nano is CPU-only ONNX and
        downloads once, on first de use.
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

        Piper: the ``.onnx`` file name. NeuTTS Mini: the built-in speaker
        name (empty for languages it does not speak, e.g. ``ru`` -- there
        is no voice to name). Kartoffel: the built-in speaker id (empty
        for ``en``/``ru`` -- there is no voice to name).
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

        Returns the canonical identifier (Piper file name, NeuTTS built-in
        speaker name or reference file name, or Kartoffel speaker id).
        Raises ``ValueError`` for a voice that cannot serve ``language``
        under the active engine (a Piper voice of another language, a
        Piper ``.onnx`` passed as a cloning reference, any voice at all
        for a language the engine does not speak -- e.g. Russian under
        NeuTTS Mini, English/Russian under Kartoffel TinyVoca Nano) --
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
        if bank.engine_id == "kartoffel-nano":
            return (
                f"Kartoffel TinyVoca Nano has no {lang.upper()} voice "
                "(German only); Pi is asked to answer in German "
                f"instead, and any {lang.upper()} sentence it still "
                "produces stays text-only under Kartoffel TinyVoca Nano -- "
                "switch to Piper for English/Russian speech "
                "(NeuTTS Mini covers English/German)"
            )
        return (
            f"NeuTTS Mini 1 has no {lang.upper()} voice (it speaks "
            "English/German only); Pi is asked to answer in "
            f"English/German instead, and any {lang.upper()} "
            "sentence it still produces stays text-only under "
            "NeuTTS Mini -- switch to Piper for Russian speech"
        )

    @staticmethod
    def _builtin_unknown_message(bank: BuiltinVoiceBank, lang: str, filename: str) -> str:
        voices = bank.voices[lang]
        if bank.engine_id == "kartoffel-nano":
            return (
                f"unknown Kartoffel TinyVoca Nano voice {filename!r}; "
                "German speaker ids are e.g. m10/f01/s01 "
                f"({len(voices)} in the voice dropdown)"
            )
        return (
            f"unknown NeuTTS Mini voice {filename!r}; built-in "
            f"voices for {lang.upper()} are {', '.join(voices)}, or use a .wav voice "
            "reference in the voices folder"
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
        if bank.engine_id == "kartoffel-nano":
            tail = (
                f"one of {', '.join(bank.voices[lang][:3])}... (German voices in the dropdown)"
                if selecting
                else "a German voice (m10/f01/s01...)"
            )
            return (
                f"voice {filename!r} is a {voice_lang.upper()} voice and cannot {verb} "
                f"{lang.upper()} sentences under Kartoffel TinyVoca Nano; use {tail}"
            )
        return (
            f"voice {filename!r} is a {voice_lang.upper()} voice and cannot {verb} "
            f"{lang.upper()} sentences under NeuTTS Mini; use one of {', '.join(bank.voices[lang])}"
        )

    def _validate_neutts_reference_voice(self, lang: str, voice: str | Path) -> str:
        filename = normalize_reference_name(voice)
        resolved = resolve_reference_file(self.voices_dir, filename)
        if not _valid_reference_file(resolved):
            raise ValueError(
                f"unknown NeuTTS Mini reference {filename!r}: no valid .wav "
                f"clip in {self.voices_dir} (put a few seconds of one speaker "
                f"there as {filename})"
            )
        return resolved.name

    def _validate_builtin_voice(
        self,
        bank: BuiltinVoiceBank,
        lang: str,
        voice: str | Path,
        *,
        selecting: bool,
    ) -> str:
        if bank.engine_id == "neutts-mini":
            raw = Path(str(voice)).name.strip()
            if raw.lower().endswith(".wav"):
                return self._validate_neutts_reference_voice(lang, raw)
            if (
                raw
                and raw.lower() not in bank.voice_languages
                and not raw.lower().endswith((".onnx", ".mtv"))
                and _valid_reference_file(resolve_reference_file(self.voices_dir, f"{raw}.wav"))
            ):
                return self._validate_neutts_reference_voice(lang, f"{raw}.wav")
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

    # -- NeuTTS Mini cloned reference voices ---------------------------------

    def prepare_voice_references(
        self,
        transcriber: Any = None,
        *,
        engine: str | None = None,
    ) -> list[str]:
        """Clone reference ``.wav`` voices before the web UI starts.

        Only NeuTTS Mini needs an explicit clone artifact: its ``add_voice``
        encodes the reference into a ``.mtv`` file cached under
        ``voices_dir/.wilhelm_cache`` (with transcript/language metadata).
        Returns human-readable status notes (empty when there is nothing to
        prepare or the active engine does not need cloning).
        """
        target_engine = self._engine() if engine is None else normalize_engine_id(engine)
        if target_engine != "neutts-mini":
            return []
        bank = BUILTIN_VOICE_BANKS["neutts-mini"]
        all_references = discover_reference_wavs(self.voices_dir)
        references = [
            path
            for path in all_references
            if reference_language_from_filename(path) in (None, *bank.languages)
        ]
        if not references:
            return []
        try:
            model = self._ensure_builtin_loaded(bank, "en")
        except Exception as exc:
            return [
                f"NeuTTS Mini 1 voice references in {self.voices_dir} were not "
                f"cloned before startup ({exc}); they will clone on first use."
            ]
        if model is None:
            return [
                f"NeuTTS Mini 1 voice references in {self.voices_dir} were not "
                "cloned before startup (model unavailable)."
            ]
        notes: list[str] = []
        for path in references:
            try:
                status = self._ensure_neutts_reference_voice(
                    bank,
                    path.name,
                    model,
                    transcriber=transcriber,
                )
            except Exception as exc:
                notes.append(
                    f"Voice reference {path.name!r} could not be cloned for "
                    f"NeuTTS Mini 1 ({exc}); it stays unavailable until fixed."
                )
                continue
            if status is None:
                continue
            action, clone_lang = status
            verb = {"cloned": "Cloned", "loaded": "Loaded cloned"}.get(action, "Ready")
            notes.append(
                f"{verb} voice reference {path.name!r} for NeuTTS Mini 1 "
                f"(language {clone_lang.upper()})."
            )
        return notes

    def _ensure_neutts_reference_voice(
        self,
        bank: BuiltinVoiceBank,
        filename: str,
        model: Any,
        *,
        transcriber: Any = None,
    ) -> tuple[str, str] | None:
        add_voice = getattr(model, "add_voice", None)
        if not callable(add_voice):
            return None  # minimal test double: let synthesize record the voice
        path = resolve_reference_file(self.voices_dir, filename)
        if not _valid_reference_file(path):
            raise VoiceMissingError(
                f"Voice reference {filename!r} not found in {self.voices_dir} "
                "(put a few seconds of one speaker there as a .wav)."
            )
        active_transcriber = transcriber if transcriber is not None else self._transcriber
        with self._neutts_lock:
            try:
                source_sha = reference_file_sha256(path)
            except OSError as exc:
                raise VoiceMissingError(
                    f"could not read voice reference {path.name!r}: {exc}"
                ) from exc
            cache = load_reference_cache(self.voices_dir)
            entry = dict(cache.get(path.name, {}))
            last_saved_entry = dict(entry)

            def persist_entry() -> None:
                nonlocal last_saved_entry
                if entry != last_saved_entry:
                    cache[path.name] = entry
                    save_reference_cache(self.voices_dir, cache)
                    last_saved_entry = dict(entry)

            sidecar = sidecar_transcript(path)
            transcript: str | None = None
            detected_language: str | None = None
            cached_language: str | None = None
            if sidecar is not None:
                transcript = sidecar[0]
            elif (
                entry.get("wav_sha256") == source_sha
                and isinstance(entry.get("transcript"), str)
                and entry.get("transcript")
            ):
                transcript = str(entry["transcript"])
                if entry.get("language"):
                    cached_language = str(entry["language"])
            if transcript is None:
                if active_transcriber is None:
                    raise VoiceMissingError(
                        f"Voice reference {path.name!r} needs a transcript before "
                        "NeuTTS Mini 1 can clone it: put the exact words in "
                        f"{path.with_suffix('.txt').name} beside it, or start with "
                        "Whisper available so it is transcribed automatically."
                    )
                try:
                    result = active_transcriber.transcribe(path)
                except Exception as exc:
                    raise VoiceMissingError(
                        f"could not transcribe voice reference {path.name!r} ({exc})"
                    ) from exc
                text = str(getattr(result, "text", result) or "").strip()
                if not text:
                    raise VoiceMissingError(
                        f"transcription of voice reference {path.name!r} was empty"
                    )
                transcript = text
                raw_language = getattr(result, "language", None)
                if raw_language:
                    detected_language = normalize_language(str(raw_language))
            supported = set(bank.languages)
            name_language = reference_language_from_filename(path)
            text_language = detect_text_language(transcript)
            clone_language = next(
                (
                    candidate
                    for candidate in (
                        name_language,
                        detected_language,
                        cached_language,
                        text_language,
                    )
                    if candidate in supported
                ),
                "en",
            )
            entry.update(
                {
                    "wav_sha256": source_sha,
                    "transcript": transcript,
                    "language": clone_language,
                }
            )
            persist_entry()
            mtv_path = neutts_clone_path(self.voices_dir, path)
            mtv_ready = (
                _nonempty_file(mtv_path)
                and entry.get("cloned_sha256") == source_sha
                and entry.get("cloned_transcript") == transcript
                and entry.get("cloned_language") == clone_language
            )
            signature = (source_sha, transcript, clone_language)
            if self._neutts_registered.get(path.name) == signature:
                return ("ready", clone_language)
            action = "loaded"
            loaded_cached = False
            if mtv_ready:
                try:
                    add_voice(
                        path.name,
                        audio=str(mtv_path),
                        transcript=transcript,
                        language=clone_language,
                    )
                    loaded_cached = True
                except Exception:
                    logger.debug(
                        "Cached NeuTTS clone load failed for %s; regenerating",
                        mtv_path,
                        exc_info=True,
                    )
            if not loaded_cached:
                for key in _CLONED_CACHE_KEYS:
                    entry.pop(key, None)
                persist_entry()
                try:
                    mtv_path.unlink(missing_ok=True)
                except OSError:
                    pass
                save_as: Path | None = mtv_path
                try:
                    mtv_path.parent.mkdir(parents=True, exist_ok=True)
                except OSError:
                    save_as = None
                action = "cloned"
                extra = {"save_as": str(save_as)} if save_as is not None else {}
                add_voice(
                    path.name,
                    audio=str(path),
                    transcript=transcript,
                    language=clone_language,
                    **extra,
                )
                if save_as is not None and _nonempty_file(mtv_path):
                    entry.update(
                        {
                            "cloned_sha256": source_sha,
                            "cloned_transcript": transcript,
                            "cloned_language": clone_language,
                        }
                    )
                else:
                    for key in _CLONED_CACHE_KEYS:
                        entry.pop(key, None)
            persist_entry()
            self._neutts_registered[path.name] = signature
            return (action, clone_language)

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
            if bank.engine_id == "neutts-mini":
                with self._neutts_lock:
                    self._neutts_registered.clear()
            return loaded

    def _resolve_piper_voice(self, filename: str) -> tuple[str, Path, Path]:
        """Resolve a Piper voice to (cache key, model path, config path).

        The cache key uses the actual resolved file name so different
        casings of the same on-disk voice share one loaded model.
        """
        model_path = resolve_voice_file(self.voices_dir, filename)
        config_path = resolve_voice_file(self.voices_dir, model_path.name + ".json")
        return model_path.name, model_path, config_path

    def _ensure_piper_loaded(self, engine: str, lang: str, voice: str | Path | None = None) -> str:
        filename = (
            normalize_voice_name(voice)
            if voice is not None
            else self._selected_filename_for(engine, lang)
        )
        cache_key, model_path, config_path = self._resolve_piper_voice(filename)
        with self._lock:
            if cache_key in self._voices:
                return cache_key
        if self._voice_loader is None and not (
            model_path.is_file() and config_path.is_file() and model_path.stat().st_size > 1024
        ):
            stem = filename[: -len(".onnx")]
            raise VoiceMissingError(
                f"No {lang.upper()} Piper voice {stem!r} found in "
                f"{self.voices_dir} (expected {model_path.name}). Run: "
                f"uv run wilhelm-kuenstlich-download-voices {stem} "
                "(then restart the UI), or pick an installed voice."
            )
        with self._piper_load_lock:
            with self._lock:
                if cache_key in self._voices:
                    return cache_key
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
        cannot mix e.g. Piper dispatch with a NeuTTS voice name. ``engine``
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
        # the model -- not even trigger its (gated/slow) download.
        if lang not in bank.languages:
            raise VoiceMissingError(self._builtin_unsupported_message(bank, lang))
        if voice is not None:
            speaker_name = self._validate_builtin_voice(bank, lang, voice, selecting=False)
        else:
            speaker_name = self._selected_filename_for(bank.engine_id, lang)
        model = self._ensure_builtin_loaded(bank, lang)
        if bank.engine_id == "neutts-mini" and speaker_name.strip().lower().endswith(".wav"):
            self._ensure_neutts_reference_voice(bank, speaker_name, model)
        with self._synth_lock:
            samples, sample_rate = model.synthesize(text, language=lang, speaker=speaker_name)
        return write_pcm16_wav(out_path, samples, sample_rate)
