"""Voice download: /resolve/ URLs, retries, resume, atomic publish."""

import urllib.error
import urllib.request

import pytest

from local_speech_server import voices
from local_speech_server.voices import download as voices_download

URL = "https://example.invalid/model.onnx"
BODY = b"0123456789abcdef" * 64  # 1024 bytes


class FakeResponse:
    """Minimal stand-in for an http.client.HTTPResponse."""

    def __init__(self, chunks, *, status=200, headers=None, fail_after=None):
        self._chunks = list(chunks)
        self.status = status
        self.headers = headers if headers is not None else {}
        self._fail_after = fail_after  # raise ConnectionResetError after N reads

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        if self._fail_after is not None and self._fail_after == 0:
            self._fail_after = None
            raise ConnectionResetError(10054, "connection forcibly closed")
        if self._fail_after is not None:
            self._fail_after -= 1
        return self._chunks.pop(0) if self._chunks else b""


def ok_response(body=BODY, **kw):
    kw.setdefault("headers", {"Content-Length": str(len(body))})
    return FakeResponse([body], **kw)


class FakeOpener:
    """Scripted urlopen: each step is a FakeResponse or an Exception."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def range_headers(self):
        return [r.headers.get("Range") for r in self.requests]


@pytest.fixture
def opener(monkeypatch):
    def install(fake):
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        return fake

    return install


def no_sleep(_seconds):
    pass


def test_catalogue_uses_resolve_not_raw():
    # /raw/ serves the 133-byte Git-LFS pointer for .onnx models; /resolve/
    # redirects to the CDN with the real bytes. Public repo: no login needed.
    assert voices_download._CATALOGUE.endswith("/resolve/main")
    assert "/raw/" not in voices_download._CATALOGUE


def test_download_success_publishes_atomically(tmp_path, opener):
    opener(FakeOpener([ok_response()]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert not (tmp_path / "model.onnx.part").exists()


def test_connection_reset_is_retried(tmp_path, opener):
    # WinError 10054 surfaces as ConnectionResetError (or URLError wrapping it).
    fake = opener(FakeOpener([ConnectionResetError(10054, "forcibly closed"), ok_response()]))
    destiny = tmp_path / "model.onnx"
    delays = []
    voices_download._download(URL, destiny, sleep=delays.append)
    assert destiny.read_bytes() == BODY
    assert len(fake.requests) == 2
    assert delays == [2.0]


def test_mid_stream_reset_resumes_with_range(tmp_path, opener):
    first_half, second_half = BODY[:512], BODY[512:]
    part_body = FakeResponse(
        [first_half],
        headers={"Content-Length": str(len(BODY))},
        fail_after=1,  # deliver first chunk, then the connection dies
    )
    resume = FakeResponse(
        [second_half],
        status=206,
        headers={
            "Content-Length": str(len(second_half)),
            "Content-Range": f"bytes 512-{len(BODY) - 1}/{len(BODY)}",
        },
    )
    fake = opener(FakeOpener([part_body, resume]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert fake.range_headers() == [None, "bytes=512-"]


def test_mismatched_content_range_restarts_instead_of_corrupting(tmp_path, opener):
    # A 206 response whose range starts at the wrong offset must never be
    # appended to the existing partial; the client drops it and restarts.
    (tmp_path / "model.onnx.part").write_bytes(BODY[:512])
    bad_resume = FakeResponse(
        [b"WRONG" * 64],
        status=206,
        headers={
            "Content-Length": str(len(b"WRONG" * 64)),
            "Content-Range": f"bytes 100-{100 + len(b'WRONG' * 64) - 1}/{len(BODY)}",
        },
    )
    fake = opener(FakeOpener([bad_resume, ok_response()]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert fake.range_headers() == ["bytes=512-", None]


def test_206_without_content_range_restarts_cleanly(tmp_path, opener):
    (tmp_path / "model.onnx.part").write_bytes(BODY[:512])
    bad_resume = FakeResponse(
        [b"junk"],
        status=206,
        headers={"Content-Length": "4"},
    )
    fake = opener(FakeOpener([bad_resume, ok_response()]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert fake.range_headers() == ["bytes=512-", None]


def test_restart_discards_preexisting_partial(tmp_path, opener):
    part = tmp_path / "model.onnx.part"
    part.write_bytes(b"stale" * 200)
    fake = opener(FakeOpener([ok_response()]))
    voices_download._download(URL, tmp_path / "model.onnx", sleep=no_sleep, restart=True)
    assert (tmp_path / "model.onnx").read_bytes() == BODY
    assert fake.range_headers() == [None]


def test_force_ignores_stale_partial_part(tmp_path, monkeypatch):
    (tmp_path / "en_GB-alan-medium.onnx.part").write_bytes(b"stale")
    requests = []

    def recording(request, timeout=None):
        requests.append(request)
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    path = voices.download_voice(tmp_path, "en_GB-alan-medium", force=True)
    assert path.read_bytes() == b"m" * 2048
    model_requests = [r for r in requests if r.full_url.endswith(".onnx")]
    assert [r.headers.get("Range") for r in model_requests] == [None]


def test_html_error_page_is_rejected_not_published(tmp_path, monkeypatch):
    def recording(request, timeout=None):
        if request.full_url.endswith(".onnx"):
            # Large enough to pass the old size-only check.
            return ok_response(b"<!DOCTYPE html><html>" + b"x" * 2048)
        return ok_response(b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    with pytest.raises(RuntimeError, match="failed to download 1 voice file"):
        voices.download_voice(tmp_path, "en_US-amy-medium")
    assert not (tmp_path / "en_US-amy-medium.onnx").exists()
    assert not (tmp_path / "en_US-amy-medium.onnx.part").exists()


def test_server_ignoring_range_restarts_cleanly(tmp_path, opener):
    part_body = FakeResponse(
        [BODY[:512]],
        headers={"Content-Length": str(len(BODY))},
        fail_after=1,
    )
    fake = opener(FakeOpener([part_body, ok_response()]))  # 200, not 206
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY  # not BODY[:512] + BODY
    assert fake.range_headers() == [None, "bytes=512-"]


def test_truncated_body_is_retried_and_resumed(tmp_path, opener):
    truncated = FakeResponse([BODY[:512]], headers={"Content-Length": str(len(BODY))})
    resume = FakeResponse(
        [BODY[512:]],
        status=206,
        headers={
            "Content-Length": "512",
            "Content-Range": f"bytes 512-{len(BODY) - 1}/{len(BODY)}",
        },
    )
    fake = opener(FakeOpener([truncated, resume]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert fake.range_headers() == [None, "bytes=512-"]


def test_lfs_pointer_is_rejected_not_published(tmp_path, opener):
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc123\nsize 63221984\n"
    fake = opener(FakeOpener([ok_response(pointer)]))
    destiny = tmp_path / "model.onnx"
    with pytest.raises(voices_download._LfsPointerError, match="LFS pointer"):
        voices_download._download(URL, destiny, sleep=no_sleep)
    assert not destiny.exists()
    assert not (tmp_path / "model.onnx.part").exists()
    assert len(fake.requests) == 1  # wrong endpoint: retrying cannot help


def test_exhausted_retries_leave_no_corrupt_destiny(tmp_path, opener):
    fake = opener(FakeOpener([urllib.error.URLError("reset")] * 3))
    destiny = tmp_path / "model.onnx"
    with pytest.raises(urllib.error.URLError):
        voices_download._download(URL, destiny, attempts=3, sleep=no_sleep)
    assert not destiny.exists()
    assert len(fake.requests) == 3


def test_http_416_complete_part_publishes_without_rerun(tmp_path, opener):
    (tmp_path / "model.onnx.part").write_bytes(BODY)
    complete = urllib.error.HTTPError(
        URL,
        416,
        "Range Not Satisfiable",
        {"Content-Range": f"bytes */{len(BODY)}"},
        None,
    )
    fake = opener(FakeOpener([complete]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert len(fake.requests) == 1


def test_http_416_stale_partial_restarts_from_zero(tmp_path, opener):
    (tmp_path / "model.onnx.part").write_bytes(BODY[:700])
    stale = urllib.error.HTTPError(
        URL,
        416,
        "Range Not Satisfiable",
        {"Content-Range": f"bytes */{len(BODY)}"},
        None,
    )
    fake = opener(FakeOpener([stale, ok_response()]))
    destiny = tmp_path / "model.onnx"
    voices_download._download(URL, destiny, sleep=no_sleep)
    assert destiny.read_bytes() == BODY
    assert fake.range_headers() == ["bytes=700-", None]


def test_http_503_retried_but_404_not(tmp_path, opener):
    err503 = urllib.error.HTTPError(URL, 503, "Unavailable", {}, None)
    opener(FakeOpener([err503, ok_response()]))
    voices_download._download(URL, tmp_path / "a.onnx", sleep=no_sleep)
    assert (tmp_path / "a.onnx").read_bytes() == BODY

    err404 = urllib.error.HTTPError(URL, 404, "Not Found", {}, None)
    fake = opener(FakeOpener([err404, ok_response()]))
    with pytest.raises(urllib.error.HTTPError):
        voices_download._download(URL, tmp_path / "b.onnx", sleep=no_sleep)
    assert len(fake.requests) == 1
    assert not (tmp_path / "b.onnx").exists()


def test_preexisting_partial_part_is_resumed(tmp_path, opener):
    (tmp_path / "model.onnx.part").write_bytes(BODY[:512])
    resume = FakeResponse(
        [BODY[512:]],
        status=206,
        headers={
            "Content-Length": "512",
            "Content-Range": f"bytes 512-{len(BODY) - 1}/{len(BODY)}",
        },
    )
    fake = opener(FakeOpener([resume]))
    voices_download._download(URL, tmp_path / "model.onnx", sleep=no_sleep)
    assert (tmp_path / "model.onnx").read_bytes() == BODY
    assert fake.range_headers() == ["bytes=512-"]


def _populate_valid_voice(tmp_path, lang):
    model = tmp_path / voices.DEFAULT_VOICES[lang][1]
    model.write_bytes(b"x" * 2048)
    (tmp_path / (model.name + ".json")).write_bytes(b"{}")
    return model


def test_complete_voices_are_skipped(tmp_path, opener):
    models = [_populate_valid_voice(tmp_path, lang) for lang in voices.DEFAULT_VOICES]
    fake = opener(FakeOpener([]))
    assert voices.download_voices(tmp_path) == models
    assert fake.requests == []


def test_lfs_pointer_voice_is_redownloaded_via_resolve(tmp_path, monkeypatch):
    # The old /raw/ bug left 133-byte pointers behind; the size check must
    # treat them as missing and fetch the real model via /resolve/.
    for lang in ("de", "ru"):
        _populate_valid_voice(tmp_path, lang)
    model = _populate_valid_voice(tmp_path, "en")
    model.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:x\nsize 9\n")

    urls = []

    def recording(request, timeout=None):
        urls.append(request.full_url)
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    voices.download_voices(tmp_path)
    # Only the en model is re-fetched: its .json is valid, de/ru complete.
    assert len(urls) == 1
    assert "/resolve/main/" in urls[0]
    assert urls[0].endswith(".onnx")
    assert model.read_bytes() == b"m" * 2048


def test_missing_config_does_not_redownload_good_model(tmp_path, monkeypatch):
    # Regression: de model downloaded but its small .json kept getting
    # connection resets. A rerun must fetch only the .json, not 63 MB again.
    _populate_valid_voice(tmp_path, "en")
    _populate_valid_voice(tmp_path, "ru")
    de_model = _populate_valid_voice(tmp_path, "de")
    de_config = tmp_path / (de_model.name + ".json")
    de_config.write_bytes(b"")  # missing/empty config

    urls = []

    def recording(request, timeout=None):
        urls.append(request.full_url)
        return ok_response(b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    voices.download_voices(tmp_path)
    assert len(urls) == 1
    assert urls[0].endswith(".onnx.json")
    assert de_model.read_bytes() == b"x" * 2048  # untouched


def test_one_failure_does_not_abort_other_voices(tmp_path, monkeypatch):
    def flaky(request, timeout=None):
        if "de_DE" in request.full_url and request.full_url.endswith(".json"):
            raise ConnectionResetError(10054, "forcibly closed")
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    with pytest.raises(RuntimeError, match="failed to download 1 voice file"):
        voices.download_voices(tmp_path, attempts=2, sleep=no_sleep)
    # Everything except the German config landed, including Russian (after de).
    for lang in ("en", "ru"):
        model = tmp_path / voices.DEFAULT_VOICES[lang][1]
        assert model.read_bytes() == b"m" * 2048
    assert (tmp_path / voices.DEFAULT_VOICES["de"][1]).is_file()
    assert not (tmp_path / (voices.DEFAULT_VOICES["de"][1] + ".json")).exists()


def test_voice_name_parsing_and_catalogue(tmp_path):
    assert voices.normalize_voice_name("en_US-amy-medium") == "en_US-amy-medium.onnx"
    assert voices.normalize_voice_name("en_US-amy-medium.onnx") == "en_US-amy-medium.onnx"
    assert voices.normalize_voice_name("EN_US-AMY-MEDIUM.ONNX") == "EN_US-AMY-MEDIUM.ONNX"
    assert voices.normalize_voice_name("EN_US-AMY-MEDIUM.ONNX.JSON") == "EN_US-AMY-MEDIUM.ONNX"
    tmp = tmp_path / "upper"
    tmp.mkdir()
    (tmp / "EN_US-AMY-MEDIUM.ONNX").write_bytes(b"x")
    assert [p.name for p in voices.discover_voice_files(tmp)] == ["EN_US-AMY-MEDIUM.ONNX"]
    assert voices.voice_stem("de_DE-thorsten-high.onnx") == "de_DE-thorsten-high"
    assert voices.voice_language("ru_RU-dmitri-low.onnx") == "ru"
    assert voices.voice_language("en_GB-alba-medium") == "en"
    assert voices.voice_language("my-custom-voice") is None
    # Every default voice is in the catalogue and first for its language.
    for lang, (_remote, filename) in voices.DEFAULT_VOICES.items():
        stem = voices.voice_stem(filename)
        assert voices.VOICE_CATALOGUE[stem][1] == lang
        assert voices.known_voices(lang)[0] == stem
    assert "en_US-amy-medium" in voices.known_voices("en")
    assert all(not v.startswith("ru_") for v in voices.known_voices("en"))


def test_discover_voices_and_downloaded_state(tmp_path):
    assert voices.discover_voice_files(tmp_path) == []
    assert voices.discover_voice_files(tmp_path / "missing") == []
    model = _populate_valid_voice(tmp_path, "en")
    partial = tmp_path / "en_US-amy-medium.onnx"
    partial.write_bytes(b"x" * 2048)  # no .onnx.json yet
    found = [p.name for p in voices.discover_voice_files(tmp_path)]
    assert found == sorted([model.name, partial.name])
    assert voices.voice_is_downloaded(tmp_path, "en_GB-jarvis-high")
    assert not voices.voice_is_downloaded(tmp_path, "en_US-amy-medium")
    assert not voices.voice_is_downloaded(tmp_path, "de_DE-thorsten-medium")


def test_download_voice_by_name_uses_its_catalogue_path(tmp_path, monkeypatch):
    urls = []

    def recording(request, timeout=None):
        urls.append(request.full_url)
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    path = voices.download_voice(tmp_path, "en_GB-alan-medium")
    assert path == tmp_path / "en_GB-alan-medium.onnx"
    assert path.read_bytes() == b"m" * 2048
    assert (tmp_path / "en_GB-alan-medium.onnx.json").read_bytes() == b"{}"
    assert any("/en/en_GB/alan/medium/en_GB-alan-medium.onnx" in u for u in urls)
    assert any(u.endswith("en_GB-alan-medium.onnx.json") for u in urls)
    # Already complete: a second call downloads nothing.
    urls.clear()
    voices.download_voice(tmp_path, "en_GB-alan-medium.onnx")
    assert urls == []


def test_download_voice_accepts_uppercase_catalogue_name(tmp_path, monkeypatch):
    urls = []

    def recording(request, timeout=None):
        urls.append(request.full_url)
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    path = voices.download_voice(tmp_path, "EN_US-AMY-MEDIUM")
    assert path == tmp_path / "en_US-amy-medium.onnx"
    assert path.read_bytes() == b"m" * 2048
    assert all("en_US-amy-medium.onnx" in url for url in urls)


def test_existing_uppercase_voice_is_skipped_and_resolved(tmp_path, monkeypatch):
    model = tmp_path / "EN_US-AMY-MEDIUM.ONNX"
    config = tmp_path / "EN_US-AMY-MEDIUM.ONNX.json"
    model.write_bytes(b"m" * 2048)
    config.write_text("{}", encoding="utf-8")

    def unexpected_download(request, timeout=None):
        raise AssertionError(f"unexpected download: {request.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_download)
    path = voices.download_voice(tmp_path, "en_US-amy-medium")
    assert path == model
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([config.name, model.name])


def test_download_voice_rejects_unknown_name(tmp_path):
    with pytest.raises(ValueError, match="unknown voice"):
        voices.download_voice(tmp_path, "xx_YY-nobody-medium")


def test_download_jarvis_voice_uses_huggingface_repo_url(tmp_path, monkeypatch):
    urls = []

    def recording(request, timeout=None):
        urls.append(request.full_url)
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    assert voices.voice_language("en_GB-jarvis-high") == "en"
    assert voices.default_voice_stem("en") == "en_GB-jarvis-high"
    assert voices.known_voices("en")[0] == "en_GB-jarvis-high"
    path = voices.download_voice(tmp_path, "en_GB-jarvis-high")
    assert path == tmp_path / "en_GB-jarvis-high.onnx"
    assert path.read_bytes() == b"m" * 2048
    assert (tmp_path / "en_GB-jarvis-high.onnx.json").read_bytes() == b"{}"
    assert urls == [
        "https://huggingface.co/vishalrao8/piper-jarvis-high/resolve/main/en_GB-jarvis-high.onnx",
        "https://huggingface.co/vishalrao8/piper-jarvis-high/resolve/main/en_GB-jarvis-high.onnx.json",
    ]


def test_cli_downloads_named_voice_only(tmp_path, monkeypatch):
    def recording(request, timeout=None):
        body = b"m" * 2048 if request.full_url.endswith(".onnx") else b"{}"
        return ok_response(body)

    monkeypatch.setattr(urllib.request, "urlopen", recording)
    voices.main(["--voices-dir", str(tmp_path), "ru_RU-dmitri-medium"])
    assert (tmp_path / "ru_RU-dmitri-medium.onnx").is_file()
    assert (tmp_path / "ru_RU-dmitri-medium.onnx.json").is_file()
    # The other default voices were not fetched.
    assert not (tmp_path / "en_GB-jarvis-high.onnx").exists()


def test_cli_failure_exits_with_command_error(tmp_path, monkeypatch, capsys):
    from local_speech_server.voices import cli

    def failing_downloads(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(cli, "download_voices", failing_downloads)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--voices-dir", str(tmp_path)])
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "ERROR downloading voices" in err
    assert "network down" in err


def test_oversized_stream_is_rejected_and_removes_part(tmp_path, opener, monkeypatch):
    monkeypatch.setattr(voices_download, "_MAX_MODEL_BYTES", 100)
    stream = FakeResponse([b"a" * 60, b"b" * 60], headers={})
    fake = opener(FakeOpener([stream]))
    destiny = tmp_path / "model.onnx"
    with pytest.raises(voices_download._InvalidDownloadError, match="maximum allowed size"):
        voices_download._download(URL, destiny, sleep=no_sleep)
    assert not destiny.exists()
    assert not (tmp_path / "model.onnx.part").exists()
    assert len(fake.requests) == 1


def test_oversized_content_length_is_rejected_and_removes_part(tmp_path, opener, monkeypatch):
    monkeypatch.setattr(voices_download, "_MAX_CONFIG_BYTES", 100)
    resp = FakeResponse([b"{}"], headers={"Content-Length": "101"})
    fake = opener(FakeOpener([resp]))
    destiny = tmp_path / "model.onnx.json"
    with pytest.raises(voices_download._InvalidDownloadError, match="maximum allowed size"):
        voices_download._download(URL + ".json", destiny, sleep=no_sleep)
    assert not destiny.exists()
    assert not (tmp_path / "model.onnx.json.part").exists()
    assert len(fake.requests) == 1
