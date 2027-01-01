"""Tests for build/version/pipeline metadata helpers."""

from __future__ import annotations

import json

from local_speech_server.build_info import (
    collect_package_build_info,
    get_local_speech_build_info,
    make_commit_url,
    normalize_repo_url,
    sanitize_http_url,
)


def test_url_and_commit_helpers():
    assert sanitize_http_url("https://github.com/zubtsov/tinyasr") == (
        "https://github.com/zubtsov/tinyasr"
    )
    assert sanitize_http_url("javascript:alert(1)") is None
    assert sanitize_http_url("https://user:pass@example.com") is None
    assert normalize_repo_url("https://github.com/zubtsov/tinyasr.git/") == (
        "https://github.com/zubtsov/tinyasr"
    )
    assert make_commit_url(
        "https://github.com/zubtsov/tinyasr.git",
        "768dc4bdc1b8ddd0f8b30383b3b372f845d862e1",
    ) == ("https://github.com/zubtsov/tinyasr/commit/768dc4bdc1b8ddd0f8b30383b3b372f845d862e1")
    assert make_commit_url("https://github.com/zubtsov/tinyasr", "not-a-sha") is None


def test_collect_build_info_reads_file_and_env_overrides(tmp_path, monkeypatch):
    meta_file = tmp_path / "build-info.json"
    meta_file.write_text(
        json.dumps(
            {
                "name": "local-speech-server",
                "git_commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "git_ref": "main",
                "docker_image": "ghcr.io/zubtsov/local-speech-server",
                "docker_tag": "latest",
                "docker_target": "runtime",
                "built_at": "2027-01-01T17:00:00Z",
                "build_source": "ci",
                "build_run_id": "123456",
                "subcomponents": {
                    "tinyasr": {
                        "name": "tinyasr",
                        "version": "v0.1.0",
                        "git_commit": "768dc4bdc1b8ddd0f8b30383b3b372f845d862e1",
                        "repo_url": "https://github.com/zubtsov/tinyasr.git",
                        "pipeline_url": "https://github.com/zubtsov/tinyasr/actions/workflows/release-windows.yml",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    info = get_local_speech_build_info(build_info_file=meta_file)
    assert info["name"] == "local-speech-server"
    assert info["git_commit"] == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert info["commit_url"] == (
        "https://github.com/zubtsov/local-speech-server/commit/"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )
    assert info["build_run_url"] == (
        "https://github.com/zubtsov/local-speech-server/actions/runs/123456"
    )
    assert info["subcomponents"]["tinyasr"]["commit_url"] == (
        "https://github.com/zubtsov/tinyasr/commit/768dc4bdc1b8ddd0f8b30383b3b372f845d862e1"
    )

    monkeypatch.setenv("LOCAL_SPEECH_GIT_COMMIT", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
    monkeypatch.setenv("LOCAL_SPEECH_BUILD_SOURCE", "local")
    overridden = collect_package_build_info(
        name="local-speech-server",
        env_prefix="LOCAL_SPEECH",
        repo_url="https://github.com/zubtsov/local-speech-server",
        pipeline_url="https://github.com/zubtsov/local-speech-server/actions/workflows/publish.yml",
        build_info_file=meta_file,
    )
    assert overridden["git_commit"] == "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    assert overridden["build_source"] == "local"
