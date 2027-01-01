"""Boundary tests for shared HTTP/ASGI helpers and strict Host validation."""

from __future__ import annotations

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from local_speech_server.http_utils import (
    enforce_request_body_limit,
    parse_bool,
    safe_upload_filename,
)
from local_speech_server.paths import host_header_allowed


def test_parse_bool_and_safe_upload_filename() -> None:
    assert parse_bool(True) is True
    assert parse_bool("yes") is True
    assert parse_bool("off") is False
    assert parse_bool(None, default=True) is True
    assert parse_bool(0) is False
    assert safe_upload_filename("dir\\..\\clip.wav", "fallback.wav") == "clip.wav"
    assert safe_upload_filename("..", "fallback.wav") == "fallback.wav"
    assert safe_upload_filename("bad\x00name.wav", "fallback.wav") == "fallback.wav"


def test_host_header_allowed_single_label_option() -> None:
    assert host_header_allowed("my-speech-service:7900") is True
    assert host_header_allowed("my-speech-service:7900", allow_single_label=False) is False
    assert (
        host_header_allowed(
            "my-speech-service:7900",
            allowed_hosts=("my-speech-service",),
            allow_single_label=False,
        )
        is True
    )
    assert host_header_allowed("localhost:7900", allow_single_label=False) is True
    assert host_header_allowed("127.0.0.1:7900", allow_single_label=False) is True


def test_enforce_request_body_limit_rejects_oversized_payload() -> None:
    async def echo(request: Request):
        body = await request.body()
        return JSONResponse({"size": len(body)})

    inner = Starlette(routes=[Route("/upload", echo, methods=["POST"])])

    async def app(scope, receive, send):
        await enforce_request_body_limit(
            inner, scope, receive, send, limit=8, error_message="Too big"
        )

    client = TestClient(app)
    ok = client.post("/upload", content=b"12345678")
    assert ok.status_code == 200
    assert ok.json() == {"size": 8}

    too_big = client.post("/upload", content=b"123456789")
    assert too_big.status_code == 413
    assert too_big.json() == {"error": "Too big"}
