"""Shared HTTP/ASGI validation, WAV response, and PCM streaming helpers.

Used by both ``local-speech-server`` and ``pi-web-voice`` so request bounds,
JSON/multipart helpers, WAV headers, and streaming cache logic live in one place.
"""

from __future__ import annotations

import inspect
import io
import json
import wave
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from local_speech_server.core.audio_store import (
    DEFAULT_AUDIO_CACHE_MAX_ITEM_BYTES,
    AudioLruCache,
    CachedAudio,
)
from local_speech_server.tts.wav import build_wav_bytes

MAX_AUDIO_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB defensive upload cap
MAX_JSON_BODY_BYTES = 1024 * 1024  # 1 MiB defensive JSON cap for TTS/planning endpoints
MAX_AUDIO_JSON_BYTES = (MAX_AUDIO_UPLOAD_BYTES * 4 // 3) + 1024 * 1024


class RequestBodyTooLarge(BaseException):
    """Bypass Starlette's ``except Exception`` middleware so outer ASGI guards return 413."""


def parse_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
    return bool(value)


def safe_upload_filename(raw: Any, default: str) -> str:
    from pathlib import Path

    name = Path(str(raw or "").replace("\\", "/")).name
    if not name or name in (".", "..") or "\x00" in name:
        return default
    return name


def content_length_exceeds(request: Request, limit: int) -> bool:
    raw = request.headers.get("content-length")
    if not raw:
        return False
    try:
        return int(raw) > limit
    except ValueError:
        return False


def is_json_content_type(request: Request) -> bool:
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    return content_type == "application/json" or (
        content_type.startswith("application/") and content_type.endswith("+json")
    )


async def read_body_limited(request: Request, limit: int) -> bytes | None:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


async def read_json_object(
    request: Request,
    *,
    max_bytes: int = MAX_JSON_BODY_BYTES,
    too_large_message: str = "Request body too large",
    check_content_length: bool = True,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    if not is_json_content_type(request):
        return None, JSONResponse(
            {"error": "Content-Type must be application/json"}, status_code=415
        )
    if check_content_length and content_length_exceeds(request, max_bytes):
        return None, JSONResponse({"error": too_large_message}, status_code=413)
    raw = await read_body_limited(request, max_bytes)
    if raw is None:
        return None, JSONResponse({"error": too_large_message}, status_code=413)
    try:
        payload = json.loads(raw)
    except Exception:
        return None, JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(payload, dict):
        return None, JSONResponse({"error": "Expected JSON object"}, status_code=400)
    return payload, None


def wav_metadata(wav_bytes: bytes) -> tuple[int, int, int]:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            return wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
    except Exception:
        return 22050, 1, 2


def wav_response(
    wav_bytes: bytes,
    *,
    duration: float,
    lang: str,
    engine: str,
    cache_status: str = "miss",
    streaming: bool = False,
) -> Response:
    sr, ch, sw = wav_metadata(wav_bytes)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration": f"{duration:.4f}",
            "X-Audio-Sample-Rate": str(sr),
            "X-Audio-Channels": str(ch),
            "X-Audio-Sample-Width": str(sw),
            "X-Detected-Language": lang,
            "X-Tts-Engine": engine,
            "X-Audio-Cache": cache_status,
            "X-Audio-Streaming": "true" if streaming else "false",
            "Cache-Control": "no-store",
        },
    )


def pcm_stream_headers(
    *,
    sample_rate: int,
    channels: int,
    sample_width: int,
    lang: str,
    engine: str,
    cache_status: str = "miss",
) -> dict[str, str]:
    return {
        "X-Audio-Sample-Rate": str(sample_rate),
        "X-Audio-Channels": str(channels),
        "X-Audio-Sample-Width": str(sample_width),
        "X-Detected-Language": lang,
        "X-Tts-Engine": engine,
        "X-Audio-Cache": cache_status,
        "X-Audio-Streaming": "true",
        "Cache-Control": "no-store",
    }


class CleanupStreamingResponse(StreamingResponse):
    """Streaming response guaranteeing cleanup even if body iteration never starts."""

    def __init__(self, *args: Any, cleanup: Callable[[], Any], **kwargs: Any) -> None:
        self._cleanup = cleanup
        super().__init__(*args, **kwargs)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            result = self._cleanup()
            if inspect.isawaitable(result):
                await result


async def stream_and_cache_pcm(
    *,
    pcm_stream: Any,
    first_chunk: tuple[bytes, int, int, int],
    audio_cache: AudioLruCache,
    cache_key: tuple[str, ...],
    lang: str,
    engine: str,
) -> AsyncIterator[bytes]:
    """Yield PCM chunks from ``pcm_stream`` and populate ``audio_cache`` on full completion."""
    first_pcm, sample_rate, channels, sample_width = first_chunk
    max_cache_bytes = (
        audio_cache.max_item_bytes
        if audio_cache.max_item_bytes > 0
        else DEFAULT_AUDIO_CACHE_MAX_ITEM_BYTES
    )
    cacheable = len(first_pcm) <= max_cache_bytes
    collected = bytearray(first_pcm) if cacheable else None
    completed = False
    try:
        yield first_pcm
        while True:
            chunk = await anyio.to_thread.run_sync(pcm_stream.next_chunk, abandon_on_cancel=True)
            if chunk is None:
                completed = True
                break
            pcm_bytes = chunk[0]
            if pcm_bytes:
                if cacheable and collected is not None:
                    if len(collected) + len(pcm_bytes) > max_cache_bytes:
                        cacheable = False
                        collected = None
                    else:
                        collected.extend(pcm_bytes)
                yield pcm_bytes
    finally:
        if not completed:
            pcm_stream.cancel()
    if completed and cacheable and collected:
        frame_rate_bytes = max(1, sample_rate * channels * sample_width)
        audio_cache.put(
            cache_key,
            CachedAudio(
                wav_bytes=build_wav_bytes(
                    bytes(collected),
                    sample_rate,
                    channels=channels,
                    sample_width=sample_width,
                ),
                duration=len(collected) / frame_rate_bytes,
                language=lang,
                engine=engine,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
            ),
        )


async def enforce_request_body_limit(
    app: Any,
    scope: dict[str, Any],
    receive: Any,
    send: Any,
    *,
    limit: int,
    error_message: str = "Request body too large",
) -> None:
    """Enforce ``limit`` on both Content-Length and streamed HTTP request bodies."""
    headers = {k.lower(): v.decode("latin-1") for k, v in scope.get("headers") or ()}
    raw_length = headers.get(b"content-length")
    if raw_length:
        try:
            if int(raw_length) > limit:
                resp = JSONResponse({"error": error_message}, status_code=413)
                await resp(scope, receive, send)
                return
        except ValueError:
            pass

    received = 0
    response_started = False

    async def limited_receive() -> dict[str, Any]:
        nonlocal received
        message = await receive()
        if message.get("type") == "http.request":
            received += len(message.get("body", b""))
            if received > limit:
                raise RequestBodyTooLarge()
        return message

    async def tracking_send(message: dict[str, Any]) -> None:
        nonlocal response_started
        if message.get("type") == "http.response.start":
            response_started = True
        await send(message)

    try:
        await app(scope, limited_receive, tracking_send)
    except RequestBodyTooLarge:
        if response_started:
            raise
        resp = JSONResponse({"error": error_message}, status_code=413)
        await resp(scope, receive, send)


__all__ = [
    "MAX_AUDIO_JSON_BYTES",
    "MAX_AUDIO_UPLOAD_BYTES",
    "MAX_JSON_BODY_BYTES",
    "CleanupStreamingResponse",
    "RequestBodyTooLarge",
    "content_length_exceeds",
    "enforce_request_body_limit",
    "is_json_content_type",
    "parse_bool",
    "pcm_stream_headers",
    "read_body_limited",
    "read_json_object",
    "safe_upload_filename",
    "stream_and_cache_pcm",
    "wav_metadata",
    "wav_response",
]
