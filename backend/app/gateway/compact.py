"""Adapt a unary GPT compaction to the native Responses trigger served by ZeroClover."""

import gzip
import io
import json
import zlib

import httpx
import zstandard
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.gateway.responses_stream import parse_chat_sse_frames

# Match Magpie's gateway request limit, including after decompression.
BODY_LIMIT = 512 << 20
TRIGGER_MODELS = {
    prefix + model
    for prefix in ("", "zeroclover/", "auto/")
    for model in ("gpt-6.2-astra", "gpt-6.2-sol")
}


def _decode(raw: bytes, encoding: str) -> bytes:
    if encoding in ("", "identity"):
        return raw
    source = io.BytesIO(raw)
    if encoding == "gzip":
        reader = gzip.GzipFile(fileobj=source)
    elif encoding == "zstd":
        reader = zstandard.ZstdDecompressor(max_window_size=BODY_LIMIT // 1024).stream_reader(
            source
        )
    else:
        raise HTTPException(415, "Unsupported request encoding")
    decoded = bytearray()
    try:
        with reader:
            while chunk := reader.read(64 * 1024):
                if len(decoded) + len(chunk) > BODY_LIMIT:
                    raise HTTPException(413, "Request exceeds Magpie's body limit")
                decoded.extend(chunk)
    except (OSError, EOFError, zlib.error, zstandard.ZstdError) as exc:
        raise HTTPException(400, "Invalid compressed request") from exc
    return bytes(decoded)


async def prepare_compact(request: Request) -> tuple[bytes, list | None]:
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > BODY_LIMIT:
            raise HTTPException(413, "Request exceeds Magpie's body limit")
        raw.extend(chunk)
    return await run_in_threadpool(
        _prepare, bytes(raw), request.headers.get("content-encoding", "")
    )


def _prepare(raw: bytes, encoding: str) -> tuple[bytes, list | None]:
    raw = _decode(raw, encoding.strip().lower())
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(400, "Invalid JSON") from exc
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        raise HTTPException(400, "A model is required")
    if body["model"] not in TRIGGER_MODELS:
        return raw, None
    items = body.get("input", [] if body.get("previous_response_id") else None)
    if isinstance(items, str):
        items = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": items}]}
        ]
    if not isinstance(items, list) or not all(isinstance(it, dict) for it in items):
        raise HTTPException(400, "Expected a conversation in input")
    kept = [
        it for it in items if it.get("role") == "user" and it.get("type", "message") == "message"
    ]
    body.update(input=[*items, {"type": "compaction_trigger"}], stream=True)
    return json.dumps(body).encode(), kept


async def compact_reply(upstream: httpx.Response, kept: list, headers: dict) -> JSONResponse:
    buffer = b""
    async for chunk in upstream.aiter_bytes():
        frames, buffer = parse_chat_sse_frames(buffer + chunk)
        for frame in frames:
            if frame.get("type") in ("error", "response.failed", "response.incomplete"):
                error = frame.get("error") or (frame.get("response") or {}).get("error")
                return JSONResponse(
                    {"error": error or {"message": "Upstream compaction failed"}}, 502, headers
                )
            if frame.get("type") != "response.completed":
                continue
            response = frame.get("response", {})
            sealed = [
                item
                for item in response.get("output", [])
                if isinstance(item, dict)
                and item.get("type") in ("compaction", "compaction_summary")
                and item.get("encrypted_content")
            ]
            if sealed:
                result = {k: response[k] for k in ("id", "created_at", "usage") if k in response}
                result.update(object="response.compaction", output=kept + sealed)
                return JSONResponse(result, headers=headers)
    return JSONResponse(
        {"error": {"message": "Upstream did not complete compaction"}}, 502, headers
    )
