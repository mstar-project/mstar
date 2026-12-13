"""OpenAI Realtime event builders and strict base64 decoding, without FastAPI."""

from __future__ import annotations

import base64
import uuid


def decode_base64(payload: str) -> bytes:
    """An append's base64 payload, strictly: whitespace is allowed
    (base64.encodebytes wraps lines), anything else outside the alphabet
    raises, as does a payload that is not a string."""
    # translate stays linear in the payload where split() would build a list of its pieces
    return base64.b64decode(payload.encode("ascii").translate(None, b" \t\n\r\v\f"), validate=True)


def server_event(kind: str, **fields) -> dict:
    """A server event: ``kind`` with a fresh ``event_id``."""
    return {"event_id": f"event_{uuid.uuid4().hex[:12]}", "type": kind, **fields}


def error_event(message: str, kind: str = "invalid_request_error", code: str | None = None) -> dict:
    error = {"type": kind, "message": message}
    if code is not None:
        error["code"] = code
    return server_event("error", error=error)


def response_object(
    response_id: str,
    status: str,
    modalities: list[str],
    output: list | None = None,
    status_details: dict | None = None,
) -> dict:
    """A GA ``realtime.response``, as ``response.created`` / ``.done`` carry it."""
    response = {
        "id": response_id,
        "object": "realtime.response",
        "status": status,
        "output_modalities": modalities,
        "max_output_tokens": "inf",
        "output": output or [],
    }
    if status_details is not None:
        response["status_details"] = status_details
    return response


def content_event(kind: str, response_id: str, item_id: str, **fields) -> dict:
    """A GA event about a response's one content part (``response.output_audio.delta`` and the like)."""
    return server_event(kind, response_id=response_id, item_id=item_id, output_index=0, content_index=0, **fields)
