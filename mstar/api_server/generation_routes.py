"""Optional generation-control routes, backed by #845's conductor protocol.

``router`` pauses, continues and reloads weights (behind an API key and trusted
checkpoint roots); ``sleep_router`` serves ``/sleep``, ``/wake_up`` and ``/is_sleeping``
in the shapes of ART's vLLM runtime, with the ``sleep_mode`` knob on.
"""

from __future__ import annotations

import json
import sys

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from mstar.conductor.generation_control import SLEEP_STATES

router = APIRouter()
sleep_router = APIRouter()
# the generation states of a sleeping deployment
SLEEP_STATE_NAMES = frozenset(state.value for state in SLEEP_STATES)
SLEEP_LEVEL_ERROR = "only level 1 is served: the weights stay on the GPU"
SLEEP_MODE_ERROR = "mode must be 'wait' or 'abort'"
_BODY_LIMIT = 4096


def _admin():
    for name in ("mstar.api_server.entrypoint", "__main__"):
        module = sys.modules.get(name)
        api = getattr(module, "api_server", None) if module is not None else None
        if api is not None:
            return api.generation_admin
    raise HTTPException(status_code=503, detail="Server not ready")


async def _body(request: Request) -> dict:
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > _BODY_LIMIT:
            raise HTTPException(status_code=413, detail="generation control body too large")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        return {}
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="body must be a JSON object") from exc
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    return value


async def _call(op: str, body: dict | None = None) -> JSONResponse:
    try:
        result = await _admin().call(op, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(status_code=result["status"], content=result)


@router.post("/pause_generation")
async def pause_generation(request: Request):
    return await _call("pause_generation", await _body(request))


@router.post("/update_weights_from_disk")
async def update_weights_from_disk(request: Request):
    return await _call("update_weights_from_disk", await _body(request))


@router.post("/continue_generation")
async def continue_generation(request: Request):
    return await _call("continue_generation", await _body(request))


@router.get("/is_paused")
async def is_paused():
    return await _call("is_paused")


def _refused(result: dict) -> JSONResponse:
    return JSONResponse(
        status_code=result["status"],
        content={"error": result.get("error_message"), "state": result.get("state")},
    )


@sleep_router.post("/sleep")
async def sleep(level: str = "1", mode: str = "abort"):
    """Pause (``mode`` ``wait`` lets running requests finish, ``abort`` fails them), then
    give back the GPU memory of the KV cache, recurrent state and attention workspaces.
    The weights stay on the GPU, so only ``level`` 1 is served; ``mode`` ``keep`` (resume
    running requests after wake) is not. Checked here rather than by FastAPI so both
    frontends answer a bad value with the same 400."""
    if level != "1":
        return JSONResponse(status_code=400, content={"error": SLEEP_LEVEL_ERROR})
    if mode not in ("abort", "wait"):
        return JSONResponse(status_code=400, content={"error": SLEEP_MODE_ERROR})
    result = await _admin().call("sleep", {"mode": mode})
    if result["status"] != 200:
        return _refused(result)
    return JSONResponse(content={"status": "sleeping", "level": 1, "mode": mode})


@sleep_router.post("/wake_up")
async def wake_up():
    result = await _admin().call("wake_up")
    if result["status"] != 200:
        return _refused(result)
    return JSONResponse(content={"status": "awake"})


@sleep_router.get("/is_sleeping")
async def is_sleeping():
    result = await _admin().call("is_sleeping")
    if result["status"] != 200:
        return _refused(result)
    return JSONResponse(content={"is_sleeping": result["state"] in SLEEP_STATE_NAMES})
