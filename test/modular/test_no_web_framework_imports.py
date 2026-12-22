"""Verify that the Rust serving stack, conductor, and Dynamo import no FastAPI/uvicorn/Starlette."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from mstar.api_server.errors import APIError
from mstar.utils.client_errors import exception_status_text

ROOT = Path(__file__).resolve().parents[2]
BLOCKED = ("fastapi", "starlette", "uvicorn", "h11", "multipart", "python_multipart", "websockets")

RUNTIME_MODULES = (
    "mstar.cli.main",
    "mstar.cli.serve_args",
    "mstar.observability.metrics",
    "mstar.api_server.errors",
    "mstar.api_server.entrypoint",
    "mstar.api_server.rust_frontend",
    "mstar.api_server.lora_admin",
    "mstar.api_server.openpi",
    "mstar.api_server.auth",
    "mstar.api_server.openai.adapters",
    "mstar.api_server.openai.realtime_vad",
    "mstar.api_server.openai.token_counting",
    "mstar.api_server.openai.audio_windows",
    "mstar.api_server.openai.transcription_driver",
    "mstar.api_server.openai.voices",
    "mstar.api_server.openai.realtime_events",
    "mstar.api_server.openai._util",
    "mstar.conductor.conductor",
    "mstar.conductor.lora_ops",
    "mstar.integrations.dynamo.bridges",
    "mstar.integrations.dynamo.worker",
)


def test_runtime_stack_imports_no_python_web_framework():
    """Default ``mstar serve``, conductor, and Dynamo must import cleanly even when
    ``fastapi``, ``starlette``, ``uvicorn``, and ``python-multipart`` are absent."""
    script = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
sys.path.insert(0, {str(ROOT / "test" / "modular")!r})
import conftest  # noqa: F401 — CPU-only stubs for GPU packages

BLOCKED = {BLOCKED!r}

class _Blocker:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED:
            raise ModuleNotFoundError(f"blocked import: {{fullname}}", name=top)
        return None

sys.meta_path.insert(0, _Blocker())

for mod in {RUNTIME_MODULES!r}:
    __import__(mod)

leaked = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
assert not leaked, f"unexpected web framework imports: {{leaked}}"
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_api_error_preserves_status_and_detail():
    err = APIError(status_code=409, detail="request_id already in flight")
    assert err.status_code == 409
    assert err.detail == "request_id already in flight"
    assert exception_status_text(err, "/v1/chat/completions") == (409, "request_id already in flight")
    # Default detail matches HTTPStatus phrase (or "" for non-standard codes like 499)
    assert APIError(404).detail == "Not Found"
    assert exception_status_text(APIError(404), "/v1/models") == (404, "Not Found")
    assert APIError(499).detail == ""
