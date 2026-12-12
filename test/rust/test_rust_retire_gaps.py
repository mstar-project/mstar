"""Edge-case HTTP and WebSocket tests for ``mstar-server`` covering gaps
from the retired Python frontend test suite.

Skipped unless ``mstar_rust`` is installed and the ``mstar-server`` binary is
built (``cargo build --release`` in ``rust/server/``).
"""

from __future__ import annotations

import base64
import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _model_stack, _StubAPIServer  # noqa: E402

from mstar.api_server import openpi  # noqa: E402
from mstar.api_server.entrypoint import REQUEST_ID_ERROR  # noqa: E402
from mstar.api_server.rust_frontend import openpi_facts  # noqa: E402

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")


def _header_map(msg) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in msg.items():
        kl = k.lower()
        out[kl] = f"{out[kl]}, {v}" if kl in out else v
    return out


def _http_call(
    port: int, method: str, path: str, *, data: bytes | None = None, headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method, data=data, headers=headers or {},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, _header_map(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, _header_map(e.headers), e.read()


def _multipart_form(boundary: str, fields: dict[str, str], files: list[tuple[str, str, bytes]]) -> tuple[bytes, str]:
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    for name, filename, payload in files:
        header = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        ).encode()
        parts.append(header + payload + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def test_openpi_api_key_auth_is_scoped_to_root_and_healthz_only_when_configured():
    """``Authorization: Api-Key <key>`` is accepted only on the openpi ``/``
    WebSocket and ``/healthz`` is unauthenticated only when ``MSTAR_OPENPI`` is
    configured; every other HTTP/WS route still requires ``Bearer``."""
    msgpack = pytest.importorskip("msgpack")
    pytest.importorskip("websockets")
    import websockets.exceptions
    import websockets.sync.client

    policy = openpi.OpenpiPolicy(
        image_keys=("observation/exterior_image_1_left",),
        state_keys=("observation/joint_position",),
        state_kwarg="robot_state",
        action_horizon=15,
        action_dim=32,
        action_dims=8,
        metadata={"robot": "droid"},
    )
    api_key_hdr = {"Authorization": "Api-Key k3y"}
    bearer_hdr = {"Authorization": "Bearer k3y"}

    def ws_rejected(port: int, path: str, headers: dict[str, str] | None = None) -> int:
        with pytest.raises(websockets.exceptions.InvalidStatus) as err:
            with websockets.sync.client.connect(
                f"ws://127.0.0.1:{port}{path}", additional_headers=headers, open_timeout=10,
            ):
                pass
        return err.value.response.status_code

    env_with_openpi = {"MSTAR_API_KEY": "k3y", "MSTAR_OPENPI": json.dumps(openpi_facts(policy))}
    with _model_stack("qwen3_omni", _StubAPIServer(), env=env_with_openpi) as (port, _up):
        status, _, body = _http_call(port, "GET", "/healthz")
        assert (status, body) == (200, b"OK\n")

        assert ws_rejected(port, "/") == 403
        assert ws_rejected(port, "/", {"Authorization": "Api-Key wrong"}) == 403
        for headers in (api_key_hdr, bearer_hdr):
            with websockets.sync.client.connect(
                f"ws://127.0.0.1:{port}/", additional_headers=headers, open_timeout=10,
            ) as ws:
                assert msgpack.unpackb(ws.recv(timeout=10)) == {"robot": "droid"}

        # Api-Key stays scoped to `/` even when openpi is enabled.
        assert _http_call(port, "GET", "/v1/models", headers=api_key_hdr)[0] == 401
        assert _http_call(port, "POST", "/generate", data=b"text=hi", headers={
            "Content-Type": "application/x-www-form-urlencoded", **api_key_hdr,
        })[0] == 401
        assert ws_rejected(port, "/generate/ws", api_key_hdr) == 403

    with _model_stack("qwen3_omni", _StubAPIServer(), env={"MSTAR_API_KEY": "k3y"}) as (port, _up):
        assert _http_call(port, "GET", "/healthz")[0] == 401
        assert _http_call(port, "GET", "/healthz", headers=bearer_hdr)[0] == 404
        assert ws_rejected(port, "/", api_key_hdr) == 403


def test_oversized_body_without_api_key_returns_401_before_413_with_cors_headers():
    """Auth runs before the body limit so an unauthenticated oversized request
    gets 401 rather than 413, and CORS stamps both 401 and 413 responses."""
    env = {"MSTAR_API_KEY": "k3y", "MSTAR_MAX_BODY_MB": "1"}
    big = b"x" * (2 * 2**20)
    with _model_stack("qwen3_omni", _StubAPIServer(), env=env) as (port, _up):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(len(big)))
            conn.putheader("Origin", "https://example.com")
            conn.putheader("Expect", "100-continue")
            conn.endheaders()
            resp = conn.getresponse()
            body_401 = json.loads(resp.read())
            assert resp.status == 401
            assert resp.getheader("access-control-allow-origin") == "*"
            assert resp.getheader("www-authenticate") == "Bearer"
            assert body_401["error"]["type"] == "invalid_request_error"
            assert body_401["error"]["code"] == 401
            assert "API key" in body_401["error"]["message"]
        finally:
            conn.close()

        status, headers, raw_413 = _http_call(
            port, "POST", "/v1/chat/completions", data=big,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer k3y",
                "Origin": "https://example.com",
            },
        )
        assert status == 413
        assert headers.get("access-control-allow-origin") == "*"
        body_413 = json.loads(raw_413)
        assert body_413["error"]["type"] == "invalid_request_error"
        assert body_413["error"]["code"] == 413
        assert "MSTAR_MAX_BODY_MB" in body_413["error"]["message"]


def test_health_exempt_under_root_path_while_similar_paths_require_auth():
    """Under ``MSTAR_ROOT_PATH``, ``/proj/job/health`` strips to ``/health``
    (unauthenticated), while prefix lookalikes and trailing-slash variants are
    rejected with 401."""
    env = {"MSTAR_API_KEY": "k3y", "MSTAR_ROOT_PATH": "/proj/job"}
    with _model_stack("qwen3_omni", _StubAPIServer(), env=env) as (port, _up):
        assert _http_call(port, "GET", "/proj/job/health")[0] == 200
        assert _http_call(port, "GET", "/health")[0] == 200
        assert _http_call(port, "GET", "/proj/jobhealth")[0] == 401
        assert _http_call(port, "GET", "/proj/job/health/")[0] == 401
        assert _http_call(port, "GET", "/proj/job/v1/models")[0] == 401
        assert _http_call(
            port, "GET", "/proj/job/v1/models", headers={"Authorization": "Bearer k3y"},
        )[0] == 200


def test_generate_bad_request_id_returns_400_without_leaving_uploads():
    stub = _StubAPIServer()
    with _model_stack("qwen3_omni", stub) as (port, upload_dir):
        for bad_id in ("a b", "a" * 129):
            body, ctype = _multipart_form(
                "----ridboundary",
                {"request_id": bad_id, "streaming": "true"},
                [("files", "obs.png", b"PNG")],
            )
            status, _, raw = _http_call(
                port, "POST", "/generate", data=body, headers={"Content-Type": ctype},
            )
            assert (status, json.loads(raw)) == (400, {"detail": REQUEST_ID_ERROR})
            assert stub.submitted == []
            assert list(Path(upload_dir).iterdir()) == []


def test_generate_omitted_streaming_defaults_to_true():
    stub = _StubAPIServer()
    with _model_stack("qwen3_omni", stub) as (port, _up):
        urlencoded = urllib.parse.urlencode({"text": "hi"}).encode()
        mp_body, mp_ctype = _multipart_form("----streamdefault", {"text": "hi"}, [])
        for data, ctype in (
            (urlencoded, "application/x-www-form-urlencoded"),
            (mp_body, mp_ctype),
        ):
            status, headers, raw = _http_call(
                port, "POST", "/generate", data=data, headers={"Content-Type": ctype},
            )
            assert status == 200
            assert headers["content-type"].startswith("application/x-ndjson")
            lines = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
            assert b"".join(base64.b64decode(line["data"]) for line in lines) == b"Hello world"
            assert stub.submitted[-1]["streaming"] is True


def test_generate_accept_json_wildcard_falls_back_to_ndjson():
    stub = _StubAPIServer()
    with _model_stack("qwen3_omni", stub) as (port, _up):
        status, headers, raw = _http_call(
            port, "POST", "/generate",
            data=urllib.parse.urlencode({"text": "hi", "streaming": "true"}).encode(),
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json, */*",
            },
        )
        assert status == 200
        assert headers["content-type"].startswith("application/x-ndjson")
        assert "accept" in headers.get("vary", "").lower()
        lines = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        assert b"".join(base64.b64decode(line["data"]) for line in lines) == b"Hello world"
