"""Python-vs-Rust HTTP parity for ``/sleep``, ``/wake_up`` and ``/is_sleeping``, which the
``sleep_mode`` knob turns on, in the shapes of ART's vLLM runtime."""

import threading

import pytest

pytest.importorskip("mstar_rust")
pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_rust_frontend import BINARY, _StubAPIServer
from test_rust_generation_admin import _launch, _py_http, _rust_http

from mstar.api_server import generation_routes
from mstar.api_server.auth import APIKeyGuard, APIKeyMiddleware
from mstar.api_server.generation_admin import GenerationAdmin
from mstar.api_server.request_types import GenerationControlResult
from mstar.utils.ipc_format import ConductorMessageType

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")


class _Conductor:
    """Answers sleep, wake and state like the conductor's generation control, from a
    state it keeps; ``refuse`` makes the next sleep or wake fail as a rank would."""

    def __init__(self):
        self.admin = None
        self.sent = []
        self.state = "serving"
        self.refuse = False

    def reset(self):
        self.sent.clear()
        self.state = "serving"
        self.refuse = False

    def send(self, message):
        self.sent.append((message.message_type, getattr(message.body, "mode", None)))
        body, kind = message.body, message.message_type
        status, error = 200, None
        if kind == ConductorMessageType.SLEEP_ENGINE:
            if self.refuse:
                status, error = 500, "not every rank released its GPU memory: worker_0: boom"
            self.state = "asleep"
        elif kind == ConductorMessageType.WAKE_ENGINE:
            if self.refuse:
                status, error = 500, "not every rank mapped its GPU memory back: worker_0: OOM"
            else:
                self.state = "serving"
        elif kind != ConductorMessageType.GET_GENERATION_STATE:
            status, error = 400, "unexpected op"
        result = GenerationControlResult(
            op_id=body.op_id, status=status, state=self.state, paused=self.state != "serving",
            error_message=error,
        )
        threading.Thread(target=self.admin.on_result, args=(result,), daemon=True).start()


class _Server(_StubAPIServer):
    def __init__(self, *, sleep_enabled: bool):
        super().__init__()
        self.conductor = _Conductor()
        self.generation_admin = GenerationAdmin(
            self.conductor.send, key_enabled=False, roots=(), sleep_enabled=sleep_enabled,
        )
        self.conductor.admin = self.generation_admin


def _python_app(monkeypatch, server, *, api_key=None, enable_routes=True) -> FastAPI:
    monkeypatch.setattr(generation_routes, "_admin", lambda: server.generation_admin)
    app = FastAPI()
    app.add_middleware(APIKeyMiddleware, guard=APIKeyGuard(api_key))
    if enable_routes:
        app.include_router(generation_routes.sleep_router)
    return app


CALLS = [
    ("GET", "/is_sleeping", None),
    ("POST", "/sleep?level=2&mode=wait", None),
    ("POST", "/sleep?level=0", None),
    ("POST", "/sleep?level=1&mode=keep", None),
    ("POST", "/sleep?level=1&mode=bogus", None),
    ("POST", "/sleep?level=1&mode=wait", None),
    ("GET", "/is_sleeping", None),
    ("POST", "/sleep", None),
    ("POST", "/wake_up", None),
    ("GET", "/is_sleeping", None),
]


def test_sleep_routes_parity(monkeypatch):
    monkeypatch.setenv("MSTAR_SLEEP_MODE", "1")
    server = _Server(sleep_enabled=True)
    app = _python_app(monkeypatch, server)
    with _launch(server, api_key=None, roots_env=None) as port, TestClient(app) as client:
        server.conductor.reset()
        py_answers = [_py_http(client, *call) for call in CALLS]
        py_sent = list(server.conductor.sent)
        server.conductor.reset()
        rust_answers = [_rust_http(port, *call) for call in CALLS]
        rust_sent = list(server.conductor.sent)

        # a rank that fails: the conductor's status, error and state, on both frontends
        refused = []
        for http, target in ((_py_http, client), (_rust_http, port)):
            server.conductor.reset()
            server.conductor.refuse = True
            refused.append([http(target, "POST", "/sleep?level=1&mode=wait"), http(target, "POST", "/wake_up")])

    assert rust_answers == py_answers
    assert rust_sent == py_sent
    ok = "application/json"
    assert py_answers[0] == (200, ok, {"is_sleeping": False})
    for i in (1, 2):
        assert py_answers[i] == (400, ok, {"error": "only level 1 is served: the weights stay on the GPU"})
    for i in (3, 4):
        assert py_answers[i] == (400, ok, {"error": "mode must be 'wait' or 'abort'"})
    assert py_answers[5] == (200, ok, {"status": "sleeping", "level": 1, "mode": "wait"})
    assert py_answers[6] == (200, ok, {"is_sleeping": True})
    assert py_answers[7] == (200, ok, {"status": "sleeping", "level": 1, "mode": "abort"})
    assert py_answers[8] == (200, ok, {"status": "awake"})
    assert py_answers[9] == (200, ok, {"is_sleeping": False})
    # a refused value never reaches the conductor; an accepted one sends its mode
    assert py_sent == [
        (ConductorMessageType.GET_GENERATION_STATE, None),
        (ConductorMessageType.SLEEP_ENGINE, "wait"),
        (ConductorMessageType.GET_GENERATION_STATE, None),
        (ConductorMessageType.SLEEP_ENGINE, "abort"),
        (ConductorMessageType.WAKE_ENGINE, None),
        (ConductorMessageType.GET_GENERATION_STATE, None),
    ]
    assert refused[0] == refused[1]
    (sleep_status, _, sleep_body), (wake_status, _, wake_body) = refused[0]
    assert sleep_status == 500 and sleep_body["state"] == "asleep" and "worker_0" in sleep_body["error"]
    assert wake_status == 500 and wake_body["state"] == "asleep"


def test_sleep_routes_absent_without_the_knob(monkeypatch):
    monkeypatch.delenv("MSTAR_SLEEP_MODE", raising=False)
    server = _Server(sleep_enabled=False)
    app = _python_app(monkeypatch, server, enable_routes=False)
    with _launch(server, api_key=None, roots_env=None) as port, TestClient(app) as client:
        for method, path, body in (
            ("POST", "/sleep?level=1&mode=wait", None),
            ("POST", "/wake_up", None),
            ("GET", "/is_sleeping", None),
        ):
            assert _py_http(client, method, path, body)[0] == 404
            assert _rust_http(port, method, path, body)[0] == 404
    assert server.conductor.sent == []


def test_sleep_routes_sit_behind_an_api_key(monkeypatch):
    monkeypatch.setenv("MSTAR_SLEEP_MODE", "1")
    server = _Server(sleep_enabled=True)
    app = _python_app(monkeypatch, server, api_key="k")
    with _launch(server, api_key="k", roots_env=None) as port, TestClient(app) as client:
        assert _py_http(client, "POST", "/wake_up")[0] == 401
        assert _rust_http(port, "POST", "/wake_up")[0] == 401
        auth = {"Authorization": "Bearer k"}
        assert _py_http(client, "POST", "/wake_up", None, auth) == _rust_http(port, "POST", "/wake_up", None, auth)


def _art_app(monkeypatch, server, enabled):
    app = _python_app(monkeypatch, server, enable_routes=False)
    if enabled:
        from mstar.integrations.art.routes import router

        app.include_router(router)
    return app


@pytest.mark.parametrize("enabled", [True, False], ids=["art-runtime", "plain-server"])
def test_art_capabilities_parity(monkeypatch, enabled):
    from mstar.integrations.art import ART_RUNTIME_ENV, CAPABILITIES

    if enabled:
        monkeypatch.setenv(ART_RUNTIME_ENV, "1")
    else:
        monkeypatch.delenv(ART_RUNTIME_ENV, raising=False)
    server = _Server(sleep_enabled=False)
    app = _art_app(monkeypatch, server, enabled)
    with _launch(server, api_key=None, roots_env=None) as port, TestClient(app) as client:
        py = _py_http(client, "GET", "/art/capabilities")
        rust = _rust_http(port, "GET", "/art/capabilities")
    if enabled:
        assert py == rust == (200, "application/json", CAPABILITIES)
    else:
        # an unknown route: both 404 (their bodies differ for every unknown route)
        assert py[0] == rust[0] == 404
