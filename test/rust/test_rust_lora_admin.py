"""LoRA's runtime updates on ``mstar-server``: ``/v1/load_lora_adapter`` and
``/v1/unload_lora_adapter`` update what is served, and ``mstar-server``'s own
selection follows the API server's served set, which the bridge pushes after
every change (a conductor's answer that came after its request timed out
included).

Calls go through the real ``LoraAdmin`` over a scripted conductor that answers
from another thread, as the message thread does; the adapter file check is
scripted too (``bad`` in a path refuses it)."""
import json
import threading
import time
import types
import urllib.error
import urllib.request

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _model_stack, _StubAPIServer

from mstar.api_server import lora_admin
from mstar.api_server.lora_admin import LoraAdmin
from mstar.api_server.request_types import LoraAdapterResult
from mstar.api_server.rust_frontend import SERVED_MODELS_ENV, served_models_json
from mstar.api_server.served_models import ServedModels

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

MODEL = "qwen3_5_0.8b"
_LAUNCH_MODELS = [(MODEL, None), ("sql", MODEL)]
_NOT_AN_OBJECT = "Input should be a valid dictionary or object to extract fields from"


class _Conductor:
    """Answers each load or unload after ``delay`` s, from its own thread; a
    name in ``refuse`` is refused (as a worker that could not read it)."""

    def __init__(self):
        self.delay, self.refuse, self.admin = 0.0, set(), None

    def send(self, message):
        body = message.body

        def answer():
            time.sleep(self.delay)
            error = f"cannot read adapter {body.lora_name!r}" if body.lora_name in self.refuse else None
            self.admin.on_result(LoraAdapterResult(op_id=body.op_id, error_message=error,
                                                   status=400 if error else 200))
        threading.Thread(target=answer, daemon=True).start()


class _Server(_StubAPIServer):
    """The API server reached over the bridge: its served set and admin."""

    def __init__(self, runtime_updates=True, timeout_s=10.0):
        super().__init__()
        self.model_name, self.model, self.upload_dir = MODEL, None, "/tmp"
        self.served_models = ServedModels(base=[MODEL, "Qwen/Qwen3.5-0.8B"], digests={"sql": b"\x01" * 32}, lora=True)
        self.conductor = _Conductor()
        spec = types.SimpleNamespace(runtime_updates=True) if runtime_updates else None
        self.lora_admin = LoraAdmin(spec, self.served_models, self.conductor.send, timeout_s=timeout_s)
        self.conductor.admin = self.lora_admin

    def reset(self):
        """Back to the launch set, the served list mstar-server started with."""
        for name in self.served_models.adapters:
            self.served_models.remove(name)
        self.served_models.add("sql", b"\x01" * 32)
        self.conductor.delay, self.conductor.refuse = 0.0, set()


@pytest.fixture(autouse=True)
def _scripted_files(monkeypatch):
    def check(spec, name, path):
        if "bad" in path:
            raise ValueError(f"{path}: not a LoRA adapter")
        return name.encode().ljust(32, b"\0")
    monkeypatch.setattr(lora_admin, "check_adapter_file", check)
    monkeypatch.setattr(lora_admin, "resolve_adapter_path", lambda path: path)


def _launch(server):
    return _model_stack(MODEL, server, env={SERVED_MODELS_ENV: served_models_json(server.served_models)})


def _answer(status, ctype, text):
    """A JSON body parsed: key order is not part of the answer (serde_json sorts keys here)."""
    return status, ctype, json.loads(text) if ctype == "application/json" else text


def _http(port, method, path, body=None, content_type="application/json"):
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": content_type} if content_type else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return _answer(r.status, r.headers.get("content-type"), r.read().decode())
    except urllib.error.HTTPError as e:
        return _answer(e.code, e.headers.get("content-type"), e.read().decode())


def _models(answer):
    status, _, body = answer
    return status, [(m["id"], m.get("parent")) for m in body["data"]]


def _reset(server, port):
    """Reset the server to the launch set and wait for mstar-server to observe the push."""
    server.reset()
    deadline = time.monotonic() + 5
    while _models(_http(port, "GET", "/v1/models")) != (200, _LAUNCH_MODELS):
        assert time.monotonic() < deadline, "mstar-server never received the reset served set"
        time.sleep(0.02)


def _ok(text):
    return 200, "text/plain; charset=utf-8", text


def _error(status, message):
    return status, "application/json", {"error": {"message": message, "type": "invalid_request_error", "code": status}}


@pytest.fixture(scope="module")
def stack():
    server = _Server()
    with _launch(server) as (port, _):
        yield server, port


LOAD, UNLOAD = "/v1/load_lora_adapter", "/v1/unload_lora_adapter"


def test_loads_and_unloads_answer_alike_and_change_what_is_served(stack):
    server, port = stack
    _reset(server, port)
    with_chat = [(MODEL, None), ("sql", MODEL), ("chat", MODEL)]
    steps = [
        (
            ("POST", LOAD, {"lora_name": "chat", "lora_path": "/ckpt/chat"}),
            _ok("Success: LoRA adapter 'chat' added successfully."),
            with_chat,
        ),
        (
            ("POST", LOAD, {"lora_name": "chat", "lora_path": "/ckpt/chat"}),  # already loaded
            _error(400, "The lora adapter 'chat' has already been loaded."),
            with_chat,
        ),
        (
            ("POST", LOAD, {"lora_name": MODEL, "lora_path": "/ckpt/x"}),  # the base model's name
            _error(400, f"'{MODEL}' is the base model's name"),
            with_chat,
        ),
        (
            ("POST", LOAD, {"lora_name": "x", "lora_path": "/srv/bad/x.safetensors"}),  # a refused file
            _error(400, "LoRA adapter 'x': x.safetensors: not a LoRA adapter"),
            with_chat,
        ),
        (
            ("POST", LOAD, {"lora_name": "", "lora_path": "/ckpt/x"}),
            _error(400, "Both 'lora_name' and 'lora_path' must be non-empty."),
            with_chat,
        ),
        (
            ("POST", UNLOAD, {"lora_name": "nope"}),  # not served: 404
            _error(404, "The lora adapter 'nope' cannot be found."),
            with_chat,
        ),
        (
            ("POST", UNLOAD, {"lora_name": "sql"}),
            _ok("Success: LoRA adapter 'sql' removed successfully."),
            [(MODEL, None), ("chat", MODEL)],
        ),
        (
            ("POST", UNLOAD, {"lora_name": "chat", "extra": 1}),
            _ok("Success: LoRA adapter 'chat' removed successfully."),
            [(MODEL, None)],
        ),
    ]
    for call, want_reply, want_models in steps:
        assert _http(port, *call) == want_reply
        assert _models(_http(port, "GET", "/v1/models")) == (200, want_models)


@pytest.mark.parametrize("path,body,content_type,want_message", [
    (
        LOAD,
        {"lora_name": "a"},
        "application/json",
        "[{'type': 'missing', 'loc': ('body', 'lora_path'), 'msg': 'Field required', 'input': {'lora_name': 'a'}}]",
    ),
    (
        LOAD,
        {"lora_name": 5, "lora_path": None},
        "application/json",
        (
            "[{'type': 'string_type', 'loc': ('body', 'lora_name'), 'msg': 'Input should be a valid string', "
            "'input': 5}, {'type': 'string_type', 'loc': ('body', 'lora_path'), "
            "'msg': 'Input should be a valid string', 'input': None}]"
        ),
    ),
    (
        LOAD,
        [1],
        "application/json",
        f"[{{'type': 'model_attributes_type', 'loc': ('body',), 'msg': '{_NOT_AN_OBJECT}', 'input': [1]}}]",
    ),
    (
        LOAD,
        "nope",
        "application/json",
        f"[{{'type': 'model_attributes_type', 'loc': ('body',), 'msg': '{_NOT_AN_OBJECT}', 'input': 'nope'}}]",
    ),
    (
        LOAD,
        b"",
        "application/json",
        "[{'type': 'missing', 'loc': ('body',), 'msg': 'Field required', 'input': None}]",
    ),
    (
        LOAD,
        {"lora_name": "a", "lora_path": "/p"},
        None,  # no JSON content type: read as bytes
        (
            f"[{{'type': 'model_attributes_type', 'loc': ('body',), 'msg': '{_NOT_AN_OBJECT}', "
            """'input': b'{"lora_name": "a", "lora_path": "/p"}'}]"""
        ),
    ),
    (
        LOAD,
        b"{'it': 's'}",
        "text/plain",
        (
            f"[{{'type': 'model_attributes_type', 'loc': ('body',), 'msg': '{_NOT_AN_OBJECT}', "
            """'input': b"{'it': 's'}"}]"""
        ),
    ),
    (
        UNLOAD,
        {},
        "application/json",
        "[{'type': 'missing', 'loc': ('body', 'lora_name'), 'msg': 'Field required', 'input': {}}]",
    ),
    (
        UNLOAD,
        {"lora_name": ["a"]},
        "application/vnd.api+json",
        (
            "[{'type': 'string_type', 'loc': ('body', 'lora_name'), "
            "'msg': 'Input should be a valid string', 'input': ['a']}]"
        ),
    ),
], ids=["missing", "types", "not-an-object", "a-string", "empty", "no-type", "text", "unload-missing", "plus-json"])
def test_a_malformed_body_is_refused_alike(stack, path, body, content_type, want_message):
    server, port = stack
    _reset(server, port)
    assert _http(port, "POST", path, body, content_type) == _error(400, want_message)
    assert _models(_http(port, "GET", "/v1/models")) == (200, _LAUNCH_MODELS)


@pytest.mark.parametrize("body", [b"not json", b'{"lora_name": "a",}', b"[1, 2"])
def test_a_body_that_is_not_json_is_refused_alike_but_for_the_decoders_words(stack, body):
    """Malformed JSON is a 400 in the OpenAI envelope with the pydantic-style
    ``json_invalid`` error list, leaving the served set unchanged."""
    server, port = stack
    _reset(server, port)
    status, ctype, answer = _http(port, "POST", LOAD, body)
    assert (status, ctype) == (400, "application/json")
    err = answer["error"]
    assert (err["type"], err["code"]) == ("invalid_request_error", 400)
    assert err["message"].startswith("[{'type': 'json_invalid', 'loc': ('body', ")
    assert "'msg': 'JSON decode error', 'input': {}, 'ctx': {'error': " in err["message"]
    assert _models(_http(port, "GET", "/v1/models")) == (200, _LAUNCH_MODELS)


def test_a_load_selects_its_adapter_on_mstar_server_with_no_round_trip(stack):
    server, port = stack
    _reset(server, port)
    chat = {"model": "fresh", "messages": [{"role": "user", "content": "hi"}]}
    assert _http(port, "POST", "/v1/chat/completions", chat)[0] == 400   # not served yet
    assert _http(port, "POST", LOAD, {"lora_name": "fresh", "lora_path": "/ckpt/fresh"})[0] == 200
    server.submitted.clear()
    assert _http(port, "POST", "/v1/chat/completions", chat)[0] == 200
    assert server.submitted[-1]["mk"]["lora_adapter"] == "fresh"


def test_a_late_answer_reaches_mstar_server():
    """A load whose workers answer after its request timed out is a 504, and
    then served: the conductor's answer is applied when it comes."""
    server = _Server(timeout_s=0.3)
    with _launch(server) as (port, _):
        server.conductor.delay = 1.0
        status, _, body = _http(port, "POST", LOAD, {"lora_name": "late", "lora_path": "/ckpt/late"})
        assert status == 504 and "may still be loaded later" in body["error"]["message"]
        deadline = time.monotonic() + 10
        while "late" not in [m for m, _ in _models(_http(port, "GET", "/v1/models"))[1]]:
            assert time.monotonic() < deadline, "mstar-server never heard of the late load"
            time.sleep(0.05)
        # and an unload the conductor refuses after its request timed out comes back
        server.conductor.refuse = {"late"}
        assert _http(port, "POST", UNLOAD, {"lora_name": "late"})[0] == 504
        assert "late" not in [m for m, _ in _models(_http(port, "GET", "/v1/models"))[1]]
        deadline = time.monotonic() + 10
        while "late" not in [m for m, _ in _models(_http(port, "GET", "/v1/models"))[1]]:
            assert time.monotonic() < deadline, "mstar-server never heard the unload was refused"
            time.sleep(0.05)


def test_without_runtime_updates_the_routes_are_404_alike():
    server = _Server(runtime_updates=False)
    with _launch(server) as (port, _):
        for path, body in (
            (LOAD, {"lora_name": "a", "lora_path": "/p"}),
            (UNLOAD, {"lora_name": "sql"}),
        ):
            assert _http(port, "POST", path, body) == _error(404, "Not Found")
            assert _models(_http(port, "GET", "/v1/models")) == (200, _LAUNCH_MODELS)
