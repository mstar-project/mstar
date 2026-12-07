"""Wire-contract test for the Rust frontend: the real
``mstar-server`` binary + the real ``RustFrontendBridge``, with ``APIServer``
stubbed — proves the HTTP surface, the msgpack bridge protocol, and the
error path end to end without GPUs. Skipped unless the ``mstar_rust``
extension is installed and the server binary is built
(``cargo build --release`` in ``rust/server/``)."""
import base64
import contextlib
import dataclasses
import json
import socket
import sysconfig
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")

from mstar.api_server.rust_frontend import (
    OPENAI_ADAPTER_ENV,
    RustFrontendBridge,
    find_server_binary,
    launch_rust_server,
    openai_adapter_class,
)

try:
    BINARY = find_server_binary()
except FileNotFoundError:
    BINARY = None

pytestmark = pytest.mark.skipif(
    BINARY is None, reason="mstar-server binary not built")


class _Chunk:
    def __init__(self, modality, data, metadata=None):
        self.modality = modality
        self.data = data
        self.metadata = metadata or {}


# what the data plane ends a ``report_usage`` submission with
_USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "finish_reason": "length"}


class _StubAPIServer:
    """Scripted data plane: echoes the prompt back in two text chunks, and a
    ``usage`` chunk when the submission asked for one."""

    def __init__(self):
        self.submitted = []
        self.aborted = []
        # APIServer.metrics: None until --enable-metrics turns them on.
        self.metrics = None
        self.texts = {}
        # rid -> (sink, tag), from relay_chunks_to
        self.sinks = {}

    def submit_request(self, *, text=None, file_paths=None,
                       input_modalities, output_modalities,
                       model_kwargs=None, prompt_parts=None, streaming=True,
                       request_id=None, report_usage=False):
        if text and "boom" in text:
            raise ValueError("scripted ingest failure")
        self.texts[request_id] = text
        self.submitted.append({
            "rid": request_id, "text": text,
            "in": input_modalities, "out": output_modalities,
            "mk": model_kwargs, "files": file_paths, "parts": prompt_parts,
            "streaming": streaming, "report_usage": report_usage,
        })
        return request_id

    async def iter_result_chunks(self, request_id):
        if "relay" in (self.texts.get(request_id) or ""):
            # as the message thread does: some chunks reach the sink in one
            # batch, the handler yields the rest. "é" and "🙂" are split
            # across chunks, as byte-level BPE tokens split them.
            sink, tag = self.sinks[request_id]
            sink.relay([tag, tag, tag], [_Chunk("text", b) for b in (b"caf\xc3", b"\xa9 ", b"\xf0\x9f")])
            yield _Chunk("text", b"\x99\x82")
        else:
            yield _Chunk("text", b"Hello ")
            yield _Chunk("text", b"world")
        if any(s["rid"] == request_id and s["report_usage"] for s in self.submitted):
            yield _Chunk("usage", b"", _USAGE)

    def relay_chunks_to(self, key, sink, tag):
        self.sinks[key] = (sink, tag)

    def abort_request(self, request_id):
        self.aborted.append(request_id)

    def submission_key(self, request_id):
        return request_id

    def abort_submission(self, key):
        if key is not None:
            self.aborted.append(key)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_healthy(port, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=3)
            return True
        except OSError:
            time.sleep(0.1)
    return False


@contextlib.contextmanager
def _running_stack(api_key=None):
    port = _free_port()
    bridge_dir = tempfile.mkdtemp(prefix="mstar_rf_test_")
    upload_dir = tempfile.mkdtemp(prefix="mstar_rf_up_")
    proc = launch_rust_server(BINARY, "qwen3_omni", port, bridge_dir,
                              upload_dir, api_key=api_key)
    stub = _StubAPIServer()
    bridge = RustFrontendBridge(stub, bridge_dir)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    # /health is DEEP: passing this gate proves the ping/pong round-trip.
    if not _wait_healthy(port):
        proc.terminate()
        raise RuntimeError("server never became healthy")
    try:
        yield port, stub, bridge, proc
    finally:
        bridge.stop()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


@pytest.fixture()
def stack():
    with _running_stack() as s:
        yield s


def _chat(port, content, timeout=30):
    body = {"model": "qwen3_omni", "messages":
            [{"role": "user", "content": content}]}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def test_chat_roundtrip(stack):
    port, stub, _bridge, _proc = stack
    out = _chat(port, "Say hello.")
    assert out["choices"][0]["message"]["content"] == "Hello world"
    (sub,) = stub.submitted
    assert "Say hello." in sub["text"]
    assert sub["out"] == ["text"]


def test_a_chat_reports_the_data_planes_usage_and_finish_reason(stack):
    """A chat asks the bridge for usage; its reply carries it, and so does a
    stream that sets ``stream_options.include_usage``. ``/generate`` asks for none."""
    port, stub, _bridge, _proc = stack
    out = _chat(port, "Say hello.")
    assert out["choices"][0]["finish_reason"] == "length"
    assert out["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    body = {"model": "qwen3_omni", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Say hello."}]}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        events = [json.loads(ln[6:]) for ln in r.read().decode().splitlines() if ln.startswith("data: {")]
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]) == "Hello world"
    assert events[-2]["choices"][0]["finish_reason"] == "length"
    assert events[-1]["choices"] == [] and events[-1]["usage"]["total_tokens"] == 5
    _generate(port, urlencoded=True)
    assert [s["report_usage"] for s in stub.submitted] == [True, True, False]
    assert all(s["mk"].get("stream_options") is None for s in stub.submitted), "stream_options leaked into model_kwargs"


def test_batched_chunks_and_split_characters_reach_the_client(stack):
    """Chunks the API server relays in one ``chunks`` message arrive in
    order with the handler's own, and a character split across chunks
    arrives whole, streamed or not."""
    port, _stub, _bridge, _proc = stack
    assert _chat(port, "relay")["choices"][0]["message"]["content"] == "café 🙂"
    body = {"model": "qwen3_omni", "stream": True,
            "messages": [{"role": "user", "content": "relay"}]}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        lines = r.read().decode().splitlines()
    deltas = [json.loads(ln[6:])["choices"][0]["delta"] for ln in lines if ln.startswith("data: {")]
    assert "".join(d.get("content", "") for d in deltas) == "café 🙂"


def test_only_a_frontend_that_accepts_chunks_messages_gets_them():
    """An older mstar-server binary never says ``accepts_chunks``: its
    submissions keep one ``chunk`` message per chunk."""
    import asyncio

    stub = _StubAPIServer()
    bridge = RustFrontendBridge.__new__(RustFrontendBridge)
    bridge.server, bridge._keys, bridge.loop = stub, {}, None
    sent = []
    bridge._send = sent.append

    async def run():
        for sub, accepts in ((1, None), (2, True)):
            msg = {"t": "submit", "rid": f"r{sub}", "sub": sub, "text": "hi",
                   "output_modalities": ["text"]}
            if accepts is not None:
                msg["accepts_chunks"] = accepts
            bridge._submit(msg)
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert set(stub.sinks) == {"r2"}
    assert [m["t"] for m in sent if m["sub"] == 1] == ["chunk", "chunk", "done"]


def test_a_chats_roles_reach_the_bridge(stack):
    """The chat renders as its own turns, as it does on the default server."""
    port, stub, _bridge, _proc = stack
    _post_json(port, "/v1/chat/completions", {"model": "qwen3_omni", "messages": [
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "Another."},
    ]})
    (sub,) = stub.submitted
    assert [(p.role, p.text) for p in sub["parts"] or []] == [
        ("user", "Name a color."), ("assistant", "Blue."), ("user", "Another."),
    ], "the Rust frontend joined the chat into one user turn"


def test_a_single_user_message_arrives_as_one_user_part(stack):
    port, stub, _bridge, _proc = stack
    _chat(port, "Say hello.")
    (sub,) = stub.submitted
    assert [(p.modality, p.role, p.text) for p in sub["parts"] or []] == [
        ("text", "user", "Say hello."),
    ], "a one-message chat did not arrive as the one user turn it renders as"


def _multipart(fields: dict, files: list[tuple[str, bytes]]) -> tuple[bytes, str]:
    """A multipart/form-data body of ``fields`` and ``files`` uploads, and its content type."""
    boundary = "----mstarparity"
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    )
    for name, data in files:
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n"
    return body + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def _frames(body: bytes) -> list[tuple[str, bytes, dict]]:
    """The items of a ``application/vnd.mstar.frames`` body: a JSON header line
    naming ``nbytes``, then that many bytes of payload, per chunk."""
    items, i = [], 0
    while i < len(body):
        end = body.index(b"\n", i)
        header = json.loads(body[i:end])
        start = end + 1
        items.append((header["modality"], body[start:start + header["nbytes"]], header["metadata"]))
        i = start + header["nbytes"]
    return items


class _GeneratePython:
    """What the Python ``/generate`` calls on ``APIServer``, recording the submit."""

    def __init__(self, upload_dir):
        self.upload_dir, self.submitted = Path(upload_dir), []

    async def wait_for_request_id(self, request_id):
        return None

    def submit_request(self, **kwargs):
        self.submitted.append(kwargs)
        return kwargs["request_id"] or "rid"

    async def collect_results(self, request_id, raw_request=None):
        return [_Chunk("text", b"ok")]


_GENERATE_FILES = [("a.png", b"\x89PNG-a"), ("b.wav", b"RIFF-b"), ("c.png", b"\x89PNG-c")]


@pytest.mark.parametrize("fields,files", [
    ({"text": "describe both"}, _GENERATE_FILES),
    ({"text": "just text"}, []),
    ({"text": "hi", "input_modalities": "image"}, _GENERATE_FILES[:1]),
    ({"input_modalities": "text,image"}, _GENERATE_FILES[:1]),
    ({"text": "", "input_modalities": "image,text"}, _GENERATE_FILES[:1]),
    ({"text": "hi", "input_modalities": ""}, _GENERATE_FILES[:1]),
], ids=["files-then-text", "text-only", "layout-without-text", "layout-text-no-text", "empty-text",
        "empty-layout"])
def test_generate_submits_the_layout_python_does(fields, files, tmp_path, monkeypatch):
    """Ordered parts (each file, then the text), the modalities in that order
    with repeats, and an explicit layout taken as given except that a text slot
    is added for the text and dropped without it, as Python's ``/generate``."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mstar.api_server import entrypoint

    form = {"output_modalities": "text", "streaming": "false", **fields}
    uploads = [("files", (name, data)) for name, data in files]
    python = _GeneratePython(tmp_path)
    monkeypatch.setattr(entrypoint, "api_server", python)
    reply = TestClient(entrypoint.app).post("/generate", data=form, files=uploads or None)
    assert reply.status_code == 200, reply.text
    (want,) = python.submitted

    stub = _StubAPIServer()
    with _model_stack("qwen3_omni", stub) as (port, _upload):
        if uploads:
            body, ctype = _multipart(form, files)
        else:
            body, ctype = urllib.parse.urlencode(form).encode(), "application/x-www-form-urlencoded"
        req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body, headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 200
        (sub,) = stub.submitted
        got_files = {m: [Path(p).read_bytes() for p in ps] for m, ps in (sub["files"] or {}).items()}

    want_files = {m: [Path(p).read_bytes() for p in ps] for m, ps in (want["file_paths"] or {}).items()}
    assert sub["text"] == want["text"]
    assert sub["in"] == want["input_modalities"]
    parts = lambda ps: None if ps is None else [dataclasses.asdict(p) for p in ps]  # noqa: E731
    assert parts(sub["parts"]) == parts(want["prompt_parts"])
    assert got_files == want_files


def _post_raw(port, path, raw_bytes, content_type="application/json", timeout=15):
    """POST a raw body (possibly malformed), application/json by default;
    return (status, parsed_json_or_None)."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=raw_bytes,
        headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, None


def test_malformed_json_body_is_400_in_the_openai_envelope(stack):
    """A malformed / schema-invalid JSON body is a 400 in the OpenAI error
    envelope, as on the Python frontend, not axum's default 400 + text/plain."""
    port, _stub, _bridge, _proc = stack
    # Broken JSON syntax.
    code, body = _post_raw(port, "/v1/chat/completions", b"{not json")
    assert code == 400, (code, body)
    assert body["error"]["type"] == "invalid_request_error"
    # Missing required field `role` (Python's pydantic ChatMessage requires it).
    code, body = _post_raw(
        port, "/v1/chat/completions",
        json.dumps({"model": "qwen3_omni",
                    "messages": [{"content": "hi"}]}).encode())
    assert code == 400, (code, body)
    assert body["error"]["type"] == "invalid_request_error"


def test_refused_ingest_is_a_400_not_a_hang(stack):
    port, stub, _bridge, _proc = stack
    with pytest.raises(urllib.error.HTTPError) as e:
        _chat(port, "boom", timeout=15)
    # a ValueError from submit is a refused input, as on the Python frontend
    assert e.value.code == 400
    # and the server keeps serving afterwards
    assert _chat(port, "again")["choices"][0]["message"]["content"] == \
        "Hello world"


def test_health_goes_red_when_the_bridge_dies(stack):
    port, _stub, bridge, _proc = stack
    bridge.stop()
    time.sleep(0.1)  # let the loop exit
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10)
    assert e.value.code == 503


def _get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def _without_status_age(text: bytes) -> list[bytes]:
    return [line for line in text.splitlines()
            if not line.startswith(b"mstar_conductor_status_age_seconds{")]


def test_metrics_relay_the_api_server_registry_open_like_health():
    """``/metrics`` on ``mstar-server`` is the text the API server's registry
    renders, with its content type, and needs no key while the request
    routes keep it."""
    pytest.importorskip("prometheus_client")
    from mstar.observability.metrics import ServingMetrics
    from mstar.profile.format import RequestTiming

    with _running_stack(api_key="s3cret") as (port, stub, _bridge, _proc):
        stub.metrics = ServingMetrics(
            "qwen3_omni", in_flight=lambda: 3, data_worker_queue_depth=lambda: 0,
        )
        now = time.perf_counter()
        timing = RequestTiming(recv_time=now - 0.4, first_chunk_time=now - 0.3)
        stub.metrics.record(types.SimpleNamespace(
            output_modalities=["text"], profile=types.SimpleNamespace(timing=timing),
            first_chunk_times={"text": now - 0.3},
        ), "success")
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            status, resp_headers, body = _get(port, "/metrics", headers)
            assert status == 200, body
            assert resp_headers["Content-Type"] == stub.metrics.content_type
            # The status age is computed at scrape, so it differs between renders.
            assert _without_status_age(body) == _without_status_age(stub.metrics.render())
        from prometheus_client.parser import text_string_to_metric_families

        samples = {(s.name, tuple(sorted(s.labels.items()))): s.value
                   for f in text_string_to_metric_families(body.decode()) for s in f.samples}
        model = ("model_name", "qwen3_omni")
        assert samples[("mstar_requests_in_flight", (model,))] == 3
        assert samples[("mstar_requests_total", (model, ("outcome", "success"),
                                                 ("output_modalities", "text")))] == 1
        assert samples[("mstar_e2e_request_latency_seconds_count",
                        (model, ("output_modalities", "text")))] == 1
        assert _get(port, "/v1/models")[0] == 401


def test_metrics_are_404_when_off_and_503_when_the_bridge_dies(stack):
    port, _stub, bridge, _proc = stack
    status, _, body = _get(port, "/metrics")
    assert status == 404
    assert "--enable-metrics" in json.loads(body)["detail"]
    bridge.stop()
    time.sleep(0.1)  # let the loop exit
    assert _get(port, "/metrics")[0] == 503


def test_sigterm_drains_and_exits(stack):
    import signal

    port, _stub, _bridge, proc = stack
    assert _chat(port, "warm")["choices"][0]["message"]["content"]
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=15) is not None


class _GatedStub(_StubAPIServer):
    """Sends the first chunk, then holds each request open until a shared gate
    is released, so a request's admission permit is observably held for its
    whole (streaming) body."""

    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    async def iter_result_chunks(self, request_id):
        import asyncio
        yield _Chunk("text", b"Hello ")
        while not self.gate.is_set():
            await asyncio.sleep(0.02)
        yield _Chunk("text", b"world")


def test_admission_permit_is_held_through_streaming_body():
    """The concurrency cap must bound *streaming* requests for their entire
    body, not just until the Response is constructed. With cap=1, an open
    streaming request holds the only permit, so a concurrent request 503s until
    it finishes — then the freed permit lets a later request through. The
    original permit-released-at-construction bug would let the concurrent
    request straight in (a cap=0 test would pass either way, so can't catch it)."""
    import os
    import subprocess

    gate = threading.Event()
    port = _free_port()
    bridge_dir = tempfile.mkdtemp(prefix="mstar_rf_adm_")
    upload_dir = tempfile.mkdtemp(prefix="mstar_rf_admup_")
    env = dict(os.environ, MSTAR_MAX_CONCURRENT_REQUESTS="1",
               **{OPENAI_ADAPTER_ENV: openai_adapter_class("qwen3_omni")})
    proc = subprocess.Popen(
        [BINARY, "qwen3_omni", str(port), bridge_dir, upload_dir], env=env)
    stub = _GatedStub(gate)
    # What the bridge reads of APIServer.metrics.
    stub.metrics = types.SimpleNamespace(
        render=lambda: b"mstar_up 1\n", content_type="text/plain; version=0.0.4",
        refusals=types.SimpleNamespace(update_rust=lambda routes, statuses, counts: None))
    bridge = RustFrontendBridge(stub, bridge_dir)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    resp_a = None
    try:
        assert _wait_healthy(port)
        # A: a streaming chat. Its first delta flushes immediately; the body
        # then blocks on the gate, so A holds its permit open.
        body = {"model": "qwen3_omni", "stream": True,
                "messages": [{"role": "user", "content": "hi"}]}
        req_a = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        # Bounds a hang only; a loaded runner can take over 15 s to the first delta.
        resp_a = urllib.request.urlopen(req_a, timeout=60)
        # Not just any line: an SSE keep-alive comment would also be one.
        assert b"Hello" in resp_a.readline()  # first delta: A is being served
        # B: A holds the only permit, so B is refused with 503.
        with pytest.raises(urllib.error.HTTPError) as e:
            _chat(port, "second", timeout=5)
        assert e.value.code == 503
        # A saturated server is still scrapeable: /metrics bypasses the cap.
        assert _get(port, "/metrics")[:3:2] == (200, b"mstar_up 1\n")
        # Release A; its permit frees and a subsequent request succeeds.
        gate.set()
        assert b"world" in resp_a.read()
        assert _chat(port, "third")["choices"][0]["message"]["content"] == \
            "Hello world"
    finally:
        gate.set()
        if resp_a is not None:
            resp_a.close()
        bridge.stop()
        proc.terminate()
        proc.wait(timeout=10)


def _status(port, method, path, headers=None, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method, data=body,
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.headers  # case-insensitive lookups
    except urllib.error.HTTPError as e:
        return e.code, e.headers


def test_api_key_guards_every_route_but_health(monkeypatch):
    """The launcher hands the key to mstar-server, which then refuses every
    route but /health (passing ``_wait_healthy`` keyless proves that one)
    without ``Authorization: Bearer <key>``."""
    key = "s3cret-key"
    # The launcher passes the resolved key, not whatever the parent inherited.
    monkeypatch.setenv("MSTAR_API_KEY", "inherited-and-ignored")
    chat = json.dumps({"model": "qwen3_omni",
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    with _running_stack(api_key=key) as (port, stub, _bridge, _proc):
        for headers in ({}, {"Authorization": "Bearer wrong"},
                        {"Authorization": "Bearer inherited-and-ignored"},
                        {"Authorization": f"Basic {key}"}):
            assert _status(port, "GET", "/v1/models", headers)[0] == 401
            status, resp_headers = _status(port, "POST", "/v1/chat/completions", headers, chat)
            assert status == 401
            assert resp_headers.get("www-authenticate") == "Bearer"
        assert not stub.submitted, "a request without the key reached the backend"
        good = {"Authorization": f"Bearer {key}"}
        assert _status(port, "GET", "/v1/models", good)[0] == 200
        assert _status(port, "POST", "/v1/chat/completions", good, chat)[0] == 200
        assert len(stub.submitted) == 1
        # CORS answers a browser preflight, which carries no credentials.
        status, resp_headers = _status(port, "OPTIONS", "/v1/chat/completions", {
            "Origin": "https://app.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type"})
        assert status == 200 and "access-control-allow-origin" in resp_headers
        # echoed, as Starlette does: a browser won't let a literal "*" cover Authorization
        assert resp_headers.get("access-control-allow-headers") == "authorization,content-type"


def test_no_api_key_ignores_an_inherited_env_key(monkeypatch):
    monkeypatch.setenv("MSTAR_API_KEY", "inherited")
    with _running_stack(api_key=None) as (port, _stub, _bridge, _proc):
        assert _status(port, "GET", "/v1/models")[0] == 200


def test_tokenizer_env_fails_fast(tmp_path, monkeypatch):
    """MSTAR_TOKENIZER set -> the bridge refuses at construction (the model
    side owns tokenization), instead of 500-ing every request."""
    from mstar.api_server.rust_frontend import RustFrontendBridge

    monkeypatch.setenv("MSTAR_TOKENIZER", "/some/tokenizer.json")
    with pytest.raises(RuntimeError, match="MSTAR_TOKENIZER"):
        RustFrontendBridge(_StubAPIServer(), str(tmp_path))


def test_upload_filename_traversal_is_contained(tmp_path):
    """A multipart filename with `../` must not escape the upload dir
    (arbitrary write, amplified to arbitrary delete by cleanup)."""
    import os

    from mstar.api_server import media_io

    # save_base64's format field is client-controlled: a traversal format
    # must be sanitized to a plain extension, keeping the file in upload_dir.
    modality, path = media_io.save_base64(
        "AAAA", "../../../../tmp/evil", "audio", tmp_path)
    resolved = os.path.realpath(path)
    assert resolved.startswith(os.path.realpath(str(tmp_path)) + os.sep), path
    assert ".." not in os.path.basename(path)


def _generate(port, urlencoded: bool, fields=None, timeout=30):
    """POST /generate with either content type; returns (status, ndjson)."""
    import urllib.parse

    if fields is None:
        fields = {"text": "hi", "output_modalities": "text",
                  "streaming": "false", "model_kwargs": '{"foo": 1}'}
    if urlencoded:
        data = urllib.parse.urlencode(fields).encode()
        ctype = "application/x-www-form-urlencoded"
    else:
        boundary = "----genboundary"
        data = ("".join(
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
            + f"--{boundary}--\r\n").encode()
        ctype = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate",
                                 data=data, headers={"Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


# The Python /generate's 400s (test_video_frame_protocol checks the same text there).
_STREAMING_ONLY = ("Output modality video_frame requires streaming=true; raw frame "
                   "chunks cannot be returned as an aggregated response.")
_OUTPUT_ONLY = "'video_frame' is an output-only modality"


@pytest.mark.parametrize("fields,detail", [
    ({"output_modalities": "video_frame", "streaming": "false"}, _STREAMING_ONLY),
    ({"input_modalities": "video_frame", "output_modalities": "text"}, _OUTPUT_ONLY),
], ids=["output-not-streamed", "input"])
def test_generate_refuses_video_frame_with_a_400_before_submitting(stack, fields, detail):
    """The API server's own check would raise a ValueError, which reaches
    the client as a 500."""
    import urllib.parse

    port, stub, _bridge, _proc = stack
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=urllib.parse.urlencode({"text": "hi", **fields}).encode(),
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=15)
    assert (e.value.code, json.loads(e.value.read())) == (400, {"detail": detail})
    assert stub.submitted == []


def test_generate_accepts_both_content_types(stack):
    """The FastAPI /generate accepts multipart AND urlencoded form bodies
    (the latter is what `requests.post(data=...)` sends with no files); the
    Rust handler must too, or file-less clients regress to 400."""
    port, stub, _bridge, _proc = stack
    for urlencoded in (False, True):
        status, _ = _generate(port, urlencoded)
        assert status == 200, ("urlencoded" if urlencoded else "multipart")
    # both landed as real submits with the text + model_kwargs parsed
    texts = [s["text"] for s in stub.submitted]
    assert texts.count("hi") == 2, stub.submitted
    assert all(s["mk"] == {"foo": 1} for s in stub.submitted)


@pytest.mark.parametrize("urlencoded", [False, True])
def test_generate_treats_an_empty_request_id_as_none(stack, urlencoded):
    """Like the Python /generate: each request gets a fresh id, so two with
    ``request_id=""`` never collide on ``""``."""
    port, stub, _bridge, _proc = stack
    for streaming in ("true", "false"):
        fields = {"text": "hi", "streaming": streaming, "request_id": ""}
        assert _generate(port, urlencoded, fields)[0] == 200
    rids = [s["rid"] for s in stub.submitted]
    assert len(rids) == 2 and "" not in rids and rids[0] != rids[1]


_FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42FAKE-MP4-BYTES"
_TINY_PNG_DATA_URI = "data:image/png;base64,iVBORw0KGgo="


class _VideoStubAPIServer(_StubAPIServer):
    """Data plane for Cosmos3: emits a single (fake) mp4 video chunk (plus a
    PNG image chunk for the images-on-cosmos3 surface)."""

    async def iter_result_chunks(self, request_id):
        yield _Chunk("video", _FAKE_MP4)


class _ImageStubAPIServer(_StubAPIServer):
    async def iter_result_chunks(self, request_id):
        yield _Chunk("image", b"\x89PNG\r\n\x1a\nFAKE")


@contextlib.contextmanager
def _model_stack(model, stub, env=None):
    """Launch the real mstar-server for `model` wired to `stub`."""
    with _bridged_stack(model, stub, env) as (port, upload_dir, _bridge):
        yield port, upload_dir


@contextlib.contextmanager
def _bridged_stack(model, stub, env=None):
    """``_model_stack``, also yielding the ``RustFrontendBridge``."""
    import os
    import subprocess

    port = _free_port()
    bridge_dir = tempfile.mkdtemp(prefix="mstar_rf_ms_")
    upload_dir = tempfile.mkdtemp(prefix="mstar_rf_msup_")
    env = {OPENAI_ADAPTER_ENV: openai_adapter_class(model), **(env or {})}
    proc = subprocess.Popen(
        [BINARY, model, str(port), bridge_dir, upload_dir], env=dict(os.environ, **env))
    bridge = RustFrontendBridge(stub, bridge_dir)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _wait_healthy(port)
        yield port, upload_dir, bridge
    finally:
        bridge.stop()
        proc.terminate()
        proc.wait(timeout=10)


def _post_json(port, path, body, timeout=30):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def test_videos_generations_roundtrip():
    """Text-to-video on Cosmos3: request maps to output_modalities=["video"]
    and the video chunk comes back b64-encoded in the `b64_json` shape. Cosmos3
    was added to the adapter registry after the frontend PR opened."""
    import base64

    stub = _VideoStubAPIServer()
    with _model_stack("cosmos3", stub) as (port, _up):
        out = _post_json(port, "/v1/videos/generations", {
            "model": "cosmos3", "prompt": "a cat surfing",
            "num_frames": 24, "fps": 12.0, "guidance_scale": 7.5})
        assert base64.b64decode(out["data"][0]["b64_json"]) == _FAKE_MP4
        (sub,) = stub.submitted
        assert sub["in"] == ["text"] and sub["out"] == ["video"]
        assert not sub["files"]
        assert sub["mk"]["num_frames"] == 24 and sub["mk"]["fps"] == 12.0
        assert sub["mk"]["guidance_scale"] == 7.5


def test_videos_conditioning_branches():
    """Image-to-video and video-to-video: the conditioning reference routes
    through `resolve_media_ref` (persisted under upload_dir) and sets the right
    input modalities."""
    for field, in_mods in (("image", ["image", "text"]),
                           ("video", ["video", "text"])):
        stub = _VideoStubAPIServer()
        with _model_stack("cosmos3", stub) as (port, upload_dir):
            _post_json(port, "/v1/videos/generations", {
                "model": "cosmos3", "prompt": "x", field: _TINY_PNG_DATA_URI})
            (sub,) = stub.submitted
            assert sub["in"] == in_mods, (field, sub["in"])
            assert sub["out"] == ["video"]
            # the reference was persisted under upload_dir and passed by path
            (path,) = sub["files"][field]
            assert path.startswith(upload_dir), path


def test_videos_both_conditioning_is_400():
    """Providing both `image` and `video` conditioning is rejected (mirrors the
    Python adapter's ValueError → 400)."""
    stub = _VideoStubAPIServer()
    with _model_stack("cosmos3", stub) as (port, _up):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post_json(port, "/v1/videos/generations", {
                "model": "cosmos3", "prompt": "x",
                "image": _TINY_PNG_DATA_URI, "video": _TINY_PNG_DATA_URI})
        assert e.value.code == 400
        assert not stub.submitted  # rejected before submit


def _server_file_refs():
    secret = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    secret.write(b"\x89PNG\r\n\x1a\n")
    secret.close()
    return [secret.name, "../" * 8 + secret.name.lstrip("/"), f"file://{secret.name}"]


def test_chat_refuses_server_file_paths(stack):
    port, stub, _bridge, _proc = stack
    for ref in _server_file_refs():
        body = {"model": "qwen3_omni", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": ref}}]}]}
        status, out = _post_raw(port, "/v1/chat/completions", json.dumps(body).encode())
        assert status == 400, (ref, status, out)
    assert not stub.submitted


def test_video_conditioning_refuses_server_file_paths():
    stub = _VideoStubAPIServer()
    with _model_stack("cosmos3", stub) as (port, _up):
        for ref in _server_file_refs():
            status, _ = _post_raw(port, "/v1/videos/generations", json.dumps(
                {"model": "cosmos3", "prompt": "x", "image": ref}).encode())
            assert status == 400, ref
    assert not stub.submitted


def test_remote_media_failures_are_short_400s(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hits = []

    class Forbidden(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(403)
            self.send_header("Content-Length", "26")
            self.end_headers()
            self.wfile.write(b"denied by db.internal.corp")

        def log_message(self, *args):
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Forbidden)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{upstream.server_address[1]}/a.png"
    body = json.dumps({"model": "qwen3_omni", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}]}]}).encode()
    stub = _StubAPIServer()
    monkeypatch.setenv("MSTAR_ALLOW_REMOTE", "1")
    try:
        for allowed, reason in (("127.0.0.1", "upstream returned 403"), ("", "host not allowed")):
            monkeypatch.setenv("MSTAR_REMOTE_ALLOWED_HOSTS", allowed)
            with _model_stack("qwen3_omni", stub) as (port, _up):
                status, out = _post_raw(port, "/v1/chat/completions", body)
            assert status == 400, (status, out)
            assert out["error"]["message"] == f"remote media fetch failed: {reason}"
    finally:
        upstream.shutdown()
        upstream.server_close()
    assert hits == ["/a.png"] and not stub.submitted


class _ErrorChunkStub(_StubAPIServer):
    """Deliver a backend failure the way the data plane does: a terminal chunk
    with modality 'error' + metadata.status that ends cleanly (no raise) — the
    path collect_results re-raises on the Python side."""

    def __init__(self, status=500):
        super().__init__()
        self.status = status

    async def iter_result_chunks(self, request_id):
        yield _Chunk("error", b"Error in worker: boom", {"status": self.status})


def _generate_nonstream(port, timeout=15):
    import urllib.parse
    data = urllib.parse.urlencode(
        {"text": "hi", "output_modalities": "text", "streaming": "false"}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_nonstreaming_backend_error_maps_to_real_status():
    """A non-streaming request whose backend fails (in-band 'error' chunk with
    metadata.status) must return that HTTP status, not a 200 with the error
    silently filtered (chat/speech/images/videos) or buried in outputs
    (/generate). Regression for the 200-on-failure bug."""
    # /v1 chat: OpenAI error envelope with the real status.
    with _model_stack("qwen3_omni", _ErrorChunkStub(500)) as (port, _up):
        code, body = _post_raw(
            port, "/v1/chat/completions",
            json.dumps({"model": "qwen3_omni",
                        "messages": [{"role": "user", "content": "hi"}]}).encode())
        assert code == 500, (code, body)
        assert "boom" in body["error"]["message"]
    # /generate: FastAPI {"detail": ...}, not 200 with the error in outputs.
    with _model_stack("qwen3_omni", _ErrorChunkStub(500)) as (port, _up):
        code, body = _generate_nonstream(port)
        assert code == 500, (code, body)
        assert "boom" in body["detail"]
    # Status is carried in-band (400 vs 500 distinction), not hardcoded.
    with _model_stack("qwen3_omni", _ErrorChunkStub(400)) as (port, _up):
        code, body = _post_raw(
            port, "/v1/chat/completions",
            json.dumps({"model": "qwen3_omni",
                        "messages": [{"role": "user", "content": "hi"}]}).encode())
        assert code == 400, (code, body)


_EDIT_BOUNDARY = "----editboundary"
_EDIT_FORM = (
    f'--{_EDIT_BOUNDARY}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nmake it neon\r\n'
    f'--{_EDIT_BOUNDARY}\r\nContent-Disposition: form-data; name="image"; filename="in.png"\r\n'
    f"Content-Type: image/png\r\n\r\nPNG\r\n--{_EDIT_BOUNDARY}--\r\n"
).encode()


def _error_of(port, path, body):
    """POST ``body`` (JSON, or the image edit's form as bytes); return the
    OpenAI error object, from the stream's error event when it streams."""
    if isinstance(body, bytes):
        data, ctype = body, f"multipart/form-data; boundary={_EDIT_BOUNDARY}"
    else:
        data, ctype = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            lines = r.read().decode().splitlines()
            return [json.loads(ln[6:]) for ln in lines if ln.startswith("data: {")][-1]["error"]
    except urllib.error.HTTPError as e:
        error = json.loads(e.read())["error"]
        assert e.code == error["code"], (e.code, error)
        return error


_CHAT = {"messages": [{"role": "user", "content": "hi"}]}


def test_body_over_limit_is_413_like_the_python_frontend(monkeypatch):
    """MSTAR_MAX_BODY_MB: a JSON body, a multipart upload and a urlencoded
    form over the limit each get a 413 naming it, as
    `mstar/api_server/body_limit.py` answers (axum's own rejections were a 422
    and a 400, and the urlencoded `/generate` body was read unbounded)."""
    monkeypatch.setenv("MSTAR_MAX_BODY_MB", "1")
    big = b"x" * (2 * 2**20)
    message = "request body is larger than the 1 MiB limit (MSTAR_MAX_BODY_MB)"

    def post(port, path, data, ctype):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": ctype})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=30)
        return e.value.code, json.loads(e.value.read())

    boundary = "----limitboundary"

    def form(name, filename):
        return (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode() \
            + big + f"\r\n--{boundary}--\r\n".encode()

    ctype = f"multipart/form-data; boundary={boundary}"
    with _model_stack("bagel", _ImageStubAPIServer()) as (port, _up):
        chat = json.dumps({"model": "bagel", "messages": [{"role": "user", "content": "a" * len(big)}]})
        code, body = post(port, "/v1/chat/completions", chat.encode(), "application/json")
        assert code == 413 and body["error"]["message"] == message
        code, body = post(port, "/v1/images/edits", form("image", "a.png"), ctype)
        assert code == 413 and body["error"]["message"] == message
        code, body = post(port, "/generate", form("files", "a.wav"), ctype)
        assert code == 413 and body["detail"] == message
        urlencoded = urllib.parse.urlencode({"text": "a" * len(big)}).encode()
        code, body = post(port, "/generate", urlencoded, "application/x-www-form-urlencoded")
        assert code == 413 and body["detail"] == message


@pytest.mark.parametrize("status,error_type", [(400, "invalid_request_error"), (500, "server_error")])
@pytest.mark.parametrize("model,path,body", [
    ("qwen3_omni", "/v1/chat/completions", {"model": "qwen3_omni", **_CHAT}),
    ("qwen3_omni", "/v1/chat/completions", {"model": "qwen3_omni", **_CHAT, "stream": True}),
    ("qwen3_omni", "/v1/audio/speech", {"model": "qwen3_omni", "input": "hi"}),
    ("cosmos3", "/v1/images/generations", {"model": "cosmos3", "prompt": "a cat"}),
    ("cosmos3", "/v1/videos/generations", {"model": "cosmos3", "prompt": "a cat"}),
    ("bagel", "/v1/images/edits", _EDIT_FORM),
], ids=["chat", "chat-stream", "speech", "images", "videos", "edits"])
def test_a_backend_error_is_typed_by_its_status(model, path, body, status, error_type):
    """A 400 the backend reports (a ``ValueError`` in the data worker) is the
    request's fault, as the Python server types it; ``server_error`` says the
    opposite."""
    stub = _ErrorChunkStub(status)
    with _model_stack(model, stub) as (port, _up):
        error = _error_of(port, path, body)
    assert stub.submitted, "the frontend refused the request before the backend saw it"
    assert (error["code"], error["type"]) == (status, error_type), "the error type ignores the status"


def test_images_generations_on_cosmos3():
    """Cosmos3 also serves `/v1/images/generations` (text-to-image)."""
    import base64

    stub = _ImageStubAPIServer()
    with _model_stack("cosmos3", stub) as (port, _up):
        out = _post_json(port, "/v1/images/generations",
                         {"model": "cosmos3", "prompt": "a red circle", "n": 2})
        # n=2 → two engine submits, two images aggregated
        assert len(stub.submitted) == 2
        assert len(out["data"]) == 2
        assert base64.b64decode(out["data"][0]["b64_json"]) == b"\x89PNG\r\n\x1a\nFAKE"


def _generate_stream(port, timeout=15):
    import urllib.parse
    data = urllib.parse.urlencode(
        {"text": "hi", "output_modalities": "text", "streaming": "true"}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, [json.loads(line) for line in r.read().splitlines() if line]
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_refused_streaming_generate_gets_its_status_not_a_200():
    """A request refused before its first chunk answers with its status, as
    the Python frontend's open_result_stream does."""
    with _model_stack("qwen3_omni", _ErrorChunkStub(400)) as (port, _up):
        code, body = _generate_stream(port)
    assert code == 400, (code, body)
    assert "boom" in body["detail"]


class _FailsMidStreamStub(_StubAPIServer):
    async def iter_result_chunks(self, request_id):
        yield _Chunk("text", b"Hello ")
        yield _Chunk("error", b"Error in worker: boom", {"status": 503})


def test_streaming_generate_carries_a_late_errors_status_in_band():
    with _model_stack("qwen3_omni", _FailsMidStreamStub()) as (port, _up):
        code, lines = _generate_stream(port)
    assert code == 200
    assert lines[0]["modality"] == "text"
    # Python's in-band error chunk (`errors_in_band`), status and all
    assert lines[-1] == {
        "modality": "error",
        "data": base64.b64encode(b"Error in worker: boom").decode(),
        "metadata": {"status": 503},
    }


def test_bagel_images_map_size_onto_width_and_height():
    """Generations and edits both, as the Python BagelAdapter."""
    stub = _ImageStubAPIServer()
    with _model_stack("bagel", stub) as (port, _up):
        _post_json(port, "/v1/images/generations",
                   {"model": "bagel", "prompt": "a cat", "size": "512x768"})
        boundary = "mstarboundary"
        fields = {"prompt": "make it neon", "size": "640x480"}
        data = (
            "".join(f'--{boundary}\r\nContent-Disposition: form-data; '
                    f'name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
            + f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
              'filename="in.png"\r\nContent-Type: image/png\r\n\r\n'
        ).encode() + b"\x89PNGinput\r\n" + f"--{boundary}--\r\n".encode()
        code, _ = _post_raw(port, "/v1/images/edits", data,
                            f"multipart/form-data; boundary={boundary}")
        assert code == 200
        code, body = _post_raw(port, "/v1/images/generations", json.dumps(
            {"model": "bagel", "prompt": "a cat", "size": "big"}).encode())
        assert code == 400 and "WxH" in body["error"]["message"]
    gen, edit = stub.submitted
    assert (gen["mk"]["width"], gen["mk"]["height"]) == (512, 768)
    assert (edit["mk"]["width"], edit["mk"]["height"]) == (640, 480)
    assert "size" not in gen["mk"] and "size" not in edit["mk"]


class _AudioStub(_StubAPIServer):
    """Two PCM pieces, then optionally a late failure."""

    def __init__(self, fail_after=False):
        super().__init__()
        self.fail_after = fail_after

    async def iter_result_chunks(self, request_id):
        yield _Chunk("audio", b"\x01\x00" * 4)
        yield _Chunk("audio", b"\x02\x00" * 4)
        if self.fail_after:
            yield _Chunk("error", b"Error in worker: boom", {"status": 500})


def _speech_stream(port, fmt="wav", timeout=15):
    """(status, content_type, body) of a streaming /v1/audio/speech request."""
    body = {"model": "orpheus", "input": "hi", "voice": "tara",
            "stream": True, "response_format": fmt}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers["Content-Type"], r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], json.loads(e.read())


def test_refused_streaming_speech_gets_its_status_not_a_200():
    with _model_stack("orpheus", _ErrorChunkStub(400)) as (port, _up):
        code, _ctype, body = _speech_stream(port)
    assert code == 400, (code, body)
    assert "boom" in body["error"]["message"]
    assert body["error"]["type"] == "invalid_request_error"


def test_streaming_speech_wav_and_pcm():
    pcm = b"\x01\x00" * 4 + b"\x02\x00" * 4
    with _model_stack("orpheus", _AudioStub()) as (port, _up):
        code, ctype, wav = _speech_stream(port, "wav")
        assert (code, ctype) == (200, "audio/wav")
        assert wav[:4] == b"RIFF" and wav.endswith(pcm) and len(wav) == 44 + len(pcm)
        # pcm is the bare samples, as the Python frontend serves it
        code, ctype, raw = _speech_stream(port, "pcm")
        assert (code, ctype, raw) == (200, "audio/pcm", pcm)


def test_speech_forwards_only_a_sent_speed_as_python_does():
    """A sent speed reaches the model as pydantic parses it (a number, or None
    for an explicit null), read or logged as ignored there; an unsent one does not."""
    stub = _AudioStub()
    with _model_stack("orpheus", stub) as (port, _up):
        for extra in ({"speed": "1.5"}, {"speed": None}, {}):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/speech",
                data=json.dumps({"model": "orpheus", "input": "hi", "voice": "tara", **extra}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                assert r.status == 200
    sent, null, unsent = (sub["mk"] for sub in stub.submitted)
    assert sent["speed"] == 1.5 and null["speed"] is None and "speed" not in unsent


def test_speech_refuses_a_non_finite_speed():
    """``"inf"`` parses as a number but is refused, as the Python route's normalizer refuses it."""
    stub = _AudioStub()
    with _model_stack("orpheus", stub) as (port, _up):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/audio/speech",
            data=json.dumps({"model": "orpheus", "input": "hi", "voice": "tara", "speed": "inf"}).encode(),
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=15)
    assert exc.value.code == 400 and b"finite" in exc.value.read()
    assert stub.submitted == []


def test_streaming_speech_aborts_the_body_on_a_late_error():
    """A cleanly ended stream would pass for a complete answer, so the read
    must fail: a truncated body, or a dropped connection when the error lands
    before the headers are flushed (both are http.client.HTTPException)."""
    import http.client

    with _model_stack("orpheus", _AudioStub(fail_after=True)) as (port, _up):
        with pytest.raises(http.client.HTTPException):
            _speech_stream(port)


class _RefusedError(Exception):
    """An ``HTTPException`` without fastapi (the CI Rust job installs M* bare)."""

    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


class _KeyedStub(_StubAPIServer):
    """Submissions as ``APIServer`` runs them: each under a key of its own, a
    stream bound to the newest submission under its id when it is created,
    ``abort_request`` acting on the newest, ``abort_submission`` on one, and a
    submission while the previous one under the id still runs refused with a
    409. Each submission streams ``tokens`` text chunks, a few ms apart,
    unless aborted."""

    def __init__(self, tokens):
        super().__init__()
        self.tokens = tokens
        self.n = 0
        self.live = {}
        self.running = set()
        self.refused = 0

    def submit_request(self, *, request_id=None, **kwargs):
        if self.live.get(request_id) in self.running:
            self.refused += 1
            raise _RefusedError(409, f"request_id {request_id!r} already has a request in flight")
        self.n += 1
        key = f"{request_id}#{self.n}"
        self.live[request_id] = key
        self.running.add(key)
        return request_id

    def submission_key(self, request_id):
        return self.live.get(request_id)

    def iter_result_chunks(self, request_id):
        return self._stream(self.live[request_id])

    async def _stream(self, key):
        import asyncio

        for _ in range(self.tokens):
            if key not in self.running:
                return
            yield _Chunk("text", b"t")
            await asyncio.sleep(0.003)
        self.running.discard(key)

    def abort_request(self, request_id):
        self.abort_submission(self.live.get(request_id))

    def abort_submission(self, key):
        if key in self.running:
            self.running.discard(key)
            self.aborted.append(key)


def _generate_form(streaming=True):
    import urllib.parse

    return urllib.parse.urlencode({
        "text": "count", "request_id": "X", "streaming": str(streaming).lower(),
        "output_modalities": "text"}).encode()


def test_a_retry_right_after_a_dropped_stream_is_served():
    """The client reads 3 chunks of a /generate stream under X, drops it and
    resubmits X at once on a connection it opened earlier, before the frontend
    has noticed the drop. The retry must get its whole answer, not a 409, and
    so must the next reuse of X once that answer is read, round after round:
    the frontend waits for the drop and sends its abort before the retry's
    submit."""
    import http.client

    stub = _KeyedStub(tokens=200)
    form = _generate_form()

    def answer(conn):
        conn.request("POST", "/generate", body=form,
                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        r = conn.getresponse()
        lines = [json.loads(line) for line in r.read().splitlines() if line.strip()]
        return [line.get("modality") for line in lines], lines[-1:]

    with _model_stack("qwen3_omni", stub) as (port, _up):
        url = f"http://127.0.0.1:{port}/generate"
        for _ in range(5):
            warm = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            warm.connect()
            with urllib.request.urlopen(url, data=form, timeout=10) as r:
                for _ in range(3):
                    assert r.readline()
            for request in ("retry", "reuse"):
                modalities, last = answer(warm)
                assert modalities == ["text"] * 200, (
                    f"the {request} got {len(modalities)} chunks, ending {last}")
            warm.close()
    dropped = [f"X#{n}" for n in (1, 4, 7, 10, 13)]
    assert stub.aborted == dropped, "a retry or reuse was cut short"
    assert stub.refused == 0


@pytest.mark.parametrize("streaming", [True, False])
def test_a_duplicate_of_a_running_id_gets_a_409_and_the_running_one_completes(streaming):
    """A second /generate under X while the first still streams is answered
    with an HTTP 409 by the frontend itself, after its grace; the first is
    not aborted and gets every chunk."""
    stub = _KeyedStub(tokens=400)

    with _model_stack("qwen3_omni", stub) as (port, _up):
        url = f"http://127.0.0.1:{port}/generate"
        with urllib.request.urlopen(url, data=_generate_form(), timeout=10) as r:
            head = [r.readline() for _ in range(3)]
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(url, data=_generate_form(streaming), timeout=10)
            lines = head + r.read().splitlines()

    assert refused.value.code == 409
    assert json.loads(refused.value.read()) == {
        "detail": "request_id 'X' already has a request in flight; "
                  "wait for it to finish or abort it first"}
    assert [json.loads(line)["modality"] for line in lines if line.strip()] == ["text"] * 400
    assert stub.n == 1 and stub.refused == 0, "the duplicate reached the backend"
    assert stub.aborted == []


class _GatedKeyedStub(_KeyedStub):
    """``_KeyedStub`` whose streams wait for ``gate``; a prompt of ``fail``
    gets the backend's 400 once it was submitted."""

    def __init__(self, gate):
        super().__init__(tokens=1)
        self.gate = gate
        self.texts = {}

    def submit_request(self, *, request_id=None, text=None, **kwargs):
        request_id = super().submit_request(request_id=request_id, text=text, **kwargs)
        self.texts[self.live[request_id]] = text
        return request_id

    async def _stream(self, key):
        import asyncio

        if self.texts[key] == "fail":
            self.running.discard(key)
            yield _Chunk("error", b"bad input", {"status": 400})
            return
        # the first chunk opens the stream (its 200); the request stays in flight until the gate
        chunks = super()._stream(key)
        yield await anext(chunks)
        while not self.gate.is_set():
            await asyncio.sleep(0.01)
        async for chunk in chunks:
            yield chunk


def test_refusals_reach_the_api_server_registry():
    """Requests ``mstar-server`` refuses before submitting them (no key, body
    over the limit, invalid JSON, a bad form, a ``request_id`` in flight,
    the admission cap, an unknown route, a wrong method) are counted by route
    template and status and exported by the API server's registry through
    the bridge; a request the backend fails after submission is not."""
    pytest.importorskip("prometheus_client")
    import urllib.parse

    from mstar.observability.metrics import ServingMetrics

    key = {"Authorization": "Bearer s3cret"}
    gate = threading.Event()
    stub = _GatedKeyedStub(gate)
    stub.metrics = ServingMetrics("qwen3_omni", in_flight=lambda: 0, data_worker_queue_depth=lambda: 0)
    env = {"MSTAR_API_KEY": "s3cret", "MSTAR_MAX_CONCURRENT_REQUESTS": "2", "MSTAR_MAX_BODY_MB": "1"}
    chat = json.dumps({"model": "qwen3_omni", "messages": [{"role": "user", "content": "hi"}]}).encode()

    def call(method, path, body=None, headers=key, ctype="application/json"):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=body,
                                     headers={"Content-Type": ctype, **headers})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def generate(request_id, text="hi", streaming="true", **fields):
        return urllib.parse.urlencode({"text": text, "request_id": request_id,
                                       "streaming": streaming, **fields}).encode()

    def open_stream(request_id):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=generate(request_id),
                                     headers={"Content-Type": "application/x-www-form-urlencoded", **key})
        return urllib.request.urlopen(req, timeout=15)

    form = "application/x-www-form-urlencoded"
    with _model_stack("qwen3_omni", stub, env=env) as (port, _up):
        assert call("POST", "/v1/chat/completions", chat, headers={}) == 401
        assert call("GET", "/no/such/route", headers={}) == 401
        assert call("GET", "/no/such/route") == 404
        assert call("GET", "/generate") == 405
        assert call("POST", "/v1/chat/completions", b"x" * 2**21) == 413
        assert call("POST", "/v1/chat/completions", b"{not json") == 400
        assert call("POST", "/generate", generate("B", model_kwargs="{"), ctype=form) == 400
        assert call("POST", "/generate", generate("F", text="fail", streaming="false"), ctype=form) == 400
        streams = [open_stream("X")]
        try:
            assert call("POST", "/generate", generate("X"), ctype=form) == 409
            streams.append(open_stream("Y"))
            assert call("POST", "/v1/chat/completions", chat) == 503
        finally:
            gate.set()
            for s in streams:
                s.read()
                s.close()
        status, _, body = _get(port, "/metrics")

    assert status == 200, body
    from prometheus_client.parser import text_string_to_metric_families

    refusals = {(s.labels["route"], s.labels["status"]): s.value
                for f in text_string_to_metric_families(body.decode()) for s in f.samples
                if s.name == "mstar_http_refusals_total" and s.labels["model_name"] == "qwen3_omni"}
    assert refusals == {
        ("/v1/chat/completions", "401"): 1, ("unmatched", "401"): 1, ("unmatched", "404"): 1,
        ("/generate", "405"): 1, ("/v1/chat/completions", "413"): 1, ("/v1/chat/completions", "400"): 1,
        ("/generate", "400"): 1, ("/generate", "409"): 1, ("/v1/chat/completions", "503"): 1,
    }
    assert stub.n == 3, "a refused request reached the backend"


def _image_n_error(port, n):
    return _error_of(port, "/v1/images/generations", {"model": "cosmos3", "prompt": "x", "n": n})


def test_images_n_outside_one_to_the_cap_is_400_before_submit():
    """`n` below 1 or above the cap (default 10) is the Python frontend's 400,
    and nothing reaches the backend; `n` at the cap still returns that many."""
    stub = _ImageStubAPIServer()
    with _model_stack("cosmos3", stub) as (port, _up):
        for n in (0, -1, 11):
            assert _image_n_error(port, n) == {
                "message": f"n must be between 1 and 10, got {n}",
                "type": "invalid_request_error", "code": 400}
        assert not stub.submitted
        out = _post_json(port, "/v1/images/generations",
                         {"model": "cosmos3", "prompt": "x", "n": 10})
        assert len(out["data"]) == 10 and len(stub.submitted) == 10


def test_images_n_cap_follows_the_env():
    stub = _ImageStubAPIServer()
    with _model_stack("cosmos3", stub, env={"MSTAR_MAX_IMAGES_PER_REQUEST": "2"}) as (port, _up):
        assert _image_n_error(port, 3)["message"] == "n must be between 1 and 2, got 3"
        assert not stub.submitted
        out = _post_json(port, "/v1/images/generations",
                         {"model": "cosmos3", "prompt": "x", "n": 2})
        assert len(out["data"]) == 2


def test_the_running_environment_s_binary_wins_over_one_on_path(tmp_path, monkeypatch):
    # An unactivated venv's python must not launch an older mstar-server that
    # happens to be on $PATH against its own bridge code.
    scripts, elsewhere = tmp_path / "venv-bin", tmp_path / "on-path"
    for d in (scripts, elsewhere):
        d.mkdir()
        (d / "mstar-server").touch(mode=0o755)
    monkeypatch.delenv("MSTAR_SERVER_BIN", raising=False)
    monkeypatch.setenv("PATH", str(elsewhere))
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(scripts))
    # Not a checkout's rust/, so the empty stand-ins are not run.
    assert find_server_binary(rust_dir=tmp_path) == str(scripts / "mstar-server")


@pytest.mark.parametrize("ctype,body", [
    ("application/json", b'{"text": "hi"}'),
    ("text/plain", b"hi"),
], ids=["json", "plain"])
def test_generate_refuses_a_body_that_is_not_a_form_as_python_does(ctype, body, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mstar.api_server import entrypoint

    monkeypatch.setattr(entrypoint, "api_server", _GeneratePython(tmp_path))
    py = TestClient(entrypoint.app).post("/generate", content=body, headers={"Content-Type": ctype})
    with _model_stack("qwen3_omni", _StubAPIServer()) as (port, _upload):
        status, got = _post_raw(port, "/generate", body, content_type=ctype)
    assert (status, got) == (py.status_code, py.json()) and status == 400


class _FailsAfterTwoChunksStub(_StubAPIServer):
    """Two chunks, then a backend failure after the 200 has gone out."""

    async def iter_result_chunks(self, request_id):
        yield _Chunk("text", b"Hel", {"token_ids": [1]})
        yield _Chunk("audio", bytes(range(256)) * 4, {"sample_rate": 24000})
        yield _Chunk("error", b"Error in worker: boom", {"status": 500})


@pytest.mark.parametrize("binary", [False, True], ids=["ndjson", "frames"])
def test_a_generate_stream_reads_as_pythons_down_to_a_late_error(binary):
    """The bytes each frontend writes for the same chunks parse to the same
    items: NDJSON lines, or ``Accept: application/vnd.mstar.frames`` frames,
    and a failure after the 200 as Python's in-band ``error`` chunk."""
    from mstar.api_server.entrypoint import (
        BINARY_STREAM_MEDIA_TYPE,
        _chunk_to_binary_frame,
        _chunk_to_ndjson_payload,
    )

    stub = _FailsAfterTwoChunksStub()
    sent = [
        _Chunk("text", b"Hel", {"token_ids": [1]}),
        _Chunk("audio", bytes(range(256)) * 4, {"sample_rate": 24000}),
        _Chunk("error", b"Error in worker: boom", {"status": 500}),
    ]
    if binary:
        python_body = b"".join(b"".join(_chunk_to_binary_frame(c)) for c in sent)
    else:
        python_body = "".join(_chunk_to_ndjson_payload(c) for c in sent).encode()

    def items(body: bytes):
        if binary:
            return _frames(body)
        return [(m["modality"], m["data"], m["metadata"]) for m in map(json.loads, body.splitlines())]

    data = urllib.parse.urlencode({"text": "hi", "output_modalities": "text,audio"}).encode()
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    if binary:
        headers["Accept"] = BINARY_STREAM_MEDIA_TYPE
    with _model_stack("qwen3_omni", stub) as (port, _up):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            ctype, vary, rust_body = r.headers["Content-Type"], r.headers["Vary"], r.read()
    assert ctype == (BINARY_STREAM_MEDIA_TYPE if binary else "application/x-ndjson")
    assert vary == "Accept"
    assert items(rust_body) == items(python_body)


@pytest.mark.parametrize("root", ["/proj/job", "/proj/job/"], ids=["bare", "trailing-slash"])
def test_both_frontends_route_under_a_root_path_alike(root, tmp_path, monkeypatch):
    """MSTAR_ROOT_PATH as Starlette's ``root_path`` routes it: a path under the
    prefix as set loses it, and any other path is routed as sent."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mstar.api_server import entrypoint

    monkeypatch.setattr(entrypoint, "api_server", None)
    paths = ["/proj/job/v1/models", "/v1/models", "/proj/jobs/v1/models", "/proj/job", "/proj/jobv1/models"]
    client = TestClient(entrypoint.app, root_path=root)
    want = [client.get(p).status_code for p in paths]
    with _model_stack("qwen3_omni", _StubAPIServer(), env={"MSTAR_ROOT_PATH": root}) as (port, _up):
        got = []
        for p in paths:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{p}", timeout=30) as r:
                    got.append(r.status)
            except urllib.error.HTTPError as e:
                got.append(e.code)
    assert got == want, list(zip(paths, got, want, strict=True))


def _bare_server_cmd(port) -> list[str]:
    """mstar-server alone, with no bridge behind it."""
    return [BINARY, "qwen3_omni", str(port), tempfile.mkdtemp(prefix="mstar_rf_bare_"),
            tempfile.mkdtemp(prefix="mstar_rf_bareup_")]


def _listening(port) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def _process_gone(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"  # exited, not yet reaped
    except (FileNotFoundError, ProcessLookupError):
        # /proc can disappear after open succeeds but before read completes.
        return True


def test_process_gone_if_proc_stat_disappears_during_read(monkeypatch):
    from unittest.mock import mock_open

    opened = mock_open()
    opened.return_value.__enter__.return_value.read.side_effect = ProcessLookupError
    monkeypatch.setattr("builtins.open", opened)

    assert _process_gone(123)
    opened.assert_called_once_with("/proc/123/stat")


def test_a_taken_port_exits_3_and_says_so():
    """``mstar serve`` exits when mstar-server does, and ``test/e2e/server.py``
    tells a lost port race by this message."""
    import os
    import subprocess

    env = dict(os.environ, MSTAR_SERVER_HOST="127.0.0.1", **{OPENAI_ADAPTER_ENV: openai_adapter_class("qwen3_omni")})
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        proc = subprocess.Popen(_bare_server_cmd(taken.getsockname()[1]), env=env, stderr=subprocess.PIPE, text=True)
        _, err = proc.communicate(timeout=60)
    assert proc.returncode == 3, err
    assert "address already in use" in err.lower()


def test_mstar_server_exits_when_its_launcher_is_killed():
    """A SIGKILL of ``mstar serve`` runs no cleanup: mstar-server notices its
    launcher is gone and lets the port go."""
    import os
    import subprocess
    import sys

    port = _free_port()
    env = dict(os.environ, MSTAR_SERVER_HOST="127.0.0.1", **{OPENAI_ADAPTER_ENV: openai_adapter_class("qwen3_omni")})
    launcher = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys, time\n"
         f"print(subprocess.Popen({_bare_server_cmd(port)!r}).pid, flush=True)\n"
         "time.sleep(600)"],
        env=env, stdout=subprocess.PIPE, text=True)
    pid = int(launcher.stdout.readline())
    try:
        # listening (/health needs a bridge, and none runs here)
        deadline = time.time() + 30
        while not _listening(port) and time.time() < deadline:
            time.sleep(0.1)
        assert time.time() < deadline, "mstar-server never listened"
    finally:
        launcher.kill()
        launcher.wait()

    deadline = time.time() + 15
    while not _process_gone(pid) and time.time() < deadline:
        time.sleep(0.1)
    if not _process_gone(pid):
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            # It exited between the final /proc check and our cleanup signal.
            pass
        else:
            pytest.fail("mstar-server outlived its launcher")
    # the port is free again, to a server binding it as mstar-server does (mio
    # sets SO_REUSEADDR): a zombie's other threads may still hold its sockets
    # for a moment after its leader exits, so retry briefly
    deadline = time.time() + 10
    while True:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                break
            except OSError:
                if time.time() > deadline:
                    raise
        time.sleep(0.1)


def test_launcher_exit_cleanup_tolerates_exit_after_last_probe(monkeypatch):
    """The server may exit after ``gone`` returns false but before cleanup kills it."""
    import builtins
    import io
    import os
    import subprocess
    import sys
    from types import SimpleNamespace

    pid = 99999999
    port = _free_port()
    real_open = builtins.open
    calls = []

    class Launcher:
        stdout = io.StringIO(f"{pid}\n")

        def kill(self):
            pass

        def wait(self):
            pass

    def fake_open(path, *args, **kwargs):
        if path == f"/proc/{pid}/stat":
            return io.StringIO(f"{pid} (mstar-server) S 1 0 0")
        return real_open(path, *args, **kwargs)

    def exited_before_kill(target, signal):
        calls.append((target, signal))
        raise ProcessLookupError

    clock = iter((0, 0, 0, 20, 20))
    monkeypatch.setattr(sys.modules[__name__], "_free_port", lambda: port)
    monkeypatch.setattr(sys.modules[__name__], "_listening", lambda _: True)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Launcher())
    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(os, "kill", exited_before_kill)
    monkeypatch.setattr(sys.modules[__name__], "time", SimpleNamespace(time=lambda: next(clock), sleep=lambda _: None))

    test_mstar_server_exits_when_its_launcher_is_killed()
    assert calls == [(pid, 9)]


def test_lone_surrogates_parity_across_rust_http_and_ws():
    """Live Rust HTTP and WS parity for #703:
    - JSON routes reject escaped lone surrogates with 400 invalid_request_error before submit.
    - /generate rejects lone surrogate model_kwargs with 400 and leaves upload_dir clean.
    - Multipart /v1/audio/transcriptions and /v1/images/edits keep literal invalid-JSON form text.
    - /generate/ws and /v1/realtime return an error frame and keep the socket usable.
    """
    import io
    import wave

    pytest.importorskip("websockets")
    import websockets.sync.client

    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
    from mstar.api_server.rust_frontend import (
        REALTIME_ENV,
        TRANSCRIPTION_ENV,
        realtime_facts,
        transcription_facts,
    )

    class _SurrogateStub(_StubAPIServer):
        model = None
        max_concurrent_requests = None

        def submit_request(self, *, end_input=True, file_streams=None, raw_inputs=None, **kwargs):
            return super().submit_request(**kwargs)

        async def collect_results(self, request_id, raw_request=None):
            return [_Chunk("text", b"ok")]

        def release_request(self, request_id):
            pass

    # 1. OpenAI JSON routes reject "\ud800" with 400 invalid_request_error before submit.
    json_cases = [
        ("bagel", "/v1/chat/completions", b'{"model":"bagel","messages":[{"role":"user","content":"\\ud800"}]}'),
        ("orpheus", "/v1/audio/speech", b'{"model":"orpheus","input":"\\ud800","voice":"tara"}'),
        ("cosmos3", "/v1/images/generations", b'{"model":"cosmos3","prompt":"\\ud800"}'),
        ("cosmos3", "/v1/videos/generations", b'{"model":"cosmos3","prompt":"\\ud800"}'),
    ]
    for model, path, payload in json_cases:
        stub = _SurrogateStub()
        with _model_stack(model, stub) as (port, _upload):
            code, body = _post_raw(port, path, payload)
        assert code == 400, (path, code, body)
        assert body["error"]["type"] == "invalid_request_error", (path, body)
        assert body["error"]["code"] == 400, (path, body)
        assert body["error"]["message"], (path, body)
        assert stub.submitted == [], (path, stub.submitted)

    # 2. /generate with lone surrogate model_kwargs + file upload -> 400, no submit, clean upload_dir.
    stub = _SurrogateStub()
    with _model_stack("qwen3_omni", stub) as (port, upload_dir):
        body_bytes, ctype = _multipart(
            {"text": "hi", "model_kwargs": '{"ref_text":"\\ud800"}'},
            [("a.png", b"\x89PNG-a")],
        )
        code, body = _post_raw(port, "/generate", body_bytes, content_type=ctype)
        assert code == 400, (code, body)
        assert stub.submitted == []
        assert list(Path(upload_dir).iterdir()) == []

    # 3. Multipart /v1/audio/transcriptions and /v1/images/edits keep literal text passthrough.
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 8000)
    wav_bytes = wav_buf.getvalue()

    literal_surrogate = '"\\ud800"'
    stub = _SurrogateStub()
    tx_env = {TRANSCRIPTION_ENV: json.dumps(transcription_facts(stub, ADAPTER_REGISTRY["whisper_large"]))}
    with _model_stack("whisper_large", stub, env=tx_env) as (port, _upload):
        boundary = "----mstartxsurrogate"
        tx_body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper_large\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="instructions"\r\n\r\n{literal_surrogate}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes + f"\r\n--{boundary}--\r\n".encode()
        code, body = _post_raw(
            port, "/v1/audio/transcriptions", tx_body, content_type=f"multipart/form-data; boundary={boundary}",
        )
        assert code == 200, (code, body)
        assert stub.submitted[-1]["mk"]["instructions"] == literal_surrogate

    stub = _SurrogateStub()
    with _model_stack("bagel", stub) as (port, _upload):
        boundary = "----mstarimgsurrogate"
        ed_body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nmake it neon\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="instructions"\r\n\r\n{literal_surrogate}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="in.png"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode() + b"\x89PNGinput\r\n" + f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/images/edits",
            data=ed_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            assert r.status == 200
        assert stub.submitted[-1]["mk"]["instructions"] == literal_surrogate

    # 4. WS /generate/ws and /v1/realtime?intent=transcription return error and stay usable.
    stub = _SurrogateStub()
    with _model_stack("qwen3_omni", stub) as (port, _upload):
        with websockets.sync.client.connect(f"ws://127.0.0.1:{port}/generate/ws") as ws:
            ws.send('{"text":"\\ud800","request_id":"bad"}')
            err_frame = json.loads(ws.recv(timeout=15))
            assert "error" in err_frame, err_frame
            ws.send('{"text":"hello","request_id":"good","output_modalities":["text"]}')
            replies = []
            while True:
                msg = json.loads(ws.recv(timeout=15))
                replies.append(msg)
                if msg.get("finish"):
                    break
            assert replies[-1] == {"request_id": "good", "finish": True}
            assert [s["rid"] for s in stub.submitted] == ["good"]

    stub = _SurrogateStub()
    rt_dir = tempfile.mkdtemp(prefix="mstar_rf_rt_")
    rt_env = {
        TRANSCRIPTION_ENV: json.dumps(transcription_facts(stub, ADAPTER_REGISTRY["qwen3_asr"])),
        REALTIME_ENV: json.dumps(realtime_facts(stub, ADAPTER_REGISTRY["qwen3_asr"], rt_dir)),
    }
    with _model_stack("qwen3_asr", stub, env=rt_env) as (port, _upload):
        with websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription") as ws:
            created = json.loads(ws.recv(timeout=15))
            assert created["type"] == "transcription_session.created", created
            ws.send('{"type":"transcription_session.update","session":{"prompt":"\\ud800"}}')
            err_ev = json.loads(ws.recv(timeout=15))
            assert err_ev["type"] == "error", err_ev
            ws.send('{"type":"transcription_session.update","session":{"prompt":"ok"}}')
            updated = json.loads(ws.recv(timeout=15))
            assert updated["type"] == "transcription_session.updated", updated
