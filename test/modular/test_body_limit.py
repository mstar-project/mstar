"""MSTAR_MAX_BODY_MB in the Python frontend: a body over the limit gets a 413,
declared (Content-Length) or not (chunked), on every route (no GPU)."""

import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

MIB = 2**20


@pytest.fixture
def server(monkeypatch):
    """The real app's middleware stack, built with a 1 MiB limit."""
    from mstar.api_server import entrypoint

    monkeypatch.setenv("MSTAR_MAX_BODY_MB", "1")
    monkeypatch.setattr(entrypoint, "api_server", types.SimpleNamespace(model_name="bagel"))
    return TestClient(entrypoint.app.build_middleware_stack())


def _chunks(total: int, size: int = 64 * 1024):
    sent = 0
    while sent < total:
        n = min(size, total - sent)
        sent += n
        yield b"x" * n


def test_generate_upload_over_limit_is_413(server):
    r = server.post("/generate", files={"files": ("a.wav", b"x" * (2 * MIB))})
    assert r.status_code == 413
    assert "1 MiB" in r.json()["detail"] and "MSTAR_MAX_BODY_MB" in r.json()["detail"]


def test_openai_json_over_limit_is_413_envelope(server):
    big = "a" * (2 * MIB)
    r = server.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": big}]})
    assert r.status_code == 413
    err = r.json()["error"]
    assert err["code"] == 413 and err["type"] == "invalid_request_error"
    assert "MSTAR_MAX_BODY_MB" in err["message"]


def test_anthropic_routes_over_limit_are_413_in_anthropic_shape(server, monkeypatch):
    """Anthropic's routes answer the 413 in the shape they answer every other refusal in,
    as mstar-server does (test_rust_messages.py); the Responses route keeps OpenAI's."""
    from mstar.api_server import entrypoint

    want = {"type": "error", "error": {
        "type": "request_too_large", "message": "request body is larger than the 1 MiB limit (MSTAR_MAX_BODY_MB)"}}
    big = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "a" * (2 * MIB)}]}
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        r = server.post(path, json=big)
        assert (r.status_code, r.json()) == (413, want), path
    # chunked: refused as the route reads it, which a model that serves the route does
    monkeypatch.setattr(entrypoint, "api_server", types.SimpleNamespace(model_name="glm52"))
    r = server.post("/v1/messages", content=_chunks(2 * MIB), headers={"content-type": "application/json"})
    assert "content-length" not in r.request.headers
    assert (r.status_code, r.json()) == (413, want)
    r = server.post("/v1/responses", json={"model": "m", "input": "a" * (2 * MIB)})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == 413 and r.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens", "/v1/responses"])
def test_an_agent_routes_chunked_body_over_the_limit_is_413_whatever_the_model_serves(server, path):
    """The route reads the body before it asks the model whether it serves the
    route, so a chunked body past the limit is its 413 here (bagel serves none),
    as on mstar-server (test_rust_messages.py), not a 404 with the body unread."""
    r = server.post(path, content=_chunks(2 * MIB), headers={"content-type": "application/json"})
    assert "content-length" not in r.request.headers
    assert r.status_code == 413 and "MSTAR_MAX_BODY_MB" in r.text


def test_chunked_body_over_limit_is_413(server):
    # no Content-Length: refused while the app reads it, and the 413 replaces
    # whatever the route made of its failed read
    r = server.post(
        "/generate",
        content=_chunks(2 * MIB),
        headers={"content-type": "multipart/form-data; boundary=b"},
    )
    assert "content-length" not in r.request.headers
    assert r.status_code == 413
    r = server.post(
        "/v1/images/edits",
        content=_chunks(2 * MIB),
        headers={"content-type": "multipart/form-data; boundary=b"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == 413


@pytest.mark.parametrize("declared", [False, True], ids=["chunked", "content-length"])
@pytest.mark.parametrize("expect", [None, b"100-continue", b"100-Continue"], ids=["plain", "expect", "expect-cased"])
def test_a_refused_body_is_read_to_its_end_before_the_413_unless_its_client_waits_for_100_continue(declared, expect):
    """The 413 closes the connection, and closed with request bytes unread it is reset: a client still sending its
    body got a broken pipe in place of the 413. Drained, the connection closes clean (mstar-server's
    ``drain_refused_body``, test_rust_messages.py over a socket). A client that sent ``Expect: 100-continue``, as
    curl does with a body over 1 MiB or a chunked one, holds its body until asked for it and reads an answer that
    comes first, so nothing more is read: a declared body is never asked for, and a chunked one is left where it
    passed the limit."""
    import asyncio

    from mstar.api_server.body_limit import BodyLimitMiddleware

    async def route(scope, receive, send):
        while (await receive()).get("more_body"):
            pass

    body = [{"type": "http.request", "body": b"x" * MIB, "more_body": i < 3} for i in range(4)]
    events = []

    async def receive():
        events.append("read")
        return body.pop(0)

    async def send(message):
        events.append(message.get("status", message["type"]))

    headers = [(b"content-length", str(4 * MIB).encode())] if declared else []
    if expect is not None:
        headers.append((b"expect", expect))
    scope = {"type": "http", "path": "/v1/chat/completions", "headers": headers}
    asyncio.run(BodyLimitMiddleware(route, max_bytes=MIB)(scope, receive, send))
    if expect is None:
        reads = 4
    else:
        reads = 0 if declared else 2  # the route's own reads, the second of which passes the limit
    assert events == ["read"] * reads + [413, "http.response.body"]


def test_body_under_limit_reaches_the_route(server):
    r = server.post("/generate", data={"model_kwargs": "{"})
    assert r.status_code == 400
    assert r.json() == {"detail": "model_kwargs must be valid JSON"}
    r = server.post("/generate", content=_chunks(MIB // 2), headers={"content-type": "application/octet-stream"})
    assert r.status_code != 413


def test_entrypoint_installs_limit_inside_cors():
    from mstar.api_server import entrypoint
    from mstar.api_server.body_limit import BodyLimitMiddleware

    names = [m.cls.__name__ for m in entrypoint.app.user_middleware]
    assert BodyLimitMiddleware.__name__ in names
    # user_middleware[0] is outermost: CORS must wrap the 413
    assert names.index("CORSMiddleware") < names.index(BodyLimitMiddleware.__name__)


@pytest.mark.parametrize(
    "raw, mb",
    [(None, 128), ("", 128), ("16", 16), (" 16 ", 16), ("0", 0), ("abc", 128), ("1.5", 128), ("-1", 128)],
)
def test_max_body_bytes_parses_like_the_rust_frontend(monkeypatch, raw, mb):
    from mstar.api_server.body_limit import max_body_bytes

    if raw is None:
        monkeypatch.delenv("MSTAR_MAX_BODY_MB", raising=False)
    else:
        monkeypatch.setenv("MSTAR_MAX_BODY_MB", raw)
    assert max_body_bytes() == mb * MIB


def test_transcriptions_keep_their_file_cap_and_root_path_is_stripped():
    from mstar.api_server.body_limit import TRANSCRIPTIONS_MAX_UPLOAD_BYTES, BodyLimitMiddleware

    mw = BodyLimitMiddleware(app=None, max_bytes=MIB)
    assert mw._limit_for("/v1/audio/transcriptions") > TRANSCRIPTIONS_MAX_UPLOAD_BYTES
    assert mw._limit_for("/v1/chat/completions") == MIB
    big = BodyLimitMiddleware(app=None, max_bytes=2 * TRANSCRIPTIONS_MAX_UPLOAD_BYTES)
    assert big._limit_for("/v1/audio/transcriptions") == 2 * TRANSCRIPTIONS_MAX_UPLOAD_BYTES


def test_root_path_prefix_is_matched(monkeypatch):
    from mstar.api_server.body_limit import BodyLimitMiddleware

    seen = {}

    async def app(scope, receive, send):
        seen["called"] = True

    mw = BodyLimitMiddleware(app, max_bytes=MIB)
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    import asyncio

    big = str(2 * MIB).encode()
    scope = {"type": "http", "path": "/proj/job/v1/audio/transcriptions", "root_path": "/proj/job",
             "headers": [(b"content-length", big)]}
    asyncio.run(mw(scope, receive, send))
    assert seen.get("called") and not sent
    scope = {"type": "http", "path": "/proj/job/v1/chat/completions", "root_path": "/proj/job",
             "headers": [(b"content-length", big)]}
    asyncio.run(mw(scope, receive, send))
    assert sent[0]["status"] == 413
    # "/v" is not a whole-segment prefix of "/v1/...": the route keeps its own cap
    seen.clear()
    rejected = len(sent)
    for root in ("/v", "/proj/job/"):
        path = "/v1/audio/transcriptions" if root == "/v" else "/proj/job/v1/audio/transcriptions"
        scope = {"type": "http", "path": path, "root_path": root, "headers": [(b"content-length", big)]}
        asyncio.run(mw(scope, receive, send))
        assert seen.pop("called", False) and len(sent) == rejected, root


def test_streamed_chunks_are_forwarded_as_the_app_sends_them():
    """A streamed response (SSE, /generate's chunk stream) is not held back:
    each message reaches the server before the app's send returns, and a
    disconnect still reaches the app once the body is read."""
    import asyncio

    from mstar.api_server.body_limit import BodyLimitMiddleware

    sent = []
    seen_by_app = []

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        for i in range(3):
            message = {"type": "http.response.body", "body": b"c%d" % i, "more_body": True}
            await send(message)
            seen_by_app.append(sent[-1] is message)
        seen_by_app.append((await receive())["type"])

    inbox = [{"type": "http.request", "body": b"{}", "more_body": False}, {"type": "http.disconnect"}]

    async def receive():
        return inbox.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": "/v1/chat/completions", "headers": [(b"content-length", b"2")]}
    asyncio.run(BodyLimitMiddleware(app, max_bytes=MIB)(scope, receive, send))
    assert seen_by_app == [True, True, True, "http.disconnect"]
    assert [m.get("body") for m in sent[1:]] == [b"c0", b"c1", b"c2"]


def test_images_edits_names_its_upload_limit(monkeypatch):
    # the route checks the file itself too, so the limit holds when the router
    # is mounted without the entrypoint's middleware
    import mstar.api_server

    fake_ep = types.ModuleType("mstar.api_server.entrypoint")
    fake_ep.api_server = types.SimpleNamespace(model_name="bagel")
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", fake_ep)
    monkeypatch.setattr(mstar.api_server, "entrypoint", fake_ep, raising=False)
    monkeypatch.setenv("MSTAR_MAX_BODY_MB", "1")
    from mstar.api_server.openai.router import router

    app = FastAPI()
    app.include_router(router)
    r = TestClient(app).post(
        "/v1/images/edits", files={"image": ("a.png", b"x" * (MIB + 1))}, data={"prompt": "p"}
    )
    assert r.status_code == 413
    assert r.json()["error"]["message"] == "images/edits accepts files up to 1 MiB (MSTAR_MAX_BODY_MB)"
