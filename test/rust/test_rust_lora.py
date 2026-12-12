"""LoRA on ``mstar-server``: ``/v1/models`` lists the served adapters, and a
request's ``model`` field (or its ``lora_adapter`` kwarg) selects the adapter it
runs under, or is refused per ``ServedModels.select``. ``mstar-server`` resolves
the selection itself (``served_models.rs``) and submits the adapter as a
``lora_adapter`` kwarg; these tests check the HTTP responses and compare what
``mstar-server`` submitted against ``ServedModels.select``."""
import json
import urllib.error
import urllib.request

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _Chunk, _model_stack, _StubAPIServer
from test_rust_openai_adapters import _model_of

from mstar.api_server.rust_frontend import SERVED_MODELS_ENV, served_models_json
from mstar.api_server.served_models import ServedModels

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

MODEL = "qwen3_5_0.8b"
# each adapter's weights digest, which submit_request adds to the kwargs
DIGESTS = {"sql": b"\x01" * 32, "chat": b"\x02" * 32}
SERVED = ServedModels(base=[MODEL, "Qwen/Qwen3.5-0.8B"], digests=DIGESTS, lora=True)


class _Rust(_StubAPIServer):
    async def iter_result_chunks(self, request_id):
        for c in (_Chunk("text", b"ok"), _Chunk("image", b"png"), _Chunk("video", b"mp4"), _Chunk("audio", b"\0\0")):
            yield c


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _select_case(fields: dict, served: ServedModels) -> tuple[tuple[dict, bytes] | None, str | None]:
    """What pure-Python ``ServedModels.select`` settles (or refuses with) for ``fields``."""
    mk = {"lora_adapter": fields["lora_adapter"]} if "lora_adapter" in fields else {}
    try:
        kwargs, root = served.select(fields.get("model"), mk)
        return (kwargs or {}, root), None
    except ValueError as e:
        return None, str(e)


def _rust_resolved(rust_kwargs: dict | None, served: ServedModels) -> tuple[dict, bytes]:
    """The engine kwargs and prefix root for mstar-server's submit, which carries no ``model``."""
    kwargs, root = served.select(None, rust_kwargs)
    return kwargs or {}, root


def test_v1_models_lists_the_adapters_beside_the_base_model():
    with _model_stack(MODEL, _Rust(), env={SERVED_MODELS_ENV: served_models_json(SERVED)}) as (port, _upload):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
            got = json.loads(r.read())
    assert got["object"] == "list"
    assert all(isinstance(c["created"], int) for c in got["data"])
    cards = [{k: v for k, v in c.items() if k != "created"} for c in got["data"]]
    assert cards == [
        {"id": MODEL, "object": "model", "owned_by": "mstar"},
        {"id": "sql", "object": "model", "owned_by": "mstar", "parent": MODEL},
        {"id": "chat", "object": "model", "owned_by": "mstar", "parent": MODEL},
    ]


CHATS = {
    "adapter": {"model": "sql"},
    "base-name": {"model": MODEL},
    "repo-name": {"model": "Qwen/Qwen3.5-0.8B"},
    "no-model": {},
    "unknown": {"model": "nope"},
    "kwarg": {"lora_adapter": "chat"},
    "kwarg-agrees": {"model": "chat", "lora_adapter": "chat"},
    "kwarg-disagrees": {"model": "sql", "lora_adapter": "chat"},
    "kwarg-unknown": {"lora_adapter": "nope"},
    # quoted as sent: a name is not a server path, whatever it looks like
    "unknown-path": {"model": "/srv/adapters/my-adapter"},
    "kwarg-unknown-path": {"lora_adapter": "/srv/adapters/my-adapter"},
}


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("case", sorted(CHATS))
def test_a_chat_runs_under_the_adapter_its_model_names(case, stream):
    """The selected adapter in the submit, the exact refusal on invalid input,
    and the response naming the adapter that served it."""
    fields = CHATS[case]
    want, want_error = _select_case(fields, SERVED)
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": stream, **fields}
    stub = _Rust()
    with _model_stack(MODEL, stub, env={SERVED_MODELS_ENV: served_models_json(SERVED)}) as (port, _upload):
        status, data = _post(port, "/v1/chat/completions", body)
    if want_error is not None:
        assert status == 400
        error = json.loads(data)["error"]
        assert error == {"message": want_error, "type": "invalid_request_error", "code": 400}
        if case.endswith("-path"):
            assert "'/srv/adapters/my-adapter'" in error["message"]
        assert stub.submitted == []
        return
    assert status == 200, data
    (sub,) = stub.submitted
    assert _rust_resolved(sub["mk"], SERVED) == want
    want_model = want[0].get("lora_adapter") or MODEL
    if stream:
        models = {json.loads(line[6:])["model"] for line in data.decode().splitlines()
                  if line.startswith("data: {")}
    else:
        models = {json.loads(data)["model"]}
    assert models == {want_model}


@pytest.mark.parametrize("route,body,cls", [
    ("/v1/audio/speech", {"input": "Hi."}, "Qwen3TTSAdapter"),
    ("/v1/images/generations", {"prompt": "a cat"}, "DiffusionImageAdapter"),
    ("/v1/videos/generations", {"prompt": "a cat"}, "Wan22Adapter"),
], ids=["speech", "images", "videos"])
@pytest.mark.parametrize("case", ["adapter", "unknown", "kwarg", "kwarg-disagrees", "no-model"])
def test_speech_images_and_videos_run_under_the_adapter_too(route, body, cls, case):
    model = _model_of(cls)
    served = ServedModels(base=[model], digests=DIGESTS, lora=True)
    fields = CHATS[case]
    want, want_error = _select_case(fields, served)
    body = {**body, **fields}
    stub = _Rust()
    with _model_stack(model, stub, env={SERVED_MODELS_ENV: served_models_json(served)}) as (port, _upload):
        status, data = _post(port, route, body)
    if want_error is not None:
        assert status == 400
        assert json.loads(data)["error"] == {"message": want_error, "type": "invalid_request_error", "code": 400}
        assert stub.submitted == []
        return
    assert status == 200, data
    (sub,) = stub.submitted
    assert _rust_resolved(sub["mk"], served) == want


# A 1x1 PNG, the edit's input image.
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360f8cfc0f01f0005000201e7a5b6"
    "2a0000000049454e44ae426082")


def _edit_form(fields: dict) -> tuple[bytes, str]:
    boundary = "----mstarlora"
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    )
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="in.png"\r\n'
             "Content-Type: image/png\r\n\r\n").encode() + PNG + b"\r\n"
    return body + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


@pytest.mark.parametrize("case", ["adapter", "unknown", "kwarg", "kwarg-disagrees", "no-model"])
def test_an_image_edit_runs_under_the_adapter_its_form_names(case):
    """``/v1/images/edits`` reads ``model`` from a form field, not JSON."""
    model = _model_of("DiffusionImageAdapter")
    served = ServedModels(base=[model], digests=DIGESTS, lora=True)
    fields = CHATS[case]
    want, want_error = _select_case(fields, served)
    body, ctype = _edit_form({"prompt": "make it blue", **fields})
    stub = _Rust()
    with _model_stack(model, stub, env={SERVED_MODELS_ENV: served_models_json(served)}) as (port, _upload):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/images/edits", data=body,
                                     headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                status, data = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, data = e.code, e.read()
    if want_error is not None:
        assert status == 400
        assert json.loads(data)["error"] == {"message": want_error, "type": "invalid_request_error", "code": 400}
        assert stub.submitted == []
        return
    assert status == 200, data
    (sub,) = stub.submitted
    assert _rust_resolved(sub["mk"], served) == want
