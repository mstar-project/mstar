"""Error text that reaches a client names no server path, user name or process
id (#592). A ValueError or TypeError raised on purpose keeps its message with
paths cut to base names; anything else becomes an error id, and the server log
carries the full error and traceback under that id."""

import asyncio
import getpass
import os
import re
from types import SimpleNamespace

import pytest
from PIL import Image
from test_output_failure_teardown import _Model, _TensorManager, _thread

from mstar.api_server.rust_frontend import RustFrontendBridge
from mstar.engine.engine import ExecutingBatch
from mstar.testing_utils.worker import make_scheduler, make_worker
from mstar.utils.ipc_format import ConductorMessageType
from mstar.worker.micro_scheduler import CHAIN_LANE

USER = getpass.getuser()
ERROR_ID = re.compile(r"error id ([0-9a-f]{12})\)")


def _assert_clean(text: str) -> None:
    for leak in ("/tmp", "/dev/shm", "/home", "mstar_arena", "mstar_uploads", USER):
        assert leak not in text, f"{leak!r} reaches the client: {text!r}"


def _error_id(text: str) -> str:
    (error_id,) = ERROR_ID.findall(text)
    return error_id


def _logged(caplog, error_id: str):
    """The one log record for ``error_id``, with the traceback attached."""
    (record,) = [r for r in caplog.records if f"[error id {error_id}]" in r.getMessage()]
    assert record.exc_info is not None
    return record


def _upload(tmp_path, name: str) -> str:
    """An upload under a per-user upload dir, as a deployment may set it."""
    upload_dir = tmp_path / f"mstar_uploads_{USER}"
    upload_dir.mkdir()
    path = upload_dir / name
    path.write_bytes(b"not a picture")
    return str(path)


def _data_worker():
    """A data worker with r1 in flight."""
    return _thread(_Model(), _TensorManager())


def test_a_decoder_failure_on_an_upload_reaches_the_client_as_an_error_id(tmp_path, caplog):
    path = _upload(tmp_path, "3f2a9c_photo.png")
    wt = _data_worker()
    with pytest.raises(OSError) as raised:
        Image.open(path)
    assert path in str(raised.value)  # the decoder names the upload
    wt._fail_request("r1", raised.value, "preprocessing", abort=False, intake=True)

    chunk = wt.out_queue.get_nowait()
    text = chunk.data.decode()
    _assert_clean(text)
    assert text.startswith("preprocessing failed: internal error (error id ")
    assert chunk.metadata["status"] == 500
    assert path in _logged(caplog, _error_id(text)).getMessage()


def test_a_deliberate_decoder_refusal_keeps_its_message_without_the_path(tmp_path, caplog):
    path = _upload(tmp_path, "3f2a9c_clip.mp4")
    wt = _data_worker()
    wt._fail_request(
        "r1", ValueError(f"no video frames decoded from {path}"), "preprocessing", abort=False, intake=True,
    )

    chunk = wt.out_queue.get_nowait()
    text = chunk.data.decode()
    _assert_clean(text)
    assert text == "preprocessing failed: ValueError: no video frames decoded from 3f2a9c_clip.mp4"
    assert chunk.metadata["status"] == 400
    assert any(path in r.getMessage() for r in caplog.records)


def _failed_at_intake(exc: Exception):
    """The error chunk the data worker answers a request with when ``exc`` stops its intake, and the requests whose
    state it dropped, through the failed-intake path without its thread."""
    import queue

    from mstar.api_server.data_worker import PreprocessWorkerThread

    class _Intake:
        _input_failed = PreprocessWorkerThread._input_failed
        _fail_request = PreprocessWorkerThread._fail_request
        upload_dir = None

        def __init__(self):
            self.out_queue, self.dropped = queue.Queue(), []

        def _cleanup_request_state(self, request_id, force):
            self.dropped.append(request_id)

        def _removed(self, request_id):
            pass

    wt = _Intake()
    wt._input_failed(SimpleNamespace(request_id="r1", file_paths=None), None, exc)
    return wt.out_queue.get_nowait(), wt.dropped


def test_a_prompt_past_the_models_limit_is_a_clean_400_logged_in_one_line(caplog):
    """The GLMs refuse a prompt past their limit in ``process_prompt``, in the data worker, with a
    `PromptTooLongError`: the client reads the refusal as it was raised, and the server logs one INFO line, with no
    traceback, as nothing failed there."""
    from mstar.model.base import PromptTooLongError

    caplog.set_level("INFO")
    refusal = "prompt is 70000 tokens; GLM-5.3 is served with at most 65536"
    chunk, dropped = _failed_at_intake(PromptTooLongError(refusal))

    assert (chunk.data.decode(), chunk.metadata["status"], dropped) == (refusal, 400, ["r1"])
    (record,) = [r for r in caplog.records if refusal in r.getMessage()]
    assert (record.levelname, record.exc_info) == ("INFO", None)


def test_a_bug_that_raises_a_value_error_at_intake_keeps_its_error_line_and_traceback(caplog):
    """Only the refusal type is logged as a refusal. A bug in ``process_prompt`` raises a ValueError too, here an
    unpacking of the wrong length, and its ERROR line and traceback are how it is found."""

    def process_prompt(parts):
        prompt, kwargs = parts
        return prompt, kwargs

    caplog.set_level("DEBUG")
    with pytest.raises(ValueError) as raised:
        process_prompt(("hi", {}, None))
    chunk, dropped = _failed_at_intake(raised.value)

    text = chunk.data.decode()
    assert text.startswith("preprocessing failed: ValueError: too many values to unpack")
    assert (chunk.metadata["status"], dropped) == (400, ["r1"])
    (record,) = [r for r in caplog.records if "too many values to unpack" in r.getMessage()]
    assert record.levelname == "ERROR"
    assert record.exc_info[1] is raised.value and record.exc_info[2] is not None


def test_an_arena_io_error_reaches_the_client_as_an_error_id(caplog):
    segment = f"/dev/shm/mstar_arena_worker_0_{os.getpid()}_9c1e.seg3"
    wt = _data_worker()
    wt._fail_request("r1", OSError(f"io on {segment}: Bad address"), "audio output transfer", count=2)

    texts = [wt.out_queue.get_nowait().data.decode() for _ in range(2)]
    for text in texts:
        _assert_clean(text)
    assert texts[0] == texts[1]
    assert segment in _logged(caplog, _error_id(texts[0])).getMessage()
    # the scrubbed error still stops the request's walk, once
    assert wt.communicator.to_conductor() == [
        (ConductorMessageType.ABORT_REQUEST, "r1"),
        (ConductorMessageType.READS_DONE, "r1"),
    ]


def _worker(rids=("r1",)):
    sent = []
    request_state = SimpleNamespace(per_request_info={rid: object() for rid in rids})
    runtime = SimpleNamespace(get_rid_string=lambda h: h, set_in_flight=lambda *args: None)
    scheduler = make_scheduler(request_state=request_state, graph_runtime=runtime)
    w = make_worker(
        communicator=SimpleNamespace(send=lambda entity, msg: sent.append(msg)),
        request_state=request_state, graph_runtime=runtime,
        scheduler=scheduler, admission=scheduler.admission, lockstep=scheduler.lockstep,
    )
    w.sent = sent
    for rid in rids:
        w.lifecycle.add(rid, rid)
    w.pipeline._hold_rows(CHAIN_LANE, rids)
    return w


def test_a_worker_exception_reaches_the_client_as_an_error_id(tmp_path, caplog):
    tensor_file = f"{tmp_path}/mstar_tensors_{USER}/r1_audio.pt"
    w = _worker()
    w.pipeline._handle_error(FileNotFoundError(f"cannot open {tensor_file}"), (None, None), None)

    (message,) = w.sent
    text = message.body.errors["r1"]
    _assert_clean(text)
    assert text.startswith("Error in worker: internal error (error id ")
    assert tensor_file in _logged(caplog, _error_id(text)).getMessage()


def test_a_per_request_stage_failure_reaches_the_client_as_an_error_id(tmp_path, caplog):
    batch = SimpleNamespace(failed_requests={}, node_name="talker", graph_walk="decode")
    ExecutingBatch.register_failure(batch, 7, RuntimeError(f"bad weights at {tmp_path}"))
    ExecutingBatch.register_failure(batch, 8, ValueError(f"no frames in {tmp_path}/a_b.wav"))

    _assert_clean(batch.failed_requests[7])
    assert str(tmp_path) in _logged(caplog, _error_id(batch.failed_requests[7])).getMessage()
    assert batch.failed_requests[8] == "ValueError: no frames in a_b.wav"


class _FailingServer:
    takes_stream_input = False

    def __init__(self, exc, upload_dir=None):
        self.exc = exc
        self.upload_dir = upload_dir

    async def wait_for_request_id(self, request_id):
        return None

    def submission_key(self, request_id):
        return request_id

    def abort_submission(self, key):
        pass

    def submit_request(self, **kwargs):
        raise self.exc

    async def iter_result_chunks(self, rid):
        raise self.exc
        yield


def _bridge(server) -> RustFrontendBridge:
    """A Rust frontend bridge that records what it sends."""
    bridge = RustFrontendBridge.__new__(RustFrontendBridge)
    bridge.sent = []
    bridge._send = bridge.sent.append
    bridge._keys = {}
    bridge.server = server
    return bridge


def test_a_refusal_reaches_the_client_without_its_directory():
    server = _FailingServer(ValueError("cannot read /tmp/x/a.wav"))
    bridge = _bridge(server)
    bridge._submit({"rid": "r1", "text": "hi"})
    [message] = bridge.sent
    assert message["metadata"] == {"status": 400, "refused": True}
    assert message["data"].decode() == "cannot read a.wav"


def test_the_rust_frontend_bridge_answers_with_an_error_id(tmp_path, caplog):
    tensor_file = f"{tmp_path}/mstar_tensors_{USER}/r1.pt"
    bridge = _bridge(_FailingServer(FileNotFoundError(f"cannot open {tensor_file}")))

    bridge._submit({"rid": "r1", "text": "hi"})
    asyncio.run(bridge._relay("r2", None, bridge.server.iter_result_chunks("r2")))

    assert [m["rid"] for m in bridge.sent] == ["r1", "r2"]
    submitted, relayed = bridge.sent
    # a failed submit is a refusal (no request ever had the id); a failed relay a bare err, a 500
    assert (submitted["t"], submitted["modality"], submitted["metadata"]) == (
        "chunk", "error", {"status": 500, "refused": True})
    assert relayed["t"] == "err"
    for text in (submitted["data"].decode(), relayed["msg"]):
        _assert_clean(text)
        assert tensor_file in _logged(caplog, _error_id(text)).getMessage()


def test_the_rust_frontend_bridge_logs_a_type_error_s_traceback(caplog):
    """Still a 400, but maybe a bug in the bridge, so it keeps its stack, as on the router."""
    bridge = _bridge(_FailingServer(TypeError("PromptPart.__init__() got an unexpected keyword argument 'x'")))

    bridge._submit({"rid": "r1", "text": "hi"})

    [message] = bridge.sent
    assert message["metadata"] == {"status": 400, "refused": True}
    [record] = [r for r in caplog.records if "submit r1" in r.getMessage()]
    assert record.exc_info is not None, "a TypeError from submit logged no traceback"


@pytest.mark.parametrize("raw,scrubbed", [
    ("Error opening '/tmp/up_alice/9f_a.wav': Format not recognised.",
     "Error opening '9f_a.wav': Format not recognised."),
    ("io on /dev/shm/mstar_arena_w_41_t.seg2: Bad address", "io on mstar_arena_w_41_t.seg2: Bad address"),
    ("cannot read file:///home/alice/x.png", "cannot read x.png"),
    ("not a file: /home/alice/", "not a file: <path>"),
    ("Error opening '/tmp/uploads (alice)/7_bad.wav': Format not recognised.",
     "Error opening '7_bad.wav': Format not recognised."),
    ('[Errno 2] No such file or directory: "/srv/my uploads/[alice]/x.pt"',
     '[Errno 2] No such file or directory: "x.pt"'),
    ("fetch https://example.com/a/b.png failed", "fetch https://example.com/a/b.png failed"),
    ("expected 3/4 of shape (2, 3)/2 and/or ./rel/path", "expected 3/4 of shape (2, 3)/2 and/or ./rel/path"),
])
def test_scrub_paths_cuts_absolute_paths_to_base_names(raw, scrubbed):
    from mstar.utils.client_errors import scrub_paths

    assert scrub_paths(raw) == scrubbed


def test_a_failed_kv_retrieve_reaches_the_client_without_its_path(caplog):
    from concurrent.futures import Future

    from mstar.engine.resources.kv.arena import new_page_arena
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.engine.resources.kv.stream import CacheStream

    snapshot = "/srv/private/alice/kv-worker-12345.pt"
    future = Future()
    future.set_exception(FileNotFoundError(2, "No such file or directory", snapshot))
    stream = CacheStream(page_indices=new_page_arena(1).new_stream(), read_pending=True, read_future=future)
    manager = SimpleNamespace(_streams={"r1": {"main": stream}})
    with caplog.at_level("ERROR"):
        reasons = [KVManager._check_ready(manager, "r1", "main") for _ in range(2)]
    assert [ready for ready, _ in reasons] == [False, False]
    messages = {reason.message for _, reason in reasons}
    (message,) = messages
    _assert_clean(message)
    assert "/srv" not in message and "alice" not in message
    assert snapshot in _logged(caplog, _error_id(message)).getMessage()
