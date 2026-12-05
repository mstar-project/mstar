"""Sentence chunking on ``/v1/audio/speech``: the splitter and the ordered sub-requests.

The router is mounted on a FastAPI app with a stubbed APIServer (as in
``test_openai_router.py``); every sub-request the handler submits is recorded
so ordering, ids, seeds and playback concatenation can be checked without an
engine.
"""

import asyncio
import re
import runpy
import sys
import tempfile
import types
import unicodedata
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")
pytest.importorskip("httpx")
np = pytest.importorskip("numpy")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from mstar.api_server.entrypoint import APIServer  # noqa: E402
from mstar.api_server.openai import adapters  # noqa: E402
from mstar.api_server.openai.speech_chunking import _is_mark, split_sentences  # noqa: E402
from mstar.api_server.openai.unicode_marks import MARK_RANGES, UCD_VERSION  # noqa: E402
from mstar.testing_utils.model import StubModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
MARK_TABLE = REPO_ROOT / "rust/server/src/unicode_marks.rs"
PYTHON_MARK_TABLE = REPO_ROOT / "mstar/api_server/openai/unicode_marks.py"
GENERATOR = REPO_ROOT / "scripts/gen_unicode_marks.py"

LONG_TEXT = (
    "The train to the coast leaves at seven tomorrow morning, so please pack your bag tonight. "
    "She opened the window and let the cool evening air drift into the kitchen. "
    "Our meeting has been moved to Thursday afternoon because the room is being repainted! "
    "A gentle rain fell over the harbor while the fishing boats returned one by one. "
    "Remember to water the tomatoes twice a week during the hottest part of the summer? "
    "The museum's new exhibit traces the history of printing from wooden blocks to modern presses."
)


# ---------------------------------------------------------------------------
# splitter
# ---------------------------------------------------------------------------


def test_short_text_is_one_chunk():
    assert split_sentences("Hello there. How are you?", max_chars=400) == ["Hello there. How are you?"]
    assert split_sentences("   ", max_chars=400) == []


def test_sentences_are_grouped_up_to_max_chars_and_never_cut():
    chunks = split_sentences(LONG_TEXT, max_chars=200)
    assert len(chunks) == 3
    assert all(len(c) <= 200 for c in chunks)
    assert " ".join(chunks) == " ".join(LONG_TEXT.split())
    # every chunk ends where a sentence ends
    assert all(c[-1] in ".!?" for c in chunks)


def test_cjk_terminators_and_paragraph_breaks_split():
    text = "今天天气很好。我们去公园散步吧！你觉得怎么样？\n\nSecond paragraph here."
    chunks = split_sentences(text, max_chars=9, min_chars=1)
    assert chunks[:3] == ["今天天气很好。", "我们去公园散步吧！", "你觉得怎么样？"]
    assert " ".join(chunks[3:]) == "Second paragraph here."

    paragraphs = split_sentences("First paragraph no period\n\nsecond paragraph no period", max_chars=30, min_chars=1)
    assert paragraphs == ["First paragraph no period", "second paragraph no period"]


def test_cjk_sentences_in_one_chunk_are_joined_without_a_space():
    text = "今天天气很好。我们去公园散步吧！你觉得怎么样？" * 2
    chunks = split_sentences(text, max_chars=30, min_chars=1)
    assert "".join(chunks) == text and all(" " not in c for c in chunks)
    assert split_sentences("Hi there. 你好。Bye now.", max_chars=12, min_chars=1) == ["Hi there.", "你好。Bye now."]


def test_quotes_after_terminators_stay_with_their_sentence():
    text = 'He said "Wait!" Then she left. "Really?" she asked. Yes.'
    chunks = split_sentences(text, max_chars=20, min_chars=1)
    assert chunks[0] == 'He said "Wait!"'
    assert chunks[1] == "Then she left."
    assert chunks[2] == '"Really?" she asked.'


def test_overlong_sentence_is_wrapped_at_clauses_then_spaces():
    sentence = "alpha beta gamma, delta epsilon zeta, eta theta iota, kappa lambda mu nu xi omicron"
    chunks = split_sentences(sentence, max_chars=30, min_chars=1)
    assert all(len(c) <= 30 for c in chunks)
    assert " ".join(chunks).replace(" ,", ",") == sentence
    assert chunks[0] == "alpha beta gamma,"


def test_overlong_sentence_keeps_its_numbers_whole():
    sentence = (
        "The budget for the whole program across all regional offices is $4,500,000 "
        "and the review starts at 9:45 on the third floor near the main entrance hall"
    )
    chunks = split_sentences(sentence, max_chars=60, min_chars=0)
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks) == sentence
    zh = "第一部分已经完成，第二部分正在进行，第三部分将在下个月开始，第四部分还在计划之中"
    zh_chunks = split_sentences(zh, max_chars=20, min_chars=0)
    assert len(zh_chunks) > 1 and all(len(c) <= 20 for c in zh_chunks)  # a full-width comma needs no space


def test_tiny_trailing_fragment_merges_into_previous_chunk():
    text = ("A sentence that is fairly long and goes on for a while to fill the chunk nicely. "
            "Yes.")
    chunks = split_sentences(text, max_chars=90, min_chars=24)
    assert chunks == [" ".join(text.split())]


def test_max_chars_must_be_positive():
    with pytest.raises(ValueError):
        split_sentences("a. b.", max_chars=0)


def test_an_even_cut_uses_the_checked_in_mark_set():
    """U+0897 changes category in UCD 16, but the checked-in table keeps
    the cut at the UCD 15 position on every supported interpreter."""
    text = "a" * 267 + "\u0897" + "b" * 533
    chunks = split_sentences(text, max_chars=400, min_chars=24)
    assert UCD_VERSION == "15.0.0"
    assert [len(c) for c in chunks] == [267, 267, 267]
    assert "".join(chunks) == text


def test_even_cut_uses_checked_in_marks_when_interpreter_categories_move(monkeypatch):
    original_category = unicodedata.category
    monkeypatch.setattr(
        unicodedata,
        "category",
        lambda c: "Mn" if c == "\u0897" else original_category(c),
    )
    text = "a" * 267 + "\u0897" + "b" * 533
    chunks = split_sentences(text, max_chars=400, min_chars=24)
    assert [len(c) for c in chunks] == [267, 267, 267]


def test_both_frontends_use_the_same_generated_mark_table():
    source = MARK_TABLE.read_text()
    ranges = [(int(low, 16), int(high, 16))
              for low, high in re.findall(r"\(0x([0-9a-f]+), 0x([0-9a-f]+)\)", source)]
    assert len(ranges) > 100, f"no table parsed out of {MARK_TABLE}"
    assert ranges == list(MARK_RANGES)
    assert all(high + 1 < next_low for (_, high), (next_low, _) in zip(ranges, ranges[1:], strict=False))
    generator = runpy.run_path(str(GENERATOR))
    assert source == generator["render"](ranges, UCD_VERSION)
    assert PYTHON_MARK_TABLE.read_text() == generator["render_python"](ranges, UCD_VERSION)
    if unicodedata.unidata_version == UCD_VERSION:
        assert ranges == generator["mark_ranges"]()


def test_generator_refuses_an_unintended_ucd_change(tmp_path, monkeypatch):
    generator = runpy.run_path(str(GENERATOR))
    globals_ = generator["main"].__globals__
    python_table = tmp_path / "unicode_marks.py"
    rust_table = tmp_path / "unicode_marks.rs"
    python_table.write_text('UCD_VERSION = "15.0.0"\n')
    rust_table.write_text("old Rust table\n")
    monkeypatch.setitem(globals_, "PYTHON_TABLE", python_table)
    monkeypatch.setitem(globals_, "RUST_TABLE", rust_table)
    monkeypatch.setitem(globals_, "mark_ranges", lambda: [(0x300, 0x301)])
    monkeypatch.setitem(globals_, "unicodedata", types.SimpleNamespace(unidata_version="14.0.0"))
    monkeypatch.setattr(sys, "argv", ["gen_unicode_marks.py"])

    with pytest.raises(SystemExit, match="--allow-version-change"):
        generator["main"]()
    assert python_table.read_text() == 'UCD_VERSION = "15.0.0"\n'
    assert rust_table.read_text() == "old Rust table\n"

    generator["main"](["--allow-version-change"])
    assert 'UCD_VERSION = "14.0.0"' in python_table.read_text()
    assert "Source UCD 14.0.0" in rust_table.read_text()


# ---------------------------------------------------------------------------
# handler
# ---------------------------------------------------------------------------


class _Chunk:
    def __init__(self, modality, data, metadata=None):
        self.modality = modality
        self.data = data
        self.metadata = metadata or {}


class _StubModel(StubModel):
    def get_output_sample_rate(self, modality="audio"):
        return 24000


def _pcm(*vals):
    return np.array(vals, dtype="<i2").tobytes()


class _RecordingAPI:
    """Each submitted request returns PCM that encodes its submission index."""

    open_result_stream = APIServer.open_result_stream

    def __init__(self):
        self.model_name = "orpheus"
        self.model = _StubModel()
        self.upload_dir = Path(tempfile.mkdtemp())
        self.submits: list[dict] = []
        self._chunks: dict[str, list] = {}
        self.released: list[str] = []
        self.read_to_end: set[str] = set()

    def submit_request(self, **kw):
        index = len(self.submits)
        self.submits.append(kw)
        self._chunks[kw["request_id"]] = [_Chunk("audio", _pcm(index, index), {"sample_rate": 24000})]
        return kw["request_id"]

    async def collect_results(self, request_id, raw_request=None):
        return self._chunks[request_id]

    async def iter_result_chunks(self, request_id):
        for c in self._chunks[request_id]:
            yield c
        self.read_to_end.add(request_id)

    def release_request(self, request_id):
        self.released.append(request_id)

    def fail(self, index, status=400):
        """Make the ``index``-th submitted piece end with an error chunk."""
        submit = self.submit_request

        def failing_submit(**kw):
            request_id = submit(**kw)
            if len(self.submits) - 1 == index:
                self._chunks[request_id] = [_Chunk("error", b"piece failed", {"status": status})]
            return request_id

        self.submit_request = failing_submit


@pytest.fixture
def client_and_stub(monkeypatch):
    import mstar.api_server

    fake_ep = types.ModuleType("mstar.api_server.entrypoint")
    stub = _RecordingAPI()
    fake_ep.api_server = stub
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", fake_ep)
    monkeypatch.setattr(mstar.api_server, "entrypoint", fake_ep, raising=False)
    # Opt the Orpheus adapter into chunking for texts of 100+ characters.
    monkeypatch.setattr(adapters.OrpheusAdapter, "speech_chunk_min_chars", 100)
    monkeypatch.setattr(adapters.OrpheusAdapter, "speech_chunk_max_chars", 200)

    from mstar.api_server.openai.router import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app), stub


def _wav_pcm(content: bytes) -> bytes:
    return content[44:]


def test_long_input_is_synthesized_as_ordered_sentence_chunks(client_and_stub):
    client, stub = client_and_stub
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT, "voice": "tara", "seed": 10})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    texts = [s["text"] for s in stub.submits]
    assert texts == split_sentences(LONG_TEXT, max_chars=200)
    # One id per chunk, derived from the request id; seeds advance per chunk;
    # the model kwargs are otherwise identical and carry no chunking flag.
    ids = [s["request_id"] for s in stub.submits]
    assert [i.rsplit("-", 1)[1] for i in ids] == ["0", "1", "2"] and len({i.rsplit("-", 1)[0] for i in ids}) == 1
    assert [s["model_kwargs"]["seed"] for s in stub.submits] == [10, 11, 12]
    for submit in stub.submits:
        assert submit["model_kwargs"]["voice"] == "tara"
        assert "sentence_chunking" not in submit["model_kwargs"]
    # Playback order == submission order.
    assert _wav_pcm(r.content) == _pcm(0, 0) + _pcm(1, 1) + _pcm(2, 2)


def test_streaming_chunks_are_concatenated_in_order(client_and_stub):
    client, stub = client_and_stub
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT, "stream": True})
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    assert len(stub.submits) == 3 and all(s["streaming"] is True for s in stub.submits)
    assert _wav_pcm(r.content) == _pcm(0, 0) + _pcm(1, 1) + _pcm(2, 2)


def test_short_input_and_opt_out_keep_a_single_request(client_and_stub):
    client, stub = client_and_stub
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": "Hi there. All good?"})
    assert r.status_code == 200 and len(stub.submits) == 1
    assert stub.submits[0]["request_id"].startswith("speech-") and "-" not in stub.submits[0]["request_id"][7:]

    stub.submits.clear()
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT, "sentence_chunking": False})
    assert r.status_code == 200 and len(stub.submits) == 1
    assert stub.submits[0]["text"] == LONG_TEXT and "sentence_chunking" not in stub.submits[0]["model_kwargs"]


def test_client_can_force_chunking_below_the_threshold(client_and_stub, monkeypatch):
    client, stub = client_and_stub
    monkeypatch.setattr(adapters.OrpheusAdapter, "speech_chunk_min_chars", None)
    monkeypatch.setattr(adapters.OrpheusAdapter, "speech_chunk_max_chars", 60)
    text = LONG_TEXT[:150]
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": text, "sentence_chunking": True})
    assert r.status_code == 200 and len(stub.submits) >= 2
    assert " ".join(s["text"] for s in stub.submits) == text
    assert all(len(s["text"]) <= 60 for s in stub.submits)


def test_streaming_request_that_fails_up_front_returns_the_error_status(client_and_stub):
    client, stub = client_and_stub

    def failing_submit(**kw):
        stub.submits.append(kw)
        stub._chunks[kw["request_id"]] = [
            _Chunk("error", b"Unsupported Qwen3-TTS speaker 'nobody'", {"status": 400}),
        ]
        return kw["request_id"]

    stub.submit_request = failing_submit
    payload = {"model": "orpheus", "input": "hi there", "voice": "nobody", "stream": True}
    r = client.post("/v1/audio/speech", json=payload)
    assert r.status_code == 400
    assert "nobody" in r.json()["error"]["message"]
    # and the non-streaming path keeps returning the error too
    stub._chunks.clear()

    async def collect(request_id, raw_request=None):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Unsupported Qwen3-TTS speaker 'nobody'")

    stub.collect_results = collect
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": "hi there", "voice": "nobody"})
    assert r.status_code == 400


def _ids(stub):
    return [s["request_id"] for s in stub.submits]


def test_a_zero_max_chars_is_refused_before_anything_is_submitted(client_and_stub, monkeypatch):
    """``split_sentences``'s ``ValueError`` as the route answers it, which is
    the refusal the Rust frontend's ``plan_chunks`` returns."""
    client, stub = client_and_stub
    monkeypatch.setattr(adapters.OrpheusAdapter, "speech_chunk_max_chars", 0)
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT, "sentence_chunking": True})
    assert r.status_code == 400 and r.json()["error"]["message"] == "max_chars must be positive"
    assert stub.submits == []
    # and an input the route never splits is still synthesized whole
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": "Hi.", "sentence_chunking": False})
    assert r.status_code == 200 and [s["text"] for s in stub.submits] == ["Hi."]


def test_chunk_count_is_capped(client_and_stub, monkeypatch):
    client, stub = client_and_stub
    monkeypatch.setattr(adapters.OrpheusAdapter, "speech_chunk_max_pieces", 2)
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT, "sentence_chunking": True})
    assert r.status_code == 400 and "at most 2" in r.json()["error"]["message"]
    assert stub.submits == []


def test_streaming_error_up_front_releases_only_the_pieces_ahead(client_and_stub):
    client, stub = client_and_stub
    stub.fail(0)
    r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT, "stream": True})
    assert r.status_code == 400
    # the failed piece was read to its end (so it isn't aborted); the lookahead is released
    ids = _ids(stub)
    assert ids[0] in stub.read_to_end and stub.released == ids[1:]


@pytest.mark.parametrize("cancelled", [False, True], ids=["http", "cancelled"])
def test_non_streaming_error_releases_only_the_pieces_ahead(client_and_stub, cancelled):
    client, stub = client_and_stub
    from fastapi import HTTPException

    async def collect(request_id, raw_request=None):
        if request_id == _ids(stub)[1]:
            if cancelled:
                raise asyncio.CancelledError
            raise HTTPException(status_code=400, detail="piece failed")
        return stub._chunks[request_id]

    stub.collect_results = collect
    if cancelled:
        from mstar.api_server.openai.protocol import SpeechRequest
        from mstar.api_server.openai.serving_speech import create_speech

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(create_speech(stub, "orpheus", adapters.OrpheusAdapter(),
                                      SpeechRequest(model="orpheus", input=LONG_TEXT)))
    else:
        r = client.post("/v1/audio/speech", json={"model": "orpheus", "input": LONG_TEXT})
        assert r.status_code == 400
    assert stub.released == _ids(stub)[2:] and len(stub.submits) == 3


def _stream(stub, num_chunks):
    ids = [f"speech-x-{i}" for i in range(num_chunks)]

    def submit(index):
        return stub.submit_request(request_id=ids[index], text="")

    async def start():
        from mstar.api_server.openai import serving_speech

        pending = [submit(0), submit(1)]
        first_iter = await stub.open_result_stream(pending[0])
        return serving_speech._stream_pcm(stub, submit, num_chunks, pending, first_iter, 24000)

    return ids, start


def test_closing_a_chunked_stream_releases_every_unread_piece():
    stub = _RecordingAPI()
    ids, start = _stream(stub, 4)

    async def run():
        gen = await start()
        assert (await anext(gen))[:4] == b"RIFF"
        assert await anext(gen) == _pcm(0, 0)  # piece 0 playing, piece 2 submitted ahead
        await gen.aclose()  # the client went away

    asyncio.run(run())
    assert stub.released == ids[:3] and len(stub.submits) == 3


def test_mid_stream_error_closes_the_stream_and_releases_the_pieces_ahead():
    from fastapi import HTTPException

    stub = _RecordingAPI()
    stub.fail(1)
    ids, start = _stream(stub, 4)

    async def run():
        gen = await start()
        with pytest.raises(HTTPException):
            async for _ in gen:
                pass

    asyncio.run(run())
    assert ids[1] in stub.read_to_end and stub.released == ids[2:]


@pytest.mark.parametrize("how", ["error", "closed"])
def test_a_failed_release_still_releases_the_rest_and_keeps_the_original_exit(how, caplog):
    """One release raising must not stop the others, nor replace the piece's
    error (or turn the client's close into an error)."""
    from fastapi import HTTPException

    stub = _RecordingAPI()
    if how == "error":
        stub.fail(1)
    ids, start = _stream(stub, 4)
    attempted = []

    def release(request_id):
        attempted.append(request_id)
        if len(attempted) == 1:
            raise RuntimeError("release failed")
        stub.released.append(request_id)

    stub.release_request = release

    async def run():
        gen = await start()
        if how == "error":
            with pytest.raises(HTTPException) as exc:
                async for _ in gen:
                    pass
            assert exc.value.detail == "piece failed"
        else:
            await anext(gen)
            await anext(gen)
            await gen.aclose()  # the client went away: no error

    with caplog.at_level("WARNING"):
        asyncio.run(run())
    unread = ids[2:] if how == "error" else ids[:3]
    assert attempted == unread and stub.released == unread[1:]
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and unread[0] in r.getMessage()]
    assert len(warnings) == 1


def test_non_streaming_disconnect_stops_submitting_and_releases_the_pieces_ahead(client_and_stub):
    _, stub = client_and_stub
    from mstar.api_server.openai.protocol import SpeechRequest
    from mstar.api_server.openai.serving_speech import create_speech

    collected = []

    async def collect(request_id, raw_request=None):
        collected.append(request_id)
        return []  # what collect_results returns once it sees the disconnect

    class _Gone:
        async def is_disconnected(self):
            return True

    stub.collect_results = collect
    req = SpeechRequest(model="orpheus", input=LONG_TEXT)
    asyncio.run(create_speech(stub, "orpheus", adapters.OrpheusAdapter(), req, _Gone()))
    ids = _ids(stub)
    assert collected == ids[:1] and len(ids) == 3 and stub.released == ids[1:]


def test_a_client_seed_advances_per_chunk_and_wraps_at_int64():
    from mstar.api_server.openai.serving_speech import _chunk_kwargs

    assert [_chunk_kwargs({"seed": 7}, i)["seed"] for i in range(3)] == [7, 8, 9]
    top = 2**63 - 1
    # a signed int64 wrap, as the Rust frontend's
    assert [_chunk_kwargs({"seed": top}, i)["seed"] for i in range(3)] == [top, -(2**63), 1 - 2**63]
    # the first piece keeps the client's value
    assert _chunk_kwargs({"seed": -5}, 0)["seed"] == -5
    assert "seed" not in _chunk_kwargs({"sentence_chunking": True}, 1)


@pytest.mark.parametrize(
    "text",
    [
        "你好" * 300,
        "สวัสดี" * 200,
        "x" * 1000,
        "x" * 410,
        "x" * 401 + ". " + "y" * 399 + ".",
    ],
    ids=["cjk-600", "thai-1200", "latin-1000", "latin-410-short-leftover", "latin-401-then-sentence"],
)
def test_text_with_no_break_points_is_still_cut_to_max_chars(text):
    chunks = split_sentences(text, max_chars=400)
    assert len(chunks) > 1
    assert max(len(c) for c in chunks) <= 400
    assert min(len(c) for c in chunks) >= 24
    assert not any(_is_mark(c[0]) for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_orpheus_splits_an_input_longer_than_its_output_cap():
    """2,048 output tokens are about 25 s of speech; a longer input came back cut short with a 200."""
    from mstar.api_server.openai import serving_speech

    text = "The quick brown fox jumps over the lazy dog. " * 22
    assert len(serving_speech._plan_chunks(types.SimpleNamespace(), adapters.OrpheusAdapter(), text)) > 1


def test_the_adapter_maps_the_request_off_the_event_loop():
    """A slow ``speech_to_request`` (a clip decode, or an allowed remote fetch)
    must not hold the loop: a concurrent task keeps running while it works."""
    import time

    from mstar.api_server.openai.protocol import SpeechRequest
    from mstar.api_server.openai.serving_speech import create_speech

    class _SlowAdapter(adapters.OrpheusAdapter):
        def speech_to_request(self, req, upload_dir):
            time.sleep(0.3)
            return super().speech_to_request(req, upload_dir)

    stub = _RecordingAPI()
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    async def run():
        task = asyncio.create_task(ticker())
        try:
            await create_speech(stub, "orpheus", _SlowAdapter(), SpeechRequest(model="orpheus", input="Hello."))
        finally:
            task.cancel()
        return ticks

    # on the loop the ticker gets at most a tick or two around the awaits
    assert asyncio.run(run()) >= 10
    assert len(stub.submits) == 1


def test_release_request_aborts_only_requests_still_running():
    import threading

    from mstar.api_server.entrypoint import APIServer

    aborted = []
    done, running = threading.Event(), threading.Event()
    done.set()
    server = types.SimpleNamespace(
        request_lock=threading.Lock(),
        _live={"done": "done#1", "running": "running#2"},
        pending_requests={"done#1": types.SimpleNamespace(event=done),
                          "running#2": types.SimpleNamespace(event=running)},
        _retire=lambda key: None,
        _record_end=lambda req, outcome: None,
        abort_submission=aborted.append,
    )
    APIServer.release_request(server, "done")
    APIServer.release_request(server, "running")
    assert aborted == ["running#2"] and "done#1" not in server.pending_requests
