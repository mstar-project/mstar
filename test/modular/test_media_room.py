"""What images, video and audio may take of a GPU before their prompts have run.

A GPU sized to its KV pool has a few GiB left, and one 90-second clip takes two of them with the embeddings made of it.
Sixteen clips at once used to be read together, and most failed with an out-of-memory error. Now each request waits in
the conductor until its media fits beside that of the requests before it.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from test_ingest_unpersist import PREPROCESS, _conductor, _info, _msg, _run, _sends, _ToyModel  # noqa: E402

from mstar.conductor.media_room import MediaRoom  # noqa: E402
from mstar.conductor.request_info import WalkStep  # noqa: E402
from mstar.engine.accelerator_graph_config import (  # noqa: E402
    BatchedAcceleratorGraphConfig,
    PackedAcceleratorGraphConfig,
)
from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner  # noqa: E402
from mstar.graph.base import GraphEdge, GraphNode, Sequential  # noqa: E402
from mstar.graph.special_destinations import EMIT_TO_CLIENT  # noqa: E402
from mstar.testing_utils.engine import make_engine  # noqa: E402
from mstar.utils.ipc_format import (  # noqa: E402
    AbortRequest,
    BootMemory,
    ConductorMessageType,
    NewRequestConductor,
    ReadsDone,
    WorkerGraphsDone,
)

ENCODER, LLM = "worker_0", "worker_1"
IMAGE = 100


def _request(rid, modality="image", **body):
    """A request whose input is ``IMAGE`` bytes, in a message to the conductor."""
    tensor = replace(_info(int.from_bytes(rid.encode(), "little")), nbytes=IMAGE)
    return _msg(ConductorMessageType.NEW_REQUEST, NewRequestConductor(
        request_id=rid, initial_signals={"pixels": [tensor]}, initial_input_modalities=[modality],
        initial_output_modalities=["text"], input_metadata={}, model_kwargs={}, **body,
    ))


def _serving(tmp_path, monkeypatch):
    """An encoder and an LLM on a GPU each. The prompt's walk runs both, and the reply's only the LLM."""
    token = GraphEdge(next_node=EMIT_TO_CLIENT, name="token", output_modality="text", persist=True)
    walks = {
        "prefill": Sequential([
            GraphNode(name="encoder", input_names=["pixels"], outputs=[GraphEdge(next_node="llm", name="embeds")]),
            GraphNode(name="llm", input_names=["embeds"], outputs=[token]),
        ]),
        "decode": GraphNode(name="llm", input_names=["token"], outputs=[token]),
    }
    model = _ToyModel(walks, {"default": [WalkStep("prefill"), WalkStep("decode")]})
    groups = [{"node_names": ["encoder"], "ranks": [0]}, {"node_names": ["llm"], "ranks": [1]}]
    c = _conductor(model, groups, tmp_path, monkeypatch)
    c._worker_devices = ["cuda:0", "cuda:1"]
    return c


def _ran(c, rid, walk):
    """The workers' report that ``rid`` has run ``walk``."""
    graphs = [wg_id for wg_id, graph in c.worker_graphs.items() if walk in graph.graph_walks]
    return _msg(ConductorMessageType.WORKER_GRAPHS_DONE, WorkerGraphsDone(
        request_id=rid, worker_graph_ids=graphs, is_first_tp_rank=True,
    ))


def _started(c, on=ENCODER):
    """The requests a worker was sent, the encoder's if none is named, in order."""
    return [body.request_id for _, entity, body in _sends(c, ("NEW_REQUEST",)) if entity == on]


def _room(free, held=0, token=0):
    """Boot's report, the same from every worker, for `_run`."""
    return {"memory": BootMemory(free, held, token)}


def test_a_request_waits_until_a_prompt_before_it_has_run(tmp_path, monkeypatch):
    """The first two fit with embeddings of their images' own size. The second still decodes when the third starts."""
    c = _serving(tmp_path, monkeypatch)
    arrivals = [_request(rid) for rid in ("a", "b", "c", "d")]
    _run(c, [arrivals, [_ran(c, "b", "prefill")]], **_room(4 * IMAGE))
    assert _started(c) == ["a", "b", "c"] and c.requests.keys() == {"a", "b", "c"}
    assert [body.request_id for body in c.waiting_queue] == ["d"]


def test_media_goes_in_the_order_it_came(tmp_path, monkeypatch):
    """An image behind the clip would fit beside the first one. Let past, enough of them would keep the clip waiting
    for good."""
    c = _serving(tmp_path, monkeypatch)
    clip = _request("clip", "video")
    clip.body.initial_signals["pixels"] = [replace(_info(7), nbytes=2 * IMAGE)]
    batches = [[_request("a"), clip, _request("b")], [_ran(c, "a", "prefill")], [_ran(c, "clip", "prefill")]]
    _run(c, batches, **_room(4 * IMAGE))
    assert _started(c) == ["a", "clip", "b"]


@pytest.mark.parametrize("cap", [None, 8])
def test_text_and_live_calls_do_not_wait_behind_media(cap, tmp_path, monkeypatch):
    c = _serving(tmp_path, monkeypatch)
    c.max_concurrent_requests = cap
    arrivals = [_request("a"), _request("b"), _request("text", "text"), _request("live", input_open=True)]
    _run(c, [arrivals], **_room(0))
    assert _started(c) == ["a", "text", "live"], "the first image is alone, so it goes in whatever its size"


def _fail_first(method):
    calls = []

    def call(*args):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("the first dispatch fails")
        return method(*args)

    return call


@pytest.mark.parametrize("how", ["aborted", "never dispatched"])
def test_a_request_that_ends_early_gives_its_room_back(how, tmp_path, monkeypatch):
    c = _serving(tmp_path, monkeypatch)
    batches = [[_request("a"), _request("b")]]
    if how == "aborted":
        batches.append([_msg(ConductorMessageType.ABORT_REQUEST, AbortRequest("a"))])
        batches.append([
            _msg(ConductorMessageType.READS_DONE, ReadsDone(request_id="a", entity_id=entity))
            for entity in (ENCODER, LLM, PREPROCESS)
        ])
    else:
        c._build_request_sharding_config = _fail_first(c._build_request_sharding_config)
    _run(c, batches, **_room(2 * IMAGE))
    assert _started(c)[-1] == "b" and not c.waiting_queue


def test_a_request_behind_one_that_leaves_the_queue_takes_its_turn(tmp_path, monkeypatch):
    """The image fits beside the first one, and only waited for the clip ahead of it."""
    c = _serving(tmp_path, monkeypatch)
    clip = _request("clip", "video")
    clip.body.initial_signals["pixels"] = [replace(_info(7), nbytes=2 * IMAGE)]
    abort = _msg(ConductorMessageType.ABORT_REQUEST, AbortRequest("clip"))
    _run(c, [[_request("a"), clip, _request("b")], [abort]], **_room(4 * IMAGE))
    assert _started(c) == ["a", "b"] and not c.waiting_queue


def test_a_request_goes_to_the_replica_that_has_room(tmp_path, monkeypatch):
    """The replica with the clip has fewer requests, and the clip fills it."""
    token = GraphEdge(next_node=EMIT_TO_CLIENT, name="token", output_modality="text")
    model = _ToyModel(
        {"prefill": GraphNode(name="llm", input_names=["pixels"], outputs=[token])},
        {"default": [WalkStep("prefill")]},
    )
    c = _conductor(model, [{"node_names": ["llm"], "ranks": [0, 1]}], tmp_path, monkeypatch)
    c._worker_devices = ["cuda:0", "cuda:1"]
    clip = _request("clip", "video")
    clip.body.initial_signals["pixels"] = [replace(_info(7), nbytes=4 * IMAGE)]
    _run(c, [[clip, *(_request(rid) for rid in "abc")]], **_room(8 * IMAGE))
    assert _started(c, "worker_0") == ["clip"] and _started(c, "worker_1") == ["a", "b", "c"]


def test_a_request_takes_room_on_all_of_its_workers_or_on_none():
    room = MediaRoom({"w0": BootMemory(100, 0, 0), "w1": BootMemory(50, 0, 0)}, {"w0": "cuda:0", "w1": "cuda:1"})
    assert room.take("a", 40, ["w1", "elsewhere"])
    assert not room.take("b", 40, ["w0", "w1"]) and room.full
    assert room.take("c", 100, ["w0"]), "b left nothing on w0"
    room.give_back("a")
    assert not room.full and room.take("b", 40, ["w1"])


def test_workers_on_one_gpu_share_its_room():
    """Both report the same free memory, and each runs its own steps in it."""
    memory = {"w0": BootMemory(100, 10, 0), "w1": BootMemory(90, 20, 0)}
    room = MediaRoom(memory, {"w0": "cuda:0", "w1": "cuda:0"})
    assert room.room == {"cuda:0": 60}
    assert room.take("a", 40, ["w0"]) and not room.take("b", 40, ["w1"])


@pytest.mark.parametrize("modality,body,expected", [
    ("image", {"prompt_tokens": 6}, IMAGE + 6 * 16),
    ("image", {"prompt_tokens": 20}, 2 * 20 * 16),
    ("image", {}, 2 * IMAGE),
    ("text", {"prompt_tokens": 6}, 0),
    ("video_frame", {"prompt_tokens": 6, "input_open": True}, 0),
], ids=["image", "large-embeddings", "tokens-unknown", "text", "live-call"])
def test_media_counts_with_the_embeddings_made_of_it(modality, body, expected):
    """A prompt prefills from a copy of its embeddings, which can take more than the image did."""
    room = MediaRoom({"w0": BootMemory(0, 0, 16)}, {"w0": "cuda:0"})
    assert room.needs(_request("a", modality, **body).body) == expected


def test_a_model_whose_graphs_read_no_embeddings_counts_media_twice():
    assert MediaRoom({}, {}).needs(_request("a", prompt_tokens=6).body) == 2 * IMAGE


def test_boot_reports_what_is_free_and_what_the_worker_still_takes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1000, 8000))
    sized = SimpleNamespace(capture_runner=SimpleNamespace(token_bytes=lambda: 16), accelerator_graph_runner=None)
    engine = make_engine(_resources={"later": SimpleNamespace(deferred_bytes=50)}, _submodules={"LLM": sized})
    assert engine.boot_memory() is None, "boot measured no step, so nothing says how much to leave for one"
    engine._largest_step = 300
    assert engine.boot_memory() == BootMemory(free=1000, held=350, token=16), "a node with no room for a graph"


def test_a_token_is_as_wide_as_every_embedding_its_walk_reads():
    """Qwen3-Omni's Thinker reads three more embeddings of an image token beside the first. Ids say nothing about an
    embedding's width, and a step bucketed by rows has no tokens."""
    runner = AcceleratorGraphRunner.__new__(AcceleratorGraphRunner)
    runner._static_buffer_seq_dims, runner._shared_static_buffers = {}, {}
    runner._capture_clone_bytes_naive = 0
    prompts, rows = (cls.__new__(cls) for cls in (PackedAcceleratorGraphConfig, BatchedAcceleratorGraphConfig))
    runner._capture_configs = [prompts, prompts, rows]
    tensors = [
        (0, "embeds", torch.zeros(8, 32, dtype=torch.float16)),
        (0, "deepstack", torch.zeros(3, 8, 32, dtype=torch.float16)),
        (0, "ids", torch.zeros(8, dtype=torch.long)), (1, "ids", torch.zeros(8, dtype=torch.long)),
        (2, "latents", torch.zeros(8, 512)),
    ]
    for config, key, value in tensors:
        runner._intern_static_buffer(config, key, value, seq_len=8)
    assert runner.token_bytes() == 4 * 32 * 2
