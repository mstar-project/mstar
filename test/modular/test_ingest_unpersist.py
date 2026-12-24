"""What the conductor sends and releases at each step of a model's walk plan.
The preprocess worker persists every input signal until the conductor
unpersists it, so without the releases pixel values, audio features and prompt
tokens stay held for the whole request.

Drives the real ``Conductor.__init__`` and ``Conductor.run`` with worker launch
and ZMQ stubbed: the stub communicator records every send and replays one
scripted batch of inbound messages per run-loop iteration.
"""
from collections import deque
from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")

import mstar.conductor.conductor as conductor_mod  # noqa: E402
from mstar.conductor.conductor import Conductor, ForwardPassArgs, _walk_io  # noqa: E402
from mstar.conductor.request_info import (  # noqa: E402
    FINAL_PREFILL,
    PartitionDefinition,
    PartitionState,
    WalkStep,
)
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig  # noqa: E402
from mstar.graph.base import GraphEdge, GraphNode, Loop, Sequential, TensorPointerInfo  # noqa: E402
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION  # noqa: E402
from mstar.model.base import KVLabel, LabelLayout, Span  # noqa: E402
from mstar.model.submodule_base import ChunkingPolicy, chunk_tick_name  # noqa: E402
from mstar.streaming.chunk_policy import FixedChunkPolicy  # noqa: E402
from mstar.streaming.topology import Connection, PartitionTopology, StreamingGraphEdge  # noqa: E402
from mstar.testing_utils.model import StubModel  # noqa: E402
from mstar.utils.ipc_format import (  # noqa: E402
    ConductorMessage,
    ConductorMessageType,
    NewRequestConductor,
    SetupDone,
    WorkerGraphsDone,
)

PREPROCESS = "api_server_preprocess_worker"


class _StubComm:
    def __init__(self):
        self.sent = []
        self.batches = deque()

    def send(self, entity_id, msg):
        self.sent.append((entity_id, msg))

    def get_all_new_messages(self):
        return self.batches.popleft() if self.batches else []

    def poll_for_messages(self, timeout_ms):
        return bool(self.batches)

    def flush(self):
        return False  # every send above went out


class _ScriptDoneError(Exception):
    pass


class _ToyModel(StubModel):
    """Walks, partitions (``{name: walks}``, one default partition when
    omitted), streams and each partition's plan come from the test."""

    def __init__(self, walks, plans, groups=None, connections=(), growth=False, chunked=()):
        self._walks, self._plans = walks, plans
        self._partitions = [
            PartitionDefinition(name=name, graph_walks=set(walks_)) for name, walks_ in groups.items()
        ] if groups else None
        self._connections, self._growth, self._chunked = list(connections), growth, chunked

    def node_specs(self):
        if not self._growth:
            return []
        return [KVSpec(resource_key="kv", nodes={"llm"}, config=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=1024, max_num_pages=64, page_size=16,
        ))]

    def kv_labels(self):
        return {"kv": {"main": KVLabel(growth=(("decode", "decode_loop"),))}} if self._growth else {}

    def get_chunking_policies(self):
        return {"llm": (ChunkingPolicy(walks=self._chunked, chunkable=True, max_batch_tokens=64),)} \
            if self._chunked else {}

    def get_graph_walk_graphs(self):
        return self._walks

    def get_partitions(self):
        return self._partitions or super().get_partitions()

    def get_partition_topology(self):
        if not self._partitions:
            return super().get_partition_topology()
        return PartitionTopology(partitions=[p.name for p in self._partitions], connections=self._connections)

    def walk_plan(self, partition_name, input_modalities, output_modalities, input_signals, model_kwargs):
        plan = self._plans[partition_name]
        return list(plan)


def _conductor(model, node_groups, tmp_path, monkeypatch) -> Conductor:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({"max_seq_len": 1024, "node_groups": node_groups}))
    comm = _StubComm()
    monkeypatch.setattr(Conductor, "_launch_workers", lambda self: None)
    monkeypatch.setattr(conductor_mod, "make_communicator", lambda **kw: comm)
    c = Conductor(model, str(path), socket_path_prefix=str(tmp_path / "s"))
    c.comm = comm
    return c


def _run(c: Conductor, batches, **boot):
    """Run the real ``Conductor.run`` over ``batches``, one per iteration, once every worker has reported ``boot``."""
    setup = [_msg(ConductorMessageType.SETUP_DONE, SetupDone(w, **boot)) for w in c.worker_ids]
    c.comm.batches.extend([setup, *batches])

    def poll():
        if not c.comm.batches:
            raise _ScriptDoneError

    c._poll_worker_liveness = poll
    with pytest.raises(_ScriptDoneError):
        c.run()


def _msg(kind, body):
    return ConductorMessage(message_type=kind, body=body)


def _new_request(rid, signals):
    return _msg(ConductorMessageType.NEW_REQUEST, NewRequestConductor(
        request_id=rid, initial_signals=signals, initial_input_modalities=["text"],
        initial_output_modalities=["text"], input_metadata={}, model_kwargs={},
    ))


def _info(uuid, entity=PREPROCESS, node=None, walk=None):
    return TensorPointerInfo(
        dims=[4], dtype=torch.int64, nbytes=32, address=0, stride=[1], uuid=uuid,
        source_session_id="s", source_entity=entity, _source_node_name=node, _source_graph_walk=walk,
    )


def _sends(c, kinds=("NEW_REQUEST", "UNPERSIST_TENSORS")):
    """(kind, entity, body) for each send of one of ``kinds``, in send order."""
    out = []
    for entity, msg in c.comm.sent:
        kind = getattr(msg.message_type, "name", msg.message_type)
        if kind in kinds:
            out.append((kind, entity, msg.body))
    return out


PROMPT, TOKEN = 101, 202


def plan_step(model, plan, k, signals) -> ForwardPassArgs:
    """What the conductor sends a request entering ``plan[k]``: its edges and
    step metadata, by the conductor's own `_plan_step`."""
    c = Conductor.__new__(Conductor)
    c._walk_inputs, _, _ = _walk_io(model)
    return c._plan_step(SimpleNamespace(persist_signals=signals), PartitionState("p", plan=list(plan)), k)


def released_by_step(model, plan, k, signals) -> list[TensorPointerInfo]:
    """What the conductor releases as a request's step ``plan[k]`` goes out, by
    its own `_consumed`."""
    c = Conductor.__new__(Conductor)
    c._walk_inputs, c._walk_persists, _ = _walk_io(model)
    state = PartitionState("p", plan=list(plan), cursor=k)
    return c._consumed(SimpleNamespace(persist_signals=signals, partition_states={"p": state}), ["p"])


def _decoder_walks(prefills=("prefill",)):
    """Prefill walks that persist the sampled token, and a decode loop."""
    walks = {walk: GraphNode(name="llm", input_names=["text_inputs", *extra], outputs=[
        GraphEdge(next_node=EMIT_TO_CLIENT, name="new_token", output_modality="text", persist=True),
    ]) for walk, extra in prefills}
    walks["decode"] = Loop(name="decode_loop", max_iters=8, outputs=[], section=GraphNode(
        name="llm", input_names=["text_inputs"], outputs=[GraphEdge(next_node="llm", name="text_inputs")],
    ))
    return walks


DECODE = WalkStep("decode", bind={"text_inputs": "new_token"})
# the prefill that samples the reply's first token
LAST_PREFILL = {FINAL_PREFILL: True}
PROMPT_KV = {"kv_layout": {"kv": {"main": LabelLayout(
    spans=(Span("ids", "prefill", 4, 4, "text_inputs"),), growth=(("decode_loop", 1),),
).row()}}}
REF, TAIL, LANG, EMB = 303, 404, 505, 606


def _p2():
    model = _ToyModel(_decoder_walks([("prefill", ())]),
                      {"default": [WalkStep("prefill", step_metadata=LAST_PREFILL), DECODE]},
                      {"default": ["prefill", "decode"]}, growth=True)
    return model, {"text_inputs": [PROMPT]}, PROMPT_KV, [
        ("default", "prefill", {"new_token": TOKEN}, False), ("default", "decode", {}, False),
    ], [
        ("NEW_REQUEST", "default", "prefill", {("llm", "text_inputs"): [PROMPT]}, True),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1}),
        ("INPUT_SIGNALS", "default", "decode", {("llm", "text_inputs"): [TOKEN]}, False),
        ("UNPERSIST_TENSORS", "worker_0", {TOKEN: 1}),
    ]


def _chunked_prefill():
    model, signals, kwargs, script, sends = _p2()
    model._chunked = ("prefill",)
    tick = chunk_tick_name("llm", "prefill")
    sends[0] = ("NEW_REQUEST", "default", "prefill", {("llm", "text_inputs"): [PROMPT], ("llm", tick): []}, True)
    return model, signals, kwargs, script, sends


def _rebound_name():
    """Whisper's detect -> prompt -> decode: each prefill persists ``new_token``,
    and the prompt walk's own re-persist means it consumes the language token."""
    model = _ToyModel(
        _decoder_walks([("detect", ()), ("prompt", ("tail",))]),
        {"default": [
            WalkStep("detect"), WalkStep("prompt", bind={"text_inputs": "new_token"}, step_metadata=LAST_PREFILL),
            DECODE,
        ]},
        {"default": ["detect", "prompt", "decode"]}, growth=True,
    )
    return model, {"text_inputs": [PROMPT], "tail": [_info(TAIL)]}, PROMPT_KV, [
        ("default", "detect", {"new_token": LANG}, False), ("default", "prompt", {"new_token": TOKEN}, False),
        ("default", "decode", {}, False),
    ], [
        # the tail is read later; only the step before decode samples a real token
        ("NEW_REQUEST", "default", "detect", {("llm", "text_inputs"): [PROMPT]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1}),
        ("INPUT_SIGNALS", "default", "prompt", {("llm", "text_inputs"): [LANG], ("llm", "tail"): [TAIL]}, True),
        ("UNPERSIST_TENSORS", PREPROCESS, {TAIL: 1}),
        ("UNPERSIST_TENSORS", "worker_0", {LANG: 1}),
        ("INPUT_SIGNALS", "default", "decode", {("llm", "text_inputs"): [TOKEN]}, False),
        ("UNPERSIST_TENSORS", "worker_0", {TOKEN: 1}),
    ]


def _diffusion(refine=False):
    """An encode walk, then a denoise loop whose loop-back seed arrives empty.
    With LTX-2.5's refine, a second denoise walk reads the conditioning again,
    so the first one's send keeps it."""
    def denoise():
        return Sequential([
            Loop(name="denoise", max_iters=4, outputs=[GraphEdge(next_node="vae", name="latents")],
                 section=GraphNode(name="dit", input_names=["emb", "latents"],
                                   outputs=[GraphEdge(next_node="dit", name="latents")])),
            GraphNode(name="vae", input_names=["latents"], outputs=[
                GraphEdge(next_node=EMIT_TO_CLIENT, name="image", output_modality="image"),
            ]),
        ])

    walks = {
        "encode": GraphNode(name="enc", input_names=["text_inputs"], outputs=[
            GraphEdge(next_node=EMPTY_DESTINATION, name="emb", persist=True),
        ]),
        "generate": denoise(),
        "refine": denoise(),
    }
    gens = ["generate", "refine"] if refine else ["generate"]
    md = {"steps": 4}
    model = _ToyModel(walks, {"default": [WalkStep(w, step_metadata=md) for w in ["encode", *gens]]},
                       {"default": list(walks)})
    seeds = {("dit", "emb"): [EMB], ("dit", "latents"): []}
    return model, {"text_inputs": [PROMPT]}, {}, [
        ("default", "encode", {"emb": EMB}, False), *(("default", w, {}, False) for w in gens),
    ], [
        ("NEW_REQUEST", "default", "encode", {("enc", "text_inputs"): [PROMPT]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1}),
        *(("INPUT_SIGNALS", "default", w, seeds, False) for w in gens),
        ("UNPERSIST_TENSORS", "worker_0", {EMB: len(gens)}),
    ]


def _fed_loop():
    """V-JEPA 2's rollout: the encoder ahead of the loop feeds its first
    iteration the name the loop then carries, so that loop-back gets no seed."""
    walks = {"rollout": Sequential([
        GraphNode(name="enc", input_names=["video"], outputs=[GraphEdge(next_node="roll", name="hidden")]),
        Loop(name="rollout_loop", max_iters=4, outputs=[], section=GraphNode(
            name="roll", input_names=["hidden"], outputs=[
                GraphEdge(next_node="roll", name="hidden"),
                GraphEdge(next_node=EMIT_TO_CLIENT, name="pred", output_modality="video"),
            ],
        )),
    ])}
    model = _ToyModel(walks, {"default": [WalkStep("rollout")]}, {"default": ["rollout"]})
    return model, {"video": [PROMPT]}, {}, [("default", "rollout", {}, False)], [
        ("NEW_REQUEST", "default", "rollout", {("enc", "video"): [PROMPT]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1}),
    ]


def _stream_consumer(consumer_active=True):
    """Chatterbox's S3Gen: a stream consumer that also reads the reference clip
    its producer reads. The clip goes to both on entry and is released once
    both have read it; each later chunk's pass carries a signal-only edge."""
    walks = {
        "a": GraphNode(name="na", input_names=["text_inputs", "ref"], outputs=[
            StreamingGraphEdge(next_node="nb", name="tok", target_partition="B"),
        ]),
        "b": GraphNode(name="nb", input_names=["tok", "ref"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
        ]),
    }
    model = _ToyModel(walks, {"A": [WalkStep("a")], "B": [WalkStep("b")] if consumer_active else []},
                       {"A": ["a"], "B": ["b"]},
                       connections=[Connection("A", "B", "tok", lambda: FixedChunkPolicy(chunk_size=1))])
    if not consumer_active:
        return model, {"text_inputs": [PROMPT], "ref": [_info(REF)]}, {}, [("A", "a", {}, True)], [
            ("NEW_REQUEST", "A", "a", {("na", "ref"): [REF], ("na", "text_inputs"): [PROMPT]}, False),
            ("NEW_REQUEST", "B", "", {}, False),
            ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1, REF: 1}),
        ]
    return model, {"text_inputs": [PROMPT], "ref": [_info(REF)]}, {}, [
        ("B", "b", {}, False), ("A", "a", {}, True), ("B", "b", {}, True),
    ], [
        ("NEW_REQUEST", "A", "a", {("na", "ref"): [REF], ("na", "text_inputs"): [PROMPT]}, False),
        ("NEW_REQUEST", "B", "b", {("nb", "ref"): [REF]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1, REF: 2}),
        ("INPUT_SIGNALS", "B", "b", {("nb", "ref"): []}, False),
        ("INPUT_SIGNALS", "B", "b", {}, False),  # producer_done
    ]


def _held_for_a_later_step():
    """The reference clip a chunk step reads is still held for the producer's
    later step: each later chunk's pass carries a signal-only edge, so the
    clip is counted once per step that read it."""
    walks = {
        "a0": GraphNode(name="na", input_names=["text_inputs"], outputs=[
            StreamingGraphEdge(next_node="nb", name="tok", target_partition="B"),
        ]),
        "a1": GraphNode(name="na", input_names=["ref"], outputs=[]),
        "b": GraphNode(name="nb", input_names=["tok", "ref"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
        ]),
    }
    model = _ToyModel(walks, {"A": [WalkStep("a0"), WalkStep("a1")], "B": [WalkStep("b")]},
                      {"A": ["a0", "a1"], "B": ["b"]},
                      connections=[Connection("A", "B", "tok", lambda: FixedChunkPolicy(chunk_size=1))])
    return model, {"text_inputs": [PROMPT], "ref": [_info(REF)]}, {}, [
        ("B", "b", {}, False), ("B", "b", {}, False), ("A", "a0", {}, False), ("A", "a1", {}, False),
        ("B", "b", {}, True),
    ], [
        ("NEW_REQUEST", "A", "a0", {("na", "text_inputs"): [PROMPT]}, False),
        ("NEW_REQUEST", "B", "b", {("nb", "ref"): [REF]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1}),
        ("INPUT_SIGNALS", "B", "b", {("nb", "ref"): []}, False),
        ("INPUT_SIGNALS", "B", "b", {("nb", "ref"): []}, False),
        ("INPUT_SIGNALS", "A", "a1", {("na", "ref"): [REF]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {REF: 2}),
        ("INPUT_SIGNALS", "B", "b", {}, False),  # producer_done
    ]


def _stream_moved_walks():
    """Qwen3-Omni's Talker: the stream moves it through its prefill walks; the
    conductor sends only the decode seed, after the last prefill reports."""
    walks = {
        "think": GraphNode(name="na", input_names=["text_inputs"], outputs=[
            StreamingGraphEdge(next_node="nb", name="states", target_partition="T"),
        ]),
        "t_prefill": GraphNode(name="nb", input_names=["states"], outputs=[]),
        "t_last": GraphNode(name="nb", input_names=["states"], outputs=[
            GraphEdge(next_node=EMPTY_DESTINATION, name="embeds", persist=True),
        ]),
        "t_decode": Loop(name="talk_loop", max_iters=8, outputs=[], section=GraphNode(
            name="nb", input_names=["embeds"], outputs=[GraphEdge(next_node="nb", name="embeds")],
        )),
    }
    model = _ToyModel(
        walks, {"A": [WalkStep("think")], "T": [WalkStep(w) for w in ("t_prefill", "t_last", "t_decode")]},
        {"A": ["think"], "T": ["t_prefill", "t_last", "t_decode"]},
        connections=[Connection("A", "T", "states", lambda: FixedChunkPolicy(chunk_size=1),
                                consumer_walk=lambda ctx: "t_prefill")],
    )
    return model, {"text_inputs": [PROMPT]}, {}, [
        ("T", "t_prefill", {}, False), ("T", "t_prefill", {}, False), ("A", "think", {}, True),
        ("T", "t_last", {"embeds": EMB}, False), ("T", "t_decode", {}, False),
    ], [
        ("NEW_REQUEST", "A", "think", {("na", "text_inputs"): [PROMPT]}, False),
        ("NEW_REQUEST", "T", "t_prefill", {}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {PROMPT: 1}),
        ("INPUT_SIGNALS", "T", "t_prefill", {}, False),  # producer_done, the walk still the stream's
        ("INPUT_SIGNALS", "T", "t_decode", {("nb", "embeds"): [EMB]}, False),
        ("UNPERSIST_TENSORS", "worker_1", {EMB: 1}),
    ]


def _every_partitions_reads():
    """Three partitions, each on a rank of its own: a name two of them read is
    released at ingest once, counted per rank; a partition the request doesn't
    use reads nothing; a signal no step reads is never sent, so it has no
    reader count and stays held."""
    shared, only_a, also_inactive, unread = 1, 2, 3, 4
    walks = {
        "a": GraphNode(name="na", input_names=["x", "y", "z"], outputs=[]),
        "b": GraphNode(name="nb", input_names=["x"], outputs=[]),
        "c": GraphNode(name="nc", input_names=["z"], outputs=[]),
    }
    model = _ToyModel(walks, {"A": [WalkStep("a")], "B": [WalkStep("b")], "C": []},
                      {"A": ["a"], "B": ["b"], "C": ["c"]})
    signals = {"x": [shared], "y": [only_a], "z": [also_inactive], "w": [unread]}
    return model, signals, {}, [("A", "a", {}, False), ("B", "b", {}, False)], [
        ("NEW_REQUEST", "A", "a", {("na", "x"): [shared], ("na", "y"): [only_a], ("na", "z"): [also_inactive]}, False),
        ("NEW_REQUEST", "B", "b", {("nb", "x"): [shared]}, False),
        ("NEW_REQUEST", "C", "", {}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {shared: 2, only_a: 1, also_inactive: 1}),
        # the request's end lets go of what it still holds: no reader count, so nothing to count down
        ("UNPERSIST_TENSORS", PREPROCESS, {}),
    ]


def _another_partitions_persist():
    """A's walk persists ``x`` afresh and B's second step reads it. B may enter
    that step before A's walk writes ``x``, so what is held now is kept for B."""
    walks = {
        "a": GraphNode(name="na", input_names=["x"], outputs=[
            GraphEdge(next_node=EMPTY_DESTINATION, name="x", persist=True),
        ]),
        "b0": GraphNode(name="nb", input_names=["y"], outputs=[]),
        "b1": GraphNode(name="nb", input_names=["x"], outputs=[]),
    }
    model = _ToyModel(walks, {"A": [WalkStep("a")], "B": [WalkStep("b0"), WalkStep("b1")]},
                      {"A": ["a"], "B": ["b0", "b1"]})
    return model, {"x": [REF], "y": [TAIL]}, {}, [
        ("B", "b0", {}, False), ("A", "a", {"x": EMB}, False), ("B", "b1", {}, False),
    ], [
        ("NEW_REQUEST", "A", "a", {("na", "x"): [REF]}, False),
        ("NEW_REQUEST", "B", "b0", {("nb", "y"): [TAIL]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {TAIL: 1}),
        ("INPUT_SIGNALS", "B", "b1", {("nb", "x"): [REF]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {REF: 2}),
        # nothing reads what A persisted; the request's end lets go of it
        ("UNPERSIST_TENSORS", "worker_0", {}),
    ]


def _persisted_again_while_held():
    """Whisper's ``ts_rules`` with the language detected: ``x`` is held from
    the start, a step that doesn't read it runs, then one whose walk persists
    ``x`` afresh, and the last reads it. That one gets the new value alone."""
    walks = {
        "w0": GraphNode(name="n", input_names=["y"], outputs=[]),
        "w1": GraphNode(name="n", input_names=["y"], outputs=[
            GraphEdge(next_node=EMPTY_DESTINATION, name="x", persist=True),
        ]),
        "w2": GraphNode(name="n", input_names=["x"], outputs=[]),
    }
    model = _ToyModel(walks, {"default": [WalkStep(w) for w in walks]}, {"default": list(walks)})
    return model, {"x": [REF], "y": [TAIL]}, {}, [
        ("default", "w0", {}, False), ("default", "w1", {"x": EMB}, False), ("default", "w2", {}, False),
    ], [
        ("NEW_REQUEST", "default", "w0", {("n", "y"): [TAIL]}, False),
        ("INPUT_SIGNALS", "default", "w1", {("n", "y"): [TAIL]}, False),
        ("UNPERSIST_TENSORS", PREPROCESS, {TAIL: 2}),
        # the initial x was never sent, so it has no reader count to release
        ("INPUT_SIGNALS", "default", "w2", {("n", "x"): [EMB]}, False),
        ("UNPERSIST_TENSORS", "worker_0", {EMB: 1}),
    ]


_PLANS = {
    "every partition's reads": _every_partitions_reads,
    "another partition's persist keeps it": _another_partitions_persist,
    "prefill then decode": _p2,
    "chunked prefill seeds its tick": _chunked_prefill,
    "a re-persisted name": _rebound_name,
    "a name persisted again while held": _persisted_again_while_held,
    "diffusion's empty seed": _diffusion,
    "a later reader keeps it": lambda: _diffusion(refine=True),
    "a loop fed ahead of it": _fed_loop,
    "stream consumer re-sends": _stream_consumer,
    "inactive consumer": lambda: _stream_consumer(consumer_active=False),
    "a chunk step's input held for a later step": _held_for_a_later_step,
    "walks the stream moves": _stream_moved_walks,
}


@pytest.mark.parametrize("case", list(_PLANS))
def test_a_walk_plan_sends_each_steps_inputs_and_releases_their_last_read(tmp_path, monkeypatch, case):
    model, signals, kwargs, script, expected = _PLANS[case]()
    walks = model.get_graph_walk_graphs()
    # each partition on a rank of its own
    groups = [sorted({n for w in p.graph_walks for n in walks[w].get_nodes()}) for p in model.get_partitions()]
    c = _conductor(model, [{"node_names": g, "ranks": [i]} for i, g in enumerate(groups)], tmp_path, monkeypatch)
    worker = {n: f"worker_{i}" for i, g in enumerate(groups) for n in g}
    signals = {name: [i if isinstance(i, TensorPointerInfo) else _info(i) for i in infos]
               for name, infos in signals.items()}
    reports = []
    for partition, walk, persist, done in script:
        node = next(iter(walks[walk].get_nodes()))
        wg = c.node_walk_to_wg[(node, walk)].worker_graph_id
        reports.append([_msg(ConductorMessageType.WORKER_GRAPHS_DONE, WorkerGraphsDone(
            request_id="r", worker_graph_ids=[wg], is_first_tp_rank=True, partition_name=partition,
            partition_done=done, graph_walk=walk,
            persist_signals={name: [_info(u, entity=worker[node], node=node, walk=walk)]
                             for name, u in persist.items()},
        ))])
    _run(c, [[_msg(ConductorMessageType.NEW_REQUEST, NewRequestConductor(
        request_id="r", initial_signals=signals, initial_input_modalities=["text"],
        initial_output_modalities=["text"], input_metadata={}, model_kwargs=kwargs,
    ))], *reports])

    got = []
    for kind, entity, body in _sends(c, ("NEW_REQUEST", "INPUT_SIGNALS", "UNPERSIST_TENSORS")):
        if kind == "UNPERSIST_TENSORS":
            got.append((kind, entity, dict(body.uuid_to_ref_count)))
            continue
        info = body.request_info
        edges = body.initial_inputs if kind == "NEW_REQUEST" else body.inputs
        got.append((kind, info.partition_name, info.graph_walk,
                    {(e.next_node, e.name): [i.uuid for i in e.tensor_info] for e in edges},
                    bool(info.step_metadata.get(FINAL_PREFILL))))
    assert got == expected
    assert any(getattr(msg, "message_type", None) == "request_complete" for _, msg in c.comm.sent), \
        "the plan's last step did not end the request"


def _tok_stream():
    return [Connection("A", "B", "tok", lambda: FixedChunkPolicy(chunk_size=1))]


_STREAMED = {"A": ["a"], "B": ["b", "c"]}
_REFUSED = {
    # no worker would ever report on it, so nothing would end it; the request's
    # content can lead there (a model with no walk for its modalities)
    "no partition has a walk": ({"default": []}, None, (), 400, "no walk to run"),
    # a model bug: a walk the model doesn't have fails the same check
    "a walk of another partition": ({"A": [WalkStep("b")], "B": []}, {"A": ["a"], "B": ["b"]}, (), 500,
                                    "not one of its walks"),
    "a bind key the walk doesn't take": ({"default": [WalkStep("a", bind={"y": "x"})]}, None, (), 500,
                                         "not inputs of that walk"),
    # nothing tells B's worker its walk changed
    "a later step only a stream feeds": ({"A": [WalkStep("a")], "B": [WalkStep("b"), WalkStep("c")]}, _STREAMED,
                                         _tok_stream(), 500, "takes no input the conductor sends"),
    # c runs once per chunk until the stream's end, which ends B's partition: b would never run
    "a step after one that runs per chunk": ({"A": [WalkStep("a")], "B": [WalkStep("c"), WalkStep("b")]}, _STREAMED,
                                             _tok_stream(), 500, "so it would never run"),
}


@pytest.mark.parametrize("case", list(_REFUSED))
def test_a_plan_the_conductor_cant_run_is_refused(tmp_path, monkeypatch, caplog, case):
    """Before any worker hears of the request: a 400 when the request leads
    there, and a 500 whose text only the log has when the model's plan is wrong.
    With ``connections``, A's walk streams ``tok`` to B's walk ``c``, a bare
    node run once per chunk."""
    plans, groups, connections, status, message = _REFUSED[case]
    walks = {name: GraphNode(name=f"n{name}", input_names=["x"], outputs=[]) for name in ("a", "b")}
    if connections:
        walks["a"] = GraphNode(name="na", input_names=["x"], outputs=[
            StreamingGraphEdge(next_node="nc", name="tok", target_partition="B"),
        ])
        walks["c"] = GraphNode(name="nc", input_names=["tok"], outputs=[])
    nodes = sorted({n for w in walks.values() for n in w.get_nodes()})
    c = _conductor(_ToyModel(walks, plans, groups, connections=connections),
                   [{"node_names": nodes, "ranks": [0]}], tmp_path, monkeypatch)
    _run(c, [[_new_request("r", {"x": [_info(PROMPT)]})]])

    failed = [m.body for _, m in c.comm.sent if getattr(m, "message_type", None) == "request_failed"]
    assert [(f.request_id, f.status) for f in failed] == [("r", status)]
    assert message in (failed[0].error_message if status < 500 else caplog.text)
    assert not _sends(c, ("NEW_REQUEST",)) and "r" not in c.requests


def test_a_stream_moved_report_of_a_walk_its_plan_is_past_moves_nothing():
    """Only a lagging TP rank's report can name such a walk; with no pass number on the wire it
    can't be told apart, so it neither fails the request nor moves the plan. A walk the plan
    never ran is a bug, and fails it."""
    c = Conductor.__new__(Conductor)
    c.model, c.producer_triggered_partitions = SimpleNamespace(), {"B"}
    c._walk_inputs, c._repeating_walks = {"x": (), "y": (("t", "n"),)}, frozenset()
    # the plan is at its last step; the report names its first
    pstate = PartitionState("B", plan=[WalkStep("x"), WalkStep("y"), WalkStep("z")], cursor=2)
    request = SimpleNamespace(partition_states={"B": pstate}, persist_signals={})
    pstate.graph_walk = "x"
    args = c._next_plan_args(request, "B", done=False)
    assert not args.request_done and not args.inputs and pstate.cursor == 2
    pstate.graph_walk = "w"
    with pytest.raises(RuntimeError, match="which its plan doesn't run"):
        c._next_plan_args(request, "B", done=False)
