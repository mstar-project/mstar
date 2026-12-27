"""One root per KV resource, folded from everything its pages depend on.

A page is only reusable under the build that wrote it, so the index hangs from a
root that folds the checkpoint, the preprocessing, and the configuration of the
KV resource and of every resource planned against it. Anything left out of that
fold is a way for one deployment to match pages another one wrote.

The other half is where the cache stays shut: above one rank, because the ranks
walk their indexes independently and would match different lengths; and for a
model that names no checkpoint, until the deployment sets a salt, because two
builds that differ only in their weights would share every key.

Where it opens, the engine says so, and warns a cache with no host pages: a
cached prompt reserves none of its pages, so nothing bounds how many requests
decode at once, and with nothing to offload a full pool holds them until they
time out.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.conductor.request_info import PartitionDefinition
from mstar.engine.engine import Engine
from mstar.engine.precision import NodePrecision
from mstar.engine.resources import NodeResourceSpec, StepAllowance
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import (
    KVReqConfig,
    KVSpec,
    PagedKVConfig,
    PrefixSpan,
    StreamLayout,
    opening_prefix_caches,
)
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.position.config import PositionConfig, PositionSpec
from mstar.engine.resources.position.manager import RopeManager
from mstar.graph.base import GraphEdge, GraphNode, Sequential
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import KVLabel, PrefixKeys, _wrap_node_in_loop
from mstar.model.submodule_base import ChunkingPolicy
from mstar.streaming.topology import StreamingGraphEdge
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.model import StubModel, make_model
from mstar.testing_utils.resource import StubResource
from mstar.validation.resources import _unservable_walks, streamed_partitions

KV = "kv"
ROPE = "rope"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the host pool pins its memory"
)


class _StubTransfer:
    """No engine, no bytes moved."""

    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del kwargs
        return transfer_info == self.get_kv_transfer_info()

    def remove_request(self, request_id):
        del request_id

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


class _Model(StubModel):
    """Names a checkpoint and a preprocessing identity, nothing else."""

    def __init__(self, checkpoint=None, name="_Model", extra=()):
        self._checkpoint = checkpoint
        self._name = name
        self._extra = tuple(extra)

    def checkpoint_path(self):
        return self._checkpoint

    def extra_checkpoints(self):
        return self._extra

    def preprocess_fingerprint(self):
        return self._name


class _Declaring(_Model):
    """Keys ``main`` on the KV resource from its text walk."""

    def kv_labels(self):
        return {KV: {"main": KVLabel(growth=(("decode", "decode_loop"),), keys=PrefixKeys(
            "text_inputs", ("prefill_text",), growth=True,
        ))}}

    def get_graph_walk_graphs(self):
        return {"prefill_text": GraphNode(name="LLM", input_names=["text_inputs"], outputs=[])}


def _checkpoint(root, config: bytes) -> str:
    root.mkdir()
    (root / "config.json").write_bytes(config)
    (root / "model-00001.safetensors").write_bytes(b"x" * 100)
    return str(root)


def _kv(dtype=torch.float32, **overrides) -> KVManager:
    """A salted pool, so it opens for a model that names no checkpoint."""
    cfg = dict(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096,
        max_num_pages=16, page_size=16, prefix_cache_salt="a salt",
    )
    cfg.update(overrides)
    return KVManager(
        cfg=PagedKVConfig(**cfg), name=KV, joint_comm_group=None,
        transfer_engine_info=None, device=torch.device("cpu"), dtype=dtype,
        host_allowance=StepAllowance(),
    )


def _rope(**overrides) -> RopeManager:
    rope = RopeManager.__new__(RopeManager)
    rope._config = PositionConfig(kv_cache=KV, **overrides)
    return rope


def _open_caches(engine: Engine, specs: dict, model, instance: dict) -> None:
    """`Engine._open_prefix_caches` given the rule's caches, as `Engine.load_model` evaluates them."""
    checkpoint = model.checkpoint_path()
    opened = opening_prefix_caches(specs.values(), instance, checkpoint_named=checkpoint is not None)
    engine._open_prefix_caches(specs, model, instance, opened, checkpoint)


def _root(kv=None, rope=None, model=None, instance=None, precisions=None) -> bytes:
    """Run the engine's fold over one KV resource and one resource above it, on
    nodes whose lockstep instances are ``instance`` (one rank by default)."""
    kv = kv or _kv()
    rope = rope or _rope()
    engine = make_engine(
        _resources={KV: kv, ROPE: rope},
        **({"_node_precisions": precisions} if precisions is not None else {}),
    )
    specs = {
        KV: KVSpec(resource_key=KV, nodes={"LLM"}, config=kv.config),
        ROPE: PositionSpec(
            resource_key=ROPE, nodes={"LLM"}, config=rope._config,
        ),
    }
    _open_caches(engine, specs, model or _Model(), instance or {"LLM": 1})
    return kv.prefix_cache.root


# ── what moves the root ─────────────────────────────────────────────────


def test_the_same_build_roots_the_same_way_twice():
    assert _root() == _root(), (
        "two builds of one deployment rooted differently, so neither could "
        "match what the other wrote"
    )


def test_the_root_changes_with_the_kv_resources_own_config():
    assert _root() != _root(kv=_kv(page_size=32)), "page size is not in the root"
    assert _root() != _root(kv=_kv(prefix_cache_salt="tenant-b")), (
        "the salt is not in the root"
    )


def test_the_root_changes_with_a_resource_planned_against_the_cache():
    assert _root() != _root(rope=_rope(rope_theta=500000.0)), (
        "the position config is not in the root, so a re-scaled rope would "
        "match pages written under the old one"
    )


def test_the_root_changes_with_the_precision_its_writers_run_in():
    bf16 = {"LLM": NodePrecision(torch.bfloat16)}
    assert _root(precisions=bf16) == _root(precisions=dict(bf16))
    assert _root(precisions=bf16) != _root(precisions={"LLM": NodePrecision(torch.float32)}), (
        "the writing node's param dtype is not in the root, so pages written in "
        "fp32 would match a bf16 deployment of the same checkpoint"
    )
    assert _root(precisions=bf16) != _root(
        precisions={"LLM": NodePrecision(torch.bfloat16, fp32_modules=("*.norm",))},
    ), "the writing node's fp32 islands are not in the root"
    assert _root(precisions=bf16) == _root(
        precisions={**bf16, "vocoder": NodePrecision(torch.float32)},
    ), "a node that does not write the cache moved its root"


def test_the_root_changes_with_the_preprocessing_identity():
    assert _root() != _root(model=_Model(name="_Other")), (
        "two models that build a prompt differently share a root"
    )


def test_the_root_changes_with_the_checkpoint(tmp_path):
    (tmp_path / "config.json").write_bytes(b'{"hidden_size": 8}')
    (tmp_path / "model-00001.safetensors").write_bytes(b"x" * 100)
    before = _root(model=_Model(checkpoint=str(tmp_path)))

    (tmp_path / "model-00001.safetensors").write_bytes(b"x" * 200)

    assert _root(model=_Model(checkpoint=str(tmp_path))) != before, (
        "the weights are not in the root"
    )


def test_the_root_changes_with_a_drafter_s_checkpoint(tmp_path):
    target = _checkpoint(tmp_path / "target", b'{"hidden_size": 8}')
    drafter = _checkpoint(tmp_path / "drafter", b'{"hidden_size": 4}')
    other = _checkpoint(tmp_path / "other", b'{"hidden_size": 2}')
    alone = _root(model=_Model(checkpoint=target))
    drafted = _root(model=_Model(checkpoint=target, extra=(drafter,)))
    assert drafted != alone, "a drafter's weights are not in the root, so the target alone would match its pages"
    assert _root(model=_Model(checkpoint=target, extra=(other,))) != drafted, (
        "two drafters rooted the cache alike, so each would match the drafter layers the other wrote"
    )
    with pytest.raises(ValueError, match="extra_checkpoints\\(\\) names .*, which are no directories"):
        _root(model=_Model(checkpoint=target, extra=(str(tmp_path / "absent"),)))


# ── where the cache stays shut ──────────────────────────────────────────


def test_a_cache_kept_shut_above_one_rank_says_why(caplog):
    kv = _kv()
    kv.config.deployed_shut = "its nodes run on different ranks"

    with caplog.at_level(logging.INFO, logger=Engine.__module__):
        _root(kv=kv, model=_Declaring(), instance={"LLM": 2})

    assert kv._index is None and kv.prefix_cache.root is None, (
        "the index opened at a world size that cannot agree on a match length"
    )
    line, = (r.getMessage() for r in caplog.records if "prefix cache off" in r.getMessage())
    assert KV in line and "its nodes run on different ranks" in line


def test_a_deployment_can_turn_the_cache_off():
    kv = _kv(prefix_cache=False)

    _root(kv=kv)

    assert kv._index is None and kv.prefix_cache.root is None, (
        "a deployment that turned the cache off opened an index anyway"
    )


def test_a_model_naming_no_checkpoint_keeps_its_cache_shut(caplog):
    kv = _kv(prefix_cache_salt="")

    with caplog.at_level(logging.INFO, logger=Engine.__module__):
        _root(kv=kv, model=_Declaring())

    assert kv._index is None and kv.prefix_cache.root is None, (
        "the cache opened under a root without the weights, so two builds that "
        "differ only in their weights would share every key"
    )
    lines = [r.getMessage() for r in caplog.records if "prefix cache off" in r.getMessage()]
    assert len(lines) == 1 and KV in lines[0] and "prefix_cache_salt" in lines[0], (
        "the cache stayed shut without naming the resource or what opens it"
    )


def test_a_salt_opens_the_cache_of_a_model_naming_no_checkpoint():
    kv = _kv(prefix_cache_salt="deployment")

    _root(kv=kv, model=_Declaring())

    assert kv._index is not None, "a deployment that set a salt still had its cache shut"


def test_a_model_naming_a_checkpoint_opens_its_cache(tmp_path):
    kv = _kv(prefix_cache_salt="")

    _root(kv=kv, model=_Declaring(checkpoint=_checkpoint(tmp_path / "a", b"{}")))

    assert kv._index is not None, "a model that named its weights had its cache shut"


def test_two_checkpoints_root_the_cache_apart(tmp_path):
    a = _checkpoint(tmp_path / "a", b'{"hidden_size": 8}')
    b = _checkpoint(tmp_path / "b", b'{"hidden_size": 16}')

    assert _root(model=_Declaring(checkpoint=a)) != _root(model=_Declaring(checkpoint=b)), (
        "two checkpoints rooted the cache the same way, so each would match "
        "pages the other wrote"
    )


def test_the_index_opens_empty():
    kv = _kv()

    _root(kv=kv)

    assert kv._index is not None, "the cache was asked to open and did not"
    assert kv._index.lookup([b"anything"]) == [], "the index opened with entries"


# ── what the engine says when it opens ──────────────────────────────────


def _said_at_load(caplog, kv, model, ranks=1) -> tuple[list[str], list[str]]:
    """The engine's info and warning lines from opening ``kv`` over ``ranks`` ranks."""
    with caplog.at_level(logging.INFO, logger=Engine.__module__):
        _root(kv=kv, model=model, instance={"LLM": ranks})
    said = [r for r in caplog.records if r.name == Engine.__module__]
    return (
        [r.getMessage() for r in said if r.levelno == logging.INFO],
        [r.getMessage() for r in said if r.levelno == logging.WARNING],
    )


@requires_cuda
def test_a_keyed_node_with_host_pages_says_what_opened_and_no_more(caplog):
    info, warnings = _said_at_load(
        caplog, _kv(prefix_cache_salt="deployment", cpu_offload_pages=4), _Declaring(),
    )

    assert len(info) == 1 and "main" in info[0] and "LLM" in info[0], (
        "the cache opened without saying which label it keys on which node"
    )
    assert warnings == [], "a cache with host pages to offload to was warned it had none"


def test_a_keyed_node_without_host_pages_is_warned_its_decode_can_hold(caplog):
    info, warnings = _said_at_load(caplog, _kv(prefix_cache_salt="deployment"), _Declaring())

    assert len(info) == 1 and "main" in info[0] and "LLM" in info[0], (
        "the cache opened without saying which label it keys on which node"
    )
    assert len(warnings) == 1 and "cpu_offload_pages" in warnings[0], (
        "a cache with nothing to offload opened without saying a full pool "
        "holds its decode until the requests time out"
    )
    assert "max_concurrent_requests" in warnings[0], (
        "the warning names one way out of a full pool and not the other"
    )


def test_above_one_rank_the_warning_offers_no_host_pages(caplog):
    _, (warning,) = _said_at_load(
        caplog, _kv(prefix_cache_salt="deployment", prefix_cache_tp=True), _Declaring(), ranks=2,
    )

    assert "max_concurrent_requests" in warning
    assert "gives the worker a victim" not in warning, "the warning's advice would shut the cache"


@pytest.mark.parametrize("overrides, model", [
    ({}, _Model), ({"prefix_cache": False}, _Declaring),
], ids=["nothing declared", "cache off"])
def test_an_uncached_node_says_nothing_at_load(caplog, overrides, model):
    info, warnings = _said_at_load(caplog, _kv(**overrides), model())

    assert info == [] and warnings == [], (
        "a node with no cache in use logged one, or a warning about one"
    )


# ── the keys the request brought ────────────────────────────────────────


_LAYOUT = {"main": StreamLayout(spans=(PrefixSpan(32, 32, "prefill_text"),), keyed_spans=1)}


def test_ingest_puts_the_requests_keys_on_the_stream():
    kv = _kv()

    kv.ingest_request("r0", KVReqConfig(prefix_keys={"main": [b"k0", b"k1"]}, kv_layout=_LAYOUT))

    assert kv._streams["r0"]["main"].chain.keys == [b"k0", b"k1"], (
        "the chain the request brought never reached its stream"
    )


def test_a_label_the_request_did_not_key_carries_none():
    kv = _kv()
    kv.ingest_request("r0", KVReqConfig(prefix_keys={"main": [b"k0"]}, kv_layout=_LAYOUT))

    stream = kv.ensure_label("r0", "cfg_text")

    assert stream.chain is None, "an unkeyed label was given another label's keys"


def test_a_request_can_opt_out_of_the_cache():
    kv = _kv()

    kv.ingest_request("r0", KVReqConfig(
        prefix_keys={"main": [b"k0"]}, kv_layout=_LAYOUT, prefix_cache=False,
    ))

    assert kv._streams["r0"]["main"].chain is None, (
        "an opted-out request still carried its keys onto the stream"
    )


def test_the_engine_hands_each_cache_the_walks_its_streams_name():
    kv = _kv(prefix_cache_salt="deployment")
    _root(kv=kv, model=_Declaring())

    assert kv.prefix_cache._keyed_walks == {"main": {"prefill_text", "decode"}}, (
        "the cache was opened without the walks its keys describe, so every "
        "walk's pages would be filed under them"
    )


# ── which resources are offered the root ────────────────────────────────


class _Plain(StubResource):
    """Keeps nothing across requests, so has nothing to open."""


class _Recording(_Plain):
    """Keeps state across requests of its own, and records the root it is handed."""

    def __init__(self):
        self.roots: list[bytes] = []

    def enable_prefix_cache(self, root, walks=None):
        self.roots.append(root)


@dataclass
class _KeepingSpec(NodeResourceSpec):
    """Declares a prefix cache of its own, and is neither a KV cache nor a recurrent pool."""

    def keeps_prefix_cache(self, world_size, checkpoint_named):
        return True

    @property
    def resource_class(self):
        return _Recording


def _open(resources: dict, specs: dict | None = None) -> None:
    engine = make_engine(_resources=resources)
    kv = resources[KV]
    _open_caches(
        engine, {KV: KVSpec(resource_key=KV, nodes={"LLM"}, config=kv.config), **(specs or {})}, _Model(), {"LLM": 1},
    )


def test_a_resource_whose_spec_keeps_a_cache_is_offered_the_root():
    other = _Recording()

    _open({KV: _kv(), "other": other}, {"other": _KeepingSpec(resource_key="other", nodes={"LLM"})})

    assert len(other.roots) == 1 and isinstance(other.roots[0], bytes), (
        "a resource that keeps a cache, but is not a KV cache or a pool, was never asked to open it"
    )


def test_a_resource_with_nothing_to_open_leaves_the_cache_beside_it_open():
    kv = _kv()

    _open({KV: kv, "plain": _Plain()})

    assert kv._index is not None, (
        "a resource with nothing to open kept the cache beside it shut"
    )


# A walk the cache serves whole runs no forward and completes with no outputs,
# so a node that reads them would read nothing, and nothing would say why. Only
# a stream that names layout walks has such walks. A stream with one span always
# runs at least its last token, which is why Orpheus is not checked even though
# its prefill streams to its codec.


def _laid_out(text_feeds=EMIT_TO_CLIENT, image_feeds=EMIT_TO_CLIENT, image_walk_runs_llm=True):
    """A model whose stream is also written by an image walk. ``text_feeds`` and
    ``image_feeds`` name what its LLM feeds in each walk."""
    def node(name, feeds):
        return GraphNode(name=name, input_names=["inputs"], outputs=[GraphEdge(next_node=feeds, name="out")])

    graphs = {
        "prefill": node("LLM", text_feeds),
        "prefill_image": Sequential([node("vit", "LLM"), node("LLM", image_feeds)])
        if image_walk_runs_llm else node("vit", EMIT_TO_CLIENT),
    }
    walks = ("prefill", "prefill_image")
    label = KVLabel(keys=PrefixKeys("text_inputs", walks))
    partition = PartitionDefinition(name="LLM", graph_walks=set(graphs))
    return make_model(
        kv_labels=lambda: {KV: {"main": label}}, get_graph_walk_graphs=lambda: graphs,
        get_partitions=lambda: [partition],
        checkpoint_path=lambda: None, preprocess_fingerprint=lambda: "laid out",
    )


# the node the resource serves, the model, and what the refusal names
_REFUSED = {
    "a layout walk feeds a node": ("LLM", _laid_out(image_feeds="talker"), r"'prefill_image', where LLM"),
    "its own walk feeds a node": ("LLM", _laid_out(text_feeds="talker"), r"'prefill', where LLM"),
    "no keyed node in a layout walk": ("LLM", _laid_out(image_walk_runs_llm=False), r"'prefill_image', where none"),
    "no keyed node in its own walk": ("Talker", _laid_out(), r"'prefill', where none"),
}


@pytest.mark.parametrize(("node", "model", "message"), _REFUSED.values(), ids=_REFUSED.keys())
def test_a_walk_the_cache_cannot_serve_whole_is_refused_at_startup(node, model, message):
    spec = KVSpec(
        resource_key=KV, nodes={node},
        config=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64),
    )

    problems = list(_unservable_walks([spec], model))

    assert problems and re.search(message, problems[0]), problems


def test_a_keyed_node_that_streams_into_another_partition_loads():
    model = _laid_out()
    for graph in model.get_graph_walk_graphs().values():
        graph.get_nodes()["LLM"].outputs.append(
            StreamingGraphEdge(next_node="talker", name="hidden", target_partition="Talker"),
        )
    spec = KVSpec(
        resource_key=KV, nodes={"LLM"},
        config=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64),
    )

    assert not list(_unservable_walks([spec], model)), (
        "a keyed node that streams into another partition was refused, though a walk the cache "
        "serves whole leaves its own partition nothing to read"
    )


def _chunked(model):
    """``model`` with its LLM wrapped in the Loop its chunks run as, which moves
    the node's real edges onto the Loop."""
    graphs = model.get_graph_walk_graphs()
    for walk, graph in graphs.items():
        if "LLM" in graph.get_nodes():
            graphs[walk] = _wrap_node_in_loop(graph, "LLM", walk, ChunkingPolicy(walks=(walk,), chunkable=True))
    return model


def _llm_spec():
    return KVSpec(
        resource_key=KV, nodes={"LLM"},
        config=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64),
    )


def test_a_chunked_node_that_feeds_another_node_is_refused_at_startup():
    problems = list(_unservable_walks([_llm_spec()], _chunked(_laid_out(image_feeds="talker"))))

    assert problems and re.search(r"'prefill_image', where LLM", problems[0]), problems


def test_a_chunked_node_still_names_the_partition_it_streams_into():
    model = _laid_out()
    for graph in model.get_graph_walk_graphs().values():
        graph.get_nodes()["LLM"].outputs.append(
            StreamingGraphEdge(next_node="talker", name="hidden", target_partition="Talker"),
        )
    model = _chunked(model)

    assert streamed_partitions([_llm_spec()], model) == {"Talker"}, (
        "the conductor would cache a request whose Talker reads the chunked node's stream"
    )


# the model names no checkpoint, so the cache, another engine's, opens only with a salt
@pytest.mark.parametrize(("salt", "vit"), [("s", True), ("", None)], ids=["salted", "unsalted"])
def test_only_a_node_whose_output_is_cached_under_a_digest_is_compiled_dynamic(monkeypatch, salt, vit):
    engine = make_engine(_device=torch.device("cuda"), _submodules={
        # "vae" is an encoder that no layout walk runs, like an edit's.
        name: make_mgmt(submodule=SimpleNamespace(forward=None, forward_batched=None))
        for name in ("vit", "LLM", "vae")
    })
    kv = _kv(prefix_cache_salt=salt).config
    _open_caches(engine, {KV: KVSpec(resource_key=KV, nodes={"LLM"}, config=kv)}, _laid_out(), {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda fn, dynamic, **kwargs: dynamic)

    engine._compile_submodules()

    compiled = {name: mgmt.forward for name, mgmt in engine._submodules.items()}
    assert compiled == {"vit": vit, "LLM": None, "vae": None}, (
        "an image encoder left to recompile caches KV it no longer computes for the same "
        "file, or a node the cache never keys from lost the compile main gives it"
    )


def test_an_encoder_that_marks_its_own_dims_compiles_with_the_default_while_its_output_is_cached(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda fn, dynamic, **kwargs: dynamic)
    vit = SimpleNamespace(forward="eager", forward_batched="eager", marks_dynamic_dims=True)
    engine = make_engine(
        _device=torch.device("cuda"), _submodules={"vit": make_mgmt(submodule=vit, forward="eager")},
    )
    spec = KVSpec(resource_key=KV, nodes={"LLM"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64,
    ))
    _open_caches(engine, {KV: spec}, _laid_out(), {})

    engine._compile_submodules()

    assert engine._submodules["vit"].forward is None, (
        "an encoder that marks its own dynamic dimensions was compiled with dynamic=True while its KV is cached"
    )
