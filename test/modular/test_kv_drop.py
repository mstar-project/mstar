"""A dropped request gives its pages back without a host pool.

Preemption has to free pages when ``cpu_offload_pages`` is 0, the default, and a dropped request comes back by
recomputing its KV from its token ids. So a drop copies nothing: pages the index also holds stay cached for that
recompute to hit, and the rest go back to the free list. A drop is refused, before anything changes, when
recomputing could not bring the request back or something still uses its pages.
"""

from __future__ import annotations

import logging
import sys
from array import array
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.engine import Engine
from mstar.engine.resources.base import EngineResourceInfo, Rebuild, Residency, Resource
from mstar.engine.resources.kv.bounded.manager import BoundedKVManager
from mstar.engine.resources.kv.config import (
    KVReqConfig,
    KVStep,
    PagedKVConfig,
    PrefixSpan,
    StreamLayout,
    rebuild_refusal,
)
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.ring.manager import RingKVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.lora.pool import LoraAdapterPool
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import PublishedPositionInfo, RopeManager
from mstar.engine.resources.recurrent.config import RecurrentBlockConfig, RecurrentStateConfig, RecurrentStateSpec
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.sampler.config import SamplingReqConfig
from mstar.engine.resources.sampler.resource import SamplerResource
from mstar.engine.resources.sequence_shard import SequenceShard
from mstar.engine.resources.step import ASKS, FULL_ADMIT_NOT_READY, FULL_ADMIT_REBUILD, Segment, StepContext
from mstar.engine.state.contract import Array, KVEntry
from mstar.model.base import LabelLayout, Span
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.model import StubModel, make_model
from mstar.testing_utils.resource import StubResource, make_resource

PAGE_SIZE = 16
WALK = "prefill"
NODE = "LLM"
CPU = torch.device("cpu")


def _manager() -> KVManager:
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096, max_num_pages=16,
                        page_size=PAGE_SIZE)
    kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None, device=CPU, dtype=torch.float32,
                   transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")))
    kv.enable_prefix_cache(b"a root")
    return kv


def _step(rid: str, span: int) -> tuple[KVStep, StepContext]:
    step = KVStep(segments=(Segment(rid, "main", span),))
    return step, StepContext(request_ids=(rid,), graph_walk=WALK, slot=0, capture=False)


def _config(tokens: list[int], cap: int = 50, kind: str = "ids", root: bytes = b"") -> KVReqConfig:
    """A prompt keyed as the data worker does it, on a label whose samples are keyed too, under ``root``."""
    pages = [tokens[at:at + PAGE_SIZE] for at in range(0, len(tokens), PAGE_SIZE)]
    return KVReqConfig(
        prefix_keys={"main": chain(pages, root=root)}, prefix_root=root,
        prefix_tail={"main": pages[-1] if len(tokens) % PAGE_SIZE else []},
        prefix_decode={"main": "text_inputs"}, loop_caps={"decode_loop": cap},
        kv_layout={"main": StreamLayout(
            spans=(PrefixSpan(len(tokens), len(tokens), WALK, kind=kind),), growth=(("decode_loop", 1),), keyed_spans=1,
        )},
    )


def _prefill(kv: KVManager, rid: str, length: int, kind: str = "ids") -> None:
    """Ingest a keyed prompt of ``length`` ids and write it."""
    kv.ingest_request(rid, _config(list(range(length)), kind=kind))
    _write(kv, rid, length)


def _write(kv: KVManager, rid: str, *spans: int) -> None:
    """Write ``rid``'s next tokens, ``spans[i]`` of them in step ``i``."""
    for span in spans:
        step, ctx = _step(rid, span)
        assert kv.admit(step, ctx).ok
        kv.plan(step, ctx)
        kv.commit(step, ctx)


def _engine(resources: dict) -> Engine:
    return make_engine(_runner=StepRunner(resources), _submodules={NODE: make_mgmt(resources=resources)})


def test_each_span_reaches_the_kv_manager_with_its_kind():
    layout = LabelLayout(spans=(Span("ids", WALK, 4, 4, "text_inputs"), Span("digest", WALK, 6, 3, ("image", 0)),
                                Span("rows", WALK, 2, 2, "thinker_states")))
    config = KVReqConfig()
    config.apply_conductor_config(kv_layout={"main": layout.row()}, loop_caps={})

    assert [span.kind for span in config.kv_layout["main"].spans] == ["ids", "digest", "rows"], "media passes as ids"


def test_a_drop_frees_only_the_pages_the_request_held_alone():
    kv = _manager()
    _prefill(kv, "r", 2 * PAGE_SIZE + 5)
    free = kv._arena.num_free

    assert kv.drop("r", 2 * PAGE_SIZE + 5) == 1 == kv._arena.num_free - free, (
        "only the partial page is the request's alone"
    )
    assert len(kv._index.evictable()) == 2, "the two keyed pages should stay cached, evictable"
    kv.assert_pages_conserved()


@pytest.mark.parametrize(
    "refusal", ["step", "read", "ranks", "host", "guaranteed", "not rebuildable", "fewer ids", "more ids"],
)
def test_a_refused_drop_changes_nothing(refusal):
    kv = _manager()
    _prefill(kv, "r", PAGE_SIZE)
    kv.pool.guaranteed.update({"r"} if refusal == "guaranteed" else ())
    kv._overrides["r"].rebuildable = refusal != "not rebuildable"
    assert refusal != "step" or kv.admit(*_step("r", 1)).ok
    kv._streams["r"]["main"].read_pending = refusal == "read"
    kv._world_size, kv._counts = (2, False) if refusal == "ranks" else (kv._world_size, kv._counts)
    kv._cpu_pool = SimpleNamespace(is_offloaded=lambda rid: refusal == "host")
    pages = list(kv._streams["r"]["main"].page_indices)

    with pytest.raises(RuntimeError):
        kv.drop("r", PAGE_SIZE + {"fewer ids": -1, "more ids": 1}.get(refusal, 0))
    assert kv._streams["r"]["main"].page_indices == pages and "r" not in kv._dropped, "the refused drop changed it"


IMAGE = PrefixSpan(6, 4, WALK, kind="digest", opens_step=False)


@pytest.mark.parametrize("layout, why", [
    ("two labels", "more than one label"),
    ("two loops", "more than one label or growth loop"),
    ("image last", "ends on a span of no ids"),
    ("keys short of the image", "keys only part of its prompt"),
])
def test_a_layout_its_rebuild_rows_couldnt_write_again_is_refused(layout, why):
    main = _config(list(range(PAGE_SIZE))).kv_layout["main"]
    (text,) = main.spans
    tail = replace(text, opens_step=False)
    layouts = {
        "two labels": [main, main],
        "two loops": [replace(main, growth=(*main.growth, ("other_loop", 1)))],
        "image last": [replace(main, spans=(text, IMAGE))],
        "keys short of the image": [replace(main, spans=(text, IMAGE, tail), keyed_spans=1)],
    }[layout]

    assert why in (rebuild_refusal(layouts) or ""), f"rebuild rows would write {layout} again"


def test_a_second_drop_before_the_rebuild_lands_is_refused():
    kv = _manager()
    _prefill(kv, "r", PAGE_SIZE, kind="ids")
    kv.drop("r", PAGE_SIZE)
    held = kv._dropped["r"]

    with pytest.raises(RuntimeError):
        kv.drop("r", PAGE_SIZE)
    assert kv._dropped["r"] == held, "a second drop would overwrite what the rebuild has to write again"


class _Recording(StubResource):
    """A resource that records the rebuild hooks it is called with."""

    def __init__(self):
        self.calls = []

    def prepare_rebuild(self, rid, rebuild):
        self.calls.append(("prepare", rid, rebuild))

    def land_rebuild(self, rid):
        self.calls.append(("land", rid))


def test_the_engine_tells_every_resource_of_the_node_about_a_rebuild():
    first, second = _Recording(), _Recording()
    rebuild = Rebuild(array("i", [1, 2, 3]))
    engine = make_engine(_submodules={NODE: make_mgmt(resources={"first": first, "second": second})})

    engine.prepare_rebuild(NODE, "r", rebuild)
    engine.land_rebuild(NODE, "r")

    assert first.calls == second.calls == [("prepare", "r", rebuild), ("land", "r")], (
        "a resource the engine skipped would hold the layout from before the drop"
    )


def test_a_drop_keeps_the_sampler_and_starts_positions_and_recurrent_state_over():
    kv, rope = _manager(), RopeManager(config=PositionConfig(kv_cache="kv"), device=CPU)
    pool = RecurrentStatePool.build(RecurrentStateSpec("gdn_state", {NODE}, RecurrentStateConfig(
        num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(2, 4), dtype=torch.float32)}, max_slots=4,
    )), EngineResourceInfo(device=CPU))
    sampler = SamplerResource(vocab_size=64, enable_repetition_penalty=True, device=CPU)
    engine = _engine({"kv": kv, "rope": rope, "gdn_state": pool, "sampler": sampler})
    engine._runner.ingest_request("r", {"sampler": SamplingReqConfig(temperature=1.0, repetition_penalty=1.3)})
    _prefill(kv, "r", PAGE_SIZE)
    rope._counters["r"]["main"] = PAGE_SIZE
    slot = pool._alloc("r", "main")
    pool._blocks["state"][:, slot.index] = 1.0
    sampler._sampler._step_offset["r"] = 7
    sampler._sampler.get_token_mask("r").add_tokens(3)

    engine.drop_request(NODE, "r", PAGE_SIZE)

    assert sampler._sampler._step_offset["r"] == 7, "the RNG offset can't be recomputed"
    assert sampler._sampler.get_token_mask("r")._seen_token_mask[3], "the repetition mask can't be recomputed"
    assert rope._counters["r"] == {}, "a cache hit only moves the counter forward"
    assert pool._slots["r"]["main"] is slot, "the recompute would wait for a slot"
    assert not pool._blocks["state"][:, slot.index].any(), "the recompute would start from the old state"


def test_a_refusal_by_any_resource_leaves_every_resource_alone():
    # as Whisper's decoder lays out its self-attention KV from ids and its cross-attention KV from rows
    kv, cross, rope = _manager(), _manager(), RopeManager(config=PositionConfig(kv_cache="kv"), device=CPU)
    engine = _engine({"rope": rope, "kv": kv, "cross": cross})
    rope.ingest_request("r")
    _prefill(kv, "r", PAGE_SIZE)
    _prefill(cross, "r", PAGE_SIZE, kind="rows")
    cross.pool.guaranteed.add("r")
    rope._counters["r"]["main"] = PAGE_SIZE

    with pytest.raises(RuntimeError):
        engine.drop_request(NODE, "r", PAGE_SIZE)
    assert kv.residency("r") is Residency.RESIDENT and kv._streams["r"]["main"].page_indices, (
        "one KV cache dropped and the other kept"
    )
    assert rope._counters["r"] == {"main": PAGE_SIZE}, "the positions were reset for a request that keeps its KV"


# A LoRA adapter's requests hang their keys from its root, which keys the first page when the prompt fills none.
@pytest.mark.parametrize("root, length", [(b"", 20), (b"an adapter", 10)])
def test_a_rebuilt_stream_keeps_its_footprint_and_is_keyed_as_a_fresh_prompt(root, length):
    kv, fresh = _manager(), _manager()
    prompt, sampled = list(range(length)), list(range(100, 130))
    kv.ingest_request("r", _config(prompt, cap=50, root=root))
    footprint = kv._streams["r"]["main"].footprint
    _write(kv, "r", len(prompt), *[1] * (len(sampled) - 1))
    kv.drop("r", len(prompt) + len(sampled) - 1)

    kv.prepare_rebuild("r", Rebuild(array("i", sampled)))
    fresh.ingest_request("f", _config(prompt + sampled[:-1], cap=50 - 29, root=root))
    fresh._streams["f"]["main"].chain.extend(sampled[-1:], PAGE_SIZE)
    rebuilt, want = kv._streams["r"]["main"], fresh._streams["f"]["main"]
    assert rebuilt.footprint == footprint, "the rebuild would hold more pages than the request declared"
    assert (rebuilt.chain.keys, rebuilt.chain.unkeyed) == (want.chain.keys, want.chain.unkeyed), (
        "the rebuilt pages would be filed under keys another request with these ids can't match"
    )


def _image_prompt(kv: KVManager, decoded: int) -> None:
    """Ingest ``r`` with three ids, an image and two ids on one walk, as Qwen3.5 lays out an image chat, write
    them and ``decoded`` tokens after them, then drop it."""
    layout = StreamLayout(spans=(PrefixSpan(3, 3, WALK), IMAGE, PrefixSpan(2, 2, WALK)), growth=(("decode_loop", 1),))
    kv.ingest_request("r", KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode_loop": 50}))
    _write(kv, "r", 11, *[1] * decoded)
    kv.drop("r", 11 + decoded)


def test_a_rebuild_keeps_an_image_prompts_spans_and_writes_its_samples_after_its_last_text():
    kv = _manager()
    _image_prompt(kv, decoded=2)
    footprint = kv._streams["r"]["main"].footprint

    # the prefill's sample and one per decode step
    kv.prepare_rebuild("r", Rebuild(array("i", [100, 101, 102])))

    assert kv._overrides["r"].kv_layout["main"].spans == (PrefixSpan(3, 3, WALK), IMAGE, PrefixSpan(4, 4, WALK)), (
        "the image would lose its slots or its advance, or the samples would land at other positions"
    )
    assert kv._overrides["r"].loop_caps["decode_loop"] == 48 and kv._streams["r"]["main"].footprint == footprint, (
        "the rebuild would hold more pages than the request declared"
    )


def test_a_rebuilt_stream_whose_growth_is_bounded_keeps_its_footprint():
    """The rebuild's span covers what the loop wrote, so the growth bound drops by that as the loop's cap does.
    Otherwise the stream would grow by those slots."""
    kv = _manager()
    prompt, sampled = list(range(20)), list(range(100, 130))
    config = _config(prompt, cap=500)
    config.kv_layout["main"] = replace(config.kv_layout["main"], max_growth=50)
    kv.ingest_request("r", config)
    footprint = kv._streams["r"]["main"].footprint
    _write(kv, "r", len(prompt), *[1] * (len(sampled) - 1))
    kv.drop("r", len(prompt) + len(sampled) - 1)

    kv.prepare_rebuild("r", Rebuild(array("i", sampled)))

    assert kv._streams["r"]["main"].footprint == footprint, (
        "the rebuild would hold more pages than the request declared"
    )


def test_a_publish_that_arrives_while_dropped_restores_neither_positions_nor_pages():
    kv, rope = _manager(), RopeManager(config=PositionConfig(kv_cache="kv"), device=CPU)
    engine = _engine({"kv": kv, "rope": rope})
    rope.ingest_request("r")
    _prefill(kv, "r", 2 * PAGE_SIZE)
    # what the conductor sends back with every INPUT_SIGNALS
    published = {"kv": kv.publish("r", NODE, WALK), "rope": PublishedPositionInfo(counters={"main": 2 * PAGE_SIZE})}
    engine.drop_request(NODE, "r", 2 * PAGE_SIZE)

    outcome = engine.check_ready(NODE, "r", SimpleNamespace(graph_walk=WALK, resource_publish_info=published))

    assert not outcome.ready, "its step would read pages it gave back"
    assert rope._counters["r"] == {} and not kv._streams["r"]["main"].page_indices, "the rebuild would start past 0"


def test_removing_a_dropped_or_relaid_request_leaks_no_page():
    kv = _manager()
    for rid in ("dropped", "relaid"):
        _prefill(kv, rid, 20)
        kv.drop(rid, 20)
    kv.prepare_rebuild("relaid", Rebuild(array("i", [20])))
    kv.land_rebuild("relaid")
    assert kv.residency("relaid") is Residency.RESIDENT, "a rebuilt request would never be ready again"

    for rid in ("dropped", "relaid"):
        kv.remove_request(rid)
    kv.assert_pages_conserved()
    assert kv.residency("dropped") is Residency.RESIDENT, "the next request given this handle would never be ready"
    assert (counts := kv.page_counts()).used == counts.cached, "a page outlived its request outside the index"


def test_a_dropped_request_reads_as_dropped_until_its_rebuild_lands():
    kv = _manager()
    engine = _engine({"kv": kv, "rope": RopeManager(config=PositionConfig(kv_cache="kv"), device=CPU)})
    _prefill(kv, "r", 20)
    kv.drop("r", 20)
    kv.prepare_rebuild("r", Rebuild(array("i", [20])))

    assert engine.residency(NODE, "r") is Residency.DROPPED, "the request would read as resident mid-rebuild"
    kv.land_rebuild("r")
    assert engine.residency(NODE, "r") is Residency.RESIDENT, "the rebuilt request would never be ready again"


@pytest.mark.parametrize("allow_reload, outcome", [(True, FULL_ADMIT_REBUILD), (False, FULL_ADMIT_NOT_READY)],
                         ids=["scheduler", "follower"])
def test_readiness_answers_a_dropped_request_with_a_rebuild_and_a_follower_with_not_ready(allow_reload, outcome):
    kv = _manager()
    engine = _engine({"kv": kv, "rope": RopeManager(config=PositionConfig(kv_cache="kv"), device=CPU)})
    _prefill(kv, "r", 20)
    kv.drop("r", 20)

    info = SimpleNamespace(graph_walk=WALK, resource_publish_info={})
    assert engine.check_ready(NODE, "r", info, allow_reload) == outcome, (
        "the decode row would wait on a rebuild nothing starts, or a follower would start one rank 0 never ran"
    )


def _boot_engine(resources: dict, split: frozenset = frozenset()) -> Engine:
    submodule = SimpleNamespace(split_batches_by_capture_key=lambda walk: walk in split)
    return make_engine(_submodules={NODE: make_mgmt(resources=resources, submodule=submodule)})


def _model(combined: dict | None = None) -> StubModel:
    """Declares a rebuild policy on ``NODE`` and, given ``combined``, batches its walks under a combined walk."""
    policy = SimpleNamespace(
        walks=frozenset({WALK}), ids_input="text_inputs", sample_output="new_token", loop="decode_loop",
    )
    return make_model(rebuild_policies=lambda: {NODE: policy}, combined_walk_of=lambda: combined or {})


def test_a_resource_supports_no_drop_unless_it_opts_in():
    supported = (KVManager, RecurrentStatePool, SamplerResource, RopeManager, LoraAdapterPool, SequenceShard)

    assert not Resource.supports_drop and not RingKVManager.supports_drop and not BoundedKVManager.supports_drop
    assert all(cls.supports_drop for cls in supported), "a resource that discards what a rebuild writes refused"


def test_a_rebuild_policy_on_a_node_with_a_resource_that_cant_drop_is_refused_at_load():
    _boot_engine({"kv": _manager()})._check_rebuild_policies(_model())

    with pytest.raises(ValueError, match=r"\['bounded'\] can't drop"):
        bounded = make_resource(supports_drop=False)
        engine = _boot_engine({"kv": _manager(), "bounded": bounded})
        engine._check_rebuild_policies(_model())


@pytest.mark.parametrize("split, combined", [({WALK}, None), ({"mixed"}, {(NODE, WALK): "mixed"})])
def test_a_rebuild_policy_whose_steps_split_by_capture_key_is_refused_at_load(split, combined):
    with pytest.raises(ValueError, match="capture key"):
        _boot_engine({"kv": _manager()}, frozenset(split))._check_rebuild_policies(_model(combined))


def test_a_rebuild_policy_on_a_node_that_cuts_its_own_verify_runs_is_refused_at_load():
    """The rebuild log reads each run's length from the engine's cut. On a node the engine doesn't cut, the log would
    keep one id a step, and a request admitted as droppable could never be dropped."""
    engine = _boot_engine({"kv": _manager()})
    model = _model()
    model.declare_state = lambda: [
        Array("kv", nodes={NODE}, layers={0}, entry=KVEntry(heads=1, head_dim=8), max_len=16, verify_span=4),
    ]
    with pytest.raises(ValueError, match="cuts the runs of its verify steps itself"):
        engine._check_rebuild_policies(model)

    engine._verify_cuts = {NODE: SimpleNamespace()}
    engine._check_rebuild_policies(model)


@pytest.mark.parametrize("rebuilds, host", [(False, False), (True, False), (False, True)])
def test_the_startup_pool_check_holds_a_pool_to_what_its_admission_reserves(rebuilds, host):
    """A request that no drop can free and no host pool can take reserves its whole footprint at its first ask, and
    waits there until it fits, so the startup check passes a pool that holds one such request at full length, here 8
    pages of 15, under a cap of 2. A request a drop or the host can free is admitted on its prompt and can run short,
    so there the check holds the pool to the cap's requests at full length, and refuses."""
    from mstar.engine.resources.kv.config import KVSpec
    from mstar.model.utils import check_kv_pools_fit

    sizes = dict(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=8 * PAGE_SIZE, max_num_pages=16,
                 page_size=PAGE_SIZE)
    kv = KVManager(cfg=PagedKVConfig(**sizes), name="kv", joint_comm_group=None, device=CPU, dtype=torch.float32,
                   transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")))
    kv.admission.local_loops = {"decode_loop"}
    request = _config(list(range(PAGE_SIZE)), cap=7 * PAGE_SIZE)
    request.rebuildable = rebuilds
    kv.ingest_request("r", request)
    kv._cpu_pool = SimpleNamespace() if host else None
    assert kv.ask("r", NODE, WALK) is ASKS
    reserves = "r" in kv.pool.guaranteed
    assert kv.admission.asks["r"] == (8 if reserves else 1), (
        "a reserving request asks for its footprint, another its prompt"
    )

    spec = KVSpec(resource_key="kv", nodes={NODE}, config=PagedKVConfig(**sizes, cpu_offload_pages=64 * host))
    # the spec answers as the pool's admission decided
    assert spec.reserves_footprint(rebuilds, shares_node=False) == reserves
    policies = _model().rebuild_policies if rebuilds else dict
    model = make_model(node_specs=lambda: [spec], rebuild_policies=policies)
    config = {"max_concurrent_requests": 2}
    if reserves:
        check_kv_pools_fit(model, config, "cfg.yaml", logging.getLogger(__name__))
    else:
        with pytest.raises(ValueError, match=r"2 concurrent requests \(max_concurrent_requests\) need 17 pages"):
            check_kv_pools_fit(model, config, "cfg.yaml", logging.getLogger(__name__))
    assert reserves == (not rebuilds and not host)
