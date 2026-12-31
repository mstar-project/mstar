"""A resource's FlashInfer workspace holds any eager plan, and grows to what a captured one asks for until a graph
can hold its address.

The planner stands in for FlashInfer's: it takes its allocations off the buffer it was handed
and reports a short one in the words of AlignedAllocator. The GPU tests at the bottom run
FlashInfer's own planners, fa2 for every wrapper but MLA's, which plans on auto. They are what
keeps `workspace`'s reading of those planners' reports, and `workspace.eager_bytes`, honest for a
new FlashInfer."""

from __future__ import annotations

import itertools
import sys
from contextlib import nullcontext
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine import engine as engine_mod
from mstar.engine.resources.attn import workspace as workspace_mod
from mstar.engine.resources.attn import wrappers as wrappers_mod
from mstar.engine.resources.attn.base import captured_page_capacity
from mstar.engine.resources.attn.block_causal import FlashInferBlockCausalManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    CrossAttentionConfig,
    CrossAttentionSpec,
)
from mstar.engine.resources.attn.cross import FlashInferCrossManager
from mstar.engine.resources.attn.dense import DenseAttentionManager
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager, FlashInferMLAWrapper
from mstar.engine.resources.attn.ragged.block_causal import RaggedBlockCausalWrapper
from mstar.engine.resources.attn.ragged.config import RaggedAttentionConfig
from mstar.engine.resources.attn.ragged.flashinfer import (
    FlashInferRaggedBlockCausalManager,
    FlashInferRaggedCrossManager,
    FlashInferRaggedManager,
)
from mstar.engine.resources.attn.ragged.wrappers import (
    FlashInferRaggedCrossPrefillWrapper,
    FlashInferRaggedPrefillWrapper,
)
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.attn.wrappers import (
    FlashInferDecodeWrapper,
    FlashInferMixedWrapper,
    FlashInferPrefillWrapper,
)
from mstar.engine.resources.base import AttentionResource
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.resource import StubResource
from mstar_sim.fake_libs.flashinfer._paged import allocate, decode_allocations, prefill_allocations
from mstar_sim.fake_libs.flashinfer.mla import mla_allocations
from mstar_sim.gpus import GPUS

MIB = 1024 * 1024
CPU = torch.device("cpu")


def _workspace(name: str = "attention") -> Workspace:
    """A resource's workspace, which starts at 1 MiB on a CPU."""
    return Workspace.for_device(CPU, name)


def _overflow(name: str, size: int, left: int) -> str:
    return (
        f"Buffer overflow when allocating memory for {name} with size {size} and alignment 16, "
        f"but only {left} bytes available in AlignedAllocator. Increase the workspace buffer size."
    )


class _Planner:
    """Allocates a partial output, then its log-sum-exp (``tmp_v``, then the 1/128 of it ``tmp_s``
    takes at head dim 128), from ``tensor``."""

    def __init__(
        self, tensor: torch.Tensor, tmp_v: int, head_dim: int = 128,
        names: tuple[str, str] = ("batch_prefill_tmp_v", "batch_prefill_tmp_s"),
    ):
        self.tensor = tensor
        self.allocations = ((names[0], tmp_v), (names[1], tmp_v // head_dim))
        self.plans = 0

    def plan(self, *args, **kwargs) -> None:
        self.plans += 1
        left = self.tensor.numel()
        for name, size in self.allocations:
            if size > left:
                raise RuntimeError(_overflow(name, size, left))
            left -= size


def test_a_plan_grows_the_workspace_to_what_it_asked_for():
    workspace = _workspace()
    planner = _Planner(workspace.tensor, 5 * MIB + 4096)
    workspace.plan(planner.plan)
    # the first allocation, to the MiB, leaves room for the second
    assert planner.plans == 2
    assert workspace.tensor.numel() == 6 * MIB


@pytest.mark.parametrize("head_dim, names", [
    (128, ("batch_prefill_tmp_v", "batch_prefill_tmp_s")),
    # tmp_s is 1/head_dim of tmp_v, so more than 1/32 of it below head dim 32
    (16, ("batch_decode_tmp_v", "batch_decode_tmp_s")),
    (64, ("holistic_partial_o", "holistic_partial_lse")),
], ids=["prefill", "decode-head-dim-16", "holistic"])
def test_a_plan_that_overflows_twice_fits_on_its_third(caplog, head_dim, names):
    workspace = _workspace()
    # a partial output of whole MiB, so growing by it leaves nothing for its log-sum-exp
    planner = _Planner(workspace.tensor, 5 * MIB, head_dim, names)
    with caplog.at_level("INFO", logger=workspace_mod.logger.name):
        workspace.plan(planner.plan)
    assert planner.plans == 3
    assert workspace.tensor.numel() == 6 * MIB
    assert f"1 -> 5 MiB, to hold {5 * MIB} bytes" in caplog.text
    assert f"5 -> 6 MiB, to hold {5 * MIB + 5 * MIB // head_dim} bytes" in caplog.text


def test_a_plan_that_fits_changes_nothing():
    workspace = _workspace()
    before = workspace.tensor.data_ptr()
    planner = _Planner(workspace.tensor, MIB // 2)
    workspace.plan(planner.plan)
    assert planner.plans == 1
    assert workspace.tensor.numel() == MIB
    assert workspace.tensor.data_ptr() == before


def test_a_plan_short_only_of_its_second_allocation_grows_too():
    workspace = _workspace()
    planner = _Planner(workspace.tensor, MIB)
    workspace.plan(planner.plan)
    assert planner.plans == 2
    assert workspace.tensor.numel() == 2 * MIB


# (KV heads, query heads per KV head): MHA, groups that don't divide a block's rows, and one KV head for many
EAGER_HEADS = [(1, 1), (24, 1), (8, 2), (2, 3), (4, 7), (8, 8), (1, 16)]
# a step's query rows by request: one block's, fewer, a long prompt, and a batch of uneven prompts
EAGER_ROWS = [(128,), (1,), (40,), (5000,), (300, 1, 40, 700, 2)]


@pytest.mark.parametrize("gpu", GPUS.values(), ids=lambda gpu: gpu.name)
def test_no_eager_plan_outgrows_what_a_workspace_starts_at(monkeypatch, gpu):
    """Serving can't grow a workspace, so it has to start with room for every eager step. The planners are the
    simulator's port of FlashInfer's, which `mstar_sim.planner_golden` checks against the real ones."""
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *args: SimpleNamespace(
        multi_processor_count=gpu.sm_count, max_threads_per_multi_processor=gpu.max_threads_per_sm,
        shared_memory_per_multiprocessor=gpu.smem_per_sm, shared_memory_per_block=48 << 10,
        shared_memory_per_block_optin=gpu.smem_optin_per_block,
    ))
    start = workspace_mod.eager_bytes(torch.device("cuda"))
    most = 0
    for (kv_heads, group), rows, dim, pages in itertools.product(
        EAGER_HEADS, EAGER_ROWS, (64, 128, 256), (1, 7, 64, 300, 4096),
    ):
        n, heads = len(rows), kv_heads * group
        kv = [pages * i for i in range(n + 1)]
        ones = list(range(n + 1))
        plans = [
            prefill_allocations(qo, kv, qo[-1], n, heads, kv_heads, 128, False, dim, dim, -1)
            # the second is a decode step on tensor cores
            for qo in ([0, *itertools.accumulate(rows)], ones)
        ]
        plans.append(mla_allocations([0, *itertools.accumulate(rows)], n, heads, 512))
        if group != 7:  # which CUDA-core decode has no kernel for
            plans += [decode_allocations(kv, n, heads, kv_heads, 128, False, dim, dtype)
                      for dtype in (torch.bfloat16, torch.uint8)]
        most = max(most, *(allocate(plan, None)[0] for plan in plans))
    assert start - 2 * MIB <= most <= start


def test_a_reservation_grows_the_workspace_and_a_smaller_one_leaves_it():
    workspace = _workspace()
    workspace.reserve(3 * MIB + 1)
    assert workspace.tensor.numel() == 4 * MIB
    workspace.reserve(MIB)
    assert workspace.tensor.numel() == 4 * MIB, "a smaller reservation leaves it as it is"


def test_a_sealed_workspace_keeps_its_address_and_names_the_bytes(caplog):
    workspace = _workspace("dit_attn")
    before = workspace.tensor.data_ptr()
    with caplog.at_level("INFO", logger=workspace_mod.logger.name):
        workspace.seal()
    assert "FlashInfer workspace of dit_attn: 1 MiB" in caplog.text
    planner = _Planner(workspace.tensor, 5 * MIB + 4096)
    with pytest.raises(RuntimeError) as err:
        workspace.plan(planner.plan)
    assert str(err.value) == (
        f"FlashInfer workspace dit_attn needs {5 * MIB + 4096} bytes (6 MiB) and holds "
        f"{MIB} bytes; a captured graph can hold its address, so it can't grow. No bucket asked for this much at "
        "boot, and `eager_bytes` should cover any eager plan"
    )
    assert planner.plans == 1
    assert workspace.tensor.data_ptr() == before, "a captured graph reads this address"


def test_a_plan_still_short_after_three_says_what_each_ran_short_of():
    workspace = _workspace()
    calls = []

    def plan():
        calls.append(1)
        raise RuntimeError(_overflow("batch_prefill_tmp_v", (len(calls) * 10) * MIB, workspace.tensor.numel()))

    with pytest.raises(RuntimeError) as err:
        workspace.plan(plan)
    assert len(calls) == 3
    assert str(err.value) == (
        f"FlashInfer workspace attention needs {30 * MIB} bytes (30 MiB) and holds "
        f"{20 * MIB} bytes; 3 plans ran short, of batch_prefill_tmp_v ({10 * MIB} bytes), "
        f"batch_prefill_tmp_v ({20 * MIB} bytes), batch_prefill_tmp_v ({30 * MIB} bytes)"
    )


def _short_of_memory(monkeypatch, above: int) -> None:
    """``torch.empty`` in the workspace module fails past ``above`` bytes, as a full GPU does."""
    real_empty = torch.empty

    def empty(size, **kwargs):
        if size > above:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real_empty(size, **kwargs)

    monkeypatch.setattr(workspace_mod.torch, "empty", empty)


def test_no_room_to_grow_says_what_it_asked_for_and_keeps_what_it_held(monkeypatch):
    workspace = _workspace()
    before = workspace.tensor.data_ptr()
    planner = _Planner(workspace.tensor, 5 * MIB + 4096)
    _short_of_memory(monkeypatch, above=MIB)
    with pytest.raises(RuntimeError) as err:
        workspace.plan(planner.plan)
    assert str(err.value) == (
        f"FlashInfer workspace attention needs {5 * MIB + 4096} bytes (6 MiB) and holds "
        f"{MIB} bytes; the GPU has no room to grow it: CUDA out of memory"
    )
    assert workspace.tensor.numel() == MIB and workspace.tensor.data_ptr() == before, (
        "a plan made before this one still runs on the buffer it was made for"
    )


@pytest.mark.parametrize("message", [
    "The batch size should be fixed during the lifecycle of the wrapper",
    # FlashInfer's own int workspace, which this buffer has no part in
    _overflow("batch_prefill_request_indices", 9 * MIB, MIB),
])
def test_other_planner_errors_are_not_retried(message):
    workspace = _workspace()
    calls = []

    def plan():
        calls.append(1)
        raise RuntimeError(message)

    with pytest.raises(RuntimeError) as err:
        workspace.plan(plan)
    assert str(err.value) == message
    assert len(calls) == 1
    assert workspace.tensor.numel() == MIB


class _NativeWrapper:
    """A FlashInfer wrapper as far as a plan goes, asking for ``asks`` of its workspace."""

    asks = 5 * MIB + 4096
    built: list[_NativeWrapper] = []

    def __init__(self, workspace_buffer, *args, **kwargs):
        self.workspace = workspace_buffer
        self.plans = 0
        type(self).built.append(self)

    def plan(self, *args, **kwargs):
        self.plans += 1
        _Planner(self.workspace, type(self).asks).plan()


@pytest.fixture
def native(monkeypatch):
    _NativeWrapper.asks = 5 * MIB + 4096
    _NativeWrapper.built = []
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        __version__="0.7.2",
        BatchPrefillWithPagedKVCacheWrapper=_NativeWrapper,
        BatchDecodeWithPagedKVCacheWrapper=_NativeWrapper,
        BatchPrefillWithRaggedKVCacheWrapper=_NativeWrapper,
        mla=SimpleNamespace(BatchMLAPagedAttentionWrapper=_NativeWrapper),
    ))
    return _NativeWrapper


def _one_row() -> dict:
    return dict(
        paged_kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
        paged_kv_indices=torch.tensor([3], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([1], dtype=torch.int32),
    )


@pytest.mark.parametrize("wrapper_class, extra", [
    (FlashInferPrefillWrapper, dict(qo_indptr=torch.tensor([0, 1], dtype=torch.int32))),
    (FlashInferDecodeWrapper, {}),
])
def test_the_paged_wrappers_plan_through_their_workspace(native, wrapper_class, extra):
    workspace = _workspace()
    wrapper = wrapper_class(workspace, num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16, device=CPU)
    assert wrapper.attn_wrapper.workspace is workspace.tensor
    wrapper.plan(**_one_row(), **extra)
    assert wrapper.attn_wrapper.plans == 2
    assert workspace.tensor.numel() >= 5 * MIB


def test_the_ragged_wrapper_grows_as_it_primes_its_bucket(native):
    workspace = _workspace()
    wrapper = FlashInferRaggedPrefillWrapper(
        workspace, num_qo_heads=2, num_kv_heads=2, head_dim=64, max_num_segments=2, max_total_tokens=16,
        device=CPU, accelerator_graph=True,
    )
    assert wrapper.attn_wrapper.plans == 2
    assert workspace.tensor.numel() >= 5 * MIB


class _Ragged:
    def __init__(self, **config):
        config = dict(num_qo_heads=2, num_kv_heads=2, head_dim=64, **config)
        self.manager = FlashInferRaggedManager(
            device=CPU, dtype=torch.float32, config=RaggedAttentionConfig(**config), key="dit_attn",
        )

    def plan(self, bs: int, tokens: int, slot: int = 0) -> None:
        rids = list(range(bs))
        segments = tuple(Segment(rid, "main", tokens // bs) for rid in rids)
        bucket = BucketKey(graph_walk="gen", cg_key_info=None, bs=bs, num_tokens=tokens)
        self.manager.plan(AttentionStep(segments=segments, causal=False), StepContext(
            request_ids=tuple(rids), graph_walk="gen", slot=slot, capture=True,
            slot_lease=SlotLease(slot=slot, bucket=bucket),
        ))


def test_a_managers_graphs_share_one_buffer_at_its_largest_plan(native):
    """Buckets lead with batch size at capture, so a later one can ask for more than the first."""
    ragged = _Ragged()
    native.asks = MIB // 2
    ragged.plan(bs=4, tokens=4)
    native.asks = 9 * MIB
    ragged.plan(bs=1, tokens=64, slot=1)
    small, large = native.built
    assert small.workspace is large.workspace is ragged.manager._workspace.tensor
    assert small.workspace.numel() >= 9 * MIB


def test_a_manager_refuses_to_move_a_workspace_past_the_seal(native):
    ragged = _Ragged()
    native.asks = MIB // 2
    ragged.plan(bs=1, tokens=8)
    ragged.manager.seal_capture_buffers()
    native.asks = 3 * MIB
    with pytest.raises(RuntimeError, match="dit_attn needs.*captured graph can hold its address"):
        ragged.plan(bs=2, tokens=16)


_FLASHINFER_MANAGERS = [
    FlashInferManager, FlashInferCrossManager, FlashInferMLAManager, DenseAttentionManager,
    FlashInferRaggedManager, FlashInferRaggedCrossManager, FlashInferRaggedBlockCausalManager,
]


@pytest.mark.parametrize("manager_class", _FLASHINFER_MANAGERS, ids=lambda cls: cls.__name__)
def test_every_flashinfer_manager_seals_its_workspace_through_the_base(manager_class):
    """The seal is the base's, so a manager can't hold a workspace the engine doesn't seal."""
    assert manager_class.seal_capture_buffers is AttentionResource.seal_capture_buffers
    manager = manager_class.__new__(manager_class)
    manager._workspace = _workspace()
    manager.seal_capture_buffers()
    assert manager._workspace.sealed


def _kv(**config) -> PagedKVConfig:
    return PagedKVConfig(**dict(
        num_layers=1, head_dim=64, num_qo_heads=2, num_kv_heads=2, page_size=128, max_num_pages=4, max_seq_len=256,
    ) | config)


def test_captured_page_capacity_covers_shared_prefixes_and_dense_positions():
    """Rows sharing cached prefix pages can name more pages than the pool holds, and a single row
    (like Bagel writing an image at one position) can hold more pages than ``max_seq_len`` implies."""
    shared = _kv(max_num_pages=32, page_size=16, max_seq_len=4096)
    assert captured_page_capacity(8, 8, shared) >= 8 * 6
    dense = _kv(max_num_pages=32, page_size=16, max_seq_len=64)
    assert captured_page_capacity(1, 1, dense) >= 20


@pytest.mark.parametrize("build, eager_step", [
    (lambda: FlashInferManager("kv", CPU, torch.bfloat16, _kv()),
     lambda manager: manager._eager_wrapper("main", False, slot=0)),
    (lambda: FlashInferBlockCausalManager(16, kv_cache="kv", device=CPU, dtype=torch.bfloat16, kv_config=_kv()),
     lambda manager: manager._eager_wrapper("main", False, slot=0)),
    (lambda: FlashInferCrossManager(
        kv_cache="kv", query_kv_cache="query_kv", context_label="main", device=CPU, dtype=torch.bfloat16,
        kv_config=_kv()),
     lambda manager: manager._wrapper_for("main", None, 1, 0)),
    (lambda: FlashInferMLAManager("kv", CPU, torch.bfloat16, _kv(
        layout=KVLayout.MLA, kv_lora_rank=32, qk_rope_head_dim=0), sm_scale=0.1),
     lambda manager: manager._eager_wrapper("main", slot=0)),
    (lambda: FlashInferRaggedManager(CPU, torch.bfloat16, RaggedAttentionConfig(2, 2, 64), "dit_attn"),
     lambda manager: manager._wrapper_for(None, 0, "main")),
], ids=["paged", "block-causal", "cross", "mla", "ragged"])
def test_an_eager_step_allocates_no_workspace(monkeypatch, native, build, eager_step):
    """An allocation while serving can fail on one rank of a TP group alone, which hangs the others."""
    held, init = [], Workspace.__init__
    monkeypatch.setattr(Workspace, "__init__", lambda self, *args: held.append(self) or init(self, *args))
    manager = build()
    manager.seal_capture_buffers()
    at_boot = list(held)
    eager_step(manager)
    assert held == at_boot, "the step allocated one"
    assert all(workspace.sealed for workspace in held)


@pytest.mark.parametrize("spec_class, config_class", [
    (AttentionSpec, AttentionConfig), (CrossAttentionSpec, CrossAttentionConfig),
])
def test_yaml_refuses_a_kernel_whose_plan_never_reports_its_scratch(spec_class, config_class):
    """FlashInfer's trtllm-gen decode takes the rest of the buffer it is given, whatever its size."""
    spec = spec_class(resource_key="attn", nodes={"LLM"}, config=config_class(kv_cache="kv"))
    with pytest.raises(ValueError, match="must be auto, fa2 or fa3 over a KV pool; got 'trtllm-gen'"):
        spec.apply_yaml_overrides(flashinfer_backend="trtllm-gen")
    spec.apply_yaml_overrides(flashinfer_backend="fa2")
    assert spec.config.flashinfer_backend == "fa2"
    spec.apply_yaml_overrides(backend="dense", flashinfer_backend="cudnn")
    assert spec.config.flashinfer_backend == "cudnn", "the dense backend runs the ragged kernels"


def test_the_engine_grows_and_seals_between_sizing_and_capture(monkeypatch):
    """A growth during sizing moves wrappers whose only graphs were thrown away; one during
    capture would free memory a recorded graph reads."""
    events = []

    class _Runner:
        any_graphs = False
        dropped_buckets = ()
        recompile_limit = None

        def __init__(self, **kwargs):
            pass

        def prepare_for_capture(self):
            events.append("prepare")

        def warmup_and_capture(self, planned):
            events.append("capture")

    class _Resource(StubResource):
        sequence_bytes = 1

        def grow(self, sequences):
            events.append("grow")

        def seal_capture_buffers(self):
            events.append("seal")

    mgmt = make_mgmt(SimpleNamespace(warmup_compiles=lambda: None, resident_walks=frozenset))
    mgmt._slots.num_slots = 2
    engine = make_engine(
        _resources={"attn": _Resource()}, _submodules={"dit": mgmt}, _resource_nodes={"attn": {"dit"}},
    )
    monkeypatch.setattr(engine_mod, "AcceleratorGraphRunner", _Runner)
    monkeypatch.setattr(engine, "_compile_regions", lambda: None, raising=False)
    monkeypatch.setattr(engine, "_build_piecewise_runners", lambda *args: {}, raising=False)
    plan = engine_mod.CapturePlan({"dit": {1}, "dit piecewise": set()}, {}, {}, 0, room=1, sized=frozenset({"dit"}))
    monkeypatch.setattr(engine, "_plan_captures", lambda *args: events.append("size") or plan, raising=False)
    monkeypatch.setattr(engine, "_capture_into", lambda plan, pool: nullcontext(), raising=False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 0))
    monkeypatch.setattr(engine, "_compile_submodules", lambda limits: None, raising=False)
    engine.warmup()
    assert events == ["prepare", "size", "grow", "seal", "capture"]


# ---------------------------------------------------------------------------------------- real planner

needs_flashinfer_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and FlashInfer")
GPU = torch.device("cuda") if torch.cuda.is_available() else CPU
HEADS, HEAD_DIM, SEGMENTS, TOKENS = 24, 128, 4, 4096
ROOMY = 2048 * MIB


def _ragged_gpu(workspace) -> FlashInferRaggedPrefillWrapper:
    return FlashInferRaggedPrefillWrapper(
        workspace, num_qo_heads=HEADS, num_kv_heads=HEADS, head_dim=HEAD_DIM, max_num_segments=SEGMENTS,
        max_total_tokens=TOKENS, device=GPU, accelerator_graph=True, backend="fa2",
    )


def _small_workspace() -> Workspace:
    return Workspace(torch.empty(MIB, dtype=torch.uint8, device=GPU), "test")


def _qkv():
    gen = torch.Generator(device=GPU).manual_seed(0)
    return [torch.randn(TOKENS, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=GPU, generator=gen) for _ in range(3)]


def _layout() -> torch.Tensor:
    return torch.tensor([0, 512, 2048, 2048, TOKENS], dtype=torch.int32)


@needs_flashinfer_gpu
def test_flashinfers_overflow_reads_as_the_bytes_it_needs():
    pytest.importorskip("flashinfer")
    from flashinfer.prefill import get_batch_prefill_module

    workspace = _small_workspace()
    _ragged_gpu(workspace)
    module = get_batch_prefill_module(
        "fa2", torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32, HEAD_DIM, HEAD_DIM, 0, False, False, False,
    )
    per_segment = TOKENS // SEGMENTS
    cu = torch.arange(SEGMENTS + 1, dtype=torch.int32) * per_segment
    lens = torch.full((SEGMENTS,), per_segment, dtype=torch.int32)
    # the fa2 module's arguments as FlashInfer's own caller passes them, defaults included
    need, _ = module.workspace_size(
        workspace.tensor, cu, cu, lens, TOKENS, SEGMENTS, HEADS, HEADS, 1, True, HEAD_DIM, HEAD_DIM,
        False, -1, -1, False, 0, 0, False,
    )
    # at least what FlashInfer's own query says, and less than a MiB over it
    assert need <= workspace.tensor.numel() < need + MIB


@needs_flashinfer_gpu
def test_a_sealed_buffer_reports_flashinfers_number():
    pytest.importorskip("flashinfer")
    workspace = Workspace(torch.empty(MIB, dtype=torch.uint8, device=GPU), "test")
    workspace.seal()
    with pytest.raises(RuntimeError, match=r"needs \d+ bytes"):
        _ragged_gpu(workspace)


@needs_flashinfer_gpu
def test_a_gpu_with_no_room_leaves_the_workspace_what_it_held():
    workspace = _small_workspace()
    planner = _Planner(workspace.tensor, 2 * torch.cuda.get_device_properties(GPU).total_memory)
    with pytest.raises(RuntimeError, match=r"the GPU has no room to grow it: CUDA out of memory") as err:
        workspace.plan(planner.plan)
    assert f"and holds {MIB} bytes" in str(err.value)
    assert workspace.tensor.numel() == MIB and workspace.tensor.device.type == "cuda"


@needs_flashinfer_gpu
def test_a_grown_workspace_attends_as_a_roomy_one_and_a_graph_replays_it():
    pytest.importorskip("flashinfer")
    q, k, v = _qkv()
    grown = _ragged_gpu(_small_workspace())
    roomy = _ragged_gpu(Workspace(torch.empty(ROOMY, dtype=torch.uint8, device=GPU), "test"))
    for wrapper in (grown, roomy):
        wrapper.plan(_layout())
    want = roomy.run(q, k, v)
    assert torch.equal(grown.run(q, k, v), want)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grown.run(q, k, v)
    out.zero_()
    graph.replay()
    assert torch.equal(out, want)


@needs_flashinfer_gpu
def test_a_captured_paged_wrapper_grows_on_its_first_plan_and_its_later_plans_go_direct(monkeypatch):
    pytest.importorskip("flashinfer")
    # the direct path reads the workspace off the planner arguments, whatever the installed version
    monkeypatch.setattr(wrappers_mod, "_direct_plan_supported", lambda wrapper: True)
    workspace = _small_workspace()
    # a kv length that takes the split path; a one-row bucket of 4096 tokens at 24 heads wants tens of MiB
    wrapper = FlashInferPrefillWrapper(
        workspace, num_qo_heads=HEADS, num_kv_heads=HEADS, head_dim=HEAD_DIM, page_size=128, batch_size=1,
        max_total_tokens=TOKENS, max_num_pages=64, device=GPU, accelerator_graph=True, backend="fa2",
    )
    layout = dict(
        qo_indptr=torch.tensor([0, TOKENS], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, 32], dtype=torch.int32),
        paged_kv_indices=torch.arange(32, dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([128], dtype=torch.int32),
        kv_lens=torch.tensor([TOKENS], dtype=torch.int32),
    )
    wrapper.plan(dtype=torch.bfloat16, **layout)
    size = workspace.tensor.numel()
    assert size > MIB
    assert wrapper._planner_args is not None and wrapper._planner_args[0] is workspace.tensor
    plans = []
    real_direct = wrapper._plan_direct
    monkeypatch.setattr(wrapper, "_plan_direct", lambda *args: (plans.append(1), real_direct(*args)))
    wrapper.plan(dtype=torch.bfloat16, **layout)
    assert plans and workspace.tensor.numel() == size
    torch.cuda.synchronize()


def _kibibyte() -> Workspace:
    return Workspace(torch.empty(1024, dtype=torch.uint8, device=GPU), "test")


def _paged_rows() -> dict:
    return dict(
        paged_kv_indptr=torch.tensor([0, 2, 4], dtype=torch.int32),
        paged_kv_indices=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([16, 16], dtype=torch.int32),
    )


def _plan_prefill(workspace):
    wrapper = FlashInferPrefillWrapper(
        workspace, num_qo_heads=8, num_kv_heads=8, head_dim=64, page_size=16, batch_size=2, max_total_tokens=32,
        max_num_pages=8, device=GPU, accelerator_graph=True, backend="fa2",
    )
    return lambda: wrapper.plan(qo_indptr=torch.tensor([0, 16, 32], dtype=torch.int32), **_paged_rows())


def _plan_decode(workspace):
    wrapper = FlashInferDecodeWrapper(
        workspace, num_qo_heads=8, num_kv_heads=8, head_dim=64, page_size=16, batch_size=2,
        max_num_pages=8, device=GPU, accelerator_graph=True, backend="fa2",
    )
    return lambda: wrapper.plan(**_paged_rows())


def _plan_mixed(workspace):
    wrapper = FlashInferMixedWrapper(
        workspace_buffer=workspace, num_qo_heads=8, num_kv_heads=8, head_dim=64,
        page_size=16, batch_size=2, max_total_tokens=32, max_num_pages=8, max_prefill_rows=1, device=GPU,
        backend="fa2",
    )
    return lambda: wrapper.plan(qo_indptr=torch.tensor([0, 1, 32], dtype=torch.int32), **_paged_rows())


def _plan_ragged(workspace):
    wrapper = FlashInferRaggedPrefillWrapper(
        workspace, num_qo_heads=8, num_kv_heads=8, head_dim=64, max_num_segments=2, max_total_tokens=32,
        device=GPU, accelerator_graph=True, backend="fa2",
    )
    return lambda: wrapper.plan(torch.tensor([0, 8, 32], dtype=torch.int32))


def _plan_ragged_cross(workspace):
    wrapper = FlashInferRaggedCrossPrefillWrapper(
        workspace, num_qo_heads=8, num_kv_heads=8, head_dim=64, max_num_segments=2, max_total_tokens=32,
        device=GPU, accelerator_graph=True, backend="fa2",
    )
    return lambda: wrapper.plan(
        torch.tensor([0, 8, 16], dtype=torch.int32), torch.tensor([0, 16, 32], dtype=torch.int32),
    )


def _plan_block_causal(workspace):
    wrapper = RaggedBlockCausalWrapper(
        workspace, num_qo_heads=8, num_kv_heads=8, head_dim=64, block_size=8, max_num_segments=2,
        max_total_tokens=32, device=GPU, accelerator_graph=True, backend="fa2",
    )
    return lambda: wrapper.plan([16, 16])


def _plan_mla(workspace):
    wrapper = FlashInferMLAWrapper(
        workspace, num_qo_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, page_size=64, sm_scale=192 ** -0.5,
        batch_size=2, max_num_pages=8, device=GPU, use_cuda_graph=True,
    )
    return lambda: wrapper.plan(
        qo_indptr=torch.tensor([0, 16, 32], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, 1, 2], dtype=torch.int32),
        paged_kv_indices=torch.tensor([1, 2], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([16, 16], dtype=torch.int32),
    )


@needs_flashinfer_gpu
@pytest.mark.parametrize("build", [
    _plan_prefill, _plan_decode, _plan_mixed, _plan_ragged, _plan_ragged_cross, _plan_block_causal, _plan_mla,
])
def test_every_wrapper_grows_on_the_real_planner_and_its_next_plan_fits(build):
    pytest.importorskip("flashinfer")
    workspace = _kibibyte()
    plan = build(workspace)
    plan()
    size = workspace.tensor.numel()
    assert size > 1024
    # under a graph a plan's need doesn't move with its layout, so nothing later grows it
    plan()
    assert workspace.tensor.numel() == size
    torch.cuda.synchronize()


def _int32(values) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int32)


def _eager_plans(workspace, kv_heads: int, group: int, rows: tuple[int, ...], dim: int, pages: int):
    """One eager plan of ``rows`` on each FA2 kernel, every request reading ``pages`` pages."""
    n = len(rows)
    geometry = dict(num_qo_heads=kv_heads * group, num_kv_heads=kv_heads, head_dim=dim, device=GPU, backend="fa2")
    qo = _int32([0, *itertools.accumulate(rows)])
    paged = dict(
        paged_kv_indptr=_int32(range(0, pages * n + 1, pages)), paged_kv_indices=_int32([0] * (pages * n)),
        paged_kv_last_page_len=_int32([128] * n),
    )
    FlashInferPrefillWrapper(workspace, page_size=128, **geometry).plan(qo_indptr=qo, causal=False, **paged)
    FlashInferRaggedCrossPrefillWrapper(workspace, **geometry).plan(qo, paged["paged_kv_indptr"] * 128)
    for tensor_cores in (True, False):
        if tensor_cores or group != 7:  # which CUDA-core decode has no kernel for
            FlashInferDecodeWrapper(
                workspace, page_size=128, use_tensor_cores=tensor_cores, **geometry,
            ).plan(**paged)
    FlashInferMLAWrapper(
        workspace, num_qo_heads=kv_heads * group, kv_lora_rank=512, qk_rope_head_dim=64, page_size=128, sm_scale=0.1,
        device=GPU,
    ).plan(qo_indptr=qo, causal=False, **paged)


@needs_flashinfer_gpu
@pytest.mark.parametrize("kv_heads, group", EAGER_HEADS)
def test_no_real_eager_plan_outgrows_what_a_workspace_starts_at(kv_heads, group):
    pytest.importorskip("flashinfer")
    workspace = Workspace.for_device(GPU, "test", group)
    workspace.seal()  # as at boot, so a plan that needs more raises
    for rows, dim, pages in itertools.product(EAGER_ROWS, (64, 128), (1, 7, 300)):
        _eager_plans(workspace, kv_heads, group, rows, dim, pages)
    torch.cuda.synchronize()


@needs_flashinfer_gpu
def test_graphs_on_one_workspace_replay_as_on_their_own():
    """Two slots' graphs, planned one ahead of the other and replayed back to back, as the worker runs them."""
    pytest.importorskip("flashinfer")
    q, k, v = _qkv()
    layouts = [_layout(), torch.tensor([0, 1024, 1024, 3072, TOKENS], dtype=torch.int32)]
    want = []
    for layout in layouts:
        alone = _ragged_gpu(_small_workspace())
        alone.plan(layout)
        want.append(alone.run(q, k, v).clone())

    shared = _small_workspace()
    wrappers = [_ragged_gpu(shared) for _ in layouts]
    graphs, outs = [], []
    for wrapper, layout in zip(wrappers, layouts, strict=True):
        wrapper.plan(layout)
        wrapper.run(q, k, v)
    for wrapper in wrappers:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs.append(wrapper.run(q, k, v))
        graphs.append(graph)
    for _ in range(3):
        for wrapper, layout in zip(wrappers, layouts, strict=True):
            wrapper.plan(layout)
        for graph in graphs:
            graph.replay()
    assert all(torch.equal(out, expected) for out, expected in zip(outs, want, strict=True))


def _shared_decode(rows: int, shared: int, page_size: int = 16) -> StepContext:
    from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, PagedIndptrs, SequenceView

    rids = tuple(f"r{i}" for i in range(rows))
    pages = list(range(1, shared + 1))
    views = [
        SequenceView(request_id=rid, label="main", page_idxs=pages, length=shared * page_size, to_compute=1)
        for rid in rids
    ]
    indptrs = PagedIndptrs(
        qo_indptr=torch.arange(rows + 1, dtype=torch.int32),
        paged_kv_indptr=torch.arange(rows + 1, dtype=torch.int32) * shared,
        paged_kv_indices=torch.tensor(pages * rows, dtype=torch.int32),
        paged_kv_last_page_len=torch.full((rows,), page_size, dtype=torch.int32),
    )
    ctx = StepContext(
        request_ids=rids, graph_walk="decode", slot=0, capture=False,
        slot_lease=SlotLease(slot=0, bucket=BucketKey(graph_walk="decode", bs=rows, num_tokens=rows)),
    )
    ctx.plan_results = {"kv": KVPlanOutputs({"main": KVPlanOutput(cpu_indptrs=indptrs, views=views)})}
    return ctx


@needs_flashinfer_gpu
def test_rows_sharing_a_prefix_plan_past_the_pool_under_a_captured_graph():
    """Rows sharing cached prefix pages can name more pages than the pool holds, and a single row
    (e.g. Bagel writing an image at one position) can hold more pages than ``max_seq_len`` implies."""
    pytest.importorskip("flashinfer")
    pool, page_size, rows, shared = 32, 16, 8, 6
    assert rows * shared > pool
    mgr = FlashInferManager(
        kv_cache="kv", device=GPU, dtype=torch.bfloat16,
        kv_config=_kv(head_dim=128, max_num_pages=pool, page_size=page_size, max_seq_len=4096),
    )
    mgr.plan(AttentionStep(causal=True), _shared_decode(rows, shared, page_size))

    long_row = 20
    assert long_row * page_size > 64
    dense = FlashInferManager(
        kv_cache="kv", device=GPU, dtype=torch.bfloat16,
        kv_config=_kv(head_dim=128, max_num_pages=pool, page_size=page_size, max_seq_len=64),
    )
    dense.plan(AttentionStep(causal=True), _shared_decode(1, long_row, page_size))
