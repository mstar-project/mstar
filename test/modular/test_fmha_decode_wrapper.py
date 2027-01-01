"""The fmha decode wrapper: which captures take it, what its plan stages, and on a
GPU its output against the paged decode kernel it stands in for."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mstar import platforms
from mstar.engine.resources.attn import flashinfer as fi_mod
from mstar.engine.resources.attn import kernels as kernels_mod
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep, AttnBackend
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.attn.wrappers import FmhaDecodeWrapper, fmha_decode_applies
from mstar.engine.resources.base import CGSlotKey, EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.format import KVQuant
from mstar.engine.resources.kv.plan import PagedIndptrs
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.platforms import CudaPlatform

_CUDA = torch.device("cuda")
_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize(
    "capability, expected",
    [((10, 3), True), ((10, 0), True), ((9, 0), False), ((12, 0), False), (None, False)],
)
def test_guard_is_blackwell_only(monkeypatch, capability, expected):
    monkeypatch.setattr(
        kernels_mod, "current_platform",
        SimpleNamespace(cuda_capability=lambda device=None: capability),
    )
    assert fmha_decode_applies(_CUDA) is expected


def test_guard_refuses_cpu():
    assert not fmha_decode_applies(torch.device("cpu"))


def _cpu_wrapper(monkeypatch, batch_size=3, max_seq_len=1024, page_size=128):
    pytest.importorskip("flashinfer")
    import flashinfer.utils as fi_utils

    monkeypatch.setattr(fi_utils, "get_device_sm_count", lambda device: 100)
    monkeypatch.setattr(
        fi_utils, "_get_trtllm_gen_multi_ctas_kv_counter_buffer",
        lambda *args: torch.zeros(4, dtype=torch.uint8),
    )
    return FmhaDecodeWrapper(
        workspace_buffer=Workspace(torch.zeros(4, dtype=torch.uint8), "test"),
        num_qo_heads=16, num_kv_heads=4, head_dim=256, page_size=page_size,
        batch_size=batch_size, max_seq_len=max_seq_len, device=torch.device("cpu"),
    )


def test_plan_stages_each_row_pages_and_lengths(monkeypatch):
    wrapper = _cpu_wrapper(monkeypatch)
    wrapper.plan(
        paged_kv_indptr=torch.tensor([0, 2, 3, 6], dtype=torch.int32),
        paged_kv_indices=torch.tensor([7, 8, 0, 4, 5, 6], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([10, 1, 128], dtype=torch.int32),
        kv_lens=torch.tensor([138, 1, 384], dtype=torch.int32),
        window_left=5,
    )
    table = wrapper._table.numpy()
    assert table[0, :2].tolist() == [7, 8]
    assert table[1, 0] == 0
    assert table[2, :3].tolist() == [4, 5, 6]
    assert wrapper._lens.tolist() == [138, 1, 384]
    assert wrapper._window_left == 5


def test_plan_derives_lengths_when_not_given(monkeypatch):
    wrapper = _cpu_wrapper(monkeypatch, batch_size=2)
    wrapper.plan(
        paged_kv_indptr=torch.tensor([0, 2, 3], dtype=torch.int32),
        paged_kv_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([5, 9], dtype=torch.int32),
    )
    assert wrapper._lens.tolist() == [133, 9]


def test_table_is_wide_enough_for_the_longest_request(monkeypatch):
    wrapper = _cpu_wrapper(monkeypatch, batch_size=1, max_seq_len=1000)
    assert wrapper._max_seq_len == 1024
    assert wrapper._table.shape == (1, 1024 // 128 + 1)
    indices = np.arange(8, dtype=np.int32)
    wrapper.plan(
        paged_kv_indptr=torch.tensor([0, 8], dtype=torch.int32),
        paged_kv_indices=torch.from_numpy(indices),
        paged_kv_last_page_len=torch.tensor([128], dtype=torch.int32),
    )
    assert wrapper._table[0, :8].tolist() == indices.tolist()


def test_plan_refuses_another_batch_size(monkeypatch):
    wrapper = _cpu_wrapper(monkeypatch, batch_size=2)
    with pytest.raises(ValueError, match="captured for 2"):
        wrapper.plan(
            paged_kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
            paged_kv_indices=torch.tensor([1], dtype=torch.int32),
            paged_kv_last_page_len=torch.tensor([1], dtype=torch.int32),
        )


def test_a_kernel_that_will_not_launch_says_no(monkeypatch):
    wrapper = _cpu_wrapper(monkeypatch)

    def missing(self, q, kv_cache_layer):
        raise RuntimeError("Missing TRTLLM-GEN kernel (decode)")

    monkeypatch.setattr(FmhaDecodeWrapper, "run", missing)
    assert not wrapper.has_kernel(256, 16)


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, torch.AcceleratorError])
def test_a_failed_device_does_not_look_like_a_missing_kernel(monkeypatch, error):
    wrapper = _cpu_wrapper(monkeypatch)

    def fail(self, q, kv_cache_layer):
        raise error("device failure")

    monkeypatch.setattr(FmhaDecodeWrapper, "run", fail)
    with pytest.raises(error, match="device failure"):
        wrapper.has_kernel(256, 16)


def test_a_faulted_device_whose_launch_raises_a_bare_error_does_not_either(monkeypatch):
    """FlashInfer checks its descriptors with an error of its own (``Check failed: false``), which says nothing of the
    fault behind it."""
    wrapper = _cpu_wrapper(monkeypatch)
    zeros = torch.zeros

    def launch(self, q, kv_cache_layer):
        raise RuntimeError("Check failed: false")

    def on_the_cpu(*args, device, **kwargs):
        return zeros(*args, **kwargs)

    def faulted(device):
        raise torch.AcceleratorError("an illegal memory access was encountered")

    monkeypatch.setattr(FmhaDecodeWrapper, "run", launch)
    assert not wrapper.has_kernel(256, 16), "with nothing wrong on the device it is a missing kernel"
    wrapper._table = SimpleNamespace(device=_CUDA)
    monkeypatch.setattr(torch, "zeros", on_the_cpu)
    monkeypatch.setattr(torch.cuda, "synchronize", faulted)
    with pytest.raises(torch.AcceleratorError, match="illegal memory access"):
        wrapper.has_kernel(256, 16)


class _Recorder:
    def __init__(self, has_kernel=True, **kwargs):
        self.kwargs = kwargs
        self._has = has_kernel

    def has_kernel(self, head_dim, num_qo_heads):
        return self._has


def _manager(monkeypatch, decode_fmha, has_kernel=True, applies=True, dtype=torch.bfloat16, window=None,
             sm_scale=None, pages=None, quant=None, **pool):
    built = {}

    def decode(**kwargs):
        built["paged"] = kwargs
        return SimpleNamespace(kind="paged")

    monkeypatch.setattr(fi_mod, "FlashInferDecodeWrapper", decode)
    monkeypatch.setattr(
        fi_mod, "FmhaDecodeWrapper", lambda **kw: _Recorder(has_kernel=has_kernel, **kw),
    )
    # an NVIDIA process: on ROCm no attention decodes on fmha, whatever the guard says
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    monkeypatch.setattr(kernels_mod, "fmha_decode_applies", lambda device: applies)
    config = PagedKVConfig(
        num_layers=1, num_kv_heads=4, head_dim=256, max_seq_len=1024, num_qo_heads=16, dtype=pages, **pool,
    )
    # an fp8 pool leaves `dtype` as the dtype it reads and writes
    config.quant = quant and KVQuant.from_yaml(quant, 1, 4)
    manager = FlashInferManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=dtype, kv_config=config,
        decode_fmha=decode_fmha,
        sliding_window=window,
        sm_scale=sm_scale,
    )
    # what `bind_dependencies` reads off the pool, and whether the attention asked it to clear
    pool = SimpleNamespace(placement=None, clear_grants=lambda: built.update(clears=True))
    manager.bind_dependencies({"kv": pool})
    return manager, built


def _decode_lease(bs=16):
    return SlotLease(bucket=BucketKey(graph_walk="decode", bs=bs, num_tokens=bs), slot=0)


def test_captured_decode_takes_fmha_when_asked(monkeypatch):
    manager, built = _manager(monkeypatch, decode_fmha=True)
    wrapper = manager._cg_wrapper(_decode_lease(), "main", 16, False)
    assert isinstance(wrapper, _Recorder)
    assert wrapper.kwargs["batch_size"] == 16 and wrapper.kwargs["max_seq_len"] == 1024
    # a config that leaves page_size to the pool still hands the wrapper the pool's page
    assert wrapper.kwargs["page_size"] == manager._kv_config.tokens_per_page
    assert built == {"clears": True}


def test_a_lengths_only_step_schedules_only_the_slot_whose_kernel_needs_it(monkeypatch):
    """Each slot's capture picks its own kernel, so a bucket's two slots can differ: the paged one takes its schedule
    from the host each step, and the fmha one's graph plans it whole."""
    manager, _ = _manager(monkeypatch, decode_fmha=True)
    bucket, scheduled = _decode_lease(bs=2).bucket, []
    wrappers = [
        SimpleNamespace(plans_in_graph=True),  # as `FmhaDecodeWrapper`, which has no `plan_schedule`
        SimpleNamespace(plans_in_graph=False, plan_schedule=lambda *args: scheduled.append(args)),
    ]
    indptrs = PagedIndptrs(*(torch.tensor(x, dtype=torch.int32) for x in ([0, 1, 2], [0, 1, 2], [3, 4], [5, 6])),
                           kv_lens=torch.tensor([5, 6], dtype=torch.int32))
    for slot, wrapper in enumerate(wrappers):
        manager._cg_plan_states[CGSlotKey(bucket=bucket, slot=slot, label="main")] = wrapper
        ctx = StepContext(
            request_ids=(1, 2), graph_walk="decode", slot=slot, capture=False,
            slot_lease=SlotLease(bucket=bucket, slot=slot),
            resident=SimpleNamespace(host_plan_free=set(), lengths_only={(bucket, "kv")}),
            plan_results={"kv": {"main": SimpleNamespace(cpu_indptrs=indptrs)}},
        )
        manager.plan(AttentionStep(), ctx)
        assert manager._current_plan_states == {"main": wrapper} and len(scheduled) == slot


def _fmha_on_100_sms(monkeypatch, **config):
    pytest.importorskip("flashinfer")
    import flashinfer.utils as fi_utils

    monkeypatch.setattr(fi_utils, "get_device_sm_count", lambda device: 100)
    monkeypatch.setattr(
        fi_utils, "_get_trtllm_gen_multi_ctas_kv_counter_buffer", lambda *args: torch.zeros(4, dtype=torch.uint8),
    )
    manager, _ = _manager(monkeypatch, decode_fmha=True, **config)
    monkeypatch.setattr(fi_mod, "FmhaDecodeWrapper", FmhaDecodeWrapper)
    monkeypatch.setattr(FmhaDecodeWrapper, "has_kernel", lambda self, head_dim, num_qo_heads: True)
    return manager, manager._cg_wrapper(_decode_lease(), "main", 16, False)


def test_fmha_attends_at_the_resources_softmax_scale(monkeypatch):
    """A model's own scale (Muse Glimmer's) reaches the captured fmha kernel, as
    it does the paged one."""
    _, wrapper = _fmha_on_100_sms(monkeypatch, sm_scale=0.5)
    assert wrapper._scale == 0.5


def test_fmha_reserves_the_scratch_its_kernel_never_checks(monkeypatch):
    manager, _ = _fmha_on_100_sms(monkeypatch)
    head_dim = 256
    held = manager._workspace.tensor.numel()
    assert held >= 100 * 256 * (8 + 2 * head_dim), "the kernel would write past it"


@pytest.mark.parametrize(
    "decode_fmha, has_kernel, applies",
    [(False, True, True), (True, False, True), (True, True, False)],
)
def test_captured_decode_keeps_the_paged_kernel_otherwise(monkeypatch, decode_fmha, has_kernel, applies):
    manager, built = _manager(monkeypatch, decode_fmha, has_kernel, applies)
    wrapper = manager._cg_wrapper(_decode_lease(), "main", 16, False)
    assert wrapper.kind == "paged" and built.keys() == {"paged"}


def test_a_kernel_that_is_missing_is_asked_for_once(monkeypatch):
    """Offline, each ask waits about a minute for the download to give up, and every captured batch size would ask."""
    asked = []
    manager, _ = _manager(monkeypatch, decode_fmha=True)
    monkeypatch.setattr(_Recorder, "has_kernel", lambda self, *shape: asked.append(shape) or False)
    for label in ("main", "other"):
        assert manager._cg_wrapper(_decode_lease(), label, 16, False).kind == "paged"
    assert len(asked) == 1


@pytest.mark.parametrize(
    "kwargs", [
        dict(dtype=torch.float16), dict(window=8), dict(page_size=192), dict(layout=KVLayout.INTERLEAVED),
        dict(pages=torch.float16), dict(quant={"format": "fp8_e4m3fn"}),
    ],
)
def test_what_the_fmha_kernel_cannot_read_keeps_the_paged_one(monkeypatch, kwargs):
    manager, built = _manager(monkeypatch, decode_fmha=True, **kwargs)
    wrapper = manager._cg_wrapper(_decode_lease(), "main", 16, False)
    assert wrapper.kind == "paged" and built


@pytest.mark.parametrize("overrides, kind", [
    ({}, "fmha"), ({"flashinfer_backend": "fa2"}, "fmha"), ({"decode_fmha": False}, "paged"),
])
def test_an_attention_decodes_on_it_unless_the_deployment_turns_it_off(monkeypatch, overrides, kind):
    monkeypatch.setenv("MSTAR_WORKSPACE_BUFFER_MB", "1")
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    monkeypatch.setattr(kernels_mod, "fmha_decode_applies", lambda device: True)
    monkeypatch.setattr(fi_mod, "FlashInferDecodeWrapper", lambda **kwargs: SimpleNamespace(kind="paged"))
    monkeypatch.setattr(fi_mod, "FmhaDecodeWrapper", lambda **kwargs: SimpleNamespace(
        kind="fmha", has_kernel=lambda *shape: True))
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=4, head_dim=64, max_seq_len=1024, num_qo_heads=16,
    ))
    spec = AttentionSpec(
        resource_key="attn", nodes={"LLM"}, config=AttentionConfig(kv_cache="kv", backend=AttnBackend.FLASHINFER),
    )
    spec.apply_yaml_overrides(**overrides)
    manager = AttentionManager.build(spec, EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.bfloat16, dependencies={"kv": kv},
    ))
    manager.bind_dependencies({"kv": SimpleNamespace(placement=None, clear_grants=lambda: None)})
    assert manager._cg_wrapper(_decode_lease(), "main", 16, False).kind == kind


@_needs_gpu
@pytest.mark.parametrize("heads, kv_heads, dim", [
    (16, 4, 256), (20, 20, 64), (10, 10, 128), (16, 8, 128), (24, 8, 128), (28, 4, 128), (16, 2, 128),
])
@pytest.mark.parametrize("batch", [1, 16, 64])
def test_fmha_matches_the_paged_kernel(batch, heads, kv_heads, dim):
    from mstar.engine.resources.attn.wrappers import FlashInferDecodeWrapper

    torch.manual_seed(batch)
    page = 128
    length = 640
    per_row = (length + page - 1) // page
    arena = torch.randn(
        per_row * batch + 4, 2, page, kv_heads, dim, dtype=torch.bfloat16, device=_CUDA,
    ) * 0.1
    q = torch.randn(batch, heads, dim, dtype=torch.bfloat16, device=_CUDA)
    indptr = torch.arange(batch + 1, dtype=torch.int32) * per_row
    indices = torch.randperm(per_row * batch).to(torch.int32)
    last = torch.full((batch,), length - (per_row - 1) * page, dtype=torch.int32)
    lens = torch.full((batch,), length, dtype=torch.int32)
    workspace = Workspace(torch.zeros(128 << 20, dtype=torch.uint8, device=_CUDA), "test")
    fmha = FmhaDecodeWrapper(
        workspace_buffer=workspace, num_qo_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
        page_size=page, batch_size=batch, max_seq_len=32768, device=_CUDA,
    )
    assert fmha.has_kernel(dim, heads)
    fmha.plan(indptr, indices, last, kv_lens=lens)
    paged = FlashInferDecodeWrapper(
        workspace_buffer=Workspace(torch.zeros(128 << 20, dtype=torch.uint8, device=_CUDA), "test"),
        num_qo_heads=heads, num_kv_heads=kv_heads, head_dim=dim, page_size=page,
        batch_size=batch, max_num_pages=per_row * batch + 4, accelerator_graph=True, device=_CUDA,
    )
    paged.plan(indptr, indices, last, kv_lens=lens)
    got = fmha.run(q, arena).float()
    ref = paged.run(q, arena).float()
    assert (got - ref).abs().max() < 2e-3


@_needs_gpu
@pytest.mark.parametrize("dim", [64, 128, 256])
def test_the_kernel_stays_inside_the_scratch_it_reserves(dim):
    """FlashInfer never checks this kernel's scratch, so one that outgrew it would write over other tensors."""
    if not fmha_decode_applies(_CUDA):
        pytest.skip("needs Blackwell")
    pattern, page, pages = 0xA5, 128, 256
    workspace = Workspace(torch.empty(1 << 20, dtype=torch.uint8, device=_CUDA), "test")
    # the most queries a KV head is shared by, over KV long enough to split across the SMs
    fmha = FmhaDecodeWrapper(
        workspace_buffer=workspace, num_qo_heads=128, num_kv_heads=1, head_dim=dim,
        page_size=page, batch_size=4, max_seq_len=page * pages, device=_CUDA,
    )
    reserved = workspace.tensor.numel()
    workspace.tensor.data = torch.full((4 * reserved,), pattern, dtype=torch.uint8, device=_CUDA)
    indptr = torch.arange(5, dtype=torch.int32) * pages
    fmha.plan(
        indptr, torch.arange(pages, dtype=torch.int32).repeat(4), torch.full((4,), page, dtype=torch.int32),
        kv_lens=torch.full((4,), page * pages, dtype=torch.int32),
    )
    arena = torch.randn(pages, 2, page, 1, dim, dtype=torch.bfloat16, device=_CUDA)
    fmha.run(torch.randn(4, 128, dim, dtype=torch.bfloat16, device=_CUDA), arena)
    touched = (workspace.tensor != pattern).nonzero()
    assert len(touched), "the kernel splits this KV, so it uses its scratch"
    assert touched.max() < reserved
