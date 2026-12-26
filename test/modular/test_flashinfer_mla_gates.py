"""When the FlashInfer MLA kernel serves a plan, and what happens when it cannot."""
import sys
import types

import pytest
import torch

from mstar.engine.resources.attn import flashinfer_mla as fm
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttnBackend
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.step import SlotLease


@pytest.fixture
def fake_flashinfer(monkeypatch):
    fake = types.ModuleType("flashinfer")
    monkeypatch.setitem(sys.modules, "flashinfer", fake)
    fm._flashinfer_at_least.cache_clear()
    yield fake
    fm._flashinfer_at_least.cache_clear()


@pytest.mark.parametrize("version, kpe0", [
    ("0.6.14", False), ("0.6.17", False), ("0.6.18", True), ("0.6.18.post1", True), ("0.7.0", True),
])
def test_kpe0_needs_flashinfer_0_6_18(fake_flashinfer, version, kpe0):
    fake_flashinfer.__version__ = version
    assert fm.flashinfer_mla_supports(512, 0) is kpe0
    assert fm.flashinfer_mla_supports(512, 64)
    assert not fm.flashinfer_mla_supports(256, 0)


def test_fallback_refuses_a_capture_lease():
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                  max_num_pages=8, num_qo_heads=2, layout=KVLayout.MLA,
                  kv_lora_rank=32, qk_rope_head_dim=0)
    attn = fm.FlashInferMLAManager("kv", torch.device("cpu"), torch.float32, kv, sm_scale=0.1)
    assert not attn.uses_kernel
    with pytest.raises(RuntimeError, match="CUDA graph"):
        attn._cg_wrapper(SlotLease(slot=0, bucket=None), "main", num_rows=1)


def test_build_takes_the_mla_backend_on_a_paged_cache():
    """``AttentionManager.build`` checks each backend against its KV config type
    before dispatching; the MLA backend has to be in that table."""
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                       max_num_pages=8, num_qo_heads=2, layout=KVLayout.MLA,
                       kv_lora_rank=32, qk_rope_head_dim=0)
    info = EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.float32,
        dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=kv)},
    )
    spec = AttentionSpec(
        resource_key="attn", nodes={"LLM"},
        config=AttentionConfig(kv_cache="kv", backend=AttnBackend.FLASHINFER_MLA, sm_scale=0.1),
    )
    assert isinstance(AttentionManager.build(spec, info), fm.FlashInferMLAManager)


def test_eager_wrappers_are_per_slot():
    """A plan stages into a pinned buffer the wrapper holds and copies it to the
    device without blocking: one wrapper per slot keeps plan(N+1) off step N's
    queued copy, as FlashInferManager does since #243."""
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                       max_num_pages=8, num_qo_heads=2, layout=KVLayout.MLA,
                       kv_lora_rank=32, qk_rope_head_dim=0)
    attn = fm.FlashInferMLAManager("kv", torch.device("cpu"), torch.float32, kv, sm_scale=0.1)
    assert attn.force_double_buffer
    w0 = attn._eager_wrapper("main", 0)
    assert attn._eager_wrapper("main", 1) is not w0
    assert attn._eager_wrapper("main", 0) is w0


def test_mla_attention_needs_the_query_heads():
    # defaulted to the one latent KV head, the kernel planned a single head; a cache only
    # stored (an index-key cache) needs none
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                       max_num_pages=8, layout=KVLayout.MLA, kv_lora_rank=32, qk_rope_head_dim=0)
    with pytest.raises(ValueError, match="num_qo_heads"):
        fm.FlashInferMLAManager("kv", torch.device("cpu"), torch.float32, kv, sm_scale=0.1)


# ── a captured wrapper's plans (the kernel's side is test/integration/test_flashinfer_mla_capture_gpu.py) ──

HEADS, PAGE, SMS = 8, 16, 132  # GLM-5.2's heads a rank at TP8; an H200's SMs


class _Planner:
    """FlashInfer 0.7.6.post1's MLA wrapper as a captured plan meets it. Its planner (scheduler.cuh, `MLAPlan`) runs
    pairs of CTAs where the planned rows average more than 64 queries (tokens x heads) and single CTAs otherwise, and
    reports that grid first in its plan info. Under a CUDA graph the buffers it was built on must have the planned
    shapes."""

    def __init__(self, workspace, use_cuda_graph=False, qo_indptr=None, kv_indptr=None, kv_indices=None,
                 kv_len_arr=None, backend="auto"):
        self._reserved = {"qo_indptr": qo_indptr, "kv_indptr": kv_indptr, "kv_len_arr": kv_len_arr}
        self._backend, self._plan_info, self.planned = "fa3", None, None

    def plan(self, *, qo_indptr, kv_indptr, kv_indices, kv_len_arr, num_heads, **kwargs):
        planned = {"qo_indptr": qo_indptr, "kv_indptr": kv_indptr, "kv_len_arr": kv_len_arr}
        assert {name: buf.shape for name, buf in self._reserved.items()} == {
            name: tensor.shape for name, tensor in planned.items()}
        ctas = 2 if int(qo_indptr[-1]) * num_heads // kv_len_arr.shape[0] > 64 else 1
        self._plan_info = [ctas, SMS // ctas]
        self.planned = {name: tensor.tolist() for name, tensor in planned.items()}


@pytest.fixture
def captured(fake_flashinfer, monkeypatch):
    """Builds a captured bucket's wrapper of ``rows`` rows over ``tokens`` tokens with its buffers on the host, and
    plans its capture: what is under test is the wrapper's host code, against `_Planner`."""
    fake_flashinfer.mla = types.SimpleNamespace(BatchMLAPagedAttentionWrapper=_Planner)
    zeros = torch.zeros

    def host_zeros(*args, device=None, **kwargs):
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", host_zeros)

    def build(rows: int, tokens: int) -> fm.FlashInferMLAWrapper:
        wrapper = fm.FlashInferMLAWrapper(
            workspace_buffer=types.SimpleNamespace(tensor=None, plan=lambda plan, **kwargs: plan(**kwargs)),
            num_qo_heads=HEADS, kv_lora_rank=512, qk_rope_head_dim=64, page_size=PAGE, sm_scale=1.0,
            batch_size=rows, max_num_pages=1 + tokens // PAGE + rows, device=torch.device("cuda"),
            use_cuda_graph=True,
        )
        _plan(wrapper, rows, [tokens // rows] * rows)
        return wrapper

    return build


def _plan(wrapper: fm.FlashInferMLAWrapper, rows: int, lens: list[int]) -> None:
    """A prefill of rows ``lens``, padded with empty rows to ``rows``, each on pages of its own."""
    lens = lens + [0] * (rows - len(lens))
    pages = [-(-n // PAGE) for n in lens]
    kv_indptr = torch.tensor([0, *torch.tensor(pages).cumsum(0).tolist()], dtype=torch.int32)
    wrapper.plan(
        qo_indptr=torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32),
        paged_kv_indptr=kv_indptr,
        paged_kv_indices=torch.arange(1, 1 + int(kv_indptr[-1]), dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor(
            [n - (p - 1) * PAGE if p else 0 for n, p in zip(lens, pages, strict=True)], dtype=torch.int32),
        causal=True, dtype=torch.bfloat16,
    )


@pytest.mark.parametrize(("rows", "tokens", "lens"), [
    (16, 256, [25] * 5), (16, 256, [7] * 16), (4, 256, [8, 8]), (1, 64, [8]),
], ids=["five-short-prompts", "every-row-real", "two-of-four", "one-short-prompt"])
def test_a_captured_plan_for_fewer_tokens_keeps_the_captures_grid(captured, rows, tokens, lens):
    """A replay launches the grid its graph was captured on, so every plan of a captured wrapper has to come out
    on it: the rows, then a tail row of the capture's remaining queries over no keys. Without the tail these
    replans average 64 queries a row or fewer and plan single CTAs under a capture of pairs."""
    wrapper = captured(rows, tokens)
    grid = wrapper.attn_wrapper._plan_info
    assert grid == [2, SMS // 2]

    _plan(wrapper, rows, lens)

    planned = wrapper.attn_wrapper.planned
    assert wrapper.attn_wrapper._plan_info == grid
    assert planned["qo_indptr"][-2:] == [sum(lens), tokens]
    assert planned["kv_indptr"][-1] == planned["kv_indptr"][-2] and planned["kv_len_arr"][-1] == 0


def test_a_plan_past_the_captures_tokens_is_refused(captured):
    wrapper = captured(16, 256)
    with pytest.raises(ValueError, match="257 query tokens on a wrapper captured on 256"):
        _plan(wrapper, 16, [16] * 15 + [17])


def test_a_plan_on_another_grid_than_the_captures_is_refused(captured, monkeypatch):
    """The guard behind the tail row: a plan that still came out on another grid would be replayed on the
    capture's, so it raises. Here the tail row holds no queries, and five short prompts plan single CTAs."""
    wrapper = captured(16, 256)
    monkeypatch.setattr(fm.FlashInferMLAWrapper, "_with_tail_row", lambda self, qo, kv, lens: (
        torch.cat([qo, qo[-1:]]), torch.cat([kv, kv[-1:]]), torch.cat([lens, lens.new_zeros(1)])))
    with pytest.raises(RuntimeError, match=rf"grid of \(1, {SMS}\) blocks on a wrapper captured on \(2, {SMS // 2}\)"):
        _plan(wrapper, 16, [25] * 5)

