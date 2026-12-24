"""FlashInfer's paged attention on fa2 reads an fp8 pool as dequantize-then-attend would.

The pool stores K and V divided by their KV head's scale. FlashInfer reads the e4m3 pages as they are, with q in the
compute dtype, so the attention multiplies q by each KV head's K scale before the kernel and the output by its V scale
after it. The reference is an fp32 attention over the values dequantized with the test's own scales, so only the
kernel's rounding is left. FlashInfer's bf16 path shows how much that is: each test also runs a bf16 pool that holds
the same dequantized values, which bf16 holds exactly because the scales are powers of two. Decode runs on both of
FlashInfer's decode kernels, the tensor-core one and the CUDA-core one. On the CPU, the manager's read is checked to
put the scales around its kernel.

A captured decode's later plans restate FlashInfer's planner (the direct plan). On an fp8 pool the last test holds
it to FlashInfer's own `plan`: captured fp8 decode gives the same output on both.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import types

import numpy as np
import pytest
import torch

from mstar.engine.accelerator_graph_backend import AcceleratorGraphPool
from mstar.engine.accelerator_graph_runner import capture_into_graph
from mstar.engine.resources.attn import flashinfer as fi_mod
from mstar.engine.resources.attn import wrappers
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep, AttnBackend
from mstar.engine.resources.attn.flashinfer import _Folded
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.format import Fp8KV, KVFormatName, KVQuant
from mstar.engine.resources.spec import CombinedSplit, resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.platforms import current_platform

requires_fp8_flashinfer = pytest.mark.skipif(
    not current_platform.has_cuda_capability(8, 9) or importlib.util.find_spec("flashinfer") is None,
    reason="FlashInfer reads e4m3 pages on NVIDIA GPUs of compute capability 8.9 or newer",
)

CUDA, CPU = torch.device("cuda"), torch.device("cpu")
LAYERS, QO, KV, DIM, PAGE, PAGES = 2, 8, 2, 128, 16, 128
GROUP = QO // KV
# distinct per layer and KV head, so a query head that took another KV head's scale is off by 2x at least
K_SCALE = 2.0 ** torch.tensor([[-2.0, 1.0], [0.0, -3.0]])
V_SCALE = 2.0 ** torch.tensor([[1.0, -1.0], [-2.0, 2.0]])
PREFILL, STEPS = (300, 520), 8
# case -> (walk, spans, decode_tensor_cores)
CASES = {
    "decode": ("decode", (1, 1), True),
    "decode_cuda_cores": ("decode", (1, 1), False),
    "prefill": ("prefill", (8, 24), True),
    "mixed": ("mixed", (16, 1), True),
    "mixed_cuda_cores": ("mixed", (16, 1), False),
}


class _Stack:
    """A KV pool, fp8 or bf16, and FlashInfer's fa2 attention bound to it, driven through admit, plan, write, attend
    and commit as a layer stack drives them, for two requests."""

    def __init__(self, fp8: bool, splits=(), tensor_cores=True):
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.engine.resources.kv.manager import KVManager
        from mstar.engine.resources.kv.transfer import TransferEngineInfo

        cfg = PagedKVConfig(num_layers=LAYERS, num_qo_heads=QO, num_kv_heads=KV, head_dim=DIM, max_seq_len=1024,
                            page_size=PAGE, max_num_pages=PAGES)
        if fp8:
            cfg.quant = KVQuant(KVFormatName.FP8_E4M3FN, "static", K_SCALE, V_SCALE, path="scales.safetensors")
        kv_spec = KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)
        attn_spec = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
            "kv", backend=AttnBackend.FLASHINFER, flashinfer_backend="fa2", splits=splits,
            decode_tensor_cores=tensor_cores,
        ))
        resolve_spec_dependencies([kv_spec, attn_spec])
        self.kv = KVManager(
            cfg=cfg, name="kv", joint_comm_group=None,
            transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
            device=CUDA, dtype=torch.bfloat16,
        )
        info = EngineResourceInfo(device=CUDA, compute_dtype=torch.bfloat16, dependencies={"kv": kv_spec})
        self.attn = AttentionManager.build(attn_spec, info)
        self.attn.bind_dependencies({"kv": self.kv})
        self.rids = ("a", "b")
        for rid in self.rids:
            self.kv.ingest_request(rid)

    def plan(self, spans, lease=None):
        step = KVStep(segments=tuple(Segment(r, "main", n) for r, n in zip(self.rids, spans, strict=True)))
        ctx = StepContext(self.rids, lease.bucket.graph_walk if lease else "walk", 0, False, slot_lease=lease)
        assert self.kv.admit(step, ctx).ok
        ctx.plan_results["kv"] = self.kv.plan(step, ctx)
        self.attn.plan(AttentionStep(), ctx)
        return step, ctx

    def forward(self, q, k, v):
        """q, k, v: [layers, tokens, heads, dim], as the contract's add and read take them."""
        out = []
        for layer in range(LAYERS):
            self.kv.write_kv(k[layer], v[layer], layer_idx=layer, label="main")
            out.append(self.attn.run(q[layer], "main", self.kv.layer_view(layer), layer_idx=layer))
        return torch.stack(out)


class _ReturnsQ:
    """A plan's kernel that returns q as the attention output, so whatever the read puts around it shows."""

    def run(self, q, kv_cache_layer):
        return q.clone()


def _bound_on_cpu(fp8: bool, **kwargs):
    """FlashInfer's manager bound to a CPU pool, fp8 or bf16, with one plan whose kernel returns q."""
    from mstar.communication.tensors import LocalTransferEngine
    from mstar.engine.resources.attn.flashinfer import FlashInferManager
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.engine.resources.kv.transfer import TransferEngineInfo

    cfg = PagedKVConfig(num_layers=LAYERS, num_qo_heads=QO, num_kv_heads=KV, head_dim=DIM, max_seq_len=64,
                        page_size=PAGE, max_num_pages=8)
    if fp8:
        cfg.quant = KVQuant(KVFormatName.FP8_E4M3FN, "static", K_SCALE, V_SCALE, path="scales.safetensors")
    kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None,
                   transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
                   device=torch.device("cpu"), dtype=torch.bfloat16)
    attn = FlashInferManager(kv_cache="kv", device=torch.device("cpu"), dtype=torch.bfloat16, kv_config=cfg, **kwargs)
    attn.bind_dependencies({"kv": kv})
    attn._current_plan_states = {"main": _ReturnsQ()}
    return attn


def test_the_managers_read_on_an_fp8_pool_takes_each_query_heads_scales_around_its_kernel():
    q = torch.ones(3, QO, DIM, dtype=torch.bfloat16)
    k_scale, v_scale = (scale[1].repeat_interleave(GROUP) for scale in (K_SCALE, V_SCALE))
    expected = (k_scale * v_scale)[None, :, None].expand_as(q).to(torch.bfloat16)
    assert torch.equal(_bound_on_cpu(fp8=True).run(q, "main", None, layer_idx=1), expected), (
        "the manager's read skipped the scales, or took another layer's or KV head's"
    )


@pytest.mark.parametrize("fp8, planned", [(True, "fa2"), (False, "auto")], ids=["fp8", "plain"])
def test_flashinfers_auto_plans_fa2_over_an_fp8_pool(fp8, planned):
    """FlashInfer's auto plans fa3 on SM90, whose kernels read 16-bit pages only."""
    assert _bound_on_cpu(fp8)._wrapper_kv_kwargs["backend"] == planned


def test_the_managers_read_on_a_plain_pool_is_its_kernel_alone():
    q = torch.randn(3, QO, DIM).to(torch.bfloat16)
    assert torch.equal(_bound_on_cpu(fp8=False).run(q, "main", None, layer_idx=1), q)


@pytest.mark.parametrize("fp8, fmha", [(True, False), (False, True)], ids=["fp8", "plain"])
def test_decode_fmha_decodes_on_the_paged_kernel_over_fp8_pages(monkeypatch, fp8, fmha):
    """Its wrapper reads bf16 pages. Only Blackwell runs it, so the test says the GPU is one."""
    monkeypatch.setattr(fi_mod, "fmha_decode_applies", lambda device: True)
    assert _bound_on_cpu(fp8, decode_fmha=True)._decode_fmha is fmha


def _fp8(k_scale, v_scale, tp=1, rank=0) -> Fp8KV:
    return Fp8KV(KVQuant(KVFormatName.FP8_E4M3FN, "static", k_scale, v_scale, path="scales.safetensors"), tp, rank, CPU)


def _folded(fmt: Fp8KV, qo_heads: int, kernel, cursor=None) -> _Folded:
    """The read a manager planning ``qo_heads`` query heads over the pool's KV heads binds, around ``kernel(q)``."""
    manager = types.SimpleNamespace(
        _wrapper_kv_kwargs={"num_qo_heads": qo_heads, "num_kv_heads": fmt.k_scale.shape[1]}, _kv_cache_name="kv",
        _default_layer_idx=cursor, _attend=lambda q, label, kv_cache_layer, layer_idx=None: kernel(q),
    )
    return _Folded(manager, fmt)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Every query over every key in fp32, with ``q``'s heads in groups over ``k``'s."""
    group = q.shape[1] // k.shape[1]
    k, v = (t.float().repeat_interleave(group, dim=1).transpose(0, 1) for t in (k, v))
    scores = q.float().transpose(0, 1) @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    return (scores.softmax(-1) @ v).transpose(0, 1)


def test_attending_the_stored_values_through_the_fold_matches_attending_them_dequantized():
    torch.manual_seed(0)
    k_scale, v_scale = torch.rand(2, 2) + 0.05, torch.rand(2, 2) + 0.05
    fmt = _fp8(k_scale, v_scale)
    stored_k, stored_v = fmt.quantize(torch.randn(12, 2, 16), torch.randn(12, 2, 16), 1)
    q = torch.randn(5, 4, 16)
    folded = _folded(fmt, 4, lambda q: _attend(q, stored_k, stored_v))(q, "main", None, 1)
    dequantized = _attend(q, stored_k.float() * k_scale[1][:, None], stored_v.float() * v_scale[1][:, None])
    torch.testing.assert_close(folded, dequantized, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("tp, rank, kv_heads", [(1, 0, [0, 1, 2, 3]), (8, 5, [2])], ids=["tp1", "ranks_share_a_head"])
def test_each_query_head_takes_the_scales_of_the_kv_head_it_reads(tp, rank, kv_heads):
    # 4 KV heads and 16 query heads, so four query heads read each KV head
    k_scale = torch.arange(8, dtype=torch.float32).view(2, 4) + 1
    fmt = _fp8(k_scale, k_scale + 10, tp=tp, rank=rank)
    out = _folded(fmt, 16 // tp, lambda q: q)(torch.ones(1, 16 // tp, 1), "main", None, 1)
    want = (k_scale[1, kv_heads] * (k_scale[1, kv_heads] + 10)).repeat_interleave(16 // tp // len(kv_heads))
    assert out.flatten().tolist() == want.tolist(), f"a query head of rank {rank} of {tp} took another KV head's scales"


def test_the_fold_rounds_once_to_the_dtype_it_was_given():
    torch.manual_seed(0)
    k_scale = torch.rand(2, 2) + 0.05
    seen = []
    q = torch.randn(5, 4, 16, dtype=torch.bfloat16)
    out = _folded(_fp8(k_scale, 3 * k_scale), 4, lambda q: seen.append(q) or q)(q, "main", None, 1)
    per_head = k_scale[1].repeat_interleave(2)[:, None]
    assert torch.equal(seen[0], (q.float() * per_head).to(torch.bfloat16)), "q was rounded more than once"
    assert torch.equal(out, (seen[0].float() * 3 * per_head).to(torch.bfloat16)), "the output took K's scales"


def test_a_read_that_names_no_layer_takes_the_managers_cursor_and_is_refused_without_one():
    k_scale = torch.tensor([[1.0, 1.0], [2.0, 4.0]])
    q = torch.ones(1, 2, 1)
    assert _folded(_fp8(k_scale, k_scale), 2, lambda q: q, cursor=1)(q, "main", None).flatten().tolist() == [4, 16]
    with pytest.raises(ValueError, match="needs the layer it runs: set_default_layer_idx, or run"):
        _folded(_fp8(k_scale, k_scale), 2, lambda q: q)(q, "main", None)


@pytest.mark.parametrize("qo_heads, kv_heads", [(6, 4), (4, 2)], ids=["heads_dont_divide", "scales_of_other_heads"])
def test_a_manager_whose_heads_dont_fit_the_pools_scales_is_refused(qo_heads, kv_heads):
    fmt = _fp8(torch.ones(1, 4), torch.ones(1, 4))
    manager = types.SimpleNamespace(_wrapper_kv_kwargs={"num_qo_heads": qo_heads, "num_kv_heads": kv_heads},
                                    _kv_cache_name="kv")
    with pytest.raises(ValueError, match=f"plans {qo_heads} query heads over {kv_heads} KV heads, and the pool's "
                                         "scales are for 4 KV heads"):
        _Folded(manager, fmt)


def test_the_fold_compiles_around_a_kernel_compile_skips():
    """A model compiles its layers with the attention's read inside, and FlashInfer's call is left out of the graph."""
    torch.manual_seed(0)
    k_scale = torch.rand(2, 2) + 0.05
    read = _folded(_fp8(k_scale, 2 * k_scale), 4, torch.compiler.disable(lambda q: q.flip(0)), cursor=1)
    q = torch.randn(5, 4, 16, dtype=torch.bfloat16)
    compiled = torch.compile(lambda q: read(q, "main", None), backend="aot_eager")
    assert torch.equal(compiled(q), read(q, "main", None)), "the compiled fold attends other values than eager"


def _packed(t, starts, spans):
    return torch.cat([t[r, :, s:s + n] for r, (s, n) in enumerate(zip(starts, spans, strict=True))], dim=1)


def _tokens(total):
    """q, k and v of both rows, [rows, layers, tokens, heads, dim], in bf16."""
    generator = torch.Generator(device="cuda").manual_seed(11)
    return tuple(torch.randn(2, LAYERS, total, heads, DIM, generator=generator, device="cuda", dtype=torch.bfloat16)
                 for heads in (QO, KV, KV))


def _captured(run):
    """``run`` captured through the engine's `capture_into_graph`. It keeps cyclic garbage collection off while the
    stream captures, since freeing a CUDA object the earlier tests left behind is illegal mid-capture."""
    return capture_into_graph(run, AcceleratorGraphPool(torch.cuda.graph_pool_handle()), CUDA, None)


def _run(fp8, q, k, v, walk, spans, captured, tensor_cores):
    """Prefill both rows eagerly, then STEPS steps where the rows take ``spans`` tokens, trading places each step, as
    one captured bucket of ``walk`` or eagerly. Each output, with the starts and spans it attended."""
    splits = (CombinedSplit("mixed", prefill_walks=("prefill",)),) if walk == "mixed" else ()
    stack = _Stack(fp8, splits, tensor_cores)
    if captured:
        stack.kv.build_accelerator_graph_buffers([], 2, 64)
    step, ctx = stack.plan(list(PREFILL))
    outputs = [([0, 0], list(PREFILL), stack.forward(*(_packed(t, [0, 0], PREFILL) for t in (q, k, v))))]
    stack.kv.commit(step, ctx)
    starts, graph = list(PREFILL), None
    lease = SlotLease(0, BucketKey(walk, 2, sum(spans))) if captured else None
    for i in range(STEPS):
        step_spans = list(spans[::-1] if i % 2 else spans)
        # the engine replans a slot only after the step that last held it has run
        torch.cuda.synchronize()
        step, ctx = stack.plan(step_spans, lease)
        inputs = [_packed(t, starts, step_spans) for t in (q, k, v)]
        if not captured:
            output = stack.forward(*inputs)
        elif graph is None:
            buffers = [x.clone() for x in inputs]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                stack.forward(*buffers)
            torch.cuda.current_stream().wait_stream(side)
            graph, output = _captured(functools.partial(stack.forward, *buffers))
        if captured:
            for buf, x in zip(buffers, inputs, strict=True):
                buf.copy_(x)
            graph.replay()
        outputs.append((list(starts), step_spans, output.clone()))
        stack.kv.commit(step, ctx)
        starts = [s + n for s, n in zip(starts, step_spans, strict=True)]
    return outputs


def _dequantized(x, scale):
    """``x`` ([rows, layers, tokens, KV heads, dim]) stored in e4m3 by the write rule with ``scale`` ([layers, KV
    heads]), then multiplied back, in fp32."""
    scale = scale.to(CUDA)[None, :, None, :, None]
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


def _reference(q, k, v, starts, spans, layer):
    """Each row's queries over its keys and values so far, causally, in fp32."""
    out = []
    for r, (s, n) in enumerate(zip(starts, spans, strict=True)):
        qr = q[r, layer, s:s + n].float().transpose(0, 1)
        kr, vr = (t[r, layer, :s + n].repeat_interleave(GROUP, dim=1).transpose(0, 1) for t in (k, v))
        scores = qr @ kr.transpose(-1, -2) / DIM ** 0.5
        allowed = torch.arange(s + n, device="cuda")[None, :] <= torch.arange(s, s + n, device="cuda")[:, None]
        out.append((scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ vr).transpose(0, 1))
    return torch.cat(out)


@requires_fp8_flashinfer
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
@pytest.mark.parametrize("case", list(CASES))
def test_fp8_pages_attend_as_their_dequantized_values_within_the_bf16_paths_rounding(
    case, captured, monkeypatch, record_property,
):
    monkeypatch.setenv("MSTAR_WORKSPACE_BUFFER_MB", "128")
    walk, spans, tensor_cores = CASES[case]
    q, k, v = _tokens(max(PREFILL) + STEPS * max(spans))
    fp8 = _run(True, q, k, v, walk, spans, captured, tensor_cores)
    deq_k, deq_v = _dequantized(k, K_SCALE), _dequantized(v, V_SCALE)
    bf16 = _run(False, q, deq_k.to(torch.bfloat16), deq_v.to(torch.bfloat16), walk, spans, captured, tensor_cores)

    worst = {"fp8": 0.0, "bf16": 0.0}
    for (starts, step_spans, a), (_, _, b) in zip(fp8, bf16, strict=True):
        for layer in range(LAYERS):
            ref = _reference(q, deq_k, deq_v, starts, step_spans, layer)
            for name, out in (("fp8", a), ("bf16", b)):
                err = (out[layer].float() - ref).abs().max().item()
                assert math.isfinite(err), f"FlashInfer's {name} path gave a non-finite output"
                worst[name] = max(worst[name], err)
    record_property("fp8_max_abs_err", worst["fp8"])
    record_property("bf16_max_abs_err", worst["bf16"])
    print(f"{case} {'captured' if captured else 'eager'}: max |err| fp8 {worst['fp8']:.3g}, bf16 {worst['bf16']:.3g}")
    assert worst["bf16"] <= 2e-2, f"FlashInfer's bf16 path is {worst['bf16']} off the fp32 reference"
    # both kernels round the same values, each in its own order
    assert worst["fp8"] <= 2 * worst["bf16"], (
        f"fp8 pages read {worst['fp8']} off the fp32 reference, and bf16 pages of the same values {worst['bf16']}"
    )


DECODE_BS, DECODE_PAGES = 8, 4096


def _decode_wrapper(tensor_cores, kv_data_type):
    workspace = Workspace(torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), "test")
    return wrappers.FlashInferDecodeWrapper(
        workspace, num_qo_heads=QO, num_kv_heads=KV, head_dim=DIM, page_size=PAGE, batch_size=DECODE_BS,
        max_num_pages=DECODE_PAGES, device=CUDA, accelerator_graph=True, use_tensor_cores=tensor_cores, backend="fa2",
        kv_data_type=kv_data_type,
    )


def _decode_batch(rng):
    # up to 512 pages a row, so a row splits into many KV chunks
    lens = rng.integers(1, 8192, DECODE_BS)
    npages = (lens + PAGE - 1) // PAGE
    t = torch.from_numpy
    return dict(
        paged_kv_indptr=t(np.concatenate(([0], np.cumsum(npages))).astype(np.int32)),
        paged_kv_indices=t(rng.permutation(DECODE_PAGES)[: int(npages.sum())].astype(np.int32)),
        paged_kv_last_page_len=t(((lens - 1) % PAGE + 1).astype(np.int32)),
        kv_lens=t(lens.astype(np.int32)),
    )


def _capture(wrapper, cache, batch):
    """``wrapper`` planned for ``batch`` and its run captured, with the query buffer the graph reads."""
    wrapper.plan(dtype=torch.bfloat16, **batch)
    q = torch.zeros(DECODE_BS, QO, DIM, dtype=torch.bfloat16, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        wrapper.run(q, cache)
    torch.cuda.current_stream().wait_stream(side)
    graph, out = _captured(lambda: wrapper.run(q, cache))
    return q, graph, out


@requires_fp8_flashinfer
@pytest.mark.parametrize("tensor_cores", [True, False], ids=["tensor_cores", "cuda_cores"])
def test_captured_fp8_decode_attends_the_same_on_the_direct_plan_as_on_flashinfers(tensor_cores, record_property):
    if not wrappers._direct_plan_supported():
        pytest.skip("the direct planner runs on a checked FlashInfer version only")
    rng = np.random.default_rng(0)
    batches = [_decode_batch(rng) for _ in range(12)]
    torch.manual_seed(0)
    cache = (torch.randn(DECODE_PAGES, 2, PAGE, KV, DIM, device="cuda") * 8).to(torch.float8_e4m3fn)
    full, direct = (_decode_wrapper(tensor_cores, torch.float8_e4m3fn) for _ in range(2))
    q_full, graph_full, out_full = _capture(full, cache, batches[0])
    q_direct, graph_direct, out_direct = _capture(direct, cache, batches[0])
    assert direct._planner_args is not None, "captured fp8 decode didn't take the direct plan"
    worst = 0.0
    for batch in batches[1:]:
        full._planner_args = None  # forget the direct planner: a full FlashInfer plan
        full.plan(dtype=torch.bfloat16, **batch)
        direct.plan(dtype=torch.bfloat16, **batch)
        q = torch.randn(DECODE_BS, QO, DIM, dtype=torch.bfloat16, device="cuda")
        q_full.copy_(q)
        q_direct.copy_(q)
        graph_full.replay()
        graph_direct.replay()
        diff = (out_full.float() - out_direct.float()).abs().max().item()
        assert math.isfinite(diff), "captured fp8 decode gave a non-finite output"
        worst = max(worst, diff)
    record_property("fp8_decode_direct_plan_max_abs_diff", worst)
    print(f"fp8 decode, {'tensor' if tensor_cores else 'CUDA'} cores: direct plan on vs off, max |diff| {worst:.3g}")
    assert worst == 0.0, f"the direct planner changes captured fp8 decode by up to {worst}"
