"""FlashInfer's paged attention on fa2 reads an fp8 pool as dequantize-then-attend would.

The pool stores K and V divided by their KV head's scale. FlashInfer reads the e4m3 pages as they are, with q in the
compute dtype, so the attention multiplies q by each KV head's K scale before the kernel and the output by its V scale
after it. The reference is an fp32 attention over the values dequantized with the test's own scales, so only the
kernel's own rounding is left, and FlashInfer's bf16 path shows how much that is: in each test a bf16 pool holds the
same dequantized values, which the scales, powers of two, keep exact. Decode runs on both of FlashInfer's decode
kernels, the tensor-core one and the CUDA-core one.

The direct plan restates FlashInfer's planner and was compared with FlashInfer's `plan` on 16-bit KV only, so a
captured fp8 decode plans through `plan` every step. The last test is what would lift that: captured fp8 decode with
the direct planner forced on gives the same output as with it off.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch

from mstar.engine.resources.attn import wrappers
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep, AttnBackend
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.format import KVQuant
from mstar.engine.resources.spec import CombinedSplit, resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.platforms import current_platform

requires_fp8_flashinfer = pytest.mark.skipif(
    not current_platform.has_cuda_capability(8, 9) or importlib.util.find_spec("flashinfer") is None,
    reason="FlashInfer reads e4m3 pages on NVIDIA GPUs of compute capability 8.9 or newer",
)

CUDA = torch.device("cuda")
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
            cfg.quant = KVQuant("fp8_e4m3", "static", K_SCALE, V_SCALE, path="scales.safetensors")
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


def _packed(t, starts, spans):
    return torch.cat([t[r, :, s:s + n] for r, (s, n) in enumerate(zip(starts, spans, strict=True))], dim=1)


def _tokens(total):
    """q, k and v of both rows, [rows, layers, tokens, heads, dim], in bf16."""
    generator = torch.Generator(device="cuda").manual_seed(11)
    return tuple(torch.randn(2, LAYERS, total, heads, DIM, generator=generator, device="cuda", dtype=torch.bfloat16)
                 for heads in (QO, KV, KV))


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
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = stack.forward(*buffers)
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
                worst[name] = max(worst[name], (out[layer].float() - ref).abs().max().item())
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
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = wrapper.run(q, cache)
    return q, graph, out


@requires_fp8_flashinfer
@pytest.mark.parametrize("tensor_cores", [True, False], ids=["tensor_cores", "cuda_cores"])
def test_captured_fp8_decode_attends_the_same_with_the_direct_plan_forced_on(
    tensor_cores, monkeypatch, record_property,
):
    if not wrappers._direct_plan_supported():
        pytest.skip("the direct planner runs on a checked FlashInfer version only")
    rng = np.random.default_rng(0)
    batches = [_decode_batch(rng) for _ in range(12)]
    # the planner a bf16 KV of this configuration takes, which an fp8 one is held off
    probe = _decode_wrapper(tensor_cores, torch.bfloat16)
    probe.plan(dtype=torch.bfloat16, **batches[0])
    variant = wrappers._decode_direct_variant(probe.attn_wrapper)
    assert variant is not None, "a bf16 KV of this configuration should take the direct path"
    gated = _decode_wrapper(tensor_cores, torch.float8_e4m3fn)
    gated.plan(dtype=torch.bfloat16, **batches[0])
    assert gated._planner_args is None, "fp8 decode took the direct plan before a GPU run checked it"

    monkeypatch.setattr(wrappers, "_decode_direct_variant", lambda w: variant)
    torch.manual_seed(0)
    cache = (torch.randn(DECODE_PAGES, 2, PAGE, KV, DIM, device="cuda") * 8).to(torch.float8_e4m3fn)
    full, direct = (_decode_wrapper(tensor_cores, torch.float8_e4m3fn) for _ in range(2))
    q_full, graph_full, out_full = _capture(full, cache, batches[0])
    q_direct, graph_direct, out_direct = _capture(direct, cache, batches[0])
    assert direct._planner_args is not None, "the forced variant didn't give the direct planner's arguments"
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
        worst = max(worst, (out_full.float() - out_direct.float()).abs().max().item())
    record_property("fp8_decode_direct_plan_max_abs_diff", worst)
    print(f"fp8 decode, {'tensor' if tensor_cores else 'CUDA'} cores: direct plan on vs off, max |diff| {worst:.3g}")
    assert worst == 0.0, f"the direct planner changes captured fp8 decode by up to {worst}, so it stays off for fp8"
