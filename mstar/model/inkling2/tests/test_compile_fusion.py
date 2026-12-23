"""Numerical parity and bounded-frame whole-node compile checks for Inkling 2's kernel fusions."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.engine.accelerator_graph_config import DETERMINISTIC_COMPILE_MODE
from mstar.engine.accelerator_graph_runner import compile_kwargs
from mstar.engine.precision import apply_precision
from mstar.engine.resources.recurrent.short_conv import ShortConvAddress
from mstar.engine.resources.recurrent.short_conv import address as conv_slots
from mstar.model.components.norm import rms_norm_no_weight
from mstar.model.inkling2 import submodules
from mstar.model.inkling2.components import language_model
from mstar.model.inkling2.components.language_model import (
    AttnResidual,
    Inkling2ForCausalLM,
    Inkling2TextModel,
    MessageGates,
    MessageResidual,
    StepInputs,
)
from mstar.model.inkling2.config import KV_CACHE, SAMPLER, SCONV, Inkling2Config
from mstar.model.inkling2.inkling2_model import Inkling2Model
from mstar.model.inkling2.ops.attn_res import attn_res
from mstar.model.inkling2.ops.loop import blend_rms_norm, pair_rms_norm
from mstar.model.inkling2.ops.norm import rms_norm
from mstar.model.inkling2.submodules import LLMSubmodule
from mstar.model.keys import MIXED


def _tiny_config(num_passes: int = 3) -> Inkling2Config:
    return Inkling2Config(
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        unpadded_vocab_size=64,
        sliding_window=16,
        sliding_layers=frozenset({0, 1, 2, 4}),
        d_rel=4,
        rel_extent=16,
        log_scaling_n_floor=8,
        log_scaling_alpha=0.1,
        qk_l2_clip=16.0,
        rel_l2_clip=8.0,
        rms_norm_eps=1e-6,
        layers_per_block=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        route_scale=2.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcap=30.0,
        conv_kernel_size=4,
        core_start=2,
        core_end=4,
        num_passes=num_passes,
        loop_gate_rank=8,
        max_position_embeddings=64,
        stop_token_ids=(0,),
    )


def _ref_mix(query: torch.Tensor, states: list[torch.Tensor], norm_weight: torch.Tensor | None = None,
             eps: float = 1e-6) -> torch.Tensor:
    """The reference's attention residual in fp64: each query's softmax mix of the RMS-normed ``states`` (each
    (tokens, hidden)), scored by dot products over sqrt(hidden), then the RMSNorm with ``norm_weight`` (queries,
    hidden) if given -> (queries, tokens, hidden) fp64."""
    stacked = torch.stack([s.double() for s in states])  # (n, tokens, hidden)
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(-1, keepdim=True) + 1e-6)
    scores = torch.einsum("nth,qh->qtn", normed, query.double()) * stacked.shape[-1] ** -0.5
    out = torch.einsum("qtn,nth->qth", scores.softmax(-1), normed)
    if norm_weight is not None:
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps) * norm_weight.double()[:, None]
    return out


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Unweighted RMS norm in fp32, the reference's ``UnweightedRMSNorm`` on an fp32 input."""
    return rms_norm_no_weight(x.float(), eps)


def _ref_gates(x: torch.Tensor, msg: torch.Tensor, down: torch.Tensor, gain: torch.Tensor, forget: torch.Tensor,
               norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """One stream's message gate as the reference runs it: the down projection (bf16) of the normed input and
    message, the gain and forget projections of it in fp32, the blend in fp32, then the sublayer's RMSNorm."""
    g = torch.cat([_rms(x, 1e-6), _rms(msg, 1e-6)], dim=-1)
    g = torch.nn.functional.linear(g.to(torch.bfloat16), down).float()
    blend = (1 - torch.tanh(g @ forget.float().T)) * x + torch.tanh(g @ gain.float().T) * msg
    return (_rms(blend, eps) * norm_weight.float()).to(torch.bfloat16)


def _load_gates(gates: MessageGates, rank: int, hidden: int, device: str = "cpu"):
    streams = gates.streams
    down = {s: (torch.randn(rank, 2 * hidden) * 0.1).to(torch.bfloat16) for s in streams}
    gain = {s: (torch.randn(hidden, rank) * 0.1).to(torch.bfloat16) for s in streams}
    forget = {s: (torch.randn(hidden, rank) * 0.1).to(torch.bfloat16) for s in streams}
    gates.to(torch.bfloat16)
    for s in streams:
        gates.down_proj.weight.weight_loader(gates.down_proj.weight, down[s], s)
        gates.up_proj.weight.weight_loader(gates.up_proj.weight, gain[s], f"{s}.gain")
        gates.up_proj.weight.weight_loader(gates.up_proj.weight, forget[s], f"{s}.forget")
    gates.to(device)
    return tuple({s: w.to(device) for s, w in ws.items()} for ws in (down, gain, forget))


@pytest.mark.parametrize("broadcast", [False, True])
def test_stacked_message_gates_match_each_stream_alone(broadcast):
    """Three streams' gates in one batched call give each stream's own gate and norm: its down projection (bf16) of
    the normed input and message, its gain and forget rows, also with one input and norm broadcast over the streams
    (a window layer's shared input)."""
    torch.manual_seed(1)
    hidden, rank = 64, 16
    gates = MessageGates(("q", "k", "v"), hidden, rank)
    down, gain, forget = _load_gates(gates, rank, hidden)
    x = torch.randn(1 if broadcast else 3, 5, hidden).expand(3, 5, hidden)
    msg = torch.randn(3, 5, hidden)
    norms = torch.randn(1 if broadcast else 3, hidden).to(torch.bfloat16).expand(3, hidden)
    got = gates(x, msg, norms, 1e-6)
    assert got.shape == (3, 5, hidden) and got.dtype == torch.bfloat16
    for i, s in enumerate(gates.streams):
        ref = _ref_gates(x[i], msg[i], down[s], gain[s], forget[s], norms[i])
        torch.testing.assert_close(got[i], ref)


@pytest.mark.parametrize("n_blocks", [0, 1, 2, 4])
def test_attention_residuals_and_message_residual_match_reference(n_blocks):
    """The mixes of bf16 blocks and a partial (+ addend), fp32 or through the next norm, and each core layer's four
    messages in one call, against the fp64 reference."""
    torch.manual_seed(2)
    tokens, hidden, loop_layers = 6, 32, 4
    blocks = [torch.randn(tokens, hidden, dtype=torch.bfloat16) for _ in range(n_blocks)]
    stack = torch.stack(blocks) if blocks else torch.empty(0, tokens, hidden, dtype=torch.bfloat16)
    partial = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    addend = torch.randn(tokens, hidden, dtype=torch.bfloat16)

    res = AttnResidual(hidden, 3)
    nn.init.normal_(res.query)
    res.finalize()
    got = res(stack, partial)
    assert got.shape == (3, tokens, hidden) and got.dtype == torch.float32
    torch.testing.assert_close(got.double(), _ref_mix(res.query, [*blocks, partial]), atol=1e-5, rtol=1e-5)
    norms = torch.randn(3, hidden).to(torch.bfloat16)
    got = res(stack, partial, addend, norms, 1e-6)
    assert got.dtype == torch.bfloat16
    ref = _ref_mix(res.query, [*blocks, partial.float() + addend.float()], norms)
    torch.testing.assert_close(got.float(), ref.float(), atol=1e-2, rtol=1e-2)

    msg_res = MessageResidual(loop_layers, hidden)
    nn.init.normal_(msg_res.query)
    msg_res.finalize()
    for i in range(loop_layers):
        # each core layer's four messages, mixed as it runs
        got = msg_res(stack, partial, i)
        assert got.shape == (4, tokens, hidden) and got.is_contiguous()
        ref_i = _ref_mix(msg_res.query[i], [*blocks, partial])
        torch.testing.assert_close(got.double(), ref_i, atol=1e-5, rtol=1e-5)


_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")


@_cuda
@pytest.mark.parametrize("n_blocks,tokens,queries,addend,normed", [
    # the row form (up to 256 query rows): a decode step's one token, an addend and the norm, a deeper stack
    (0, 1, 1, False, False),
    (5, 1, 3, True, True),
    (9, 64, 1, False, True),
    # the 3-pass form: 336 and 900 query rows
    (1, 7, 48, True, False),
    (5, 300, 3, False, True),
    (9, 300, 3, True, True),
])
def test_the_attn_res_kernel_matches_the_eager_path_and_an_fp64_mix(n_blocks, tokens, queries, addend, normed):
    """The kernel (its row form for small steps, its 3-pass form past 256 query rows) mixes in fp32 what the
    reference mixes in fp64, at Inkling 2's width (2304, a power-of-2 head and a tail), over a block stack sliced out
    of a longer one as the loop's later passes slice theirs, and matches the op's eager path."""
    from mstar.model.inkling2.ops.attn_res import _attn_res_torch

    torch.manual_seed(5)
    hidden = 2304
    stack = (torch.randn(n_blocks + 2, tokens, hidden, device="cuda") * 2).to(torch.bfloat16)[2:]
    partial = (torch.randn(tokens, hidden, device="cuda") * 3).to(torch.bfloat16)
    add = (torch.randn(tokens, hidden, device="cuda")).to(torch.bfloat16) if addend else None
    query = (torch.randn(queries, hidden, device="cuda") * 0.5) * hidden ** -0.5
    norms = torch.randn(queries, hidden, device="cuda").to(torch.bfloat16) if normed else None
    got = attn_res(stack, partial, add, query, norms, 1e-6, True)
    assert got.shape == (queries, tokens, hidden) and got.is_contiguous()
    assert got.dtype == (torch.bfloat16 if normed else torch.float32)
    # the eager path serves CPU-only builds; on the GPU its einsums may run in TF32
    eager = _attn_res_torch(*(None if t is None else t.cpu() for t in (stack, partial, add, query, norms)), 1e-6,
                            True, 1e-6).cuda()
    last = partial.float() if add is None else partial.float() + add.float()
    ref = _ref_mix(query * hidden ** 0.5, [*stack.unbind(0), last], norms)
    if normed:
        # one bf16 rounding of the output apart
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=1.6e-2)
        torch.testing.assert_close(got.float(), eager.float(), atol=2e-2, rtol=1.6e-2)
    else:
        torch.testing.assert_close(got.double(), ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(got, eager, atol=2e-5, rtol=2e-5)


@_cuda
@pytest.mark.parametrize("streams,broadcast", [(3, False), (3, True), (1, False)])
@pytest.mark.parametrize("tokens", [1, 8, 100])
def test_the_message_gate_kernels_match_the_eager_path(streams, broadcast, tokens):
    """`pair_rms_norm` and `blend_rms_norm` on CUDA against their eager paths, and the whole batched gate against
    each stream's reference, at Inkling 2's width and gate rank."""
    torch.manual_seed(6)
    hidden, rank = 2304, 64
    x = (torch.randn(1 if broadcast else streams, tokens, hidden, device="cuda") * 2).expand(streams, -1, -1)
    msg = torch.randn(streams, tokens, hidden, device="cuda")
    pair = pair_rms_norm(x, msg)
    torch.testing.assert_close(pair, pair_rms_norm(x.cpu(), msg.cpu()).cuda(), atol=1e-2, rtol=1e-2)
    gain_forget = torch.randn(streams, tokens, 2 * hidden, device="cuda")
    norms = torch.randn(streams, hidden, device="cuda").to(torch.bfloat16)
    got = blend_rms_norm(x, msg, gain_forget, norms, 1e-6)
    want = blend_rms_norm(x.cpu(), msg.cpu(), gain_forget.cpu(), norms.cpu(), 1e-6).cuda()
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=1.6e-2)

    names = ("q", "k", "v")[:streams] if streams == 3 else ("mlp",)
    gates = MessageGates(names, hidden, rank)
    down, gain, forget = _load_gates(gates, rank, hidden, device="cuda")
    got = gates(x, msg, norms, 1e-6)
    for i, s in enumerate(names):
        ref = _ref_gates(x[i], msg[i], down[s], gain[s], forget[s], norms[i])
        torch.testing.assert_close(got[i].float(), ref.float(), atol=2e-2, rtol=1.6e-2)


@_cuda
@pytest.mark.parametrize("tokens", [1, 5, 300])
def test_the_rms_norm_kernel_matches_the_eager_path(tokens):
    torch.manual_seed(7)
    x = (torch.randn(tokens, 2304, device="cuda") * 3).to(torch.bfloat16)
    w = torch.randn(2304, device="cuda").to(torch.bfloat16)
    got = rms_norm(x, w, 1e-6, torch.bfloat16)
    torch.testing.assert_close(got.float(), rms_norm(x.cpu(), w.cpu(), 1e-6, torch.bfloat16).cuda().float(),
                               atol=2e-2, rtol=1.6e-2)


def test_the_logits_are_the_unpadded_columns_of_the_padded_head():
    """The head keeps the checkpoint's padded unembedding (aligned GEMM rows); the logits are its first
    ``unpadded_vocab_size`` columns, softcapped, so no padding row reaches the sampler."""
    import dataclasses

    c = dataclasses.replace(_tiny_config(), vocab_size=80, unpadded_vocab_size=64)
    model = Inkling2ForCausalLM(c, _formats(c))
    assert tuple(model.lm_head.weight.shape) == (80, c.hidden_size)
    torch.manual_seed(0)
    with torch.no_grad():
        model.lm_head.weight.normal_()
        model.lm_head.weight[64:] = 1e4
    hidden = torch.randn(5, c.hidden_size)
    logits = model.logits(hidden)
    assert logits.shape == (5, 64) and logits.dtype == torch.float32
    ref = torch.tanh(torch.nn.functional.linear(hidden, model.lm_head.weight[:64]) / 30.0) * 30.0
    torch.testing.assert_close(logits, ref)


def test_precision_policy_and_capture_compile_mode():
    c = _tiny_config()
    with torch.device("meta"):
        model = Inkling2ForCausalLM(c, _formats(c))
    # `_stub_experts` replaces `Inkling2Experts` with a parameterless stub; pass `at="model"` as
    # `Inkling2Model._create_submodule` does so expert globs match without error here.
    apply_precision(model, object.__new__(Inkling2Model).get_node_precision("LLM"), at="model")
    for layer in range(c.core_start, c.core_end):
        for name in ("qkv", "mlp"):
            gate = model.model.layers[layer].gates[name]
            # bf16 in the checkpoint; the GEMM accumulates in fp32
            assert gate.up_proj.weight.dtype == torch.bfloat16
            assert gate.down_proj.weight.dtype == torch.bfloat16
    for layer in model.model.layers:
        assert layer.mlp_input.scaled_query.dtype == torch.float32
        assert layer.mlp_input.query.dtype == torch.float32
    assert model.model.message_input.scaled_query.dtype == torch.float32

    # an fp32 unembedding output (`Inkling2Config.unembed_fp32`) keeps the GEMM's accumulator; bf16 rounds it
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        torch.manual_seed(0)
        head = nn.Linear(64, 1000, bias=False, device=device, dtype=torch.bfloat16)
        hidden = torch.randn(5, 64, device=device).to(torch.bfloat16)
        want = torch.tanh(hidden.double() @ head.weight.double().t() * 8 / 30) * 30
        vocab = replace(c, vocab_size=1000, unpadded_vocab_size=1000)
        err = {fp32: (Inkling2ForCausalLM.logits(SimpleNamespace(config=replace(vocab, unembed_fp32=fp32),
                                                                 lm_head=head),
                                                 hidden * 8) - want).abs().max().item() for fp32 in (True, False)}
        assert err[True] < 1e-3 < err[False], (device, err)

    sub = object.__new__(LLMSubmodule)
    # every walk picks its kernels' configs by rule, so every server process runs the same reductions
    for walk in (LLMSubmodule.DECODE_WALK, LLMSubmodule.PREFILL_WALK, MIXED):
        assert sub.capture_compile_mode(walk) == DETERMINISTIC_COMPILE_MODE
        assert compile_kwargs(sub.capture_compile_mode(walk))["options"] == {"deterministic": True}


def test_the_capture_ladders_stop_at_the_sconv_slots(monkeypatch):
    """Each live request holds an SCONV slot, so no captured decode or mixed step is wider than the slots."""
    monkeypatch.setattr(submodules, "openable", lambda handle: handle)
    sub = LLMSubmodule(nn.Module(), _tiny_config())
    for slots, decode, mixed in ((65, 64, [4, 16, 64]), (256, 256, [4, 16, 64, 128, 256])):
        sub.bind_state({KV_CACHE: None, SAMPLER: None, SCONV: slots})
        sizes = {c.capture_graph_walk: c.capture_batch_sizes
                 for c in sub.get_accelerator_graph_configs(torch.device("cpu"))}
        assert max(sizes[LLMSubmodule.DECODE_WALK]) == decode
        assert sizes[MIXED] == mixed


# each row's ring of convolution inputs, as a nospec deployment declares it
RING = 4


class _FakeSconv:
    """The SCONV Value's blocks, one a visit, views of one buffer as the engine's pool keeps them, and the visits that
    took theirs (`short_conv`)."""

    def __init__(self, config: Inkling2Config, device: str = "cpu", slots: int = 8):
        self.store = torch.zeros(config.num_visits, slots, config.num_key_value_heads, RING, config.sconv_width,
                                 dtype=torch.bfloat16, device=device)
        self.seen_visits: list[int] = []

    def block(self, visit: int) -> torch.Tensor:
        assert isinstance(visit, int)
        self.seen_visits.append(visit)
        return self.store[visit]


def _patch_calls(monkeypatch) -> None:
    """The state calls the decoder layers make, on the fakes."""
    import mstar.model.inkling2.components.language_model as lm

    monkeypatch.setattr(lm, "add_read", torch.compiler.disable(lambda kv, visit, q, **kw: kv.add_read(visit, q, **kw)))
    monkeypatch.setattr(lm, "short_conv", torch.compiler.disable(lambda sconv, visit: sconv.block(visit)))


def _step(conv: ShortConvAddress, cu: torch.Tensor, keys: torch.Tensor) -> StepInputs:
    """A step's inputs, both reads attending rows ``cu`` of ``keys`` keys each."""
    rows = (cu.int().to(conv.pos.device), keys.int().to(conv.pos.device))
    kv_rows = torch.arange(conv.pos.shape[0], device=conv.pos.device)
    return StepInputs(conv, torch.ones(conv.pos.shape[0], device=conv.pos.device), rows, rows, kv_rows)


def _decode_step(c: Inkling2Config, rows: int, device: str = "cpu", start: int = 5) -> StepInputs:
    """A decode step of ``rows`` rows at slots 1.., each at position ``start``."""
    pos = torch.full((rows,), start, device=device)
    slots = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    return _step(conv_slots(pos, slots, 0, RING, c.conv_kernel_size, span=1), torch.arange(rows + 1),
                 torch.full((rows,), start + 1))


def _prompt_step(c: Inkling2Config, cu: list[int], tokens: int, starts: list[int] | None = None,
                 device: str = "cpu") -> StepInputs:
    """A prompt step of rows at slots 1.. with token bounds ``cu``, each from position ``starts`` (0 by default), in
    ``tokens`` tokens with a bucket's padding."""
    bounds, t = torch.tensor(cu), torch.arange(tokens)
    rows = len(cu) - 1
    row = torch.searchsorted(bounds[1:], t, right=True).clamp(max=rows - 1)
    start = torch.tensor(starts or [0] * rows)
    pos = torch.where(t < bounds[-1], start[row] + t - bounds[row], 0).to(device)
    slots = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    s = conv_slots(pos, slots, 0, RING, c.conv_kernel_size, last=(bounds[1:] - 1).to(device))
    return _step(s, bounds, start + bounds.diff())


class _FakeKV:
    def __init__(self):
        self.seen_visits: list[int] = []

    @torch.compiler.disable
    def add_read(self, visit: int, q: torch.Tensor, **kwargs) -> torch.Tensor:
        assert isinstance(visit, int)
        self.seen_visits.append(visit)
        return torch.zeros_like(q)


class _StubExperts(nn.Module):
    """The tiny configs' experts, too small for the NVFP4 / MXFP8 kernels (`check_expert_shapes`): a graph-safe
    stand-in, so the tests measure Inkling 2's own frames and fusions, as the one expert op does on a GPU."""

    def __init__(self, **_):
        super().__init__()

    def forward(self, m: torch.Tensor, padding: torch.Tensor | None = None) -> torch.Tensor:
        return m * 0.5


@pytest.fixture(autouse=True)
def _stub_experts(monkeypatch):
    monkeypatch.setattr(language_model, "Inkling2Experts", _StubExperts)


def _formats(c: Inkling2Config) -> dict[int, str]:
    return dict.fromkeys(range(c.num_hidden_layers), "nvfp4")


def _wire_model(config: Inkling2Config) -> tuple[Inkling2TextModel, _FakeSconv, _FakeKV]:
    torch.manual_seed(0)
    model = Inkling2TextModel(config, _formats(config))
    sconv = _FakeSconv(config)
    kv = _FakeKV()
    for layer in model.layers:
        layer.sconv = sconv
        layer.attn.kv = kv
    model.to(torch.bfloat16)
    # the scaled queries, from the bf16 weights
    model.finalize()
    return model, sconv, kv


def _real_weights(model: Inkling2TextModel) -> None:
    """Weights a forward can run on (norm weights 1, the rest small): the module leaves its own as allocated."""
    with torch.no_grad():
        for p in model.parameters():
            nn.init.ones_(p) if p.dim() == 1 else nn.init.normal_(p, std=0.2)
    model.finalize()


def test_whole_node_compile_has_no_visit_specialization_and_collapses_prefill_shapes(monkeypatch):
    """Each visit's SCONV block, a view of one buffer at its own offset, and each new (rows, tokens) bucket of a
    prompt step reuse the compiled frames."""
    _patch_calls(monkeypatch)

    from torch._dynamo.callback import callback_handler

    def count_compiles(fn, run_steps):
        compiles = [0]

        def on_start(*_args):
            compiles[0] += 1

        torch._dynamo.reset()
        callback_handler.register_start_callback(on_start)
        try:
            compiled = torch.compile(fn, backend=lambda gm, _: gm.forward, dynamic=False)
            with torch.no_grad():
                run_steps(compiled, compiles)
        finally:
            callback_handler.remove_start_callback(on_start)
            torch._dynamo.reset()
        return compiles[0]

    # 1. Decode: adding more loop passes (more visits) adds ZERO extra compiles!
    decode_counts = []
    for num_passes in (2, 4):
        c = _tiny_config(num_passes=num_passes)
        model, sconv, kv = _wire_model(c)
        embeds = torch.randn(4, c.hidden_size, dtype=torch.bfloat16)
        step = _decode_step(c, 4)

        def run_decode(compiled, _compiles, embeds=embeds, step=step, sconv=sconv, kv=kv, c=c):
            sconv.seen_visits.clear()
            kv.seen_visits.clear()
            out = compiled(embeds, step)
            assert out.shape == embeds.shape
            assert sconv.seen_visits == list(range(c.num_visits))
            assert kv.seen_visits == list(range(c.num_visits))
            with torch.compiler.set_stance("fail_on_recompile"):
                out2 = compiled(embeds, step)
            assert out2.shape == embeds.shape

        decode_counts.append(count_compiles(model, run_decode))
    assert decode_counts[0] == decode_counts[1], (
        f"compile count grew with num_passes (2 vs 4): {decode_counts} — visit specialization leaked"
    )

    # 2. Prefill/mixed: after warming one multi-row shape, new (rows, tokens) buckets trigger ZERO recompiles!
    c = _tiny_config(num_passes=3)
    model, sconv, kv = _wire_model(c)

    def make_prefill(rows: int, tokens: int) -> tuple[torch.Tensor, StepInputs]:
        per = math.ceil(tokens / rows)
        cu = [min(i * per, tokens) for i in range(rows)] + [tokens]
        return torch.randn(tokens, c.hidden_size, dtype=torch.bfloat16), _prompt_step(c, cu, tokens)

    def run_prefill(compiled, compiles):
        # Warm multi-row symbolic shape
        out = compiled(*make_prefill(rows=2, tokens=6))
        assert out.shape == (6, c.hidden_size)
        warm_compiles = compiles[0]
        # Distinct (rows, tokens) buckets must reuse the exact same compiled frames under fail_on_recompile
        with torch.compiler.set_stance("fail_on_recompile"):
            for rows, tokens in ((2, 10), (3, 12), (4, 20)):
                out_n = compiled(*make_prefill(rows=rows, tokens=tokens))
                assert out_n.shape == (tokens, c.hidden_size)
        assert compiles[0] == warm_compiles

    count_compiles(model, run_prefill)


def test_each_core_layer_takes_its_own_loop_messages(monkeypatch):
    """A later pass gives each core layer the messages of its own four queries: the forward equals one where every
    message comes from a batched mix of all the core's queries, sliced by layer, and differs from one that hands every
    layer the first layer's (fp32 summation order differs between the two mixes, so equal to bf16 rounding)."""
    _patch_calls(monkeypatch)
    # a core of two blocks, so a later pass mixes a block of the last one beside its output: with the output alone,
    # every query's mix is the same
    c = dataclasses.replace(_tiny_config(num_passes=3), num_hidden_layers=8, core_end=6,
                            sliding_layers=frozenset({0, 1, 2, 4, 6}))
    model, _, _ = _wire_model(c)
    msg = model.message_input
    _real_weights(model)
    embeds = torch.randn(5, c.hidden_size, dtype=torch.bfloat16)

    def forward():
        # rows from position 0, which read nothing their rings held
        with torch.no_grad():
            return model(embeds, _prompt_step(c, [0, 2, 5], 5))

    out = forward()
    assert torch.isfinite(out).all()
    layers = msg.query.shape[0]

    def batched(blocks, output, layer):
        return attn_res(blocks, output, None, msg.scaled_query, None, 0.0, True).view(layers, 4, *output.shape)[layer]

    monkeypatch.setattr(msg, "forward", batched)
    torch.testing.assert_close(forward(), out, rtol=1.6e-2, atol=1e-2)
    monkeypatch.setattr(msg, "forward", lambda blocks, output, layer: batched(blocks, output, 0))
    assert not torch.allclose(forward().float(), out.float(), rtol=1.6e-2, atol=1e-2)


@pytest.mark.parametrize("layout", [{}, {"layers_per_block": 4, "core_start": 1, "core_end": 3}],
                         ids=["core-across-blocks", "core-inside-a-block"])
def test_a_repeated_tap_fills_each_of_its_columns(monkeypatch, layout):
    """DSpark may tap a visit twice, the output too: each column holds the visit's input, as a single tap does. In
    either loop layout the config takes, a core across block boundaries or one inside a block."""
    _patch_calls(monkeypatch)
    c = replace(_tiny_config(), **layout)
    model, _, _ = _wire_model(c)
    _real_weights(model)
    embeds = torch.randn(5, c.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        # rows from position 0, which read nothing their rings held
        out, tapped = model(embeds, _prompt_step(c, [0, 2, 5], 5), taps=(1, 4, 1, c.num_visits, c.num_visits))
        _, single = model(embeds, _prompt_step(c, [0, 2, 5], 5), taps=(1, 4))
    assert torch.isfinite(out).all()
    assert torch.equal(tapped[:, :3], single[:, [0, 1, 0]])
    assert torch.equal(tapped[:, 3], out) and torch.equal(tapped[:, 4], out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_compiled_decode_and_mixed_packed_sconv_parity(monkeypatch):
    """Real CUDA compile-vs-eager parity for Inkling2TextModel across singleton (T=1), odd (T=3),
    even (T=4) decode steps and a padded mixed step continuing rows, then a decode step captured in a CUDA graph and
    replayed on new inputs, checking the outputs and every SCONV block. At Inkling-2-Mini's hidden size, the one vLLM's
    fused conv + mix kernel takes besides 4608: the compiled model runs it on Hopper and SM10x, and the eager reference
    the two kernels it fuses."""
    from mstar.engine import apply_dynamo_config
    from mstar.model.inkling2.ops import conv_mix as conv_mix_ops

    apply_dynamo_config()
    _patch_calls(monkeypatch)
    # the prologue's relative logits are a tensor-core product, 16 deep at the least
    c = replace(_tiny_config(num_passes=2), hidden_size=2304, d_rel=16)
    fused, ran_fused = conv_mix_ops._fused, []

    def spy(*args):
        ran_fused.append(fused(*args))
        return ran_fused[-1]

    def reference(embeds, step):
        monkeypatch.setattr(conv_mix_ops, "_fused", lambda *args: False)
        want = eager_m(embeds, step)
        monkeypatch.setattr(conv_mix_ops, "_fused", spy)
        return want

    def build():
        torch.manual_seed(42)
        m = Inkling2TextModel(c, _formats(c))
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(std=0.05)
        m = m.to(device="cuda", dtype=torch.bfloat16)
        sconv = _FakeSconv(c, device="cuda")
        kv = _FakeKV()
        for layer in m.layers:
            layer.sconv = sconv
            layer.attn.kv = kv
        m.finalize()
        return m, sconv

    eager_m, eager_sconv = build()
    comp_m, comp_sconv = build()
    torch._dynamo.reset()
    compiled = torch.compile(comp_m, mode="default", dynamic=False)

    try:
        with torch.no_grad():
            # decode steps, then a padded mixed step: 3 rows, continuing from positions 3, 0 and 7, with 8 real
            # tokens inside a 10-token bucket; each over rings full of earlier inputs
            steps = [(rows, _decode_step(c, rows, "cuda")) for rows in (1, 3, 4)]
            steps.append((10, _prompt_step(c, [0, 1, 5, 8], 10, starts=[3, 0, 7], device="cuda")))
            for tokens, step in steps:
                g = torch.Generator(device="cuda").manual_seed(100 + tokens)
                embeds = torch.randn(tokens, c.hidden_size, device="cuda", dtype=torch.bfloat16, generator=g)
                held = torch.randn(eager_sconv.store.shape, device="cuda", generator=g).bfloat16()
                eager_sconv.store.copy_(held)
                comp_sconv.store.copy_(held)
                want = reference(embeds, step)
                got = compiled(embeds, step)
                real = min(tokens, 8)
                torch.testing.assert_close(got[:real], want[:real], rtol=2e-2, atol=2e-2)
                # past the sink's ring, which a prompt step's tokens race to write and no row reads
                torch.testing.assert_close(comp_sconv.store[:, 1:], eager_sconv.store[:, 1:], rtol=2e-2, atol=2e-2)

            rows, step = 4, _decode_step(c, 4, "cuda")
            static = torch.zeros(rows, c.hidden_size, device="cuda", dtype=torch.bfloat16)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                compiled(static, step)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graphed = compiled(static, step)
            for seed in (1, 2):
                g = torch.Generator(device="cuda").manual_seed(seed)
                embeds = torch.randn(rows, c.hidden_size, device="cuda", dtype=torch.bfloat16, generator=g)
                held = torch.randn(eager_sconv.store.shape, device="cuda", generator=g).bfloat16()
                eager_sconv.store.copy_(held)
                comp_sconv.store.copy_(held)
                static.copy_(embeds)
                graph.replay()
                torch.testing.assert_close(graphed, reference(embeds, step), rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(comp_sconv.store, eager_sconv.store, rtol=2e-2, atol=2e-2)
    finally:
        torch._dynamo.reset()
    capability = torch.cuda.get_device_capability()
    assert ran_fused and all(ran_fused) == (capability[0] in (9, 10)), (capability, ran_fused)


@_cuda
@pytest.mark.parametrize("ring,mode", [(4, "decode"), (4, "mixed"), (16, "verify"), (16, "mixed")])
@pytest.mark.parametrize("num_queries,normed", [(1, True), (3, False)], ids=["q1-normed", "q3-fp32"])
def test_cuda_conv_mix_matches_torch_fallback(ring, mode, num_queries, normed):
    """Op-level parity for `conv_mix` on CUDA against its CPU torch fallback at ring=4, the ring this model declares,
    and ring=16, a DSpark verify block's. Decode and verify rows whose taps or writes wrap the ring, and mixed steps
    with tail writes."""
    from mstar.model.inkling2.ops import conv_mix as conv_mix_ops
    from mstar.model.inkling2.ops.conv_mix import conv_mix

    torch.manual_seed(16)
    hidden, kv_heads, taps, n_stack = 2304, 2, 4, 3
    stream_width = hidden // kv_heads
    stream_offset = 256
    sconv_width = stream_offset + 2 * stream_width
    num_slots = 5  # slot 0 is the sink; slots 1..4 hold live rows

    if mode != "mixed":
        # Two live rows plus one sink padding row. The verify rows' 8 tokens (13..20, 27..34) wrap at 16 and at 32.
        # A decode row's one token reads its 3 earlier taps across a multiple of 4.
        span = 8 if mode == "verify" else 1
        pos = torch.cat([
            torch.arange(13, 13 + span),
            torch.arange(27, 27 + span) if mode == "verify" else torch.tensor([18]),
            torch.zeros(span, dtype=torch.long),
        ])
        slots = torch.tensor([1, 2, 0], dtype=torch.int32)
        addr_cpu = conv_slots(pos, slots, 0, ring, taps, span=span)
    else:
        # Three live rows starting at 14 (len 1), 0 (len 7), 29 (len 4) inside a 14-token padded bucket.
        pos = torch.cat([
            torch.tensor([14]),
            torch.arange(0, 7),
            torch.arange(29, 33),
            torch.zeros(2, dtype=torch.long),
        ])
        slots = torch.tensor([1, 2, 3], dtype=torch.int32)
        last_tok = torch.tensor([0, 7, 11], dtype=torch.long)
        addr_cpu = conv_slots(pos, slots, 0, ring, taps, last=last_tok)

    tokens = pos.shape[0]
    x_cpu = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16)
    weight_cpu = (torch.randn(hidden, taps) * 0.25).to(torch.bfloat16)
    cache_cpu = (torch.randn(num_slots, kv_heads, ring, sconv_width) * 0.5).to(torch.bfloat16)
    stack_cpu = (torch.randn(n_stack, tokens, hidden) * 0.5).to(torch.bfloat16)
    queries_cpu = (torch.randn(num_queries, hidden) * 0.5) * hidden**-0.5
    norm_cpu = torch.randn(num_queries, hidden).to(torch.bfloat16) if normed else None
    residual_cpu = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16) if normed else None
    addend_cpu = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16) if normed else None
    last_cpu = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16) if not normed else None

    def to_cuda(t):
        return None if t is None else t.cuda()

    x_gpu = x_cpu.cuda()
    weight_gpu = weight_cpu.cuda()
    cache_gpu = cache_cpu.clone().cuda()
    stack_gpu = stack_cpu.cuda()
    queries_gpu = queries_cpu.cuda()
    norm_gpu = to_cuda(norm_cpu)
    residual_gpu = to_cuda(residual_cpu)
    addend_gpu = to_cuda(addend_cpu)
    last_gpu = to_cuda(last_cpu)
    addr_gpu = ShortConvAddress(*(to_cuda(f) for f in addr_cpu))

    capability = torch.cuda.get_device_capability()
    assert conv_mix_ops._fused(x_gpu, weight_gpu, cache_gpu, stack_gpu, queries_gpu, stream_offset, stream_width) == (
        capability[0] in (9, 10)
    )

    conv_out_cpu = torch.empty(tokens, hidden, dtype=torch.bfloat16)
    conv_out_gpu = torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda")

    want = conv_mix(
        x_cpu, weight_cpu, cache_cpu, addr_cpu.pos, addr_cpu.block_table, addr_cpu.seq_idx, addr_cpu.slot_mapping,
        addr_cpu.query_start, addr_cpu.tail, stream_offset, stream_width, conv_out_cpu, residual_cpu, addend_cpu,
        stack_cpu, last_cpu, queries_cpu, norm_cpu, 1e-6,
    )
    got = conv_mix(
        x_gpu, weight_gpu, cache_gpu, addr_gpu.pos, addr_gpu.block_table, addr_gpu.seq_idx, addr_gpu.slot_mapping,
        addr_gpu.query_start, addr_gpu.tail, stream_offset, stream_width, conv_out_gpu, residual_gpu, addend_gpu,
        stack_gpu, last_gpu, queries_gpu, norm_gpu, 1e-6,
    )

    live = ~addr_cpu.padding
    assert got.dtype == want.dtype
    tol = dict(rtol=2e-2, atol=2e-2) if normed else dict(rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got[:, live].cpu().float(), want[:, live].float(), **tol)
    torch.testing.assert_close(conv_out_gpu[live].cpu(), conv_out_cpu[live], rtol=2e-2, atol=2e-2)
    # Padding tokens of decode and verify rows write slot -1, so slot 0 is untouched. A mixed step's live tokens race
    # on slot 0.
    start_slot = 1 if mode == "mixed" else 0
    torch.testing.assert_close(cache_gpu[start_slot:].cpu(), cache_cpu[start_slot:], rtol=0, atol=0)
