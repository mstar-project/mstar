"""Numerical parity and bounded-frame whole-node compile checks for Inkling 2's kernel fusions."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from mstar.engine.precision import apply_precision
from mstar.engine.resources.rms_norm.rms_norm import _rms_norm_portable
from mstar.model.inkling2.components.language_model import (
    ConvIndex,
    DynamicConv,
    Inkling2ForCausalLM,
    Inkling2TextModel,
    MessageGate,
    MessageResidual,
    StateMix,
    StepInputs,
    _rms,
    _rms_norm_cast,
    conv_index,
)
from mstar.model.inkling2.config import Inkling2Config
from mstar.model.inkling2.inkling2_model import Inkling2Model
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


def _ref_state_mix(query: torch.Tensor, states: list[torch.Tensor]) -> torch.Tensor:
    stacked = _rms(torch.stack(states, dim=-2), 1e-6)
    scores = torch.einsum("tnh,qh->tqn", stacked, query.float()) * stacked.shape[-1] ** -0.5
    weights = scores.softmax(dim=-1, dtype=torch.float32)
    return torch.einsum("tqn,tnh->tqh", weights, stacked)


def test_rms_norm_cast_matches_portable_fp32_exact():
    torch.manual_seed(0)
    x = torch.randn(7, 64, dtype=torch.float32)
    w = torch.randn(64, dtype=torch.bfloat16)
    ref = _rms_norm_portable(x, w.to(x.dtype), 1e-6).to(torch.bfloat16)
    got = _rms_norm_cast(x, w, 1e-6, torch.bfloat16)
    assert torch.equal(got, ref)


def test_fused_message_gate_matches_separate_projections():
    torch.manual_seed(1)
    hidden, rank, eps = 64, 16, 1e-6
    gate = MessageGate(hidden, rank, eps)
    nn.init.normal_(gate.down_proj.weight, std=0.1)
    forget_w = torch.randn(hidden, rank) * 0.1
    gain_w = torch.randn(hidden, rank) * 0.1
    gate.up_proj.weight.weight_loader(gate.up_proj.weight, forget_w, "forget")
    gate.up_proj.weight.weight_loader(gate.up_proj.weight, gain_w, "gain")
    gate.down_proj.to(torch.bfloat16)

    x = torch.randn(5, hidden, dtype=torch.float32)
    msg = torch.randn(5, hidden, dtype=torch.float32)
    got = gate(x, msg)

    g = torch.cat([_rms(x, eps), _rms(msg, eps)], dim=-1)
    g = gate.down_proj(g.to(gate.down_proj.weight.dtype)).float()
    ref_forget = torch.tanh(torch.nn.functional.linear(g, forget_w))
    ref_gain = torch.tanh(torch.nn.functional.linear(g, gain_w))
    ref = (1 - ref_forget) * x + ref_gain * msg
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("n_blocks", [0, 1, 2, 4])
def test_prenormed_state_mix_and_batched_message_residual_match_reference(n_blocks):
    torch.manual_seed(2)
    tokens, hidden, loop_layers = 6, 32, 4
    blocks = [torch.randn(tokens, hidden, dtype=torch.bfloat16) for _ in range(n_blocks)]
    partial = torch.randn(tokens, hidden, dtype=torch.float32)
    normed_blocks = (
        torch.stack([_rms(b, 1e-6) for b in blocks], dim=1)
        if blocks else torch.empty(tokens, 0, hidden, dtype=torch.float32)
    )

    mix = StateMix()
    query = torch.randn(3, hidden, dtype=torch.float32)
    got = mix(query, normed_blocks, partial)
    ref = _ref_state_mix(query, [*blocks, partial])
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    msg_res = MessageResidual(loop_layers, hidden, mix)
    nn.init.normal_(msg_res.query)
    out = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    batched = msg_res(normed_blocks, out)
    assert batched.shape == (loop_layers, 4, tokens, hidden)
    assert batched.is_contiguous()
    for i in range(loop_layers):
        ref_i = _ref_state_mix(msg_res.query[i], [*blocks, out]).unbind(1)
        for j in range(4):
            torch.testing.assert_close(batched[i, j], ref_i[j], atol=1e-6, rtol=1e-6)


def test_dynamic_conv_fast_decode_matches_windows_exact():
    torch.manual_seed(3)
    rows, heads, head_dim, hidden, kernel = 5, 4, 8, 24, 4
    channels = heads * head_dim
    conv = DynamicConv(channels, hidden, heads, kernel)
    nn.init.normal_(conv.static_weight, std=0.2)
    nn.init.normal_(conv.weight_proj.weight, std=0.2)
    conv.to(torch.bfloat16)

    x = torch.randn(rows, channels, dtype=torch.bfloat16)
    dyn_in = torch.randn(rows, hidden, dtype=torch.bfloat16)
    state = torch.randn(rows, channels, kernel - 1, dtype=torch.float32)

    cu = torch.arange(rows + 1, dtype=torch.int32)
    ref_idx = conv_index(cu, rows, kernel)
    decode_idx = ConvIndex(decode_rows=torch.arange(rows, dtype=torch.int32))

    ref_out, ref_state = conv(x, dyn_in, state.clone(), ref_idx)
    dec_out, dec_state = conv(x, dyn_in, state.clone(), decode_idx)
    assert torch.equal(dec_out, ref_out)
    assert torch.equal(dec_state, ref_state)


def test_precision_policy_and_capture_compile_mode():
    c = _tiny_config()
    with torch.device("meta"):
        model = Inkling2ForCausalLM(c)
    apply_precision(model, object.__new__(Inkling2Model).get_node_precision("LLM"))
    for layer in range(c.core_start, c.core_end):
        for name in ("q", "k", "v", "mlp"):
            gate = model.model.layers[layer].gates[name]
            assert gate.up_proj.weight.dtype == torch.float32
            assert gate.down_proj.weight.dtype == torch.bfloat16

    sub = object.__new__(LLMSubmodule)
    assert sub.capture_compile_mode(LLMSubmodule.DECODE_WALK) == "default"
    assert sub.capture_compile_mode(LLMSubmodule.PREFILL_WALK) == "default"
    assert sub.capture_compile_mode(MIXED) == "default"
    assert "compile_regions" not in LLMSubmodule.__dict__
    assert "get_accelerator_graph_configs" not in LLMSubmodule.__dict__
    assert not getattr(LLMSubmodule, "disable_torch_compile", False)


class _FakeReached:
    def __init__(self, state: torch.Tensor):
        self.fields = {"state": state}


class _FakeSconv:
    def __init__(self, num_visits: int, channels: int, taps: int, device: str = "cpu"):
        self.store = [None] * num_visits
        self.channels = channels
        self.taps = taps
        self.device = device
        self.rows = 1
        self.seen_visits: list[int] = []

    @torch.compiler.disable
    def read(self, visit: int) -> _FakeReached:
        assert isinstance(visit, int)
        self.seen_visits.append(visit)
        buf = self.store[visit]
        if buf is None or buf.shape[0] != self.rows:
            buf = torch.zeros(self.rows, self.channels, self.taps, dtype=torch.float32, device=self.device)
        return _FakeReached(buf.clone())

    @torch.compiler.disable
    def write(self, visit: int, *, state: torch.Tensor) -> None:
        assert isinstance(visit, int)
        assert state.shape == (self.rows, self.channels, self.taps)
        self.store[visit] = state.clone()


class _FakeKV:
    def __init__(self):
        self.seen_visits: list[int] = []

    @torch.compiler.disable
    def add_read(self, visit: int, q: torch.Tensor, **kwargs) -> torch.Tensor:
        assert isinstance(visit, int)
        self.seen_visits.append(visit)
        return torch.zeros_like(q)


class _StubExperts(nn.Module):
    def forward(self, m: torch.Tensor, w: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return m * w.sum(dim=-1, keepdim=True).to(m.dtype)


def _wire_model(config: Inkling2Config) -> tuple[Inkling2TextModel, _FakeSconv, _FakeKV]:
    torch.manual_seed(0)
    model = Inkling2TextModel(config)
    kv_dim = config.num_key_value_heads * config.head_dim
    sconv = _FakeSconv(config.num_visits, 2 * kv_dim + 2 * config.hidden_size, config.conv_kernel_size - 1)
    kv = _FakeKV()
    for layer in model.layers:
        layer.sconv = sconv
        layer.attn.kv = kv
        layer.attn_conv.finalize()
        layer.mlp_conv.finalize()
        if not layer.full:
            layer.attn.k_conv.finalize()
            layer.attn.v_conv.finalize()
        layer.router.finalize_weights(topk_kernel=False)
        # On CPU, FusedExperts falls back to a data-dependent .nonzero() loop; use a tiny graph-safe
        # module here so this test measures Inkling 2's own frame count, as mstar::fused_experts does on CUDA.
        layer.experts = _StubExperts()
    model.to(torch.bfloat16)
    for m in model.modules():
        if hasattr(m, "folded"):
            m.folded = m.folded.float()
    return model, sconv, kv


def test_whole_node_compile_has_no_visit_specialization_and_collapses_prefill_shapes(monkeypatch):
    import mstar.model.inkling2.components.language_model as lm

    @torch.compiler.disable
    def fake_add_read(kv, visit, q, **kw):
        return kv.add_read(visit, q, **kw)

    monkeypatch.setattr(lm, "add_read", fake_add_read)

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
        sconv.rows = 4
        embeds = torch.randn(4, c.hidden_size, dtype=torch.bfloat16)
        step = StepInputs(ConvIndex(decode_rows=torch.arange(4, dtype=torch.int32)), torch.ones(4))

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
        sconv.rows = rows
        per = math.ceil(tokens / rows)
        cu = torch.tensor([min(i * per, tokens) for i in range(rows + 1)], dtype=torch.int32)
        cu[-1] = tokens
        return (
            torch.randn(tokens, c.hidden_size, dtype=torch.bfloat16),
            StepInputs(conv_index(cu, tokens, c.conv_kernel_size), torch.ones(tokens)),
        )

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


def test_causal_conv1d_update_eager_preserves_inplace_contract():
    from mstar.utils.causal_conv1d import causal_conv1d_update

    x = torch.randn(3, 8, dtype=torch.float32)
    state = torch.randn(3, 8, 3, dtype=torch.float32)
    weight = torch.randn(8, 4, dtype=torch.float32)
    out = causal_conv1d_update(x, state, weight, conv_state_indices=torch.arange(3, dtype=torch.int32),
                               null_block_id=None)
    assert out.data_ptr() == x.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_compiled_decode_and_mixed_packed_sconv_parity(monkeypatch):
    """Real CUDA compile-vs-eager parity for Inkling2TextModel across singleton (T=1), odd (T=3),
    even (T=4) decode steps and a padded mixed step, checking both outputs and all 4 packed SCONV slices."""
    import mstar.model.inkling2.components.language_model as lm
    from mstar.engine import apply_dynamo_config

    apply_dynamo_config()

    @torch.compiler.disable
    def fake_add_read(kv, visit, q, **kw):
        return kv.add_read(visit, q, **kw)

    monkeypatch.setattr(lm, "add_read", fake_add_read)

    c = _tiny_config(num_passes=2)
    kv_dim = c.num_key_value_heads * c.head_dim
    channels = 2 * kv_dim + 2 * c.hidden_size
    taps = c.conv_kernel_size - 1

    def build():
        torch.manual_seed(42)
        m = Inkling2TextModel(c)
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(std=0.05)
        m = m.to(device="cuda", dtype=torch.bfloat16)
        sconv = _FakeSconv(c.num_visits, channels, taps, device="cuda")
        kv = _FakeKV()
        for layer in m.layers:
            layer.sconv = sconv
            layer.attn.kv = kv
            layer.attn_conv.finalize()
            layer.mlp_conv.finalize()
            if not layer.full:
                layer.attn.k_conv.finalize()
                layer.attn.v_conv.finalize()
            layer.router.finalize_weights(topk_kernel=True)
        for mod in m.modules():
            if hasattr(mod, "folded"):
                mod.folded = mod.folded.float()
        return m, sconv

    eager_m, eager_sconv = build()
    comp_m, comp_sconv = build()
    torch._dynamo.reset()
    compiled = torch.compile(comp_m, mode="default", dynamic=False)

    try:
        with torch.no_grad():
            for rows in (1, 3, 4):
                g = torch.Generator(device="cuda").manual_seed(100 + rows)
                embeds = torch.randn(rows, c.hidden_size, device="cuda", dtype=torch.bfloat16, generator=g)
                log_scale = torch.ones(rows, device="cuda", dtype=torch.float32)
                decode_rows = torch.arange(rows, dtype=torch.int32, device="cuda")
                step = StepInputs(ConvIndex(decode_rows=decode_rows), log_scale)
                eager_sconv.rows = comp_sconv.rows = rows
                init_states = [
                    torch.randn(rows, channels, taps, device="cuda", dtype=torch.float32, generator=g)
                    for _ in range(c.num_visits)
                ]
                eager_sconv.store = [s.clone() for s in init_states]
                comp_sconv.store = [s.clone() for s in init_states]

                want = eager_m(embeds, step)
                got = compiled(embeds, step)
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
                for v in range(c.num_visits):
                    torch.testing.assert_close(comp_sconv.store[v], eager_sconv.store[v], rtol=2e-2, atol=2e-2)

            # Padded mixed step: 3 rows with 8 real tokens inside a 10-token bucket
            rows, tokens = 3, 10
            cu = torch.tensor([0, 1, 5, 8], dtype=torch.int32, device="cuda")
            embeds = torch.randn(tokens, c.hidden_size, device="cuda", dtype=torch.bfloat16)
            step = StepInputs(conv_index(cu, tokens, c.conv_kernel_size), torch.ones(tokens, device="cuda"))
            eager_sconv.rows = comp_sconv.rows = rows
            init_states = [
                torch.randn(rows, channels, taps, device="cuda", dtype=torch.float32) for _ in range(c.num_visits)
            ]
            eager_sconv.store = [s.clone() for s in init_states]
            comp_sconv.store = [s.clone() for s in init_states]
            want = eager_m(embeds, step)
            got = compiled(embeds, step)
            torch.testing.assert_close(got[:8], want[:8], rtol=2e-2, atol=2e-2)
            for v in range(c.num_visits):
                torch.testing.assert_close(comp_sconv.store[v], eager_sconv.store[v], rtol=2e-2, atol=2e-2)
    finally:
        torch._dynamo.reset()
