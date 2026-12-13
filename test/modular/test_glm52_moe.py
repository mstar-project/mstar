"""GLM-5.2 MoE block: the noaux_tc router, fp8-resident expert dispatch vs
the bf16 reference, the post-load dtype guards, the fused-allreduce path,
and the end-to-end reduced fp8 load (whose checkpoint fabricator the
indexer / MTP / read-plan suites reuse).
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _cpu_rmsnorm(x, weight, eps=1e-6):
    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def _cpu_flashinfer() -> types.ModuleType:
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(rmsnorm=_cpu_rmsnorm)
    return fi


@pytest.fixture(autouse=True)
def _cpu_flashinfer_without_the_real_one(monkeypatch):
    # per test: left in sys.modules, the stand-in breaks find_spec("flashinfer")
    # in every file collected after this one
    if importlib.util.find_spec("flashinfer") is None:
        monkeypatch.setitem(sys.modules, "flashinfer", _cpu_flashinfer())


from mstar.model.components.moe import NoAuxTcRouter  # noqa: E402
from mstar.model.glm52.components.causal_lm import Glm52ForCausalLM  # noqa: E402
from mstar.model.glm52.components.indexer import is_full_indexer_layer  # noqa: E402
from mstar.model.glm52.components.moe import Glm52SparseMoeBlock  # noqa: E402
from mstar.model.glm52.config import Glm52ModelConfig  # noqa: E402
from mstar.model.glm52.tests.testing import fake_quantize_fp8_block  # noqa: E402
from mstar.model.glm52.weight_loader import (  # noqa: E402
    load_glm52_hf_weights,
    restore_fp32_params,
)
from mstar.utils.fp8_block import dequantize_fp8_block_weight  # noqa: E402

BLOCK = (16, 16)


def _noaux_tc_reference(h, weight, bias, top_k, scale):
    """DeepSeek-V3 noaux_tc with n_group=1, transcribed from the rule:
    sigmoid affinities; the correction bias moves only the SELECTION; the
    combine weights are the raw affinities of the picked experts,
    normalized over the picked set, times the routed scale.
    """
    scores = torch.sigmoid(h.float() @ weight.float().T)
    ids = torch.topk(scores + bias.float(), k=top_k, dim=-1, sorted=False).indices
    weights = torch.gather(scores, 1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * scale
    return weights, ids


def test_gate_is_noaux_tc_groupless():
    """GLM's router is the DeepSeek-V3 noaux_tc sigmoid gate with n_group=1 —
    pin it bitwise against an independent transcription of the rule."""
    torch.manual_seed(0)
    glm = NoAuxTcRouter(
        hidden_size=64, n_routed_experts=8, num_experts_per_tok=3,
        routed_scaling_factor=2.5, norm_topk_prob=True,
    )
    glm.weight.data.normal_(0, 0.1)
    glm.e_score_correction_bias.data.normal_(0, 0.5)

    h = torch.randn(17, 64)
    w_ref, ids_ref = _noaux_tc_reference(
        h, glm.weight, glm.e_score_correction_bias, top_k=3, scale=2.5)
    w_glm, ids_glm, state = glm(h)
    assert state is None  # stateless, per the router contract
    assert torch.equal(ids_ref, ids_glm)
    assert torch.equal(w_ref, w_glm)
    # the bias steers selection only: a huge bias on one expert makes it a
    # pick for every token while the combine weights stay raw affinities
    glm.e_score_correction_bias.data[5] = 100.0
    w_glm, ids_glm, _ = glm(h)
    assert (ids_glm == 5).any(dim=-1).all()
    assert (w_glm <= 2.5).all()
    # the fp32 router cache (finalize_weights) is the same values, bitwise
    glm.e_score_correction_bias.data[5] = 0.0
    w_before, ids_before, _ = glm(h)
    glm.finalize_weights()
    w_after, ids_after, _ = glm(h)
    assert torch.equal(w_before, w_after) and torch.equal(ids_before, ids_after)


def _fill_expert_weights(block_fp8, block_bf16, cfg):
    """Give both blocks the same experts: fp8 bytes vs their fp32 dequant."""
    shard = cfg.moe_intermediate_size
    refs = []
    for e in range(cfg.n_routed_experts):
        g = torch.randn(shard, cfg.hidden_size) * 0.1
        u = torch.randn(shard, cfg.hidden_size) * 0.1
        d = torch.randn(cfg.hidden_size, shard) * 0.1
        g8, gs, _ = fake_quantize_fp8_block(g, BLOCK)
        u8, us, _ = fake_quantize_fp8_block(u, BLOCK)
        d8, ds, _ = fake_quantize_fp8_block(d, BLOCK)
        srow = shard // BLOCK[0]

        exp8 = block_fp8.experts
        exp8.gate_up_proj_fp8.data[e, :shard] = g8.view(torch.uint8)
        exp8.gate_up_proj_fp8.data[e, shard:] = u8.view(torch.uint8)
        exp8.gate_up_proj_scale_inv.data[e, :srow] = gs
        exp8.gate_up_proj_scale_inv.data[e, srow:] = us
        exp8.down_proj_fp8.data[e] = d8.view(torch.uint8)
        exp8.down_proj_scale_inv.data[e] = ds

        # fp32 dequant (not bf16) so both paths multiply identical values.
        g32 = dequantize_fp8_block_weight(g8, gs, BLOCK, out_dtype=torch.float32)
        u32 = dequantize_fp8_block_weight(u8, us, BLOCK, out_dtype=torch.float32)
        d32 = dequantize_fp8_block_weight(d8, ds, BLOCK, out_dtype=torch.float32)
        exp16 = block_bf16.experts
        exp16.gate_up_proj.data[e, :shard] = g32
        exp16.gate_up_proj.data[e, shard:] = u32
        exp16.down_proj.data[e] = d32
        refs.append((g8, u8, d8))
    return refs


def test_fp8_resident_dispatch_matches_bf16_dispatch():
    torch.manual_seed(1)
    cfg8 = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    cfg = Glm52ModelConfig.reduced()
    block8 = Glm52SparseMoeBlock(cfg8)
    block = Glm52SparseMoeBlock(cfg)
    assert block8.fp8_experts and not block.fp8_experts

    block8.gate.weight.data.normal_(0, 0.1)
    block8.gate.e_score_correction_bias.data.normal_(0, 0.5)
    block.gate.load_state_dict(block8.gate.state_dict())
    for p, p8 in zip(
        block.shared_expert.parameters(),
        block8.shared_expert.parameters(), strict=True,
    ):
        p8.data.normal_(0, 0.05)
        p.data.copy_(p8.data)

    _fill_expert_weights(block8, block, cfg)

    x = torch.randn(6, cfg.hidden_size) * 0.1
    out8 = block8(x)
    out = block(x)
    # Same loop shape, same fp32 operands -> bitwise equal.
    assert torch.equal(out8, out)


def _hf_routed(flat, topk_weights, topk_ids, expert_weights):
    """HF GlmMoeDsaExperts: the bf16 expert output times the fp32 router
    weight, downcast once into the index_add_."""
    final = torch.zeros_like(flat)
    mask = F.one_hot(topk_ids, num_classes=len(expert_weights)).permute(2, 1, 0)
    for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()[:, 0].tolist():
        top_k_pos, token_idx = torch.where(mask[e])
        gate_up, down = expert_weights[e]
        gate, up = F.linear(flat[token_idx], gate_up).chunk(2, dim=-1)
        out = F.linear(F.silu(gate) * up, down)
        out = out * topk_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, out.to(final.dtype))
    return final


def _bf16_block(cfg):
    block = Glm52SparseMoeBlock(cfg)
    for prm in block.parameters():
        if prm.dtype.is_floating_point:
            prm.data.normal_(0, 0.05)
    block.gate.e_score_correction_bias.data.normal_(0, 0.5)
    block.to(torch.bfloat16)
    restore_fp32_params(block)
    return block


def test_bf16_combine_keeps_fp32_routing_weights():
    """Both reference dispatches match HF's fp32-weight combine bitwise
    with bf16 activations, where a bf16 cast of the weights shows."""
    torch.manual_seed(5)
    cfg = Glm52ModelConfig.reduced()
    cfg8 = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    block, block8 = _bf16_block(cfg), _bf16_block(cfg8)
    _fill_expert_weights(block8, block, cfg)

    x = (torch.randn(32, cfg.hidden_size) * 0.5).bfloat16()
    for blk in (block, block8):
        if blk.fp8_experts:
            deq = [
                tuple(
                    dequantize_fp8_block_weight(
                        getattr(blk.experts, f"{n}_fp8")[e],
                        getattr(blk.experts, f"{n}_scale_inv")[e],
                        block_size=BLOCK, out_dtype=torch.bfloat16,
                    )
                    for n in ("gate_up_proj", "down_proj")
                )
                for e in range(cfg.n_routed_experts)
            ]
        else:
            deq = list(zip(blk.experts.gate_up_proj, blk.experts.down_proj, strict=True))
        topk_weights, topk_ids, _ = blk.gate(x)
        assert topk_weights.dtype == torch.float32
        ref = _hf_routed(x, topk_weights, topk_ids, deq) + blk.shared_expert(x)
        assert torch.equal(blk(x), ref), f"fp8_experts={blk.fp8_experts}"


def test_fused_dispatch_receives_fp32_routing_weights(monkeypatch):
    """The fused kernel loads topk_weights at their own dtype, so the block
    must hand it the fp32 router output."""
    seen = {}

    def fake_fused_experts_fp8(flat, *args, **kwargs):
        seen["dtype"] = args[4].dtype
        return torch.zeros_like(flat)

    fake = types.ModuleType("mstar.utils.fused_moe")
    fake.fused_experts_fp8 = fake_fused_experts_fp8
    monkeypatch.setitem(sys.modules, "mstar.utils.fused_moe", fake)

    torch.manual_seed(6)
    block8 = _bf16_block(Glm52ModelConfig.reduced_fp8(block=BLOCK))
    block8._use_fused = True
    block8(torch.randn(4, block8.hidden_size).bfloat16())
    assert seen["dtype"] == torch.float32


def test_submodule_refuses_post_load_dtype_cast():
    """The engine manager casts the submodule to bf16 AFTER get_submodule;
    that must not re-narrow the fp32 scales/bias restore_fp32_params set."""
    from mstar.model.glm52.submodules import Glm52LLMSubmodule

    torch.manual_seed(3)
    cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    lm = Glm52ForCausalLM(cfg)
    moe = lm.model.layers[1].mlp
    moe.experts.gate_up_proj_scale_inv.data.normal_(0, 0.1)
    moe.gate.e_score_correction_bias.data.normal_(0, 0.5)
    scales_before = moe.experts.gate_up_proj_scale_inv.data.clone()
    bias_before = moe.gate.e_score_correction_bias.data.clone()

    sub = Glm52LLMSubmodule(language_model=lm, config=cfg)
    sub.to(device="cpu", dtype=torch.bfloat16)  # the engine manager's call

    assert moe.experts.gate_up_proj_scale_inv.dtype == torch.float32
    assert moe.gate.e_score_correction_bias.dtype == torch.float32
    assert torch.equal(moe.experts.gate_up_proj_scale_inv.data, scales_before)
    assert torch.equal(moe.gate.e_score_correction_bias.data, bias_before)
    assert moe.experts.gate_up_proj_fp8.dtype == torch.uint8


def test_default_dispatch_is_fused_where_the_kernel_runs(monkeypatch):
    """kernels: auto (the default) resolves to the fused kernel when it can run and to the
    reference loop when it cannot; blocks that never see the load hook stay on reference,
    and kernels: reference keeps the loop wherever the kernel runs."""
    import mstar.model.glm52.components.moe as moe_mod

    cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    assert cfg.kernels == "auto"
    assert Glm52SparseMoeBlock(cfg)._use_fused is False
    for available in (True, False):
        monkeypatch.setattr(moe_mod, "fused_fp8_available", lambda dev, block, a=available: a)
        block = Glm52SparseMoeBlock(cfg)
        block.process_weights_after_loading("cpu")
        assert block._use_fused is available
    ref_cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    ref_cfg.kernels = "reference"
    block = Glm52SparseMoeBlock(ref_cfg)
    block.process_weights_after_loading("cpu")
    assert block._use_fused is False


@pytest.mark.parametrize("native", [torch.float8_e4m3fnuz, torch.float8_e4m3fn], ids=["gfx942", "gfx950"])
def test_rocm_experts_take_the_grouped_kernels_at_every_size(monkeypatch, native):
    """Only FNUZ needs a conversion, but both AMD formats use the grouped kernel at decode."""
    import mstar.model.glm52.components.moe as moe_mod
    from mstar import platforms

    fnuz = native == torch.float8_e4m3fnuz
    monkeypatch.setattr(moe_mod, "fused_fp8_available", lambda dev, block: True)
    monkeypatch.setattr(
        platforms, "resolve_platform",
        lambda: types.SimpleNamespace(
            is_cuda=lambda: False, is_rocm=lambda: True, fp8_dtype=lambda device=None: native,
        ),
    )
    torch.manual_seed(7)
    block = _bf16_block(Glm52ModelConfig.reduced_fp8(block=BLOCK))
    exp = block.experts
    exp.gate_up_proj_fp8.data.random_(0, 256)
    exp.gate_up_proj_fp8.data.masked_fill_((exp.gate_up_proj_fp8.data & 0x7F) == 0x7F, 0x01)
    exp.gate_up_proj_fp8.data[0, 0, 0] = 0x80
    exp.down_proj_fp8.data.fill_(0x38)  # 1.0 in e4m3fn, 0.5 in FNUZ
    exp.down_proj_scale_inv.data.fill_(0.5)
    gate_up = exp.gate_up_proj_fp8.data.clone()
    block.process_weights_after_loading("cuda")
    block.process_weights_after_loading("cuda")  # converts once
    assert block._use_fused and block.fp8_dtype == native
    assert not block._decode_kernel and not block._router_kernel
    expected = gate_up.masked_fill(gate_up == 0x80, 0) if fnuz else gate_up
    assert torch.equal(exp.gate_up_proj_fp8.data, expected)
    assert bool((exp.down_proj_scale_inv == (1.0 if fnuz else 0.5)).all())

    seen = []
    monkeypatch.setattr(block, "_dispatch_prefill", lambda flat, w, ids: seen.append(flat.shape[0]) or
                        torch.zeros_like(flat))
    fake = types.ModuleType("mstar.utils.fused_moe")
    fake.fused_experts_fp8 = lambda *a, **k: pytest.fail("ROCm bypassed grouped kernels")
    monkeypatch.setitem(sys.modules, "mstar.utils.fused_moe", fake)
    for tokens in (1, 64, 65):
        block(torch.randn(tokens, block.hidden_size).bfloat16())
    assert seen == [1, 64, 65]


def test_e4m3fn_to_e4m3fnuz_exact_and_refuses_nan_bytes():
    """All 254 finite e4m3fn bytes + -0 (0x80) convert exactly; NaN bytes (0x7f, 0xff) are refused."""
    from mstar.utils.fp8_block import e4m3fn_to_e4m3fnuz_

    # All 254 non-NaN byte values
    valid = torch.tensor([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8).view(1, -1)
    scale = torch.tensor([[0.5]], dtype=torch.float32)
    ref = valid.view(torch.float8_e4m3fn).float() * scale
    w = valid.clone()
    s = scale.clone()
    e4m3fn_to_e4m3fnuz_(w, s)
    got = w.view(torch.float8_e4m3fnuz).float() * s
    assert torch.equal(got, ref)
    assert not (w == 0x80).any()

    # NaN bytes (0x7f, 0xff) must raise ValueError without mutating either tensor
    for nan_byte in (0x7F, 0xFF):
        bad_w = torch.tensor([[0x80, 0x38], [0x00, nan_byte]], dtype=torch.uint8)
        bad_s = torch.tensor([[0.5], [1.0]], dtype=torch.float32)
        orig_w, orig_s = bad_w.clone(), bad_s.clone()
        with pytest.raises(ValueError, match="NaN"):
            e4m3fn_to_e4m3fnuz_(bad_w, bad_s)
        assert torch.equal(bad_w, orig_w) and torch.equal(bad_s, orig_s)


def test_to_native_fp8_scans_both_weights_before_mutating():
    """A NaN byte in down_proj_fp8 must reject the whole expert block without mutating
    gate_up_proj_fp8 (including its 0x80 bytes) or either scale tensor."""
    from mstar.model.components.moe import to_native_fp8_

    for nan_byte in (0x7F, 0xFF):
        experts = torch.nn.Module()
        experts.gate_up_proj_fp8 = torch.tensor([[[0x80, 0x38], [0x00, 0x40]]], dtype=torch.uint8)
        experts.gate_up_proj_scale_inv = torch.tensor([[[0.5]]], dtype=torch.float32)
        experts.down_proj_fp8 = torch.tensor([[[0x80, 0x38], [0x00, nan_byte]]], dtype=torch.uint8)
        experts.down_proj_scale_inv = torch.tensor([[[1.25]]], dtype=torch.float32)

        orig_gu_w = experts.gate_up_proj_fp8.clone()
        orig_gu_s = experts.gate_up_proj_scale_inv.clone()
        orig_dn_w = experts.down_proj_fp8.clone()
        orig_dn_s = experts.down_proj_scale_inv.clone()

        with pytest.raises(ValueError, match="NaN"):
            to_native_fp8_(experts, torch.float8_e4m3fn, torch.float8_e4m3fnuz)

        assert torch.equal(experts.gate_up_proj_fp8, orig_gu_w)
        assert torch.equal(experts.gate_up_proj_scale_inv, orig_gu_s)
        assert torch.equal(experts.down_proj_fp8, orig_dn_w)
        assert torch.equal(experts.down_proj_scale_inv, orig_dn_s)


def test_fused_kernel_needs_its_scale_block():
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    from mstar.model.glm52.components.moe import fused_fp8_available

    assert not fused_fp8_available(cpu, (128, 128))
    assert not fused_fp8_available(cuda, BLOCK)


def test_unknown_kernels_value_is_refused_at_construction():
    """A typo ("Auto", "triton") would resolve to the reference loop and serve eager behind
    a warning; the block refuses it up front."""
    from mstar.model.glm52.config import KERNELS

    for bad in ("Auto", "triton", ""):
        cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
        cfg.kernels = bad
        try:
            Glm52SparseMoeBlock(cfg)
            raise AssertionError(f"kernels={bad!r} must be refused")
        except ValueError as exc:
            assert repr(bad) in str(exc) and "reference" in str(exc)
    for ok in KERNELS:
        cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
        cfg.kernels = ok
        Glm52SparseMoeBlock(cfg)


def test_cuda_graphs_return_with_fused_dispatch():
    """Graph configs are gated on the RESOLVED dispatch: reference -> none
    (uncapturable host loops), fused -> registered."""
    import torch as _torch

    from mstar.model.glm52.submodules import Glm52LLMSubmodule

    cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    sub = object.__new__(Glm52LLMSubmodule)
    sub.config = cfg

    lm = _torch.nn.Module()
    lm.blk = Glm52SparseMoeBlock(cfg)
    # object.__new__ skipped nn.Module.__init__, so bypass its __setattr__.
    object.__setattr__(sub, "language_model", lm)

    lm.blk._use_fused = False
    assert sub.get_accelerator_graph_configs(_torch.device("cpu")) == []
    lm.blk._use_fused = True
    assert len(sub.get_accelerator_graph_configs(_torch.device("cpu"))) == 2


def test_autocast_then_restore_keeps_fp8_layout():
    cfg8 = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    block8 = Glm52SparseMoeBlock(cfg8)
    bytes_before = block8.experts.gate_up_proj_fp8.data.clone()

    block8.to(torch.bfloat16)  # the submodule-load autocast
    assert block8.experts.gate_up_proj_fp8.dtype == torch.uint8  # ints immune
    assert block8.experts.gate_up_proj_scale_inv.dtype == torch.bfloat16
    assert block8.gate.e_score_correction_bias.dtype == torch.bfloat16

    restore_fp32_params(block8)
    assert block8.experts.gate_up_proj_scale_inv.dtype == torch.float32
    assert block8.experts.down_proj_scale_inv.dtype == torch.float32
    assert block8.gate.e_score_correction_bias.dtype == torch.float32
    assert torch.equal(block8.experts.gate_up_proj_fp8.data, bytes_before)


def _fp8_entry(state, refs, base, shape):
    w = torch.randn(*shape) * 0.1
    w8, s, deq = fake_quantize_fp8_block(w, BLOCK)
    state.append((f"{base}.weight", w8))
    state.append((f"{base}.weight_scale_inv", s))
    refs[base] = (w8, s, deq)


def _fabricate_checkpoint(cfg, include_mtp=False):
    """HF-style stream for the reduced config + poison keys that must skip."""
    state: list[tuple[str, torch.Tensor]] = []
    refs: dict[str, tuple] = {}
    hid, q_lora, kv_lora = cfg.hidden_size, cfg.q_lora_rank, cfg.kv_lora_rank
    heads = cfg.num_attention_heads

    state.append(("model.embed_tokens.weight",
                  torch.randn(cfg.vocab_size, hid).bfloat16()))
    state.append(("lm_head.weight", torch.randn(cfg.vocab_size, hid).bfloat16()))
    state.append(("model.norm.weight", torch.randn(hid).bfloat16()))

    for n in range(cfg.num_hidden_layers + (1 if include_mtp else 0)):
        p = f"model.layers.{n}"
        state.append((f"{p}.input_layernorm.weight", torch.randn(hid).bfloat16()))
        state.append((f"{p}.post_attention_layernorm.weight",
                      torch.randn(hid).bfloat16()))
        _fp8_entry(state, refs, f"{p}.self_attn.q_a_proj", (q_lora, hid))
        state.append((f"{p}.self_attn.q_a_layernorm.weight",
                      torch.randn(q_lora).bfloat16()))
        _fp8_entry(state, refs, f"{p}.self_attn.q_b_proj",
                   (heads * cfg.qk_head_dim, q_lora))
        _fp8_entry(state, refs, f"{p}.self_attn.kv_a_proj_with_mqa",
                   (kv_lora + cfg.qk_rope_head_dim, hid))
        state.append((f"{p}.self_attn.kv_a_layernorm.weight",
                      torch.randn(kv_lora).bfloat16()))
        _fp8_entry(state, refs, f"{p}.self_attn.kv_b_proj",
                   (heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), kv_lora))
        _fp8_entry(state, refs, f"{p}.self_attn.o_proj",
                   (hid, heads * cfg.v_head_dim))

        # DSA indexer weights exist only on FULL layers: wq_b/wk are fp8
        # pairs, weights_proj bf16, k_norm a full LayerNorm (weight + bias).
        if is_full_indexer_layer(cfg, n):
            ip = f"{p}.self_attn.indexer"
            _fp8_entry(state, refs, f"{ip}.wq_b",
                       (cfg.index_n_heads * cfg.index_head_dim, q_lora))
            _fp8_entry(state, refs, f"{ip}.wk", (cfg.index_head_dim, hid))
            state.append((f"{ip}.weights_proj.weight",
                          torch.randn(cfg.index_n_heads, hid).bfloat16()))
            state.append((f"{ip}.k_norm.weight",
                          torch.randn(cfg.index_head_dim).bfloat16()))
            state.append((f"{ip}.k_norm.bias",
                          torch.randn(cfg.index_head_dim).bfloat16()))

        if n < cfg.first_k_dense_replace:
            inter = cfg.intermediate_size
            _fp8_entry(state, refs, f"{p}.mlp.gate_proj", (inter, hid))
            _fp8_entry(state, refs, f"{p}.mlp.up_proj", (inter, hid))
            _fp8_entry(state, refs, f"{p}.mlp.down_proj", (hid, inter))
        else:
            moe_inter = cfg.moe_intermediate_size
            state.append((f"{p}.mlp.gate.weight",
                          torch.randn(cfg.n_routed_experts, hid).bfloat16()))
            state.append((f"{p}.mlp.gate.e_score_correction_bias",
                          torch.randn(cfg.n_routed_experts).float()))
            for e in range(cfg.n_routed_experts):
                _fp8_entry(state, refs, f"{p}.mlp.experts.{e}.gate_proj",
                           (moe_inter, hid))
                _fp8_entry(state, refs, f"{p}.mlp.experts.{e}.up_proj",
                           (moe_inter, hid))
                _fp8_entry(state, refs, f"{p}.mlp.experts.{e}.down_proj",
                           (hid, moe_inter))
            _fp8_entry(state, refs, f"{p}.mlp.shared_experts.gate_proj",
                       (moe_inter, hid))
            _fp8_entry(state, refs, f"{p}.mlp.shared_experts.up_proj",
                       (moe_inter, hid))
            _fp8_entry(state, refs, f"{p}.mlp.shared_experts.down_proj",
                       (hid, moe_inter))

    mtp = f"model.layers.{cfg.num_hidden_layers}"
    if include_mtp:
        # The DeepSeek-V3 MTP glue; the decoder inventory for this layer
        # already came out of the loop above.
        state.append((f"{mtp}.enorm.weight", torch.randn(hid).bfloat16()))
        state.append((f"{mtp}.hnorm.weight", torch.randn(hid).bfloat16()))
        _fp8_entry(state, refs, f"{mtp}.eh_proj", (hid, 2 * hid))
        state.append((f"{mtp}.shared_head.norm.weight",
                      torch.randn(hid).bfloat16()))
        return state, refs

    # Poison: MTP layer keys — including the MTP block's own indexer, which
    # must skip by layer index even with load_indexer=True.
    state.append((f"{mtp}.enorm.weight", torch.randn(cfg.hidden_size).bfloat16()))
    state.append((f"{mtp}.mlp.experts.0.gate_proj.weight",
                  torch.randn(cfg.moe_intermediate_size, cfg.hidden_size)
                  .to(torch.float8_e4m3fn)))
    state.append((f"{mtp}.self_attn.indexer.wq_b.weight",
                  torch.randn(cfg.index_n_heads * cfg.index_head_dim,
                              cfg.q_lora_rank).to(torch.float8_e4m3fn)))
    return state, refs


def test_load_end_to_end_reduced_fp8():
    torch.manual_seed(2)
    cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK)
    model = Glm52ForCausalLM(cfg)
    state, refs = _fabricate_checkpoint(cfg)

    loaded = load_glm52_hf_weights(
        model, iter(state), cfg.n_routed_experts,
        quant_config=cfg.quantization_config, fp8_experts=True,
        dense_fp8=cfg.dense_fp8, fp8_shared_expert=cfg.fp8_shared_expert,
        num_hidden_layers=cfg.num_hidden_layers,
    )

    # Completeness both ways: every model param got a tensor, nothing extra.
    assert loaded == set(dict(model.named_parameters()))

    # The non-expert fp8 linears keep the checkpoint's bytes and scales; kv_b_proj, which the
    # absorbed MLA folds, dequantizes exactly (the bf16 -> fp32 copy is lossless).
    attn = model.model.layers[0].self_attn
    w8, s, _ = refs["model.layers.0.self_attn.q_a_proj"]
    assert torch.equal(attn.q_a_proj.weight.data, w8.view(torch.uint8))
    assert torch.equal(attn.q_a_proj.weight_scale_inv.data, s)
    _, _, kv_b = refs["model.layers.0.self_attn.kv_b_proj"]
    assert torch.equal(attn.kv_b_proj.weight.data, kv_b.to(attn.kv_b_proj.weight.dtype))

    # Dense-layer MLP landed in the stacked gate_up linear.
    mlp0 = model.model.layers[0].mlp
    inter = cfg.intermediate_size
    g8, _, _ = refs["model.layers.0.mlp.gate_proj"]
    u8, _, _ = refs["model.layers.0.mlp.up_proj"]
    assert torch.equal(mlp0.gate_up_proj.weight.data[:inter], g8.view(torch.uint8))
    assert torch.equal(mlp0.gate_up_proj.weight.data[inter:], u8.view(torch.uint8))

    # Routed experts are fp8-resident: exact bytes and fp32 scales.
    moe = model.model.layers[1].mlp
    shard = cfg.moe_intermediate_size
    srow = shard // BLOCK[0]
    for e in range(cfg.n_routed_experts):
        g8, gs, _ = refs[f"model.layers.1.mlp.experts.{e}.gate_proj"]
        u8, us, _ = refs[f"model.layers.1.mlp.experts.{e}.up_proj"]
        d8, ds, _ = refs[f"model.layers.1.mlp.experts.{e}.down_proj"]
        got = moe.experts.gate_up_proj_fp8.data[e]
        assert torch.equal(got[:shard], g8.view(torch.uint8))
        assert torch.equal(got[shard:], u8.view(torch.uint8))
        assert torch.equal(moe.experts.gate_up_proj_scale_inv.data[e, :srow], gs)
        assert torch.equal(moe.experts.gate_up_proj_scale_inv.data[e, srow:], us)
        assert torch.equal(moe.experts.down_proj_fp8.data[e], d8.view(torch.uint8))
        assert torch.equal(moe.experts.down_proj_scale_inv.data[e], ds)
    assert moe.experts.gate_up_proj_scale_inv.dtype == torch.float32

    # Shared expert dequantized into the fused ParallelGatedMLP param.
    _, _, sg_deq = refs["model.layers.1.mlp.shared_experts.gate_proj"]
    shared = moe.shared_expert.gate_up_proj.weight.data
    assert torch.equal(shared[:shard], sg_deq.float())

    # Router selection bias stays fp32.
    assert moe.gate.e_score_correction_bias.dtype == torch.float32


def test_per_token_group_quant_is_compiler_disabled():
    """The quant wrapper must stay outside torch.compile: Inductor's recompile
    of its Triton kernel crashes (PassManager::run failed, in-process and
    subprocess alike) and takes every graph capture down with it. The graph
    break keeps compile and graphs coexisting; this pins the wrap so a
    refactor cannot silently drop it.
    """
    from mstar.utils.quant_fp8 import per_token_group_quant_fp8

    assert hasattr(per_token_group_quant_fp8, "_torchdynamo_disable") or hasattr(
        per_token_group_quant_fp8, "_torchdynamo_orig_callable"
    ), "per_token_group_quant_fp8 lost its torch.compiler.disable wrap"


class _RecordingGroup:
    """A 2-rank CommGroup stand-in for one process: collectives are
    identity ops that RECORD what was reduced, so a test can count them
    and check the local arithmetic. Shard sizes follow world_size."""

    def __init__(self, rank=0, world_size=2):
        self.rank = rank
        self.global_rank = rank
        self.world_size = world_size
        self.group_members = list(range(world_size))
        self.device_group = None
        self.reduced: list[torch.Tensor] = []

    def all_reduce(self, t):
        self.reduced.append(t.clone())
        return t

    def all_gather(self, t, dim=-1):
        return torch.cat([t] * self.world_size, dim=dim)

    def reduce_scatter(self, t, dim=-1):
        return t


class _OutOfPlaceGroup(_RecordingGroup):
    """A collective that returns its sum in a new tensor and leaves the input as this rank's
    partial, as FlashInfer's all-reduce does; the sum is world_size equal ranks'."""

    def all_reduce(self, t):
        self.reduced.append(t.clone())
        return t * self.world_size


def _random_weights(block):
    """Finite random weights; fp8 experts and linears as block-quantized ones."""
    from mstar.model.components.fp8_linear import Fp8Linear

    for prm in block.parameters():
        if prm.dtype.is_floating_point:
            prm.data.normal_(0, 0.05)
    for lin in block.modules():
        if isinstance(lin, Fp8Linear):
            q, s, _ = fake_quantize_fp8_block(torch.randn(lin.weight.shape) * 0.1, lin.block_size)
            lin.weight.data.copy_(q.view(torch.uint8))
            lin.weight_scale_inv.data.copy_(s)
    if block.fp8_experts:
        for name in ("gate_up_proj", "down_proj"):
            weight, scale = getattr(block.experts, f"{name}_fp8"), getattr(block.experts, f"{name}_scale_inv")
            for e in range(weight.shape[0]):
                q, s, _ = fake_quantize_fp8_block(torch.randn(weight.shape[1:]) * 0.1, BLOCK)
                weight.data[e] = q.view(torch.uint8)
                scale.data[e] = s


def _twins(cfg, setup=lambda block: None):
    """The same block over an in-place and an out-of-place 2-rank collective."""
    blocks = []
    for group in (_RecordingGroup(), _OutOfPlaceGroup()):
        block = Glm52SparseMoeBlock(cfg, comm_group=group)
        setup(block)
        blocks.append(block)
    _random_weights(blocks[0])
    blocks[1].load_state_dict(blocks[0].state_dict())
    return blocks


@pytest.mark.parametrize("fused_allreduce", [False, True], ids=["two-reduces", "fused-allreduce"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8-reference"])
def test_an_out_of_place_all_reduce_result_is_kept(fp8, fused_allreduce):
    """A collective that returns a new tensor (FlashInfer's) gives what an in-place one does, at
    every reduction the block runs."""
    torch.manual_seed(11)
    cfg = Glm52ModelConfig.reduced_fp8(block=BLOCK) if fp8 else Glm52ModelConfig.reduced()
    cfg.kernels = "auto" if fused_allreduce else "reference"
    in_place, out_of_place = _twins(cfg)
    x = torch.randn(5, cfg.hidden_size) * 0.1
    assert torch.equal(out_of_place(x), 2 * in_place(x))


@pytest.mark.parametrize("path", ["decode", "prefill", "fused"])
def test_the_fused_paths_keep_an_out_of_place_all_reduce_result(monkeypatch, path):
    """The same for the reductions behind the fused kernels, which stand-ins replace here:
    the decode chain's one partial, the prefill kernels' and the runner's routed output."""
    def setup(block):
        block._use_fused = True
        if path == "decode":
            monkeypatch.setattr(block, "_use_decode", lambda flat: True)
            monkeypatch.setattr(block, "_forward_decode", lambda flat: flat * 3.0)
        elif path == "prefill":
            monkeypatch.setattr(block, "_dispatch_prefill", lambda flat, weights, ids: flat * 3.0)

    fake = types.ModuleType("mstar.utils.fused_moe")
    fake.fused_experts_fp8 = lambda flat, *args, **kwargs: flat * 3.0
    monkeypatch.setitem(sys.modules, "mstar.utils.fused_moe", fake)
    torch.manual_seed(12)
    in_place, out_of_place = _twins(Glm52ModelConfig.reduced_fp8(block=BLOCK), setup)
    x = torch.randn(80 if path == "prefill" else 5, in_place.hidden_size) * 0.1
    assert torch.equal(out_of_place(x), 2 * in_place(x))


def test_fused_allreduce_reduces_once_and_keeps_local_math():
    """kernels: auto reduces the routed + shared partials in one all-reduce where the
    reference runs two, over the same local arithmetic."""
    torch.manual_seed(3)
    cfg = Glm52ModelConfig.reduced()
    cfg.kernels = "reference"

    g0 = _RecordingGroup()
    plain = Glm52SparseMoeBlock(cfg, comm_group=g0)
    fused_cfg = Glm52ModelConfig.reduced()
    g1 = _RecordingGroup()
    fused = Glm52SparseMoeBlock(fused_cfg, comm_group=g1)

    # Parameters are torch.empty at construction (the loader fills them);
    # give both blocks the same finite weights.
    for prm in plain.parameters():
        prm.data.normal_(0, 0.05)
    fused.load_state_dict(plain.state_dict())
    x = torch.randn(5, cfg.hidden_size) * 0.1
    out_plain = plain(x)
    out_fused = fused(x)

    assert len(g0.reduced) == 2, len(g0.reduced)
    assert len(g1.reduced) == 1, len(g1.reduced)
    routed_p, shared_p = g0.reduced
    assert torch.allclose(g1.reduced[0], (routed_p + shared_p).view_as(g1.reduced[0]),
                          atol=1e-6, rtol=1e-5)
    # With identity collectives (one rank's view) the outputs agree too.
    assert torch.allclose(out_plain, out_fused, atol=1e-6, rtol=1e-5)
