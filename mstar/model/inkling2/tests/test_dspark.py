"""Unit tests for Inkling 2's DSpark drafter (`mstar.model.inkling2.components.dspark`)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_precision
from mstar.engine.state.contract import Positions, Reached, Rope
from mstar.model.components.norm import RMSNorm
from mstar.model.components.qk_norm_rope import rope_cos_sin
from mstar.model.inkling2.components.dspark import (
    DRAFT_ATTN_FULL,
    DRAFT_ATTN_SWA,
    DRAFT_KV,
    DRAFT_RNN,
    Inkling2DSpark,
    Inkling2DSparkConfig,
    Inkling2DSparkDrafter,
    _markov_gate_torch,
    _mix_rmsnorm_torch,
    markov_gate,
    mix_rmsnorm,
)
from mstar.model.inkling2.components.language_model import _softcap
from mstar.model.inkling2.config import KV_CACHE

# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------


def _inkling2_mini_raw_config() -> dict:
    return {
        "text_config": {
            "hidden_size": 2304,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "final_logit_softcapping": 30.0,
        },
        "mtp_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 3,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 9216,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 1024,
            "block_size": 8,
            "markov_rank": 256,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": [5, 23, 41, 48],
        },
    }


def _tiny_config() -> Inkling2DSparkConfig:
    return Inkling2DSparkConfig(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=48,
        vocab_size=80,
        unpadded_vocab_size=64,
        block_size=4,  # k = 3
        markov_rank=16,
        target_layer_ids=(1, 3, 5, 6),
        sliding_layers=frozenset({0, 2}),
        sliding_window=16,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=256,
        markov_head_type="rnn_hidden",
        final_logit_softcap=30.0,
    )


def _make_mtp_tensors(cfg: Inkling2DSparkConfig, *, dtype: torch.dtype = torch.bfloat16, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape: int, scale: float = 0.2) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    h = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    r = cfg.markov_rank
    n_taps = len(cfg.target_layer_ids)

    tensors: dict[str, torch.Tensor] = {
        "fuse_weight": randn(cfg.num_hidden_layers + 1, n_taps, scale=0.5),
        "mask_embed": randn(h),
        "norm.weight": (1.0 + randn(h, scale=0.1).float()).to(dtype),
        "markov_head.dflare_norm.weight": (1.0 + randn(h, scale=0.1).float()).to(dtype),
        "markov_head.markov_w1.weight": randn(cfg.vocab_size, r),
        "markov_head.rnn_proj.weight": randn(3 * r, 2 * r + 2 * h),
        "markov_head.rnn_proj.bias": randn(3 * r),
        "markov_head.hidden_out.weight": randn(h, r),
        "markov_head.hidden_out.bias": randn(h),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        tensors.update({
            f"{p}dflare_norm.weight": (1.0 + randn(h, scale=0.1).float()).to(dtype),
            f"{p}input_layernorm.weight": (1.0 + randn(h, scale=0.1).float()).to(dtype),
            f"{p}post_attention_layernorm.weight": (1.0 + randn(h, scale=0.1).float()).to(dtype),
            f"{p}self_attn.q_proj.weight": randn(q_dim, h),
            f"{p}self_attn.k_proj.weight": randn(kv_dim, h),
            f"{p}self_attn.v_proj.weight": randn(kv_dim, h),
            f"{p}self_attn.o_proj.weight": randn(h, q_dim),
            f"{p}self_attn.k_proj_ctx.weight": randn(kv_dim, h),
            f"{p}self_attn.v_proj_ctx.weight": randn(kv_dim, h),
            f"{p}self_attn.q_norm.weight": (1.0 + randn(cfg.head_dim, scale=0.1).float()).to(dtype),
            f"{p}self_attn.k_norm.weight": (1.0 + randn(cfg.head_dim, scale=0.1).float()).to(dtype),
            f"{p}self_attn.k_norm_ctx.weight": (1.0 + randn(cfg.head_dim, scale=0.1).float()).to(dtype),
            f"{p}mlp.gate_proj.weight": randn(inter, h),
            f"{p}mlp.up_proj.weight": randn(inter, h),
            f"{p}mlp.down_proj.weight": randn(h, inter),
        })
    return tensors


class _StubTarget(nn.Module):
    """Minimal target exposing Inkling2ForCausalLM's ``embed()`` and ``lm_head``."""

    def __init__(self, cfg: Inkling2DSparkConfig, *, dtype: torch.dtype = torch.bfloat16, seed: int = 42):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.unpadded_vocab_size, bias=False)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.2).to(dtype)
            )
            self.embed_norm.weight.copy_(
                (1.0 + torch.randn(cfg.hidden_size, generator=gen) * 0.1).to(dtype)
            )
            self.lm_head.weight.copy_(
                (torch.randn(cfg.unpadded_vocab_size, cfg.hidden_size, generator=gen) * 0.2).to(dtype)
            )
        self.to(dtype=dtype)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))


class _StubPositions:
    """Plain rotate-half RoPE position provider matching M*'s `PositionManager` interface."""

    def __init__(self, theta: float):
        self.theta = theta
        self._pos_ids = torch.zeros(1, dtype=torch.long)

    def set_pos_ids(self, pos_ids: torch.Tensor) -> None:
        self._pos_ids = pos_ids.long()

    def pos_ids(self, label: str) -> torch.Tensor:
        del label
        return self._pos_ids

    def apply_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        *,
        label: str,
        rope_dtype: torch.dtype,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del label
        pids = self._pos_ids if pos_ids is None else pos_ids
        cos, sin = rope_cos_sin(pids[: q.shape[0]], q.shape[-1], self.theta)
        cos, sin = cos[:, None], sin[:, None]

        def _rot(x: torch.Tensor) -> torch.Tensor:
            half = x.shape[-1] // 2
            xf = x.to(rope_dtype) if rope_dtype == torch.float32 else x.float()
            out = xf * cos + torch.cat((-xf[..., half:], xf[..., :half]), dim=-1) * sin
            return out.to(x.dtype)

        return _rot(q), (None if k is None else _rot(k))


class _StubDraftKV:
    """In-memory stub `ArrayHandle` supporting kept context, scratch block reads, RoPE, and `at_last_token`."""

    def __init__(self, cfg: Inkling2DSparkConfig, *, declare_plain_rope: bool = True):
        self.name = DRAFT_KV
        self.label = "main"
        self.fused_ops: frozenset[str] = frozenset()
        self.rope_dtype: torch.dtype | None = None
        self.positions = _StubPositions(cfg.rope_theta)
        self.array = SimpleNamespace(
            positions=Positions(rope=Rope(theta=cfg.rope_theta)) if declare_plain_rope else Positions(),
            entry=SimpleNamespace(tensors={"k": None, "v": None}),
        )
        self.cfg = cfg
        # per-layer kept context [row] -> (k [L, H_kv, D], v [L, H_kv, D])
        self.kept: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {
            i: [] for i in range(cfg.num_hidden_layers)
        }
        # latest scratch add per layer: (k, v)
        self.scratch: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.add_log: list[tuple[int, bool | None, int]] = []
        self.last_token_indices = torch.zeros(1, dtype=torch.long)
        self.last_token_calls = 0
        self._row_spans: list[int] = []

    def begin_step(self, row_spans: list[int], pos_ids: torch.Tensor) -> None:
        self._row_spans = list(row_spans)
        self.positions.set_pos_ids(pos_ids)
        ends = []
        offset = 0
        for span in row_spans:
            offset += span
            ends.append(offset - 1)
        self.last_token_indices = torch.tensor(ends, dtype=torch.long, device=pos_ids.device)
        self.scratch.clear()

    def _check_open(self, call: str) -> None:
        del call

    def _check_add_read(self, call: str) -> None:
        del call

    def add(self, layer: int, *, keep: bool | None = None, k: torch.Tensor, v: torch.Tensor) -> None:
        self.add_log.append((layer, keep, k.shape[0]))
        if keep is False:
            self.scratch[layer] = (k.clone(), v.clone())
            return
        # Split packed tokens across rows and append to each row's kept context
        if not self.kept[layer]:
            self.kept[layer] = [
                (k.new_empty(0, k.shape[1], k.shape[2]), v.new_empty(0, v.shape[1], v.shape[2]))
                for _ in self._row_spans
            ]
        offset = 0
        for row_idx, span in enumerate(self._row_spans):
            rk = k[offset : offset + span]
            rv = v[offset : offset + span]
            prev_k, prev_v = self.kept[layer][row_idx]
            self.kept[layer][row_idx] = (torch.cat([prev_k, rk], dim=0), torch.cat([prev_v, rv], dim=0))
            offset += span

    def settle(self, kept_counts: list[int]) -> None:
        """Trim each row's last verify block to ``kept_counts[row]`` entries."""
        for layer in range(self.cfg.num_hidden_layers):
            for row_idx, (span, keep_n) in enumerate(zip(self._row_spans, kept_counts, strict=True)):
                drop = span - keep_n
                if drop > 0:
                    prev_k, prev_v = self.kept[layer][row_idx]
                    self.kept[layer][row_idx] = (prev_k[:-drop], prev_v[:-drop])

    def read(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        # Bidirectional DraftBlock(hide_last=0) over each row's kept context + scratch block
        sk, sv = self.scratch[layer]
        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        scale = self.cfg.head_dim ** -0.5
        outs = []
        offset = 0
        for row_idx, span in enumerate(self._row_spans):
            rq = q[offset : offset + span]  # (span, H_q, D)
            rk_s = sk[offset : offset + span]
            rv_s = sv[offset : offset + span]
            if self.kept[layer]:
                ck, cv = self.kept[layer][row_idx]
                if self.cfg.is_sliding(layer) and ck.shape[0] > self.cfg.sliding_window:
                    ck = ck[-self.cfg.sliding_window :]
                    cv = cv[-self.cfg.sliding_window :]
                k_all = torch.cat([ck, rk_s], dim=0)
                v_all = torch.cat([cv, rv_s], dim=0)
            else:
                k_all, v_all = rk_s, rv_s
            # Expand KV heads for GQA and run exact fp32 scaled dot-product attention
            k_exp = k_all.repeat_interleave(rep, dim=1)  # (L, H_q, D)
            v_exp = v_all.repeat_interleave(rep, dim=1)
            scores = torch.einsum("qhd,khd->hqk", rq.float(), k_exp.float()) * scale
            probs = scores.softmax(dim=-1)
            out = torch.einsum("hqk,khd->qhd", probs, v_exp.float()).to(q.dtype)
            outs.append(out)
            offset += span
        return torch.cat(outs, dim=0)

    def _add_read(self, layer: int, q: torch.Tensor, *, keep: bool | None = None, **keywords) -> torch.Tensor:
        self.add(layer, keep=keep, k=keywords["k"], v=keywords["v"])
        return self.read(layer, q)

    def at_last_token(self, x: torch.Tensor, *, label: str | None = None) -> torch.Tensor:
        del label
        self.last_token_calls += 1
        return x.index_select(0, self.last_token_indices)


class _StubDraftRNN:
    """In-memory stub `ValueHandle` for ``DRAFT_RNN``."""

    def __init__(self, dtype: torch.dtype):
        self._dtype = dtype
        self.data: dict[int, dict[str, torch.Tensor]] = {}

    def block(self, field: str, layer: int) -> torch.Tensor:
        del field, layer
        return torch.empty(0, dtype=self._dtype)

    def read(self, layer: int) -> Reached:
        return Reached(fields=self.data[layer], row_offsets=None)

    def write(self, layer: int, **fields: torch.Tensor) -> None:
        self.data[layer] = {k: v.clone() for k, v in fields.items()}


# ---------------------------------------------------------------------------
# 1. Config & spec tests
# ---------------------------------------------------------------------------


def test_config_from_hf_parses_inkling2_mini_schema(tmp_path):
    raw = _inkling2_mini_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw))

    cfg_dir = Inkling2DSparkConfig.from_hf(tmp_path)
    cfg_dict = Inkling2DSparkConfig.from_hf(raw)
    assert cfg_dir == cfg_dict
    assert cfg_dir.hidden_size == 2304
    assert cfg_dir.num_layers == 3
    assert cfg_dir.num_attention_heads == 24
    assert cfg_dir.num_key_value_heads == 8
    assert cfg_dir.head_dim == 128
    assert cfg_dir.intermediate_size == 9216
    assert cfg_dir.vocab_size == 201024
    assert cfg_dir.unpadded_vocab_size == 200058
    assert cfg_dir.block_size == 8
    assert cfg_dir.max_draft_tokens == 7
    assert cfg_dir.markov_rank == 256
    assert cfg_dir.markov_head_type == "rnn_hidden"
    assert cfg_dir.taps == (5, 23, 41, 48)
    assert cfg_dir.sliding_layers == frozenset({0, 2})
    assert cfg_dir.full_layers == frozenset({1})
    assert cfg_dir.sliding_window == 1024
    assert cfg_dir.draft_sliding_window == 1032
    assert cfg_dir.is_sliding(0) and not cfg_dir.is_sliding(1) and cfg_dir.is_sliding(2)
    assert cfg_dir.rope_theta == 1_000_000.0
    assert cfg_dir.final_logit_softcap == 30.0
    assert (DRAFT_KV, DRAFT_ATTN_FULL, DRAFT_ATTN_SWA, DRAFT_RNN) == (
        "draft_kv", "draft_attn_full", "draft_attn_swa", "draft_rnn",
    )


def test_config_from_hf_accepts_bare_mtp_dict_and_nested_text_config():
    raw = _inkling2_mini_raw_config()
    bare = Inkling2DSparkConfig.from_hf(
        raw["mtp_config"], vocab_size=201024, unpadded_vocab_size=200058, final_logit_softcap=30.0,
    )
    nested = Inkling2DSparkConfig.from_hf({"text_config": {**raw["text_config"], "mtp_config": raw["mtp_config"]}})
    assert bare == nested


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"markov_head_type": "vanilla"}, "rnn_hidden"),
        ({"sample_from_anchor": True}, "sample_from_anchor"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"rope_type": "yarn"}}, "rope scaling"),
        ({"local_layer_ids": [0, 5]}, "local_layer_ids"),
        ({"block_size": 1}, "block_size"),
    ],
)
def test_config_refuses_unsupported_variants(patch, match):
    raw = _inkling2_mini_raw_config()
    raw["mtp_config"].update(patch)
    with pytest.raises(ValueError, match=match):
        Inkling2DSparkConfig.from_hf(raw)


def test_config_refuses_missing_mtp_config():
    with pytest.raises(ValueError, match="no 'mtp_config'"):
        Inkling2DSparkConfig.from_hf({"text_config": {"vocab_size": 100}})


def test_inkling2_dspark_spec_validates_k(tmp_path):
    cfg = _tiny_config()  # block_size = 4 -> max k = 3
    spec = Inkling2DSpark(cfg, k=3, checkpoint_dir=tmp_path)
    assert spec.num_layers == 3
    assert spec.taps == (1, 3, 5, 6)
    assert spec.lookahead == 0
    for bad_k in (0, 4):
        with pytest.raises(ValueError, match="num_draft_tokens"):
            Inkling2DSpark(cfg, k=bad_k, checkpoint_dir=tmp_path)


# ---------------------------------------------------------------------------
# 2. Strict mtp.safetensors loading & precision policy tests
# ---------------------------------------------------------------------------


def test_strict_mtp_safetensors_load_and_stacked_projections(tmp_path):
    cfg = _tiny_config()
    tensors = _make_mtp_tensors(cfg, dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "mtp.safetensors"))

    target = _StubTarget(cfg, dtype=torch.bfloat16)
    spec = Inkling2DSpark(cfg, k=3, checkpoint_dir=tmp_path)
    drafter = spec.build(device="cpu", precision=NodePrecision(torch.bfloat16))
    # Derived buffers start as NaN until finalize()
    assert torch.isnan(drafter.fuse_alpha).all()
    assert torch.isnan(drafter.markov_head.fold_weight).all()

    loaded = spec.load(drafter, device="cpu", target=target)
    assert loaded

    # Verify stacked shards landed in exact order and k_proj vs k_proj_ctx did not collide
    for i in range(cfg.num_hidden_layers):
        attn = drafter.layers[i].self_attn
        p = f"layers.{i}.self_attn."
        want_qkv = torch.cat([tensors[f"{p}q_proj.weight"], tensors[f"{p}k_proj.weight"], tensors[f"{p}v_proj.weight"]])
        want_ctx = torch.cat([tensors[f"{p}k_proj_ctx.weight"], tensors[f"{p}v_proj_ctx.weight"]])
        want_mlp = torch.cat([tensors[f"layers.{i}.mlp.gate_proj.weight"], tensors[f"layers.{i}.mlp.up_proj.weight"]])
        torch.testing.assert_close(attn.qkv_proj.weight.data, want_qkv)
        torch.testing.assert_close(attn.kv_proj_ctx.weight.data, want_ctx)
        torch.testing.assert_close(drafter.layers[i].mlp.gate_up_proj.weight.data, want_mlp)

    # Target is NOT registered as a child submodule (state_dict & precision stay clean)
    assert "target" not in dict(drafter.named_modules())
    assert "_target" not in dict(drafter.named_modules())
    assert not any("embed_tokens" in name or "lm_head" in name for name in drafter.state_dict())
    assert drafter.target is target

    # Precision casts preserve fp32 derived buffers and bf16 params/folded weights
    precision = NodePrecision(torch.bfloat16, autocast=False)
    apply_precision(drafter, precision)
    apply_loaded_precision(drafter, precision)
    assert drafter.fuse_alpha.dtype == torch.float32
    assert drafter.markov_head.rnn_bias.dtype == torch.float32
    assert drafter.markov_head.rnn_w_step_t.dtype == torch.float32
    assert drafter.markov_head.rnn_w_ctx_t.dtype == torch.float32
    assert drafter.markov_head.fold_weight.dtype == torch.bfloat16
    assert drafter.markov_head.fold_bias.dtype == torch.bfloat16
    assert drafter.fuse_weight.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "drop_key", ["layers.0.self_attn.k_proj_ctx.weight", "layers.1.mlp.up_proj.weight", "mask_embed"],
)
def test_strict_load_rejects_missing_tensor_or_shard(tmp_path, drop_key):
    cfg = _tiny_config()
    tensors = _make_mtp_tensors(cfg, dtype=torch.bfloat16)
    tensors.pop(drop_key)
    save_file(tensors, str(tmp_path / "mtp.safetensors"))

    spec = Inkling2DSpark(cfg, k=3, checkpoint_dir=tmp_path)
    drafter = spec.build(device="cpu")
    with pytest.raises(ValueError, match="got no weight"):
        spec.load(drafter, device="cpu")


def test_strict_load_rejects_unexpected_tensor(tmp_path):
    cfg = _tiny_config()
    tensors = _make_mtp_tensors(cfg, dtype=torch.bfloat16)
    tensors["unexpected.extra.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "mtp.safetensors"))

    spec = Inkling2DSpark(cfg, k=3, checkpoint_dir=tmp_path)
    drafter = spec.build(device="cpu")
    with pytest.raises(ValueError, match="no parameter"):
        spec.load(drafter, device="cpu")


def test_load_missing_file_raises(tmp_path):
    cfg = _tiny_config()
    spec = Inkling2DSpark(cfg, k=3, checkpoint_dir=tmp_path)
    drafter = spec.build(device="cpu")
    with pytest.raises(FileNotFoundError, match="mtp.safetensors"):
        spec.load(drafter, device="cpu")


# ---------------------------------------------------------------------------
# 3. fp64 fold() numerical equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fold_matches_unfolded_lm_head_hidden_out(dtype):
    cfg = _tiny_config()
    tensors = _make_mtp_tensors(cfg, dtype=dtype, seed=7)
    target = _StubTarget(cfg, dtype=dtype, seed=11)
    drafter = Inkling2DSparkDrafter(cfg, k=3).to(dtype=dtype)
    drafter.load_weights(tensors.items())
    drafter.finalize(target)

    # Check chunked fp64 fold matches single-shot fp64 matmul bit-for-bit
    lm_w64 = target.lm_head.weight.to(torch.float64)
    out_w64 = drafter.markov_head.hidden_out.weight.to(torch.float64)
    out_b64 = drafter.markov_head.hidden_out.bias.to(torch.float64)
    assert torch.equal(drafter.markov_head.fold_weight, (lm_w64 @ out_w64).to(dtype))
    assert torch.equal(drafter.markov_head.fold_bias, (lm_w64 @ out_b64).to(dtype))

    torch.manual_seed(3)
    latent = torch.randn(5, cfg.markov_rank, dtype=dtype)
    folded = torch.addmm(drafter.markov_head.fold_bias, latent, drafter.markov_head.fold_weight.T)
    unfolded = F.linear(
        F.linear(
            latent.float(), drafter.markov_head.hidden_out.weight.float(), drafter.markov_head.hidden_out.bias.float(),
        ),
        target.lm_head.weight.float(),
    )
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(folded.float(), unfolded, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# 4. mix_rmsnorm & markov_gate parity (CPU + optional CUDA Triton)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mix_rmsnorm_matches_reference(dtype):
    torch.manual_seed(0)
    taps = torch.randn(9, 4, 64, dtype=dtype)
    alpha = F.softmax(torch.randn(4, dtype=torch.float32), dim=-1)
    weight = (1.0 + 0.1 * torch.randn(64)).to(dtype)
    eps = 1e-6

    got = mix_rmsnorm(taps, alpha, weight, eps)
    # Independent scalar loop reference
    mixed = sum(taps[:, j].float() * alpha[j] for j in range(4))
    ref = (mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(dtype)
    assert got.dtype == dtype
    torch.testing.assert_close(got, ref, atol=0, rtol=0)

    # Empty tokens
    empty = mix_rmsnorm(taps[:0], alpha, weight, eps)
    assert empty.shape == (0, 64) and empty.dtype == dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
def test_mix_rmsnorm_triton_cuda_matches_torch():
    torch.manual_seed(1)
    taps = torch.randn(13, 4, 2304, device="cuda", dtype=torch.bfloat16)
    alpha = F.softmax(torch.randn(4, device="cuda", dtype=torch.float32), dim=-1)
    weight = (1.0 + 0.1 * torch.randn(2304, device="cuda")).to(torch.bfloat16)
    got = mix_rmsnorm(taps, alpha, weight, 1e-6)
    ref = _mix_rmsnorm_torch(taps, alpha, weight, 1e-6)
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=1e-2)


def test_markov_gate_matches_exact_bf16_reference():
    torch.manual_seed(2)
    raw = torch.randn(7, 3 * 256, dtype=torch.float32) * 2.0
    state = torch.randn(7, 256, dtype=torch.bfloat16)

    new_state, latent = markov_gate(raw, state)

    g, c, o = raw.to(torch.bfloat16).chunk(3, dim=-1)
    g = torch.sigmoid(g.float()).to(torch.bfloat16)
    c = torch.tanh(c.float()).to(torch.bfloat16)
    ref_state = (g * state + (1.0 - g).to(torch.bfloat16) * c).to(torch.bfloat16)
    ref_latent = torch.tanh(o.float()).to(torch.bfloat16)

    assert torch.equal(new_state, ref_state)
    assert torch.equal(latent, ref_latent)

    # Empty rows
    es, el = markov_gate(raw[:0], state[:0])
    assert es.shape == (0, 256) and el.shape == (0, 256)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
def test_markov_gate_triton_cuda_matches_torch():
    torch.manual_seed(3)
    raw = torch.randn(11, 3 * 256, device="cuda", dtype=torch.float32) * 2.0
    state = torch.randn(11, 256, device="cuda", dtype=torch.bfloat16)
    ns, lat = markov_gate(raw, state)
    ref_ns, ref_lat = _markov_gate_torch(raw, state)
    torch.testing.assert_close(ns.float(), ref_ns.float(), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(lat.float(), ref_lat.float(), atol=2e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 5. End-to-end prompted / propose / verified round-trip
# ---------------------------------------------------------------------------


def _naive_markov_reference(
    drafter: Inkling2DSparkDrafter,
    target: _StubTarget,
    anchor: torch.Tensor,
    hidden: torch.Tensor,
    f_rnn: torch.Tensor,
) -> torch.Tensor:
    """Unfolded reference for the recurrent Markov head (no column split, no fold, explicit softcap)."""
    n, k, _ = hidden.shape
    r = drafter.config.markov_rank
    mh = drafter.markov_head
    dtype = hidden.dtype
    base_logits = F.linear(hidden, target.lm_head.weight)  # (n, k, V)
    state = hidden.new_zeros((n, r))
    prev = anchor.reshape(-1).long()
    drafts = []
    for i in range(k):
        full_in = torch.cat([state, mh.markov_w1(prev), hidden[:, i], f_rnn], dim=-1)
        raw = F.linear(full_in.float(), mh.rnn_proj.weight.float(), mh.rnn_proj.bias.float())
        state, latent = _markov_gate_torch(raw, state)
        h_out = F.linear(latent.float(), mh.hidden_out.weight.float(), mh.hidden_out.bias.float())
        bias = F.linear(h_out, target.lm_head.weight.float()).to(dtype)
        logits = (base_logits[:, i] + bias).to(dtype).float()
        if drafter.config.final_logit_softcap is not None:
            logits = _softcap(logits, drafter.config.final_logit_softcap)
        prev = logits.argmax(dim=-1)
        drafts.append(prev)
    return torch.stack(drafts, dim=1)


@pytest.mark.parametrize("declare_plain_rope", [True, False])
def test_prompted_propose_verified_round_trip(declare_plain_rope):
    """Full lifecycle: prompted (2 variable-length prompts) -> propose -> verified (asymmetric accept) -> propose."""
    cfg = _tiny_config()  # block_size=4, k=3, 3 layers, 4 taps
    k = 3
    dtype = torch.float32
    tensors = _make_mtp_tensors(cfg, dtype=dtype, seed=19)
    drafter = Inkling2DSparkDrafter(cfg, k=k).to(dtype=dtype).requires_grad_(False).eval()
    target = _StubTarget(cfg, dtype=dtype, seed=23).requires_grad_(False).eval()
    drafter.load_weights(tensors.items())
    drafter.finalize(target)

    kv = _StubDraftKV(cfg, declare_plain_rope=declare_plain_rope)
    rnn = _StubDraftRNN(dtype=dtype)
    drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})
    assert drafter._fuse_qk_rope is declare_plain_rope

    # --- Step 1: prompted over 2 variable-length rows (lengths 5 and 3) ---
    torch.manual_seed(100)
    prompt_spans = [5, 3]
    total_prompt = sum(prompt_spans)
    prompt_pos = torch.cat([torch.arange(5), torch.arange(3)])
    prompt_taps = torch.randn(total_prompt, len(cfg.taps), cfg.hidden_size, dtype=dtype)
    prompt_ids = torch.randint(0, cfg.unpadded_vocab_size, (total_prompt,))
    sampled = torch.randint(0, cfg.unpadded_vocab_size, (2,))

    kv.begin_step(prompt_spans, prompt_pos)
    drafter.prompted(prompt_taps, prompt_ids, sampled)

    # All 3 layers received kept context adds; row lengths match prompt spans
    assert len(kv.add_log) == cfg.num_hidden_layers
    assert all(keep is None and count == total_prompt for _, keep, count in kv.add_log)
    for layer in range(cfg.num_hidden_layers):
        assert kv.kept[layer][0][0].shape[0] == 5
        assert kv.kept[layer][1][0].shape[0] == 3

    # DRAFT_RNN holds the mixed tap of each row's last token (indices 4 and 7)
    want_f_rnn = _mix_rmsnorm_torch(
        prompt_taps[[4, 7]],
        drafter.fuse_alpha[cfg.num_hidden_layers],
        drafter.markov_head.dflare_norm.weight,
        cfg.rms_norm_eps,
    )
    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], want_f_rnn)

    # --- Step 2: propose verify block [anchor, mask x k] (block_size = 4 per row) ---
    block = k + 1
    verify_pos = torch.cat([torch.arange(5, 5 + block), torch.arange(3, 3 + block)])
    kv.begin_step([block, block], verify_pos)
    kv.add_log.clear()
    drafts = drafter.propose(sampled)

    assert drafts.shape == (2, k)
    assert drafts.dtype == torch.long
    assert (drafts >= 0).all() and (drafts < cfg.unpadded_vocab_size).all()
    # Every layer's propose add was scratch (keep=False) over 2 * (k + 1) tokens
    assert [(layer, keep, n) for layer, keep, n in kv.add_log] == [
        (0, False, 2 * block), (1, False, 2 * block), (2, False, 2 * block),
    ]

    # Compare Markov head output against unfolded naive reference using the same backbone hidden
    with torch.no_grad():
        anchor_emb = target.embed(sampled)
        mask_emb = drafter.mask_embed.view(1, 1, cfg.hidden_size).expand(2, k, cfg.hidden_size)
        x = torch.cat([anchor_emb.unsqueeze(1), mask_emb], dim=1).reshape(2 * block, cfg.hidden_size)
        residual = None
        for layer in drafter.layers:
            x, residual = layer(x, residual, kv, drafter._fuse_qk_rope, drafter._rope_theta)
        hidden, _ = drafter.norm.forward_residual(x, residual)
        hidden = hidden.view(2, block, cfg.hidden_size)[:, 1:]
        ref_drafts = _naive_markov_reference(drafter, target, sampled, hidden, rnn.read(0).fields["f_rnn"])
    assert torch.equal(drafts, ref_drafts)

    # --- Step 3: verified with asymmetric acceptance (row 0 accepts 0, row 1 accepts k=3) ---
    verify_taps = torch.randn(2 * block, len(cfg.taps), cfg.hidden_size, dtype=dtype)
    tokens = torch.cat([sampled[:, None], drafts], dim=1)
    accepted = torch.tensor([0, k], dtype=torch.long)

    kv.add_log.clear()
    drafter.verified(verify_taps, tokens, accepted)
    # Context KV written as kept for all 3 layers over the verify block
    assert all(keep is None and count == 2 * block for _, keep, count in kv.add_log)
    kv.settle([1, k + 1])
    for layer in range(cfg.num_hidden_layers):
        assert kv.kept[layer][0][0].shape[0] == 5 + 1
        assert kv.kept[layer][1][0].shape[0] == 3 + k + 1

    # DRAFT_RNN updated to row 0's index 0*4 + 0 = 0 and row 1's index 1*4 + 3 = 7
    want_verified_f_rnn = _mix_rmsnorm_torch(
        verify_taps[[0, 7]],
        drafter.fuse_alpha[cfg.num_hidden_layers],
        drafter.markov_head.dflare_norm.weight,
        cfg.rms_norm_eps,
    )
    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], want_verified_f_rnn)

    # --- Step 4: second propose with updated context and f_rnn ---
    next_anchor = torch.tensor([tokens[0, 0], tokens[1, k]], dtype=torch.long)
    next_pos = torch.cat([torch.arange(6, 6 + block), torch.arange(7, 7 + block)])
    kv.begin_step([block, block], next_pos)
    drafts2 = drafter.propose(next_anchor)
    assert drafts2.shape == (2, k)
    assert (drafts2 >= 0).all() and (drafts2 < cfg.unpadded_vocab_size).all()


def test_fused_and_unfused_rope_paths_match_exact():
    """Verify `qk_norm_rope_attend`/`qk_norm_rope_add` (plain RoPE) and `rope()`+`add_read`/`add` match identically."""
    cfg = _tiny_config()
    k = 3
    dtype = torch.float32
    tensors = _make_mtp_tensors(cfg, dtype=dtype, seed=31)
    target = _StubTarget(cfg, dtype=dtype, seed=37).requires_grad_(False).eval()

    results = []
    for plain in (True, False):
        drafter = Inkling2DSparkDrafter(cfg, k=k).to(dtype=dtype).requires_grad_(False).eval()
        drafter.load_weights(tensors.items())
        drafter.finalize(target)
        kv = _StubDraftKV(cfg, declare_plain_rope=plain)
        rnn = _StubDraftRNN(dtype=dtype)
        drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})

        torch.manual_seed(55)
        taps = torch.randn(6, len(cfg.taps), cfg.hidden_size, dtype=dtype)
        ids = torch.randint(0, cfg.unpadded_vocab_size, (6,))
        anchor = torch.randint(0, cfg.unpadded_vocab_size, (2,))
        kv.begin_step([4, 2], torch.cat([torch.arange(4), torch.arange(2)]))
        drafter.prompted(taps, ids, anchor)

        kv.begin_step([k + 1, k + 1], torch.cat([torch.arange(4, 4 + k + 1), torch.arange(2, 2 + k + 1)]))
        drafts = drafter.propose(anchor)
        results.append((drafts, rnn.read(0).fields["f_rnn"], [kv.kept[i][0][0] for i in range(3)]))

    assert torch.equal(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])
    for k0, k1 in zip(results[0][2], results[1][2], strict=True):
        torch.testing.assert_close(k0, k1, atol=1e-5, rtol=1e-5)


def test_prompted_uses_target_kv_for_at_last_token_and_accepts_2d_taps():
    """On prefill walks `draft_kv` has no reads declared, so `at_last_token` must use `KV_CACHE` when bound."""
    cfg = _tiny_config()
    dtype = torch.float32
    tensors = _make_mtp_tensors(cfg, dtype=dtype, seed=5)
    target = _StubTarget(cfg, dtype=dtype, seed=6).requires_grad_(False).eval()
    drafter = Inkling2DSparkDrafter(cfg, k=3).to(dtype=dtype).requires_grad_(False).eval()
    drafter.load_weights(tensors.items())
    drafter.finalize(target)

    target_kv = _StubDraftKV(cfg)
    draft_kv = _StubDraftKV(cfg)
    rnn = _StubDraftRNN(dtype=dtype)
    drafter.bind_state({KV_CACHE: target_kv, DRAFT_KV: draft_kv, DRAFT_RNN: rnn})

    spans = [3, 2]
    pos = torch.cat([torch.arange(3), torch.arange(2)])
    target_kv.begin_step(spans, pos)
    draft_kv.begin_step(spans, pos)

    # Pass 2D flattened taps (tokens, num_taps * hidden)
    taps_3d = torch.randn(5, len(cfg.taps), cfg.hidden_size, dtype=dtype)
    taps_2d = taps_3d.reshape(5, -1)
    drafter.prompted(taps_2d, torch.zeros(5, dtype=torch.long), torch.zeros(2, dtype=torch.long))

    assert target_kv.last_token_calls == 1
    assert draft_kv.last_token_calls == 0
    want = _mix_rmsnorm_torch(
        taps_3d[[2, 4]],
        drafter.fuse_alpha[cfg.num_hidden_layers],
        drafter.markov_head.dflare_norm.weight,
        cfg.rms_norm_eps,
    )
    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], want)


def test_bf16_end_to_end_build_load_propose_verified(tmp_path):
    """Full BF16 production path: spec.build -> spec.load -> prompted -> propose -> verified."""
    cfg = _tiny_config()
    k = 3
    block = k + 1
    tensors = _make_mtp_tensors(cfg, dtype=torch.bfloat16, seed=77)
    save_file(tensors, str(tmp_path / "mtp.safetensors"))

    target = _StubTarget(cfg, dtype=torch.bfloat16, seed=88).requires_grad_(False).eval()
    spec = Inkling2DSpark(cfg, k=k, checkpoint_dir=tmp_path)
    drafter = spec.build(device="cpu", precision=NodePrecision(torch.bfloat16))
    spec.load(drafter, device="cpu", target=target)

    kv = _StubDraftKV(cfg, declare_plain_rope=True)
    rnn = _StubDraftRNN(dtype=torch.bfloat16)
    drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})

    torch.manual_seed(99)
    prompt_taps = torch.randn(4, len(cfg.taps), cfg.hidden_size, dtype=torch.bfloat16)
    kv.begin_step([4], torch.arange(4))
    drafter.prompted(prompt_taps, torch.randint(0, cfg.unpadded_vocab_size, (4,)), torch.tensor([5]))
    assert rnn.read(0).fields["f_rnn"].dtype == torch.bfloat16

    kv.begin_step([block], torch.arange(4, 4 + block))
    drafts = drafter.propose(torch.tensor([5]))
    assert drafts.shape == (1, k) and drafts.dtype == torch.long

    verify_taps = torch.randn(block, len(cfg.taps), cfg.hidden_size, dtype=torch.bfloat16)
    tokens = torch.cat([torch.tensor([[5]]), drafts], dim=1)
    drafter.verified(verify_taps, tokens, torch.tensor([2]))
    assert rnn.read(0).fields["f_rnn"].dtype == torch.bfloat16


def test_inkling2_model_kv_layout_declares_draft_kv():
    """When drafting is enabled, kv_layout() must include DRAFT_KV/main matching kv_labels()."""
    from mstar.model.inkling2.inkling2_model import Inkling2Model

    m = object.__new__(Inkling2Model)
    m._k = 7
    labels = m.kv_labels()
    layout = m.kv_layout({}, length=16)
    assert set(layout.keys()) == set(labels.keys()) == {KV_CACHE, DRAFT_KV}
    assert layout[DRAFT_KV]["main"] == layout[KV_CACHE]["main"]
    assert layout[DRAFT_KV]["main"].keyed_spans == 0


def test_markov_gate_preserves_small_nonzero_values():
    """Near-zero pre-activations must not cancel to zero under tanh."""
    r = 8
    raw = torch.zeros(2, 3 * r, dtype=torch.float32)
    raw[:, r:] = 2.0 ** -27
    state = torch.zeros(2, r, dtype=torch.bfloat16)
    new_state, latent = markov_gate(raw, state)
    assert torch.all(latent > 0)
    assert torch.all(new_state > 0)


