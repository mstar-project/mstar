"""Unit tests for Inkling 2's DSpark drafter (`mstar.model.inkling2.components.dspark`)."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_precision
from mstar.engine.state import DraftArgs
from mstar.engine.state.contract import Reached
from mstar.model.components.norm import RMSNorm
from mstar.model.inkling2.components.dspark import (
    DRAFT_KV,
    DRAFT_RNN,
    Inkling2DSpark,
    Inkling2DSparkConfig,
    Inkling2DSparkDrafter,
    _mm_fp32,
)
from mstar.model.inkling2.components.language_model import _softcap
from mstar.model.inkling2.config import KV_CACHE
from mstar.model.inkling2.inkling2_model import dspark_drafter
from mstar.model.inkling2.ops.dspark import (
    _markov_gate_torch,
    add_softcap_,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    silu_and_mul,
)
from mstar.model.inkling2.ops.linear import linear

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels run on a GPU")

# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------

# Inkling 2 Mini's mtp_config, and the fields of its text config the drafter shares
_MINI_MTP = {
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
}
_MINI_TARGET = SimpleNamespace(vocab_size=201024, unpadded_vocab_size=200058, final_logit_softcap=30.0, num_visits=48)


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


def _drafter(cfg: Inkling2DSparkConfig, target: nn.Module, *, dtype: torch.dtype, seed: int,
             device: str = "cpu") -> Inkling2DSparkDrafter:
    """A finalized drafter in ``dtype`` with the weights of `_make_mtp_tensors` at ``seed``."""
    drafter = Inkling2DSparkDrafter(cfg).to(device=device, dtype=dtype).requires_grad_(False).eval()
    drafter.load_weights((name, t.to(device)) for name, t in _make_mtp_tensors(cfg, dtype=dtype, seed=seed).items())
    drafter.finalize(target)
    return drafter


class _StubTarget(nn.Module):
    """Minimal target exposing Inkling2ForCausalLM's ``embed()`` and ``lm_head`` (padded to ``vocab_size`` rows)."""

    def __init__(self, cfg: Inkling2DSparkConfig, *, dtype: torch.dtype = torch.bfloat16, seed: int = 42):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.2).to(dtype)
            )
            self.embed_norm.weight.copy_(
                (1.0 + torch.randn(cfg.hidden_size, generator=gen) * 0.1).to(dtype)
            )
            real = torch.randn(cfg.unpadded_vocab_size, cfg.hidden_size, generator=gen) * 0.2
            # padding rows that would win any argmax they leaked into: 50x the first token's row
            pad = real[:1].expand(cfg.vocab_size - cfg.unpadded_vocab_size, -1) * 50
            self.lm_head.weight.copy_(torch.cat([real, pad]).to(dtype))
        self.to(dtype=dtype)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))


class _StubPositions:
    """The step's position ids, as M*'s `PositionManager` hands them over."""

    def __init__(self):
        self._pos_ids = torch.zeros(1, dtype=torch.long)

    def set_pos_ids(self, pos_ids: torch.Tensor) -> None:
        self._pos_ids = pos_ids.long()

    def pos_ids(self, label: str) -> torch.Tensor:
        del label
        return self._pos_ids


class _StubDraftKV:
    """In-memory stub `ArrayHandle` supporting kept context, scratch block reads, and `at_last_token`."""

    def __init__(self, cfg: Inkling2DSparkConfig):
        self.name = DRAFT_KV
        self.label = "main"
        self.positions = _StubPositions()
        self.cfg = cfg
        # per-layer kept context [row] -> (k [L, H_kv, D], v [L, H_kv, D])
        self.kept: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {
            i: [] for i in range(cfg.num_hidden_layers)
        }
        # latest scratch add per layer: (k, v), and the queries of each layer's latest read
        self.scratch: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.queries: dict[int, torch.Tensor] = {}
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
        self.queries[layer] = q.clone()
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


def test_config_from_hf_reads_mtp_config_and_the_targets_vocabulary():
    cfg = Inkling2DSparkConfig.from_hf(_MINI_MTP, _MINI_TARGET)
    assert (cfg.vocab_size, cfg.unpadded_vocab_size, cfg.final_logit_softcap) == (201024, 200058, 30.0)
    assert cfg.draft_tokens == 7
    assert cfg.full_layers == frozenset({1}) and cfg.draft_sliding_window == 1032
    assert cfg.is_sliding(0) and not cfg.is_sliding(1) and cfg.is_sliding(2)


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
    with pytest.raises(ValueError, match=match):
        Inkling2DSparkConfig.from_hf({**_MINI_MTP, **patch}, _MINI_TARGET)


@pytest.mark.parametrize("draft,config,match", [
    ({"method": "dspark", "num_draft_tokens": 7}, {"mtp_config": _MINI_MTP},
     r"draft takes method and mode, got \['num_draft_tokens'\]: DSpark drafts the checkpoint's block_size - 1"),
    ({"method": "dspark"}, {}, "no 'mtp_config'"),
], ids=["num_draft_tokens", "no mtp_config"])
def test_the_draft_block_drafts_the_checkpoints_block(tmp_path, draft, config, match):
    """A step drafts the checkpoint's ``block_size - 1`` tokens, which no setting changes."""
    (tmp_path / "config.json").write_text(json.dumps({"mtp_config": _MINI_MTP}))
    assert dspark_drafter({"method": "dspark", "mode": "auto"}, tmp_path, _MINI_TARGET).k == 7
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=match):
        dspark_drafter(draft, tmp_path, _MINI_TARGET)


def test_inkling2_dspark_taps_are_visits_the_target_hands_over():
    """A tap is a visit's input stream (0 .. num_visits - 1) or the final-norm output (num_visits): anything else is
    refused when the model loads, not at the first verify step's lookup."""
    with pytest.raises(ValueError, match=r"target_layer_ids must be layer visits, ints >= 0; got \[-1, 6\]"):
        dataclasses.replace(_tiny_config(), target_layer_ids=(-1, 6))
    cfg = _tiny_config()  # taps (1, 3, 5, 6)
    cfg.check_taps(6)
    with pytest.raises(ValueError, match=r"\[6\] past Inkling 2's visits 0 to 5 \(5 is the final-norm output\)"):
        cfg.check_taps(5)


# ---------------------------------------------------------------------------
# 2. Strict mtp.safetensors loading & precision policy tests
# ---------------------------------------------------------------------------


def test_strict_mtp_safetensors_load_precision_and_a_bf16_step(tmp_path):
    """The production path on the CPU: build, strict load, finalize, then a prompt, a propose and a verify in BF16."""
    cfg = _tiny_config()
    tensors = _make_mtp_tensors(cfg, dtype=torch.bfloat16)
    save_file(tensors, str(tmp_path / "mtp.safetensors"))

    from mstar.model.inkling2.inkling2_model import _DRAFTER_FP32_MODULES

    target = _StubTarget(cfg, dtype=torch.bfloat16)
    precision = NodePrecision(torch.bfloat16, fp32_modules=_DRAFTER_FP32_MODULES, autocast=False)
    spec = Inkling2DSpark(cfg, checkpoint_dir=tmp_path)
    drafter = spec.build(device="cpu", precision=precision)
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

    # Precision casts keep the fp32 RNN bias and RoPE frequencies via the node's fp32_modules globs,
    # and the model dtype elsewhere: the tap mix weights too, as vLLM stores them
    holder = nn.Module()
    holder.drafter = drafter
    apply_precision(holder, precision)
    apply_loaded_precision(holder, precision)
    assert drafter.rope_inv_freq.dtype == drafter.markov_head.rnn_bias.dtype == torch.float32
    assert torch.equal(drafter.fuse_alpha, F.softmax(drafter.fuse_weight.float(), -1).to(torch.bfloat16))
    # the RNN projection's weight stays in the model dtype, with no fp32 copy beside it
    assert drafter.markov_head.rnn_proj.weight.dtype == torch.bfloat16
    assert {name for name, _ in drafter.markov_head.named_buffers()} == {"rnn_bias", "fold_weight", "fold_bias"}
    assert drafter.markov_head.fold_weight.dtype == drafter.markov_head.fold_bias.dtype == torch.bfloat16
    assert drafter.fuse_weight.dtype == torch.bfloat16

    kv, rnn = _StubDraftKV(cfg), _StubDraftRNN(dtype=torch.bfloat16)
    drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})
    torch.manual_seed(99)
    kv.begin_step([4], torch.arange(4))
    drafter.prompted(torch.randn(4, len(cfg.target_layer_ids), cfg.hidden_size, dtype=torch.bfloat16),
                     torch.randint(0, cfg.unpadded_vocab_size, (4,)), torch.tensor([5]))
    assert rnn.read(0).fields["f_rnn"].dtype == torch.bfloat16
    block = drafter.k + 1
    kv.begin_step([block], torch.arange(4, 4 + block))
    drafts, draft_logits = drafter.propose(torch.tensor([5]))
    assert drafts.shape == (1, drafter.k) and drafts.dtype == torch.long
    # the draft logits round to BF16 at each op, as the reference drafter's: the base logits, their sum with the Markov
    # bias, the softcap (the target's softcap runs in fp32)
    assert draft_logits.dtype == torch.bfloat16 and draft_logits.shape == (1, drafter.k, cfg.unpadded_vocab_size)
    drafter.verified(torch.randn(block, len(cfg.target_layer_ids), cfg.hidden_size, dtype=torch.bfloat16),
                     torch.cat([torch.tensor([[5]]), drafts], dim=1), torch.tensor([2]))
    assert rnn.read(0).fields["f_rnn"].dtype == torch.bfloat16


@pytest.mark.parametrize("mutate,error,match", [
    (lambda t: t.pop("layers.0.self_attn.k_proj_ctx.weight"), ValueError, "got no weight"),
    (lambda t: t.pop("layers.1.mlp.up_proj.weight"), ValueError, "got no weight"),
    (lambda t: t.pop("mask_embed"), ValueError, "got no weight"),
    (lambda t: t.update({"unexpected.extra.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}), ValueError,
     "no parameter"),
    (lambda t: t.clear(), FileNotFoundError, "mtp.safetensors"),
], ids=["missing-shard", "missing-stacked-shard", "missing-tensor", "unexpected-tensor", "no-file"])
def test_strict_load_refuses(tmp_path, mutate, error, match):
    cfg = _tiny_config()
    tensors = _make_mtp_tensors(cfg, dtype=torch.bfloat16)
    mutate(tensors)
    if tensors:
        save_file(tensors, str(tmp_path / "mtp.safetensors"))
    spec = Inkling2DSpark(cfg, checkpoint_dir=tmp_path)
    with pytest.raises(error, match=match):
        spec.load(spec.build(device="cpu"), device="cpu")


# ---------------------------------------------------------------------------
# 3. fp64 fold() numerical equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fold_matches_unfolded_lm_head_hidden_out(dtype):
    cfg = _tiny_config()
    target = _StubTarget(cfg, dtype=dtype, seed=11)
    drafter = _drafter(cfg, target, dtype=dtype, seed=7)

    # Check chunked fp64 fold matches single-shot fp64 matmul bit-for-bit, over the padded unembedding's every row
    lm_w64 = target.lm_head.weight.to(torch.float64)
    out_w64 = drafter.markov_head.hidden_out.weight.to(torch.float64)
    out_b64 = drafter.markov_head.hidden_out.bias.to(torch.float64)
    assert drafter.markov_head.fold_weight.shape[0] == cfg.vocab_size
    assert torch.equal(drafter.markov_head.fold_weight, (lm_w64 @ out_w64).to(dtype))
    assert torch.equal(drafter.markov_head.fold_bias, (lm_w64 @ out_b64).to(dtype))

    torch.manual_seed(3)
    latent = torch.randn(5, cfg.markov_rank, dtype=dtype)
    folded = torch.addmm(drafter.markov_head.fold_bias, latent, drafter.markov_head.fold_weight.T)
    folded = folded[:, : cfg.unpadded_vocab_size]
    unfolded = F.linear(
        F.linear(
            latent.float(), drafter.markov_head.hidden_out.weight.float(), drafter.markov_head.hidden_out.bias.float(),
        ),
        target.lm_head.weight[: cfg.unpadded_vocab_size].float(),
    )
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(folded.float(), unfolded, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# 4. The kernels against the BF16 torch ops they stand for, and the drafter against vLLM's order of them (CUDA)
# ---------------------------------------------------------------------------


@requires_cuda
def test_mix_rmsnorm_triton_cuda_matches_torch():
    torch.manual_seed(1)
    taps = torch.randn(13, 4, 2304, device="cuda", dtype=torch.bfloat16)
    alpha = F.softmax(torch.randn(4, device="cuda", dtype=torch.float32), dim=-1).to(torch.bfloat16)
    weight = (1.0 + 0.1 * torch.randn(2304, device="cuda")).to(torch.bfloat16)
    got = mix_rmsnorm(taps, alpha, weight, 1e-6)
    mixed = sum(taps[:, j].float() * alpha[j].float() for j in range(4))
    ref = (mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * weight.float()).to(torch.bfloat16)
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=1e-2)
    empty = mix_rmsnorm(taps[:0], alpha, weight, 1e-6)
    assert empty.shape == (0, 2304) and empty.dtype == torch.bfloat16


@requires_cuda
def test_markov_gate_triton_cuda_rounds_as_the_torch_ops_do():
    """vLLM's gate kernel against the reference's BF16 torch ops, bit for bit: three recurrent steps, each from the
    last one's state, a near-zero pre-activation tanh keeps (2**-27, which ``2 * sigmoid(2x) - 1`` cancels to 0), and
    no rows."""
    torch.manual_seed(3)
    state = ref_state = torch.randn(11, 256, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        raw = torch.randn(11, 3 * 256, device="cuda", dtype=torch.float32) * 2.0
        (state, latent), (ref_state, ref_latent) = markov_gate(raw, state), _markov_gate_torch(raw, ref_state)
        assert torch.equal(state, ref_state) and torch.equal(latent, ref_latent)
    tiny = torch.zeros(2, 3 * 8, device="cuda")
    tiny[:, 8:] = 2.0 ** -27
    new_state, latent = markov_gate(tiny, torch.zeros(2, 8, device="cuda", dtype=torch.bfloat16))
    assert (latent > 0).all() and (new_state > 0).all()
    assert [t.shape for t in markov_gate(raw[:0], state[:0])] == [(0, 256), (0, 256)]


@requires_cuda
@pytest.mark.parametrize("addend_rows", [None, 9], ids=["bias", "per_row"])
def test_rnn_projection_reads_bf16_operands_into_fp32_output(addend_rows):
    """The Markov head's RNN projections multiply the BF16 weight's column blocks as stored and keep the fp32 sum:
    the exact products of widened operands, up to the reduction order. The context projection adds the bias, each
    step's projection the context's rows."""
    torch.manual_seed(4)
    weight = torch.randn(3 * 256, 2 * 256 + 2 * 2304, device="cuda").to(torch.bfloat16)
    x = torch.randn(9, 2 * 2304, device="cuda").to(torch.bfloat16)
    bias = torch.randn(3 * 256, device="cuda") if addend_rows is None else torch.randn(addend_rows, 3 * 256,
                                                                                       device="cuda")
    got = _mm_fp32(bias, x, weight[:, 2 * 256 :])
    assert got.dtype == torch.float32
    want = bias.double() + x.double() @ weight[:, 2 * 256 :].double().T
    torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-5)
    # the node's forward compiles whole, the projection in it
    compiled = torch.compile(lambda b, a, w: _mm_fp32(b, a, w[:, 2 * 256 :]), fullgraph=True)
    torch.testing.assert_close(compiled(bias, x, weight), got)


@requires_cuda
def test_add_softcap_kernel_rounds_as_the_torch_ops_do():
    """A draft step's logits in one kernel, over its strided base-logit column in place: the BF16 sum with the bias,
    softcapped and rounded to BF16, as the torch ops round it, but for tanh's last fp32 ulp, which moves a BF16 logit
    by at most one unit, and seldom. The other columns stay."""
    torch.manual_seed(5)
    base = (torch.randn(13, 7, 200_058, device="cuda") * 12).to(torch.bfloat16)
    bias = (torch.randn(13, 200_058, device="cuda") * 4).to(torch.bfloat16)
    got = base.clone()
    add_softcap_(got[:, 3], bias, 30.0)
    want = (torch.tanh((base[:, 3] + bias).float() / 30.0) * 30.0).to(torch.bfloat16)
    assert torch.equal(got[:, :3], base[:, :3]) and torch.equal(got[:, 4:], base[:, 4:])
    off = got[:, 3] != want
    assert off.float().mean().item() < 1e-3
    # one BF16 unit (8 significant bits) at most where they differ
    _, exp = torch.frexp(torch.maximum(got[:, 3].float().abs(), want.float().abs()))
    ulp = torch.ldexp(torch.ones_like(want, dtype=torch.float32), exp - 8)
    assert ((got[:, 3].float() - want.float()).abs()[off] <= ulp[off]).all()

    def step(a, b):
        # the Markov head's pattern: the step's column of an intermediate, written in place
        out = a * 1
        add_softcap_(out[:, 3], b, 30.0)
        return out

    assert torch.equal(torch.compile(step, fullgraph=True)(base, bias), got)
    with pytest.raises(ValueError, match="two \\[rows, V\\] tensors of one dtype"):
        add_softcap_(base[:, 3], bias.float(), 30.0)


@requires_cuda
def test_qk_norm_rope_triton_cuda_matches_torch():
    """`qk_norm_rope_` on CUDA matches its eager torch path across Q/K heads, leaves V untouched, and handles T=0."""
    torch.manual_seed(6)
    num_tokens, nhq, nhk, nhv, head_dim = 13, 24, 8, 8, 128
    qkv = torch.randn(num_tokens, (nhq + nhk + nhv) * head_dim, device="cuda", dtype=torch.bfloat16)
    q_weight = (1.0 + 0.1 * torch.randn(head_dim, device="cuda")).to(torch.bfloat16)
    k_weight = (1.0 + 0.1 * torch.randn(head_dim, device="cuda")).to(torch.bfloat16)
    positions = torch.tensor([0, 1, 2, 7, 13, 19, 31, 4, 5, 6, 8, 9, 10], device="cuda", dtype=torch.long)
    cos_sin = _vllm_cos_sin_cache(1_000_000.0, head_dim, 64, "cuda")

    got = qkv.clone()
    qk_norm_rope_(got, positions, q_weight, k_weight, cos_sin, nhq, nhk, 1e-6)
    ref = qkv.cpu().clone()
    qk_norm_rope_(ref, positions.cpu(), q_weight.cpu(), k_weight.cpu(), cos_sin.cpu(), nhq, nhk, 1e-6)

    qk_cols = (nhq + nhk) * head_dim
    assert torch.equal(got[:, qk_cols:], qkv[:, qk_cols:])
    torch.testing.assert_close(got[:, :qk_cols].cpu().float(), ref[:, :qk_cols].float(), atol=2e-2, rtol=1e-2)
    qk_norm_rope_(got[:0], positions[:0], q_weight, k_weight, cos_sin, nhq, nhk, 1e-6)


@requires_cuda
def test_rope_triton_cuda_matches_torch():
    """`rope_` on CUDA matches its eager torch path, including on a row-strided slice, and handles T=0."""
    torch.manual_seed(7)
    num_tokens, nhk, head_dim = 13, 8, 128
    buf = torch.randn(num_tokens, 2 * nhk, head_dim, device="cuda", dtype=torch.bfloat16)
    positions = torch.tensor([0, 3, 11, 27, 42, 1, 2, 8, 9, 15, 22, 33, 63], device="cuda", dtype=torch.long)
    cos_sin = _vllm_cos_sin_cache(1_000_000.0, head_dim, 64, "cuda")

    got = buf.clone()
    rope_(got[:, :nhk], positions, cos_sin)
    ref = buf.cpu().clone()
    rope_(ref[:, :nhk], positions.cpu(), cos_sin.cpu())

    assert torch.equal(got[:, nhk:], buf[:, nhk:])
    torch.testing.assert_close(got[:, :nhk].cpu().float(), ref[:, :nhk].float(), atol=2e-2, rtol=1e-2)
    rope_(got[:0, :nhk], positions[:0], cos_sin)


@requires_cuda
@pytest.mark.parametrize("width", [9216, 1500], ids=["dspark-9216", "unaligned-1500"])
def test_silu_and_mul_triton_cuda_matches_torch(width):
    """`silu_and_mul` on CUDA matches its eager torch path for full and non-block-aligned widths, and handles T=0."""
    torch.manual_seed(8)
    x = (torch.randn(13, 2 * width, device="cuda") * 2.0).to(torch.bfloat16)
    got = silu_and_mul(x)
    ref = silu_and_mul(x.cpu())
    assert got.dtype == torch.bfloat16 and got.shape == (13, width)
    torch.testing.assert_close(got.cpu().float(), ref.float(), atol=2e-2, rtol=1e-2)
    empty = silu_and_mul(x[:0])
    assert empty.shape == (0, width) and empty.dtype == torch.bfloat16


def _vllm_cos_sin_cache(theta: float, head_dim: int, max_position: int, device: str) -> torch.Tensor:
    """vLLM's fp32 neox RoPE table, ``[max_position, head_dim]``, as its `RotaryEmbedding` builds it on the device
    (`_compute_inv_freq`, `_compute_cos_sin_cache`)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float, device=device) / head_dim))
    freqs = torch.einsum("i,j -> ij", torch.arange(max_position, dtype=torch.float, device=device), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


@requires_cuda
def test_the_drafter_rotates_and_steps_as_vllms_on_the_same_inputs():
    """BF16 on a GPU, against the steps of vLLM's draft model written out here over the same kernels, which the tests
    above check one by one (vLLM itself doesn't run): a draft layer's context keys, block queries and block keys, each
    head normed and rounded to BF16 before it's rotated in fp32 by the rows of vLLM's whole RoPE table at the tokens'
    positions (the drafter computes those rows alone), one row far into the context; the next layer's queries, after
    the first one's output projection and MLP; the base logits; and the Markov head's recurrent steps, its context
    projection once, then each step's state through the gate, its bias, and the softcap over the step's base logits.
    Every GEMM is vLLM's `linear`, whose low-M kernels run at these rows on SM10x where K is a multiple of 128, as the
    sizes here are."""
    cfg = dataclasses.replace(_tiny_config(), hidden_size=1024, num_attention_heads=8, num_key_value_heads=2,
                              head_dim=128, intermediate_size=2048, vocab_size=128)
    device = "cuda"
    target = _StubTarget(cfg, seed=41).to(device)
    drafter = _drafter(cfg, target, dtype=torch.bfloat16, seed=43, device=device)
    kv, rnn = _StubDraftKV(cfg), _StubDraftRNN(torch.bfloat16)
    drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})
    seen = {}
    drafter.markov_head.register_forward_pre_hook(
        lambda module, args: seen.update(args=[a.clone() if torch.is_tensor(a) else a for a in args]),
    )
    gen = torch.Generator(device=device).manual_seed(0)
    spans, starts, block = [3, 2], [131_000, 7], drafter.k + 1
    pos = torch.cat([torch.arange(s, s + n) for s, n in zip(starts, spans, strict=True)]).to(device)
    block_pos = torch.cat([torch.arange(s + n, s + n + block) for s, n in zip(starts, spans, strict=True)]).to(device)
    taps = torch.randn(5, len(cfg.target_layer_ids), cfg.hidden_size, device=device, generator=gen)
    taps = taps.to(torch.bfloat16)
    anchor = torch.tensor([3, 5], device=device)
    kv.begin_step(spans, pos)
    drafter.prompted(taps, torch.zeros(5, dtype=torch.long, device=device), anchor)
    kv.begin_step([block, block], block_pos)
    drafts, logits = drafter.propose(anchor)

    table = _vllm_cos_sin_cache(cfg.rope_theta, cfg.head_dim, int(block_pos.max()) + 1, device)
    layer, eps = drafter.layers[0], cfg.rms_norm_eps
    attn, heads, kv_heads, head_dim = layer.self_attn, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    # vLLM's store_context_kv: kv_proj_ctx, k_norm_ctx, then rope_
    k, _ = linear(mix_rmsnorm(taps, drafter.fuse_alpha[0], layer.dflare_norm.weight, eps), attn.kv_proj_ctx.weight
                  ).chunk(2, -1)
    k = attn.k_norm_ctx(k.reshape(-1, head_dim)).view(5, kv_heads, head_dim)
    rope_(k, pos, table)
    assert torch.equal(torch.cat([kv.kept[0][row][0] for row in range(2)]), k)

    def queries(layer, x):
        """vLLM's draft attention: qk_norm_rope_ in place over the fused projection of the normed block."""
        qkv = linear(x, layer.self_attn.qkv_proj.weight)
        qk_norm_rope_(qkv, block_pos, layer.self_attn.q_norm.weight, layer.self_attn.k_norm.weight, table, heads,
                      kv_heads, eps)
        q, k, _ = qkv.split((heads * head_dim, kv_heads * head_dim, kv_heads * head_dim), -1)
        return q.view(-1, heads, head_dim), k.view(-1, kv_heads, head_dim)

    x = torch.cat([target.embed(anchor)[:, None], drafter.mask_embed.expand(2, drafter.k, -1)], 1).flatten(0, 1)
    x, residual = layer.input_layernorm.forward_residual(x, None)
    q, k = queries(layer, x)
    assert torch.equal(kv.queries[0], q) and torch.equal(kv.scratch[0][0], k)
    # its output projection and MLP, then the next layer's queries
    out = linear(kv.read(0, q).flatten(1), attn.o_proj.weight)
    x, residual = layer.post_attention_layernorm.forward_residual(out, residual)
    x = linear(silu_and_mul(linear(x, layer.mlp.gate_up_proj.weight)), layer.mlp.down_proj.weight)
    x, _ = drafter.layers[1].input_layernorm.forward_residual(x, residual)
    assert torch.equal(kv.queries[1], queries(drafter.layers[1], x)[0])

    # vLLM's Markov head: `context`, then each `step` and `add_softcap`, from the head's inputs and its base logits
    head, (_, hidden, f_rnn, base, softcap, _) = drafter.markov_head, seen["args"]
    want = linear(hidden.flatten(0, 1), target.lm_head.weight)[:, : cfg.unpadded_vocab_size]
    assert torch.equal(base, want.view_as(base))
    rank, weight = cfg.markov_rank, drafter.markov_head.rnn_proj.weight
    context = torch.addmm(head.rnn_bias, torch.cat([hidden.transpose(0, 1), f_rnn.expand(drafter.k, -1, -1)], -1)
                          .flatten(0, 1), weight[:, 2 * rank :].T, out_dtype=torch.float32).view(drafter.k, 2, -1)
    state, prev = hidden.new_zeros(2, rank), anchor
    for i in range(drafter.k):
        raw = torch.addmm(context[i], torch.cat([state, head.markov_w1(prev)], -1), weight[:, : 2 * rank].T,
                          out_dtype=torch.float32)
        state, latent = markov_gate(raw, state)
        step_logits = base[:, i].clone()
        add_softcap_(step_logits, torch.addmm(head.fold_bias, latent, head.fold_weight.T)[:, : head.vocab], softcap)
        assert torch.equal(logits[:, i], step_logits)
        prev = step_logits.argmax(-1)
        assert torch.equal(drafts[:, i], prev)


# ---------------------------------------------------------------------------
# 5. End-to-end prompted / propose / verified round-trip
# ---------------------------------------------------------------------------


def _naive_markov_reference(
    drafter: Inkling2DSparkDrafter,
    target: _StubTarget,
    anchor: torch.Tensor,
    hidden: torch.Tensor,
    f_rnn: torch.Tensor,
    pick=lambda logits, i: logits.argmax(dim=-1),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unfolded reference for the recurrent Markov head (no column split, no fold, explicit softcap): the drafts,
    each ``pick(logits, i)`` of its step's softcapped logits and fed to the next step, and those logits."""
    n, k, _ = hidden.shape
    r = drafter.config.markov_rank
    mh = drafter.markov_head
    dtype = hidden.dtype
    vocab = drafter.config.unpadded_vocab_size
    base_logits = F.linear(hidden, target.lm_head.weight[:vocab])  # (n, k, V)
    state = hidden.new_zeros((n, r))
    prev = anchor.reshape(-1).long()
    drafts, step_logits = [], []
    for i in range(k):
        full_in = torch.cat([state, mh.markov_w1(prev), hidden[:, i], f_rnn], dim=-1)
        raw = F.linear(full_in.float(), mh.rnn_proj.weight.float(), mh.rnn_proj.bias.float())
        state, latent = _markov_gate_torch(raw, state)
        h_out = F.linear(latent.float(), mh.hidden_out.weight.float(), mh.hidden_out.bias.float())
        bias = F.linear(h_out, target.lm_head.weight[:vocab].float()).to(dtype)
        logits = (base_logits[:, i] + bias).to(dtype).float()
        if drafter.config.final_logit_softcap is not None:
            logits = _softcap(logits, drafter.config.final_logit_softcap)
        logits = logits.to(dtype)
        prev = pick(logits, i)
        drafts.append(prev)
        step_logits.append(logits)
    return torch.stack(drafts, dim=1), torch.stack(step_logits, dim=1)


def test_prompted_propose_verified_round_trip():
    """Full lifecycle: prompted (2 variable-length prompts) -> propose -> verified (asymmetric accept) -> propose."""
    cfg = _tiny_config()  # block_size=4, k=3, 3 layers, 4 taps
    k = 3
    dtype = torch.float32
    target = _StubTarget(cfg, dtype=dtype, seed=23).requires_grad_(False).eval()
    drafter = _drafter(cfg, target, dtype=dtype, seed=19)
    taps_count = len(cfg.target_layer_ids)

    kv = _StubDraftKV(cfg)
    rnn = _StubDraftRNN(dtype=dtype)
    drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})

    # --- Step 1: prompted over 2 variable-length rows (lengths 5 and 3) ---
    torch.manual_seed(100)
    prompt_spans = [5, 3]
    total_prompt = sum(prompt_spans)
    prompt_pos = torch.cat([torch.arange(5), torch.arange(3)])
    prompt_taps = torch.randn(total_prompt, taps_count, cfg.hidden_size, dtype=dtype)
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
    def mixed(rows: torch.Tensor) -> torch.Tensor:
        return mix_rmsnorm(rows, drafter.fuse_alpha[cfg.num_hidden_layers], drafter.markov_head.dflare_norm.weight,
                           cfg.rms_norm_eps)

    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], mixed(prompt_taps[[4, 7]]))

    # --- Step 2: propose verify block [anchor, mask x k] (block_size = 4 per row) ---
    block = k + 1
    verify_pos = torch.cat([torch.arange(5, 5 + block), torch.arange(3, 3 + block)])
    kv.begin_step([block, block], verify_pos)
    kv.add_log.clear()
    drafts, draft_logits = drafter.propose(sampled)

    assert drafts.shape == (2, k)
    assert drafts.dtype == torch.long
    assert (drafts >= 0).all() and (drafts < cfg.unpadded_vocab_size).all()
    assert draft_logits.shape == (2, k, cfg.unpadded_vocab_size)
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
        rope = drafter._rope(2 * block)
        for layer in drafter.layers:
            x, residual = layer(x, residual, kv, rope)
        hidden, _ = drafter.norm.forward_residual(x, residual)
        hidden = hidden.view(2, block, cfg.hidden_size)[:, 1:]
        f_rnn = rnn.read(0).fields["f_rnn"]
        ref_drafts, ref_logits = _naive_markov_reference(drafter, target, sampled, hidden, f_rnn)
        assert torch.equal(drafts, ref_drafts)
        torch.testing.assert_close(draft_logits, ref_logits)

        # a sampled draw: each step's token is drawn from its logits and feeds the next step, whose logits follow it
        generator = torch.Generator().manual_seed(7)

        def sample(logits, i):
            return torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=generator).squeeze(1)

        kv.begin_step([block, block], verify_pos)
        sampled_drafts, sampled_logits = drafter.propose(sampled, draw=sample)
        generator.manual_seed(7)
        ref_sampled, ref_sampled_logits = _naive_markov_reference(drafter, target, sampled, hidden, f_rnn, sample)
        assert torch.equal(sampled_drafts, ref_sampled)
        torch.testing.assert_close(sampled_logits, ref_sampled_logits)
        kv.add_log.clear()

    # --- Step 3: verified with asymmetric acceptance (row 0 accepts 0, row 1 accepts k=3) ---
    verify_taps = torch.randn(2 * block, taps_count, cfg.hidden_size, dtype=dtype)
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
    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], mixed(verify_taps[[0, 7]]))

    # --- Step 4: second propose with updated context and f_rnn ---
    next_anchor = torch.tensor([tokens[0, 0], tokens[1, k]], dtype=torch.long)
    next_pos = torch.cat([torch.arange(6, 6 + block), torch.arange(7, 7 + block)])
    kv.begin_step([block, block], next_pos)
    drafts2, _ = drafter.propose(next_anchor)
    assert drafts2.shape == (2, k)
    assert (drafts2 >= 0).all() and (drafts2 < cfg.unpadded_vocab_size).all()


@requires_cuda
def test_markov_head_loop_compiles_whole_with_the_samplers_draws():
    """The drafter's loop traces into one graph with its draws: the step's draft parameters come once, before it
    (`draft_args`), and each draw is the sampler's Gumbel kernel. Compiled, it drafts what it drafts eagerly, at
    temperature 0 (the argmax) and above."""
    cfg = _tiny_config()
    k = 3
    target = _StubTarget(cfg, seed=3).requires_grad_(False).eval()
    drafter = _drafter(cfg, target, dtype=torch.bfloat16, seed=2)
    head = drafter.markov_head.cuda()
    n, h, vocab = 4, cfg.hidden_size, cfg.unpadded_vocab_size
    gen = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(n, k, h, device="cuda", generator=gen).to(torch.bfloat16)
    f_rnn = torch.randn(n, h, device="cuda", generator=gen).to(torch.bfloat16)
    base = (torch.randn(n, k, vocab, device="cuda", generator=gen) * 4).to(torch.bfloat16)
    anchor = torch.randint(0, vocab, (n,), device="cuda", generator=gen)
    args = DraftArgs(torch.tensor([0.0, 1.0, 0.7, 1.0], device="cuda"), torch.arange(n, device="cuda") + 11,
                     torch.full((n,), 5, device="cuda"))

    def run(base_logits):
        return head(anchor, hidden, f_rnn, base_logits, cfg.final_logit_softcap, args.draw)

    drafts, logits = run(base.clone())
    compiled_drafts, compiled_logits = torch.compile(run, fullgraph=True)(base.clone())
    assert torch.equal(compiled_drafts, drafts) and torch.equal(compiled_logits, logits)
    assert torch.equal(drafts[0], logits[0].argmax(-1)), "a row at temperature 0 drafts the argmax"


def test_the_nodes_verify_hands_the_drafts_logits_to_the_sampler():
    """`LLMSubmodule._verify`: the drafter draws with the step's `draft_args`, and the sampler's verify checks the
    drafts against the logits they were drawn from (without them it would test point masses, biased for sampled
    drafts, and the handle refuses that)."""
    from mstar.engine.resources.step import StepContext
    from mstar.engine.state import ArrayStep, Sampler, SampleStep, Segment, SubmoduleStep
    from mstar.engine.state.calls import SamplerHandle
    from mstar.model.inkling2.submodules import LLMSubmodule

    k, vocab, n = 3, 16, 2
    seen = {}

    class Resource:
        def draft_args(self, rows):
            return SimpleNamespace(draw=lambda logits, position: logits.argmax(-1))

        def verify(self, rows, logits, drafts, draft_logits):
            seen["draft_logits"] = draft_logits
            return torch.cat([drafts, drafts[:, :1]], 1), torch.zeros(n, dtype=torch.long)

    class Drafter:
        taps = (1,)

        def propose(self, anchor, draw):
            logits = torch.randn(n, k, vocab)
            seen["logits"] = logits
            return torch.stack([draw(logits[:, i], i) for i in range(k)], 1), logits

        def verified(self, taps, tokens, accepted):
            seen["verified"] = accepted

    class Model(SimpleNamespace):
        def __call__(self, x, **kwargs):
            return x, x

    array = SimpleNamespace(_check_open=lambda call: None, verify=SimpleNamespace(settle=lambda kept: None))
    model = Model(embed=lambda ids: torch.randn(ids.shape[0], 4), logits=lambda h: torch.randn(h.shape[0], vocab),
                  sconv=array)
    node = object.__new__(LLMSubmodule)
    sampler = SamplerHandle(Sampler("sampler", nodes={"LLM"}, vocab_size=vocab, penalty=False, verify=k), Resource())
    node.__dict__.update(_drafts=k, model=model, drafter=Drafter(), sampler=sampler, kv=array,
                         state_handles={DRAFT_KV: array})
    step = SubmoduleStep(segments=[Segment(r, "main", k + 1) for r in (1, 2)],
                         state={"sampler": SampleStep(), "kv": ArrayStep(verify=True)})
    step.set_ctx(StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=False))
    sampler.begin_step(step)
    node._verify(None, torch.tensor([3, 4]))
    assert seen["draft_logits"] is seen["logits"]


def test_verify_keeps_the_same_prefix_as_prompting_each_row_through_its_last_accepted_tap():
    """Keep zero through seven drafts in different rows. The next proposal must see the same context and
    recurrent input as if the rejected suffixes had never been run."""
    from mstar.engine.resources.step import StepContext
    from mstar.engine.state import ArrayStep, Sampler, SampleStep, Segment, SubmoduleStep
    from mstar.engine.state.calls import SamplerHandle
    from mstar.model.inkling2.submodules import LLMSubmodule

    cfg = dataclasses.replace(_tiny_config(), block_size=8)
    accepted = torch.tensor([5, 0, 1, 7, 3, 6, 2, 4])
    rows, span = len(accepted), cfg.block_size
    lengths = [13, 2, 15, 9, 16, 1, 6, 14]
    kept = (accepted + 1).tolist()
    ends = [a + b for a, b in zip(lengths, kept, strict=True)]
    g = torch.Generator().manual_seed(1212)
    target = _StubTarget(cfg, dtype=torch.float32, seed=17).requires_grad_(False).eval()
    taps = torch.randn(rows, span, len(cfg.target_layer_ids), cfg.hidden_size, generator=g)
    prefix = [torch.randn(n, *taps.shape[2:], generator=g) for n in lengths]

    def positions(starts, counts):
        return torch.cat([torch.arange(s, s + n) for s, n in zip(starts, counts, strict=True)])

    def prompted(chunks):
        drafter = _drafter(cfg, target, dtype=torch.float32, seed=23)
        kv, rnn = _StubDraftKV(cfg), _StubDraftRNN(dtype=torch.float32)
        drafter.bind_state({DRAFT_KV: kv, DRAFT_RNN: rnn})
        counts = [len(x) for x in chunks]
        kv.begin_step(counts, positions([0] * rows, counts))
        drafter.prompted(torch.cat(chunks), torch.zeros(sum(counts), dtype=torch.long), torch.arange(rows))
        return drafter, kv, rnn

    class FixedAcceptance:
        def draft_args(self, request_rows):
            return SimpleNamespace(draw=lambda logits, position: logits.argmax(-1))

        def verify(self, request_rows, logits, drafts, draft_logits):
            return torch.cat([drafts, drafts[:, :1]], 1), accepted.clone()

    class Target:
        embed = target.embed
        logits = target.lm_head

        def __call__(self, x, **kwargs):
            return x, taps.flatten(0, 1)

    def observed(calls):
        return SimpleNamespace(_check_open=lambda call: None, verify=SimpleNamespace(settle=calls.append))

    draft, kv, rnn = prompted(prefix)
    kv.begin_step([span] * rows, positions(lengths, [span] * rows))
    target_calls, draft_calls, conv_calls = [], [], []
    kv.verify = SimpleNamespace(settle=draft_calls.append)
    model = Target()
    model.sconv = observed(conv_calls)
    sampler = SamplerHandle(
        Sampler("sampler", nodes={"LLM"}, vocab_size=cfg.unpadded_vocab_size, penalty=False, verify=span - 1),
                            FixedAcceptance())
    node = object.__new__(LLMSubmodule)
    node.__dict__.update(_drafts=span - 1, model=model, drafter=draft, sampler=sampler, kv=observed(target_calls),
                         state_handles={DRAFT_KV: kv})
    step = SubmoduleStep(segments=[Segment(r, "main", span) for r in range(rows)],
                         state={"sampler": SampleStep(), "kv": ArrayStep(verify=True)})
    step.set_ctx(StepContext(request_ids=tuple(range(rows)), graph_walk="decode", slot=0, capture=False))
    sampler.begin_step(step)
    tokens, counts = node._verify(None, torch.arange(rows))
    assert torch.equal(counts, accepted)
    for calls in (target_calls, draft_calls, conv_calls):
        assert len(calls) == 1 and calls[0].tolist() == kept
    kv.settle(draft_calls[0].tolist())
    cold, cold_kv, cold_rnn = prompted([torch.cat([p, t[:n]]) for p, t, n in zip(prefix, taps, kept, strict=True)])
    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], cold_rnn.read(0).fields["f_rnn"])
    for layer in kv.kept:
        torch.testing.assert_close(kv.kept[layer], cold_kv.kept[layer])
    for store in (kv, cold_kv):
        store.begin_step([span] * rows, positions(ends, [span] * rows))
    anchor = tokens[torch.arange(rows), accepted]
    torch.testing.assert_close(draft.propose(anchor), cold.propose(anchor))


def test_prompted_uses_target_kv_for_at_last_token():
    """On prefill walks `draft_kv` has no reads declared, so `at_last_token` must use `KV_CACHE` when bound."""
    cfg = _tiny_config()
    dtype = torch.float32
    target = _StubTarget(cfg, dtype=dtype, seed=6).requires_grad_(False).eval()
    drafter = _drafter(cfg, target, dtype=dtype, seed=5)

    target_kv = _StubDraftKV(cfg)
    draft_kv = _StubDraftKV(cfg)
    rnn = _StubDraftRNN(dtype=dtype)
    drafter.bind_state({KV_CACHE: target_kv, DRAFT_KV: draft_kv, DRAFT_RNN: rnn})

    spans = [3, 2]
    pos = torch.cat([torch.arange(3), torch.arange(2)])
    target_kv.begin_step(spans, pos)
    draft_kv.begin_step(spans, pos)

    taps = torch.randn(5, len(cfg.target_layer_ids), cfg.hidden_size, dtype=dtype)
    drafter.prompted(taps, torch.zeros(5, dtype=torch.long), torch.zeros(2, dtype=torch.long))

    assert target_kv.last_token_calls == 1
    assert draft_kv.last_token_calls == 0
    want = mix_rmsnorm(taps[[2, 4]], drafter.fuse_alpha[cfg.num_hidden_layers], drafter.markov_head.dflare_norm.weight,
                       cfg.rms_norm_eps)
    torch.testing.assert_close(rnn.read(0).fields["f_rnn"], want)


def test_inkling2_model_kv_layout_declares_draft_kv():
    """When drafting is enabled, kv_layout() must include DRAFT_KV/main matching kv_labels(), both keyed up to the
    prompt's end: a verify step's entries past what it keeps are gone only at the next admit."""
    from mstar.model.base import PrefixKeys
    from mstar.model.inkling2.inkling2_model import Inkling2Model
    from mstar.model.keys import PREFILL_TEXT

    m = object.__new__(Inkling2Model)
    m._k = 7
    labels = m.kv_labels()
    layout = m.kv_layout({}, length=16)
    assert set(layout.keys()) == set(labels.keys()) == {KV_CACHE, DRAFT_KV}
    assert layout[DRAFT_KV]["main"] == layout[KV_CACHE]["main"]
    assert labels[DRAFT_KV]["main"] == labels[KV_CACHE]["main"]
    assert labels[KV_CACHE]["main"].keys == PrefixKeys("text_inputs", (PREFILL_TEXT,), growth=False)
