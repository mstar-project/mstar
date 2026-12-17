"""Nemotron-H 4B hybrid Mamba-2 / NoPE-GQA / squared-ReLU MLP backbone for TLP in M*.

The 8 static soft-prompt tokens (4 ``table_tokens`` + 4 ``column_tokens`` from
``tabular.safetensors``) are baked directly into ``embed_tokens`` past the
tokenizer vocabulary (IDs ``vocab_size .. vocab_size + 7``), making the entire
table/schema prefix 100% discrete token IDs for SHA-256 KV + Mamba-2 prefix
caching. Only the 8 dynamic per-row verdict tokens (at ``verdict_pad_id``) are
spliced in per query row.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from mstar.engine.state import causal_conv, mamba2
from mstar.model.components.attention import Attention
from mstar.model.components.norm import RMSNorm
from mstar.model.tlp.config import ATTN, KV_CACHE, MAMBA_STATE, NUM_COLUMN_TOKENS, NUM_TABLE_TOKENS, TLPConfig

_TRITON_GATED_RMSNORM = None
_TRITON_GATED_RMSNORM_LOADED = False


def _resolve_triton_gated_rmsnorm():
    """Load fused Triton ``rmsnorm_fn`` once outside Dynamo tracing."""
    global _TRITON_GATED_RMSNORM, _TRITON_GATED_RMSNORM_LOADED
    if _TRITON_GATED_RMSNORM_LOADED:
        return _TRITON_GATED_RMSNORM
    _TRITON_GATED_RMSNORM_LOADED = True
    try:
        from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn

        _TRITON_GATED_RMSNORM = rmsnorm_fn
        return _TRITON_GATED_RMSNORM
    except Exception:
        pass
    try:
        from kernels import get_kernel

        mamba = get_kernel("kernels-community/mamba-ssm", version=2)
        mod = importlib.import_module(f"{mamba.__name__}.ops.triton.layernorm_gated")
        _TRITON_GATED_RMSNORM = mod.rmsnorm_fn
        return _TRITON_GATED_RMSNORM
    except Exception:
        return None


@torch.compiler.disable
def _run_triton_gated_rmsnorm(
    fn, y: Tensor, weight: Tensor, z: Tensor, eps: float, group_size: int,
) -> Tensor:
    return fn(
        y,
        weight,
        None,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=False,
    )


class TLPNemotronHAttention(Attention):
    """GQA self-attention with NoPE (no rotary embedding)."""

    def _apply_rope(self, q: Tensor, k: Tensor, label: str | None) -> tuple[Tensor, Tensor]:
        del label
        return q, k


class TLPNemotronHMLP(nn.Module):
    """Non-gated squared-ReLU MLP: ``down_proj(relu(up_proj(x)) ** 2)``."""

    def __init__(self, config: TLPConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(torch.square(F.relu(self.up_proj(hidden_states))))


class _RMSNormGated(nn.Module):
    """Mamba-2 grouped gated RMSNorm (``norm_before_gate=False``)."""

    def __init__(self, dim: int, eps: float, group_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.group_size = group_size
        self.n_groups = dim // group_size
        self._triton_fn = _resolve_triton_gated_rmsnorm()

    def forward(self, y: Tensor, z: Tensor) -> Tensor:
        if y.device.type == "cuda" and self._triton_fn is not None:
            return _run_triton_gated_rmsnorm(
                self._triton_fn, y, self.weight, z, self.eps, self.group_size,
            )
        dtype = y.dtype
        yf = y.float() * F.silu(z.float())
        shape = yf.shape
        yf = yf.reshape(*shape[:-1], self.n_groups, self.group_size)
        yf = yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + self.eps)
        yf = yf.reshape(shape)
        return (yf * self.weight.float()).to(dtype)


class TLPMamba2Mixer(nn.Module):
    """Mamba-2 mixer whose recurrent conv + SSM state lives in M*'s ``MAMBA_STATE`` pool."""

    def __init__(self, config: TLPConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.nheads = config.mamba_num_heads
        self.head_dim = config.mamba_head_dim
        self.d_inner = config.d_inner
        self.d_state = config.ssm_state_size
        self.n_groups = config.n_groups
        self.conv_kernel = config.conv_kernel
        self.conv_dim = config.conv_dim

        in_proj_out = 2 * self.d_inner + 2 * self.n_groups * self.d_state + self.nheads
        self.in_proj = nn.Linear(config.hidden_size, in_proj_out, bias=config.mamba_proj_bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel,
            groups=self.conv_dim,
            padding=self.conv_kernel - 1,
            bias=config.use_conv_bias,
        )
        self.A_log = nn.Parameter(torch.empty(self.nheads))
        self.D = nn.Parameter(torch.empty(self.nheads))
        self.dt_bias = nn.Parameter(torch.empty(self.nheads))
        self.norm = _RMSNormGated(
            self.d_inner, eps=config.rms_norm_eps, group_size=self.d_inner // self.n_groups,
        )
        self.out_proj = nn.Linear(self.d_inner, config.hidden_size, bias=config.mamba_proj_bias)
        self.state = None

    def bind_state(self, handles: dict) -> None:
        self.state = handles.get(MAMBA_STATE)

    def forward(self, hidden_states: Tensor) -> Tensor:
        n = hidden_states.shape[0]
        projected = self.in_proj(hidden_states)
        z, xBC, dt = torch.split(projected, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        xBC = causal_conv(
            self.state,
            self.layer_idx,
            xBC,
            weight=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias,
        )
        x, B, C = torch.split(
            xBC, [self.d_inner, self.n_groups * self.d_state, self.n_groups * self.d_state], dim=-1,
        )
        y = mamba2(
            self.state,
            self.layer_idx,
            x.view(n, self.nheads, self.head_dim),
            dt,
            B.view(n, self.n_groups, self.d_state),
            C.view(n, self.n_groups, self.d_state),
            self.A_log,
            self.D,
            self.dt_bias,
        )
        y = self.norm(y.reshape(n, self.d_inner).to(hidden_states.dtype), z)
        return self.out_proj(y)


class TLPNemotronHBlock(nn.Module):
    """Pre-norm residual block: ``h + mixer(norm(h))``."""

    def __init__(self, config: TLPConfig, kind: str, layer_idx: int) -> None:
        super().__init__()
        self.kind = kind
        self.layer_idx = layer_idx
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if kind == "mamba":
            self.mixer: nn.Module = TLPMamba2Mixer(config, layer_idx)
        elif kind == "attention":
            self.mixer = TLPNemotronHAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                qkv_bias=config.attention_bias,
                o_bias=config.attention_bias,
                qk_norm=False,
                rms_norm_eps=config.rms_norm_eps,
                attn_key=ATTN,
                kv_key=KV_CACHE,
                pos_key=None,
                layer=layer_idx,
            )
        elif kind == "mlp":
            self.mixer = TLPNemotronHMLP(config)
        else:
            raise ValueError(f"Unknown Nemotron-H layer kind: {kind!r}")

    def forward(self, hidden_states: Tensor) -> Tensor:
        return hidden_states + self.mixer(self.norm(hidden_states))


class TLPNemotronHLM(nn.Module):
    """Nemotron-H 4B LM with baked static TLP soft prompts and direct option-letter readout."""

    def __init__(self, config: TLPConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.total_embed_rows, config.hidden_size)
        self.layers = nn.ModuleList(
            [TLPNemotronHBlock(config, kind, i) for i, kind in enumerate(config.layer_types)]
        )
        self.norm_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    def embed_with_verdicts(self, input_ids: Tensor, verdict_embeds: Tensor | None = None) -> Tensor:
        """Embed ``input_ids`` (``[total_tokens]``), splicing ``verdict_embeds`` (``[n_verdict, H]``)
        into every position equal to ``config.verdict_pad_id`` without host syncs."""
        embeds = self.embed_tokens(input_ids)
        if verdict_embeds is not None and verdict_embeds.shape[0] > 0:
            mask = input_ids == self.config.verdict_pad_id
            idx = (mask.cumsum(dim=0) - 1).clamp(0, verdict_embeds.shape[0] - 1)
            v = verdict_embeds.to(embeds.dtype).index_select(0, idx)
            embeds = torch.where(mask.unsqueeze(-1), v, embeds)
        return embeds

    def forward(self, input_embeds: Tensor) -> Tensor:
        hidden = input_embeds
        for block in self.layers:
            hidden = block(hidden)
        return self.norm_f(hidden)

    def option_logits(self, last_hidden: Tensor, option_ids: Tensor) -> Tensor:
        """Project only the ``<= max_classes`` option-letter rows of ``lm_head`` (fp32)."""
        weight = self.lm_head.weight.index_select(0, option_ids)
        return F.linear(last_hidden.to(weight.dtype), weight).float()

    def load_from_dir(self, model_dir: str | Path, device: str | torch.device) -> None:
        """Load ``lm/model.safetensors`` and bake ``table_tokens`` / ``column_tokens`` from
        ``tabular.safetensors`` into ``embed_tokens[vocab_size:]``."""
        root = Path(model_dir)
        lm_path = root / "lm" / "model.safetensors"
        tab_path = root / "tabular.safetensors"
        dev_str = str(device)
        params = dict(self.named_parameters())

        loaded: set[str] = set()
        with safe_open(str(lm_path), framework="pt", device=dev_str) as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key == "model.embeddings.weight":
                    with torch.no_grad():
                        self.embed_tokens.weight[: self.config.vocab_size].copy_(tensor.to(self.embed_dtype))
                        self.embed_tokens.weight[self.config.verdict_pad_id].zero_()
                    loaded.add("embed_tokens.weight")
                    continue
                target = key.removeprefix("model.")
                if target not in params:
                    raise KeyError(f"Unexpected LM weight in {lm_path}: {key!r} -> {target!r}")
                with torch.no_grad():
                    params[target].copy_(tensor.to(params[target].dtype))
                loaded.add(target)

        with safe_open(str(tab_path), framework="pt", device=dev_str) as f:
            table_tokens = f.get_tensor("table_tokens").to(self.embed_dtype)
            col_tokens = f.get_tensor("column_tokens").to(self.embed_dtype)
        v = self.config.vocab_size
        with torch.no_grad():
            self.embed_tokens.weight[v : v + NUM_TABLE_TOKENS].copy_(table_tokens)
            self.embed_tokens.weight[v + NUM_TABLE_TOKENS : v + NUM_TABLE_TOKENS + NUM_COLUMN_TOKENS].copy_(
                col_tokens
            )

        missing = set(params.keys()) - loaded
        if missing:
            raise RuntimeError(f"Missing Nemotron-H LM weights: {sorted(missing)[:10]}")

        for block in self.layers:
            if isinstance(block.mixer, TLPNemotronHAttention):
                block.mixer.consolidate_qkv_weight()
