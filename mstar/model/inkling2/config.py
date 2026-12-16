"""Inkling 2's config, read from the checkpoint's ``config.json``, and the names its state declares.

The text stack stores 24 decoder layers and runs the loop core, layers ``core_start`` to
``core_end - 1``, ``num_passes`` times. Each run of a layer is a **visit**, and a visit is what
keeps state: its own KV and its own short-convolution states. Visits are numbered in the order
they run: the layers before the core, the core's first pass, its later passes, then the layers
after it (48 for Inkling 2 Mini).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mstar.model.keys import KV_CACHE, SAMPLER, VISION_ATTN, VISION_TOKENS

__all__ = [
    "ATTN_FULL", "ATTN_SWA", "KV_CACHE", "SAMPLER", "SCONV", "VISION_ATTN", "VISION_TOKENS", "Inkling2Config",
]

# the reads of the KV of the full-attention visits and of the sliding-window ones
ATTN_FULL = "attn_full"
ATTN_SWA = "attn_swa"
# each visit's short-convolution inputs by position: key, value, after attention, after the MLP
SCONV = "sconv"
SHORT_CONV = "short_conv"  # SCONV's short convolutions, which the model's kernels run in place


# text_config fields that select an architecture variant, and the one the port implements: no bias on the query
# and output projections, an unweighted value norm, normalized attention-residual values, no shared expert, and
# the router's score-correction bias
_FIXED = {"q_bias": False, "o_bias": False, "use_value_norm_no_gamma": True, "attn_res_normalize_values": True,
          "n_shared_experts": 0, "use_gate_bias": True}
# the unembedding's weight, as hf_quant_config.json names it
_UNEMBED = "model.llm.unembed.weight"


def _unembed_fp32(quant: dict) -> bool:
    """Whether ``hf_quant_config.json`` declares the unembedding's forward output fp32: its parameter group's
    ``fwd_output_dtype`` (``output_dtype`` is the stored weight's). Without one the output is bf16, the model's."""
    for group in quant.get("model", {}).get("parameter_groups", []):
        if _UNEMBED not in group.get("tensors", ()):
            continue
        out = group.get("fwd_output_dtype", "bfloat16")
        if out not in ("float32", "bfloat16"):
            raise ValueError(f"hf_quant_config.json gives {_UNEMBED} a forward output of {out!r}; the port computes "
                             "float32 or bfloat16 logits")
        return out == "float32"
    return False


@dataclass(frozen=True)
class Inkling2Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    unpadded_vocab_size: int
    sliding_window: int
    sliding_layers: frozenset[int]
    d_rel: int
    rel_extent: int
    log_scaling_n_floor: int
    log_scaling_alpha: float
    qk_l2_clip: float
    rel_l2_clip: float
    rms_norm_eps: float
    layers_per_block: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    route_scale: float
    mlp_gate_softcap: float
    mlp_up_softcap: float
    final_logit_softcap: float
    conv_kernel_size: int
    core_start: int
    core_end: int
    num_passes: int
    loop_gate_rank: int
    max_position_embeddings: int
    # config.json's eos, and the tokenizer's where the model adds it (`Inkling2Model.__init__`)
    stop_token_ids: tuple[int, ...]
    # the unembedding's forward output is fp32 (bf16 operands), as hf_quant_config.json declares for it
    # (`fwd_output_dtype`); bf16 for a checkpoint that declares none
    unembed_fp32: bool = False

    @classmethod
    def from_hf(cls, local_dir: str | Path) -> "Inkling2Config":
        """The text stack's config from ``config.json``. The fields that size or shape the model are required
        (the sliding-window layers' head counts default to the full ones', as in the reference), and each field
        that selects an architecture variant must, where present, name the one the port implements (`_FIXED`):
        another checkpoint fails here rather than loading into a model that computes something else. The
        unembedding's output precision comes from ``hf_quant_config.json`` where the checkpoint has one."""
        raw = json.loads((Path(local_dir) / "config.json").read_text())
        quant = Path(local_dir) / "hf_quant_config.json"
        unembed_fp32 = _unembed_fp32(json.loads(quant.read_text())) if quant.is_file() else False
        try:
            return cls._from_raw(raw, unembed_fp32=unembed_fp32)
        except KeyError as exc:
            raise ValueError(f"Inkling 2's config.json has no {exc.args[0]!r}, which the port reads") from None

    @classmethod
    def _from_raw(cls, raw: dict, unembed_fp32: bool = False) -> "Inkling2Config":
        t = raw["text_config"]
        for key, want in _FIXED.items():
            if key in t and t[key] != want:
                raise ValueError(f"config.json text_config.{key} is {t[key]!r}; the port implements {want!r} only")
        loop = t["loop_config"]
        if loop.get("is_varloop"):
            raise ValueError("a variable-loop checkpoint (is_varloop) is not supported; serve Inkling-2-Mini")
        if loop["num_passes"] > 1 and loop["core_start"] == 0:
            raise ValueError("loop_config repeats layer 0, which reads the embeddings directly and has no attention "
                             "residual to take the previous pass's messages; the port loops cores after layer 0")
        heads = (t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"])
        swa_heads = (t.get("swa_num_attention_heads", heads[0]), t.get("swa_num_key_value_heads", heads[1]),
                     t.get("swa_head_dim", heads[2]))
        if heads != swa_heads:
            raise ValueError(f"sliding layers' heads {swa_heads} differ from the full layers' {heads}; the port "
                             "keeps both in one KV pool")
        if t["hidden_size"] % heads[1]:
            raise ValueError(f"hidden_size {t['hidden_size']} is not a multiple of the {heads[1]} KV heads, over "
                             "which the port lays out each visit's convolution inputs")
        eos = raw.get("eos_token_id", t.get("eos_token_id"))
        if eos is None:
            raise KeyError("eos_token_id")
        return cls(
            hidden_size=t["hidden_size"],
            num_hidden_layers=t["num_hidden_layers"],
            num_attention_heads=heads[0],
            num_key_value_heads=heads[1],
            head_dim=heads[2],
            vocab_size=t["vocab_size"],
            unpadded_vocab_size=t.get("unpadded_vocab_size", t["vocab_size"]),
            sliding_window=t["sliding_window_size"],
            sliding_layers=frozenset(t["local_layer_ids"]),
            d_rel=t["d_rel"],
            rel_extent=t["rel_extent"],
            log_scaling_n_floor=t["log_scaling_n_floor"],
            log_scaling_alpha=t["log_scaling_alpha"],
            qk_l2_clip=t["qk_l2_clip_threshold"],
            rel_l2_clip=t["rel_l2_clip_threshold"],
            rms_norm_eps=t["rms_norm_eps"],
            layers_per_block=t["n_layers_per_attn_res_block"],
            num_experts=t["n_routed_experts"],
            num_experts_per_tok=t["num_experts_per_tok"],
            moe_intermediate_size=t["intermediate_size"],
            route_scale=t["route_scale"],
            mlp_gate_softcap=t["mlp_gate_softcap"],
            mlp_up_softcap=t["mlp_up_softcap"],
            final_logit_softcap=t["final_logit_softcapping"],
            conv_kernel_size=t["sconv_kernel_size"],
            core_start=loop["core_start"],
            core_end=loop["core_end"],
            num_passes=loop["num_passes"],
            loop_gate_rank=loop["gate_rank"],
            max_position_embeddings=t["model_max_length"],
            stop_token_ids=tuple(eos) if isinstance(eos, list) else (eos,),
            unembed_fp32=unembed_fp32,
        )

    @property
    def num_loop_layers(self) -> int:
        return self.core_end - self.core_start

    def is_sliding(self, layer: int) -> bool:
        return layer in self.sliding_layers

    def is_loop_layer(self, layer: int) -> bool:
        return self.core_start <= layer < self.core_end

    def is_block_boundary(self, layer: int) -> bool:
        return layer % self.layers_per_block == 0

    @property
    def visits(self) -> tuple[int, ...]:
        """The stored layer each visit runs, in visit order."""
        core = tuple(range(self.core_start, self.core_end))
        return (*range(self.core_start), *core * self.num_passes, *range(self.core_end, self.num_hidden_layers))

    def visit(self, layer: int, loop_pass: int = 0) -> int:
        """The visit that runs ``layer`` on ``loop_pass`` (0 outside the core)."""
        if layer < self.core_start:
            return layer
        if layer < self.core_end:
            return layer + loop_pass * self.num_loop_layers
        return layer + (self.num_passes - 1) * self.num_loop_layers

    @property
    def num_visits(self) -> int:
        return len(self.visits)

    @property
    def sconv_width(self) -> int:
        """Each KV head's columns of a visit's convolution inputs: its key and value head, then its share of the
        attention and MLP streams (`SCONV`)."""
        return 2 * self.head_dim + 2 * self.hidden_size // self.num_key_value_heads

    @property
    def full_visits(self) -> frozenset[int]:
        return frozenset(v for v, layer in enumerate(self.visits) if not self.is_sliding(layer))

    @property
    def sliding_visits(self) -> frozenset[int]:
        return frozenset(v for v, layer in enumerate(self.visits) if self.is_sliding(layer))
