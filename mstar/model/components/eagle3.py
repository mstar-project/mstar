"""An EAGLE-3 drafter inside the Qwen3 node that verifies its drafts, on the state contract.

EAGLE-3 (``RedHatAI/Qwen3-8B-speculator.eagle3``, the ``speculators`` format) is one decoder layer whose attention
reads the next token's embedding beside a hidden vector, ``2 * hidden`` wide, and a head over a reduced vocabulary that
``d2t`` maps back to the target's. Its layer is one more layer of the target's KV array, after the target's, read
through the target's causal read, so it shares the target's pages, length, settle, offload and prefix pages. Its row
at position p reads:

    hidden   fc of the target's taps at p (the streams entering three target layers), where the target ran p, else
             the layer's own output at p - 1
    token    the token at p + 1

Its output there, before the final norm, drafts the token at p + 2 and stands in for the taps at p + 1. So an entry
reads one token past its position: its array's ``lookahead`` is 1. A verify step of ``k`` drafts:

    propose   d1 from the seed, the layer's output at the anchor's position - 1 that the last step kept (a `Value`);
              then k - 1 passes over the block's rows at the verify block's positions, each adding them as scratch
              and reading row m - 1 causally, which reads the output and draft of the pass before
    target    the target over [anchor, d1 .. dk], which returns its taps
    verified  the layer over the block from the taps and the verdict's tokens, kept over the same slots; the step's
              settle keeps each row's accepted + 1 entries, and its output at each row's last kept position is the
              next seed

A prompt step runs the layer over its rows, each reading the next prompt token and a prompt's last row the token the
step sampled, and seeds the first verify step from that last row. A prompt step always ends its prompt: Qwen3 doesn't
chunk prompts, and a prefix hit cuts only the start.

The ``speculators`` checkpoint format is read (``speculators_model_type: eagle3``, the layer in
``transformer_layer_config``). Variants no supported checkpoint uses are refused: more than one layer,
``norm_before_fc``, ``fc_norm``, ``norm_output``, parallel drafting, biases and scaled RoPE.
"""
from __future__ import annotations

import logging
from collections.abc import Collection, Iterable
from dataclasses import dataclass

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import add_read, at_last_token, rope
from mstar.model.components.distributed.embedding import VocabParallelEmbedding
from mstar.model.components.distributed.linear import QKVParallelLinear, RowParallelLinear
from mstar.model.components.distributed.mlp import ParallelGatedMLP
from mstar.model.components.draft_checkpoint import tensor_names, weights_dir
from mstar.model.components.norm import RMSNorm

logger = logging.getLogger(__name__)

# the seed Value's one layer
_SEED = 0
# a variant no supported checkpoint uses: refused rather than drafted wrong
_REFUSED_FLAGS = ("norm_before_fc", "fc_norm", "norm_output", "parallel_drafting", "use_parallel_drafting")


@dataclass(frozen=True)
class Eagle3Config:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    # the target's vocabulary (its embedding's rows) and the reduced one its head drafts in
    vocab_size: int
    draft_vocab_size: int
    # the target's residual width, of which fc reads one per tap
    target_hidden_size: int
    norm_before_residual: bool
    # the target layers whose entering streams it reads; None: the checkpoint names none (`default_taps`)
    taps: tuple[int, ...] | None
    # how many drafts it was trained to chain, where the checkpoint says
    trained_depth: int | None

    def __post_init__(self):
        if not 1 <= self.draft_vocab_size <= self.vocab_size:
            raise ValueError(f"an EAGLE-3 draft vocabulary of {self.draft_vocab_size} ids maps into a target "
                             f"vocabulary of {self.vocab_size}")

    @classmethod
    def from_hf(cls, hf: dict) -> Eagle3Config:
        """From a ``speculators`` checkpoint's ``config.json``. ``ValueError`` names every variant refused."""
        if hf.get("speculators_model_type") != "eagle3":
            raise ValueError("not a speculators EAGLE-3 checkpoint (speculators_model_type eagle3); other EAGLE-3 "
                             "checkpoint formats are not supported")
        layer = dict(hf["transformer_layer_config"])
        methods = (hf.get("speculators_config") or {}).get("proposal_methods") or []
        depths = [method["speculative_tokens"] for method in methods if "speculative_tokens" in method]
        taps = hf.get("eagle_aux_hidden_state_layer_ids")
        flags = {**layer, **hf}
        problems = []
        if layer.get("num_hidden_layers", 1) != 1:
            problems.append(f"{layer['num_hidden_layers']} decoder layers (one is supported)")
        problems += [flag for flag in _REFUSED_FLAGS if flags.get(flag)]
        if layer.get("attention_bias") or layer.get("mlp_bias"):
            problems.append("attention or MLP biases")
        if "norm_before_residual" not in hf:
            # Readers default it differently: the speculators library and vLLM's EAGLE-3 layer to false, vLLM's
            # speculators loader to true. The wrong value loads the same weights and drafts little that's accepted:
            # RedHatAI/Qwen3-8B-speculator.eagle3 sets it true and drafts at tau 2.21 here, and read as false at 1.13.
            problems.append("no norm_before_residual, which the drafter was trained with or without")
        if layer.get("hidden_act", "silu") != "silu":
            problems.append(f"hidden_act {layer['hidden_act']!r}")
        for key in ("rope_scaling", "rope_parameters"):
            scaling = layer.get(key) or {}
            if (scaling.get("rope_type") or scaling.get("type") or "default") != "default":
                problems.append(f"RoPE scaling ({key} {scaling})")
        if problems:
            raise ValueError("unsupported EAGLE-3 variant: " + ", ".join(problems))
        hidden = layer["hidden_size"]
        rope = layer.get("rope_parameters") or {}
        return cls(
            hidden_size=hidden, num_attention_heads=layer["num_attention_heads"],
            num_key_value_heads=layer["num_key_value_heads"],
            head_dim=layer.get("head_dim") or hidden // layer["num_attention_heads"],
            intermediate_size=layer["intermediate_size"], rms_norm_eps=layer.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope.get("rope_theta", layer.get("rope_theta", 10_000.0))),
            vocab_size=layer["vocab_size"], draft_vocab_size=hf.get("draft_vocab_size") or layer["vocab_size"],
            target_hidden_size=hf.get("target_hidden_size") or hidden,
            norm_before_residual=bool(hf["norm_before_residual"]),
            taps=None if taps is None else tuple(int(t) for t in taps),
            trained_depth=max(depths) if depths else None,
        )


def default_taps(target_layers: int) -> tuple[int, ...]:
    """The layers EAGLE-3 reads where its checkpoint names none: the streams entering layers 2, L / 2 and L - 3, where
    its reference training takes them."""
    return (2, target_layers // 2, target_layers - 3)


@dataclass(frozen=True)
class Eagle3:
    """An EAGLE-3 drafter as its model parses it from its ``draft`` block, from the checkpoint's config alone: ``k``
    drafts a step, read from ``taps``. ``checkpoint`` is the block's ``model``, a hub id or a directory, None for
    random weights (tests); ``checkpoint_dir`` the local directory its config was read from. ``build`` makes the module
    on a worker."""

    config: Eagle3Config
    k: int
    taps: tuple[int, ...]
    checkpoint: str | None = None
    checkpoint_dir: str | None = None
    cache_dir: str | None = None

    # its one layer joins the target's array, and an entry there reads the token after its position
    num_layers = 1
    lookahead = 1

    def __post_init__(self):
        if self.k < 1:
            raise ValueError(f"num_draft_tokens {self.k}: an EAGLE-3 drafter drafts at least 1 token a step")
        if not self.taps:
            raise ValueError("an EAGLE-3 drafter reads at least one target layer")
        depth = self.config.trained_depth
        if depth is not None and self.k > depth:
            # acceptance past the trained depth falls, and replies stay the target's
            logger.warning("EAGLE-3 drafts %d tokens a step, past the %d its checkpoint was trained to chain: "
                           "acceptance past that depth falls, and replies are unchanged", self.k, depth)

    def build(
        self, *, array: str, first_layer: int, seed: str, device: torch.device,
        precision: NodePrecision = NodePrecision(torch.bfloat16), comm_group=None, target: nn.Module | None = None,
    ) -> Eagle3Drafter:
        """The module, its layer ``first_layer`` of ``array`` and its seed the `Value` ``seed``, sharded like the
        target and allocated in the node's ``precision``, with the checkpoint's weights (none: deterministic random
        weights). ``target`` lends its embedding to a checkpoint that ships none, or the same one."""
        with torch.device("meta"):
            module = Eagle3Drafter(
                self.config, self.k, self.taps, array=array, layer=first_layer, seed=seed, comm_group=comm_group,
            )
        # the node holds it as `drafter`, the path the precision policy's globs name
        materialize(module, precision, device, at="drafter")
        module.reset_buffers()
        if self.checkpoint is None:
            module.reset_parameters()
        else:
            from mstar.model.loader.iterators import iter_safetensors_shards

            directory = weights_dir(self.checkpoint, self.checkpoint_dir, self.cache_dir)
            module.load_weights(
                iter_safetensors_shards(directory, device=device), tensor_names(directory), target=target,
            )
        return module.requires_grad_(False).eval()


class _Attention(nn.Module):
    """The layer's attention over ``2 * hidden`` inputs, through its layer of the target's array: its q, k and v
    rotated at the step's positions, then added and read (``keep`` as `add` takes it). Returns the heads before
    ``o_proj``, which the layer runs on the rows it keeps."""

    def __init__(self, config: Eagle3Config, *, array: str, layer: int, comm_group: CommGroup):
        super().__init__()
        self._array = array
        self.layer = layer
        self.state = None
        self.head_dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(
            comm_group=comm_group, hidden_size=2 * config.hidden_size, head_size=config.head_dim,
            total_num_heads=config.num_attention_heads, total_num_kv_heads=config.num_key_value_heads, bias=False,
        )
        self.num_heads, self.num_kv_heads = self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads
        self.o_proj = RowParallelLinear(
            comm_group=comm_group, input_size=config.num_attention_heads * config.head_dim,
            output_size=config.hidden_size, bias=False, input_is_parallel=True, reduce_results=True,
        )

    def bind_state(self, handles: dict) -> None:
        self.state = handles.get(self._array)

    def forward(self, x: torch.Tensor, keep: bool | None) -> torch.Tensor:
        tokens = x.shape[0]
        q_size, kv_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        q, k, v = self.qkv_proj(x).split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(tokens, self.num_heads, self.head_dim)
        k = k.view(tokens, self.num_kv_heads, self.head_dim)
        v = v.view(tokens, self.num_kv_heads, self.head_dim)
        # rotated here, not behind add_read's break, which would make q and k, views of one projection, the inputs of
        # a frame that rotates them in place (`ParallelAttention.forward`)
        q, k = rope(self.state, q, k)
        return add_read(self.state, self.layer, q, k=k, v=v, keep=keep).reshape(tokens, q_size)


class Eagle3Drafter(nn.Module):
    """``propose`` the drafts of a verify step from the seed, and keep the layer's entries and the next seed of a
    step's rows from the target's taps (`prompted`, `verified`), the drafter protocol of `DeclaredTokenDecoder`.
    Parameter names are the checkpoint's, less its layer's ``layers.0.``."""

    def __init__(
        self, config: Eagle3Config, k: int, taps: tuple[int, ...], *, array: str, layer: int, seed: str,
        comm_group=None,
    ):
        super().__init__()
        comm_group = comm_group or CommGroup.trivial()
        self.config, self.k, self.taps = config, k, taps
        # the seed Value, which every step of the node lists and writes
        self.carries = (seed,)
        self._array, self._seed = array, seed
        self.kv = self.seed = self._seed_dtype = None
        hidden, eps = config.hidden_size, config.rms_norm_eps
        # sharded by vocabulary as the target's is, so the target's is this rank's shard where it lends it
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size, embedding_dim=hidden, comm_group=comm_group,
        )
        self.fc = nn.Linear(len(taps) * config.target_hidden_size, hidden, bias=False)
        self.hidden_norm = RMSNorm(hidden, eps=eps)
        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.self_attn = _Attention(config, array=array, layer=layer, comm_group=comm_group)
        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)
        self.mlp = ParallelGatedMLP(
            comm_group=comm_group, hidden_size=hidden, intermediate_size=config.intermediate_size, activation="silu",
        )
        self.norm = RMSNorm(hidden, eps=eps)
        # replicated on every rank, so each drafts alike from the same output
        self.lm_head = nn.Linear(hidden, config.draft_vocab_size, bias=False)
        # each draft id's target id
        self.register_buffer("_to_target", torch.zeros(config.draft_vocab_size, dtype=torch.long), persistent=False)

    def bind_state(self, handles: dict) -> None:
        self.kv = handles.get(self._array)
        self.seed = handles.get(self._seed)
        # the compute dtype the seed stores, whatever precision the head runs in
        self._seed_dtype = None if self.seed is None else self.seed.block("hidden", _SEED).dtype

    def reset_buffers(self) -> None:
        """The buffers ``to_empty`` leaves unset: the identity map, until a checkpoint's ``d2t`` replaces it."""
        self._to_target.copy_(torch.arange(self.config.draft_vocab_size))

    def reset_parameters(self) -> None:
        """Deterministic random weights, for a drafter with no checkpoint."""
        gen = torch.Generator(device="cpu").manual_seed(0)
        for name, p in self.named_parameters():
            if name.endswith("norm.weight"):
                p.data.fill_(1.0)
            else:
                values = torch.randn(p.shape, generator=gen) / max(p.shape[-1], 1) ** 0.5
                p.data.copy_(values.to(p.dtype))

    def map_tokens(self, d2t: torch.Tensor) -> None:
        """The checkpoint's map: draft id ``d`` is target id ``d + d2t[d]``, each target id named at most once and
        inside the target's vocabulary."""
        ids = torch.arange(d2t.numel()) + d2t.detach().cpu().long()
        if ids.numel() != self.config.draft_vocab_size:
            raise ValueError(f"d2t maps {ids.numel()} draft ids, and the head drafts over "
                             f"{self.config.draft_vocab_size}")
        if int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size:
            raise ValueError(f"d2t maps a draft id outside the target's {self.config.vocab_size} ids")
        if ids.unique().numel() != ids.numel():
            raise ValueError("d2t maps two draft ids to one target id")
        self._to_target.copy_(ids.to(self._to_target.device))

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], names: Collection[str], target: nn.Module | None = None,
    ) -> set[str]:
        """``(name, tensor)`` pairs under the checkpoint's ``names``, every parameter loaded from exactly its own
        tensors (`load_weights_into`, strict). ``d2t`` sets the token map and ``t2d``, its inverse, goes unread. An
        embedding the checkpoint doesn't ship, or ships equal to ``target``'s, is ``target``'s module."""
        from mstar.model.loader import LLAMA_STACKED_PARAMS
        from mstar.model.loader.base import load_weights_into

        names = set(names)
        shipped = "embed_tokens.weight" in names
        if not shipped:
            if target is None:
                raise RuntimeError("the EAGLE-3 checkpoint ships no embedding and no target lends one")
            # out of the module while it loads, so the strict load asks no tensor of it
            del self.embed_tokens
        if "d2t" not in names and self.config.draft_vocab_size != self.config.vocab_size:
            raise RuntimeError(f"the EAGLE-3 checkpoint drafts over {self.config.draft_vocab_size} ids and ships no "
                               "d2t to map them to the target's")
        d2t = []

        def own(stream):
            for name, tensor in stream:
                if name == "d2t":
                    d2t.append(tensor)
                else:
                    yield name, tensor

        loaded = load_weights_into(
            self, own(weights), stacked_params=LLAMA_STACKED_PARAMS, strict=True,
            name_remapper=lambda key: None if key == "t2d" else key.removeprefix("layers.0."),
        )
        if d2t:
            self.map_tokens(d2t[0])
        lent = target.embed_tokens if target is not None else None
        if not shipped:
            self._borrow_embedding(lent)
        elif lent is not None and lent.weight.shape == self.embed_tokens.weight.shape and torch.equal(
            lent.weight, self.embed_tokens.weight,
        ):
            # the target's own table: one copy, not a second that comes out of KV capacity
            self.embed_tokens = lent
        return loaded

    def _borrow_embedding(self, lent: nn.Module) -> None:
        theirs = tuple(lent.weight.shape)
        ours = (lent.weight.shape[0], self.config.hidden_size)
        if theirs != ours:
            raise ValueError(f"the EAGLE-3 checkpoint ships no embedding, and the target's is {theirs}, not {ours}")
        self.embed_tokens = lent

    # ── the layer ──

    def _layer(
        self, hidden: torch.Tensor, following: torch.Tensor, *, keep: bool | None, rows: torch.Tensor,
    ) -> torch.Tensor:
        """The layer over every row of the step, each row's K/V added (``keep`` as `add` takes it): ``hidden`` and
        the embedding of ``following``, each row's next token. Its output before the final norm at ``rows``."""
        normed = self.hidden_norm(hidden)
        residual = normed if self.config.norm_before_residual else hidden
        embeds = self.input_layernorm(self.embed_tokens(following))
        attended = self.self_attn(torch.cat([embeds, normed.to(embeds.dtype)], dim=-1), keep)
        h = residual.index_select(0, rows) + self.self_attn.o_proj(attended.index_select(0, rows))
        return h + self.mlp(self.post_attention_layernorm(h))

    def _context(self, taps: torch.Tensor) -> torch.Tensor:
        """``fc`` of the target's ``taps`` ``[tokens, len(taps) * target_hidden]``: the hidden vector of a row the
        target ran."""
        return self.fc(taps.to(self.fc.weight.dtype))

    def _draft(self, out: torch.Tensor) -> torch.Tensor:
        """Each row's draft, in the target's ids, from the layer's output there."""
        return self._to_target[self.lm_head(self.norm(out)).argmax(-1)]

    def _write_seed(self, out: torch.Tensor) -> None:
        self.seed.write(_SEED, hidden=out.to(self._seed_dtype))

    # ── the drafter protocol ──

    def propose(self, anchor: torch.Tensor) -> torch.Tensor:
        """``[n, k]`` drafts: d1 from each row's seed, which read the anchor as its next token, then one pass per
        later draft over the block's ``n * (k + 1)`` rows, whose adds are scratch. Pass m reads row m - 1, which reads
        the last pass's output and draft; a row past the chain repeats the last real one, and its scratch entry is
        rewritten before a later row reads it."""
        del anchor
        k = self.k
        out = self.seed.read(_SEED).fields["hidden"]
        n = out.shape[0]
        draft = self._draft(out)
        drafts = [draft]
        if k > 1:
            hidden = out[:, None, :].expand(n, k + 1, out.shape[-1]).contiguous()
            following = draft[:, None].expand(n, k + 1).contiguous()
            first = torch.arange(n, device=out.device) * (k + 1)
            for m in range(1, k):
                out = self._layer(hidden.view(n * (k + 1), -1), following.view(-1), keep=False, rows=first + (m - 1))
                draft = self._draft(out)
                drafts.append(draft)
                if m + 1 < k:
                    hidden[:, m:] = out[:, None, :]
                    following[:, m:] = draft[:, None]
        return torch.stack(drafts, dim=1)

    def prompted(self, taps: torch.Tensor, input_ids: torch.Tensor, sampled: torch.Tensor) -> None:
        """A prompt step's kept entries of its rows, each reading the next prompt token and a prompt's last row the
        token the step sampled, and the seed: the output at each prompt's last row."""
        tokens = input_ids.shape[0]
        last = at_last_token(self.kv, torch.arange(tokens, device=input_ids.device))
        # a padding row (span 0) repeats the last token of the row before; its sampled token goes to a sink
        real = torch.ones_like(last, dtype=torch.bool)
        real[1:] = last[1:] != last[:-1]
        at = torch.where(real, last, tokens)
        # rolled, not shifted into empty memory: a captured step's padding tokens hold valid ids for the embedding
        following = torch.cat([torch.roll(input_ids, -1), input_ids[:1]])
        following = following.index_copy(0, at, sampled.reshape(-1).to(following.dtype))[:tokens]
        self._write_seed(self._layer(self._context(taps), following, keep=None, rows=last))

    def verified(self, taps: torch.Tensor, tokens: torch.Tensor, accepted: torch.Tensor) -> None:
        """A verify block's kept entries over the slots ``propose`` used, each row reading the verdict's token after
        it, which the step's settle cuts to each row's accepted + 1; and the seed, the output at each row's last kept
        position, whose next token is the one the row emits last."""
        n, width = tokens.shape
        kept = torch.arange(n, device=accepted.device) * width + accepted
        self._write_seed(self._layer(self._context(taps), tokens.reshape(-1), keep=None, rows=kept))
