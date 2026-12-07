"""A DSpark drafter inside the Qwen3 node that verifies its drafts, on the state contract.

Its layers are layers of the target's KV array, after the target's (``first_layer`` on), so they share the target's
pages, length, settle, offload and prefix pages: at each position the target keeps, the drafter keeps the context K/V
of that position, its layers' K/V projections of ``hidden_norm(fc(taps))``, where the taps are the target's residual
streams entering a few of its layers at that position. It rotates at the target's positions. A verify step of ``k``
drafts:

    propose   the block [anchor, mask x k] through the drafter's layers at the verify block's positions, its K/V
              added as scratch and read through the array's draft read (`DraftBlock`): every row sees the context
              and the block's first k rows; rows 0..k-1 give the base logits, and the Markov head drafts left to right
    target    the target over [anchor, d1 .. dk], which returns its taps
    observe   the context K/V of the whole block from the taps, kept over the same slots; the step's settle keeps
              each row's accepted + 1 entries on every layer of the array, the drafter's with the target's

A prompt step adds the prompt's context K/V from its taps, so a cached prompt prefix carries the drafter's context too.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from mstar.engine.precision import NodePrecision, materialize
from mstar.model.components.dspark.config import DSparkConfig
from mstar.model.components.norm import RMSNorm

# a checkpoint's own modules, loaded beside the backbone's
_OWN = ("fc.", "hidden_norm.", "markov_head.")
# what a checkpoint may ship that this drafter doesn't apply: a learned mask row, a reduced draft vocabulary
_REFUSED = ("mask_embedding", "t2d", "d2t")


@dataclass(frozen=True)
class DSpark:
    """A DSpark drafter as its model parses it from its ``draft`` block, from the checkpoint's config alone: ``k``
    drafts a step. ``checkpoint`` is the block's ``model``, a hub id or a directory; ``checkpoint_dir`` the local
    directory its config was read from. On a worker, ``build`` makes the module and ``load`` loads its weights."""

    config: DSparkConfig
    k: int
    checkpoint: str
    checkpoint_dir: str | None = None
    cache_dir: str | None = None

    def __post_init__(self):
        if not 1 <= self.k <= self.config.block_size:
            raise ValueError(f"num_draft_tokens {self.k}: the DSpark drafter drafts 1 to its block_size "
                             f"{self.config.block_size} tokens a step")

    def build(
        self, *, array: str, first_layer: int, device: torch.device,
        precision: NodePrecision = NodePrecision(torch.bfloat16), comm_group=None,
    ) -> DSparkDrafter:
        """The module, its layers ``first_layer`` on of ``array``, sharded like the target and allocated in the
        node's ``precision``, weights unset."""
        with torch.device("meta"):
            module = DSparkDrafter(self.config, self.k, array=array, first_layer=first_layer, comm_group=comm_group)
        # the node holds it as `drafter`, the path the precision policy's globs name
        materialize(module, precision, device, at="drafter")
        module.reset_buffers()
        return module.requires_grad_(False).eval()

    def load(self, module: DSparkDrafter, *, device: torch.device, target: nn.Module | None = None) -> None:
        """The checkpoint's weights into ``module`` (`DSparkDrafter.load_weights`). ``target``, the loaded model it
        drafts for, lends its embedding or head where the checkpoint ships none or ships the target's own."""
        from mstar.model.loader.iterators import iter_safetensors_shards

        directory = self._weights_dir()
        module.load_weights(
            iter_safetensors_shards(directory, device=device), _checkpoint_keys(directory), target=target,
        )

    def _weights_dir(self) -> Path:
        """``checkpoint_dir`` with its weights in it. A hub id's are fetched at the commit its config was read at
        (the snapshot directory's name), so the weights and the prefix-cache root read one snapshot even if the hub's
        branch moved since."""
        from mstar.utils.hf_snapshot import resolve_snapshot_dir

        directory = Path(self.checkpoint_dir or self.checkpoint)
        if Path(self.checkpoint).is_dir():
            return directory
        return resolve_snapshot_dir(
            self.checkpoint, cache_dir=self.cache_dir, allow_patterns=["*.json", "*.safetensors"],
            revision=directory.name if self.checkpoint_dir else None,
        )


def _checkpoint_keys(directory: Path) -> set[str]:
    """Every tensor name of the safetensors checkpoint in ``directory``, from its index or its one file's header."""
    index = directory / "model.safetensors.index.json"
    if index.exists():
        return set(json.loads(index.read_text())["weight_map"])
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as f:
        return set(f.keys())


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a`` and ``b`` are the same tensor bit for bit: dtype, shape, device and every element's bits."""
    if (a.dtype, a.shape, a.device) != (b.dtype, b.shape, b.device):
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


class DSparkDrafter(nn.Module):
    """``propose`` the drafts of a verify step, and ``observe`` the context of a step's rows from the target's taps.
    Parameter names are the checkpoint's (``fc``, ``hidden_norm``, the backbone's ``embed_tokens`` / ``layers`` /
    ``norm`` / ``lm_head``, ``markov_head.*``)."""

    def __init__(self, config: DSparkConfig, k: int, *, array: str, first_layer: int, comm_group=None):
        super().__init__()
        from mstar.model.components.qwen3_lm import Qwen3DenseLM, Qwen3LMConfig

        self.config = config
        self.k = k
        # the target layers whose entering streams `observe` reads
        self.taps = config.taps
        self.backbone = Qwen3DenseLM(
            Qwen3LMConfig(
                hidden_size=config.hidden_size, num_hidden_layers=config.num_layers,
                num_attention_heads=config.num_attention_heads, num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim, intermediate_size=config.intermediate_size, vocab_size=config.vocab_size,
                rms_norm_eps=config.rms_norm_eps, rope_theta=config.rope_theta,
                max_position_embeddings=config.max_position_embeddings,
            ),
            # propose's K/V is scratch; observe keeps the context's over it
            array=array, first_layer=first_layer, scratch=True, comm_group=comm_group,
        )
        self.fc = nn.Linear(len(config.taps) * config.target_hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = _MarkovHead(config.vocab_size, config.markov_rank)
        self.register_buffer("_mask", torch.full((1, 1), config.mask_token_id, dtype=torch.long), persistent=False)

    def reset_buffers(self) -> None:
        """The buffers ``to_empty`` leaves unset."""
        self._mask.fill_(self.config.mask_token_id)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], names: Collection[str], target: nn.Module | None = None,
    ) -> set[str]:
        """``(name, tensor)`` pairs under the checkpoint's ``names``, every parameter loaded from exactly its own
        tensors (`load_weights_into`, strict). A checkpoint's confidence head (adaptive verification, unused) is
        skipped. A head the checkpoint ties to its own embedding is that embedding's matrix. An embedding or head it
        doesn't ship at all is ``target``'s module, and so is one it ships bit for bit equal to the target's (DeepSeek's
        Qwen3-8B drafter ships both), so the node holds one copy."""
        from mstar.model.loader import LLAMA_STACKED_PARAMS
        from mstar.model.loader.base import load_weights_into

        names = {name.removeprefix("model.") for name in names}
        refused = sorted(name for name in names if name.startswith(_REFUSED))
        if refused:
            raise RuntimeError(f"the DSpark checkpoint ships {refused}, which this drafter doesn't implement")
        lm = self.backbone
        tied = self.config.tie_word_embeddings and "embed_tokens.weight" in names and "lm_head.weight" not in names
        borrowed = [
            module for module in ("embed_tokens", "lm_head")
            if f"{module}.weight" not in names and not (module == "lm_head" and tied)
        ]
        if borrowed and target is None:
            raise RuntimeError(f"the DSpark checkpoint has no {borrowed} and no target lends them")
        if borrowed and target.config.hidden_size != self.config.hidden_size:
            raise RuntimeError(f"the DSpark checkpoint has no {borrowed}, and the target's are "
                               f"{target.config.hidden_size} wide, not the drafter's {self.config.hidden_size}")
        if borrowed == ["embed_tokens", "lm_head"] and self.config.tie_word_embeddings and not getattr(
            target.config, "tie_word_embeddings", False,
        ):
            # its head is to be its embedding, the target's, and the target's own head is another matrix
            raise RuntimeError("the DSpark checkpoint ties its head to an embedding it doesn't ship, and the target's "
                               "head isn't the target's embedding")
        # out of the module while it loads, so the strict load asks no tensor of them
        held = {module: getattr(lm, module) for module in (*borrowed, *(("lm_head",) if tied else ()))}
        for module in held:
            delattr(lm, module)

        def rename(key: str) -> str | None:
            name = key.removeprefix("model.")
            if name.startswith("confidence_head.") or "rotary_emb" in name:
                return None
            return name if name.startswith(_OWN) else f"backbone.{name}"

        loaded = load_weights_into(self, weights, stacked_params=LLAMA_STACKED_PARAMS, name_remapper=rename,
                                   strict=True)
        if target is not None:
            # the target's own matrix, loaded again: each rank compares its own shards, and the same bits compute the
            # same drafts whichever module holds them
            borrowed += [
                module for module in ("embed_tokens", "lm_head")
                if module not in held and _same_bits(getattr(lm, module).weight, getattr(target, module).weight)
            ]
        for module in borrowed:
            # Its own module and that module's weight refer to each other (the weight's weight_loader is bound to the
            # module), so only the cycle collector would free the copy, after warmup: it goes now.
            del (held[module] if module in held else getattr(lm, module)).weight
            setattr(lm, module, getattr(target, module))
        if tied:
            lm.lm_head = held["lm_head"]
            # both shard the vocabulary alike, so the local embedding shard is the head's
            lm.lm_head.weight = lm.embed_tokens.weight
        return loaded

    def propose(self, anchor: torch.Tensor) -> torch.Tensor:
        """``[n, k]`` drafts from each row's ``anchor`` ``[n]``: one backbone pass over ``[anchor, mask x k]``, whose
        K/V is scratch, and the Markov head left to right (argmax)."""
        k, n = self.k, anchor.shape[0]
        anchor = anchor.reshape(-1).long()
        block = torch.cat([anchor[:, None], self._mask.expand(n, k)], dim=1)
        lm = self.backbone
        hidden = lm(lm.embed(block.reshape(-1))).view(n, k + 1, -1)[:, :k]
        base = lm.logits(hidden.reshape(n * k, -1)).float().view(n, k, -1)
        prev, drafts = anchor, []
        for i in range(k):
            prev = (base[:, i] + self.markov_head(prev)).argmax(-1)
            drafts.append(prev)
        return torch.stack(drafts, dim=1)

    def observe(self, taps: torch.Tensor) -> None:
        """The kept context K/V of every row of the step, from the target's ``taps`` ``[tokens, len(taps) *
        target_hidden]`` at the same positions: a prompt's, or a verify block's over the slots ``propose`` used."""
        self.backbone.add_kv(self.hidden_norm(self.fc(taps.to(self.fc.weight.dtype))))


class _MarkovHead(nn.Module):
    """``markov_w2(markov_w1[previous token])``: a rank-``r`` transition bias on the base logits. Replicated under TP:
    it runs once per draft, and sharded it would add a gather each time."""

    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.markov_w2(self.markov_w1(tokens)).float()
