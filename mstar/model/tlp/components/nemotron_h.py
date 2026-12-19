"""TLP Nemotron-H 4B LM wrapper built on :mod:`mstar.model.components.nemotron_h`.

The 8 static soft-prompt tokens (4 ``table_tokens`` + 4 ``column_tokens`` from
``tabular.safetensors``) are baked directly into ``embed_tokens`` past the
tokenizer vocabulary (IDs ``vocab_size .. vocab_size + 7``), making the entire
table/schema prefix 100% discrete token IDs for SHA-256 KV + Mamba-2 prefix
caching. Only the 8 dynamic per-row verdict tokens (at ``verdict_pad_id``) are
spliced in per query row.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mstar.model.components.nemotron_h import NemotronHLLM
from mstar.model.loader import CheckpointRules, iter_safetensors_file, load_weights, load_weights_into
from mstar.model.tlp.config import ATTN, KV_CACHE, MAMBA_STATE, NUM_COLUMN_TOKENS, NUM_TABLE_TOKENS, TLPConfig


class TLPNemotronHLM(nn.Module):
    """Shared Nemotron-H backbone with baked static TLP soft prompts and option-letter readout."""

    def __init__(self, config: TLPConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.total_embed_rows, config.hidden_size)
        self.embed_tokens.weight.weight_loader = self._load_vocab_embeddings
        self.llm = NemotronHLLM(config, attn_key=ATTN, kv_key=KV_CACHE, mamba_key=MAMBA_STATE)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def layers(self) -> nn.ModuleList:
        return self.llm.layers

    @property
    def norm_f(self) -> nn.Module:
        return self.llm.norm_f

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    def _load_vocab_embeddings(self, param: nn.Parameter, loaded_weight: Tensor) -> None:
        """Load the ``[vocab_size, H]`` token embeddings into the prefix of ``embed_tokens``."""
        v = self.config.vocab_size
        assert loaded_weight.shape == (v, self.config.hidden_size), (
            f"embedding shape mismatch: expected {(v, self.config.hidden_size)}, got {tuple(loaded_weight.shape)}"
        )
        with torch.no_grad():
            param.data[:v].copy_(loaded_weight.to(param.dtype))
            param.data[self.config.verdict_pad_id].zero_()

    @staticmethod
    def _remap(name: str) -> str | None:
        if name == "model.embeddings.weight":
            return "embed_tokens.weight"
        if name.startswith("model."):
            return "llm." + name[len("model."):]
        if name == "lm_head.weight":
            return name
        return None

    @classmethod
    def checkpoint_rules(cls) -> CheckpointRules:
        return CheckpointRules(remap=cls._remap)

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        """Load ``lm/model.safetensors`` through M*'s generic weight loader."""
        # Re-attach after `materialize` / `to_empty`, which replaces Parameter objects.
        self.embed_tokens.weight.weight_loader = self._load_vocab_embeddings
        return load_weights_into(
            self,
            weights,
            name_remapper=self._remap,
            strict=True,
        )

    def load_soft_prompts(self, tab_path: str | Path, device: str | torch.device) -> None:
        """Bake ``table_tokens`` and ``column_tokens`` from ``tabular.safetensors`` into ``embed_tokens``."""
        found: dict[str, Tensor] = {}
        for key, tensor in iter_safetensors_file(tab_path, device=device):
            if key in ("table_tokens", "column_tokens"):
                found[key] = tensor.to(self.embed_dtype)
        missing = {"table_tokens", "column_tokens"} - found.keys()
        if missing:
            raise RuntimeError(f"Missing soft-prompt tensors in {tab_path}: {sorted(missing)}")
        v = self.config.vocab_size
        with torch.no_grad():
            self.embed_tokens.weight[v : v + NUM_TABLE_TOKENS].copy_(found["table_tokens"])
            self.embed_tokens.weight[v + NUM_TABLE_TOKENS : v + NUM_TABLE_TOKENS + NUM_COLUMN_TOKENS].copy_(
                found["column_tokens"]
            )

    def load_from_dir(self, model_dir: str | Path, device: str | torch.device) -> None:
        """Load ``lm/model.safetensors`` via ``mstar.model.loader`` and bake static soft prompts."""
        root = Path(model_dir)
        load_weights(self, root / "lm" / "model.safetensors", device=device)
        self.load_soft_prompts(root / "tabular.safetensors", device=device)
        self.llm.consolidate_qkv_weights()
        if torch.device(device).type == "cuda":
            self.llm.warmup_kernels()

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
        return self.llm(input_embeds)

    def option_logits(self, last_hidden: Tensor, option_ids: Tensor) -> Tensor:
        """Project only the ``<= max_classes`` option-letter rows of ``lm_head`` (fp32)."""
        weight = self.lm_head.weight.index_select(0, option_ids)
        return F.linear(last_hidden.to(weight.dtype), weight).float()
