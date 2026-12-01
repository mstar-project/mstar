"""Engram: a hashed n-gram memory added to the residual streams of a few layers before their attention.

The bigram and trigram ending at each position are hashed by several heads, each with its own prime modulus, into
rows of one large embedding table per layer. The rows are normalized per head, projected into a value, and gated
into each stream by how well the stream matches a key projected from the same rows.

Every norm here is torch's own ``rms_norm`` with ``eps=None`` and the math stays in the activations' dtype, as in
the reference, so the bits follow it.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup


def draw_hash_multipliers(seed: int, layer_id: int, compressed_vocab_size: int, max_ngram_size: int) -> torch.Tensor:
    """The odd multipliers an n-gram's ids are mixed with, as the memory was built: NumPy's default generator seeded
    by the layer's 1-based id, bounded so that a product with any compressed id stays within int64."""
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    drawn = np.random.default_rng(seed + 10007 * layer_id).integers(0, half_bound, size=max_ngram_size,
                                                                     dtype=np.int64)
    return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)


@torch.compiler.disable
def _sum_rows(comm_group: CommGroup, rows: torch.Tensor) -> torch.Tensor:
    """The rows' all-reduce over the TP group, outside the Engram block's compiled graph: a symmetric-memory
    all-reduce (`tp_allreduce: symm_multimem`, the TP8 config's) copies the sum out of a slice of its buffer, which
    Dynamo cannot size to the message (``copy_`` of s41 into s5 at the decode capture's warm-up, on 4 H200s)."""
    return comm_group.all_reduce(rows.contiguous())


def ngram_ids(tokens: torch.Tensor, history: torch.Tensor, rows: torch.Tensor, offsets: torch.Tensor,
              positions: torch.Tensor, pad_id: int) -> torch.Tensor:
    """``(T, n)`` ids of the n-gram ending at each of the step's tokens, the token itself first.

    ``tokens (T,)`` are the step's packed tokens, ``history (rows, n - 1)`` each row's ids before its first token this
    step (the latest last), ``rows (T,)`` each token's row, ``offsets (T,)`` its index within its row's tokens and
    ``positions (T,)`` its position in the sequence. An n-gram never reaches before position 0: those slots read
    ``pad_id``."""
    n = history.shape[1] + 1
    index = torch.arange(tokens.shape[0], device=tokens.device)
    cols = [tokens]
    for back in range(1, n):
        within = offsets - back              # the earlier token's index among its row's tokens this step
        prev_in_step = tokens[(index - back).clamp_min(0)]
        prev_in_hist = history[rows, (n - 1 + within).clamp(0, n - 2)]
        prev = torch.where(within >= 0, prev_in_step, prev_in_hist)
        cols.append(torch.where(positions < back, torch.full_like(prev, pad_id), prev))
    return torch.stack(cols, dim=-1)


def next_history(tokens: torch.Tensor, history: torch.Tensor, row_starts: torch.Tensor,
                 row_lens: torch.Tensor) -> torch.Tensor:
    """Each row's last ``n - 1`` ids after this step: its history followed by its tokens this step, the latest last.
    ``row_starts (rows,)`` and ``row_lens (rows,)`` are where each row's tokens sit in ``tokens`` and how many."""
    k = history.shape[1]
    cols = []
    for j in range(k):
        within = row_lens - (k - j)          # slot j holds the token k - j back from the row's end
        from_step = tokens[(row_starts + within).clamp(0, tokens.shape[0] - 1)]
        from_hist = history.gather(1, (k + within).clamp(0, k - 1).unsqueeze(1)).squeeze(1)
        cols.append(torch.where(within >= 0, from_step, from_hist))
    return torch.stack(cols, dim=1)


class EngramEmbedding(nn.Module):
    """The heads' rows in one flat table, each head's slice at its offset, split by rows over the TP group: each
    rank holds rows ``[start, start + local_rows)`` and contributes zeros for the rest, and the caller reduces."""

    def __init__(self, head_vocab_sizes: list[int], head_dim: int, comm_group: CommGroup):
        super().__init__()
        total = sum(head_vocab_sizes)
        world, rank = comm_group.world_size, comm_group.rank
        per_rank = -(-total // world)
        self.total_rows, self.head_dim = total, head_dim
        self.start = min(rank * per_rank, total)
        self.local_rows = max(0, min(total, self.start + per_rank) - self.start)
        self.head_offsets = [0, *itertools.accumulate(head_vocab_sizes[:-1])]
        self.register_buffer("offsets", torch.tensor(self.head_offsets, dtype=torch.int64), persistent=False)
        self.weight = nn.Parameter(torch.empty(max(self.local_rows, 1), head_dim), requires_grad=False)
        self.weight.weight_loader = self._load

    def _apply(self, fn, recurse=True):
        # a dtype or device move (`to_empty` too) builds new parameters, without the loader
        result = super()._apply(fn, recurse=recurse)
        self.weight.weight_loader = self._load
        return result

    def process_weights_after_loading(self, device=None) -> None:
        """Fill the offsets, which a model built on the meta device and moved with ``to_empty`` leaves unset."""
        del device
        self.offsets.copy_(torch.tensor(self.head_offsets, dtype=torch.int64))

    def _load(self, param: torch.Tensor, loaded: torch.Tensor) -> None:
        """The table, or this rank's rows of it when the read plan sliced them."""
        if tuple(loaded.shape) == (self.total_rows, self.head_dim):
            loaded = loaded[self.start:self.start + self.local_rows]
        elif tuple(loaded.shape) != (self.local_rows, self.head_dim):
            raise ValueError(f"Engram table is {tuple(loaded.shape)}, expected {(self.total_rows, self.head_dim)}")
        param.data[: self.local_rows].copy_(loaded)

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        """``hash_ids (T, heads)`` -> this rank's share of ``(T, heads, head_dim)``."""
        local = hash_ids + self.offsets - self.start
        mine = (local >= 0) & (local < self.local_rows)
        rows = F.embedding(local.clamp(0, max(self.local_rows - 1, 0)), self.weight)
        return rows * mine.unsqueeze(-1).to(rows.dtype)


class _NormWeight(nn.Module):
    """An RMSNorm's weight under the checkpoint's ``<name>.weight``; `EngramLayer` runs the norm itself."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)


class EngramLayer(nn.Module):
    """One layer's Engram memory: ``forward(streams, ngrams, mask)`` returns what to add to ``streams (T, m, D)``."""

    def __init__(self, config, layer_idx: int, comm_group: CommGroup | None = None):
        super().__init__()
        self.comm_group = comm_group or CommGroup.trivial()
        self.layer_id = layer_idx + 1                       # the hash seeds count layers from 1
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_head_per_ngram = config.engram_n_head_per_ngram
        self.pad_id, self.seed = config.engram_pad_id, config.engram_seed
        sizes = [size for order in config.engram_head_vocab_sizes[layer_idx] for size in order]
        self.sizes = sizes
        self.num_heads = len(sizes)
        head_dim = config.engram_head_dim
        width = (self.max_ngram_size - 1) * config.engram_n_embed_per_ngram

        self.register_buffer("head_vocab_sizes", torch.tensor(sizes, dtype=torch.int64), persistent=False)
        # the frozen normalized-vocabulary map the memory was trained on, which the checkpoint holds
        self.lookup_table = nn.Parameter(torch.arange(config.engram_lookup_table_size, dtype=torch.int32),
                                         requires_grad=False)
        self.register_buffer("hash_multipliers", torch.ones(self.max_ngram_size, dtype=torch.int64),
                             persistent=False)
        self.multi_head_embedding = EngramEmbedding(sizes, head_dim, self.comm_group)
        self.lookup_per_head_norms = nn.ModuleList([_NormWeight(head_dim) for _ in range(self.num_heads)])
        self.value_proj = nn.Linear(width, self.hidden_size)
        self.key_projs = nn.ModuleList([nn.Linear(width, self.hidden_size) for _ in range(self.hc_mult)])
        self.norm_key = nn.ModuleList([_NormWeight(self.hidden_size) for _ in range(self.hc_mult)])
        self.norm_query = nn.ModuleList([_NormWeight(self.hidden_size) for _ in range(self.hc_mult)])
        self.unified_pre_gamma = nn.Parameter(torch.ones(self.hidden_size), requires_grad=False)
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.hidden_size), requires_grad=False) for _ in range(self.hc_mult)])

    def process_weights_after_loading(self, device=None) -> None:
        """Draw the hash multipliers from the loaded map's compressed vocabulary, and fill the moduli, which a model
        built on the meta device and moved with ``to_empty`` leaves unset."""
        del device
        self.head_vocab_sizes.copy_(torch.tensor(self.sizes, dtype=torch.int64))
        compressed = int(self.lookup_table.max()) + 1
        self.hash_multipliers.copy_(draw_hash_multipliers(self.seed, self.layer_id, compressed, self.max_ngram_size))

    def hash(self, ngrams: torch.Tensor) -> torch.Tensor:
        """``(T, n)`` token ids -> ``(T, heads)`` row ids, n-gram order major."""
        table_size = self.lookup_table.shape[0]
        compressed = self.lookup_table[ngrams.clamp(0, table_size - 1)]
        compressed = torch.where(ngrams < table_size, compressed, self.lookup_table[self.pad_id])
        mixed = compressed.long() * self.hash_multipliers
        out = []
        for size in range(2, self.max_ngram_size + 1):
            mix = mixed[..., 0]
            for j in range(1, size):
                mix = torch.bitwise_xor(mix, mixed[..., j])
            start = (size - 2) * self.n_head_per_ngram
            out.append(mix.unsqueeze(-1) % self.head_vocab_sizes[start:start + self.n_head_per_ngram])
        return torch.cat(out, dim=-1)

    def forward(self, streams: torch.Tensor, ngrams: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """What to add to ``streams (T, m, D)``: zero where ``mask (T,)`` is False."""
        dtype = streams.dtype
        rows = self.multi_head_embedding(self.hash(ngrams))
        if self.comm_group.world_size > 1:
            rows = _sum_rows(self.comm_group, rows)
        # in the streams' dtype throughout, as the reference runs it: autocast would run the norms in fp32
        with torch.autocast(streams.device.type, enabled=False):
            out = self._mix(streams, rows.to(dtype), dtype)
        return out.masked_fill(~mask[:, None, None], 0.0)

    def _mix(self, streams: torch.Tensor, rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        def linear(proj, x):
            return F.linear(x, proj.weight.to(dtype), proj.bias.to(dtype))

        emb = torch.stack([F.rms_norm(rows[:, h], (rows.shape[-1],), norm.weight.to(dtype), eps=None)
                           for h, norm in enumerate(self.lookup_per_head_norms)], dim=1).flatten(1)
        gates = []
        d = (self.hidden_size,)
        for i in range(self.hc_mult):
            key = F.rms_norm(linear(self.key_projs[i], emb), d, self.norm_key[i].weight.to(dtype), eps=None)
            query = F.rms_norm(streams[:, i], d, self.norm_query[i].weight.to(dtype), eps=None)
            gate = (key * query).sum(dim=-1) * self.hidden_size ** -0.5
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gates.append(gate.sigmoid())
        gates = torch.stack(gates, dim=1).unsqueeze(-1)
        main = self.unified_pre_gamma.to(dtype) * F.rms_norm(linear(self.value_proj, emb), d, eps=None)
        branch = torch.stack([s.to(dtype) * main for s in self.unified_per_hc_scales], dim=1)
        return (gates * main.unsqueeze(1) + branch).to(dtype)
