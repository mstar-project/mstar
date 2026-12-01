"""DeepSeek sparse attention (DSA) over the paged MLA cache: the index keys, each query's top-k
and the attention over it.

A model's FULL indexer layers hand this resource their tokens' index keys (``store_keys``) and
their queries and head weights (``select``): each query row scores its request's keys,
``sum_h w[h] * relu(q[h] . k)`` in fp32, and keeps its top ``topk`` positions. ``attend`` runs
absorbed MLA over just the picked latents of the MLA cache. A step's rows come from the KV plan: each request's
rows, the position they start at and its pages.

The keys live in per-request buffers that grow with the context and the selection runs per
request on the host, so the path is eager only. Once a step's request reaches past ``topk``, every row of the step
selects, prefill rows as well as decode rows, each over its request's keys up to its own position.
The follow-up moves the keys onto the MLA cache's pages, under its page table, allocator and
eviction, and gives selection and attention fixed-shape buffers so a decode can capture.
"""

import itertools
from dataclasses import dataclass

import torch

from mstar.engine.resources.base import EngineResourceInfo, Resource
from mstar.engine.resources.dsa.config import DSAConfig, DSASpec, DSAStep
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.step import StepContext
from mstar.utils.h2d import to_device_nonblocking

_INITIAL_CAPACITY = 64
_MAIN = "main"


class IndexKeyStore:
    """Per-request, per-layer growing buffers of the indexer's keys, in position order."""

    def __init__(self) -> None:
        # request_id -> layer_idx -> [buffer (capacity, head_dim), filled rows]
        self._buffers: dict[str, dict[int, list]] = {}
        # request_id -> layer_idx -> [buffer (capacity, head_dim), pooled runs], for a grouped TopK
        self._pooled: dict[str, dict[int, list]] = {}

    def pooled(self, request_id: str, layer_idx: int, group: int, pool, length: int) -> torch.Tensor:
        """The pooled keys of the complete runs of ``group`` keys among the first ``length``, ``(runs, head_dim)``:
        each run pooled once, by ``pool(keys (runs, group, head_dim), first_positions (runs,))``, when first asked
        for."""
        keys = self.history(request_id, layer_idx, length)
        runs = length // group
        per_layer = self._pooled.setdefault(request_id, {})
        entry = per_layer.get(layer_idx)
        done = 0 if entry is None else entry[1]
        if runs > done:
            first = torch.arange(done, runs, device=keys.device) * group
            new = pool(keys[done * group:runs * group].view(runs - done, group, -1), first)
            if entry is None:
                # in the pool's dtype, which may be wider than the keys'
                entry = per_layer[layer_idx] = [new.new_empty((max(_INITIAL_CAPACITY, runs), new.shape[1])), 0]
            buffer = entry[0]
            if runs > buffer.shape[0]:
                grown = buffer.new_empty((max(runs, 2 * buffer.shape[0]), buffer.shape[1]))
                grown[:done] = buffer[:done]
                entry[0] = buffer = grown
            buffer[done:runs] = new
            entry[1] = runs
        if entry is None:
            return keys.new_empty((0, keys.shape[1]))
        return entry[0][:runs]

    def append(
        self,
        request_id: str,
        layer_idx: int,
        keys: torch.Tensor,
        start_pos: int,
    ) -> None:
        """Append one chunk of ``(n, head_dim)`` keys at positions ``start_pos ..``."""
        per_layer = self._buffers.setdefault(request_id, {})
        num_new, head_dim = keys.shape
        entry = per_layer.get(layer_idx)
        if entry is None:
            capacity = max(_INITIAL_CAPACITY, num_new)
            entry = per_layer[layer_idx] = [keys.new_empty((capacity, head_dim)), 0]
        buffer, filled = entry
        if start_pos != filled:
            raise RuntimeError(
                f"DSA key store desync for request {request_id!r} layer {layer_idx}: "
                f"append at position {start_pos} but {filled} keys are stored"
            )
        needed = filled + num_new
        if needed > buffer.shape[0]:
            grown = buffer.new_empty((max(needed, 2 * buffer.shape[0]), head_dim))
            grown[:filled] = buffer[:filled]
            entry[0] = buffer = grown
        buffer[filled:needed] = keys.detach()
        entry[1] = needed

    def history(self, request_id: str, layer_idx: int, length: int) -> torch.Tensor:
        """The first ``length`` stored keys — a view, not a copy. Raises if
        fewer are stored (a scoring window must never exceed the appended
        history: the current chunk is appended before selection)."""
        entry = self._buffers[request_id][layer_idx]
        buffer, filled = entry
        if length > filled:
            raise RuntimeError(
                f"DSA key store for request {request_id!r} layer {layer_idx} holds "
                f"{filled} keys; selection window wants {length}"
            )
        return buffer[:length]

    def evict(self, request_id: str) -> None:
        """Drop all of a request's buffers. Idempotent — the engine may retire
        a request that never reached a DSA forward."""
        self._buffers.pop(request_id, None)
        self._pooled.pop(request_id, None)

    # -- introspection (tests + leak asserts) ---------------------------------

    def tracked_requests(self) -> set[str]:
        return set(self._buffers)

    def tokens(self, request_id: str, layer_idx: int) -> int:
        """Stored rows for one (request, layer); 0 when absent."""
        entry = self._buffers.get(request_id, {}).get(layer_idx)
        return 0 if entry is None else entry[1]


def select_topk_causal(
    scores: torch.Tensor, positions: torch.Tensor, topk: int
) -> torch.Tensor:
    """Per-row top-``topk`` key positions of causally masked ``scores``.

    ``scores`` is ``(T, num_keys)`` with every key past a row's position
    already ``-inf``; the result is ``(T, topk)`` int32, -1 padded where a
    row sees fewer than ``topk`` keys. One stable sort for the whole batch:
    no per-token topk launch, no host sync. Ties break toward the earlier
    key position, so a row's selection does not depend on how the batch
    is packed or on which device ran it (torch.topk's tie order is neither).
    """
    num_tokens, num_keys = scores.shape
    k_eff = min(topk, num_keys)
    order = scores.sort(dim=1, descending=True, stable=True).indices[:, :k_eff]
    # the -inf tail sorts last (stable: by ascending index), so rank >= p_t+1
    # is exactly the invisible remainder
    rank = torch.arange(k_eff, device=scores.device)
    invisible = rank.unsqueeze(0) >= positions.unsqueeze(1) + 1
    selection = torch.full(
        (num_tokens, topk), -1, dtype=torch.int32, device=scores.device)
    selection[:, :k_eff] = order.to(torch.int32).masked_fill(invisible, -1)
    return selection


def index_topk(
    q: torch.Tensor, weights: torch.Tensor, keys: torch.Tensor,
    positions: torch.Tensor, topk: int,
) -> torch.Tensor:
    """Top-``topk`` key positions per query row, ``(T, topk)`` int32, -1 padded.

    ``q`` ``(T, H, D)`` and ``weights`` ``(T, H)`` are the indexer's queries and head weights
    (any scales folded in), ``keys`` ``(S, D)`` a request's keys by position and ``positions``
    ``(T,)`` the rows' own: a row sees keys ``0 .. position``, itself included."""
    # score[t, s] = sum_h w[t, h] * relu(q[t, h] . k[s]), in fp32: per-head ReLU BEFORE the
    # weighted sum; the raw weights get no softmax/sigmoid. The engine's bf16 autocast would run
    # both einsums in bf16.
    with torch.autocast(q.device.type, enabled=False):
        dots = torch.einsum("thd,sd->ths", q.float(), keys.float()).relu()
        scores = torch.einsum("th,ths->ts", weights.float(), dots)
    key_pos = torch.arange(keys.shape[0], device=scores.device)
    scores = scores.masked_fill(key_pos.unsqueeze(0) > positions.unsqueeze(1), float("-inf"))
    return select_topk_causal(scores, positions, topk)


def index_topk_grouped(
    q: torch.Tensor, weights: torch.Tensor, run_keys: torch.Tensor, positions: torch.Tensor, count: int, group: int,
) -> torch.Tensor:
    """`TopK` with ``group``: each row's ``count // group - 1`` best complete runs before its own, scored over
    ``run_keys (runs, D)``, and its own run up to its position, as positions ``(T, count)`` int32, -1 after them."""
    budget = count // group - 1
    with torch.autocast(q.device.type, enabled=False):
        dots = torch.einsum("thd,sd->ths", q.float(), run_keys.float()).relu()
        scores = torch.einsum("th,ths->ts", weights.float(), dots)
    own = positions // group                                   # each row's own run
    run_ids = torch.arange(run_keys.shape[0], device=q.device)
    scores = scores.masked_fill(run_ids.unsqueeze(0) >= own.unsqueeze(1), float("-inf"))
    k_eff = min(budget, run_keys.shape[0])
    picked = scores.sort(dim=1, descending=True, stable=True).indices[:, :k_eff]
    # a row with fewer complete runs than the budget keeps all of them; the -inf rest sort last
    picked = picked.masked_fill(torch.arange(k_eff, device=q.device).unsqueeze(0) >= own.unsqueeze(1), -1)
    offsets = torch.arange(group, device=q.device)
    picked_pos = torch.where(picked.unsqueeze(-1) >= 0, picked.unsqueeze(-1) * group + offsets, -1).flatten(1)
    own_pos = own.unsqueeze(1) * group + offsets
    own_pos = own_pos.masked_fill(own_pos > positions.unsqueeze(1), -1)
    selection = torch.full((q.shape[0], count), -1, dtype=torch.int64, device=q.device)
    selection[:, :picked_pos.shape[1]] = picked_pos
    selection[:, count - group:] = own_pos
    # the picks first, the -1s after them
    order = (selection < 0).to(torch.int8).argsort(dim=1, stable=True)
    return selection.gather(1, order).to(torch.int32)


def window_positions(positions: torch.Tensor, size: int) -> torch.Tensor:
    """A `Window` of ``size`` as picks: each row's positions ``p - size + 1 .. p``, ``(T, size)`` int32, -1 before
    position 0."""
    picks = positions.unsqueeze(1) - size + 1 + torch.arange(size, device=positions.device)
    return picks.masked_fill(picks < 0, -1).to(torch.int32)


def sparse_latent_attention(
    query: torch.Tensor, picked: torch.Tensor, live: torch.Tensor, rank: int, sm_scale: float,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """Absorbed MLA of ``query (T, H, rank + rope)`` over each row's ``picked (T, K, rank + rope)`` latents where
    ``live (T, K)``, in fp32, with a value-less ``sinks (H,)`` logit per head when given."""
    with torch.autocast(query.device.type, enabled=False):
        scores = torch.einsum("thd,tkd->thk", query.float(), picked.float()) * sm_scale
        scores = scores.masked_fill(~live[:, None, :], float("-inf"))
        if sinks is not None:
            sink = sinks.float().view(1, -1, 1).expand(scores.shape[0], -1, 1)
            attn = torch.cat([scores, sink], dim=-1).softmax(dim=-1)[..., :-1]
        else:
            attn = scores.softmax(dim=-1)
        return torch.einsum("thk,tkd->thd", attn, picked[..., :rank].float())


# fp32 bytes one chunk of `attend` may gather, (rows, picks, rank + rope)
_ATTEND_CHUNK_BYTES = 1 << 30


@dataclass
class DSASpan:
    """One request's rows of a step: ``q_len`` rows from row ``q_start``, the first at position
    ``ctx_start``; ``pages`` its MLA cache pages, ``page_start`` its first token's offset."""

    request_id: str
    q_start: int
    q_len: int
    ctx_start: int
    pages: list[int]
    page_start: int = 0


@dataclass
class DSAPlan:
    """A label's rows this step. ``needs_selection``: some row sees more than ``topk`` keys.

    Under selection ``pages`` holds the requests' page tables back to back on the device, and each row (token) of the
    step has its request's: row ``r``'s table starts at ``row_page_offset[r]``, its request's first token sits
    ``row_start[r]`` slots into it, and the row sits at position ``row_position[r]``."""

    spans: list[DSASpan]
    needs_selection: bool
    pages: torch.Tensor | None = None
    row_page_offset: torch.Tensor | None = None
    row_start: torch.Tensor | None = None
    row_position: torch.Tensor | None = None


class DSAManager(Resource):
    """DSA for one node's layers over its MLA cache (``config.kv_cache``)."""

    @classmethod
    def build(cls, spec: DSASpec, info: EngineResourceInfo):
        # `dependency` hands back the SPEC; its `.config` is the KV config
        kv_spec = info.dependency(spec.config.kv_cache)
        return cls(spec.config, page_size=kv_spec.config.tokens_per_page, device=info.device)

    def __init__(self, config: DSAConfig, page_size: int, device: torch.device):
        self.config = config
        self.page_size = page_size
        self._device = device
        self.keys = IndexKeyStore()
        self._plans: dict[str, DSAPlan] = {}

    def depends_on(self) -> set[str]:
        return {self.config.kv_cache}

    def can_capture(self) -> bool:
        # every call loops over the step's requests on the host
        return False

    def remove_request(self, rid: str) -> None:
        self.keys.evict(rid)

    def reset_request(self, rid: str, free: bool = False) -> None:
        self.keys.evict(rid)

    def plan(self, step: DSAStep, ctx: StepContext) -> dict[str, DSAPlan]:
        """Each label's rows, as the KV plan placed them: a request's rows follow the one
        before it, and its first sits at its length before the step."""
        del step
        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self.config.kv_cache)
        assert plan_outputs is not None, f"DSA expected a plan result from {self.config.kv_cache}"
        self._plans = {}
        for label, kv_out in plan_outputs.items():
            spans, q_start = [], 0
            for view in kv_out.views:
                spans.append(DSASpan(
                    request_id=view.request_id, q_start=q_start, q_len=view.to_compute,
                    ctx_start=view.length - view.to_compute, pages=list(view.page_idxs),
                    page_start=view.start,
                ))
                q_start += view.to_compute
            needs = any(view.length > self.config.topk for view in kv_out.views)
            plan = self._plans[label] = DSAPlan(spans=spans, needs_selection=needs)
            if needs:
                self._stage_page_tables(plan)
        return self._plans

    def _stage_page_tables(self, plan: DSAPlan) -> None:
        """Every layer of the step attends through the same page tables, so they go to the
        device once, here, rather than once per layer. A request's rows each carry its table."""
        pages = [page for span in plan.spans for page in span.pages]
        table_at = list(itertools.accumulate((len(span.pages) for span in plan.spans[:-1]), initial=0))
        offsets = [at for span, at in zip(plan.spans, table_at, strict=True) for _ in range(span.q_len)]
        starts = [span.page_start for span in plan.spans for _ in range(span.q_len)]
        positions = [p for span in plan.spans for p in range(span.ctx_start, span.ctx_start + span.q_len)]
        staged = to_device_nonblocking(pages + offsets + starts + positions, self._device, dtype=torch.long)
        n, rows = len(pages), len(positions)
        plan.pages = staged[:n]
        plan.row_page_offset = staged[n:n + rows]
        plan.row_start = staged[n + rows:n + 2 * rows]
        plan.row_position = staged[n + 2 * rows:]

    def needs_selection(self, label: str = _MAIN) -> bool:
        """Whether this step's rows attend a pick rather than every key."""
        return self._plans[label].needs_selection

    # Host-side per-request work (dict mutation, python loops over spans): keep dynamo out of
    # it, as the cache managers' plan / run do, so the engine's warmup torch.compile runs these
    # eagerly instead of graph-breaking token by token.
    @torch.compiler.disable
    def store_keys(self, layer_idx: int, keys: torch.Tensor, label: str = _MAIN) -> None:
        """Store the step's ``(T, D)`` index keys of one layer, each request's at its positions."""
        for span in self._plans[label].spans:
            self.keys.append(
                span.request_id, layer_idx, keys[span.q_start:span.q_start + span.q_len],
                start_pos=span.ctx_start,
            )

    @torch.compiler.disable
    def select(
        self, layer_idx: int, q: torch.Tensor, weights: torch.Tensor, label: str = _MAIN,
        *, group: int = 1, pool=None,
    ) -> torch.Tensor:
        """Each row's top ``topk`` positions of its request over this layer's stored keys, ``(T, topk)`` int32, -1
        padded: ``index_topk``, or with ``group`` above 1 ``index_topk_grouped`` over the keys ``pool`` pools."""
        plan = self._plans[label]
        rows = []
        for span in plan.spans:
            length = span.ctx_start + span.q_len
            positions = torch.arange(span.ctx_start, length, device=q.device)
            if group == 1:
                keys = self.keys.history(span.request_id, layer_idx, length)
            else:
                keys = self.keys.pooled(span.request_id, layer_idx, group, pool, length)
            # the (rows, heads, keys) fp32 scores of one chunk stay under a fixed budget
            chunk = max(1, _ATTEND_CHUNK_BYTES // max(1, 4 * q.shape[1] * keys.shape[0]))
            for start in range(0, span.q_len, chunk):
                stop = min(span.q_len, start + chunk)
                at = slice(span.q_start + start, span.q_start + stop)
                if group == 1:
                    rows.append(index_topk(q[at], weights[at], keys, positions[start:stop], self.config.topk))
                else:
                    rows.append(index_topk_grouped(q[at], weights[at], keys, positions[start:stop],
                                                   self.config.topk, group))
        return torch.cat(rows, dim=0) if len(rows) > 1 else rows[0]

    @torch.compiler.disable
    def window(self, size: int, label: str = _MAIN) -> torch.Tensor:
        """Each row's `Window` of ``size`` as picks, ``(T, size)`` int32."""
        return window_positions(self._plans[label].row_position, size)

    @torch.compiler.disable
    def attend(
        self,
        selection: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        latent_layer: torch.Tensor,
        sm_scale: float,
        label: str = _MAIN,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Absorbed MLA of each row over its picked latents, ``(T, H, kv_lora_rank)``, with a value-less logit
        ``sinks[h]`` per head when given.

        ``latent_layer`` is the MLA cache's layer view ``[pages, page_size, kv_lora_rank +
        rope]``, this step's latents already written; ``selection`` holds request-local
        positions (-1: none), and a pick past its row's position is masked before it addresses a page. Rows run in
        chunks whose gathered latents stay under a fixed budget."""
        plan = self._plans[label]
        rank = q_nope.shape[-1]  # the ckv width, after w_kc absorption
        width = rank + q_pe.shape[-1]
        num_rows, picks = selection.shape
        if picks == 0:
            # nothing reached: the softmax's mass is the sink's, and the result zero
            return q_nope.new_zeros(num_rows, q_nope.shape[1], rank)
        chunk = max(1, _ATTEND_CHUNK_BYTES // (4 * picks * width))
        out = q_nope.new_empty(num_rows, q_nope.shape[1], rank)
        for start in range(0, num_rows, chunk):
            rows = slice(start, min(num_rows, start + chunk))
            sel = selection[rows]
            live = (sel >= 0) & (sel <= plan.row_position[rows, None])
            # a dead pick reads position 0, which every row's table holds
            slots = torch.where(live, sel.long(), 0) + plan.row_start[rows, None]
            pages = plan.pages[plan.row_page_offset[rows, None] + slots // self.page_size]
            picked = latent_layer[pages, slots % self.page_size]
            query = torch.cat([q_nope[rows], q_pe[rows]], dim=-1)
            out[rows] = sparse_latent_attention(query, picked, live, rank, sm_scale, sinks).to(out.dtype)
        return out
